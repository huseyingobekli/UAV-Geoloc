"""Ayar dosyasını (configs/*.yaml) okur ve proje köküne göre yolları çözer.

Birden çok test alanı desteklenir: her alanın kendi ayar dosyası vardır (ör. configs/sakarya.yaml).
Alan dosyası `extends: default.yaml` ile ortak ayarları devralır ve yalnızca farklı olanları yazar
(alan bilgisi, harita, önbellek ve çıktı klasörleri, zemin yüksekliği...). Sözlükler derinlemesine
birleştirilir; listeler ve tekil değerler alan dosyasındakiyle değiştirilir.

Ayar dosyası seçimi (öncelik sırasıyla):
  1. betiklerin --config argümanı
  2. UAVGEO_CONFIG ortam değişkeni   (PowerShell: $env:UAVGEO_CONFIG = "configs/sakarya.yaml")
  3. configs/default.yaml            (SAÜ Esentepe Kampüsü)
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

# src/uavgeo/config.py -> proje kökü iki üst klasör
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_config_path(path: str | Path | None) -> Path:
    if path is None:
        path = os.environ.get("UAVGEO_CONFIG") or DEFAULT_CONFIG
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    return p


def _load(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Ayar dosyalarında döngüsel 'extends': {' -> '.join(map(str, seen + (path,)))}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _deep_merge(_load(path.parent / parent, seen + (path,)), cfg)
    return cfg


def load_config(path: str | Path | None = None) -> dict:
    """YAML ayarını okur ('extends' zincirini birleştirerek). Okunan dosya `_config_path`'e yazılır."""
    p = _resolve_config_path(path)
    cfg = _load(p)
    cfg["_config_path"] = str(p)
    return cfg


def project_path(relative: str | Path) -> Path:
    """Ayar dosyasındaki göreli yolu (ör. data/reference/x.tif) proje köküne göre mutlak yola çevirir."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_sequence_meta(root) -> dict:
    """Sekans klasöründeki meta.yaml (yoksa boş sözlük). Tanınan anahtarlar:
      ground_elevation_m : sabit zemin yüksekliği (m, deniz seviyesi)
      start_s, end_s     : (video) yalnız bu zaman aralığı işlenir (saniye)
      sample_fps         : (video) varsayılan örnekleme hızı (--sample-fps verilmezse)
      mask_boxes         : anahtar noktaların atılacağı oranlı kutular [[x0, y0, x1, y1], ...]
                           (yazı, filigran); verilirse Earth Studio atıf kutusunun yerine kullanılır
      mask_until_s       : (isteğe bağlı) kutu başına süre: [t0, t1, ...] (s); kutu yalnız t < t_i iken
                           uygulanır (ör. videonun başındaki başlık yazısı). null = her zaman
      roi                : kullanılacak oranlı bölge [x0, y0, x1, y1]; kare bu bölgeye kırpılır (ör. eğik
                           çekimde ufku ve uzak bölgeyi atıp yere yakın alt kısmı kullanmak için).
                           mask_boxes kırpılmamış kareye göre verilir.
      source             : bilgi amaçlı (ör. video adresi, çeken)
    """
    if root is None:
        return {}
    meta_path = Path(root) / "meta.yaml"
    if not meta_path.exists():
        return {}
    with open(meta_path, encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}
    return meta if isinstance(meta, dict) else {}


def sequence_ground_override(seq) -> float | None:
    """Sekans klasöründeki meta.yaml'da `ground_elevation_m` varsa o değer, yoksa None."""
    meta = load_sequence_meta(getattr(seq, "root", None))
    if meta.get("ground_elevation_m") is not None:
        return float(meta["ground_elevation_m"])
    return None


def ground_elevation_m(cfg: dict, seq=None) -> float:
    """Earth Studio sekansı için SABİT zemin yüksekliği (m, deniz seviyesine göre).

    Earth Studio irtifası deniz seviyesine göredir; AGL = irtifa - zemin. Sekansın meta.yaml'ındaki
    `ground_elevation_m`, yoksa alan ayarındaki değer. Kare başına DEM'den okumak için
    uavgeo.geo.dem.GroundModel kullanılır (04_localize bunu kullanır).
    """
    v = sequence_ground_override(seq)
    return v if v is not None else float(cfg["sources"]["earth_studio"]["ground_elevation_m"])
