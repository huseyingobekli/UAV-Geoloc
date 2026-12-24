"""Çoklu alan ayarı testleri: `extends` birleştirmesi, sekans bazlı zemin yüksekliği, kapsamdan harita
referansı ve haritanın bir bölgesini okuma. Çalıştırma:  python -m pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uavgeo.config import PROJECT_ROOT, ground_elevation_m, load_config
from uavgeo.geo import GeoReference
from uavgeo.mapdb import read_region_rgb


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_extends_deep_merge(tmp_path):
    _write(tmp_path / "base.yaml", "a: {x: 1, y: [1, 2]}\nb: 3\nc: {d: {e: 1, f: 2}}\n")
    child = _write(tmp_path / "child.yaml", "extends: base.yaml\na: {y: [9]}\nc: {d: {f: 5}}\n")
    cfg = load_config(child)
    assert cfg["a"] == {"x": 1, "y": [9]}          # liste değiştirilir, sözlük birleştirilir
    assert cfg["b"] == 3
    assert cfg["c"] == {"d": {"e": 1, "f": 5}}
    assert "extends" not in cfg
    assert cfg["_config_path"] == str(child)


def test_extends_cycle(tmp_path):
    _write(tmp_path / "a.yaml", "extends: b.yaml\n")
    _write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ValueError, match="döngüsel"):
        load_config(tmp_path / "a.yaml")


def test_env_var_selects_config(tmp_path, monkeypatch):
    p = _write(tmp_path / "x.yaml", "area: {name: deneme}\n")
    monkeypatch.setenv("UAVGEO_CONFIG", str(p))
    assert load_config()["area"]["name"] == "deneme"
    assert load_config(PROJECT_ROOT / "configs" / "default.yaml")["area"]["name"] == "sau_esentepe"


def test_project_configs():
    campus = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    sak = load_config(PROJECT_ROOT / "configs" / "sakarya.yaml")
    assert sak["area"]["name"] == "sakarya"
    # Ortak ayarlar devralınır, alana özgü olanlar ayrışır
    assert sak["matching"] == campus["matching"] and sak["fusion"] == campus["fusion"]
    assert sak["paths"]["cache_dir"] != campus["paths"]["cache_dir"]
    assert sak["paths"]["outputs_dir"] != campus["paths"]["outputs_dir"]
    # Kapsam 0,45 m'de tam piksel ve chunk adımının (256 px) katı; kampüs kutusu içinde kalıyor
    xmin, xmax, ymin, ymax = sak["area"]["extent_utm"]
    for span in (xmax - xmin, ymax - ymin):
        px = span / sak["area"]["gsd_m"]
        assert abs(px - round(px)) < 1e-6 and round(px) % 256 == 0
    cx0, cx1, cy0, cy1 = campus["area"]["extent_utm"]
    assert xmin <= cx0 and cx1 <= xmax and ymin <= cy0 and cy1 <= ymax


class _Seq:
    def __init__(self, root):
        self.root = root


def test_ground_elevation_from_meta(tmp_path):
    cfg = {"sources": {"earth_studio": {"ground_elevation_m": 35}}}
    assert ground_elevation_m(cfg) == 35.0
    assert ground_elevation_m(cfg, _Seq(tmp_path)) == 35.0                    # meta.yaml yok
    _write(tmp_path / "meta.yaml", "source: google_earth_studio\n")
    assert ground_elevation_m(cfg, _Seq(tmp_path)) == 35.0                    # anahtar yok
    _write(tmp_path / "meta.yaml", "ground_elevation_m: 215\n")
    assert ground_elevation_m(cfg, _Seq(tmp_path)) == 215.0


def test_georef_from_extent():
    g = GeoReference.from_extent([272900, 282922.4, 4511000, 4521022.4], 0.45, "EPSG:32636")
    assert (g.width, g.height) == (22272, 22272)
    assert np.allclose(g.bounds, (272900, 4511000, 282922.4, 4521022.4))
    lat, lon = g.map_to_latlon(280880, 4517646)
    assert abs(lat - 40.7806) < 1e-3 and abs(lon - 30.4033) < 1e-3


def test_read_region_rgb(tmp_path):
    path = tmp_path / "m.tif"
    data = np.random.default_rng(1).integers(0, 255, size=(3, 300, 400), dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", width=400, height=300, count=3, dtype="uint8",
                       crs="EPSG:32636", transform=from_origin(274000, 4514000, 0.5, 0.5)) as dst:
        dst.write(data)
    full = read_region_rgb(path, 10, 20, 50, 40)
    assert full.shape == (40, 50, 3)
    assert np.array_equal(full, data[:, 20:60, 10:60].transpose(1, 2, 0))
    small = read_region_rgb(path, 0, 0, 400, 300, out_w=100, out_h=75)
    assert small.shape == (75, 100, 3)
    # Harita dışına taşan pencere sınırlara kırpılır
    assert read_region_rgb(path, 380, 290, 50, 50).shape == (10, 20, 3)
