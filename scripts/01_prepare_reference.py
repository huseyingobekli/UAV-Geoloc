"""
Adım 1 — Referans haritayı hazırla
==================================

QGIS'ten alınan ana haritadan (configs/default.yaml -> paths.reference_full)
kampüs kesitini (area.campus_extent_utm) keser ve geliştirmede kullanılacak
referans haritayı yazar (paths.reference_map).

Ana harita SİLİNMEZ: göl kıyısı, tarım arazisi ve yerleşim içerdiği için
ileride farklı arazi tipleri ve "tüm haritada arama" deneylerinde kullanılacak.

Çıktı GeoTIFF:
  - Kayıpsız sıkıştırma (DEFLATE), 512x512 karo yapısı, önizleme piramitleri
    (QGIS'te hızlı açılır, kod parça parça okuyabilir)
  - Piksel ızgarası ana haritayla birebir hizalı (yeniden örnekleme yok)

Not: Kampüs haritası QGIS'ten doğrudan (ayrıca yeniden örneklenerek) alındıysa piksel
ızgarası ana haritayla hizalı OLMAZ. Bu durumda iki haritanın chunk'ları/öznitelikleri
birebir karşılaştırılamaz; "tüm haritada arama" deneyinde bunu göz önünde bulundur.

--repack modu
    QGIS'ten gelen dosya genelde sıkıştırmasız, şerit (strip) yapılı ve piramitsizdir.
    Bu mod, pikselleri DEĞİŞTİRMEDEN kampüs haritasını 512x512 döşemeli, DEFLATE
    sıkıştırmalı ve önizleme piramitli olarak yeniden yazar (chunk okuma hızlanır).
    Orijinal dosya <ad>.orig.tif olarak saklanır.

Çalıştırma:
    python scripts/01_prepare_reference.py                # ana haritadan kes
    python scripts/01_prepare_reference.py --repack       # mevcut kampüs haritasını yeniden paketle
    python scripts/01_prepare_reference.py --config configs/default.yaml

Çıktılar:
    data/reference/sau_esentepe_campus.tif
    outputs/reference_preview.png   (UTM ızgaralı önizleme)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from uavgeo.config import PROJECT_ROOT as ROOT
from uavgeo.config import load_config, project_path

# Döşemeli + kayıpsız sıkıştırmalı GeoTIFF ayarları (hem kesme hem --repack kullanır)
TILED_PROFILE = dict(
    driver="GTiff", compress="deflate", predictor=2, zlevel=6,
    tiled=True, blockxsize=512, blockysize=512,
    photometric="RGB", interleave="pixel", BIGTIFF="IF_SAFER",
)
OVERVIEWS = [2, 4, 8, 16]


def repack(path: Path) -> None:
    """Haritayı pikselleri değiştirmeden döşemeli/sıkıştırmalı/piramitli olarak yeniden yazar."""
    if not path.exists():
        raise FileNotFoundError(f"Harita bulunamadı: {path}")
    backup = path.with_suffix(".orig.tif")
    tmp = path.with_suffix(".repack.tmp.tif")

    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"En az 3 bant (RGB) bekleniyordu, {src.count} bant var.")
        data = src.read(indexes=[1, 2, 3])
        profile = src.profile.copy()
        tags = src.tags()
    profile.update(count=3, dtype="uint8", **TILED_PROFILE)
    profile.pop("nodata", None)

    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data)
        dst.build_overviews(OVERVIEWS, Resampling.average)
        dst.update_tags(**{**tags, "note": "--repack: döşemeli/DEFLATE/piramitli, pikseller değişmedi"})

    # Doğrulama: pikseller ve coğrafi referans birebir aynı mı?
    with rasterio.open(tmp) as a, rasterio.open(path) as b:
        same = (a.crs == b.crs and a.transform == b.transform
                and np.array_equal(a.read(indexes=[1, 2, 3]), data))
    if not same:
        tmp.unlink()
        raise RuntimeError("Yeniden paketlenen dosya orijinalle aynı değil; işlem iptal edildi.")

    old_mb = path.stat().st_size / 1024**2
    if backup.exists():
        backup.unlink()
    path.rename(backup)
    tmp.rename(path)
    print(f"Yeniden paketlendi: {path.name}  ({old_mb:.1f} MB -> {path.stat().st_size / 1024**2:.1f} MB)")
    print(f"  Döşeme 512x512, DEFLATE, piramitler {OVERVIEWS}. Pikseller ve koordinatlar doğrulandı.")
    print(f"  Orijinal: {backup.name}  (her şey yolundaysa silebilirsin)")


def snapped_window(src, xmin, xmax, ymin, ymax) -> Window:
    """İstenen UTM kutusunu, ana haritanın piksel ızgarasına oturan tam sayılı bir pencereye çevirir.
    Kutu en yakın piksel sınırına dışa doğru yuvarlanır, sonra haritanın sınırlarına kırpılır."""
    inv = ~src.transform
    c0, r0 = inv * (xmin, ymax)  # sol üst
    c1, r1 = inv * (xmax, ymin)  # sağ alt
    col0, row0 = max(0, math.floor(c0)), max(0, math.floor(r0))
    col1, row1 = min(src.width, math.ceil(c1)), min(src.height, math.ceil(r1))
    if col1 <= col0 or row1 <= row0:
        raise ValueError("Kampüs kutusu ana haritanın dışında kalıyor. campus_extent_utm değerlerini kontrol et.")
    return Window(col0, row0, col1 - col0, row1 - row0)


def save_preview(path_tif: Path, path_png: Path, grid_m: int = 250, max_px: int = 1600) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with rasterio.open(path_tif) as src:
        f = max(1, math.ceil(max(src.width, src.height) / max_px))
        img = src.read(out_shape=(src.count, src.height // f, src.width // f),
                       resampling=Resampling.average)[:3].transpose(1, 2, 0)
        b = src.bounds

    fig, ax = plt.subplots(figsize=(11, 11 * (b.top - b.bottom) / (b.right - b.left)))
    ax.imshow(img, extent=[b.left, b.right, b.bottom, b.top])
    for x in np.arange(math.ceil(b.left / grid_m) * grid_m, b.right, grid_m):
        ax.axvline(x, color="yellow", lw=0.6, alpha=0.7)
    for y in np.arange(math.ceil(b.bottom / grid_m) * grid_m, b.top, grid_m):
        ax.axhline(y, color="yellow", lw=0.6, alpha=0.7)
    ax.set_xlim(b.left, b.right)
    ax.set_ylim(b.bottom, b.top)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=8)
    ax.set_title(f"{path_tif.name} | UTM 36N | sarı ızgara: {grid_m} m", fontsize=11)
    plt.tight_layout()
    path_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_png, dpi=100)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ana haritadan kampüs referans haritasını keser.")
    ap.add_argument("--config", default=None, help="Ayar dosyası (varsayılan: configs/default.yaml)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Var olan kampüs haritasının üzerine yaz (QGIS'ten doğrudan aldıysan KULLANMA)")
    ap.add_argument("--repack", action="store_true",
                    help="Kesme yapma; mevcut kampüs haritasını döşemeli/sıkıştırmalı/piramitli yeniden yaz")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src_path = project_path(cfg["paths"]["reference_full"])
    dst_path = project_path(cfg["paths"]["reference_map"])
    preview_path = project_path(cfg["paths"]["outputs_dir"]) / "reference_preview.png"

    if args.repack:
        repack(dst_path)
        save_preview(dst_path, preview_path)
        print(f"  Önizleme : {preview_path.relative_to(ROOT)}")
        return
    xmin, xmax, ymin, ymax = cfg["area"]["campus_extent_utm"]
    expected_crs = cfg["area"]["crs_metric"]

    if not src_path.exists():
        raise FileNotFoundError(f"Ana harita bulunamadı: {src_path}")
    if dst_path.exists() and not args.overwrite:
        print(f"{dst_path.name} zaten var; üzerine yazılmadı. (QGIS'ten doğrudan aldıysan bu script'e gerek yok.)\n"
              "Yine de ana haritadan yeniden kesmek istersen: --overwrite")
        return

    with rasterio.open(src_path) as src:
        # --- Doğrulamalar ---
        if src.crs is None or src.crs.to_string() != expected_crs:
            raise ValueError(f"Ana haritanın CRS'i {src.crs}, beklenen {expected_crs}. QGIS'te EPSG:32636 ile dışa aktar.")
        if abs(src.res[0] - src.res[1]) > 1e-9:
            raise ValueError(f"Piksel kare değil: {src.res}")
        if src.count < 3:
            raise ValueError(f"En az 3 bant (RGB) bekleniyordu, {src.count} bant var.")

        print(f"Ana harita : {src_path.name}")
        print(f"  CRS      : {src.crs}  |  GSD: {src.res[0]:.3f} m/piksel")
        print(f"  Boyut    : {src.width} x {src.height} px  "
              f"({src.width * src.res[0] / 1000:.2f} x {src.height * src.res[1] / 1000:.2f} km)")

        win = snapped_window(src, xmin, xmax, ymin, ymax)
        data = src.read(indexes=[1, 2, 3], window=win)
        transform = window_transform(win, src.transform)

        profile = src.profile.copy()
        profile.update(
            count=3, dtype="uint8",
            width=int(win.width), height=int(win.height), transform=transform,
            **TILED_PROFILE,
        )
        profile.pop("nodata", None)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data)
        dst.build_overviews(OVERVIEWS, Resampling.average)
        dst.update_tags(source=str(src_path.name), note="Kampüs kesiti, piksel ızgarası ana haritayla hizalı")

    with rasterio.open(dst_path) as out:
        b = out.bounds
        size_mb = dst_path.stat().st_size / 1024**2
        print(f"\nKampüs haritası: {dst_path.relative_to(ROOT)}")
        print(f"  Boyut    : {out.width} x {out.height} px  "
              f"({(b.right - b.left) / 1000:.2f} x {(b.top - b.bottom) / 1000:.2f} km)  |  {size_mb:.1f} MB")
        print(f"  Kapsam   : xmin={b.left:.2f}, xmax={b.right:.2f}, ymin={b.bottom:.2f}, ymax={b.top:.2f}")
        print("  (Kapsam, piksel ızgarasına oturması için istenen kutudan en fazla 1 piksel farklı olabilir.)")

    save_preview(dst_path, preview_path)
    print(f"  Önizleme : {preview_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
