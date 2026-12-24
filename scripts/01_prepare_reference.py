"""
Adım 1 — Referans haritayı hazırla
==================================

QGIS'ten alınan ana haritadan (configs/default.yaml -> paths.reference_full)
alanın kesitini (area.extent_utm) keser ve geliştirmede kullanılacak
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
    python scripts/01_prepare_reference.py --config configs/sakarya.yaml --repack   # Sakarya haritası
    python scripts/01_prepare_reference.py --config configs/sakarya.yaml --reproject  # yanlış CRS'te alındıysa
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


def _rel(p: Path) -> Path:
    """Proje içindeyse göreli yol (kısa çıktı), değilse olduğu gibi."""
    try:
        return p.relative_to(ROOT)
    except ValueError:
        return p


STRIP_ROWS = 1024   # yeniden paketlemede bir seferde okunan satır sayısı (şehir haritası ~1,5 GB)


def check_export(path: Path, cfg: dict) -> list[str]:
    """QGIS çıktısını alan ayarıyla karşılaştırır: CRS, piksel boyutu ve kapsam (area.extent_utm)."""
    area = cfg["area"]
    want = area.get("extent_utm")
    warns = []
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_string() != area["crs_metric"]:
            warns.append(f"CRS {src.crs}, beklenen {area['crs_metric']} (QGIS'te proje CRS'ini ayarla "
                         "ya da --reproject ile dönüştür)")
        if abs(src.res[0] - src.res[1]) > 1e-6:
            warns.append(f"piksel kare değil: {src.res}")
        gsd_want = area.get("gsd_m")
        if gsd_want and abs(src.res[0] - gsd_want) > 0.005:
            warns.append(f"piksel boyutu {src.res[0]:.4f} m, beklenen {gsd_want} m")
        if want:
            xmin, xmax, ymin, ymax = want
            b = src.bounds
            d = max(abs(b.left - xmin), abs(b.right - xmax), abs(b.bottom - ymin), abs(b.top - ymax))
            if d > 2 * src.res[0]:
                warns.append(f"kapsam beklenenden {d:.1f} m farklı: E {b.left:.1f}-{b.right:.1f}, "
                             f"N {b.bottom:.1f}-{b.top:.1f} (beklenen {want})")
        print(f"  Dosya    : {path.name} | {src.width} x {src.height} px | {src.res[0]:.4f} m/px | {src.crs}")
    return warns


def crop_window(src, extent_utm) -> Window | None:
    """Harita istenen kapsamdan büyükse ve piksel ızgarası kapsamla hizalıysa, kapsamın tam sayılı
    penceresi (kayıpsız kırpma). Kırpmaya gerek yoksa ya da ızgara hizalı değilse None.
    QGIS 'Convert map to raster' çıktıyı karo boyutunun katına yuvarlayıp sağa/alta taşırabiliyor."""
    if not extent_utm:
        return None
    xmin, xmax, ymin, ymax = extent_utm
    inv = ~src.transform
    c0, r0 = inv * (xmin, ymax)
    c1, r1 = inv * (xmax, ymin)
    if max(abs(v - round(v)) for v in (c0, r0, c1, r1)) > 1e-3:
        return None                                          # hizalı değil: kırpma yeniden örnekleme ister
    c0, r0, c1, r1 = (int(round(v)) for v in (c0, r0, c1, r1))
    if c0 < 0 or r0 < 0 or c1 > src.width or r1 > src.height:
        return None                                          # kapsam haritadan taşıyor
    if (c0, r0, c1, r1) == (0, 0, src.width, src.height):
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def repack(path: Path, extent_utm=None) -> None:
    """Haritayı pikselleri değiştirmeden döşemeli/sıkıştırmalı/piramitli olarak yeniden yazar.
    Büyük haritalar (şehir ölçeği) için şerit şerit okunur/yazılır/doğrulanır; tamamı belleğe alınmaz.
    extent_utm verilirse ve harita ondan büyükse (ızgara hizalıyken) kapsama kayıpsız kırpılır."""
    if not path.exists():
        raise FileNotFoundError(f"Harita bulunamadı: {path}")
    backup = path.with_suffix(".orig.tif")
    tmp = path.with_suffix(".repack.tmp.tif")

    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"En az 3 bant (RGB) bekleniyordu, {src.count} bant var.")
        crop = crop_window(src, extent_utm)
        full = Window(0, 0, src.width, src.height)
        crop = crop or full
        profile = src.profile.copy()
        tags = src.tags()
        width, height = int(crop.width), int(crop.height)
        profile.update(count=3, dtype="uint8", width=width, height=height,
                       transform=window_transform(crop, src.transform), **TILED_PROFILE)
        profile.pop("nodata", None)
        if crop != full:
            print(f"  Kırpma   : {src.width} x {src.height} -> {width} x {height} px "
                  f"(area.extent_utm; ızgara hizalı, yeniden örnekleme yok)")
        with rasterio.open(tmp, "w", **profile) as dst:
            for r0 in range(0, height, STRIP_ROWS):
                win = Window(0, r0, width, min(STRIP_ROWS, height - r0))
                swin = Window(crop.col_off, crop.row_off + r0, width, win.height)
                dst.write(src.read(indexes=[1, 2, 3], window=swin), window=win)
            dst.build_overviews(OVERVIEWS, Resampling.average)
            dst.update_tags(**{**tags, "note": "--repack: döşemeli/DEFLATE/piramitli, pikseller değişmedi"})

    # Doğrulama: pikseller ve coğrafi referans birebir aynı mı? (şerit şerit)
    with rasterio.open(tmp) as a, rasterio.open(path) as b:
        same = a.crs == b.crs and a.transform == window_transform(crop, b.transform)
        for r0 in range(0, height, STRIP_ROWS):
            if not same:
                break
            win = Window(0, r0, width, min(STRIP_ROWS, height - r0))
            swin = Window(crop.col_off, crop.row_off + r0, width, win.height)
            same = np.array_equal(a.read(indexes=[1, 2, 3], window=win), b.read(indexes=[1, 2, 3], window=swin))
    if not same:
        tmp.unlink()
        raise RuntimeError("Yeniden paketlenen dosya orijinalle aynı değil; işlem iptal edildi.")

    old_mb = path.stat().st_size / 1024**2
    if backup.exists():
        backup.unlink()
    try:
        path.rename(backup)
    except PermissionError as e:
        raise PermissionError(f"{path.name} başka bir programda açık (QGIS katmanı?). Yeni dosya hazır: {tmp.name}. "
                              f"Programı kapatıp {path.name} -> {backup.name}, {tmp.name} -> {path.name} "
                              "olarak yeniden adlandır ya da komutu tekrar çalıştır.") from e
    tmp.rename(path)
    print(f"Yeniden paketlendi: {path.name}  ({old_mb:.1f} MB -> {path.stat().st_size / 1024**2:.1f} MB)")
    print(f"  Döşeme 512x512, DEFLATE, piramitler {OVERVIEWS}. Pikseller ve koordinatlar doğrulandı.")
    print(f"  Orijinal: {backup.name}  (her şey yolundaysa silebilirsin)")


def reproject_to_area(path: Path, cfg: dict, resampling: str = "cubic") -> Path:
    """QGIS çıktısı yanlış CRS'te (ör. proje CRS'i EPSG:3857 kaldıysa) ise haritayı alanın UTM
    kapsamına (area.extent_utm) ve piksel boyutuna (area.gsd_m) yeniden örnekler.

    Orijinal dosya silinmez: <ad>.<EPSG>.tif olarak saklanır; yeni harita <ad>.tif olarak döşemeli,
    sıkıştırmalı ve piramitli yazılır (ayrıca --repack gerekmez). Şerit şerit işlenir.
    Not: QGIS de XYZ katmanını (Web Mercator karoları) UTM'ye çizerken aynı yeniden örneklemeyi yapar.
    """
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    area = cfg["area"]
    xmin, xmax, ymin, ymax = area["extent_utm"]
    gsd = float(area["gsd_m"])
    width, height = int(round((xmax - xmin) / gsd)), int(round((ymax - ymin) / gsd))
    dst_crs = area["crs_metric"]
    with rasterio.open(path) as src:
        src_crs = src.crs.to_string() if src.crs else "bilinmiyor"
    if src_crs == dst_crs:
        raise ValueError(f"{path.name} zaten {dst_crs}; yeniden örneklemeye gerek yok (--repack yeterli).")
    keep = path.with_name(f"{path.stem}.{src_crs.replace(':', '')}{path.suffix}")
    if keep.exists():
        raise FileExistsError(f"{keep.name} zaten var; üzerine yazılmadı. Kontrol edip sil ya da taşı.")
    tmp = path.with_suffix(".reproject.tmp.tif")
    transform = from_origin(xmin, ymax, gsd, gsd)
    profile = dict(width=width, height=height, count=3, dtype="uint8", crs=dst_crs, transform=transform,
                   **TILED_PROFILE)
    with rasterio.open(path) as src, WarpedVRT(src, crs=dst_crs, transform=transform, width=width, height=height,
                                               resampling=Resampling[resampling]) as vrt:
        with rasterio.open(tmp, "w", **profile) as dst:
            for r0 in range(0, height, STRIP_ROWS):
                win = Window(0, r0, width, min(STRIP_ROWS, height - r0))
                dst.write(vrt.read(indexes=[1, 2, 3], window=win), window=win)
            dst.build_overviews(OVERVIEWS, Resampling.average)
            dst.update_tags(source=keep.name, note=f"{src_crs} -> {dst_crs}, {gsd} m/px, {resampling}")
    # Yeni dosya hazır: önce orijinal kenara alınır, sonra yeni dosya yerine konur. Dosya başka bir
    # programda (ör. QGIS'te katman olarak) açıksa Windows yeniden adlandırmaya izin vermez.
    try:
        path.rename(keep)
    except PermissionError as e:
        raise PermissionError(f"{path.name} başka bir programda açık (QGIS katmanı?). Kapatıp tekrar çalıştır. "
                              f"Hazırlanan dosya: {tmp.name}") from e
    aux = path.with_name(path.name + ".aux.xml")
    if aux.exists():
        aux.rename(keep.with_name(keep.name + ".aux.xml"))
    tmp.rename(path)
    print(f"  Orijinal : {keep.name} olarak saklandı ({src_crs})")
    print(f"Yeniden örneklendi: {src_crs} -> {dst_crs} | {width} x {height} px | {gsd} m/px | {resampling}")
    print(f"  {path.name}: {path.stat().st_size / 1024**2:.1f} MB (döşemeli, DEFLATE, piramitli)")
    return keep


def snapped_window(src, xmin, xmax, ymin, ymax) -> Window:
    """İstenen UTM kutusunu, ana haritanın piksel ızgarasına oturan tam sayılı bir pencereye çevirir.
    Kutu en yakın piksel sınırına dışa doğru yuvarlanır, sonra haritanın sınırlarına kırpılır."""
    inv = ~src.transform
    c0, r0 = inv * (xmin, ymax)  # sol üst
    c1, r1 = inv * (xmax, ymin)  # sağ alt
    col0, row0 = max(0, math.floor(c0)), max(0, math.floor(r0))
    col1, row1 = min(src.width, math.ceil(c1)), min(src.height, math.ceil(r1))
    if col1 <= col0 or row1 <= row0:
        raise ValueError("Kesilecek kutu ana haritanın dışında kalıyor. area.extent_utm değerlerini kontrol et.")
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
    ap.add_argument("--reproject", action="store_true",
                    help="Harita yanlış CRS'teyse (ör. EPSG:3857) area.extent_utm ve gsd_m'ye yeniden örnekle")
    ap.add_argument("--resampling", default="cubic", help="--reproject örnekleme yöntemi (cubic, bilinear, average...)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src_path = project_path(cfg["paths"]["reference_full"]) if cfg["paths"].get("reference_full") else None
    dst_path = project_path(cfg["paths"]["reference_map"])
    preview_path = project_path(cfg["paths"]["outputs_dir"]) / "reference_preview.png"

    print(f"Alan     : {cfg['area']['name']}  ({cfg['_config_path']})")
    if args.reproject:
        reproject_to_area(dst_path, cfg, args.resampling)
        warns = check_export(dst_path, cfg)
        for w in warns:
            print(f"  UYARI    : {w}")
        save_preview(dst_path, preview_path, grid_m=cfg["area"].get("preview_grid_m", 250))
        print(f"  Önizleme : {_rel(preview_path)}")
        return
    if args.repack:
        warns = check_export(dst_path, cfg)
        for w in warns:
            print(f"  UYARI    : {w}")
        repack(dst_path, cfg["area"].get("extent_utm"))
        save_preview(dst_path, preview_path, grid_m=cfg["area"].get("preview_grid_m", 250))
        print(f"  Önizleme : {_rel(preview_path)}")
        return
    if not cfg["paths"].get("reference_full"):
        print("Bu alanda kesilecek ana harita yok (paths.reference_full boş). QGIS'ten alınan haritayı\n"
              f"{_rel(dst_path)} olarak kaydedip --repack ile çalıştır.")
        return
    xmin, xmax, ymin, ymax = cfg["area"]["extent_utm"]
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
        print(f"\nReferans harita: {_rel(dst_path)}")
        print(f"  Boyut    : {out.width} x {out.height} px  "
              f"({(b.right - b.left) / 1000:.2f} x {(b.top - b.bottom) / 1000:.2f} km)  |  {size_mb:.1f} MB")
        print(f"  Kapsam   : xmin={b.left:.2f}, xmax={b.right:.2f}, ymin={b.bottom:.2f}, ymax={b.top:.2f}")
        print("  (Kapsam, piksel ızgarasına oturması için istenen kutudan en fazla 1 piksel farklı olabilir.)")

    save_preview(dst_path, preview_path)
    print(f"  Önizleme : {_rel(preview_path)}")


if __name__ == "__main__":
    main()
