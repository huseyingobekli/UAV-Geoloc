"""
Adım 2 — Chunk veritabanı
=========================

Alanın referans haritasını (paths.reference_map) örtüşen chunk'lara böler.
Her chunk için kimlik, ızgara konumu, piksel penceresi, UTM sınırları,
merkezin enlem/boylamı, 8 komşusu ve bir doku skoru kaydedilir.

Çalıştırma:
    python scripts/02_build_chunks.py
    python scripts/02_build_chunks.py --size 256 --overlap 0.5     # deney için farklı boyut
    python scripts/02_build_chunks.py --config configs/sakarya.yaml  # başka bir alan

Çıktılar (ör. size=512, overlap=0.5):
    data/cache/chunks_s512_o50.sqlite     chunk veritabanı
    outputs/chunks_s512_o50.geojson       QGIS'te haritanın üzerine sürükle-bırak
    outputs/chunks_s512_o50.png           ızgara + doku skoru + örnek chunk görseli
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from uavgeo.config import load_config, project_path
from uavgeo.geo import GeoReference
from uavgeo.mapdb import (
    build_chunk_grid,
    build_meta,
    compute_texture_scores,
    db_name,
    load_chunks_sqlite,
    read_chunk_rgb,
    read_overview_rgb,
    save_chunks_geojson,
    save_chunks_sqlite,
)


def sanity_checks(georef: GeoReference, chunks) -> list[str]:
    """Izgaranın tutarlılığını kontrol eder; sorun varsa mesaj listesi döndürür."""
    problems = []

    # 1) Her piksel en az bir chunk tarafından kapsanıyor mu? Izgara satır x sütun çarpımı olduğu için
    #    iki eksende ayrı ayrı bakmak yeter (şehir haritasında 22 000² piksellik maske gerekmez).
    for axis, length, key in (("x", georef.width, "px_x0"), ("y", georef.height, "px_y0")):
        cover = np.zeros(length, dtype=bool)
        for start in {getattr(ch, key) for ch in chunks}:
            cover[start:start + chunks[0].px_size] = True
        if not cover.all():
            problems.append(f"{axis} ekseninde {int((~cover).sum())} piksel hiçbir chunk'a girmiyor")

    # 2) Komşuluk simetrik mi?
    nb = {c.id: set(c.neighbors) for c in chunks}
    if any(a not in nb[b] for a in nb for b in nb[a]):
        problems.append("komşuluk simetrik değil")

    # 3) Chunk merkezleri: enlem/boylam -> piksel -> beklenen merkez (gidiş-dönüş)
    lat = np.array([c.center_lat for c in chunks])
    lon = np.array([c.center_lon for c in chunks])
    x, y = georef.latlon_to_pixel(lat, lon)
    ex = np.array([c.px_x0 + c.px_size / 2 - 0.5 for c in chunks])
    ey = np.array([c.px_y0 + c.px_size / 2 - 0.5 for c in chunks])
    err = float(np.max(np.hypot(x - ex, y - ey)))
    if err > 1e-3:
        problems.append(f"merkez gidiş-dönüş hatası {err:.4f} px")
    return problems


def save_figure(path, raster_path, georef, chunks, meta, example_id: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    factor = max(1, int(np.ceil(max(georef.width, georef.height) / 1400)))
    ov = read_overview_rgb(raster_path, factor)
    xmin, ymin, xmax, ymax = georef.bounds
    ex = chunks[example_id]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 8.6), gridspec_kw={"width_ratios": [1.35, 1]})

    # --- Sol: harita + chunk merkezleri (doku skoru) + örnek chunk ve komşuları
    ax.imshow(ov, extent=[xmin, xmax, ymin, ymax])
    ce = [c.center_e for c in chunks]
    cn = [c.center_n for c in chunks]
    tex = [c.texture for c in chunks]
    # Nokta boyutu chunk sayısına göre küçülür (kampüs 256, şehir ~7 400 chunk)
    ms = 22 * min(1.0, 256 / len(chunks)) ** 0.5
    sc = ax.scatter(ce, cn, c=tex, cmap="viridis", s=ms, edgecolors="white", linewidths=0.4 if ms > 6 else 0)
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("Doku skoru (düşük = az detay)", fontsize=9)

    for nid in ex.neighbors:
        n = chunks[nid]
        ax.add_patch(Rectangle((n.utm_xmin, n.utm_ymin), n.utm_xmax - n.utm_xmin, n.utm_ymax - n.utm_ymin,
                               fill=False, ec="orange", lw=1.0, ls="--"))
        ax.text(n.center_e, n.center_n + 22, str(nid), color="orange", fontsize=8, ha="center", weight="bold")
    ax.add_patch(Rectangle((ex.utm_xmin, ex.utm_ymin), ex.utm_xmax - ex.utm_xmin, ex.utm_ymax - ex.utm_ymin,
                           fill=False, ec="red", lw=2.2))
    ax.text(ex.center_e, ex.center_n - 40, f"#{ex.id}", color="red", fontsize=11, ha="center", weight="bold")

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=8)
    ax.set_title(
        f"{meta['grid_rows']}x{meta['grid_cols']} = {meta['n_chunks']} chunk  |  "
        f"{meta['chunk_size_px']} px = {meta['chunk_size_m']:.0f} m  |  "
        f"örtüşme %{meta['overlap'] * 100:.0f} (adım {meta['stride_px'] * georef.gsd:.0f} m)\n"
        "Noktalar: chunk merkezleri  •  kırmızı: örnek chunk  •  turuncu: 8 komşusu",
        fontsize=10)

    # --- Sağ: örnek chunk'ın kendisi (tam çözünürlük)
    img = read_chunk_rgb(raster_path, ex)
    ax2.imshow(img)
    ax2.set_title(
        f"Chunk #{ex.id} (satır {ex.grid_row}, sütun {ex.grid_col})  |  doku {ex.texture:.1f}\n"
        f"merkez: {ex.center_lat:.6f}, {ex.center_lon:.6f}  |  "
        f"E {ex.center_e:.1f}, N {ex.center_n:.1f}",
        fontsize=10)
    ax2.set_xlabel("piksel (x)", fontsize=8)
    ax2.set_ylabel("piksel (y)", fontsize=8)
    ax2.tick_params(labelsize=8)

    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=100)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Referans haritadan chunk veritabanı oluşturur.")
    ap.add_argument("--config", default=None, help="Ayar dosyası (varsayılan: configs/default.yaml)")
    ap.add_argument("--size", type=int, default=None, help="Chunk boyutu, piksel (ayarı geçersiz kılar)")
    ap.add_argument("--overlap", type=float, default=None, help="Örtüşme oranı 0-1 (ayarı geçersiz kılar)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    size = args.size or cfg["chunking"]["size_px"]
    overlap = cfg["chunking"]["overlap"] if args.overlap is None else args.overlap
    raster_path = project_path(cfg["paths"]["reference_map"])
    if not raster_path.exists():
        print(f"HATA: Referans harita bulunamadı: {raster_path}\n"
              "Adım 1'deki QGIS dışa aktarımını kontrol et (paths.reference_map).")
        return 1

    t0 = time.perf_counter()
    georef = GeoReference.from_raster(raster_path)
    if georef.crs != cfg["area"]["crs_metric"]:
        print(f"HATA: Haritanın CRS'i {georef.crs}, beklenen {cfg['area']['crs_metric']}.")
        return 1
    xmin, ymin, xmax, ymax = georef.bounds
    print(f"Alan     : {cfg['area']['name']}  ({cfg['_config_path']})")
    print(f"Harita   : {raster_path.name}  |  {georef.width} x {georef.height} px  |  "
          f"{georef.gsd:.3f} m/piksel  |  {georef.crs}")
    print(f"Kapsam   : E {xmin:.1f} – {xmax:.1f}, N {ymin:.1f} – {ymax:.1f}  "
          f"({(xmax - xmin) / 1000:.2f} x {(ymax - ymin) / 1000:.2f} km)")

    chunks = build_chunk_grid(georef, size, overlap)
    compute_texture_scores(raster_path, chunks)
    meta = build_meta(raster_path, georef, size, overlap, chunks)

    problems = sanity_checks(georef, chunks)

    name = db_name(size, overlap)
    db_path = project_path(cfg["paths"]["cache_dir"]) / f"{name}.sqlite"
    geojson_path = project_path(cfg["paths"]["outputs_dir"]) / f"{name}.geojson"
    fig_path = project_path(cfg["paths"]["outputs_dir"]) / f"{name}.png"

    save_chunks_sqlite(db_path, chunks, meta)
    save_chunks_geojson(geojson_path, chunks, georef)

    # Kaydedileni geri okuyup karşılaştır (kayıt/yükleme doğrulaması)
    meta2, chunks2 = load_chunks_sqlite(db_path)
    if len(chunks2) != len(chunks) or not all(a.same_as(b) for a, b in zip(chunks, chunks2)):
        problems.append("SQLite'tan geri okunan chunk'lar farklı")
    if meta2 != meta:
        problems.append("SQLite'tan geri okunan meta veri farklı")

    # Örnek chunk: ayardaki referans noktaya (area.center_name) en yakın chunk
    ref_name = cfg["area"].get("center_name", "referans nokta")
    ex_e, ex_n = georef.latlon_to_map(cfg["area"]["center_lat"], cfg["area"]["center_lon"])
    example_id = min(chunks, key=lambda c: (c.center_e - ex_e) ** 2 + (c.center_n - ex_n) ** 2).id
    save_figure(fig_path, raster_path, georef, chunks, meta, example_id)

    tex = np.array([c.texture for c in chunks])
    low = sorted(chunks, key=lambda c: c.texture)[:5]
    print(f"\nChunk    : {meta['grid_rows']} x {meta['grid_cols']} = {meta['n_chunks']}  |  "
          f"{size} px = {meta['chunk_size_m']:.1f} m  |  örtüşme %{overlap * 100:.0f}  |  "
          f"adım {meta['stride_px']} px = {meta['stride_px'] * georef.gsd:.1f} m")
    print(f"Doku     : min {tex.min():.1f}, medyan {np.median(tex):.1f}, maks {tex.max():.1f}  |  "
          f"en düşük 5: {', '.join(f'#{c.id}' for c in low)}")
    print(f"Örnek    : chunk #{example_id} ({ref_name} en yakın), komşular {chunks[example_id].neighbors}")
    print(f"\nVeritabanı : {db_path}")
    print(f"GeoJSON    : {geojson_path}")
    print(f"Görsel     : {fig_path}")
    print(f"Süre       : {time.perf_counter() - t0:.1f} s")

    if problems:
        print("\nKONTROL HATALARI:\n  - " + "\n  - ".join(problems))
        return 1
    print("\nKontroller: tüm pikseller kapsanıyor, komşuluk simetrik, koordinat gidiş-dönüşü tutarlı, "
          "veritabanı doğru okunuyor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
