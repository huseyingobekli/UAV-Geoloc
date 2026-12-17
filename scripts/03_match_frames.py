"""
Adım 3 — İlk eşleme denemesi (Aşama 7 + 8 + 9, "kâhin" arama ile)
==================================================================

Earth Studio karelerini referans haritayla SuperPoint + LightGlue ile eşler, MAGSAC++ ile
homografi bulur ve karenin merkezini haritaya izdüşürerek enlem/boylam tahmin eder.
Tahmin, camera.json'daki gerçek konumla karşılaştırılır (metre cinsinden hata).

ÖNEMLİ: Kaba arama (Aşama 6) henüz yok. Bu yüzden harita penceresi gerçek konumun
etrafından alınır ("kâhin" arama). Bu deney yalnızca şunu ölçer: "Doğru bölge
bilinirse ince eşleme kareyi kaç metre hatayla yerleştirebiliyor?"

Ölçek: Karenin yerden yüksekliği (AGL) bilinmiyor (Earth Studio irtifası deniz seviyesine
göre olabilir). Bu yüzden birkaç AGL adayı denenir; en çok inlier vereni seçilir. Bulunan
homografiden gerçek ölçek, oradan da AGL tahmini çıkar.

Çalıştırma:
    python scripts/03_match_frames.py                         # es_01, her 20. kare
    python scripts/03_match_frames.py --frames 0,100,200
    python scripts/03_match_frames.py --step 5 --no-figures

Çıktılar:
    outputs/<sekans>_match/frame_XXX.png   kare | harita penceresi + izdüşüm
    outputs/<sekans>_match/results.csv     kare başına sonuçlar
"""

from __future__ import annotations

import argparse
import csv
import sys
import time

import cv2
import numpy as np

from uavgeo.config import load_config, project_path
from uavgeo.geo import GeoReference
from uavgeo.sources import EarthStudioSequence

# Earth Studio atıf yazısı (sağ alt köşe) -> bu bölgedeki eşleşmeler atılır.
# Oranlar kare boyutuna göre: x > 0.85 W ve y > 0.88 H
ATTRIBUTION_BOX = (0.85, 0.88)


def read_map_window(raster_path, cx: float, cy: float, size: int) -> tuple[np.ndarray, int, int]:
    """Harita pikseli (cx, cy) merkezli size x size RGB pencere. Harita dışı siyah doldurulur.
    Döndürür: (görüntü, x0, y0) — pencerenin sol üst köşesinin harita pikseli."""
    import rasterio
    from rasterio.windows import Window

    x0 = int(round(cx - size / 2))
    y0 = int(round(cy - size / 2))
    with rasterio.open(raster_path) as src:
        data = src.read(indexes=[1, 2, 3], window=Window(x0, y0, size, size), boundless=True, fill_value=0)
    return np.ascontiguousarray(data.transpose(1, 2, 0)), x0, y0


def to_tensor(img_rgb: np.ndarray, device):
    import torch

    return torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).to(device)


def main() -> int:
    ap = argparse.ArgumentParser(description="Earth Studio karelerini haritayla eşler (kâhin arama).")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seq", default="es_01", help="data/sequences altındaki sekans adı")
    ap.add_argument("--frames", default=None, help="Virgülle kare indeksleri, ör. 0,100,200")
    ap.add_argument("--step", type=int, default=20, help="--frames yoksa her N. kare")
    ap.add_argument("--window-m", type=float, default=500.0, help="Harita penceresi kenarı (metre)")
    ap.add_argument("--agl", default="100,150,200,250,300,400",
                    help="Denenecek yerden yükseklik adayları (m)")
    ap.add_argument("--max-kp", type=int, default=2048, help="SuperPoint en fazla anahtar nokta")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    import torch
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import rbd

    cfg = load_config(args.config)
    raster_path = project_path(cfg["paths"]["reference_map"])
    seq_dir = project_path(cfg["paths"]["sequences_dir"]) / args.seq
    out_dir = project_path(cfg["paths"]["outputs_dir"]) / f"{args.seq}_match"
    out_dir.mkdir(parents=True, exist_ok=True)
    thr = float(cfg["verification"]["reproj_threshold_px"])
    min_inl = int(cfg["verification"]["min_inliers"])

    georef = GeoReference.from_raster(raster_path)
    seq = EarthStudioSequence(seq_dir)
    agls = [float(a) for a in args.agl.split(",")]
    idxs = ([int(i) for i in args.frames.split(",")] if args.frames
            else list(range(0, len(seq), args.step)))

    dev_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_cfg != "cpu" and torch.cuda.is_available()) else "cpu")
    extractor = SuperPoint(max_num_keypoints=args.max_kp).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)

    win = int(round(args.window_m / georef.gsd))
    print(f"Sekans   : {seq.name} | {len(seq)} kare | {seq.width}x{seq.height} | "
          f"FOV {seq.frames[0].gt.fov_vertical_deg:.0f}° dikey / {seq.fov_horizontal_deg:.1f}° yatay")
    print(f"Harita   : {raster_path.name} | {georef.gsd:.3f} m/px | pencere {win} px = {args.window_m:.0f} m")
    print(f"Cihaz    : {device.type} | AGL adayları: {agls} m | eşik {thr} px, min inlier {min_inl}")
    print("-" * 100)
    print(f"{'kare':>5} {'AGL*':>5} {'eşleşme':>8} {'inlier':>7} {'hata (m)':>9} {'AGL tahm.':>10} {'durum':>8} {'ms':>6}")

    rows = []
    for i in idxs:
        fr = seq[i]
        t0 = time.perf_counter()
        img = seq.read_rgb(i)
        H0, W0 = img.shape[:2]

        # Gerçek konum -> harita pikseli -> harita penceresi
        gt_e, gt_n = georef.latlon_to_map(fr.gt.lat, fr.gt.lon)
        gx, gy = georef.map_to_pixel(gt_e, gt_n)
        crop, x0, y0 = read_map_window(raster_path, float(gx), float(gy), win)

        with torch.inference_mode():
            f_map = extractor.extract(to_tensor(crop, device), resize=None)

        best = None
        for agl in agls:
            scale = seq.gsd_at_agl(agl, i) / georef.gsd          # kare pikseli -> harita pikseli
            w, h = max(32, int(round(W0 * scale))), max(32, int(round(H0 * scale)))
            small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            with torch.inference_mode():
                f_fr = extractor.extract(to_tensor(small, device), resize=None)
                m = matcher({"image0": f_fr, "image1": f_map})
            a, b, mm = rbd(f_fr), rbd(f_map), rbd(m)
            matches = mm["matches"].cpu().numpy()
            if len(matches) < 4:
                cand = dict(agl=agl, scale=scale, n_match=len(matches), inliers=0, H=None)
            else:
                p0 = a["keypoints"][matches[:, 0]].cpu().numpy()
                p1 = b["keypoints"][matches[:, 1]].cpu().numpy()
                # Atıf yazısı bölgesindeki eşleşmeleri at
                keep = ~((p0[:, 0] > ATTRIBUTION_BOX[0] * w) & (p0[:, 1] > ATTRIBUTION_BOX[1] * h))
                p0, p1 = p0[keep], p1[keep]
                H, mask = (cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, thr, maxIters=10000, confidence=0.999)
                           if len(p0) >= 4 else (None, None))
                inl = int(mask.sum()) if mask is not None else 0
                cand = dict(agl=agl, scale=scale, n_match=len(p0), inliers=inl, H=H,
                            p0=p0, p1=p1, mask=mask, small=small)
            if best is None or cand["inliers"] > best["inliers"]:
                best = cand

        ms = (time.perf_counter() - t0) * 1000
        row = dict(frame=i, gt_lat=fr.gt.lat, gt_lon=fr.gt.lon, agl_candidate=best["agl"],
                   matches=best["n_match"], inliers=best["inliers"], ms=round(ms, 1))
        ok = best["H"] is not None and best["inliers"] >= min_inl
        if best["H"] is not None:
            H = best["H"]
            sw, sh = best["small"].shape[1], best["small"].shape[0]
            c = cv2.perspectiveTransform(np.float32([[[(sw - 1) / 2, (sh - 1) / 2]]]), H)[0, 0]
            px, py = c[0] + x0, c[1] + y0                           # harita pikseli
            pe, pn = georef.pixel_to_map(px, py)
            plat, plon = georef.map_to_latlon(pe, pn)
            err = float(np.hypot(pe - gt_e, pn - gt_n))
            s = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))      # harita px / küçültülmüş kare px
            agl_est = seq.agl_from_gsd(s * seq.gsd_at_agl(best["agl"], i), i)
            row.update(pred_lat=float(plat), pred_lon=float(plon), error_m=round(err, 2),
                       agl_est=round(agl_est, 1))
        else:
            err, agl_est = float("nan"), float("nan")
            row.update(pred_lat="", pred_lon="", error_m="", agl_est="")
        row["status"] = "OK" if ok else "ZAYIF"
        rows.append(row)
        print(f"{i:>5} {best['agl']:>5.0f} {best['n_match']:>8} {best['inliers']:>7} "
              f"{err:>9.2f} {agl_est:>10.1f} {row['status']:>8} {ms:>6.0f}")

        if not args.no_figures and best["H"] is not None:
            save_figure(out_dir / f"frame_{i:03d}.png", best, crop, gx - x0, gy - y0, i, err)

    # Özet
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    errs = np.array([r["error_m"] for r in rows if r["status"] == "OK"], dtype=float)
    print("-" * 100)
    print(f"Başarılı : {len(errs)}/{len(rows)} kare (inlier >= {min_inl})")
    if len(errs):
        print(f"Hata (m) : ortalama {errs.mean():.2f} | medyan {np.median(errs):.2f} | "
              f"maks {errs.max():.2f} | <5 m: {np.mean(errs < 5) * 100:.0f}% | <10 m: {np.mean(errs < 10) * 100:.0f}%")
        agl_e = np.array([r["agl_est"] for r in rows if r["status"] == "OK"], dtype=float)
        print(f"AGL tahm.: medyan {np.median(agl_e):.0f} m (kamera irtifası {seq[0].gt.altitude_m:.0f} m -> "
              f"zemin ~{seq[0].gt.altitude_m - np.median(agl_e):.0f} m)")
    print(f"Çıktılar : {out_dir}")
    return 0


def save_figure(path, best, crop, gt_x, gt_y, idx, err):
    """Sol: küçültülmüş kare + inlier'lar; sağ: harita penceresi + karenin izdüşümü."""
    small = best["small"].copy()
    m = crop.copy()
    H, mask = best["H"], best["mask"].ravel().astype(bool)
    sh, sw = small.shape[:2]

    # Karenin sınırını haritaya izdüşür
    corners = np.float32([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]]).reshape(-1, 1, 2)
    poly = cv2.perspectiveTransform(corners, H).astype(np.int32)
    cv2.polylines(m, [poly], True, (0, 255, 0), 2)
    c = cv2.perspectiveTransform(np.float32([[[(sw - 1) / 2, (sh - 1) / 2]]]), H)[0, 0]
    cv2.circle(m, (int(c[0]), int(c[1])), 6, (0, 120, 255), -1)                  # tahmin: mavi
    g = (int(round(gt_x)), int(round(gt_y)))
    cv2.drawMarker(m, g, (255, 0, 0), cv2.MARKER_CROSS, 18, 2)                    # gerçek: kırmızı

    # Kareyi haritanın yüksekliğine büyüt (görsel için) ve inlier'ları çiz
    k = m.shape[0] / sh * 0.5
    big = cv2.resize(small, (int(sw * k), int(sh * k)), interpolation=cv2.INTER_CUBIC)
    for p in best["p0"][mask]:
        cv2.circle(big, (int(p[0] * k), int(p[1] * k)), 3, (0, 255, 0), -1)
    for p in best["p1"][mask]:
        cv2.circle(m, (int(p[0]), int(p[1])), 2, (255, 255, 0), -1)

    canvas = np.full((m.shape[0], big.shape[1] + 10 + m.shape[1], 3), 255, np.uint8)
    canvas[: big.shape[0], : big.shape[1]] = big
    canvas[:, big.shape[1] + 10:] = m
    txt = f"kare {idx} | inlier {int(mask.sum())} | hata {err:.1f} m | yesil: kare izdusumu, mavi: tahmin, kirmizi: gercek"
    cv2.putText(canvas, txt, (8, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    sys.exit(main())
