"""
Deney — Literatür yöntemleriyle (baseline) karşılaştırma
========================================================

Aynı uçuşlarda, aynı karelerde ve aynı ön işlemeyle (harita ölçeğine getirme + pusulayla kuzeye
hizalama, atıf yazısı maskesi) şu yöntemler kare kare konum üretir:

  B1  vo_only        Yalnız görsel odometri (KLT, ölü hesap). Başlangıç konumu ve yönü GERÇEK değerden
                     verilir (en iyi durum); sonra harita kullanılmaz.  [Lucas-Kanade 1981, Shi-Tomasi 1994]
  B1b vo_compass     B1 + pusula güncellemesi (yön kayması yok, yalnız konum kayar).
  B2  retrieval      Yalnız görüntü getirme (görsel yer tanıma): DINOv2 küresel tanımlayıcısıyla en benzer
                     chunk'ın merkezi konum sayılır.  [NetVLAD / AnyLoc ailesi; tanımlayıcı DINOv2]
  B3  sift_ransac    Klasik öznitelik: SIFT + Lowe oran testi (0,8) + RANSAC homografi, DINOv2'nin
                     ilk K adayı üzerinde.  [Lowe 2004, Fischler-Bolles 1981]
  B3b orb_ransac     B3'ün ORB'li hâli.  [Rublee vd. 2011]
  B4  ncc            Şablon eşleme: kare, küçültülmüş haritanın TAMAMINDA normalize çapraz korelasyonla
                     aranır.  [Conte ve Doherty 2009 tarzı]
  O1  ours_single    Önerilen harita eşleme modülü tek başına: DINOv2 top-K + SuperPoint + LightGlue +
                     MAGSAC++, her kare bağımsız (takip ve EKF kapalı).
  O2  ours_full      Önerilen sistemin tamamı (takip + odometri + EKF): 04_localize.py'nin results.csv'si.

Kabul kuralı (B3, B3b, O1): en az `verification.min_inliers` (30) inlier. B2 ve B4 her karede konum
verir (güven ölçüsü yok). Ortak ölçüt: TÜM kareler içinde hatası 10 m'nin altında olanların oranı
(konum vermeyen kare başarısız sayılır).

Çalıştırma:
    python scripts/05_baselines.py --seq B,C
    python scripts/05_baselines.py --config configs/sakarya.yaml --seq R001
Çıktılar:
    outputs/baselines/<sekans>.csv      kare x yöntem satırları
    outputs/baselines/<sekans>_ozet.csv yöntem başına özet
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time

import cv2
import numpy as np

from uavgeo.config import load_config, project_path
from uavgeo.fusion import PoseEKF
from uavgeo.geo import GeoReference
from uavgeo.geo.dem import GroundModel
from uavgeo.mapdb import db_name, load_chunks_sqlite, read_chunk_rgb, read_overview_rgb
from uavgeo.mapdb.features import load_or_build_global, load_or_build_local
from uavgeo.matching import SPLGMatcher
from uavgeo.pipeline import Localizer
from uavgeo.preprocess import attribution_mask, resize_mask, rotate_image, scale_to_map, wrap_deg
from uavgeo.retrieval import DinoRetriever
from uavgeo.sources import open_sequence
from uavgeo.vo import KLTOdometry

METHODS = ["vo_only", "vo_compass", "retrieval", "sift_ransac", "orb_ransac", "ncc", "ours_single", "ours_full"]


def classic_match(det, norm, img_a, mask_a, img_b, ratio=0.8, thr=5.0):
    """Klasik eşleme: dedektör + en yakın 2 komşu + oran testi + RANSAC homografi. (H, inlier sayısı)."""
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
    ka, da = det.detectAndCompute(ga, (mask_a > 0).astype(np.uint8) * 255)
    kb, db = det.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    bf = cv2.BFMatcher(norm)
    good = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < 8:
        return None, 0
    p0 = np.float32([ka[m.queryIdx].pt for m in good])
    p1 = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, thr, maxIters=5000)
    return (H, int(inl.sum())) if H is not None else (None, 0)


def inscribed_square(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Döndürülmüş karenin geçerli bölgesinin içinde kalan merkez kare (NCC şablonu)."""
    h, w = img.shape[:2]
    ys, xs = np.nonzero(valid)
    side = int(min(xs.max() - xs.min(), ys.max() - ys.min()) / math.sqrt(2) * 0.95)
    cy, cx = int(ys.mean()), int(xs.mean())
    y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
    return img[y0:y0 + side, x0:x0 + side], (x0 + side / 2.0, y0 + side / 2.0)


def summarize(rows: list[dict], method: str, n_frames: int) -> dict:
    e = np.array([r["err_m"] for r in rows if r["method"] == method and r["err_m"] != ""], float)
    t = np.array([r["ms"] for r in rows if r["method"] == method and r["ms"] != ""], float)
    return dict(method=method, n=n_frames, output=len(e), output_pct=round(100 * len(e) / max(n_frames, 1), 1),
                median_m=round(float(np.median(e)), 2) if len(e) else "",
                p95_m=round(float(np.percentile(e, 95)), 2) if len(e) else "",
                max_m=round(float(e.max()), 2) if len(e) else "",
                within10_pct=round(100 * float((e < 10).sum()) / max(n_frames, 1), 1),
                within25_pct=round(100 * float((e < 25).sum()) / max(n_frames, 1), 1),
                ms=round(float(t.mean()), 1) if len(t) else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seq", required=True, help="Virgülle ayrılmış sekans adları (gerçek konumu olan)")
    ap.add_argument("--step", type=int, default=2, help="Kare başına yöntemlerde her N. kare (odometri hepsini kullanır)")
    ap.add_argument("--ncc-factor", type=int, default=4, help="NCC için harita küçültme katı")
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    methods = args.methods.split(",")
    raster = project_path(cfg["paths"]["reference_map"])
    cache = project_path(cfg["paths"]["cache_dir"])
    georef = GeoReference.from_raster(raster)
    name = db_name(cfg["chunking"]["size_px"], cfg["chunking"]["overlap"])
    meta, chunks = load_chunks_sqlite(cache / f"{name}.sqlite")
    rcfg, fcfg, vcfg = cfg["retrieval"], cfg["fusion"], cfg["verification"]
    min_inl, top_k = int(vcfg["min_inliers"]), int(rcfg["top_k"])
    es_cfg = cfg["sources"]["earth_studio"]
    out_dir = project_path("outputs/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    matcher = SPLGMatcher(int(cfg["matching"]["max_keypoints"]), cfg.get("device", "auto"))
    tag = {"reference_sha256": meta["reference_sha256"], "n_chunks": len(chunks), "chunk_size_px": meta["chunk_size_px"]}
    lf = load_or_build_local(cache / f"{name}_superpoint{cfg['matching']['max_keypoints']}.pt", raster, chunks, matcher,
                             {**tag, "extractor": "superpoint", "max_kp": int(cfg["matching"]["max_keypoints"])})
    ret = DinoRetriever(rcfg["model"], matcher.device)
    G = load_or_build_global(cache / f"{name}_{rcfg['model']}.pt", raster, chunks, ret,
                             {**tag, "model": rcfg["model"], "max_side": ret.max_side})
    loc = Localizer(matcher, chunks, lf, ret, G, top_k=top_k, tracking=False, method=vcfg["method"],
                    threshold_px=float(vcfg["reproj_threshold_px"]), min_inliers=min_inl, track_early_stop=None)
    sift = cv2.SIFT_create(nfeatures=4000)
    orb = cv2.ORB_create(nfeatures=4000)
    chunk_cache: dict[int, np.ndarray] = {}
    ncc_map = None
    if "ncc" in methods:
        t0 = time.perf_counter()
        ncc_map = cv2.cvtColor(read_overview_rgb(raster, args.ncc_factor), cv2.COLOR_RGB2GRAY)
        print(f"NCC haritası: {ncc_map.shape[1]}x{ncc_map.shape[0]} px ({georef.gsd * args.ncc_factor:.2f} m/px), "
              f"{time.perf_counter() - t0:.1f} s")

    def chunk_rgb(cid):
        if cid not in chunk_cache:
            chunk_cache[cid] = read_chunk_rgb(raster, chunks[cid])
        return chunk_cache[cid]

    for seq_name in args.seq.split(","):
        seq = open_sequence(project_path(cfg["paths"]["sequences_dir"]) / seq_name)
        xmin, ymin, xmax, ymax = georef.bounds
        (la0, la1), (lo0, lo1) = (sorted(v) for v in zip(georef.map_to_latlon(xmin, ymin), georef.map_to_latlon(xmax, ymax)))
        ground = GroundModel(cfg, seq, (la0, lo0, la1, lo1))
        rows: list[dict] = []
        n = len(seq)
        per_frame = list(range(0, n, args.step))
        print(f"\n=== {seq_name}: {n} kare, kare başına yöntemler {len(per_frame)} karede ===")

        # --- B1 / B1b: yalnız odometri (bütün kareler)
        if "vo_only" in methods or "vo_compass" in methods:
            for meth in [m for m in ("vo_only", "vo_compass") if m in methods]:
                vo = KLTOdometry(work_width=int(fcfg["vo_work_width"]))
                ekf = PoseEKF(vo_rel_sigma=float(fcfg["vo_rel_sigma"]), vo_abs_sigma_m=float(fcfg["vo_abs_sigma_m"]),
                              vo_yaw_sigma_deg=float(fcfg["vo_yaw_sigma_deg"]))
                for i in range(n):
                    fr = seq[i]
                    img = seq.read_rgb(i)
                    valid = attribution_mask(*img.shape[:2], es_cfg["attribution_box"])
                    agl = fr.gt.altitude_m - ground.at(fr.gt.lat, fr.gt.lon)
                    gsd = seq.gsd_at_agl(agl, i)
                    ge, gn = georef.latlon_to_map(fr.gt.lat, fr.gt.lon)
                    t1 = time.perf_counter()
                    kv = vo.step(img, valid)
                    if i == 0:
                        ekf.init(float(ge), float(gn), fr.gt.heading_deg, 1.0, 1.0)
                    else:
                        if kv.ok:
                            ekf.predict(kv.d_right_px * gsd, -kv.d_down_px * gsd, kv.dyaw_deg)
                        else:
                            ekf.predict(None, None, None)
                        if meth == "vo_compass":
                            ekf.update_compass(fr.gt.heading_deg, 2.0)
                    e, nn = ekf.position
                    if i in per_frame:
                        rows.append(dict(frame=i, method=meth, err_m=round(float(np.hypot(e - ge, nn - gn)), 2),
                                         inliers="", ms=round((time.perf_counter() - t1) * 1000, 1)))
            print("  B1 odometri bitti")

        # --- Kare başına yöntemler
        for k, i in enumerate(per_frame):
            fr = seq[i]
            img = seq.read_rgb(i)
            valid = attribution_mask(*img.shape[:2], es_cfg["attribution_box"])
            agl = fr.gt.altitude_m - ground.at(fr.gt.lat, fr.gt.lon)
            gsd = seq.gsd_at_agl(agl, i)
            yaw = fr.gt.heading_deg                       # pusula (tüm yöntemlere aynı)
            ge, gn = georef.latlon_to_map(fr.gt.lat, fr.gt.lon)
            small, _ = scale_to_map(img, gsd, georef.gsd)
            svalid = resize_mask(valid, small.shape[:2])
            rot, vrot, M = rotate_image(small, wrap_deg(-yaw), svalid)
            cx, cy = (small.shape[1] - 1) / 2.0, (small.shape[0] - 1) / 2.0
            crot = M @ np.array([cx, cy, 1.0])            # kare merkezinin döndürülmüş görünümdeki yeri

            def err_from_H(H, cid, pt=crot):
                c = H @ np.array([pt[0], pt[1], 1.0])
                ch = chunks[cid]
                pe, pn = georef.pixel_to_map(c[0] / c[2] + ch.px_x0, c[1] / c[2] + ch.px_y0)
                return float(np.hypot(pe - ge, pn - gn))

            sims = None
            if any(m in methods for m in ("retrieval", "sift_ransac", "orb_ransac")):
                t1 = time.perf_counter()
                sims = G @ ret.describe(rot)
                order = np.argsort(-sims)
                t_ret = (time.perf_counter() - t1) * 1000
            if "retrieval" in methods:
                c0 = chunks[int(order[0])]
                rows.append(dict(frame=i, method="retrieval",
                                 err_m=round(float(np.hypot(c0.center_e - ge, c0.center_n - gn)), 2),
                                 inliers="", ms=round(t_ret, 1)))
            for meth, det, norm in (("sift_ransac", sift, cv2.NORM_L2), ("orb_ransac", orb, cv2.NORM_HAMMING)):
                if meth not in methods:
                    continue
                t1 = time.perf_counter()
                best = (None, 0, -1)
                for cid in order[:top_k]:
                    H, ni = classic_match(det, norm, rot, vrot, chunk_rgb(int(cid)))
                    if ni > best[1]:
                        best = (H, ni, int(cid))
                ms = (time.perf_counter() - t1) * 1000 + t_ret
                ok = best[0] is not None and best[1] >= min_inl
                rows.append(dict(frame=i, method=meth, err_m=round(err_from_H(best[0], best[2]), 2) if ok else "",
                                 inliers=best[1], ms=round(ms, 1)))
            if "ncc" in methods:
                t1 = time.perf_counter()
                f = args.ncc_factor
                tpl_rgb, (tx, ty) = inscribed_square(rot, vrot)
                tpl = cv2.cvtColor(cv2.resize(tpl_rgb, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_RGB2GRAY)
                res = cv2.matchTemplate(ncc_map, tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, (bx, by) = cv2.minMaxLoc(res)
                # şablonun merkezi = kare merkezinin döndürülmüş görünümdeki yeri + (crot - şablon merkezi)
                px = (bx + tpl.shape[1] / 2.0) * f + (crot[0] - tx)
                py = (by + tpl.shape[0] / 2.0) * f + (crot[1] - ty)
                pe, pn = georef.pixel_to_map(px, py)
                rows.append(dict(frame=i, method="ncc", err_m=round(float(np.hypot(pe - ge, pn - gn)), 2),
                                 inliers=round(float(score), 3), ms=round((time.perf_counter() - t1) * 1000, 1)))
            if "ours_single" in methods:
                t1 = time.perf_counter()
                loc.reset()
                r = loc.localize(small, svalid, yaw)
                ms = (time.perf_counter() - t1) * 1000
                err = ""
                if r.ok and r.H is not None:
                    c = r.H @ np.array([cx, cy, 1.0])
                    ch = chunks[r.chunk_id]
                    pe, pn = georef.pixel_to_map(c[0] / c[2] + ch.px_x0, c[1] / c[2] + ch.px_y0)
                    err = round(float(np.hypot(pe - ge, pn - gn)), 2)
                rows.append(dict(frame=i, method="ours_single", err_m=err, inliers=r.result.n_inliers, ms=round(ms, 1)))
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(per_frame)} kare")

        # --- O2: önerilen sistemin tamamı (04_localize.py çıktısı)
        if "ours_full" in methods:
            p = project_path(cfg["paths"]["outputs_dir"]) / f"{seq_name}_localize" / "results.csv"
            if p.exists():
                full = {int(r["frame"]): r for r in csv.DictReader(open(p, encoding="utf-8"))}
                for i in per_frame:
                    r = full.get(i)
                    if r is not None:
                        rows.append(dict(frame=i, method="ours_full", err_m=r["fused_err_m"], inliers=r["inliers"],
                                         ms=r.get("ms", "")))
            else:
                print(f"  UYARI: {p} yok, ours_full atlandı (önce 04_localize.py --seq {seq_name})")

        with open(out_dir / f"{seq_name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["frame", "method", "err_m", "inliers", "ms"])
            w.writeheader()
            w.writerows(rows)
        summ = [summarize(rows, m, len(per_frame)) for m in methods]
        with open(out_dir / f"{seq_name}_ozet.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summ[0].keys()))
            w.writeheader()
            w.writerows(summ)
        print(f"{'yöntem':<13} {'çıktı %':>8} {'medyan m':>9} {'p95 m':>8} {'maks m':>8} {'<10 m %':>8} {'<25 m %':>8} {'ms':>8}")
        for s in summ:
            print(f"{s['method']:<13} {s['output_pct']:>8} {s['median_m']!s:>9} {s['p95_m']!s:>8} {s['max_m']!s:>8} "
                  f"{s['within10_pct']:>8} {s['within25_pct']:>8} {s['ms']!s:>8}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
