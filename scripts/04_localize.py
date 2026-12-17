"""
Adım 4 — GPS'siz konumlandırma (Aşama 3 + 5 + 6 + 7 + 8 + 9 + 10 + 11)
=======================================================================

Her kare için gerçek konumu KULLANMADAN:
  1. Ön işleme: kare, irtifa "sensörü" ile harita ölçeğine getirilir; atıf yazısı maskelenir;
     pusula yönüyle (ya da yön taramasıyla) kuzeye hizalanır.
  2. Görsel odometri (KLT): önceki kareye göre hareket -> EKF tahmin adımı.
  3. Harita eşlemesi (her `match_every` karede bir ya da belirsizlik büyüyünce):
       - kaba arama: global (DINOv2 top-K) ya da takip (EKF konumuna en yakın chunk + 8 komşu)
       - ince eşleme: SuperPoint + LightGlue, MAGSAC++ doğrulama
       -> EKF güncellemesi (Mahalanobis kapısı yanlış eşlemeleri reddeder)
  4. Çıktı: her kare için füzyon konumu + belirsizliği (σ); ayrıca ham harita eşlemesi sonucu.
camera.json'daki gerçek konum YALNIZCA sonunda hatayı ölçmek için okunur.

Yön kaynağı (configs/default.yaml -> heading.mode):
  compass : yön sensörden gelir. Earth Studio'da "pusula" = camera.json'dan çözülen gerçek yön
            (+ benzetim açısı, + istenirse gürültü).
  search  : pusula yok; global aramada açılar taranır, sonra yön EKF/homografiden izlenir.

Döndürme benzetimi (--sim-yaw): Kamera tam aşağı baktığı için, kamerayı ψ kadar döndürmek
kareyi ψ kadar döndürmekle aynıdır. Böylece yeni render almadan yön dayanıklılığı test edilir.

Çalıştırma:
    python scripts/04_localize.py                               # es_01, tüm kareler, füzyon açık
    python scripts/04_localize.py --seq C --match-every 5       # eşleme 5 karede bir (hızlı)
    python scripts/04_localize.py --no-fusion                   # yalnız harita eşlemesi (eski davranış)
    python scripts/04_localize.py --seq B --no-tracking
    python scripts/04_localize.py --sim-yaw sweep --heading search   # uçuş boyunca 360° dönüş, pusulasız
    python scripts/04_localize.py --seq videos/video1 --sample-fps 10   # video (+ telemetri .json)
    python scripts/04_localize.py --seq C --match-every 5 --live        # canlı izleme penceresi (sunum)

Çıktılar:
    outputs/<sekans>_localize[_<etiket>]/results.csv
    outputs/<sekans>_localize[_<etiket>]/trajectory.png
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

from uavgeo.config import load_config, project_path
from uavgeo.fusion import PoseEKF, map_fix_sigma_m
from uavgeo.geo import GeoReference
from uavgeo.mapdb import db_name, load_chunks_sqlite, read_overview_rgb
from uavgeo.mapdb.features import load_or_build_global, load_or_build_local
from uavgeo.matching import SPLGMatcher
from uavgeo.pipeline import Localizer
from uavgeo.preprocess import attribution_mask, resize_mask, rotate_image, scale_to_map, wrap_deg
from uavgeo.preprocess.rectify import camera_matrix, camera_rotation, rectify
from uavgeo.retrieval import DinoRetriever
from uavgeo.sources import open_sequence
from uavgeo.vo import GroundOdometry, KLTOdometry

CHI2_2D_95 = 2.4477      # 2B normal dağılımda %95 güven yarıçapı = 2.45 σ


def sim_yaw_for(spec: str | None, i: int, n: int) -> float:
    """Benzetim: i. karede kameraya eklenen dönüş (derece)."""
    if spec is None:
        return 0.0
    if spec == "sweep":                  # uçuş boyunca bir tam tur
        return 360.0 * i / max(1, n - 1)
    return float(spec)


def main() -> int:
    ap = argparse.ArgumentParser(description="GPS'siz konumlandırma: arama + eşleme + odometri + EKF.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seq", default="es_01")
    ap.add_argument("--frames", default=None, help="Virgülle kare indeksleri (varsayılan: hepsi)")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--sample-fps", type=float, default=None,
                    help="Video kaynaklarında örnekleme hızı (ör. 5: saniyede 5 kare işlenir)")
    ap.add_argument("--method", choices=["dinov2", "brute"], default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--no-tracking", action="store_true")
    ap.add_argument("--heading", choices=["compass", "search"], default=None, help="Yön kaynağı")
    ap.add_argument("--sim-yaw", default=None, help="Benzetim: ek kamera dönüşü (derece) ya da 'sweep'")
    ap.add_argument("--compass-noise", type=float, default=None, help="Pusula gürültüsü std (derece)")
    ap.add_argument("--no-fusion", action="store_true", help="Odometri + EKF kapalı (yalnız harita eşlemesi)")
    ap.add_argument("--match-every", type=int, default=None, help="Harita eşlemesi her N karede bir")
    ap.add_argument("--no-rectify", action="store_true",
                    help="Perspektif düzeltme kapalı (kamera tam aşağı bakıyor varsayılır)")
    ap.add_argument("--no-telemetry", action="store_true",
                    help="Telemetrisiz: irtifa/yön/eğim/görüş açısı OKUNMAZ (ölçek ve yön görüntüden bulunur; "
                         "kamera dik varsayılır). JSON varsa yalnızca enlem/boylamı hatayı ölçmek için kullanılır.")
    ap.add_argument("--tag", default=None, help="Çıktı klasörü etiketi")
    ap.add_argument("--live", action="store_true",
                    help="Canlı izleme penceresi (sunum için). SPACE duraklat, F tam ekran, Q çık")
    ap.add_argument("--record", default=None, help="Canlı pencereyi bu .mp4 dosyasına da kaydet (--live ile)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rcfg, hcfg, fcfg, xcfg = cfg["retrieval"], cfg["heading"], cfg["fusion"], cfg["rectify"]
    tcfg = cfg["telemetry_free"]
    seq = open_sequence(project_path(cfg["paths"]["sequences_dir"]) / args.seq, args.sample_fps)
    has_gt = seq[0].gt is not None
    no_tel = args.no_telemetry or not has_gt
    do_rectify = bool(xcfg["enabled"]) and not args.no_rectify and not no_tel
    method = args.method or rcfg["method"]
    heading_mode = "search" if no_tel else (args.heading or hcfg["mode"])
    noise = float(hcfg["compass_noise_deg"] if args.compass_noise is None else args.compass_noise)
    fusion = bool(fcfg["enabled"]) and not args.no_fusion
    match_every = max(1, args.match_every or int(fcfg["match_every"])) if fusion else 1
    es_cfg = cfg["sources"]["earth_studio"]
    max_kp = int(cfg["matching"]["max_keypoints"])
    rng = np.random.default_rng(int(cfg["project"]["seed"]))

    raster_path = project_path(cfg["paths"]["reference_map"])
    cache_dir = project_path(cfg["paths"]["cache_dir"])
    tag = args.tag or "_".join(x for x in (
        "global" if args.no_tracking else "",
        f"yaw{args.sim_yaw}" if args.sim_yaw else "",
        heading_mode if heading_mode != "compass" else "",
        f"noise{noise:g}" if noise else "",
        "nofusion" if not fusion else "",
        "norect" if (not do_rectify and not no_tel) else "",
        f"every{match_every}" if match_every > 1 else "",
        "notel" if no_tel else "") if x)
    if args.sample_fps:
        tag = "_".join(x for x in (tag, f"fps{args.sample_fps:g}") if x)
    seq_name = Path(args.seq).name
    out_dir = project_path(cfg["paths"]["outputs_dir"]) / (f"{seq_name}_localize" + (f"_{tag}" if tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    georef = GeoReference.from_raster(raster_path)
    name = db_name(cfg["chunking"]["size_px"], cfg["chunking"]["overlap"])
    db_path = cache_dir / f"{name}.sqlite"
    if not db_path.exists():
        print(f"HATA: {db_path} yok. Önce: python scripts/02_build_chunks.py")
        return 1
    meta, chunks = load_chunks_sqlite(db_path)
    if no_tel:
        print("Telemetri: YOK -> ölçek (m/piksel) ilk eşlemede taranır, sonra homografi + odometriyle izlenir; "
              "yön taranır; kamera dik varsayılır." + ("" if has_gt else " Gerçek konum yok: yalnızca görsel değerlendirme."))
    if getattr(seq, "step", 1) > 1 or hasattr(seq, "video_path"):
        print(f"Video    : {seq.video_path.name} | {seq.source_fps:g} fps -> {seq.frame_rate:g} fps örnekleme "
              f"(her {seq.step}. kare) | {len(seq)} kare")
    idxs = ([int(i) for i in args.frames.split(",")] if args.frames
            else list(range(0, len(seq), args.step)))

    # --- Modeller ve chunk önbelleği (Aşama 3)
    matcher = SPLGMatcher(max_kp, cfg.get("device", "auto"))
    base_tag = {"reference_sha256": meta["reference_sha256"], "n_chunks": len(chunks),
                "chunk_size_px": meta["chunk_size_px"]}
    t0 = time.perf_counter()
    local_feats = load_or_build_local(cache_dir / f"{name}_superpoint{max_kp}.pt", raster_path, chunks,
                                      matcher, {**base_tag, "extractor": "superpoint", "max_kp": max_kp})
    retriever, G = None, None
    if method == "dinov2":
        retriever = DinoRetriever(rcfg["model"], matcher.device)
        G = load_or_build_global(cache_dir / f"{name}_{rcfg['model']}.pt", raster_path, chunks,
                                 retriever, {**base_tag, "model": rcfg["model"], "max_side": retriever.max_side})
    max_lost = int(rcfg["max_lost"])
    loc = Localizer(matcher, chunks, local_feats, retriever, G,
                    top_k=args.top_k or int(rcfg["top_k"]),
                    tracking=bool(rcfg["tracking"]) and not args.no_tracking,
                    max_lost=max_lost, method=cfg["verification"]["method"],
                    threshold_px=float(cfg["verification"]["reproj_threshold_px"]),
                    min_inliers=int(cfg["verification"]["min_inliers"]),
                    search_step_deg=float(hcfg["search_step_deg"]), search_pairs=int(hcfg["search_pairs"]))
    vo = KLTOdometry(work_width=int(fcfg["vo_work_width"]))
    gvo = GroundOdometry(canvas_px=int(xcfg["vo_canvas_px"]), max_ray_deg=float(xcfg["max_ray_deg"]),
                         max_range_m=float(xcfg["max_range_m"]))
    ekf = PoseEKF(vo_rel_sigma=float(fcfg["vo_rel_sigma"]), vo_abs_sigma_m=float(fcfg["vo_abs_sigma_m"]),
                  vo_yaw_sigma_deg=float(fcfg["vo_yaw_sigma_deg"]), max_rejects=int(fcfg["max_rejects"]))
    compass_sigma = max(float(fcfg["compass_min_sigma_deg"]), noise)
    max_sigma = float(fcfg["max_sigma_m"])
    sim_canvas = None
    if args.sim_yaw:                 # benzetimde tüm kareler aynı boyutta olsun (KLT için)
        d = int(math.ceil(math.hypot(seq.width, seq.height)))
        sim_canvas = (d, d)

    print(f"Önbellek : {len(local_feats)} chunk hazır ({time.perf_counter() - t0:.1f} s)")
    print(f"Ayarlar  : arama={method} top-K={loc.top_k} | takip={'açık' if loc.tracking else 'kapalı'} | "
          f"yön={heading_mode}" + (f" (gürültü {noise:g}°)" if heading_mode == "compass" and noise else "")
          + f" | füzyon={'açık' if fusion else 'kapalı'}" + (f", eşleme 1/{match_every}" if fusion else "")
          + f" | perspektif düzeltme={'açık' if do_rectify else 'kapalı'} | benzetim yaw={args.sim_yaw or 0}")
    print("-" * 118)
    print(f"{'kare':>5} {'eşleme':>9} {'inlier':>6} {'harita m':>9} {'EKF':>9} {'füzyon m':>9} {'σ m':>6} "
          f"{'yön':>6} {'yön hata':>8} {'VO':>4} {'ms':>6}")

    def chunk_ids_containing(px, py):
        return {c.id for c in chunks if c.px_x0 <= px < c.px_x0 + c.px_size and c.px_y0 <= py < c.px_y0 + c.px_size}

    def nearest_chunk(e, n):
        return min(chunks, key=lambda c: (c.center_e - e) ** 2 + (c.center_n - n) ** 2).id

    live = None
    if args.live or args.record:
        from uavgeo.viz.live import LiveView
        gt_track = (np.array([georef.latlon_to_map(seq[i].gt.lat, seq[i].gt.lon) for i in idxs], dtype=float)
                    if has_gt else None)
        live = LiveView(read_overview_rgb(raster_path, 1), georef, chunks,
                        f"uav-geoloc | {seq_name}", gt_track, args.record,
                        record_fps=min(15.0, getattr(seq, "frame_rate", 10) or 10))

    rows, map_fail_streak, used_prev, tilt_prev = [], 0, None, None
    gsd_est = None                   # telemetrisiz kipte kare m/pikseli (görüntüden tahmin)
    last_scan = None                 # son ölçek taramasının yapıldığı kare (sırası)
    for k, i in enumerate(idxs):
        fr = seq[i]
        t1 = time.perf_counter()
        fix_en, footprint, live_chunk = None, None, None

        # 1) Ön işleme: atıf maskesi -> (benzetim döndürmesi)
        img = seq.read_rgb(i)
        valid = attribution_mask(*img.shape[:2], es_cfg["attribution_box"])
        sim = sim_yaw_for(args.sim_yaw, i, len(seq))
        if sim_canvas:
            img, valid, _ = rotate_image(img, sim, valid, out_size=sim_canvas)  # sahne görüntüde +ψ döner
        yaw = wrap_deg(fr.gt.heading_deg + sim) if has_gt else float("nan")   # gerçek yön (yalnız değerlendirme)
        if no_tel:
            agl, tilt_s, fov = float("nan"), 0.0, None      # bilinmiyor: kamera dik varsayılır
            gsd = gsd_est                                   # görüntüden tahmin edilen m/piksel (ilk başta None)
        else:
            agl = fr.gt.altitude_m - float(es_cfg["ground_elevation_m"])
            gsd = seq.gsd_at_agl(agl, i)
            tilt_s, fov = fr.gt.tilt_deg, fr.gt.fov_vertical_deg
        compass = (yaw + (rng.normal(0, noise) if noise else 0.0)) if heading_mode == "compass" else None

        # 2) Görsel odometri -> EKF tahmini
        # Perspektif düzeltme için kullanılan yön: pusula, yoksa EKF, yoksa 0 (yön aramayla bulunur)
        tilt = tilt_s                                        # gimbal eğimi "sensörü"
        psi_used = compass if compass is not None else (ekf.yaw_deg if fusion and ekf.initialized else 0.0)
        K = camera_matrix(img.shape[1], img.shape[0], fov) if fov else None
        Rcw = camera_rotation(psi_used, tilt)
        vr = None
        if fusion:
            # Kamera (neredeyse) dik bakıyorsa görüntü düzleminde KLT (daha çok iz, daha hızlı);
            # eğikse zemine düzeltilmiş tuvallerde KLT. İkisinin önceki-kare durumu her karede güncellenir.
            kv = vo.step(img, valid)
            tilted = do_rectify and max(tilt, tilt_prev if tilt_prev is not None else tilt) >= float(xcfg["vo_tilt_switch_deg"])
            if tilted:
                g = gvo.step(img, valid, K, Rcw, agl, psi_used)
                vr = g
                if ekf.initialized and g.ok:
                    pr = math.radians(psi_used)              # doğu/kuzey -> gövde (sağ, ileri)
                    dr = g.d_east_m * math.cos(pr) - g.d_north_m * math.sin(pr)
                    df = g.d_east_m * math.sin(pr) + g.d_north_m * math.cos(pr)
                    dpsi = wrap_deg(psi_used - (used_prev if used_prev is not None else psi_used)) + g.dyaw_resid_deg
                    ekf.predict(dr, df, dpsi)
                elif ekf.initialized:
                    ekf.predict(None, None, None)
            else:
                gvo.prev = (img, valid, K, Rcw, agl, psi_used)   # zemin odometrisinin "önceki karesi"
                vr = kv
                if no_tel and kv.ok and gsd_est is not None:
                    gsd_est /= kv.scale                      # görüntü büyüdüyse yere yaklaşıldı: m/piksel küçülür
                if ekf.initialized and gsd is not None:
                    if kv.ok:
                        ekf.predict(kv.d_right_px * gsd, -kv.d_down_px * gsd, kv.dyaw_deg)
                    else:
                        ekf.predict(None, None, None)
            if ekf.initialized and compass is not None:
                ekf.update_compass(compass, compass_sigma)
        used_prev, tilt_prev = psi_used, tilt

        # 3) Harita eşlemesi (gerekirse)
        do_match = (not fusion or not ekf.initialized or k % match_every == 0
                    or ekf.sigma_pos_m > max_sigma)
        # Ölçek bilinmiyorsa eşleme = pahalı ölçek taraması: başarısız taramadan sonra birkaç kare bekle
        scanning = gsd is None
        if scanning and do_match and last_scan is not None and k - last_scan < int(tcfg["scan_every"]):
            do_match = False
        gt_e, gt_n = georef.latlon_to_map(fr.gt.lat, fr.gt.lon) if has_gt else (float("nan"), float("nan"))
        row = dict(frame=i, matched=int(do_match), map_mode="", inliers="", map_status="", map_err_m="",
                   ekf_status="", fused_err_m="", sigma_m="", gt_yaw=round(yaw, 2) if has_gt else "", est_yaw="", yaw_err="",
                   vo_ok="" if vr is None else int(vr.ok), gt_rank_dino="", chunk_correct="",
                   gt_lat=fr.gt.lat if has_gt else "", gt_lon=fr.gt.lon if has_gt else "", pred_lat="", pred_lon="",
                   tilt=round(tilt, 1), agl=round(agl, 1) if np.isfinite(agl) else "",
                   gsd_used="" if gsd is None else round(gsd, 4), ms=0.0)
        rect = None
        if do_match and do_rectify:
            rect = rectify(img, valid, K, Rcw, agl, georef.gsd, float(xcfg["max_ray_deg"]), float(xcfg["max_range_m"]))
            if rect is None or min(rect.image.shape[:2]) < 48 or rect.valid.sum() < 48 * 48:
                do_match, rect = False, None                 # görünen zemin çok küçük: eşleme yok
                row.update(map_mode="küçük", map_status="ZAYIF")
        if do_match:
            if rect is not None:
                # Düzeltilmiş görüntü zaten psi_used ile kuzeye çevrildi: kalan dönüş göreli
                small, svalid = rect.image, rect.valid
                anchor_x, anchor_y = rect.nadir_px               # kameranın tam altı
                rel_compass = 0.0 if compass is not None else None
                rel_heading = 0.0
            else:
                rel_compass = compass
                rel_heading = ekf.yaw_deg if fusion and ekf.initialized else None
                psi_used = 0.0
            if fusion and ekf.initialized and loc.tracking and map_fail_streak < max_lost:
                # Takip çapası ve yön EKF'den: odometri sayesinde eşleme yapılmayan karelerde de güncel
                loc.anchor = nearest_chunk(*ekf.position)
                loc.heading = rel_heading
            if rect is not None:
                r = loc.localize(small, svalid, rel_compass)
            else:
                # Ölçek bilinmiyorsa (telemetrisiz, ilk konum ya da takip kaybı) aday m/piksel değerleri taranır;
                # en çok inlier veren seçilir. Bilinen ölçekte tek deneme yapılır.
                cands = [gsd] if gsd is not None else [float(g) for g in tcfg["gsd_candidates_m"]]
                best = None
                for gc in cands:
                    sm, _ = scale_to_map(img, gc, georef.gsd)
                    sv = resize_mask(valid, sm.shape[:2])
                    if len(cands) > 1:
                        loc.reset()
                    rr = loc.localize(sm, sv, rel_compass)
                    if best is None or rr.result.n_inliers > best[0].result.n_inliers:
                        best = (rr, sm, sv, gc, (loc.anchor, loc.heading, list(loc._headings), loc.lost))
                    if rr.ok and rr.result.n_inliers >= int(tcfg["early_stop_inliers"]):
                        break
                r, small, svalid, gsd, st = best
                if len(cands) > 1:
                    last_scan = k
                    loc.anchor, loc.heading, loc._headings, loc.lost = st
                    row["map_mode"] = f"ölçek×{len(cands)}"
                anchor_x, anchor_y = (small.shape[1] - 1) / 2, (small.shape[0] - 1) / 2
                if no_tel and r.ok:
                    # Eşlemenin ölçeği gerçek m/pikseli verir: kare px -> s · (kullanılan m/px). Benzerlik
                    # dönüşümünün ölçeği kullanılır (det(H) kaymalı homografilerde yanıltıcı olabilir) ve
                    # mevcut tahminden çok sapan tek ölçüm reddedilir (bir yanlış ölçek tüm takibi bozar).
                    meas = gsd * r.result.similarity_scale()
                    jump = float(tcfg["max_scale_jump"])
                    if np.isfinite(meas) and (len(cands) > 1 or 1 / jump <= meas / gsd <= jump):
                        a = float(tcfg["gsd_smoothing"])
                        gsd_est = meas if len(cands) > 1 else math.exp(a * math.log(gsd_est) + (1 - a) * math.log(meas))
                        row["gsd_meas"] = round(meas, 4)
                    else:
                        row["gsd_meas_rejected"] = round(meas, 4)
            row.update(map_mode=row["map_mode"] or r.mode, inliers=r.result.n_inliers, map_status="OK" if r.ok else "ZAYIF")
            map_fail_streak = 0 if r.ok else map_fail_streak + 1
            if no_tel and gsd_est is not None and map_fail_streak >= int(tcfg["rescan_after_fails"]):
                # Uzun süre eşleme yok: ölçek tahmini yanlış olabilir -> bilinmiyor say, yeniden tara
                gsd_est, map_fail_streak = None, 0
                row["gsd_reset"] = 1
            if retriever is not None and has_gt:
                ranking = loc.global_ranking(small, svalid, wrap_deg(yaw - psi_used))  # gerçek yönle (yalnız ölçüm)
                gpx, gpy = georef.map_to_pixel(gt_e, gt_n)
                gt_chunks = chunk_ids_containing(float(gpx), float(gpy))
                row["gt_rank_dino"] = next((p + 1 for p, cid in enumerate(ranking) if cid in gt_chunks), -1)
                row["chunk_correct"] = int(r.chunk_id in gt_chunks)
            if r.H is not None:
                ch = chunks[r.chunk_id]
                c = r.H @ np.array([anchor_x, anchor_y, 1.0])
                abs_heading = wrap_deg(psi_used + r.heading_deg)
                pe, pn = georef.pixel_to_map(c[0] / c[2] + ch.px_x0, c[1] / c[2] + ch.px_y0)
                row.update(map_err_m=round(float(np.hypot(pe - gt_e, pn - gt_n)), 2) if has_gt else "",
                           map_e=float(pe), map_n=float(pn))
                if live is not None:
                    fix_en, live_chunk = (float(pe), float(pn)), r.chunk_id
                    hh, ww = small.shape[:2]
                    cs = np.array([[0, 0, 1], [ww, 0, 1], [ww, hh, 1], [0, hh, 1]], float) @ r.H.T
                    footprint = cs[:, :2] / cs[:, 2:] + [ch.px_x0, ch.px_y0]
                    if r.view_image is not None:
                        m_ = r.result.inlier_mask
                        live.set_match(r.view_image, r.chunk_id, r.result.p0[m_], r.result.p1[m_], r.ok, i,
                                       r.result.n_inliers)
                if r.ok:
                    if fusion:
                        # Eğikken kameranın altı görünen bölgenin dışına düşer ve oraya "uzatılarak"
                        # bulunur: hata, kaldıraç kolu (irtifa x tan eğim) ile orantılı büyür.
                        lever = agl * math.tan(math.radians(min(tilt, 80.0))) if do_rectify and np.isfinite(agl) else 0.0
                        match_sigma = map_fix_sigma_m(r.result.n_inliers, float(fcfg["map_sigma_m"]))
                        sigma = match_sigma + float(xcfg["lever_sigma_frac"]) * lever
                        # Başlatma kapısı: eşleme kalitesi (inlier) yeterli ve kamera aşırı eğik değil.
                        # (Kaldıraç payı kapıya katılmaz: sürekli eğik uçan drone'da filtre hiç başlamaz.)
                        allow_init = (match_sigma <= float(fcfg["init_max_sigma_m"])
                                      and tilt <= float(fcfg["init_max_tilt_deg"]))
                        row["ekf_status"] = ekf.update_map(float(pe), float(pn), abs_heading, sigma,
                                                           float(fcfg["map_yaw_sigma_deg"]), allow_init=allow_init)
                    else:
                        loc.set_anchor_near(float(pe), float(pn))
                        row.update(est_yaw=round(abs_heading, 2),
                                   yaw_err=round(abs(wrap_deg(abs_heading - yaw)), 2) if has_gt else "")

        # 4) Çıktı konumu
        if fusion and ekf.initialized:
            fe, fn = ekf.position
            plat, plon = georef.map_to_latlon(fe, fn)
            row.update(fused_e=fe, fused_n=fn,
                       fused_err_m=round(float(np.hypot(fe - gt_e, fn - gt_n)), 2) if has_gt else "",
                       sigma_m=round(ekf.sigma_pos_m, 2), pred_lat=float(plat), pred_lon=float(plon),
                       est_yaw=round(ekf.yaw_deg, 2),
                       yaw_err=round(abs(wrap_deg(ekf.yaw_deg - yaw)), 2) if has_gt else "",
                       vo_scale=round(ekf.scale, 4), vo_bias_deg=round(ekf.bias_deg, 3))
            if not row["ekf_status"]:
                row["ekf_status"] = "vo" if (vr is not None and vr.ok) else "kör"
        elif not fusion and row["map_status"] == "OK":
            plat, plon = georef.map_to_latlon(row["map_e"], row["map_n"])
            row.update(pred_lat=float(plat), pred_lon=float(plon))
        row["ms"] = round((time.perf_counter() - t1) * 1000, 1)
        rows.append(row)
        if live is not None:
            fz = ekf.position if (fusion and ekf.initialized) else (
                (row["map_e"], row["map_n"]) if row["map_status"] == "OK" and "map_e" in row else None)
            cov = ekf.P[:2, :2].copy() if (fusion and ekf.initialized) else None
            if not live.update(img, row, (gt_e, gt_n) if has_gt else None, fz, cov, fix_en,
                               ekf.yaw_deg if (fusion and ekf.initialized) else None,
                               footprint, live_chunk, len(idxs)):
                print("Canlı pencere kapatıldı: durduruluyor.")
                break

        def f(v, w, p=2):
            return f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) and v != "" else f"{'-':>{w}}"
        print(f"{i:>5} {(row['map_mode'] or '-'):>9} {f(row['inliers'], 6, 0)} {f(row['map_err_m'], 9)} "
              f"{(row['ekf_status'] or '-'):>9} {f(row['fused_err_m'], 9)} {f(row['sigma_m'], 6, 1)} "
              f"{yaw:>6.0f} {f(row['yaw_err'], 8)} {('+' if row['vo_ok'] == 1 else '-' if row['vo_ok'] == 0 else ' '):>4} "
              f"{row['ms']:>6.0f}")

    if live is not None:
        live.finish()
    summarize(rows, out_dir, loc.top_k, method, fusion)
    if no_tel:
        g = [r["gsd_meas"] for r in rows if r.get("gsd_meas")]
        if g:
            msg = f"Ölçek    : görüntüden ölçülen m/piksel medyan {np.median(g):.4f}"
            if has_gt and not math.isnan(seq.gsd_at_agl(seq[0].gt.altitude_m - float(es_cfg['ground_elevation_m']))):
                ref = np.median([seq.gsd_at_agl(seq[r['frame']].gt.altitude_m - float(es_cfg['ground_elevation_m']), r['frame'])
                                 for r in rows if r.get("gsd_meas")])
                msg += f" (telemetriden beklenen ~{ref:.4f}; ölçülen/beklenen {np.median(g) / ref:.3f})"
            print(msg)
    save_trajectory(out_dir / "trajectory.png", rows, raster_path, georef, seq, tag, fusion)
    save_kml(out_dir / "track.kml", rows, seq.name)
    print(f"Çıktılar : {out_dir}")
    return 0


def _stats(errs: np.ndarray) -> str:
    return (f"ortalama {errs.mean():.2f} m | medyan {np.median(errs):.2f} m | "
            f"p95 {np.percentile(errs, 95):.2f} m | maks {errs.max():.2f} m | "
            f"<5 m: {np.mean(errs < 5) * 100:.0f}% | <10 m: {np.mean(errs < 10) * 100:.0f}%")


def summarize(rows, out_dir, K, method, fusion):
    keys = list(rows[0].keys()) + sorted({k for r in rows for k in r} - set(rows[0].keys()))
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    n = len(rows)
    matched = [r for r in rows if r["matched"]]
    okr = [r for r in matched if r["map_status"] == "OK"]
    merrs = np.array([r["map_err_m"] for r in okr if r["map_err_m"] != ""], dtype=float)
    ms = np.array([r["ms"] for r in rows])
    print("-" * 118)
    print(f"Harita eşl.   : {len(matched)}/{n} karede denendi, {len(okr)} OK "
          f"({len(okr) / max(1, len(matched)) * 100:.0f}%) | yanlış kabul (OK ama >50 m): {int(np.sum(merrs > 50))}")
    if len(merrs):
        print(f"  hata (OK)   : {_stats(merrs)}")
    if fusion:
        fz = [r for r in rows if r["fused_err_m"] != ""]
        ferrs = np.array([r["fused_err_m"] for r in fz], dtype=float)
        sig = np.array([r["sigma_m"] for r in fz], dtype=float)
        st = {s: sum(r["ekf_status"] == s for r in rows) for s in ("accepted", "rejected", "reinit", "vo", "kör")}
        print(f"Füzyon (EKF)  : {len(fz)}/{n} karede konum var | harita ölçümü kabul {st['accepted']}, "
              f"red {st['rejected']}, yeniden başlatma {st['reinit']} | yalnız odometri {st['vo']}, kör {st['kör']}")
        if len(ferrs):
            print(f"  hata        : {_stats(ferrs)}")
            print(f"  belirsizlik : σ medyan {np.median(sig):.2f} m, maks {sig.max():.2f} m | "
                  f"tutarlılık: hatanın %95 güven çemberi içinde olduğu kareler "
                  f"{np.mean(ferrs <= CHI2_2D_95 * sig) * 100:.0f}% (ideal ~95%)")
            print(f"  öğrenilen   : odometri ölçeği {fz[-1]['vo_scale']:.4f}, yön sapması {fz[-1]['vo_bias_deg']:+.2f}° "
                  f"(son kare)")
    yerrs = np.array([r["yaw_err"] for r in rows if r["yaw_err"] != ""], dtype=float)
    if len(yerrs):
        print(f"Yön hatası    : medyan {np.median(yerrs):.2f}° | maks {yerrs.max():.2f}°")
    ranks = np.array([r["gt_rank_dino"] for r in matched if r["gt_rank_dino"] != ""], dtype=int)
    if method == "dinov2" and len(ranks) and (ranks > 0).any():
        rec = lambda k: np.mean((ranks > 0) & (ranks <= k)) * 100  # noqa: E731
        print(f"DINOv2 arama  : recall@1 {rec(1):.0f}% | @5 {rec(5):.0f}% | @{K} {rec(K):.0f}% | "
              f"@25 {rec(25):.0f}%  (gerçek yönle, eşleme yapılan karelerde)")
    modes = {m: sum(r["map_mode"] == m for r in rows) for m in ("global", "takip", "takip>gl")}
    print(f"Modlar        : {modes}  |  süre: ortalama {ms.mean():.0f} ms/kare, maks {ms.max():.0f} ms "
          f"(~{1000 / ms.mean():.1f} kare/s)")


def save_trajectory(path, rows, raster_path, georef, seq, tag, fusion):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ov = read_overview_rgb(raster_path, 4)
    xmin, ymin, xmax, ymax = georef.bounds
    gt = np.array([georef.latlon_to_map(r["gt_lat"], r["gt_lon"]) for r in rows if r["gt_lat"] != ""])
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(ov, extent=(xmin, xmax, ymin, ymax))
    if len(gt):
        ax.plot(gt[:, 0], gt[:, 1], "-", color="white", lw=3, label="gerçek rota")
    else:                             # gerçek konum yok: tahminlerin çevresini göster
        pts = [(r["fused_e"], r["fused_n"]) for r in rows if "fused_e" in r] or \
              [(r["map_e"], r["map_n"]) for r in rows if "map_e" in r] or [((xmin + xmax) / 2, (ymin + ymax) / 2)]
        gt = np.array(pts)
    for status, color, mk in (("OK", "lime", "o"), ("ZAYIF", "red", "x")):
        pts = np.array([(r["map_e"], r["map_n"]) for r in rows if r["map_status"] == status and "map_e" in r])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=14, c=color, marker=mk, label=f"harita eşlemesi ({status})", zorder=3)
    if fusion:
        fz = np.array([(r["fused_e"], r["fused_n"]) for r in rows if "fused_e" in r])
        if len(fz):
            ax.plot(fz[:, 0], fz[:, 1], "-", color="deepskyblue", lw=1.5, label="EKF füzyonu", zorder=4)
    pad = 250
    ax.set_xlim(max(xmin, gt[:, 0].min() - pad), min(xmax, gt[:, 0].max() + pad))
    ax.set_ylim(max(ymin, gt[:, 1].min() - pad), min(ymax, gt[:, 1].max() + pad))
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.legend(loc="upper right")
    ax.set_title(f"{seq.name}: GPS'siz konum tahmini" + (f" [{tag}]" if tag else "") + " (UTM 36N, m)")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def save_kml(path, rows, name):
    """Tahmin edilen rotayı Google Earth'te açılabilecek KML olarak yazar (gerçek rota varsa o da)."""
    def line(coords, color, label):
        c = " ".join(f"{lon:.7f},{lat:.7f},0" for lat, lon in coords)
        return (f"<Placemark><name>{label}</name><Style><LineStyle><color>{color}</color><width>3</width>"
                f"</LineStyle></Style><LineString><tessellate>1</tessellate><coordinates>{c}</coordinates>"
                f"</LineString></Placemark>")
    est = [(r["pred_lat"], r["pred_lon"]) for r in rows if r["pred_lat"] != ""]
    gt = [(r["gt_lat"], r["gt_lon"]) for r in rows if r["gt_lat"] != ""]
    parts = [line(est, "ffffbf00", "GPS'siz tahmin")] if est else []
    if gt:
        parts.append(line(gt, "ffffffff", "gerçek rota"))
    Path(path).write_text('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2">'
                          f"<Document><name>{name}</name>{''.join(parts)}</Document></kml>\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
