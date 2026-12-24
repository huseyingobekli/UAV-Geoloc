"""
Deney — Eşleştirici karşılaştırması ve dönüş hassasiyeti
========================================================

Soru: Drone karesi ile uydu haritası arasında hangi yerel eşleştirme yöntemi çalışıyor ve
kare kuzeye hizalanmadan (döndürme düzeltilmeden) ne kadar dayanıklı?

Yöntemler:
  superpoint_lg : SuperPoint + LightGlue (sistemin kullandığı)
  sift_lg       : SIFT (OpenCV) + LightGlue
  sift_ratio    : klasik SIFT + en yakın komşu + Lowe oran testi (0.8)

Kurulum (her yöntem için aynı):
  - Kare, irtifadan harita ölçeğine getirilir; atıf yazısı maskelenir.
  - Kare, camera.json'daki gerçek yönle kuzeye hizalanır, SONRA test açısı kadar döndürülür
    (döndürme düzeltilmez). Bu, "pusula X derece yanılırsa ne olur" sorusunun cevabıdır.
  - Arama yok: kare, gerçek konuma merkezi en yakın chunk ile eşlenir (yalnızca eşleştiriciyi ölçmek için).
  - MAGSAC++ ile homografi; başarı = inlier >= verification.min_inliers.
  - Konum hatası: karenin merkezinin haritaya izdüşümü ile gerçek konum arası (m).

Çalıştırma:
    python scripts/exp_matcher_comparison.py                        # 3 sekans, sekans başına 8 kare
    python scripts/exp_matcher_comparison.py --per-seq 20 --angles 0,15,30,45,60,90,135,180
    python scripts/exp_matcher_comparison.py --methods superpoint_lg,sift_lg

Çıktılar:
    outputs/exp_matcher_comparison/results.csv   kare x yöntem x açı satırları
    outputs/exp_matcher_comparison/summary.md    özet tablo (teze kopyalanabilir)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time

import cv2
import numpy as np
import torch

from uavgeo.config import ground_elevation_m, load_config, project_path
from uavgeo.geo import GeoReference
from uavgeo.mapdb import db_name, load_chunks_sqlite, read_chunk_rgb
from uavgeo.matching import pick_device, rgb_to_tensor
from uavgeo.preprocess import (
    attribution_mask,
    keypoints_in_mask,
    resize_mask,
    rotate_image,
    scale_to_map,
)
from uavgeo.sources import EarthStudioSequence
from uavgeo.verification import estimate_homography

ALL_METHODS = ("superpoint_lg", "sift_lg", "sift_ratio")
LABELS = {"superpoint_lg": "SuperPoint + LightGlue", "sift_lg": "SIFT + LightGlue",
          "sift_ratio": "Klasik SIFT (oran testi)"}


class LightGlueMethod:
    def __init__(self, kind: str, max_kp: int, device):
        from lightglue import SIFT, LightGlue, SuperPoint

        self.device = device
        if kind == "superpoint_lg":
            self.ext = SuperPoint(max_num_keypoints=max_kp).eval().to(device)
            self.mat = LightGlue(features="superpoint").eval().to(device)
        else:
            self.ext = SIFT(max_num_keypoints=max_kp, backend="opencv").eval().to(device)
            self.mat = LightGlue(features="sift").eval().to(device)

    @torch.inference_mode()
    def features(self, img, mask):
        f = self.ext.extract(rgb_to_tensor(img, self.device), resize=None)
        keep = torch.from_numpy(keypoints_in_mask(f["keypoints"][0].cpu().numpy(), mask)).to(self.device)
        n = f["keypoints"].shape[1]
        return {k: (v[:, keep] if v.ndim >= 2 and v.shape[1] == n else v) for k, v in f.items()}

    @torch.inference_mode()
    def match(self, f0, f1):
        m = self.mat({"image0": f0, "image1": f1})["matches"][0]
        return (f0["keypoints"][0][m[:, 0]].cpu().numpy(), f1["keypoints"][0][m[:, 1]].cpu().numpy())


class SiftRatioMethod:
    def __init__(self, max_kp: int, ratio: float = 0.8):
        self.sift = cv2.SIFT_create(nfeatures=max_kp)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = ratio

    def features(self, img, mask):
        m = cv2.erode(mask, np.ones((9, 9), np.uint8))
        kp, d = self.sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), m)
        return np.float32([k.pt for k in kp]).reshape(-1, 2), d

    def match(self, f0, f1):
        (k0, d0), (k1, d1) = f0, f1
        if d0 is None or d1 is None or len(d0) < 2 or len(d1) < 2:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        mm = [m for m, n in self.bf.knnMatch(d0, d1, k=2) if m.distance < self.ratio * n.distance]
        return k0[[m.queryIdx for m in mm]].reshape(-1, 2), k1[[m.trainIdx for m in mm]].reshape(-1, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Eşleştirici karşılaştırması ve dönüş hassasiyeti.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seqs", default="es_01,B,C")
    ap.add_argument("--per-seq", type=int, default=8, help="Sekans başına eşit aralıklı kare sayısı")
    ap.add_argument("--angles", default="0,15,30,45,60,90,135,180")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    args = ap.parse_args()

    cfg = load_config(args.config)
    es_cfg = cfg["sources"]["earth_studio"]
    min_inl = int(cfg["verification"]["min_inliers"])
    thr = float(cfg["verification"]["reproj_threshold_px"])
    max_kp = int(cfg["matching"]["max_keypoints"])
    angles = [float(a) for a in args.angles.split(",")]
    methods = [m for m in args.methods.split(",") if m]
    for m in methods:
        if m not in ALL_METHODS:
            print(f"HATA: bilinmeyen yöntem {m}. Seçenekler: {', '.join(ALL_METHODS)}")
            return 1

    raster = project_path(cfg["paths"]["reference_map"])
    georef = GeoReference.from_raster(raster)
    _, chunks = load_chunks_sqlite(project_path(cfg["paths"]["cache_dir"]) /
                                   f"{db_name(cfg['chunking']['size_px'], cfg['chunking']['overlap'])}.sqlite")
    device = pick_device(cfg.get("device", "auto"))
    impl = {m: (SiftRatioMethod(max_kp) if m == "sift_ratio" else LightGlueMethod(m, max_kp, device))
            for m in methods}
    out_dir = project_path(cfg["paths"]["outputs_dir"]) / "exp_matcher_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seq_name in args.seqs.split(","):
        seq = EarthStudioSequence(project_path(cfg["paths"]["sequences_dir"]) / seq_name)
        idxs = np.linspace(0, len(seq) - 1, args.per_seq).round().astype(int)
        for i in idxs:
            fr = seq[int(i)]
            img = seq.read_rgb(int(i))
            agl = fr.gt.altitude_m - ground_elevation_m(cfg, seq)
            small, _ = scale_to_map(img, seq.gsd_at_agl(agl, int(i)), georef.gsd)
            valid = resize_mask(attribution_mask(*img.shape[:2], es_cfg["attribution_box"]), small.shape[:2])
            small, valid, M0 = rotate_image(small, -fr.gt.heading_deg, valid)      # gerçek yönle kuzeye hizala
            e, n = georef.latlon_to_map(fr.gt.lat, fr.gt.lon)
            ch = min(chunks, key=lambda c: (c.center_e - e) ** 2 + (c.center_n - n) ** 2)
            cimg = read_chunk_rgb(raster, ch)
            cmask = np.ones(cimg.shape[:2], np.uint8)
            for name in methods:
                m = impl[name]
                cf = m.features(cimg, cmask)
                for a in angles:
                    rimg, rvalid, M = rotate_image(small, a, valid)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    p0, p1 = m.match(m.features(rimg, rvalid), cf)
                    res = estimate_homography(p0, p1, cfg["verification"]["method"], thr)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) * 1000
                    err = ""
                    if res.H is not None:
                        h, w = small.shape[:2]
                        c = res.H @ M @ np.array([(w - 1) / 2, (h - 1) / 2, 1.0])
                        pe, pn = georef.pixel_to_map(c[0] / c[2] + ch.px_x0, c[1] / c[2] + ch.px_y0)
                        err = round(float(np.hypot(pe - e, pn - n)), 2)
                    rows.append(dict(seq=seq_name, frame=int(i), method=name, angle=a, matches=res.n_matches,
                                     inliers=res.n_inliers, success=int(res.n_inliers >= min_inl),
                                     error_m=err, ms=round(ms, 1)))
            print(f"  {seq_name}/{int(i):03d}: " + "  ".join(
                f"{n}={[r['inliers'] for r in rows if r['seq'] == seq_name and r['frame'] == int(i) and r['method'] == n]}"
                for n in methods))

    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    md = summary_markdown(rows, methods, angles, min_inl, device.type, args)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Çıktılar: {out_dir}")
    return 0


def summary_markdown(rows, methods, angles, min_inl, device, args) -> str:
    n_frames = len({(r["seq"], r["frame"]) for r in rows})
    lines = [
        "# Eşleştirici karşılaştırması ve dönüş hassasiyeti",
        "",
        f"Sekanslar: {args.seqs} | {n_frames} kare | başarı: inlier >= {min_inl} | cihaz: {device}",
        "Kare gerçek yönle kuzeye hizalandıktan sonra tablodaki açı kadar döndürüldü (düzeltilmedi);",
        "doğru chunk ile eşlendi (arama yok).",
        "",
        "## Başarı oranı (başarılı kare / toplam) ve medyan inlier",
        "",
        "| Yöntem | " + " | ".join(f"{a:g}°" for a in angles) + " |",
        "|---|" + "---|" * len(angles),
    ]
    for m in methods:
        cells = []
        for a in angles:
            r = [x for x in rows if x["method"] == m and x["angle"] == a]
            ok = sum(x["success"] for x in r)
            cells.append(f"{ok}/{len(r)} ({np.median([x['inliers'] for x in r]):.0f})")
        lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    lines += ["", "## 0°'de konum hatası ve süre", "",
              "| Yöntem | Başarı | Medyan hata (m) | Ortalama hata (m) | Medyan süre (ms) |", "|---|---|---|---|---|"]
    for m in methods:
        r = [x for x in rows if x["method"] == m and x["angle"] == 0]
        errs = np.array([x["error_m"] for x in r if x["success"]], dtype=float)
        ok = sum(x["success"] for x in r)
        med = f"{np.median(errs):.2f}" if len(errs) else "–"
        mean = f"{errs.mean():.2f}" if len(errs) else "–"
        t = np.median([x["ms"] for x in rows if x["method"] == m])
        lines.append(f"| {LABELS[m]} | {ok}/{len(r)} | {med} | {mean} | {t:.0f} |")
    lines += ["", "Süre: kare öznitelik çıkarımı + eşleme + MAGSAC++ (chunk öznitelikleri hariç). "
              "LightGlue yöntemleri GPU'da, klasik SIFT CPU'da.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
