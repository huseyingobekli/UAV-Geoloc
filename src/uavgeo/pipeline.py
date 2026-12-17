"""
GPS'siz konumlandırma hattı (Aşama 5 döndürme + 6 kaba arama + 7 ince eşleme + 8 doğrulama).

Girdi: harita ölçeğine getirilmiş kare + geçerlilik maskesi + (varsa) pusula yönü.
Çıktı: hangi chunk, kare -> chunk homografisi, inlier sayısı, tahmini yön.

Yön (heading) kuralı: ψ = kameranın pusula yönü, kuzeyden saat yönünde derece.
Kare, kuzeye hizalamak için rotate_image(..., -ψ) ile döndürülür.

Durum (takip):
  - anchor  : son başarılı karede tahmin edilen konuma en yakın chunk
  - heading : son başarılı karelerden çıkan yön (pusula olmasa da takip sürer). Her karenin yönü
              inlier'lara uydurulan benzerlik dönüşümünden hesaplanır; son `heading_window` yönün
              dairesel ortalaması kullanılır ve ortalamadan `heading_jump_deg`'den fazla sapan
              tek kare yönleri (az inlier'lı, bozuk homografi) ortalamaya katılmaz.
Takipte yalnızca anchor + 8 komşu, son yönle denenir. Başarısız olursa o karede global
arama yapılır; art arda `max_lost` başarısızlıkta durum sıfırlanır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import homography_rotation_deg, keypoints_in_mask, rotate_image, wrap_deg
from .verification import HomographyResult, estimate_homography


@dataclass
class View:
    """Karenin belirli bir açıyla döndürülmüş hâli ve öznitelikleri."""

    correction_deg: float        # uygulanan döndürme (OpenCV açısı) = -ψ
    M: np.ndarray                # küçük kare px -> döndürülmüş px
    feats: dict                  # SuperPoint (maske dışı noktalar atılmış)
    image: np.ndarray


@dataclass
class LocResult:
    ok: bool
    mode: str                    # global | takip | takip>gl
    chunk_id: int
    result: HomographyResult
    H: np.ndarray | None         # küçük kare px -> chunk px (döndürme dahil)
    heading_deg: float           # tahmini pusula yönü ψ (H'den); H yoksa nan
    n_candidates: int
    n_views: int
    view_image: np.ndarray | None = None   # eşlemede kullanılan (döndürülmüş) görünüm; görselleştirme için


class Localizer:
    def __init__(self, matcher, chunks, local_feats, retriever=None, global_desc=None, *,
                 top_k=10, tracking=True, max_lost=3, method="USAC_MAGSAC", threshold_px=5.0,
                 min_inliers=30, search_step_deg=30.0, search_pairs=30,
                 heading_window=3, heading_jump_deg=30.0):
        self.matcher, self.chunks, self.local_feats = matcher, chunks, local_feats
        self.retriever, self.G = retriever, global_desc
        self.top_k, self.tracking, self.max_lost = top_k, tracking, max_lost
        self.method, self.thr, self.min_inl = method, threshold_px, min_inliers
        self.search_angles = list(np.arange(0.0, 360.0, search_step_deg))
        self.search_pairs = search_pairs
        self.heading_window, self.heading_jump = heading_window, heading_jump_deg
        self.reset()

    def reset(self):
        self.anchor, self.heading, self.lost = None, None, 0
        self._headings: list[float] = []

    def _update_heading(self, h: float) -> None:
        if self.heading is not None and abs(wrap_deg(h - self.heading)) > self.heading_jump:
            return                                           # tek karelik sıçrama: yok say
        self._headings = (self._headings + [h])[-self.heading_window:]
        a = np.radians(self._headings)
        self.heading = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))

    # ------------------------------------------------------------------ yardımcılar
    def _view(self, small, valid, heading_deg) -> View:
        import torch

        corr = wrap_deg(-heading_deg)
        rot, vrot, M = rotate_image(small, corr, valid)
        f = self.matcher.extract(rot)
        kp = f["keypoints"][0].cpu().numpy()
        keep = torch.from_numpy(keypoints_in_mask(kp, vrot)).to(f["keypoints"].device)
        f = {**f, **{k: f[k][:, keep] for k in ("keypoints", "keypoint_scores", "descriptors")}}
        return View(corr, M, f, rot)

    def _evaluate(self, pairs) -> tuple[int, HomographyResult, View | None]:
        best = (-1, HomographyResult(None, np.zeros(0, bool), 0), None)
        for cid, view in pairs:
            p0, p1 = self.matcher.match(view.feats, self.matcher.to_device(self.local_feats[cid]))
            res = estimate_homography(p0, p1, self.method, self.thr)
            if res.n_inliers > best[1].n_inliers:
                best = (cid, res, view)
        return best

    def _global_pairs(self, views) -> list:
        if self.retriever is None:                                   # brute: her görünüm x her chunk
            return [(c.id, v) for v in views for c in self.chunks]
        sims = np.stack([self.G @ self.retriever.describe(v.image) for v in views])   # [V, C]
        n = self.top_k if len(views) == 1 else self.search_pairs
        flat = np.argsort(-sims, axis=None)[:n]
        return [(int(c), views[int(v)]) for v, c in zip(*np.unravel_index(flat, sims.shape))]

    def global_ranking(self, small, valid, heading_deg) -> np.ndarray:
        """Değerlendirme için: verilen yönde DINOv2 sıralaması (chunk id'leri, iyiden kötüye)."""
        v = self._view(small, valid, heading_deg)
        return np.argsort(-(self.G @ self.retriever.describe(v.image)))

    # ------------------------------------------------------------------ ana adım
    def localize(self, small: np.ndarray, valid: np.ndarray, compass_deg: float | None = None) -> LocResult:
        mode, pairs_tried, n_views = "global", 0, 0
        cid, res, view = -1, HomographyResult(None, np.zeros(0, bool), 0), None

        if self.tracking and self.anchor is not None and self.heading is not None:
            mode = "takip"
            # Pusula varsa onu, yoksa son karenin homografisinden gelen yönü kullan
            h = compass_deg if compass_deg is not None else self.heading
            v = self._view(small, valid, h)
            n_views = 1
            pairs = [(self.anchor, v)] + [(n, v) for n in self.chunks[self.anchor].neighbors]
            pairs_tried += len(pairs)
            cid, res, view = self._evaluate(pairs)

        if res.n_inliers < self.min_inl:
            if mode == "takip":
                mode = "takip>gl"
            angles = [compass_deg] if compass_deg is not None else self.search_angles
            views = [self._view(small, valid, a) for a in angles]
            n_views += len(views)
            pairs = self._global_pairs(views)
            pairs_tried += len(pairs)
            g = self._evaluate(pairs)
            if g[1].n_inliers > res.n_inliers:
                cid, res, view = g

        ok = res.H is not None and res.n_inliers >= self.min_inl
        H = res.H @ view.M if res.H is not None else None
        heading = float("nan")
        if H is not None:
            rot = res.similarity_rotation_deg()              # döndürülmüş görünüm -> chunk
            total = view.correction_deg + rot if np.isfinite(rot) else homography_rotation_deg(H)
            heading = wrap_deg(-total)

        if ok:
            self.lost = 0
            if np.isfinite(heading):
                self._update_heading(heading)
        else:
            self.lost += 1
            if self.lost >= self.max_lost:
                self.reset()
        return LocResult(ok, mode, cid, res, H, heading, pairs_tried, n_views,
                         view.image if view is not None else None)

    def set_anchor_near(self, e: float, n: float) -> None:
        """Takip çapası: verilen harita konumuna merkezi en yakın chunk."""
        self.anchor = min(self.chunks, key=lambda c: (c.center_e - e) ** 2 + (c.center_n - n) ** 2).id
