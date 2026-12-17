"""
Aşama 10 — KLT görsel odometri.

Ardışık iki kare arasında köşe noktaları (Shi-Tomasi) Lucas-Kanade optik akışıyla izlenir;
ileri-geri kontrolüyle elenen izlere RANSAC ile benzerlik dönüşümü (öteleme + dönme + ölçek)
uydurulur. Kamera aşağı baktığı ve zemin kabaca düz olduğu için iki kare arasındaki görüntü
hareketi bu dönüşümle iyi temsil edilir.

Çıktı (kamera gövde ekseninde, k. kareye göre):
  d_right_px, d_down_px : kameranın k-1 -> k arasında yer düzleminde kaydığı miktar, TAM
                           çözünürlüklü kare pikseli cinsinden (metre = piksel x kare GSD'si)
  dyaw_deg              : kameranın pusula yönündeki değişim (saat yönü +)
  scale                 : görüntü ölçeği değişimi (>1: yere yaklaşma)

İşaret kuralı: Sahne görüntüde saat yönünün tersine θ dönerse kamera saat yönünde θ dönmüştür
(dyaw = +θ). k-1 karesinde görüntü merkezinin altındaki yer noktası k karesinde A·c'de
görünüyorsa kamera k karesinin eksenlerinde c - A·c kadar ilerlemiştir.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VOResult:
    ok: bool
    n_tracks: int
    n_inliers: int
    d_right_px: float = 0.0
    d_down_px: float = 0.0
    dyaw_deg: float = 0.0
    scale: float = 1.0


class KLTOdometry:
    def __init__(self, work_width: int = 640, max_corners: int = 600, quality: float = 0.01,
                 min_distance: int = 8, fb_max_px: float = 1.0, ransac_px: float = 2.0,
                 min_inliers: int = 25, win: int = 31, levels: int = 5, use_motion_prior: bool = True):
        self.work_width = work_width
        self.max_corners, self.quality, self.min_distance = max_corners, quality, min_distance
        self.fb_max, self.ransac_px, self.min_inliers = fb_max_px, ransac_px, min_inliers
        self.lk = dict(winSize=(win, win), maxLevel=levels,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.use_prior = use_motion_prior
        self.prev_gray = None
        self.prev_mask = None
        self.last_A = None         # son başarılı kare-kare dönüşüm: sabit hız varsayımıyla ilk tahmin
        self.factor = 1.0          # tam çözünürlük px / çalışma px

    def reset(self) -> None:
        self.prev_gray, self.prev_mask, self.last_A = None, None, None

    def _prep(self, img_rgb: np.ndarray, valid: np.ndarray | None):
        h, w = img_rgb.shape[:2]
        f = w / self.work_width
        size = (self.work_width, int(round(h / f)))
        gray = cv2.cvtColor(cv2.resize(img_rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        mask = None
        if valid is not None:
            mask = cv2.erode(cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8))
        return gray, mask, f

    def step(self, img_rgb: np.ndarray, valid: np.ndarray | None = None) -> VOResult:
        """Yeni kareyi işler; önceki kareye göre hareketi döndürür (ilk karede ok=False)."""
        gray, mask, f = self._prep(img_rgb, valid)
        prev, pmask = self.prev_gray, self.prev_mask
        self.prev_gray, self.prev_mask, self.factor = gray, mask, f
        if prev is None or prev.shape != gray.shape:
            return VOResult(False, 0, 0)
        A, n_tracks, n_inl = self.estimate(prev, gray, pmask, mask, self.last_A if self.use_prior else None)
        if A is None:
            return VOResult(False, n_tracks, n_inl)
        self.last_A = A
        h, w = gray.shape
        c = np.array([(w - 1) / 2, (h - 1) / 2])
        moved = c - (A[:, :2] @ c + A[:, 2])     # çalışma pikselinde, k. karenin eksenlerinde
        theta = math.degrees(math.atan2(-A[1, 0], A[0, 0]))
        scale = math.hypot(A[0, 0], A[1, 0])
        return VOResult(True, n_tracks, n_inl, float(moved[0] * f), float(moved[1] * f), theta, scale)

    def estimate(self, prev, gray, pmask=None, mask=None, guess=None):
        """İki gri görüntü arası benzerlik dönüşümü A (2x3, prev px -> gray px).
        `guess` (2x3) verilirse izler önce o dönüşümün öngördüğü yerden aranır (büyük hareketlerde
        şart: kareler seyrek işlenince kayma piramidin yakalayabileceğinden büyük olabilir);
        başarısız olursa tahminsiz tekrar denenir. Döndürür: (A ya da None, iz sayısı, inlier sayısı)."""
        p0 = cv2.goodFeaturesToTrack(prev, self.max_corners, self.quality, self.min_distance, mask=pmask)
        if p0 is None or len(p0) < self.min_inliers:
            return None, 0 if p0 is None else len(p0), 0
        best = (None, 0, 0)
        guesses = [guess] if guess is not None else []
        guesses += [self._phase_guess(prev, gray, pmask, mask), None]
        for g in guesses:
            r = self._track(prev, gray, p0, mask, g)
            if r[0] is not None:
                return r
            best = max(best, r, key=lambda x: x[2])
        return None, best[1], best[2]

    @staticmethod
    def _phase_guess(prev, gray, pmask=None, mask=None):
        """Faz korelasyonuyla kaba öteleme tahmini (büyük kaymalarda LK'ye başlangıç noktası)."""
        a = prev.astype(np.float32)
        b = gray.astype(np.float32)
        if pmask is not None:
            a = a * (pmask > 0)
        if mask is not None:
            b = b * (mask > 0)
        win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(a - a.mean(), b - b.mean(), win)
        if resp < 0.05:
            return None
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], np.float32)

    def _track(self, prev, gray, p0, mask, guess):
        if guess is not None:
            init = cv2.transform(p0, guess).astype(np.float32)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, init.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                                                 **self.lk)
        else:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **self.lk)
        # Geri izleme: noktaların nereye dönmesi gerektiği biliniyor (p0) -> başlangıç tahmini olarak ver
        p0b, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
        fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < self.fb_max)
        if mask is not None:                     # yeni karede geçersiz bölgeye düşen izleri at
            q = p1.reshape(-1, 2).round().astype(int)
            inside = (q[:, 0] >= 0) & (q[:, 0] < mask.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < mask.shape[0])
            good &= inside
            good[inside] &= mask[q[inside, 1], q[inside, 0]] > 0
        a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
        if len(a) < self.min_inliers:
            return None, len(a), 0

        A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px,
                                             maxIters=2000, confidence=0.999)
        n_inl = int(inl.sum()) if inl is not None else 0
        if A is None or n_inl < self.min_inliers:
            return None, len(a), n_inl
        return A, len(a), n_inl


@dataclass
class GroundVOResult:
    ok: bool
    n_inliers: int
    d_east_m: float = 0.0          # kameranın doğu/kuzey yer değiştirmesi (k-1 -> k), metre
    d_north_m: float = 0.0
    dyaw_resid_deg: float = 0.0    # kullanılan yönlere göre kalan dönüş (yön hatasındaki değişim)


class GroundOdometry:
    """Eğik kameralar için görsel odometri: ardışık iki kare aynı m/piksel ölçekte, kuzey yukarı
    zemin tuvallerine düzeltilir (rectify), KLT ile tuvaller arası kayma ölçülür.

    Tuval k, kendi kamerasının altına göre o_k noktasında (görüş merkezinin zemindeki izdüşümü)
    ortalanır. Tuvaldeki p noktası dünyada C_k + o_k + p'dir; aynı zemin noktası için
    p_k = p_{k-1} + τ  =>  ΔC = C_k − C_{k-1} = −τ − (o_k − o_{k-1}).
    """

    def __init__(self, canvas_px: int = 640, max_ray_deg: float = 70.0, max_range_m: float = 800.0,
                 detail: float = 1.0, **klt_kwargs):
        self.klt = KLTOdometry(**klt_kwargs)
        self.canvas = canvas_px
        self.max_ray, self.max_range = max_ray_deg, max_range_m
        self.detail = detail
        self.prev = None
        self.last_A = None

    def reset(self) -> None:
        self.prev, self.last_A = None, None

    def _look(self, K, R_cw, agl):
        """Görüş merkezinin zemin izdüşümü (doğu, kuzey; kırpılmış) ve oradaki doğal m/piksel."""
        ray = R_cw @ np.linalg.solve(K, np.array([K[0, 2], K[1, 2], 1.0]))
        r_max = 0.8 * min(self.max_range, agl * math.tan(math.radians(self.max_ray)))
        hn = math.hypot(ray[0], ray[1])
        down = -ray[2]
        dist = agl * hn / down if down > 1e-6 else np.inf
        dist = min(dist, r_max)
        o = (ray[0] / hn * dist, ray[1] / hn * dist) if hn > 1e-9 else (0.0, 0.0)
        slant = math.hypot(dist, agl)
        return np.array(o), slant / K[0, 0]

    def step(self, img, valid, K, R_cw, agl, heading_used_deg) -> GroundVOResult:
        from ..preprocess.rectify import rectify

        cur = (img, valid, K, R_cw, agl, heading_used_deg)
        prev, self.prev = self.prev, cur
        if prev is None:
            return GroundVOResult(False, 0)
        o0, g0 = self._look(prev[2], prev[3], prev[4])
        o1, g1 = self._look(K, R_cw, agl)
        w = img.shape[1]
        gsd = max(g0, g1) * w / self.canvas / self.detail     # tuval, kareyle benzer genişliği kapsasın
        size = (self.canvas, self.canvas)
        r0 = rectify(prev[0], prev[1], prev[2], prev[3], prev[4], gsd, self.max_ray, self.max_range,
                     center_m=tuple(o0), size_px=size)
        r1 = rectify(img, valid, K, R_cw, agl, gsd, self.max_ray, self.max_range, center_m=tuple(o1), size_px=size)
        g_prev = cv2.cvtColor(r0.image, cv2.COLOR_RGB2GRAY)
        g_cur = cv2.cvtColor(r1.image, cv2.COLOR_RGB2GRAY)
        m0 = cv2.erode(r0.valid, np.ones((7, 7), np.uint8))
        m1 = cv2.erode(r1.valid, np.ones((7, 7), np.uint8))
        A, _, n_inl = self.klt.estimate(g_prev, g_cur, m0, m1, self.last_A)
        if A is None:
            return GroundVOResult(False, n_inl)
        self.last_A = A
        c = np.array([(self.canvas - 1) / 2] * 2)
        tau_px = A[:, :2] @ c + A[:, 2] - c                    # tuval merkezinin kayması (px)
        tau = np.array([tau_px[0] * gsd, -tau_px[1] * gsd])    # metre, (doğu, kuzey)
        dC = -tau - (o1 - o0)
        theta = math.degrees(math.atan2(-A[1, 0], A[0, 0]))
        return GroundVOResult(True, n_inl, float(dC[0]), float(dC[1]), theta)
