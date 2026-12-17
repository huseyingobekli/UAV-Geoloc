"""
Perspektif düzeltme (ortorektifikasyon): eğik kamera karesini "tepeden bakış" görüntüsüne çevirir.

Gerekenler (gerçek drone'da sensörlerden gelir):
  - kamera iç parametreleri: dikey görüş açısı (FOV) + görüntü boyutu -> K
  - gimbal eğimi (tilt; 0 = tam aşağı, 90 = ufuk) ve pusula yönü (heading) -> kamera yönelimi R
  - yerden yükseklik (AGL)
Zemin düz kabul edilir (z = 0); kamera, yerel doğu/kuzey/yukarı eksenlerinde (0, 0, AGL) noktasındadır.

Kamera eksenleri OpenCV kuralındadır (X sağ, Y aşağı, Z bakış). Yön ψ ve eğim θ için kameranın
dünya eksenlerindeki yönleri (sütunlar = kamera eksenleri, ENU'da):
    eğimsiz, kuzeye bakan: x = doğu, y = güney, z = aşağı
    θ kadar ileri eğim:    x = doğu, y = (0, −cos θ, −sin θ), z = (0, sin θ, −cos θ)
    ψ kadar saat yönünde:  yatayda ψ kadar döndür (kuzey -> (sin ψ, cos ψ))
Bu kural Earth Studio camera.json'dan çözülen yönelimle aynıdır (bkz. sources/earth_studio.py).

Çıktı görüntüsü: kuzey yukarıda, `gsd` m/piksel; T (3x3) çıktı pikselini kameranın tam altındaki
noktaya göre zemin koordinatına (doğu, kuzey; metre) götürür. Geçerlilik maskesi: kare içinde kalan,
kameranın önünde olan ve bakış açısı dikeyden `max_ray_deg`'den küçük / uzaklığı `max_range_m`'den
kısa olan zemin noktaları (ufka yakın, aşırı gerilmiş bölgeler atılır).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def camera_matrix(width: int, height: int, fov_vertical_deg: float) -> np.ndarray:
    f = (height / 2) / math.tan(math.radians(fov_vertical_deg) / 2)
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])


def camera_rotation(heading_deg: float, tilt_deg: float) -> np.ndarray:
    """R_cw: sütunları kamera eksenleri (x, y, z), yerel ENU'da."""
    t = math.radians(tilt_deg)
    base = np.array([[1.0, 0.0, 0.0],
                     [0.0, -math.cos(t), math.sin(t)],
                     [0.0, -math.sin(t), -math.cos(t)]])          # sütunlar: x, y, z
    p = math.radians(heading_deg)
    Rz = np.array([[math.cos(p), math.sin(p), 0.0],
                   [-math.sin(p), math.cos(p), 0.0],
                   [0.0, 0.0, 1.0]])                              # kuzey -> (sin ψ, cos ψ)
    return Rz @ base


def ground_to_image(K: np.ndarray, R_cw: np.ndarray, agl_m: float) -> np.ndarray:
    """Zemin (doğu, kuzey, 1) [kameranın altındaki noktaya göre, metre] -> görüntü pikseli homografisi."""
    R = R_cw.T                                   # dünya -> kamera
    t = -R @ np.array([0.0, 0.0, agl_m])
    return K @ np.column_stack([R[:, 0], R[:, 1], t])


@dataclass
class Rectified:
    image: np.ndarray
    valid: np.ndarray
    T: np.ndarray            # çıktı px -> zemin (doğu, kuzey) m, kameranın altına göre
    gsd: float

    @property
    def nadir_px(self) -> tuple[float, float]:
        """Kameranın tam altındaki noktanın çıktı görüntüsündeki pikseli (görüntü dışında olabilir)."""
        p = np.linalg.solve(self.T, np.array([0.0, 0.0, 1.0]))
        return float(p[0] / p[2]), float(p[1] / p[2])


def _footprint(Hgi: np.ndarray, K: np.ndarray, R_cw: np.ndarray, w: int, h: int, agl: float, r_max: float):
    """Görüntü kenarlarından zemine inen ışınların (kırpılmış) zemin noktaları."""
    n = 40
    xs = np.concatenate([np.linspace(0, w - 1, n), np.full(n, w - 1), np.linspace(w - 1, 0, n), np.zeros(n)])
    ys = np.concatenate([np.zeros(n), np.linspace(0, h - 1, n), np.full(n, h - 1), np.linspace(h - 1, 0, n)])
    rays = R_cw @ np.linalg.solve(K, np.vstack([xs, ys, np.ones_like(xs)]))     # ENU'da ışın yönleri
    horiz = rays[:2]
    hn = np.maximum(np.hypot(horiz[0], horiz[1]), 1e-9)
    down = -rays[2]
    # Zemine iniş uzaklığı: aşağı bakan ışında agl·(yatay/dikey); yukarı/yatay ışın sonsuz -> r_max'a kırp
    dist = np.where(down > 1e-6, agl * hn / np.maximum(down, 1e-6), np.inf)
    dist = np.minimum(dist, r_max)
    return horiz / hn * dist


def rectify(img: np.ndarray, valid: np.ndarray, K: np.ndarray, R_cw: np.ndarray, agl_m: float,
            gsd_m: float, max_ray_deg: float = 70.0, max_range_m: float = 800.0,
            center_m: tuple[float, float] | None = None, size_px: tuple[int, int] | None = None,
            max_size_px: int = 2000) -> Rectified | None:
    """Kareyi zemine izdüşürür. `center_m`/`size_px` verilirse o pencere (sabit tuval) üretilir,
    verilmezse görünen (kırpılmış) zemin alanını kapsayan en küçük pencere seçilir."""
    h, w = img.shape[:2]
    Hgi = ground_to_image(K, R_cw, agl_m)
    r_max = min(max_range_m, agl_m * math.tan(math.radians(max_ray_deg)))
    if size_px is None:
        g = _footprint(Hgi, K, R_cw, w, h, agl_m, r_max)
        e0, e1, n0, n1 = g[0].min(), g[0].max(), g[1].min(), g[1].max()
        if not np.isfinite([e0, e1, n0, n1]).all() or e1 - e0 < 2 * gsd_m or n1 - n0 < 2 * gsd_m:
            return None
        ow, oh = int(math.ceil((e1 - e0) / gsd_m)), int(math.ceil((n1 - n0) / gsd_m))
        if max(ow, oh) > max_size_px:                       # çok büyük çıktı: gsd'yi büyüt
            gsd_m *= max(ow, oh) / max_size_px
            ow, oh = int(math.ceil((e1 - e0) / gsd_m)), int(math.ceil((n1 - n0) / gsd_m))
        ce, cn = (e0 + e1) / 2, (n0 + n1) / 2
    else:
        (ow, oh), (ce, cn) = size_px, center_m
    # Çıktı px (u, v) -> zemin (e, n): e = ce + (u - (ow-1)/2)·gsd,  n = cn − (v − (oh-1)/2)·gsd
    T = np.array([[gsd_m, 0, ce - (ow - 1) / 2 * gsd_m],
                  [0, -gsd_m, cn + (oh - 1) / 2 * gsd_m],
                  [0, 0, 1.0]])
    M = Hgi @ T                                             # çıktı px -> kaynak px
    out = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderValue=0)
    vout = cv2.warpPerspective(valid, M, (ow, oh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                               borderValue=0)
    # Kameranın önünde olma + menzil koşulu (warpPerspective arkadaki noktaları da yansıtabilir)
    uu, vv = np.meshgrid(np.arange(ow, dtype=np.float32), np.arange(oh, dtype=np.float32))
    ge = T[0, 0] * uu + T[0, 2]
    gn = T[1, 1] * vv + T[1, 2]
    depth = M[2, 0] * uu + M[2, 1] * vv + M[2, 2]
    ok = (depth > 0) & (np.hypot(ge, gn) <= r_max)
    vout = (vout.astype(bool) & ok).astype(np.uint8)
    out[vout == 0] = 0
    return Rectified(out, vout, T, gsd_m)
