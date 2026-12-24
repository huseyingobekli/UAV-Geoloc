"""Kare ön işleme: harita ölçeğine getirme, döndürme (kuzeye hizalama) ve geçerlilik maskesi.

Geçerlilik maskesi (uint8, 1 = geçerli piksel) kare ile birlikte her dönüşümden geçer:
atıf yazısı / HUD bölgeleri ve döndürmeden doğan siyah köşeler 0'dır. Anahtar noktalar
bu maskeye göre süzülür.

Açı kuralı (OpenCV): `angle_deg` pozitifse görüntü saat yönünün TERSİNE döner.
Kamera saat yönünde ψ derece dönmüşse (pusula yönü ψ), görüntüdeki sahne ψ kadar saat
yönünün tersine döner; kuzeye hizalamak için görüntü -ψ ile döndürülür.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def scale_to_map(img: np.ndarray, frame_gsd_m: float, map_gsd_m: float) -> tuple[np.ndarray, float]:
    """Kareyi haritanın m/piksel değerine yeniden ölçekler.
    Döndürür: (ölçeklenmiş görüntü, ölçek = yeni px / eski px)."""
    s = frame_gsd_m / map_gsd_m
    h, w = img.shape[:2]
    nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (nw, nh), interpolation=interp), s


def resize_mask(mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    return cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)


def attribution_mask(h: int, w: int, box_frac=None) -> np.ndarray:
    """Tamamı geçerli (1) maske; `box_frac` = (x0, y0, x1, y1) oranlı kutu 0 yapılır."""
    m = np.ones((h, w), np.uint8)
    if box_frac is not None:
        x0, y0, x1, y1 = box_frac
        m[int(y0 * h):int(math.ceil(y1 * h)), int(x0 * w):int(math.ceil(x1 * w))] = 0
    return m


def boxes_mask(h: int, w: int, boxes, t_s: float | None = None, until_s=None) -> np.ndarray:
    """Birden çok oranlı kutuyu (x0, y0, x1, y1) 0 yapan maske. `until_s[i]` verilmişse (None değilse)
    i. kutu yalnız t_s < until_s[i] iken uygulanır (ör. videonun başındaki başlık yazısı)."""
    m = np.ones((h, w), np.uint8)
    for j, box in enumerate(boxes or []):
        lim = until_s[j] if until_s is not None and j < len(until_s) else None
        if lim is not None and t_s is not None and t_s >= float(lim):
            continue
        x0, y0, x1, y1 = box
        m[int(y0 * h):int(math.ceil(y1 * h)), int(x0 * w):int(math.ceil(x1 * w))] = 0
    return m


def rotate_image(img: np.ndarray, angle_deg: float, valid: np.ndarray | None = None,
                 out_size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Görüntüyü merkezi etrafında döndürür; tuval, hiçbir piksel kesilmeyecek kadar büyütülür
    (ya da `out_size` = (genişlik, yükseklik) verilirse o boyutta, merkezlenmiş olarak üretilir).
    Döndürür: (döndürülmüş görüntü, döndürülmüş geçerlilik maskesi, M [3x3]: eski px -> yeni px)."""
    h, w = img.shape[:2]
    if valid is None:
        valid = np.ones((h, w), np.uint8)
    if abs(angle_deg) % 360 < 1e-9 and out_size is None:
        return img, valid, np.eye(3)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    if out_size is not None:
        nw, nh = out_size
    else:
        # 1e-6: kayan nokta hatası 90°'de tuvali 1 px büyütmesin (cos 90° ~ 6e-17)
        nw, nh = int(math.ceil(h * s + w * c - 1e-6)), int(math.ceil(h * c + w * s - 1e-6))
    M[0, 2] += (nw - 1) / 2 - cx
    M[1, 2] += (nh - 1) / 2 - cy
    rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    vrot = cv2.warpAffine(valid, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
    return rot, vrot, np.vstack([M, [0, 0, 1]])


def keypoints_in_mask(pts: np.ndarray, mask: np.ndarray, margin_px: int = 4) -> np.ndarray:
    """Noktalar maskenin geçerli bölgesinde mi (kenarlardan `margin_px` içeride)? [M] bool.
    Kenar payı, döndürmeden doğan siyah köşe sınırındaki sahte noktaları da eler."""
    m = mask
    if margin_px > 0:
        m = cv2.erode(mask, np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8))
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, m.shape[1] - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, m.shape[0] - 1)
    return m[y, x] > 0


def homography_rotation_deg(H: np.ndarray) -> float:
    """Homografinin döndürme açısı, OpenCV kuralında (rotate_image ile aynı işaret)."""
    return math.degrees(math.atan2(-H[1, 0], H[0, 0]))


def wrap_deg(a: float) -> float:
    """Açıyı (-180, 180] aralığına getirir."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a
