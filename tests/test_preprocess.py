"""Ön işleme (döndürme, maske, açı kuralları) testleri."""

from __future__ import annotations

import numpy as np
import pytest

from uavgeo.preprocess import (
    attribution_mask,
    homography_rotation_deg,
    keypoints_in_mask,
    rotate_image,
    wrap_deg,
)


@pytest.mark.parametrize("angle", [0, 30, -45, 90, 180, 237.5])
def test_rotation_matrix_angle_matches(angle):
    img = np.zeros((90, 160, 3), np.uint8)
    _, _, M = rotate_image(img, angle)
    assert wrap_deg(homography_rotation_deg(M) - angle) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("angle", [30, 90, 135])
def test_rotation_keeps_all_pixels_and_centre(angle):
    h, w = 90, 160
    img = np.full((h, w, 3), 200, np.uint8)
    rot, valid, M = rotate_image(img, angle)
    # Hiçbir köşe tuvalin dışına taşmamalı
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], float).T
    p = M @ corners
    assert (p[0] >= -0.5).all() and (p[0] <= rot.shape[1] - 0.5).all()
    assert (p[1] >= -0.5).all() and (p[1] <= rot.shape[0] - 0.5).all()
    # Merkez, yeni tuvalin merkezine gitmeli
    c = M @ np.array([(w - 1) / 2, (h - 1) / 2, 1.0])
    assert c[:2] == pytest.approx([(rot.shape[1] - 1) / 2, (rot.shape[0] - 1) / 2], abs=1e-6)
    # Geçerli alan yaklaşık olarak orijinal alana eşit olmalı
    assert int(valid.sum()) == pytest.approx(h * w, rel=0.03)


def test_rotate_back_is_inverse():
    rot, _, M1 = rotate_image(np.zeros((90, 160, 3), np.uint8), 40)
    _, _, M2 = rotate_image(rot, -40)
    assert wrap_deg(homography_rotation_deg(M2 @ M1)) == pytest.approx(0, abs=1e-6)


def test_attribution_mask_and_keypoint_filter():
    m = attribution_mask(100, 200, (0.85, 0.88, 1.0, 1.0))
    assert m[99, 199] == 0 and m[0, 0] == 1 and m[50, 100] == 1
    # Sağ alt kutu içi ve kutunun hemen kenarı (pay içinde) atılır; görüntü kenarı gerçek
    # piksel olduğu için tutulur.
    pts = np.array([[195.0, 95.0], [100.0, 50.0], [1.0, 1.0], [168.0, 95.0]])
    keep = keypoints_in_mask(pts, m, margin_px=4)
    assert keep.tolist() == [False, True, True, False]


def test_keypoint_filter_drops_rotation_corners():
    _, valid, _ = rotate_image(np.zeros((90, 160, 3), np.uint8), 45)
    pts = np.array([[1.0, 1.0], [valid.shape[1] / 2, valid.shape[0] / 2]])
    assert keypoints_in_mask(pts, valid).tolist() == [False, True]   # siyah köşe atılır


@pytest.mark.parametrize("a,b", [(190, -170), (-190, 170), (540, 180), (-180, 180), (0, 0)])
def test_wrap_deg(a, b):
    assert wrap_deg(a) == pytest.approx(b)


def test_boxes_mask_with_time_limits():
    from uavgeo.preprocess import boxes_mask

    boxes = [(0.8, 0.9, 1.0, 1.0), (0.0, 0.0, 0.5, 0.5)]
    m = boxes_mask(100, 200, boxes, t_s=10.0, until_s=[None, 5])      # 2. kutu 5 s'den sonra kalkar
    assert m[95, 190] == 0 and m[10, 10] == 1 and m.sum() == 100 * 200 - 10 * 40
    m = boxes_mask(100, 200, boxes, t_s=2.0, until_s=[None, 5])
    assert m[10, 10] == 0 and m[60, 120] == 1
    assert boxes_mask(10, 10, None).all()
