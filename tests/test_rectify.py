"""Perspektif düzeltme (eğik kamera -> tepeden bakış) testleri, yapay zemin dokusuyla."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from uavgeo.preprocess.rectify import camera_matrix, camera_rotation, ground_to_image, rectify


def test_nadir_north_axes():
    R = camera_rotation(0.0, 0.0)
    assert R[:, 0] == pytest.approx([1, 0, 0])      # x = doğu
    assert R[:, 1] == pytest.approx([0, -1, 0])     # y (görüntü aşağısı) = güney
    assert R[:, 2] == pytest.approx([0, 0, -1])     # z (bakış) = aşağı


@pytest.mark.parametrize("heading,tilt", [(0, 30), (90, 45), (225, 60)])
def test_view_direction(heading, tilt):
    z = camera_rotation(heading, tilt)[:, 2]
    p = math.radians(heading)
    t = math.radians(tilt)
    # Bakış: yatayda yön ψ'ye, dikeyde nadirden θ kadar eğik
    assert z == pytest.approx([math.sin(p) * math.sin(t), math.cos(p) * math.sin(t), -math.cos(t)], abs=1e-12)


def _ground_texture(size_m=600, gsd=0.5, seed=0):
    n = int(size_m / gsd)
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n), np.float32)
    for s in (4, 8, 16, 32, 64):
        img += cv2.resize(rng.random((n // s + 1, n // s + 1)).astype(np.float32), (n, n)) * s
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.merge([img, img, img]), gsd


@pytest.mark.parametrize("heading,tilt", [(0, 0), (30, 35), (300, 55)])
def test_rectify_recovers_ground(heading, tilt):
    """Yapay zemini eğik kameradan 'çek', sonra düzelt: aynı zemin noktaları üst üste gelmeli."""
    ground, g_gsd = _ground_texture()
    n = ground.shape[0]
    # Zemin dokusu: piksel (u, v) -> (doğu, kuzey) = ((u - n/2)·gsd, (n/2 - v)·gsd); kamera merkezin üstünde
    G2T = np.array([[1 / g_gsd, 0, n / 2], [0, -1 / g_gsd, n / 2], [0, 0, 1]])   # zemin m -> doku px
    w, h, agl = 960, 540, 150.0
    K = camera_matrix(w, h, 30.0)
    R = camera_rotation(heading, tilt)
    Hgi = ground_to_image(K, R, agl)
    frame = cv2.warpPerspective(ground, Hgi @ np.linalg.inv(G2T), (w, h))      # doku px -> görüntü
    r = rectify(frame, np.ones((h, w), np.uint8), K, R, agl, gsd_m=g_gsd, max_ray_deg=75)
    assert r is not None
    # Düzeltilmiş görüntüyü dokunun aynı bölgesiyle karşılaştır
    ref = cv2.warpPerspective(ground, G2T @ r.T, (r.image.shape[1], r.image.shape[0]), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    m = cv2.erode(r.valid, np.ones((9, 9), np.uint8)).astype(bool)
    assert m.sum() > 1000
    diff = np.abs(r.image[..., 0].astype(float) - ref[..., 0].astype(float))[m]
    assert np.median(diff) < 6
    # Kameranın tam altı, zemin koordinatında (0, 0) olmalı
    nx, ny = r.nadir_px
    e = r.T @ np.array([nx, ny, 1.0])
    assert e[:2] / e[2] == pytest.approx([0, 0], abs=1e-6)


def test_points_behind_camera_are_masked():
    K = camera_matrix(640, 360, 20.0)
    R = camera_rotation(0.0, 70.0)
    r = rectify(np.full((360, 640, 3), 200, np.uint8), np.ones((360, 640), np.uint8), K, R, 100.0, 0.5,
                max_ray_deg=85, center_m=(0.0, 0.0), size_px=(800, 800))
    # Kameranın gerisi (güney yarısı, ışın arkaya düşer) geçersiz olmalı
    assert r.valid[500:, :].sum() == 0
