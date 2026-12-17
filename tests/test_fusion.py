"""EKF füzyonu ve KLT odometri testleri (yapay veriyle)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from uavgeo.fusion import PoseEKF, map_fix_sigma_m
from uavgeo.vo import KLTOdometry


def _simulate(ekf: PoseEKF, true_scale: float, heading_deg: float, steps: int, step_m: float,
              map_every: int, rng, map_sigma=1.0):
    """Düz uçuş: odometri mesafeyi true_scale ile çarpılmış ölçer (sistematik hata)."""
    psi = math.radians(heading_deg)
    pos = np.array([1000.0, 2000.0])
    ekf.init(*pos, heading_deg, 1.0, 1.0)
    errs = []
    for k in range(1, steps + 1):
        pos = pos + step_m * np.array([math.sin(psi), math.cos(psi)])
        ekf.predict(0.0, step_m * true_scale, 0.0)          # ileri hareket, ölçek hatalı
        if k % map_every == 0:
            z = pos + rng.normal(0, map_sigma, 2)
            ekf.update_map(*z, heading_deg, map_sigma, 2.0)
        errs.append(np.linalg.norm(np.array(ekf.position) - pos))
    return np.array(errs)


def test_ekf_learns_odometry_scale():
    rng = np.random.default_rng(0)
    ekf = PoseEKF()
    errs = _simulate(ekf, true_scale=0.95, heading_deg=30, steps=200, step_m=10, map_every=5, rng=rng)
    # Odometri %5 eksik ölçüyor -> filtre ölçek düzeltmesini ~1/0.95 olarak öğrenmeli
    assert ekf.scale == pytest.approx(1 / 0.95, abs=0.01)
    assert np.mean(errs[-50:]) < 2.0


def test_ekf_rejects_wrong_map_fix_then_reinitialises():
    ekf = PoseEKF(max_rejects=3)
    ekf.init(0.0, 0.0, 0.0, 1.0, 1.0)
    assert ekf.update_map(500.0, 0.0, 0.0, 2.0, 3.0) == "rejected"     # 500 m uzakta: yanlış eşleme
    assert ekf.position == pytest.approx((0.0, 0.0))
    assert ekf.update_map(500.0, 0.0, 0.0, 2.0, 3.0) == "rejected"
    assert ekf.update_map(500.0, 0.0, 0.0, 2.0, 3.0) == "reinit"       # ısrarlıysa filtre yanlış yoldadır
    assert ekf.position == pytest.approx((500.0, 0.0))


def test_ekf_prediction_axes():
    """Yön 90° (doğu): ileri hareket doğuya, sağa hareket güneye gitmeli."""
    ekf = PoseEKF()
    ekf.init(0.0, 0.0, 90.0, 1.0, 1.0)
    ekf.predict(0.0, 10.0, 0.0)
    assert ekf.position == pytest.approx((10.0, 0.0), abs=1e-9)
    ekf.predict(5.0, 0.0, 0.0)
    assert ekf.position == pytest.approx((10.0, -5.0), abs=1e-9)


def test_ekf_uncertainty_grows_without_fixes_and_shrinks_with_fix():
    ekf = PoseEKF()
    ekf.init(0.0, 0.0, 0.0, 1.0, 1.0)
    s0 = ekf.sigma_pos_m
    for _ in range(20):
        ekf.predict(0.0, 10.0, 0.0)
    s1 = ekf.sigma_pos_m
    ekf.update_map(*ekf.position, 0.0, 1.0, 2.0)
    assert s1 > s0 and ekf.sigma_pos_m < s1


def test_yaw_wraps_through_north():
    ekf = PoseEKF()
    ekf.init(0.0, 0.0, 359.0, 1.0, 1.0)
    assert ekf.update_compass(1.0, 1.0)                                  # 359° -> 1°: 2° fark, 358° değil
    assert ekf.yaw_deg == pytest.approx(0.0, abs=0.6) or ekf.yaw_deg == pytest.approx(360.0, abs=0.6)


def test_map_fix_sigma_grows_with_fewer_inliers():
    assert map_fix_sigma_m(100, 2.0) == pytest.approx(2.0)
    assert map_fix_sigma_m(25, 2.0) == pytest.approx(4.0)


def _texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for s in (4, 8, 16, 32):
        img += cv2.resize(rng.random((h // s + 1, w // s + 1)).astype(np.float32), (w, h)) * s
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.merge([img, img, img])


@pytest.mark.parametrize("dx,dy,rot", [(20, 0, 0), (0, -15, 0), (10, 5, 3)])
def test_klt_motion_signs(dx, dy, rot):
    """Sahne görüntüde (dx, dy) kayarsa kamera (-dx, -dy) gitmiştir; sahne +θ (saat yönü tersi)
    dönerse kamera saat yönünde θ dönmüştür (dyaw = +θ)."""
    big = _texture(800, 1200, seed=1)
    h, w = 540, 960
    cx, cy = 600, 400
    frame0 = big[cy - h // 2: cy + h // 2, cx - w // 2: cx + w // 2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), rot, 1.0)
    M[:, 2] += (dx, dy)
    frame1 = cv2.warpAffine(frame0, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    vo = KLTOdometry(work_width=480)
    vo.step(frame0)
    r = vo.step(frame1)
    assert r.ok
    assert r.d_right_px == pytest.approx(-dx, abs=1.5)
    assert r.d_down_px == pytest.approx(-dy, abs=1.5)
    assert r.dyaw_deg == pytest.approx(rot, abs=0.3)
