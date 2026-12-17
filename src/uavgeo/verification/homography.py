"""Geometrik doğrulama: MAGSAC++ (veya RANSAC) ile homografi ve inlier sayısı."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_METHODS = {"USAC_MAGSAC": cv2.USAC_MAGSAC, "RANSAC": cv2.RANSAC}


@dataclass
class HomographyResult:
    H: np.ndarray | None          # kaynak (kare) pikseli -> hedef (harita/chunk) pikseli
    inlier_mask: np.ndarray       # [M] bool
    n_matches: int
    p0: np.ndarray | None = None  # eşleşen noktalar (kaynak), [M,2]
    p1: np.ndarray | None = None  # eşleşen noktalar (hedef), [M,2]

    def _similarity(self):
        """Inlier'lara uydurulan benzerlik dönüşümü (döndürme + tek ölçek + öteleme), 2x3 ya da None."""
        if self.H is None or self.p0 is None or self.n_inliers < 3:
            return None
        if getattr(self, "_sim_cache", None) is None:
            m = self.inlier_mask
            A, _ = cv2.estimateAffinePartial2D(self.p0[m], self.p1[m], method=cv2.LMEDS)
            self._sim_cache = (A,)
        return self._sim_cache[0]

    def similarity_rotation_deg(self) -> float:
        """Benzerlik dönüşümünün açısı, OpenCV kuralında. Homografinin perspektif/kayma
        bileşenlerinden etkilenmediği için yön tahmininde homografinin kendisinden daha kararlıdır."""
        A = self._similarity()
        return float("nan") if A is None else float(np.degrees(np.arctan2(-A[1, 0], A[0, 0])))

    def similarity_scale(self) -> float:
        """Benzerlik dönüşümünün ölçeği (hedef px / kaynak px). Az inlier'lı, kaymalı (shear)
        homografilerde det(H)'den çok daha kararlı; telemetrisiz ölçek tahmininde kullanılır."""
        A = self._similarity()
        return float("nan") if A is None else float(np.hypot(A[0, 0], A[1, 0]))

    @property
    def n_inliers(self) -> int:
        return int(self.inlier_mask.sum())

    @property
    def scale(self) -> float:
        """Homografinin ortalama ölçeği (hedef px / kaynak px)."""
        if self.H is None:
            return float("nan")
        return float(np.sqrt(abs(np.linalg.det(self.H[:2, :2]))))

    def project(self, x: float, y: float) -> tuple[float, float]:
        p = cv2.perspectiveTransform(np.float32([[[x, y]]]), self.H)[0, 0]
        return float(p[0]), float(p[1])


def estimate_homography(p0: np.ndarray, p1: np.ndarray, method: str = "USAC_MAGSAC",
                        threshold_px: float = 5.0, max_iters: int = 10000,
                        confidence: float = 0.999) -> HomographyResult:
    n = len(p0)
    if n < 4:
        return HomographyResult(None, np.zeros(n, bool), n)
    H, mask = cv2.findHomography(p0, p1, _METHODS[method], threshold_px,
                                 maxIters=max_iters, confidence=confidence)
    if H is None or mask is None:
        return HomographyResult(None, np.zeros(n, bool), n)
    # Fiziksel olarak anlamsız homografileri ele (ayna, aşırı ölçek)
    det = np.linalg.det(H[:2, :2])
    if det <= 0 or not (0.05 < np.sqrt(det) < 20):
        return HomographyResult(None, np.zeros(n, bool), n)
    return HomographyResult(H, mask.ravel().astype(bool), n, p0, p1)
