"""
Aşama 11 — EKF füzyonu: görsel odometri (tahmin) + harita eşlemesi ve pusula (güncelleme).

Durum: x = [E, N, ψ, s, β]
  E, N : UTM doğu/kuzey (metre)
  ψ    : pusula yönü (radyan, kuzeyden saat yönü)
  s    : odometri ölçek düzeltmesi (≈1). Odometri, irtifa "sensörü"ndeki zemin yüksekliği
         varsayımı ve çatı paralaksı yüzünden mesafeyi sistematik olarak eksik/fazla ölçer
         (es_01/B/C'de ~%4-6 eksik). s harita eşlemelerinden öğrenilir.
  β    : odometri hareket yönü sapması (radyan); küçük sabit açısal hata. Aynı şekilde öğrenilir.

Tahmin (görsel odometri, kamera gövde ekseninde u = [d_sağ, d_ileri, dψ]):
    ψ' = ψ + dψ,   φ = ψ' + β
    a  = d_sağ·cos φ + d_ileri·sin φ        (doğu bileşeni)
    b  = −d_sağ·sin φ + d_ileri·cos φ       (kuzey bileşeni)
    E' = E + s·a,   N' = N + s·b,   s' = s,   β' = β
  (görüntünün sağı = (cos ψ, −sin ψ), üstü/ileri = (sin ψ, cos ψ) doğu/kuzey ekseninde)
  Gürültü: hareketle orantılı (σ = oran·|d| + taban), dönüş için sabit; s ve β yavaş rastgele yürüyüş.
  Odometri başarısızsa hareket bilinmez: konum belirsizliği `lost_sigma_m` kadar büyütülür.

Güncelleme:
  - Harita eşlemesi: z = [E, N, ψ] (konum σ'sı inlier sayısından)
  - Pusula:          z = ψ
  Her güncellemeden önce Mahalanobis kapısı: tahminle istatistiksel olarak çelişen ölçüm
  (yanlış eşleme) reddedilir. Art arda `max_rejects` red olursa filtre yanlış yolda kabul
  edilip son ölçümle yeniden başlatılır (öğrenilen s, β korunur).
"""

from __future__ import annotations

import math

import numpy as np

# Ki-kare %99,9 eşikleri (serbestlik derecesi 1, 3)
_CHI2_999 = {1: 10.83, 3: 16.27}
_H_MAP = np.hstack([np.eye(3), np.zeros((3, 2))])
_H_YAW = np.array([[0.0, 0.0, 1.0, 0.0, 0.0]])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class PoseEKF:
    def __init__(self, vo_rel_sigma: float = 0.03, vo_abs_sigma_m: float = 0.10,
                 vo_yaw_sigma_deg: float = 0.3, lost_sigma_m: float = 5.0, lost_yaw_sigma_deg: float = 5.0,
                 scale_init_sigma: float = 0.10, scale_walk_sigma: float = 0.002,
                 bias_init_sigma_deg: float = 3.0, bias_walk_sigma_deg: float = 0.05,
                 max_rejects: int = 3, unknown_motion_sigma_m: float = 30.0):
        self.vo_rel, self.vo_abs = vo_rel_sigma, vo_abs_sigma_m
        self.vo_yaw = math.radians(vo_yaw_sigma_deg)
        self.lost_sigma, self.lost_yaw = lost_sigma_m, math.radians(lost_yaw_sigma_deg)
        self.unknown_sigma = unknown_motion_sigma_m
        self.s0, self.s_walk = scale_init_sigma, scale_walk_sigma
        self.b0, self.b_walk = math.radians(bias_init_sigma_deg), math.radians(bias_walk_sigma_deg)
        self.max_rejects = max_rejects
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.rejects = 0
        self.last_u: tuple[float, float, float] | None = None   # son odometri hareketi (sabit hız için)

    # ------------------------------------------------------------------ durum
    @property
    def initialized(self) -> bool:
        return self.x is not None

    def init(self, e: float, n: float, yaw_deg: float, sigma_pos_m: float, sigma_yaw_deg: float,
             keep_bias: bool = False) -> None:
        s, b, ps, pb = 1.0, 0.0, self.s0 ** 2, self.b0 ** 2
        if keep_bias and self.x is not None:
            s, b, ps, pb = self.x[3], self.x[4], self.P[3, 3], self.P[4, 4]
        self.x = np.array([e, n, math.radians(yaw_deg), s, b])
        self.P = np.diag([sigma_pos_m ** 2, sigma_pos_m ** 2, math.radians(sigma_yaw_deg) ** 2, ps, pb])
        self.rejects = 0
        if not keep_bias:
            self.last_u = None

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def yaw_deg(self) -> float:
        return math.degrees(_wrap(float(self.x[2]))) % 360.0

    @property
    def scale(self) -> float:
        return float(self.x[3])

    @property
    def bias_deg(self) -> float:
        return math.degrees(float(self.x[4]))

    @property
    def sigma_pos_m(self) -> float:
        """Konum belirsizliği: kovaryansın en büyük öz değerinin karekökü (1σ, metre)."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]))))

    # ------------------------------------------------------------------ tahmin
    def predict(self, d_right_m: float | None, d_fwd_m: float | None, dyaw_deg: float | None) -> None:
        if self.x is None:
            return
        walk = np.diag([0, 0, 0, self.s_walk ** 2, self.b_walk ** 2])
        if d_right_m is None:
            # Odometri yok: drone büyük ihtimalle aynı hızla gitmeye devam ediyor (sabit hız).
            # Son hareketi tekrarla, belirsizliği o hareketin büyüklüğü kadar büyüt.
            if self.last_u is None:              # hız da bilinmiyor (ör. filtre yeni başladı): geniş belirsizlik
                u = self.unknown_sigma
                self.P = self.P + np.diag([u ** 2, u ** 2, self.lost_yaw ** 2, 0, 0]) + walk
                return
            dr, df, dy = self.last_u
            self._propagate(dr, df, dy)
            extra = self.lost_sigma + 0.5 * math.hypot(dr, df)
            self.P = self.P + np.diag([extra ** 2, extra ** 2, self.lost_yaw ** 2, 0, 0])
            return
        self.last_u = (d_right_m, d_fwd_m, dyaw_deg)
        self._propagate(d_right_m, d_fwd_m, dyaw_deg)

    def _propagate(self, d_right_m: float, d_fwd_m: float, dyaw_deg: float) -> None:
        walk = np.diag([0, 0, 0, self.s_walk ** 2, self.b_walk ** 2])
        E, N, psi, s, beta = self.x
        psi2 = psi + math.radians(dyaw_deg)
        phi = psi2 + beta
        c, sn = math.cos(phi), math.sin(phi)
        a = d_right_m * c + d_fwd_m * sn
        b = -d_right_m * sn + d_fwd_m * c
        self.x = np.array([E + s * a, N + s * b, _wrap(psi2), s, beta])
        F = np.eye(5)
        F[0, 2], F[0, 3], F[0, 4] = s * b, a, s * b
        F[1, 2], F[1, 3], F[1, 4] = -s * a, b, -s * a
        G = np.zeros((5, 3))                       # ∂f/∂u, u = [d_sağ, d_ileri, dψ]
        G[0] = [s * c, s * sn, s * b]
        G[1] = [-s * sn, s * c, -s * a]
        G[2] = [0, 0, 1]
        sd = self.vo_rel * math.hypot(d_right_m, d_fwd_m) + self.vo_abs
        Q = G @ np.diag([sd ** 2, sd ** 2, self.vo_yaw ** 2]) @ G.T + walk
        self.P = F @ self.P @ F.T + Q

    # ------------------------------------------------------------------ güncelleme
    def _update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray, yaw_row: int) -> bool:
        y = z - H @ self.x
        y[yaw_row] = _wrap(y[yaw_row])
        S = H @ self.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > _CHI2_999[len(z)]:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = _wrap(self.x[2])
        I_KH = np.eye(5) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T          # Joseph biçimi (sayısal kararlılık)
        return True

    def update_map(self, e: float, n: float, yaw_deg: float, sigma_pos_m: float, sigma_yaw_deg: float,
                   init_max_sigma_m: float = float("inf"), allow_init: bool = True) -> str:
        """Harita eşlemesi ölçümü. Döndürür: 'init' | 'accepted' | 'rejected' | 'reinit' | 'skip'.
        Filtre yalnızca güvenilir bir ölçümle başlatılır / yeniden başlatılır (`allow_init` ve
        σ <= `init_max_sigma_m`); belirsiz ilk ölçümle başlamak yanlış yola sapmaya yol açar."""
        if self.x is None:
            if not allow_init or sigma_pos_m > init_max_sigma_m:
                return "skip"
            self.init(e, n, yaw_deg, sigma_pos_m, sigma_yaw_deg)
            return "init"
        R = np.diag([sigma_pos_m ** 2, sigma_pos_m ** 2, math.radians(sigma_yaw_deg) ** 2])
        if self._update(np.array([e, n, math.radians(yaw_deg)]), _H_MAP, R, yaw_row=2):
            self.rejects = 0
            return "accepted"
        self.rejects += 1
        if self.rejects >= self.max_rejects and allow_init and sigma_pos_m <= init_max_sigma_m:
            self.init(e, n, yaw_deg, sigma_pos_m, sigma_yaw_deg, keep_bias=True)
            return "reinit"
        return "rejected"

    def update_compass(self, yaw_deg: float, sigma_deg: float) -> bool:
        if self.x is None:
            return False
        return self._update(np.array([math.radians(yaw_deg)]), _H_YAW,
                            np.array([[math.radians(sigma_deg) ** 2]]), yaw_row=0)


def map_fix_sigma_m(n_inliers: int, base_m: float = 2.0, ref_inliers: int = 100) -> float:
    """Harita eşlemesinin konum belirsizliği: inlier azaldıkça büyür (100 inlier -> base_m)."""
    return base_m * math.sqrt(ref_inliers / max(n_inliers, 1))
