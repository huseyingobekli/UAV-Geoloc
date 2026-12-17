"""
Kaba arama için global tanımlayıcı: DINOv2 (self-supervised ViT).

Her görüntü tek bir vektöre indirgenir: [CLS ; patch token ortalaması], L2 normalize.
Kare ile chunk'lar arasındaki kosinüs benzerliğine göre en benzer K chunk seçilir;
asıl karar daha sonra LightGlue + MAGSAC++ inlier sayısıyla verilir (yeniden sıralama).

İlk kullanımda model ağırlıkları torch.hub ile indirilir (ViT-S/14 ~85 MB,
%USERPROFILE%\\.cache\\torch\\hub altına).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DinoRetriever:
    def __init__(self, model: str = "dinov2_vits14", device: torch.device | None = None,
                 max_side: int = 448):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("facebookresearch/dinov2", model, verbose=False).eval().to(self.device)
        self.patch = 14
        self.max_side = max_side
        self.name = model

    def _prep(self, img_rgb: np.ndarray) -> torch.Tensor:
        h, w = img_rgb.shape[:2]
        s = self.max_side / max(h, w)
        nh = max(self.patch, int(round(h * s / self.patch)) * self.patch)
        nw = max(self.patch, int(round(w * s / self.patch)) * self.patch)
        t = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float().div(255)
        t = F.interpolate(t[None], size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)[0]
        return ((t - _MEAN) / _STD)[None].to(self.device)

    @torch.inference_mode()
    def describe(self, img_rgb: np.ndarray) -> np.ndarray:
        out = self.model.forward_features(self._prep(img_rgb))
        cls = out["x_norm_clstoken"][0]                         # [D]
        pt = out["x_norm_patchtokens"][0]                       # [N, D]
        avg = pt.mean(0)                                        # patch token'larının ortalaması
        d = torch.cat([F.normalize(cls, dim=0), F.normalize(avg, dim=0)])
        return F.normalize(d, dim=0).float().cpu().numpy()


def top_k(query: np.ndarray, db: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Kosinüs benzerliğine göre en benzer k kayıt: (indeksler, benzerlikler), büyükten küçüğe."""
    sims = db @ query
    k = min(k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]
