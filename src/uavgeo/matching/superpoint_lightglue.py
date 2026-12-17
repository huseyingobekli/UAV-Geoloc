"""SuperPoint + LightGlue sarmalayıcısı: öznitelik çıkarma, eşleme, öznitelikleri diske kaydetme."""

from __future__ import annotations

import numpy as np
import torch


def pick_device(pref: str = "auto") -> torch.device:
    if pref == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def rgb_to_tensor(img_rgb: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1).float().div(255).to(device)


class SPLGMatcher:
    """SuperPoint öznitelikleri + LightGlue eşleyici.

    Öznitelikler LightGlue biçiminde (batch boyutlu) dict'lerdir:
    keypoints [1,N,2], keypoint_scores [1,N], descriptors [1,N,256], image_size [1,2].
    """

    def __init__(self, max_keypoints: int = 2048, device: str | torch.device = "auto"):
        from lightglue import LightGlue, SuperPoint

        self.device = device if isinstance(device, torch.device) else pick_device(device)
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)

    @torch.inference_mode()
    def extract(self, img_rgb: np.ndarray) -> dict:
        # resize=None: görüntüyü verildiği ölçekte işle (ölçeği biz ayarlıyoruz)
        return self.extractor.extract(rgb_to_tensor(img_rgb, self.device), resize=None)

    @torch.inference_mode()
    def match(self, f0: dict, f1: dict) -> tuple[np.ndarray, np.ndarray]:
        """Eşleşen nokta çiftleri: (p0 [M,2], p1 [M,2]) piksel, OpenCV kuralı."""
        m = self.matcher({"image0": f0, "image1": f1})
        idx = m["matches"][0]
        if idx.numel() == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        p0 = f0["keypoints"][0][idx[:, 0]].float().cpu().numpy()
        p1 = f1["keypoints"][0][idx[:, 1]].float().cpu().numpy()
        return p0, p1

    # ------------------------------------------------------------------ önbellek
    @staticmethod
    def to_cpu_half(f: dict) -> dict:
        """Diske yazmak için: CPU'ya taşı, tanımlayıcıları float16 yap (yer yarıya iner)."""
        out = {}
        for k, v in f.items():
            v = v.detach().cpu()
            out[k] = v.half() if k == "descriptors" else v
        return out

    def to_device(self, f: dict) -> dict:
        return {k: v.to(self.device).float() if v.is_floating_point() else v.to(self.device)
                for k, v in f.items()}
