"""
Video kaynağı: .mp4 / .mov / .avi dosyasından kare okuma (+ isteğe bağlı telemetri).

Beklenen klasör yapısı:

    data/sequences/<...>/<ad>/
    ├─ <video>.mp4         tek bir video dosyası
    └─ <telemetri>.json    (isteğe bağlı) Earth Studio 3D tracking verisi, karelerle bire bir

Örnekleme: `sample_fps` verilirse video bu hıza seyreltilir (ör. 30 fps video, sample_fps=5 ->
her 6. kare). Gerçek drone 30 fps'de kare başına yalnızca ~0,3-0,5 m ilerler; her kareyi işlemek
gereksizdir. Kare indeksleri (0..N-1) örneklenmiş dizinin indeksleridir; `Frame.source_index`
videodaki asıl kare numarasıdır.

Okuma sıralı yapılır (H.264'te rastgele erişim yavaş ve bazen hatalıdır); geriye ya da uzağa
atlanırsa video yeniden konumlandırılır.

Zaman aralığı: `start_s` / `end_s` verilirse (ya da klasördeki meta.yaml'da) yalnız o bölüm
işlenir (ör. YouTube videosunun kameranın aşağı baktığı kısmı).

Not: Telemetri (konum, irtifa, yön, eğim, görüş açısı) şimdilik Earth Studio JSON biçiminden
okunur. Telemetri yoksa 04_localize telemetrisiz kipte çalışır (ölçek ve yön görüntüden).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .earth_studio import GroundTruth, SequenceBase, load_tracking_json

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


@dataclass(frozen=True)
class VideoFrame:
    index: int            # örneklenmiş dizideki sıra
    source_index: int     # videodaki kare numarası
    gt: GroundTruth | None

    @property
    def path(self) -> None:          # EarthStudio Frame ile uyumluluk
        return None


def find_video(root: Path) -> Path:
    vids = sorted(p for p in root.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if len(vids) != 1:
        raise FileNotFoundError(f"{root} içinde tek bir video dosyası bekleniyor, bulunan: {[v.name for v in vids]}")
    return vids[0]


class VideoSequence(SequenceBase):
    def __init__(self, root: str | Path, sample_fps: float | None = None, telemetry: str | Path | None = None,
                 start_s: float | None = None, end_s: float | None = None):
        root = Path(root)
        self.video_path = root if root.is_file() else find_video(root)
        self.root = self.video_path.parent
        self.name = self.root.name

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise IOError(f"Video açılamadı: {self.video_path}")
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 30.0
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Telemetri: verilen dosya ya da klasördeki tek .json (varsa)
        gts: list[GroundTruth] | None = None
        tpath = Path(telemetry) if telemetry else None
        if tpath is None:
            jsons = sorted(self.root.glob("*.json"))
            tpath = jsons[0] if len(jsons) == 1 else None
        if tpath is not None:
            meta, gts = load_tracking_json(tpath)
            if (meta["width"], meta["height"]) != (self.width, self.height):
                raise ValueError(f"Telemetri boyutu {meta['width']}x{meta['height']} video ile uyuşmuyor "
                                 f"({self.width}x{self.height}).")
            if abs(len(gts) - n_src) > 1:
                raise ValueError(f"Telemetri kayıt sayısı ({len(gts)}) ile video kare sayısı ({n_src}) farklı.")
            n_src = min(n_src, len(gts))
        self.telemetry_path = tpath

        step = max(1, int(round(self.source_fps / sample_fps))) if sample_fps else 1
        self.step = step
        self.frame_rate = self.source_fps / step
        first = max(0, int(round((start_s or 0) * self.source_fps)))
        last = min(n_src, int(round(end_s * self.source_fps)) + 1) if end_s is not None else n_src
        if first >= last:
            raise ValueError(f"Boş zaman aralığı: {start_s} - {end_s} s (video {n_src / self.source_fps:.1f} s)")
        self.start_s, self.end_s = first / self.source_fps, (last - 1) / self.source_fps
        self.frames: list[VideoFrame] = [
            VideoFrame(k, s, gts[s] if gts is not None else None) for k, s in enumerate(range(first, last, step))]

        self._cap: cv2.VideoCapture | None = None
        self._next = 0                        # okunacak sıradaki asıl kare numarası

    def time_s(self, i: int) -> float:
        """i. (örneklenmiş) karenin videodaki zamanı (s)."""
        return self.frames[i].source_index / self.source_fps

    @property
    def has_telemetry(self) -> bool:
        return self.telemetry_path is not None

    def _open(self):
        if self._cap is None:
            self._cap = cv2.VideoCapture(str(self.video_path))
            self._next = 0

    def read_rgb(self, i: int) -> np.ndarray:
        """i. (örneklenmiş) kareyi (H, W, 3) uint8 RGB olarak okur."""
        target = self.frames[i].source_index
        self._open()
        if target < self._next or target - self._next > 4 * self.step + 30:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self._next = target
        while self._next < target:           # sıralı ilerle (grab: çözmeden atla, hızlı)
            if not self._cap.grab():
                raise IOError(f"Video {self._next}. karede bitti ({self.video_path.name}).")
            self._next += 1
        ok, img = self._cap.read()
        if not ok:
            raise IOError(f"Kare okunamadı: {target} ({self.video_path.name})")
        self._next += 1
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if getattr(self, "_cap", None) is not None:   # kurucu yarıda kaldıysa _cap hiç oluşmamış olabilir
            self._cap.release()
            self._cap = None

    def __del__(self):
        self.close()
