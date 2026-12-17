"""Aşama 4 — Girdi kaynakları: Earth Studio kare dizisi, video dosyası; sensör (yön/irtifa) ve gerçek konum."""

from __future__ import annotations

from pathlib import Path

from .earth_studio import EarthStudioSequence, Frame, GroundTruth, SequenceBase
from .video import VIDEO_EXT, VideoSequence


def open_sequence(path: str | Path, sample_fps: float | None = None):
    """Klasör türünü tanıyıp uygun okuyucuyu döndürür:
      - frames/ ya da footage/ klasörü varsa  -> EarthStudioSequence (JPEG kareler)
      - tek bir video dosyası varsa (ya da yol videonun kendisiyse) -> VideoSequence
    """
    p = Path(path)
    if p.is_file() and p.suffix.lower() in VIDEO_EXT:
        return VideoSequence(p, sample_fps)
    if not p.is_dir():
        raise FileNotFoundError(f"Sekans bulunamadı: {p}")
    if (p / "frames").is_dir() or (p / "footage").is_dir():
        if sample_fps:
            raise ValueError("--sample-fps yalnızca video kaynaklarında desteklenir (karelerde --step kullan).")
        return EarthStudioSequence(p)
    if any(f.suffix.lower() in VIDEO_EXT for f in p.iterdir()):
        return VideoSequence(p, sample_fps)
    raise FileNotFoundError(f"{p} içinde frames/, footage/ ya da video dosyası yok.")


__all__ = ["EarthStudioSequence", "Frame", "GroundTruth", "SequenceBase", "VideoSequence", "open_sequence"]
