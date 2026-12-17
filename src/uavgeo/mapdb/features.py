"""
Aşama 3 — Chunk öznitelik önbelleği.

Her chunk için (1) SuperPoint yerel öznitelikleri ve (2) DINOv2 global tanımlayıcısı bir kez
hesaplanır ve data/cache altına yazılır. Önbellek; referans haritanın SHA-256 özeti,
chunk sayısı ve model ayarlarıyla etiketlenir — bunlardan biri değişirse yeniden hesaplanır.

torch'a bağımlı olduğu için mapdb/__init__.py'den dışa aktarılmaz:
    from uavgeo.mapdb.features import load_or_build_local, load_or_build_global
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .chunks import Chunk, read_chunk_rgb


def _valid(cache: dict, tag: dict) -> bool:
    return isinstance(cache, dict) and cache.get("tag") == tag


def load_or_build_local(path: Path, raster_path, chunks: list[Chunk], matcher, tag: dict,
                        progress: bool = True) -> list[dict]:
    """SuperPoint öznitelikleri (chunk başına bir dict, CPU/float16). Döndürür: liste[dict]."""
    path = Path(path)
    if path.exists():
        cache = torch.load(path, weights_only=False)
        if _valid(cache, tag):
            return cache["features"]
    feats = []
    it = _progress(chunks, "SuperPoint (chunk)", progress)
    for ch in it:
        feats.append(matcher.to_cpu_half(matcher.extract(read_chunk_rgb(raster_path, ch))))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "features": feats}, path)
    return feats


def load_or_build_global(path: Path, raster_path, chunks: list[Chunk], retriever, tag: dict,
                         progress: bool = True) -> np.ndarray:
    """DINOv2 tanımlayıcıları: [n_chunks, D] float32, L2 normalize."""
    path = Path(path)
    if path.exists():
        cache = torch.load(path, weights_only=False)
        if _valid(cache, tag):
            return cache["descriptors"]
    it = _progress(chunks, "DINOv2 (chunk)", progress)
    desc = np.stack([retriever.describe(read_chunk_rgb(raster_path, ch)) for ch in it]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "descriptors": desc}, path)
    return desc


def _progress(items, desc, enabled):
    if not enabled:
        return items
    try:
        from tqdm import tqdm

        return tqdm(items, desc=desc, ncols=90)
    except ImportError:
        return items
