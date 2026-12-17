"""Video kaynağı testleri: yapay bir video + Earth Studio biçiminde telemetri."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from uavgeo.sources import EarthStudioSequence, VideoSequence, open_sequence


def _make_video(folder, n=30, w=160, h=96, fps=30, with_json=True):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n):
        img = np.full((h, w, 3), 0, np.uint8)
        img[:, :, 2] = i * 8                      # kare numarası kırmızı kanalda (BGR)
        vw.write(img)
    vw.release()
    if with_json:
        frames = [{"coordinate": {"latitude": 40.74 + i * 1e-5, "longitude": 30.32, "altitude": 400},
                   "fovVertical": 20} for i in range(n)]
        (folder / "track.json").write_text(json.dumps(
            {"width": w, "height": h, "frameRate": fps, "cameraFrames": frames}), encoding="utf-8")
    return path


def _frame_no(img):
    return int(round(img[..., 0].mean() / 8))    # RGB'de kırmızı = kanal 0


def test_video_reads_all_frames_in_order(tmp_path):
    _make_video(tmp_path / "v")
    seq = open_sequence(tmp_path / "v")
    assert isinstance(seq, VideoSequence) and len(seq) == 30 and seq.has_telemetry
    assert [_frame_no(seq.read_rgb(i)) for i in range(len(seq))] == list(range(30))
    assert seq[5].gt.lat == pytest.approx(40.74 + 5e-5)


def test_video_sampling_and_random_access(tmp_path):
    _make_video(tmp_path / "v")
    seq = VideoSequence(tmp_path / "v", sample_fps=10)          # 30 fps -> her 3. kare
    assert seq.step == 3 and len(seq) == 10 and seq.frame_rate == pytest.approx(10)
    assert [f.source_index for f in seq][:4] == [0, 3, 6, 9]
    assert seq[2].gt.lat == pytest.approx(40.74 + 6e-5)        # telemetri asıl kare numarasıyla eşleşir
    assert _frame_no(seq.read_rgb(4)) == 12
    assert _frame_no(seq.read_rgb(1)) == 3                      # geri sarma
    assert _frame_no(seq.read_rgb(9)) == 27


def test_video_without_telemetry(tmp_path):
    _make_video(tmp_path / "v", with_json=False)
    seq = open_sequence(tmp_path / "v")
    assert not seq.has_telemetry and seq[0].gt is None and len(seq) == 30


def test_telemetry_size_mismatch_is_rejected(tmp_path):
    _make_video(tmp_path / "v", n=10)
    j = json.loads((tmp_path / "v" / "track.json").read_text())
    j["width"] = 999
    (tmp_path / "v" / "track.json").write_text(json.dumps(j))
    with pytest.raises(ValueError):
        VideoSequence(tmp_path / "v")


def test_open_sequence_picks_frames_folder(tmp_path):
    d = tmp_path / "es"
    (d / "footage").mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(d / "footage" / f"x_{i:03d}.jpeg"), np.zeros((8, 8, 3), np.uint8))
    frames = [{"coordinate": {"latitude": 40.0, "longitude": 30.0, "altitude": 300}, "fovVertical": 20}] * 3
    (d / "x.json").write_text(json.dumps({"width": 8, "height": 8, "frameRate": 30, "cameraFrames": frames}))
    assert isinstance(open_sequence(d), EarthStudioSequence)
