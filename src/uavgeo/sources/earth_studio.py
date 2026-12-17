"""
Google Earth Studio kare dizisi + 3D tracking verisi (camera.json).

Beklenen klasör yapısı (bkz. data/README.md):

    data/sequences/<ad>/
    ├─ frames/        <proje>_000.jpeg, <proje>_001.jpeg, ...
    ├─ camera.json    Earth Studio "3D Tracking Data" çıktısı (SADECE değerlendirme)
    └─ meta.yaml      (isteğe bağlı) notlar

camera.json içinden kullanılanlar:
    width, height, frameRate, cameraFrames[i].coordinate.{latitude, longitude, altitude},
    cameraFrames[i].fovVertical

Notlar
------
- `altitude` Earth Studio'nun kamera irtifasıdır (metre). Yere göre mi deniz seviyesine göre mi
  olduğu proje ayarına bağlıdır; yerden yükseklik (AGL) bu yüzden ayrıca tahmin edilir.
- `cameraFrames[i].position`, yarıçapı R = 6 371 000 m + irtifa olan KÜRESEL bir dünyada
  yer merkezli (x, y, z) konumdur (WGS84 elipsoidi değil). Konum için `coordinate` esas alınır;
  `position` yalnızca yerel doğu/kuzey/yukarı eksenlerini kurmak için kullanılır.
- `cameraFrames[i].rotation` (x, y, z derece): dünya eksenlerinde z -> y -> x sırasıyla
  (extrinsic zyx = intrinsic xyz) uygulanan Euler açıları, R = Rx · Ry · Rz. R'nin sütunları
  kameranın eksenleridir ve OpenCV kuralındadır: X sağ, Y aşağı, Z bakış yönü.
  Doğrulama: es_01 ve B'de (tilt 0, pan 0) Z = tam aşağı, -Y = kuzey; C'de hesaplanan yön
  Earth Studio'daki pan keyframe'leriyle (0/15/45/90/150°) birebir örtüşür.
  Buradan: pusula yönü ψ = görüntünün "yukarı" ekseninin (-Y) kuzeyden saat yönünde açısı,
  eğim (tilt) = bakış ekseninin nadirle yaptığı açı.
- Gerçek konum sistemin girdisi DEĞİLDİR; yalnızca tahminin hatasını ölçmek için okunur.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_IMG_EXT = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class GroundTruth:
    """Bir karenin gerçek kamera konumu (Earth Studio'dan)."""

    lat: float
    lon: float
    altitude_m: float
    fov_vertical_deg: float
    heading_deg: float = 0.0     # pusula yönü ψ: görüntü üstü, kuzeyden saat yönünde (derece)
    tilt_deg: float = 0.0        # bakış ekseninin nadirden sapması (0 = tam aşağı)


@dataclass(frozen=True)
class Frame:
    index: int
    path: Path
    gt: GroundTruth


def _rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera_heading_tilt(rotation: dict, position: dict) -> tuple[float, float]:
    """Earth Studio rotation + position -> (pusula yönü ψ, eğim) derece. Bkz. modül notları."""
    R = _rot("x", rotation["x"]) @ _rot("y", rotation["y"]) @ _rot("z", rotation["z"])
    p = np.array([position["x"], position["y"], position["z"]], dtype=float)
    up = p / np.linalg.norm(p)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    img_up = -R[:, 1]                      # OpenCV: Y aşağı -> -Y görüntünün üstü
    heading = math.degrees(math.atan2(img_up @ east, img_up @ north)) % 360.0
    tilt = math.degrees(math.acos(float(np.clip(R[:, 2] @ -up, -1.0, 1.0))))
    return heading, tilt


def find_tracking_json(root: Path) -> Path:
    """Klasördeki Earth Studio tracking dosyası: camera.json ya da (tek) *.json."""
    cam_path = root / "camera.json"
    if cam_path.exists():
        return cam_path
    jsons = sorted(root.glob("*.json"))
    if len(jsons) != 1:
        raise FileNotFoundError(
            f"{root} içinde camera.json (ya da tek bir .json) bulunamadı. "
            "Earth Studio render'ında 3D Tracking Data açık olmalı.")
    return jsons[0]


def load_tracking_json(path: Path) -> tuple[dict, list[GroundTruth]]:
    """Earth Studio 3D tracking JSON -> (üst bilgi: width/height/frameRate, kare başına GroundTruth)."""
    with open(path, encoding="utf-8") as f:
        cam = json.load(f)
    meta = {"width": int(cam["width"]), "height": int(cam["height"]),
            "frame_rate": float(cam.get("frameRate", 0) or 0)}
    gts = []
    for c in cam["cameraFrames"]:
        co = c["coordinate"]
        if "rotation" in c and "position" in c:
            heading, tilt = camera_heading_tilt(c["rotation"], c["position"])
        else:
            heading, tilt = 0.0, 0.0
        gts.append(GroundTruth(float(co["latitude"]), float(co["longitude"]), float(co["altitude"]),
                               float(c["fovVertical"]), heading, tilt))
    return meta, gts


class SequenceBase:
    """Kare dizilerinin ortak arayüzü (Earth Studio kareleri, video). Alt sınıflar `frames`,
    `width`, `height`, `frame_rate`, `name` ve `read_rgb(i)` sağlar."""

    frames: list
    width: int
    height: int

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        return self.frames[i]

    def __iter__(self):
        return iter(self.frames)

    @property
    def fov_horizontal_deg(self) -> float:
        """Yatay görüş açısı (ilk karenin dikey açısı ve en-boy oranından)."""
        v = math.radians(self.frames[0].gt.fov_vertical_deg)
        return math.degrees(2 * math.atan(math.tan(v / 2) * self.width / self.height))

    def gsd_at_agl(self, agl_m: float, i: int = 0) -> float:
        """Kamera yerden `agl_m` metre yüksekte ve tam aşağı bakıyorsa karenin m/piksel değeri."""
        v = math.radians(self.frames[i].gt.fov_vertical_deg)
        return 2 * agl_m * math.tan(v / 2) / self.height

    def agl_from_gsd(self, gsd_m: float, i: int = 0) -> float:
        """`gsd_at_agl`'nin tersi: m/piksel -> yerden yükseklik."""
        v = math.radians(self.frames[i].gt.fov_vertical_deg)
        return gsd_m * self.height / (2 * math.tan(v / 2))

    def gt_latlon(self) -> np.ndarray:
        """(N, 2) dizi: her karenin (enlem, boylam) gerçek konumu."""
        return np.array([[f.gt.lat, f.gt.lon] for f in self.frames])


class EarthStudioSequence(SequenceBase):
    """Earth Studio sekansı (JPEG kareler): kare yolları + her karenin gerçek konumu."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.name = self.root.name
        # Düzenlenmiş yapı (frames/ + camera.json) ya da Earth Studio'nun ham çıktısı
        # (footage/ + <proje>.json) kabul edilir.
        cam_path = find_tracking_json(self.root)
        frames_dir = next((self.root / d for d in ("frames", "footage") if (self.root / d).is_dir()), None)
        if frames_dir is None:
            raise FileNotFoundError(f"{self.root} içinde frames/ ya da footage/ klasörü yok.")
        meta, gts = load_tracking_json(cam_path)
        self.width, self.height, self.frame_rate = meta["width"], meta["height"], meta["frame_rate"]

        paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in _IMG_EXT)
        if len(paths) != len(gts):
            raise ValueError(f"Kare sayısı ({len(paths)}) ile camera.json kayıt sayısı ({len(gts)}) farklı.")
        self.frames: list[Frame] = [Frame(i, p, gt) for i, (p, gt) in enumerate(zip(paths, gts))]

    def read_rgb(self, i: int) -> np.ndarray:
        """i. kareyi (H, W, 3) uint8 RGB olarak okur."""
        import cv2

        img = cv2.imread(str(self.frames[i].path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Kare okunamadı: {self.frames[i].path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
