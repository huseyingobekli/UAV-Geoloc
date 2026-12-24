"""
Adım 0 — Ortam kontrolü
=======================

Projeye başlamadan önce Python, GPU (CUDA), OpenCV (MAGSAC++), Rasterio/GDAL,
pyproj ve SuperPoint + LightGlue'nun bu bilgisayarda doğru çalıştığını test eder.

Çalıştırma (proje klasöründe, sanal ortam aktifken):
    python scripts/00_check_env.py

Çıktı:
    - Konsolda her kontrol için [ OK ] / [UYARI] / [HATA] satırı
    - outputs/env_report.json  (sürümler + ölçümler; tekrarlanabilirlik için)

Not: İlk çalıştırmada SuperPoint ve LightGlue ağırlıkları GitHub'dan indirilir
(internet gerekir, birkaç MB).
"""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"



def _area_from_config() -> tuple[float, float, str]:
    """Örnek noktayı ve metrik CRS'i ayar dosyasından okur (--config, UAVGEO_CONFIG ya da
    configs/default.yaml). Bu script ortam kurulmadan da çalışabilmeli; bu yüzden uavgeo paketine
    bağımlı değil ve YAML okunamazsa varsayılanlara döner. Alan dosyasında olmayan anahtarlar
    'extends' ile devralınan dosyadan okunur."""
    import os

    defaults = (40.7412, 30.3294, "EPSG:32636")
    path = os.environ.get("UAVGEO_CONFIG") or "configs/default.yaml"
    if "--config" in sys.argv[:-1]:
        path = sys.argv[sys.argv.index("--config") + 1]
    try:
        import yaml

        area: dict = {}
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        while p is not None:
            with open(p, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            area = {**(cfg.get("area") or {}), **area}
            p = p.parent / cfg["extends"] if cfg.get("extends") else None
        return float(area["center_lat"]), float(area["center_lon"]), str(area["crs_metric"])
    except Exception:  # noqa: BLE001
        return defaults


# Örnek nokta (SAÜ Kültür ve Kongre Merkezi, yaklaşık) ve UTM 36N
CAMPUS_LAT, CAMPUS_LON, UTM_EPSG = _area_from_config()

RESULTS: list[tuple[str, str, str]] = []
REPORT: dict = {"checks": {}, "versions": {}, "errors": {}}
CHECKS = []


def record(name: str, status: str, detail: str = "", **data) -> None:
    RESULTS.append((name, status, detail))
    REPORT["checks"][name] = {"status": status, "detail": detail, **data}
    print(f"[{status:^5}] {name}: {detail}")


def check(name: str):
    """Her kontrolü izole çalıştırır: biri hata verse de diğerleri devam eder."""

    def deco(fn):
        def wrapper():
            try:
                fn(name)
            except Exception as e:  # noqa: BLE001
                record(name, "HATA", f"{type(e).__name__}: {e}")
                REPORT["errors"][name] = traceback.format_exc()

        CHECKS.append(wrapper)
        return fn

    return deco


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def corner_error(H_est: np.ndarray, H_true: np.ndarray, w: int, h: int) -> float:
    """İki homografinin görüntü köşelerini ne kadar farklı yere taşıdığı (piksel, ortalama)."""
    import cv2

    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(c, H_est)
    b = cv2.perspectiveTransform(c, H_true)
    return float(np.linalg.norm(a - b, axis=2).mean())


def make_test_homography(w: int, h: int) -> np.ndarray:
    """Bilinen bir dönüşüm: 15° dönme, 0.85 ölçek, kaydırma ve hafif perspektif."""
    cx, cy = w / 2, h / 2
    ang = np.deg2rad(15)
    s = 0.85
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    R = np.array([[s * np.cos(ang), -s * np.sin(ang), 0],
                  [s * np.sin(ang), s * np.cos(ang), 0],
                  [0, 0, 1]], dtype=np.float64)
    T2 = np.array([[1, 0, cx + 25], [0, 1, cy - 15], [0, 0, 1]], dtype=np.float64)
    P = np.array([[1, 0, 0], [0, 1, 0], [2e-5, -1e-5, 1]], dtype=np.float64)
    return T2 @ R @ T1 @ P


def make_texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Hava görüntüsüne benzeyen yapay doku: çok ölçekli gürültü + 'bina' dikdörtgenleri."""
    import cv2

    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for s in (2, 4, 8, 16, 32):
        noise = rng.random((h // s + 1, w // s + 1)).astype(np.float32)
        img += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * s
    img = cv2.normalize(img, None, 0, 200, cv2.NORM_MINMAX)
    for _ in range(60):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        bw, bh = int(rng.integers(12, 60)), int(rng.integers(12, 60))
        cv2.rectangle(img, (x, y), (x + bw, y + bh), float(rng.integers(0, 255)), -1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.merge([img, (img * 0.9).astype(np.uint8), (img * 0.8).astype(np.uint8)])


# ---------------------------------------------------------------------------
# Kontroller
# ---------------------------------------------------------------------------

@check("Python")
def _python(name):
    v = sys.version_info
    REPORT["system"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    detail = f"{v.major}.{v.minor}.{v.micro} | {platform.system()} {platform.release()}"
    if (v.major, v.minor) < (3, 10):
        record(name, "HATA", detail + " -> Python 3.10+ gerekli (3.12 öneriliyor)")
    else:
        record(name, "OK", detail)


@check("Paket sürümleri")
def _versions(name):
    pkgs = ["numpy", "opencv-python", "rasterio", "pyproj", "pandas", "PyYAML",
            "matplotlib", "folium", "tqdm", "torch", "torchvision", "kornia", "lightglue"]
    missing = []
    for p in pkgs:
        try:
            REPORT["versions"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            REPORT["versions"][p] = None
            missing.append(p)
    try:
        import rasterio
        REPORT["versions"]["GDAL"] = rasterio.__gdal_version__
    except Exception:  # noqa: BLE001
        pass
    if missing:
        record(name, "HATA", "Eksik paket: " + ", ".join(missing))
    else:
        short = ", ".join(f"{k} {v}" for k, v in REPORT["versions"].items()
                          if k in ("torch", "opencv-python", "rasterio", "GDAL", "lightglue"))
        record(name, "OK", short)


@check("PyTorch + CUDA")
def _torch(name):
    import torch

    cuda_build = torch.version.cuda
    if not torch.cuda.is_available():
        hint = ("Kurulu torch CPU sürümü (torch.version.cuda=None). README adım 3'teki "
                "pytorch.org komutuyla yeniden kur." if cuda_build is None else
                f"torch CUDA {cuda_build} için derlenmiş ama GPU görülmüyor: NVIDIA sürücüsünü "
                "güncelle; nvidia-smi'deki 'CUDA Version' bu değerden düşük olmamalı.")
        record(name, "UYARI", f"GPU kullanılamıyor. {hint}", torch_cuda_build=cuda_build)
        return

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    vram_gb = props.total_memory / 1024**3
    cap = f"{props.major}.{props.minor}"

    # Küçük bir matris çarpımı benchmark'ı (GPU'nun gerçekten çalıştığını gösterir)
    a = torch.randn(2048, 2048, device=dev)
    b = torch.randn(2048, 2048, device=dev)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 20
    for _ in range(n):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    tflops = 2 * 2048**3 / dt / 1e12

    record(name, "OK",
           f"{props.name} | {vram_gb:.1f} GB VRAM | compute {cap} | CUDA {cuda_build} | "
           f"matmul ~{tflops:.1f} TFLOPS (fp32)",
           gpu=props.name, vram_gb=round(vram_gb, 2), compute_capability=cap,
           torch_cuda_build=cuda_build, matmul_tflops_fp32=round(tflops, 2))


@check("OpenCV MAGSAC++ / RANSAC")
def _opencv(name):
    import cv2

    if not hasattr(cv2, "USAC_MAGSAC"):
        record(name, "HATA", f"cv2.USAC_MAGSAC yok (OpenCV {cv2.__version__}); >= 4.5 gerekli")
        return

    rng = np.random.default_rng(1)
    w, h = 640, 480
    H_true = make_test_homography(w, h)
    n, outlier_ratio = 300, 0.4
    src = rng.uniform([0, 0], [w, h], size=(n, 2)).astype(np.float32)
    dst = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H_true).reshape(-1, 2)
    dst += rng.normal(0, 0.7, dst.shape).astype(np.float32)          # ölçüm gürültüsü
    k = int(n * outlier_ratio)
    dst[:k] = rng.uniform([0, 0], [w, h], size=(k, 2))                # %40 yanlış eşleşme

    out = {}
    for label, flag in (("RANSAC", cv2.RANSAC), ("MAGSAC++", cv2.USAC_MAGSAC)):
        t0 = time.perf_counter()
        H, mask = cv2.findHomography(src, dst, flag, 3.0, maxIters=5000, confidence=0.999)
        ms = (time.perf_counter() - t0) * 1000
        err = corner_error(H, H_true, w, h) if H is not None else float("inf")
        out[label] = {"corner_err_px": round(err, 3), "inliers": int(mask.sum()) if mask is not None else 0,
                      "time_ms": round(ms, 2)}

    m = out["MAGSAC++"]
    status = "OK" if m["corner_err_px"] < 2.0 else "UYARI"
    record(name, status,
           f"OpenCV {cv2.__version__} | %40 aykırı veride köşe hatası: "
           f"RANSAC {out['RANSAC']['corner_err_px']:.2f} px, MAGSAC++ {m['corner_err_px']:.2f} px",
           **out)


@check("pyproj (UTM 36N <-> enlem/boylam)")
def _pyproj(name):
    from pyproj import Transformer

    zone = int((CAMPUS_LON + 180) // 6) + 1
    fwd = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
    inv = Transformer.from_crs(UTM_EPSG, "EPSG:4326", always_xy=True)
    e, n = fwd.transform(CAMPUS_LON, CAMPUS_LAT)
    lon2, lat2 = inv.transform(e, n)
    # Gidiş-dönüş hatası (metreye yaklaşık çevrim)
    err_m = np.hypot((lat2 - CAMPUS_LAT) * 111_320,
                     (lon2 - CAMPUS_LON) * 111_320 * np.cos(np.deg2rad(CAMPUS_LAT)))
    status = "OK" if zone == 36 and err_m < 1e-3 else "HATA"
    record(name, status,
           f"Kampüs -> UTM zone {zone}: E={e:.1f} m, N={n:.1f} m | gidiş-dönüş hatası {err_m:.2e} m",
           utm_zone=zone, easting=round(e, 2), northing=round(n, 2), roundtrip_err_m=float(err_m))


@check("Rasterio GeoTIFF (piksel <-> koordinat)")
def _rasterio(name):
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin

    fwd = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
    inv = Transformer.from_crs(UTM_EPSG, "EPSG:4326", always_xy=True)
    e, n = fwd.transform(CAMPUS_LON, CAMPUS_LAT)

    gsd = 0.25  # m/piksel
    size = 400  # 400 px * 0.25 m = 100 m x 100 m test haritası
    transform = from_origin(e - size * gsd / 2, n + size * gsd / 2, gsd, gsd)
    data = make_texture(size, size).transpose(2, 0, 1)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "test_map.tif"
        with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=3,
                           dtype="uint8", crs=UTM_EPSG, transform=transform) as dst:
            dst.write(data)
        with rasterio.open(path) as src:
            crs_ok = src.crs.to_string() == UTM_EPSG
            row, col = size // 2, size // 2
            x, y = src.xy(row, col, offset="ul")  # piksel -> UTM (pikselin sol üst köşesi)
            r2, c2 = src.index(x, y)              # UTM -> piksel
            lon, lat = inv.transform(x, y)        # UTM -> enlem/boylam
            res = src.res

    ok = crs_ok and (r2, c2) == (row, col) and abs(res[0] - gsd) < 1e-9
    record(name, "OK" if ok else "HATA",
           f"GDAL {rasterio.__gdal_version__} | piksel ({row},{col}) -> E={x:.2f}, N={y:.2f} -> "
           f"enlem {lat:.6f}, boylam {lon:.6f} -> piksel ({r2},{c2})",
           crs_ok=crs_ok, pixel_roundtrip=[int(r2), int(c2)])


@check("SuperPoint + LightGlue + MAGSAC++ (uçtan uca)")
def _lightglue(name):
    import cv2
    import torch
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import rbd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = 480, 640
    img0 = make_texture(h, w, seed=3)
    H_true = make_test_homography(w, h)
    img1 = cv2.warpPerspective(img0, H_true, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_tensor(im):
        return torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(device)

    t0_load = time.perf_counter()
    extractor = SuperPoint(max_num_keypoints=1024).eval().to(device)
    matcher = LightGlue(features="superpoint").eval().to(device)
    load_s = time.perf_counter() - t0_load

    im0, im1 = to_tensor(img0), to_tensor(img1)

    def run():
        with torch.inference_mode():
            f0 = extractor.extract(im0)
            f1 = extractor.extract(im1)
            m01 = matcher({"image0": f0, "image1": f1})
        return f0, f1, m01

    run()  # ısınma (warm-up)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        f0, f1, m01 = run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None

    f0, f1, m01 = [rbd(x) for x in (f0, f1, m01)]
    matches = m01["matches"]
    p0 = f0["keypoints"][matches[:, 0]].cpu().numpy()
    p1 = f1["keypoints"][matches[:, 1]].cpu().numpy()

    H_est, mask = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999)
    inliers = int(mask.sum()) if mask is not None else 0
    err = corner_error(H_est, H_true, w, h) if H_est is not None else float("inf")
    ms = float(np.median(times) * 1000)

    status = "OK" if (err < 3.0 and inliers >= 50) else "UYARI"
    mem = f" | tepe VRAM {peak_mb:.0f} MB" if peak_mb is not None else ""
    record(name, status,
           f"{device.type.upper()} | {len(matches)} eşleşme, {inliers} inlier | köşe hatası {err:.2f} px | "
           f"çift başına {ms:.0f} ms (2 çıkarım + eşleme){mem}",
           device=device.type, matches=int(len(matches)), inliers=inliers,
           corner_err_px=round(err, 3), pair_time_ms=round(ms, 1), model_load_s=round(load_s, 2),
           peak_vram_mb=None if peak_mb is None else round(peak_mb, 1))


# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 78)
    print(" UAV geo-localization — ortam kontrolü")
    print("=" * 78)
    for fn in CHECKS:
        fn()

    n_ok = sum(s == "OK" for _, s, _ in RESULTS)
    n_warn = sum(s == "UYARI" for _, s, _ in RESULTS)
    n_err = sum(s == "HATA" for _, s, _ in RESULTS)
    print("-" * 78)
    print(f" Özet: {n_ok} OK, {n_warn} UYARI, {n_err} HATA")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "env_report.json"
    REPORT["summary"] = {"ok": n_ok, "warn": n_warn, "error": n_err,
                         "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    report_path.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f" Rapor: {report_path}")
    if REPORT["errors"]:
        print(" Hata ayrıntıları rapordaki 'errors' bölümünde.")
    print("=" * 78)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
