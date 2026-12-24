"""
Referans haritayı örtüşen kare parçalara (chunk) bölme ve chunk veritabanı.

Bir chunk, haritada `size` x `size` piksellik bir penceredir. Komşu chunk'lar
`overlap` oranında örtüşür; adım (stride) = size * (1 - overlap).
Son satır/sütun, haritanın kenarı da kapsansın diye kenara hizalanır.

Chunk görüntüleri diske kopyalanmaz; gerektiğinde GeoTIFF'ten pencere olarak okunur.
Veritabanı (SQLite) sadece chunk'ların konum bilgisini ve komşuluklarını tutar.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from uavgeo.geo import GeoReference


@dataclass
class Chunk:
    id: int
    grid_row: int
    grid_col: int
    px_x0: int          # sol üst köşe, piksel (sütun)
    px_y0: int          # sol üst köşe, piksel (satır)
    px_size: int
    utm_xmin: float
    utm_ymin: float
    utm_xmax: float
    utm_ymax: float
    center_e: float
    center_n: float
    center_lat: float
    center_lon: float
    texture: float = float("nan")
    neighbors: list[int] = field(default_factory=list)

    @property
    def window(self) -> tuple[int, int, int, int]:
        """(x0, y0, genişlik, yükseklik) piksel penceresi."""
        return self.px_x0, self.px_y0, self.px_size, self.px_size

    def same_as(self, other: "Chunk") -> bool:
        """Alan alan karşılaştırma; dataclass `==`'den farklı olarak NaN == NaN kabul edilir
        (doku skoru hesaplanmamış chunk'lar kayıt/yükleme sonrası da eşit sayılır)."""
        a, b = asdict(self), asdict(other)
        for k in a:
            x, y = a[k], b[k]
            if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
                continue
            if x != y:
                return False
        return True


# ---------------------------------------------------------------------------- ızgara

def _positions(length: int, size: int, stride: int) -> list[int]:
    pos = list(range(0, length - size + 1, stride))
    if pos[-1] != length - size:
        pos.append(length - size)  # kenarı kapsamak için son pencereyi kenara hizala
    return pos


def build_chunk_grid(georef: GeoReference, size_px: int, overlap: float) -> list[Chunk]:
    """Haritanın tamamını kapsayan örtüşen chunk ızgarasını üretir."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap 0 ile 1 arasında olmalı (1 hariç).")
    if size_px > min(georef.width, georef.height):
        raise ValueError(f"Chunk boyutu ({size_px}px) haritadan büyük ({georef.width}x{georef.height}).")
    stride = max(1, int(round(size_px * (1.0 - overlap))))

    xs = _positions(georef.width, size_px, stride)
    ys = _positions(georef.height, size_px, stride)
    n_rows, n_cols = len(ys), len(xs)

    chunks: list[Chunk] = []
    for r, y0 in enumerate(ys):
        for c, x0 in enumerate(xs):
            xmin, ymax = georef.corner_to_map(x0, y0)
            xmax, ymin = georef.corner_to_map(x0 + size_px, y0 + size_px)
            ce, cn = georef.corner_to_map(x0 + size_px / 2, y0 + size_px / 2)
            lat, lon = georef.map_to_latlon(ce, cn)
            cid = r * n_cols + c
            neighbors = [
                (r + dr) * n_cols + (c + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < n_rows and 0 <= c + dc < n_cols
            ]
            chunks.append(Chunk(
                id=cid, grid_row=r, grid_col=c, px_x0=x0, px_y0=y0, px_size=size_px,
                utm_xmin=float(xmin), utm_ymin=float(ymin), utm_xmax=float(xmax), utm_ymax=float(ymax),
                center_e=float(ce), center_n=float(cn), center_lat=float(lat), center_lon=float(lon),
                neighbors=neighbors,
            ))
    return chunks


# ---------------------------------------------------------------------------- görüntü okuma

def read_chunk_rgb(raster_path, chunk: Chunk) -> np.ndarray:
    """Chunk'ı GeoTIFF'ten okur; (H, W, 3) uint8 RGB döndürür."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(raster_path) as src:
        data = src.read(indexes=[1, 2, 3], window=Window(*chunk.window))
    return np.ascontiguousarray(data.transpose(1, 2, 0))


def read_overview_rgb(raster_path, factor: int) -> np.ndarray:
    """Haritanın tamamını `factor` kat küçültülmüş (ortalama ile) RGB olarak okur."""
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(raster_path) as src:
        h, w = src.height // factor, src.width // factor
        data = src.read(indexes=[1, 2, 3], out_shape=(3, h, w), resampling=Resampling.average)
    return np.ascontiguousarray(data.transpose(1, 2, 0))


def read_region_rgb(raster_path, x0: int, y0: int, w: int, h: int, out_w: int | None = None,
                    out_h: int | None = None) -> np.ndarray:
    """Haritanın (x0, y0, w, h) piksel penceresini okur; çıktı boyutu verilirse ortalama ile küçültür.

    Büyük haritalarda (ör. 10 km = 22 000 px) haritanın tamamını belleğe almadan, yalnızca
    gereken bölgeyi gereken çözünürlükte okumak için. Pencere harita sınırlarına kırpılır.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    with rasterio.open(raster_path) as src:
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        w, h = min(int(w), src.width - x0), min(int(h), src.height - y0)
        out_w, out_h = out_w or w, out_h or h
        data = src.read(indexes=[1, 2, 3], window=Window(x0, y0, w, h), out_shape=(3, out_h, out_w),
                        resampling=Resampling.average)
    return np.ascontiguousarray(data.transpose(1, 2, 0))


def compute_texture_scores(raster_path, chunks: list[Chunk], factor: int = 4) -> None:
    """Her chunk için doku skoru: gri tonda ortalama gradyan büyüklüğü (küçültülmüş haritada).

    Düşük skor = az detay (su, düz tarla, sık orman). Bu chunk'larda eşleşme zor olacak;
    skor ileride aramada ve sonuç analizinde kullanılacak. Sonuç chunk.texture'a yazılır.
    """
    import cv2

    ov = read_overview_rgb(raster_path, factor)
    gray = cv2.cvtColor(ov, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    h, w = mag.shape
    for ch in chunks:
        # Chunk sınırlarını küçültülmüş haritaya yuvarlayarak taşı (konum factor'e bölünmese de kaymasın)
        x0 = min(w - 1, int(round(ch.px_x0 / factor)))
        y0 = min(h - 1, int(round(ch.px_y0 / factor)))
        x1 = max(x0 + 1, min(w, int(round((ch.px_x0 + ch.px_size) / factor))))
        y1 = max(y0 + 1, min(h, int(round((ch.px_y0 + ch.px_size) / factor))))
        ch.texture = float(mag[y0:y1, x0:x1].mean())


# ---------------------------------------------------------------------------- kayıt / yükleme

def file_sha256(path, block: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


_COLUMNS = [f for f in Chunk.__dataclass_fields__]  # sıra dataclass ile aynı


def save_chunks_sqlite(path, chunks: list[Chunk], meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        con.execute("""
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY, grid_row INTEGER, grid_col INTEGER,
                px_x0 INTEGER, px_y0 INTEGER, px_size INTEGER,
                utm_xmin REAL, utm_ymin REAL, utm_xmax REAL, utm_ymax REAL,
                center_e REAL, center_n REAL, center_lat REAL, center_lon REAL,
                texture REAL, neighbors TEXT
            )""")
        con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
        rows = []
        for ch in chunks:
            d = asdict(ch)
            d["neighbors"] = json.dumps(d["neighbors"])
            rows.append(tuple(d[c] for c in _COLUMNS))
        con.executemany(f"INSERT INTO chunks VALUES ({','.join('?' * len(_COLUMNS))})", rows)
        con.commit()
    finally:
        con.close()


def load_chunks_sqlite(path) -> tuple[dict, list[Chunk]]:
    con = sqlite3.connect(path)
    try:
        meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
        cur = con.execute(f"SELECT {','.join(_COLUMNS)} FROM chunks ORDER BY id")
        chunks = []
        for row in cur:
            d = dict(zip(_COLUMNS, row))
            d["neighbors"] = json.loads(d["neighbors"])
            # SQLite NaN'ı NULL olarak saklar; hesaplanmamış doku skorunu tekrar NaN yap
            if d["texture"] is None:
                d["texture"] = float("nan")
            chunks.append(Chunk(**d))
    finally:
        con.close()
    return meta, chunks


def save_chunks_geojson(path, chunks: list[Chunk], georef: GeoReference) -> None:
    """Chunk sınırlarını QGIS'te açılabilecek GeoJSON (WGS84 enlem/boylam) olarak yazar."""
    features = []
    for ch in chunks:
        es = [ch.utm_xmin, ch.utm_xmax, ch.utm_xmax, ch.utm_xmin, ch.utm_xmin]
        ns = [ch.utm_ymax, ch.utm_ymax, ch.utm_ymin, ch.utm_ymin, ch.utm_ymax]
        lats, lons = georef.map_to_latlon(es, ns)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon",
                         "coordinates": [[[round(float(lo), 8), round(float(la), 8)] for la, lo in zip(lats, lons)]]},
            "properties": {"id": ch.id, "row": ch.grid_row, "col": ch.grid_col,
                           "texture": round(ch.texture, 3),
                           "center_lat": round(ch.center_lat, 7), "center_lon": round(ch.center_lon, 7)},
        })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)


def build_meta(raster_path, georef: GeoReference, size_px: int, overlap: float, chunks: list[Chunk]) -> dict:
    n_rows = max(c.grid_row for c in chunks) + 1
    n_cols = max(c.grid_col for c in chunks) + 1
    return {
        "reference_map": str(Path(raster_path).name),
        "reference_sha256": file_sha256(raster_path),
        "crs": georef.crs,
        "gsd_m": georef.gsd,
        "map_width_px": georef.width,
        "map_height_px": georef.height,
        "map_bounds_utm": list(georef.bounds),
        "chunk_size_px": size_px,
        "chunk_size_m": size_px * georef.gsd,
        "overlap": overlap,
        "stride_px": int(round(size_px * (1 - overlap))),
        "grid_rows": n_rows,
        "grid_cols": n_cols,
        "n_chunks": len(chunks),
        "pixel_convention": "OpenCV: piksel merkezleri tam sayılarda",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def db_name(size_px: int, overlap: float) -> str:
    return f"chunks_s{size_px}_o{int(round(overlap * 100))}"
