"""
Koordinat modülü ve chunk ızgarası testleri.

Gerçek haritaya ihtiyaç duymaz: her test, kampüs koordinatlarında küçük yapay bir
GeoTIFF üretir. Çalıştırma:  python -m pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uavgeo.geo import GeoReference
from uavgeo.mapdb import (
    build_chunk_grid,
    compute_texture_scores,
    load_chunks_sqlite,
    read_chunk_rgb,
    save_chunks_sqlite,
)

CRS = "EPSG:32636"
X0, Y0, GSD = 274000.0, 4514000.0, 0.5   # sol üst köşe (UTM 36N) ve m/piksel
W, H = 1000, 800


@pytest.fixture()
def raster(tmp_path):
    path = tmp_path / "test.tif"
    rng = np.random.default_rng(0)
    data = rng.integers(0, 255, size=(3, H, W), dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8",
                       crs=CRS, transform=from_origin(X0, Y0, GSD, GSD)) as dst:
        dst.write(data)
    return path, data


@pytest.fixture()
def georef(raster):
    return GeoReference.from_raster(raster[0])


# ---------------------------------------------------------------------------- geo

def test_basic_properties(georef):
    assert georef.gsd == pytest.approx(GSD)
    assert georef.bounds == pytest.approx((X0, Y0 - H * GSD, X0 + W * GSD, Y0))


def test_pixel_center_convention(georef):
    # Sol üst pikselin MERKEZİ (0,0): köşeden yarım piksel içeride olmalı
    e, n = georef.pixel_to_map(0, 0)
    assert (float(e), float(n)) == pytest.approx((X0 + GSD / 2, Y0 - GSD / 2))
    # Sol üst pikselin köşesi (-0.5, -0.5) = haritanın köşesi
    e, n = georef.pixel_to_map(-0.5, -0.5)
    assert (float(e), float(n)) == pytest.approx((X0, Y0))


def test_pixel_map_roundtrip(georef):
    rng = np.random.default_rng(1)
    x = rng.uniform(0, W, 500)
    y = rng.uniform(0, H, 500)
    x2, y2 = georef.map_to_pixel(*georef.pixel_to_map(x, y))
    assert np.allclose(x, x2, atol=1e-9) and np.allclose(y, y2, atol=1e-9)


def test_latlon_roundtrip(georef):
    rng = np.random.default_rng(2)
    x = rng.uniform(0, W, 200)
    y = rng.uniform(0, H, 200)
    lat, lon = georef.pixel_to_latlon(x, y)
    x2, y2 = georef.latlon_to_pixel(lat, lon)
    assert np.max(np.hypot(x - x2, y - y2)) < 1e-6


def test_known_campus_point(georef):
    # Kongre Merkezi (40.7412, 30.3294) -> UTM 36N, pyproj ile bağımsız hesaplanan değer
    e, n = georef.latlon_to_map(40.7412, 30.3294)
    assert e == pytest.approx(274510.0, abs=1.0)
    assert n == pytest.approx(4513459.5, abs=1.0)


def test_contains_pixel_scalar_and_array(georef):
    assert georef.contains_pixel(0, 0) is True
    assert georef.contains_pixel(W, 0) is False
    inside = georef.contains_pixel(np.array([-0.5, 0.0, W - 0.5, 10.0]), np.array([0.0, -0.6, 0.0, H - 1.0]))
    assert inside.tolist() == [True, False, False, True]


def test_rejects_rotated_raster():
    from affine import Affine

    with pytest.raises(ValueError):
        GeoReference(Affine(0.5, 0.1, X0, 0.0, -0.5, Y0), CRS, W, H)


# ---------------------------------------------------------------------------- chunks

@pytest.mark.parametrize("size,overlap", [(256, 0.5), (200, 0.25), (512, 0.0), (300, 0.5)])
def test_full_coverage_and_edges(georef, size, overlap):
    chunks = build_chunk_grid(georef, size, overlap)
    cover = np.zeros((H, W), dtype=bool)
    for c in chunks:
        assert 0 <= c.px_x0 and c.px_x0 + size <= W
        assert 0 <= c.px_y0 and c.px_y0 + size <= H
        cover[c.px_y0:c.px_y0 + size, c.px_x0:c.px_x0 + size] = True
    assert cover.all(), "her piksel en az bir chunk'ta olmalı"
    # Son sütun/satır kenara hizalı
    assert max(c.px_x0 for c in chunks) == W - size
    assert max(c.px_y0 for c in chunks) == H - size


def test_neighbors(georef):
    chunks = build_chunk_grid(georef, 256, 0.5)
    by_id = {c.id: c for c in chunks}
    n_rows = max(c.grid_row for c in chunks) + 1
    n_cols = max(c.grid_col for c in chunks) + 1
    for c in chunks:
        for nid in c.neighbors:
            assert c.id in by_id[nid].neighbors, "komşuluk simetrik olmalı"
        corner = c.grid_row in (0, n_rows - 1) and c.grid_col in (0, n_cols - 1)
        edge = c.grid_row in (0, n_rows - 1) or c.grid_col in (0, n_cols - 1)
        assert len(c.neighbors) == (3 if corner else 5 if edge else 8)


def test_chunk_bounds_match_pixels(georef):
    chunks = build_chunk_grid(georef, 256, 0.5)
    c = chunks[len(chunks) // 2]
    assert c.utm_xmin == pytest.approx(X0 + c.px_x0 * GSD)
    assert c.utm_ymax == pytest.approx(Y0 - c.px_y0 * GSD)
    assert c.utm_xmax - c.utm_xmin == pytest.approx(256 * GSD)
    # Merkez, chunk'ın orta noktası olmalı
    assert c.center_e == pytest.approx((c.utm_xmin + c.utm_xmax) / 2)
    assert c.center_n == pytest.approx((c.utm_ymin + c.utm_ymax) / 2)


def test_read_chunk_rgb(raster, georef):
    path, data = raster
    c = build_chunk_grid(georef, 256, 0.5)[5]
    img = read_chunk_rgb(path, c)
    assert img.shape == (256, 256, 3)
    expected = data[:, c.px_y0:c.px_y0 + 256, c.px_x0:c.px_x0 + 256].transpose(1, 2, 0)
    assert np.array_equal(img, expected)


def test_sqlite_roundtrip(raster, georef, tmp_path):
    path, _ = raster
    chunks = build_chunk_grid(georef, 256, 0.5)
    compute_texture_scores(path, chunks)
    db = tmp_path / "chunks.sqlite"
    save_chunks_sqlite(db, chunks, {"chunk_size_px": 256, "crs": CRS})
    meta, loaded = load_chunks_sqlite(db)
    assert meta == {"chunk_size_px": 256, "crs": CRS}
    assert loaded == chunks


def test_sqlite_roundtrip_without_texture(georef, tmp_path):
    # Doku skoru hesaplanmamış (NaN) chunk'lar da geri okunduğunda "aynı" sayılmalı
    chunks = build_chunk_grid(georef, 256, 0.5)
    db = tmp_path / "chunks.sqlite"
    save_chunks_sqlite(db, chunks, {})
    _, loaded = load_chunks_sqlite(db)
    assert all(a.same_as(b) for a, b in zip(chunks, loaded))


def test_texture_scores_unaligned_positions(raster, georef):
    # Konumlar 4'e bölünmediğinde de (size=200, overlap=0.25 -> adım 150) skor sonlu olmalı
    path, _ = raster
    chunks = build_chunk_grid(georef, 200, 0.25)
    compute_texture_scores(path, chunks)
    assert all(np.isfinite(c.texture) and c.texture > 0 for c in chunks)
