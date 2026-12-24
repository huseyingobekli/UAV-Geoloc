"""
Sayısal yükseklik modeli (DEM) ve zemin yüksekliği.

Earth Studio kamera irtifası deniz seviyesine göredir; yerden yükseklik (AGL) = irtifa - zemin.
Büyük bir alanda zemin yerden yere değişir (Sakarya: Adapazarı ovası ~35 m, Esentepe tepeleri ~200 m,
güneybatı tepeleri ~360 m). DEM ile her karede kameranın tam altındaki zemin okunur: gerçek drone'daki
lazer altimetrenin (rangefinder) benzetimi. Konum bilgisi kullanılmaz, yalnızca "sensör" ölçümüdür.

Kaynak: Copernicus GLO-30 DEM (30 m, EPSG:4326, AWS'de açık veri). Bir yüzey modelidir (DSM): şehirde
çatıları ve ağaçları da kısmen içerir; kalan sabit fark `ground_dem_offset_m` ile düzeltilir.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Dem:
    """GeoTIFF DEM'i (EPSG:4326) belleğe alır ve enlem/boylamda çift doğrusal (bilinear) örnekler."""

    def __init__(self, path, bounds_latlon: tuple[float, float, float, float] | None = None, margin_deg: float = 0.01):
        """bounds_latlon: (lat_min, lon_min, lat_max, lon_max); verilirse yalnızca bu kutu (+ pay) okunur."""
        import rasterio
        from rasterio.windows import Window, from_bounds

        self.path = Path(path)
        with rasterio.open(self.path) as src:
            if src.crs is None or src.crs.to_epsg() != 4326:
                raise ValueError(f"DEM EPSG:4326 (enlem/boylam) olmalı, {src.crs} geldi: {self.path}")
            if bounds_latlon is not None:
                la0, lo0, la1, lo1 = bounds_latlon
                win = from_bounds(lo0 - margin_deg, la0 - margin_deg, lo1 + margin_deg, la1 + margin_deg, src.transform)
                win = win.round_offsets().round_lengths().intersection(Window(0, 0, src.width, src.height))
            else:
                win = Window(0, 0, src.width, src.height)
            self.z = src.read(1, window=win).astype(np.float32)
            t = src.window_transform(win)
            self.nodata = src.nodata
        self.lon0, self.dlon, self.lat0, self.dlat = t.c, t.a, t.f, t.e          # dlat < 0
        if self.nodata is not None:
            self.z[self.z == self.nodata] = np.nan

    def elevation(self, lat, lon):
        """Zemin yüksekliği (m, deniz seviyesine göre). Skaler ya da dizi alır; kapsam dışı -> nan."""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        # Piksel merkezleri tam sayılarda (affine köşe kuralından 0.5 kaydır)
        x = (lon - self.lon0) / self.dlon - 0.5
        y = (lat - self.lat0) / self.dlat - 0.5
        h, w = self.z.shape
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        inside = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
        xc, yc = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
        fx, fy = x - xc, y - yc
        z = self.z
        v = (z[yc, xc] * (1 - fx) * (1 - fy) + z[yc, xc + 1] * fx * (1 - fy)
             + z[yc + 1, xc] * (1 - fx) * fy + z[yc + 1, xc + 1] * fx * fy)
        v = np.where(inside, v, np.nan)
        return float(v) if v.ndim == 0 else v


class GroundModel:
    """Bir sekans için zemin yüksekliği kaynağı. Öncelik:
      1. sekans klasöründeki meta.yaml -> ground_elevation_m  (sabit, ör. kampüs uçuşları: 215 m kalibre)
      2. sources.earth_studio.ground_dem  (DEM, kare başına kameranın altı) + ground_dem_offset_m
      3. sources.earth_studio.ground_elevation_m  (alan için sabit)
    """

    def __init__(self, cfg: dict, seq=None, bounds_latlon=None):
        from uavgeo.config import project_path, sequence_ground_override

        es = cfg["sources"]["earth_studio"]
        self.constant = sequence_ground_override(seq)
        self.dem = None
        self.offset = float(es.get("ground_dem_offset_m", 0.0) or 0.0)
        self.source = "meta.yaml"
        if self.constant is None and es.get("ground_dem"):
            self.dem = Dem(project_path(es["ground_dem"]), bounds_latlon)
            self.source = f"DEM ({Path(es['ground_dem']).name}, düzeltme {self.offset:+g} m)"
        elif self.constant is None:
            self.constant = float(es["ground_elevation_m"])
            self.source = "alan ayarı (sabit)"

    def at(self, lat: float, lon: float) -> float:
        if self.dem is None:
            return self.constant
        z = self.dem.elevation(lat, lon)
        if not np.isfinite(z):
            raise ValueError(f"DEM kapsamı dışında: {lat:.5f}, {lon:.5f}")
        return float(z) + self.offset

    def describe(self) -> str:
        return self.source + (f": {self.constant:g} m" if self.dem is None else "")
