"""
Koordinat dönüşümleri: piksel <-> harita (UTM 36N, metre) <-> enlem/boylam.

Piksel kuralı (ÖNEMLİ)
----------------------
Bu modüldeki tüm piksel koordinatları OpenCV / LightGlue kuralındadır:
    x = sütun, y = satır, piksel MERKEZLERİ tam sayılardadır.
    Sol üst pikselin merkezi (0, 0); sol üst pikselin köşesi (-0.5, -0.5).

GeoTIFF'in affine dönüşümü ise piksel KÖŞELERİNİ kullanır (sol üst köşe = (0, 0)).
Aradaki 0.5 piksellik fark burada tek bir yerde ele alınır; projenin geri kalanı
bunu düşünmek zorunda kalmaz. (0.45 m/piksel haritada 0.5 piksel = ~0.23 m.)

Eksen/sıra kuralı
-----------------
- Harita koordinatları: (E, N) = (doğu, kuzey), metre
- Coğrafi koordinatlar fonksiyonlarda her zaman (lat, lon) = (enlem, boylam) sırasıyla
  alınır ve döndürülür. (pyproj içeride always_xy=True ile (lon, lat) kullanır.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from affine import Affine
from pyproj import Transformer

WGS84 = "EPSG:4326"


@dataclass
class GeoReference:
    """Kuzeye hizalı (döndürülmemiş) bir raster haritanın coğrafi referansı."""

    transform: Affine
    crs: str
    width: int
    height: int
    _to_ll: Transformer = field(init=False, repr=False)
    _from_ll: Transformer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        t = self.transform
        if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
            raise ValueError("Harita döndürülmüş (affine b/d sıfır değil). Kuzeye hizalı GeoTIFF bekleniyor.")
        if t.a <= 0 or t.e >= 0:
            raise ValueError("Beklenmeyen eksen yönü: x doğuya, y güneye artmalı.")
        if abs(t.a + t.e) > 1e-9:
            raise ValueError(f"Piksel kare değil: {t.a} x {-t.e}")
        self._to_ll = Transformer.from_crs(self.crs, WGS84, always_xy=True)
        self._from_ll = Transformer.from_crs(WGS84, self.crs, always_xy=True)

    # ------------------------------------------------------------------ oluşturma
    @classmethod
    def from_raster(cls, path) -> "GeoReference":
        import rasterio

        with rasterio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"{path} dosyasında CRS bilgisi yok.")
            return cls(src.transform, src.crs.to_string(), src.width, src.height)

    @classmethod
    def from_extent(cls, extent_utm, gsd: float, crs: str) -> "GeoReference":
        """Henüz dosyası olmayan bir harita için: [xmin, xmax, ymin, ymax] kapsamı ve m/piksel değerinden
        (ör. QGIS'ten alınmadan önce uçuş planlamak için)."""
        xmin, xmax, ymin, ymax = (float(v) for v in extent_utm)
        width, height = int(round((xmax - xmin) / gsd)), int(round((ymax - ymin) / gsd))
        return cls(Affine(gsd, 0.0, xmin, 0.0, -gsd, ymax), crs, width, height)

    # ------------------------------------------------------------------ özellikler
    @property
    def gsd(self) -> float:
        """Yer örnekleme aralığı (m/piksel)."""
        return float(self.transform.a)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax), harita koordinatlarında, piksel köşeleri dahil."""
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)

    # ------------------------------------------------------------------ piksel <-> harita
    def pixel_to_map(self, x, y):
        """OpenCV piksel (x, y) -> harita (E, N). Skaler ya da numpy dizisi alır."""
        t = self.transform
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return t.c + t.a * (x + 0.5), t.f + t.e * (y + 0.5)

    def map_to_pixel(self, e, n):
        """Harita (E, N) -> OpenCV piksel (x, y)."""
        t = self.transform
        e = np.asarray(e, dtype=np.float64)
        n = np.asarray(n, dtype=np.float64)
        return (e - t.c) / t.a - 0.5, (n - t.f) / t.e - 0.5

    def corner_to_map(self, cx, cy):
        """Piksel KÖŞE koordinatı (affine kuralı) -> harita (E, N). Chunk sınırları için kullanılır."""
        t = self.transform
        return t.c + t.a * np.asarray(cx, dtype=np.float64), t.f + t.e * np.asarray(cy, dtype=np.float64)

    # ------------------------------------------------------------------ harita <-> enlem/boylam
    def map_to_latlon(self, e, n):
        """Harita (E, N) -> (enlem, boylam)."""
        lon, lat = self._to_ll.transform(e, n)
        return lat, lon

    def latlon_to_map(self, lat, lon):
        """(enlem, boylam) -> harita (E, N)."""
        return self._from_ll.transform(lon, lat)

    # ------------------------------------------------------------------ kısayollar
    def pixel_to_latlon(self, x, y):
        return self.map_to_latlon(*self.pixel_to_map(x, y))

    def latlon_to_pixel(self, lat, lon):
        return self.map_to_pixel(*self.latlon_to_map(lat, lon))

    def contains_pixel(self, x, y):
        """Piksel (x, y) harita içinde mi? Skaler için bool, dizi için bool dizisi döndürür."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        inside = (x >= -0.5) & (x < self.width - 0.5) & (y >= -0.5) & (y < self.height - 0.5)
        return bool(inside) if inside.ndim == 0 else inside
