# data/

Büyük veriler burada durur ve git'e girmez.

| Klasör | İçerik | Hangi adımda |
|---|---|---|
| `reference/` | Referans uydu haritaları (Esri World Imagery, 0,45 m/piksel, UTM 36N) | Adım 1 |
| `sequences/` | Drone kareleri: Google Earth Studio uçuşları veya uçuş simülatörü kayıtları | Adım 3 |
| `cache/` | Chunk veritabanı ve önceden hesaplanmış öznitelikler (otomatik üretilir). Kampüs doğrudan burada, diğer alanlar alt klasörde (`cache/sakarya/`) | Adım 2+ |
| `es_projects/` | Earth Studio uçuş projeleri (`.esp`). Kampüs doğrudan burada, Sakarya `es_projects/sakarya/` altında | Adım 3 |

## reference/

| Dosya | Kapsam | Kullanım |
|---|---|---|
| `sau_esentepe_campus.tif` | 4352 x 4352 px = 1,96 x 1,96 km | **Asıl referans harita** (`paths.reference_map`). Chunk'lar bundan üretilir. |
| `sau_esentepe.tif` | 7168 x 7168 px = 3,23 x 3,23 km | Ana harita (`paths.reference_full`). Göl kıyısı, tarım, yerleşim içerir; ileride "tüm haritada arama" deneyleri için saklanır. |
| `sakarya_adapazari.tif` | 22272 x 22272 px = 10,02 x 10,02 km | Sakarya referans haritası (`configs/sakarya.yaml`). Adapazarı merkezi, Serdivan ve kampüsü kapsar. QGIS'ten alınır, bkz. ana README "Setting up Sakarya". |

## sequences/

İki tür kaynak desteklenir; klasör türü otomatik tanınır (`open_sequence`):

**1) Kare dizisi (Earth Studio JPEG render'ı)**
```
sequences/<ad>/
├─ frames/ ya da footage/   # Kareler (JPEG/PNG)
├─ camera.json ya da <ad>.json   # Earth Studio 3D tracking verisi
└─ meta.yaml                # (isteğe bağlı) notlar
```

`meta.yaml` içinde `ground_elevation_m` varsa AGL bu zemin yüksekliğiyle hesaplanır, yoksa alan
ayarındaki değer kullanılır. Kampüs sekanslarında 215 m yazılı; böylece Sakarya ayarıyla
(zemin 35 m) çalıştırıldıklarında da ölçek doğru kalır.

**2) Video (.mp4 / .mov / .avi / .mkv)**
```
sequences/videos/<ad>/
├─ <video>.mp4              # tek bir video dosyası
└─ <telemetri>.json         # Earth Studio 3D tracking verisi (karelerle bire bir)
```
Çalıştırma: `python scripts\04_localize.py --seq videos/<ad> --sample-fps 10`
(`--sample-fps`: videoyu bu hıza seyreltir; gerçek drone 30 fps'de kare başına yalnızca ~0,3-0,5 m ilerler).

**JSON'un rolü:** Konum (enlem/boylam) sistemin girdisi DEĞİLDİR; yalnızca tahminin kaç metre
saptığını ölçmek için "cevap anahtarı" olarak kullanılır. İrtifa, yön (pusula), gimbal eğimi ve
görüş açısı ise gerçek drone'daki sensörlerin yerine "sensör girdisi" olarak okunur.
Telemetrisiz video (yalnız .mp4) da çalışır: ölçek (m/piksel) ilk eşlemede taranır, sonra homografi ve
odometriyle izlenir; yön aranır; kamera dik varsayılır (eğik kamera için telemetri gerekir). Gerçek konum
yoksa sonuç `outputs/<ad>_localize_notel/track.kml` (Google Earth) ve `trajectory.png` ile gözle
değerlendirilir; ayrıca `dogrulama.jpg`: seçilen karelerde kamera karesi, haritanın bulunan konumdan
kameranın açısıyla çizilmiş hali ve üstten bindirme yan yana (konum doğruysa ilk ikisi aynı görünür).
DJI `.SRT` desteği henüz yok.

Telemetrisiz (ör. YouTube) videolar için klasördeki `meta.yaml`:
```yaml
start_s: 40            # yalnız bu zaman aralığı işlenir (s)
end_s: 135
sample_fps: 3          # --sample-fps verilmezse
mask_boxes:            # yazı/filigran: bu oranlı kutulardaki noktalar atılır [x0, y0, x1, y1]
  - [0.83, 0.88, 1.0, 1.0]
  - [0.0, 0.84, 0.20, 1.0]
mask_until_s: [null, 30]   # kutu başına: yalnız t < değer iken uygula (null = her zaman)
roi: [0.0, 0.45, 1.0, 1.0] # (eğik çekim) yalnız bu oranlı bölge kullanılır: ufku ve uzak bölgeyi atar
init_latlon: [40.7806, 30.4033]  # (isteğe bağlı) yaklaşık kalkış noktası: ilk arama bu çevreyle sınırlanır
init_radius_m: 1000               # o çevrenin yarıçapı (m)
```
Örnek: `python scripts\04_localize.py --config configs\sakarya.yaml --seq videos/sakarya/adapazari`
(`--start` / `--end` meta.yaml'daki aralığı ezer).
