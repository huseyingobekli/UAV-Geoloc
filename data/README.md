# data/

Büyük veriler burada durur ve git'e girmez.

| Klasör | İçerik | Hangi adımda |
|---|---|---|
| `reference/` | Referans uydu haritaları (Esri World Imagery, 0,45 m/piksel, UTM 36N) | Adım 1 |
| `sequences/` | Drone kareleri: Google Earth Studio uçuşları veya uçuş simülatörü kayıtları | Adım 3 |
| `cache/` | Chunk veritabanı ve önceden hesaplanmış öznitelikler (otomatik üretilir) | Adım 2+ |

## reference/

| Dosya | Kapsam | Kullanım |
|---|---|---|
| `sau_esentepe_campus.tif` | 4352 x 4352 px = 1,96 x 1,96 km | **Asıl referans harita** (`paths.reference_map`). Chunk'lar bundan üretilir. |
| `sau_esentepe.tif` | 7168 x 7168 px = 3,23 x 3,23 km | Ana harita (`paths.reference_full`). Göl kıyısı, tarım, yerleşim içerir; ileride "tüm haritada arama" deneyleri için saklanır. |

## sequences/

İki tür kaynak desteklenir; klasör türü otomatik tanınır (`open_sequence`):

**1) Kare dizisi (Earth Studio JPEG render'ı)**
```
sequences/<ad>/
├─ frames/ ya da footage/   # Kareler (JPEG/PNG)
├─ camera.json ya da <ad>.json   # Earth Studio 3D tracking verisi
└─ meta.yaml                # (isteğe bağlı) notlar
```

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
değerlendirilir. DJI `.SRT` desteği henüz yok.
