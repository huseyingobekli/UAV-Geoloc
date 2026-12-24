"""
Araç — Google Earth Studio proje dosyaları (.esp) üretir
========================================================

Test veri setini büyütmek için yeni uçuşları otomatik tasarlar ve her biri için Earth Studio'da
açılıp doğrudan render alınabilecek bir .esp dosyası yazar. Uçuşlar referans harita sınırları
içinde kalır; eğik kamerada kameranın baktığı (ileri) nokta da harita içinde tutulur.

.esp kodlaması (mevcut projeler ve camera.json çıktılarıyla doğrulandı; bkz. --verify):
    enlem    = -90  + v * 180
    boylam   = -180 + v * (21818 + 180)
    irtifa   = -500 + v * (65117481 + 500)        (metre, deniz seviyesine göre)
    pan      = min + v * (16223 - min)            (derece, kuzeyden saat yönü = pusula yönü)
    tilt     = v * 180                            (derece, 0 = tam aşağı)
    zaman    = kare / toplam kare
    geçiş tutamakları ("auto"): x = ±(t_sonraki - t_önceki) / 6, y = eğim · x

Uçuş planı alana göre seçilir (area.name -> PLANS): kampüs (E01-E10) ya da Sakarya (S01-S12).
Referans harita henüz yoksa (ör. QGIS'ten alınmadan önce) sınırlar ayardaki area.extent_utm'den alınır.

Çalıştırma:
    python scripts/gen_earth_studio_projects.py                                  # kampüs: 10 uçuş
    python scripts/gen_earth_studio_projects.py --config configs/sakarya.yaml    # Sakarya: 12 uçuş
    python scripts/gen_earth_studio_projects.py --verify     # kodlamayı mevcut projelerle doğrula

Çıktılar (paths.es_projects_dir; kampüste data/es_projects, Sakarya'da data/es_projects/sakarya):
    <ad>.esp          Earth Studio'da File -> Import ile açılır
    plan.csv          uçuşların tasarım özeti
    plan.png          planlanan rotalar harita üzerinde (harita yoksa boş ızgara üzerinde)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from uavgeo.config import load_config, project_path
from uavgeo.geo import GeoReference

LON_MIN, LON_MAX = -180.0, 21818.0
ALT_MIN, ALT_MAX = -500.0, 65117481.0
PAN_MAX = 16223.0
VFOV_DEG = 20.0               # mevcut uçuşlarla aynı (Earth Studio varsayılanı)


# ---------------------------------------------------------------------------- kodlama
def enc_lat(lat): return (lat + 90.0) / 180.0
def enc_lon(lon): return (lon - LON_MIN) / (LON_MAX - LON_MIN)
def enc_alt(alt): return (alt - ALT_MIN) / (ALT_MAX - ALT_MIN)
def enc_pan(pan): return pan / PAN_MAX
def enc_tilt(t): return t / 180.0


def dec(kind, v, vmin=None):
    if kind == "latitude":
        return -90 + v * 180
    if kind == "longitude":
        return LON_MIN + v * (LON_MAX - LON_MIN)
    if kind == "altitude":
        return ALT_MIN + v * (ALT_MAX - ALT_MIN)
    if kind == "rotationX":
        m = vmin or 0.0
        return m + v * (PAN_MAX - m)
    if kind == "rotationY":
        return v * 180
    raise ValueError(kind)


def keyframes(frames, values, duration):
    """(kare, değer) listesinden Earth Studio keyframe'leri ("auto" Catmull-Rom tutamakları)."""
    ts = [f / duration for f in frames]
    out = []
    for i, (t, v) in enumerate(zip(ts, values)):
        k = {"time": t, "value": v}
        if 0 < i < len(ts) - 1:
            x = (ts[i + 1] - ts[i - 1]) / 6
            slope = (values[i + 1] - values[i - 1]) / (ts[i + 1] - ts[i - 1])
            k["transitionIn"] = {"x": -x, "y": -slope * x, "influence": 0.35, "type": "auto"}
            k["transitionOut"] = {"x": x, "y": slope * x, "influence": 0.35, "type": "auto"}
        out.append(k)
    return out


def find_attrs(o, out):
    if isinstance(o, dict):
        if "type" in o and "value" in o:
            out.setdefault(o["type"], o)
        for v in o.values():
            find_attrs(v, out)
    elif isinstance(o, list):
        for v in o:
            find_attrs(v, out)
    return out


# ---------------------------------------------------------------------------- uçuş tasarımı
def flight(name, desc, pts_en, agl, duration, heading="north", tilt=0.0, speed_m_s=None):
    """pts_en: UTM (doğu, kuzey) ara noktaları; agl: sayı ya da nokta başına liste;
    heading: 'north' | sabit derece | 'forward' (uçuş yönüne bak) | (başlangıç, bitiş) derece;
    tilt: sabit derece ya da nokta başına liste;
    speed_m_s: verilirse kare sayısı rota uzunluğundan bu hıza göre hesaplanır (uzun rotalar için)."""
    n = len(pts_en)
    if speed_m_s:
        length = float(np.hypot(*np.diff(np.asarray(pts_en, float), axis=0).T).sum())
        duration = int(round(length / speed_m_s * 30))
    agl = agl if isinstance(agl, (list, tuple)) else [agl] * n
    tilt = tilt if isinstance(tilt, (list, tuple)) else [tilt] * n
    return dict(name=name, desc=desc, pts=np.array(pts_en, float), agl=list(agl), tilt=list(tilt),
                heading=heading, duration=duration)


def headings_for(f):
    p, n = f["pts"], len(f["pts"])
    h = f["heading"]
    if h == "north":
        return [0.0] * n
    if isinstance(h, (int, float)):
        return [float(h)] * n
    if isinstance(h, tuple):
        return list(np.linspace(h[0], h[1], n))
    # 'forward': her noktada hareket yönü (komşu noktaların farkı); süreklilik için açıyı aç
    d = np.gradient(p, axis=0)
    ang = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360
    return list(np.degrees(np.unwrap(np.radians(ang))))


def frames_by_distance(pts, duration):
    """Keyframe karelerini yol uzunluğuyla orantılı dağıt (sabit hız)."""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    return [int(round(c / cum[-1] * duration)) for c in cum], float(cum[-1])


def plan_campus(dur: int) -> list[dict]:
    """SAÜ Esentepe Kampüsü — 10 uçuş: 4 dik, 3 yönü farklı/dönen, 3 eğik.
    UTM 36N (m). Harita: E 273750-275708, N 4512542-4514500."""
    return [
        flight("E01", "Dik, alçak (AGL 150 m), kuzey bölge batı->doğu",
               [(274050, 4514180), (274450, 4514230), (274850, 4514150), (275250, 4514200)], 150, dur),
        flight("E02", "Dik, AGL 250 m, güney bölge doğu->batı",
               [(275400, 4512850), (275000, 4512900), (274600, 4512820), (274100, 4512900)], 250, dur),
        flight("E03", "Dik, yüksek (AGL 400 m), güneybatı->kuzeydoğu çapraz",
               [(274100, 4512900), (274550, 4513350), (275000, 4513750), (275350, 4514150)], 400, dur),
        flight("E04", "Dik, AGL 200 m, kuzey->güney kıvrımlı",
               [(274650, 4514250), (274500, 4513850), (274750, 4513450), (274600, 4513050), (274800, 4512800)], 200, dur),
        flight("E05", "Dik, AGL 250 m, yön 0°->270° döner, S rota",
               [(274050, 4513300), (274400, 4513700), (274800, 4513300), (275150, 4512950), (275400, 4513350)], 250, dur,
               heading=(0.0, 270.0)),
        flight("E06", "Dik, AGL 300 m, sabit yön 120°, kuzeybatı->güneydoğu",
               [(274100, 4514150), (274550, 4513750), (275000, 4513350), (275350, 4512950)], 300, dur, heading=120.0),
        flight("E07", "Dik, AGL 200 m, kamera uçuş yönüne bakar (gerçek drone gibi), zikzak",
               [(274100, 4513500), (274450, 4513950), (274800, 4513500), (275150, 4513950), (275400, 4513550)], 200, dur,
               heading="forward"),
        flight("E08", "Eğik 20°, AGL 250 m, uçuş yönüne bakar, batı->doğu orta bölge",
               [(274000, 4513550), (274350, 4513450), (274700, 4513600), (275000, 4513500)], 250, dur,
               heading="forward", tilt=20.0),
        flight("E09", "Eğik 30°, AGL 300 m, uçuş yönüne bakar, güney->kuzey",
               [(274900, 4512750), (274850, 4513050), (275000, 4513350), (274950, 4513650)], 300, dur,
               heading="forward", tilt=30.0),
        flight("E10", "Eğim 0°->40°->15°, AGL 200->300 m, uçuş yönüne bakar, doğu->batı",
               [(275400, 4513850), (275000, 4513750), (274600, 4513850), (274250, 4513700)], [200, 250, 300, 280], dur,
               heading="forward", tilt=[0.0, 25.0, 40.0, 15.0]),
    ]


def plan_sakarya(dur: int) -> list[dict]:
    """Sakarya (Adapazarı merkezi + Serdivan) — kampüs uçuşlarının (E01-E10) şehir karşılıkları ve iki ek senaryo.
    UTM 36N (m). Harita: E 272900-282922, N 4511000-4521022; Adapazarı merkezi ~(280880, 4517646).

    Rotalar Adapazarı ovasında tutuldu (zemin ~35 m, area ayarı); güneydeki Esentepe tepelerinden kaçınıldı,
    çünkü sabit zemin yüksekliği orada AGL'yi ~180 m yanlış verir. Kare sayısı kampüstekiyle aynı (rota
    ~1,2-1,6 km); S12 uzun rota olduğundan hızı diğerleriyle aynı tutacak kadar kare alır.
    Not: rotalar harita görülmeden, koordinatla tasarlandı. Render almadan önce plan.png'yi kontrol et.
    """
    v = 1400 / (dur / 30)        # kampüs uçuşlarına yakın hız (m/s); S12'de kare sayısını belirler
    return [
        flight("S01", "Dik, alçak (AGL 150 m), şehir merkezi batı->doğu",
               [(279600, 4517700), (280000, 4517750), (280400, 4517650), (280850, 4517700)], 150, dur),
        flight("S02", "Dik, AGL 250 m, merkezin güneyi doğu->batı",
               [(281300, 4516600), (280900, 4516650), (280500, 4516550), (280000, 4516650)], 250, dur),
        flight("S03", "Dik, yüksek (AGL 400 m), Serdivan->merkez çapraz",
               [(278800, 4515600), (279300, 4516100), (279800, 4516600), (280200, 4517050)], 400, dur),
        flight("S04", "Dik, AGL 200 m, kuzey->güney kıvrımlı, merkezden geçer",
               [(280500, 4518800), (280350, 4518400), (280600, 4518000), (280450, 4517600), (280650, 4517300)], 200, dur),
        flight("S05", "Dik, AGL 250 m, yön 0°->270° döner, S rota (Serdivan-Adapazarı arası)",
               [(278000, 4517000), (278350, 4517400), (278750, 4517000), (279100, 4516650), (279350, 4517050)], 250, dur,
               heading=(0.0, 270.0)),
        flight("S06", "Dik, AGL 300 m, sabit yön 120°, kuzeybatı->güneydoğu",
               [(279000, 4519200), (279450, 4518800), (279900, 4518400), (280250, 4518000)], 300, dur, heading=120.0),
        flight("S07", "Dik, AGL 200 m, kamera uçuş yönüne bakar, zikzak (kuzeydoğu)",
               [(281000, 4519000), (281350, 4519450), (281700, 4519000), (282050, 4519450), (282250, 4519050)], 200, dur,
               heading="forward"),
        flight("S08", "Eğik 20°, AGL 250 m, uçuş yönüne bakar, batı->doğu",
               [(277300, 4518300), (277650, 4518200), (278000, 4518350), (278300, 4518250)], 250, dur,
               heading="forward", tilt=20.0),
        flight("S09", "Eğik 30°, AGL 300 m, uçuş yönüne bakar, güney->kuzey (doğu yakası)",
               [(281800, 4515300), (281750, 4515600), (281900, 4515900), (281850, 4516200)], 300, dur,
               heading="forward", tilt=30.0),
        flight("S10", "Eğim 0°->40°->15°, AGL 200->300 m, uçuş yönüne bakar, doğu->batı merkeze",
               [(282000, 4517900), (281600, 4517800), (281200, 4517900), (280850, 4517750)], [200, 250, 300, 280], dur,
               heading="forward", tilt=[0.0, 25.0, 40.0, 15.0]),
        flight("S11", "Dik, AGL 250 m, kuzeybatı kırsal/tarım alanı (az doku)",
               [(274500, 4519800), (275000, 4519900), (275500, 4519750), (276000, 4519850)], 250, dur),
        flight("S12", "Dik, AGL 250 m, uçuş yönüne bakar, uzun rota Serdivan->merkez->kuzeydoğu (~5,5 km)",
               [(277300, 4515800), (278200, 4516300), (279100, 4516900), (280000, 4517300), (280880, 4517650),
                (281300, 4518300), (281800, 4519000)], 250, dur, heading="forward", speed_m_s=v),
    ]


# ---------------------------------------------------------------------------- rastgele uçuşlar
SCENARIOS = [            # (ad, olasılık)
    ("dik_kuzey", 0.20), ("dik_sabit_yon", 0.15), ("dik_donen", 0.10), ("dik_ileri", 0.20),
    ("egik_ileri", 0.25), ("egim_degisken", 0.10),
]


def _in_poly(x, y, poly) -> bool:
    """Nokta çokgenin içinde mi (ışın atma)."""
    inside, n = False, len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def _resample(pts, step=30.0):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    d = np.arange(0, cum[-1], step)
    return np.stack([np.interp(d, cum, pts[:, 0]), np.interp(d, cum, pts[:, 1])], -1), cum


def random_flights(n: int, seed: int, georef, rcfg: dict, ground_fn, texture_fn=None, prefix="R") -> list[dict]:
    """Rastgele n uçuş. Her uçuşun senaryosu, irtifası, rotası, hızı ve kamera açısı rastgele seçilir;
    kısıtları (harita içinde kalma, dışlanan bölgeler, düşük doku, araziye mesafe) sağlamayan aday atılır.
    ground_fn(e, n) -> zemin (m, deniz seviyesine göre); irtifa her ara noktada zemin + AGL olarak yazılır."""
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = georef.bounds
    margin = float(rcfg.get("start_margin_m", 500))
    agl_lo, agl_hi = rcfg.get("agl_m", [150, 400])
    seg_lo, seg_hi = rcfg.get("segment_m", [250, 450])
    nwp_lo, nwp_hi = rcfg.get("waypoints", [4, 6])
    spd_lo, spd_hi = rcfg.get("speed_m_s", [120, 200])
    tilt_lo, tilt_hi = rcfg.get("oblique_tilt_deg", [15, 35])
    max_turn = float(rcfg.get("max_turn_deg", 60))
    excl = [np.asarray(p, float) for p in rcfg.get("exclude_utm", [])]
    incl = [np.asarray(p, float) for p in rcfg.get("include_utm", [])]      # verilirse rota tamamen bunların içinde
    if incl:                                   # başlangıç noktası dahil bölgelerin sınır kutusundan seçilir
        allp = np.concatenate(incl)
        sx0, sy0 = np.maximum(allp.min(0), (xmin + margin, ymin + margin))
        sx1, sy1 = np.minimum(allp.max(0), (xmax - margin, ymax - margin))
    else:
        sx0, sy0, sx1, sy1 = xmin + margin, ymin + margin, xmax - margin, ymax - margin
    min_tex = float(rcfg.get("min_texture", 15))
    names, probs = zip(*SCENARIOS)
    flights, tries = [], 0
    while len(flights) < n:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError("Kısıtları sağlayan yeterli rastgele rota bulunamadı; random_flights ayarlarını gevşet.")
        sc = str(rng.choice(names, p=np.array(probs) / sum(probs)))
        oblique = sc in ("egik_ileri", "egim_degisken")
        agl = float(rng.uniform(agl_lo, min(agl_hi, 320) if oblique else agl_hi))
        k = int(rng.integers(nwp_lo, nwp_hi + 1))
        p = [np.array([rng.uniform(sx0, sx1), rng.uniform(sy0, sy1)])]
        ang = rng.uniform(0, 2 * np.pi)
        for _ in range(k - 1):
            ang += np.radians(rng.uniform(-max_turn, max_turn))
            p.append(p[-1] + rng.uniform(seg_lo, seg_hi) * np.array([np.sin(ang), np.cos(ang)]))
        pts = np.array(p)
        if sc == "egim_degisken":
            tilt = list(np.interp(np.linspace(0, 1, k), [0, 0.5, 1],
                                  [0.0, rng.uniform(25, 40), rng.uniform(5, 20)]).round(1))
        else:
            tilt = float(round(rng.uniform(tilt_lo, tilt_hi), 1)) if oblique else 0.0
        heading = {"dik_kuzey": "north", "dik_sabit_yon": float(round(rng.uniform(0, 360), 1)),
                   "dik_donen": (0.0, float(round(rng.choice([-1, 1]) * rng.uniform(90, 300), 1))),
                   }.get(sc, "forward")
        speed = float(rng.uniform(spd_lo, spd_hi))
        name = f"{prefix}{len(flights) + 1:03d}"
        desc = f"{sc}, AGL {agl:.0f} m" + (f", eğim {tilt if np.isscalar(tilt) else max(tilt):g}°" if oblique else "")
        f = flight(name, desc, [tuple(q) for q in pts], round(agl), 0, heading=heading, tilt=tilt, speed_m_s=speed)
        f["scenario"], f["speed"] = sc, speed

        if check_inside(f, georef):
            continue
        samp, _ = _resample(pts)
        if any(np.mean([_in_poly(x, y, poly) for x, y in samp]) > 0.0 for poly in excl):
            continue
        if incl and not all(any(_in_poly(x, y, poly) for poly in incl) for x, y in samp):
            continue
        if texture_fn is not None and np.mean([texture_fn(x, y) < min_tex for x, y in samp]) > 0.2:
            continue
        # Araziye göre irtifa: her ara noktada zemin + AGL; aradaki örneklerde araziye mesafe AGL'nin
        # %60'ından az olmasın (Earth Studio ara noktalar arasında irtifayı yumuşak geçiş ile bağlar)
        g_wp = np.array([ground_fn(x, y) for x, y in pts])
        if not np.all(np.isfinite(g_wp)):
            continue
        alt_wp = g_wp + agl
        samp2, cum = _resample(pts, 30.0)
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(samp2, axis=0).T))])
        alt_s = np.interp(d, cum, alt_wp)
        g_s = np.array([ground_fn(x, y) for x, y in samp2])
        if np.nanmin(alt_s - g_s) < 0.6 * agl:
            continue
        f["alt_asl"] = [float(a) for a in alt_wp]
        f["ground_wp"] = [float(g) for g in g_wp]
        flights.append(f)
    return flights


PLANS = {"sau_esentepe": plan_campus, "sakarya": plan_sakarya}


def check_inside(f, georef, margin_m=130.0):
    """Kamera ve görüş merkezi (eğikse ileri nokta) harita içinde ve kenardan `margin_m` uzakta mı?"""
    xmin, ymin, xmax, ymax = georef.bounds
    hs = headings_for(f)
    probs = []
    for (e, n), a, t, h in zip(f["pts"], f["agl"], f["tilt"], hs):
        look = a * math.tan(math.radians(t))
        le, ln = e + look * math.sin(math.radians(h)), n + look * math.cos(math.radians(h))
        for x, y, what in ((e, n, "kamera"), (le, ln, "görüş merkezi")):
            if not (xmin + margin_m <= x <= xmax - margin_m and ymin + margin_m <= y <= ymax - margin_m):
                probs.append(f"{what} ({x:.0f}, {y:.0f}) kenara çok yakın/dışarıda")
    return probs


# ---------------------------------------------------------------------------- .esp yazma
def build_esp(template: dict, f: dict, georef: GeoReference, ground_asl_m: float) -> dict:
    e = copy.deepcopy(template)
    dur = f["duration"]
    e["settings"]["name"] = f["name"]
    e["settings"]["duration"] = dur
    e["scenes"][0]["duration"] = dur
    e.setdefault("playbackManager", {}).setdefault("range", {})["end"] = dur
    e["playbackManager"]["range"]["start"] = 0

    frames, _ = frames_by_distance(f["pts"], dur)
    lats, lons = zip(*[georef.map_to_latlon(x, y) for x, y in f["pts"]])
    alts = f.get("alt_asl") or [a + ground_asl_m for a in f["agl"]]   # rastgele uçuşlar: araziye göre
    pans = [h % 360 if i == 0 else h for i, h in enumerate(headings_for(f))]
    base = pans[0] - (pans[0] % 360)                  # pan >= 0 olsun (Earth Studio aralığı)
    pans = [p - base + (360 if min(p - base for p in pans) < 0 else 0) for p in pans]

    A = find_attrs(e, {})
    def put(kind, vals, value_extra=None):
        a = A[kind]
        a["keyframes"] = keyframes(frames, vals, dur)
        a["inTimeline"] = True
        a["value"] = {**(value_extra or {}), "relative": vals[0]}
    put("longitude", [enc_lon(x) for x in lons], {"maxValueRange": LON_MAX})
    put("latitude", [enc_lat(x) for x in lats])
    put("altitude", [enc_alt(x) for x in alts], {"maxValueRange": ALT_MAX, "minValueRange": ALT_MIN,
                                                 "logarithmic": False})
    put("rotationX", [enc_pan(p) for p in pans], {"maxValueRange": PAN_MAX})
    put("rotationY", [enc_tilt(t) for t in f["tilt"]])
    return e


def verify() -> int:
    """Kodlamayı mevcut projelerdeki keyframe'ler ve camera.json ile karşılaştırır."""
    from uavgeo.sources.earth_studio import load_tracking_json

    worst = {}
    for s in ("B", "C", "D"):
        root = project_path(f"data/sequences/{s}")
        e = json.loads((root / f"{s}.esp").read_text(encoding="utf-8"))
        _, gt = load_tracking_json(root / f"{s}.json")
        dur = e["settings"]["duration"]
        A = find_attrs(e, {})
        for kind, get in (("latitude", lambda g: g.lat), ("longitude", lambda g: g.lon),
                          ("altitude", lambda g: g.altitude_m), ("rotationX", lambda g: g.heading_deg),
                          ("rotationY", lambda g: g.tilt_deg)):
            if "keyframes" not in A.get(kind, {}):
                continue
            vmin = A[kind]["value"].get("minValueRange")
            for k in A[kind]["keyframes"]:
                fr = min(round(k["time"] * dur), len(gt) - 1)
                d = dec(kind, k["value"], vmin) - get(gt[fr])
                if kind == "rotationX":
                    if gt[fr].tilt_deg > 85:        # ufka çok yakın: yön tanımsızlaşır
                        continue
                    d = (d + 180) % 360 - 180
                worst[kind] = max(worst.get(kind, 0), abs(d))
    for k, v in worst.items():
        unit = "°" if k in ("latitude", "longitude", "rotationX", "rotationY") else " m"
        print(f"  {k:<10} en büyük fark: {v:.2e}{unit}")
    # Enlemde ~4.5e-5° (~5 m) sabit fark var (Earth Studio iç dönüşümü); rota tasarımı için önemsiz:
    # gerçek konum zaten render sonrası camera.json'dan okunur.
    ok = worst.get("latitude", 1) < 1e-4 and worst.get("longitude", 1) < 1e-5 and worst.get("altitude", 99) < 0.5 \
        and worst.get("rotationX", 99) < 0.5 and worst.get("rotationY", 99) < 0.5
    print("Kodlama doğrulandı." if ok else "UYARI: kodlama farkları büyük!")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Earth Studio .esp uçuş projeleri üretir.")
    ap.add_argument("--config", default=None, help="Alan ayarı (ör. configs/sakarya.yaml)")
    ap.add_argument("--out", default=None, help="Çıktı klasörü (varsayılan: paths.es_projects_dir)")
    ap.add_argument("--frames", type=int, default=210, help="Uçuş başına kare (30 fps; 210 = 7 s)")
    ap.add_argument("--template", default="data/sequences/C/C.esp")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="Elle tasarlanmış plan yerine N rastgele uçuş üret (ayar: random_flights)")
    ap.add_argument("--seed", type=int, default=1, help="Rastgele uçuşlar için tohum (aynı tohum = aynı uçuşlar)")
    ap.add_argument("--prefix", default="R", help="Rastgele uçuş adı öneki (R001, R002...)")
    args = ap.parse_args()

    if args.verify:
        return verify()
    cfg = load_config(args.config)
    area = cfg["area"]
    if not args.random and area["name"] not in PLANS:
        print(f"HATA: '{area['name']}' alanı için uçuş planı yok. PLANS: {', '.join(PLANS)}")
        return 1
    raster = project_path(cfg["paths"]["reference_map"])
    if raster.exists():
        georef = GeoReference.from_raster(raster)
    else:
        print(f"Not: {raster.name} henüz yok; sınırlar area.extent_utm'den alındı, plan.png haritasız çizilecek.")
        raster = None
        georef = GeoReference.from_extent(area["extent_utm"], float(area.get("gsd_m", 0.45)), area["crs_metric"])
    ground = float(cfg["sources"]["earth_studio"]["ground_elevation_m"])
    template = json.loads(project_path(args.template).read_text(encoding="utf-8"))
    base_out = project_path(args.out or cfg["paths"].get("es_projects_dir", "data/es_projects"))
    out = base_out / f"random_s{args.seed}" if args.random and not args.out else base_out
    out.mkdir(parents=True, exist_ok=True)

    if args.random:
        from uavgeo.geo.dem import GroundModel

        xmin_, ymin_, xmax_, ymax_ = georef.bounds
        (la0, la1), (lo0, lo1) = (sorted(v) for v in zip(georef.map_to_latlon(xmin_, ymin_),
                                                        georef.map_to_latlon(xmax_, ymax_)))
        gm = GroundModel(cfg, None, (la0, lo0, la1, lo1))
        ground_fn = lambda e, n: gm.at(*georef.map_to_latlon(e, n))       # noqa: E731
        texture_fn = None
        db = project_path(cfg["paths"]["cache_dir"]) / "chunks_s512_o50.sqlite"
        if db.exists():
            from uavgeo.mapdb import load_chunks_sqlite

            _, chunks = load_chunks_sqlite(db)
            ce = np.array([[c.center_e, c.center_n] for c in chunks])
            tex = np.array([c.texture for c in chunks])
            texture_fn = lambda e, n: tex[np.argmin(((ce - (e, n)) ** 2).sum(1))]   # noqa: E731
        print(f"Alan: {area['name']} | zemin: {gm.describe()} | {args.random} rastgele uçuş, tohum {args.seed} | çıktı: {out}")
        flights = random_flights(args.random, args.seed, georef, cfg.get("random_flights", {}), ground_fn,
                                 texture_fn, args.prefix)
    else:
        print(f"Alan: {area['name']} | zemin {ground:g} m (deniz seviyesine göre) | çıktı: {out}")
        flights = PLANS[area["name"]](args.frames)
    rows, bad = [], False
    for f in flights:
        probs = check_inside(f, georef)
        if probs:
            bad = True
            print(f"HATA {f['name']}: " + "; ".join(probs))
            continue
        esp = build_esp(template, f, georef, ground)
        (out / f"{f['name']}.esp").write_text(json.dumps(esp), encoding="utf-8")
        _, length = frames_by_distance(f["pts"], f["duration"])
        hs = headings_for(f)
        rows.append(dict(ad=f["name"], aciklama=f["desc"], kare=f["duration"], rota_m=round(length),
                         hiz_m_s=round(length / (f["duration"] / 30)), agl_m="-".join(f"{a:g}" for a in sorted({*f["agl"]})),
                         egim_derece="-".join(f"{t:g}" for t in sorted({*f["tilt"]})),
                         yon_derece=f"{min(h % 360 for h in hs):.0f}-{max(h % 360 for h in hs):.0f}",
                         **({"senaryo": f["scenario"], "zemin_m": "-".join(f"{g:.0f}" for g in f["ground_wp"]),
                             "baslangic_lat_lon": "{:.6f},{:.6f}".format(*georef.map_to_latlon(*f["pts"][0]))}
                            if "scenario" in f else {})))
        print(f"{f['name']}: {f['desc']} | {length:.0f} m, {f['duration']} kare, {len(f['pts'])} ara nokta")
    if bad:
        return 1
    with open(out / "plan.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_plan_figure(out / "plan.png", flights, georef, raster)
    print(f"\n{len(rows)} proje yazıldı: {out}")
    return 0


def save_plan_figure(path, flights, georef, raster=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from uavgeo.mapdb import read_overview_rgb

    xmin, ymin, xmax, ymax = georef.bounds
    fig, ax = plt.subplots(figsize=(10, 10))
    if raster is not None:
        factor = max(1, math.ceil(max(georef.width, georef.height) / 2500))
        ax.imshow(read_overview_rgb(raster, factor), extent=(xmin, xmax, ymin, ymax))
    else:
        ax.set_facecolor("#3a3a3a")
        ax.grid(color="white", alpha=0.25)
    pts_all = np.concatenate([f["pts"] for f in flights])
    cmap = plt.get_cmap("tab10" if len(flights) <= 10 else "tab20")
    for i, f in enumerate(flights):
        p = f["pts"]
        ax.plot(p[:, 0], p[:, 1], "-o", color=cmap(i), lw=2.5, ms=4, label=f"{f['name']}: {f['desc'][:38]}")
        ax.annotate(f["name"], p[0], color="white", fontsize=9, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc=cmap(i), ec="none"))
        hs = headings_for(f)
        for (e, n), a, t, h in zip(p, f["agl"], f["tilt"], hs):    # eğikse görüş merkezini göster
            if t > 0:
                look = a * math.tan(math.radians(t))
                ax.plot([e, e + look * math.sin(math.radians(h))], [n, n + look * math.cos(math.radians(h))],
                        ":", color=cmap(i), lw=1.5)
    pad = 400                       # şehir haritasında uçuşların çevresine yakınlaş
    ax.set_xlim(max(xmin, pts_all[:, 0].min() - pad), min(xmax, pts_all[:, 0].max() + pad))
    ax.set_ylim(max(ymin, pts_all[:, 1].min() - pad), min(ymax, pts_all[:, 1].max() + pad))
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.85)
    ax.set_title("Planlanan Earth Studio uçuşları (noktalı çizgi: eğik kameranın görüş merkezi)")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
