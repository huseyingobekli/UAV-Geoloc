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

Çalıştırma:
    python scripts/gen_earth_studio_projects.py              # 10 uçuş -> data/es_projects/
    python scripts/gen_earth_studio_projects.py --verify     # kodlamayı mevcut projelerle doğrula

Çıktılar:
    data/es_projects/<ad>.esp          Earth Studio'da File -> Import ile açılır
    data/es_projects/plan.csv          uçuşların tasarım özeti
    data/es_projects/plan.png          planlanan rotalar harita üzerinde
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
GROUND_ASL_M = 215.0          # kampüs zemini (yaklaşık, deniz seviyesine göre)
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
def flight(name, desc, pts_en, agl, duration, heading="north", tilt=0.0):
    """pts_en: UTM (doğu, kuzey) ara noktaları; agl: sayı ya da nokta başına liste;
    heading: 'north' | sabit derece | 'forward' (uçuş yönüne bak) | (başlangıç, bitiş) derece;
    tilt: sabit derece ya da nokta başına liste."""
    n = len(pts_en)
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


def plan(dur: int) -> list[dict]:
    """10 uçuş: 4 dik, 3 yönü farklı/dönen, 3 eğik. UTM 36N (m). Harita: E 273750-275708, N 4512542-4514500."""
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
def build_esp(template: dict, f: dict, georef: GeoReference) -> dict:
    e = copy.deepcopy(template)
    dur = f["duration"]
    e["settings"]["name"] = f["name"]
    e["settings"]["duration"] = dur
    e["scenes"][0]["duration"] = dur
    e.setdefault("playbackManager", {}).setdefault("range", {})["end"] = dur
    e["playbackManager"]["range"]["start"] = 0

    frames, _ = frames_by_distance(f["pts"], dur)
    lats, lons = zip(*[georef.map_to_latlon(x, y) for x, y in f["pts"]])
    alts = [a + GROUND_ASL_M for a in f["agl"]]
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
    ap.add_argument("--out", default="data/es_projects")
    ap.add_argument("--frames", type=int, default=210, help="Uçuş başına kare (30 fps; 210 = 7 s)")
    ap.add_argument("--template", default="data/sequences/C/C.esp")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        return verify()
    cfg = load_config()
    georef = GeoReference.from_raster(project_path(cfg["paths"]["reference_map"]))
    template = json.loads(project_path(args.template).read_text(encoding="utf-8"))
    out = project_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    flights = plan(args.frames)
    rows, bad = [], False
    for f in flights:
        probs = check_inside(f, georef)
        if probs:
            bad = True
            print(f"HATA {f['name']}: " + "; ".join(probs))
            continue
        esp = build_esp(template, f, georef)
        (out / f"{f['name']}.esp").write_text(json.dumps(esp), encoding="utf-8")
        _, length = frames_by_distance(f["pts"], f["duration"])
        hs = headings_for(f)
        rows.append(dict(ad=f["name"], aciklama=f["desc"], kare=f["duration"], rota_m=round(length),
                         hiz_m_s=round(length / (f["duration"] / 30)), agl_m="-".join(f"{a:g}" for a in sorted({*f["agl"]})),
                         egim_derece="-".join(f"{t:g}" for t in sorted({*f["tilt"]})),
                         yon_derece=f"{min(h % 360 for h in hs):.0f}-{max(h % 360 for h in hs):.0f}"))
        print(f"{f['name']}: {f['desc']} | {length:.0f} m, {len(f['pts'])} ara nokta")
    if bad:
        return 1
    with open(out / "plan.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_plan_figure(out / "plan.png", flights, georef)
    print(f"\n{len(rows)} proje yazıldı: {out}")
    return 0


def save_plan_figure(path, flights, georef):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from uavgeo.mapdb import read_overview_rgb

    ov = read_overview_rgb(project_path(load_config()["paths"]["reference_map"]), 4)
    xmin, ymin, xmax, ymax = georef.bounds
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(ov, extent=(xmin, xmax, ymin, ymax))
    cmap = plt.get_cmap("tab10")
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
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.85)
    ax.set_title("Planlanan Earth Studio uçuşları (noktalı çizgi: eğik kameranın görüş merkezi)")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
