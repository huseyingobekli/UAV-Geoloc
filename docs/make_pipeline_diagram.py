"""
Generates the two README diagrams:

    docs/images/pipeline.svg        the algorithm as a plain flowchart (no photos)
    docs/images/pipeline_steps.svg  one real image per numbered step of the flowchart

The step images come from the reference map, the chunk database, sequence C and the README media,
so the data from steps 1-2 must exist.

    python docs/make_pipeline_diagram.py
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uavgeo.config import load_config, project_path  # noqa: E402
from uavgeo.mapdb.chunks import load_chunks_sqlite, read_overview_rgb  # noqa: E402

IMG = ROOT / "docs" / "images"
LIVE = ROOT / "docs" / "media" / "live_last.jpg"
FRAMES = ROOT / "data" / "sequences" / "C" / "footage"
FONT = "Segoe UI, -apple-system, Helvetica, Arial, sans-serif"

INK, MUTED, LINE = "#0f172a", "#64748b", "#94a3b8"
BLUE, BLUE_BG, BLUE_LN, BLUE_DK = "#2563eb", "#eff6ff", "#bfdbfe", "#1e40af"
TEAL, TEAL_BG, TEAL_LN, TEAL_DK = "#0d9488", "#f0fdfa", "#99f6e4", "#115e59"
AMBER, AMBER_BG = "#d97706", "#fffbeb"
RED, RED_BG = "#dc2626", "#fef2f2"
GREEN, GREEN_BG = "#16a34a", "#f0fdf4"


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.o, self.n = w, h, [], 0

    def add(self, s):
        self.o.append(s)

    def text(self, x, y, t, size=14, weight=400, fill=INK, anchor="middle", extra=""):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{fill}" text-anchor="{anchor}"{extra}>{t}</text>')

    def rect(self, x, y, w, h, fill, stroke, sw=1.5, r=10, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def line(self, pts, col=LINE, w=2, dash=None, head=True):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#h{col[1:]})"' if head else ""
        self.add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}"{da} '
                 f'stroke-linejoin="round"{mk}/>')

    def badge(self, x, y, n, col):
        self.add(f'<circle cx="{x}" cy="{y}" r="11" fill="{col}"/>')
        self.text(x, y + 4.5, str(n), 12.5, 700, "#fff")

    def image(self, x, y, w, h, data, fit="slice", bg="#f1f5f9"):
        self.n += 1
        self.add(f'<clipPath id="c{self.n}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/></clipPath>')
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{bg}"/>')
        self.add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{data}" '
                 f'preserveAspectRatio="xMidYMid {fit}" clip-path="url(#c{self.n})"/>')
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="#cbd5e1"/>')

    def save(self, path):
        heads = {LINE, BLUE, TEAL, RED, GREEN, AMBER, INK}
        defs = "".join(
            f'<marker id="h{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for c in heads)
        body = "\n".join(self.o)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}" font-family="{FONT}">\n<defs>{defs}</defs>\n'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n{body}\n</svg>\n',
            encoding="utf-8")
        print("wrote", path.relative_to(ROOT), f"({path.stat().st_size // 1024} KB)")


# ====================================================================== 1. flowchart
def box(s, cx, cy, w, h, title, sub=(), fill="#fff", stroke="#cbd5e1", num=None, ncol=INK,
        tcol=INK, scol=MUTED, r=10, sw=1.5):
    s.rect(cx - w / 2, cy - h / 2, w, h, fill, stroke, sw, r)
    sub = [sub] if isinstance(sub, str) else list(sub)
    lines = 1 + len(sub)
    y0 = cy - (lines - 1) * 10 + 5
    if num is not None:
        s.badge(cx - w / 2 + 20, cy - h / 2 + 20, num, ncol)
    s.text(cx, y0, title, 16, 700, tcol)
    for i, t in enumerate(sub):
        s.text(cx, y0 + 21 + i * 19, t, 13, 400, scol)


def diamond(s, cx, cy, hw, hh, title, sub=None):
    s.add(f'<polygon points="{cx},{cy - hh} {cx + hw},{cy} {cx},{cy + hh} {cx - hw},{cy}" '
          f'fill="{AMBER_BG}" stroke="{AMBER}" stroke-width="1.8"/>')
    s.text(cx, cy + (0 if sub else 5), title, 15, 700)
    if sub:
        s.text(cx, cy + 18, sub, 12, 400, MUTED)


def lane(s, x, y, w, h, bg, ln, dk, title, sub):
    """Swimlane with its name written vertically along the left edge."""
    s.rect(x, y, w, h, bg, ln, 1.2, 14)
    cx, cy = x + 16, y + h / 2
    s.add(f'<text x="{cx}" y="{cy}" font-size="13" text-anchor="middle" transform="rotate(-90 {cx} {cy})">'
          f'<tspan font-weight="800" fill="{dk}" letter-spacing="1.5">{title}</tspan>'
          + (f'<tspan font-weight="400" fill="{dk}" dx="10">· {sub}</tspan>' if sub else "") + '</text>')


def flowchart():
    D = 170              # height of the input section; the flow below is shifted down by D
    s = Svg(1100, 1000 + D)
    MID = 470            # centre of the shared column (start, align, EKF, output)
    VO, MM = 185, 640    # lane centres

    # input section
    lane(s, 40, 14, 1045, 132, "#f8fafc", "#e2e8f0", MUTED, "INPUT", "")
    box(s, MID, 80, 400, 96, "Drone video", ["1920 x 1080 frames (Google Earth Studio)",
                                              "telemetry: altitude · heading · tilt · FOV",
                                              ], stroke=INK, sw=1.8)
    s.rect(MID + 62, 50, 76, 20, RED, RED, 1, 10)
    s.text(MID + 100, 64.5, "NO GPS", 11.5, 800, "#fff")
    box(s, 900, 80, 320, 96, "Reference map", ["prepared once, before the flight",
                                                "satellite map → 256 chunks",
                                                "DINOv2 + SuperPoint features cached"],
        stroke=LINE, sw=1.5)
    s.line([(MID, 146), (MID, D + 18)], INK)
    s.add(f'<g transform="translate(0,{D})">')

    # start / align
    box(s, MID, 50, 420, 60, "Next camera frame",
        "with its altitude, heading, tilt and FOV", fill="#f8fafc", stroke=INK, r=30)
    s.line([(MID, 80), (MID, 116)])
    box(s, MID, 150, 420, 64, "Align the frame to the map",
        "rotate to north · scale to 0.45 m/px · remove tilt", num=1)
    s.line([(MID, 182), (MID, 206)], head=False)
    s.line([(VO, 206), (MM, 206)], head=False)

    # lanes
    lane(s, 40, 222, 290, 560, TEAL_BG, TEAL_LN, TEAL_DK, "VISUAL ODOMETRY", "every frame")
    lane(s, 350, 222, 570, 560, BLUE_BG, BLUE_LN, BLUE_DK, "MAP MATCHING", "every 5th frame")

    # visual odometry lane
    s.line([(VO, 206), (VO, 382)], TEAL)
    box(s, VO, 430, 230, 96, "KLT optical flow", ["motion since the last frame", "fast, but drifts"],
        stroke=TEAL, num=5, ncol=TEAL)
    s.text(VO + 9, 640, "relative motion", 12.5, 600, TEAL_DK, "start")
    s.line([(VO, 478), (VO, 844), (198, 844)], TEAL)

    # map matching lane
    s.line([(MM, 206), (MM, 282)], BLUE)
    diamond(s, MM, 330, 120, 48, "Position known?")
    s.line([(MM - 120, 330), (500, 330), (500, 394)], BLUE)
    s.text(MM - 134, 322, "NO", 12.5, 800, RED, "end")
    s.line([(MM + 120, 330), (780, 330), (780, 394)], BLUE)
    s.text(MM + 134, 322, "YES", 12.5, 800, GREEN, "start")
    box(s, 500, 430, 230, 70, "Global search", "DINOv2: 256 → 10 chunks", stroke=BLUE, num=2, ncol=BLUE)
    box(s, 780, 430, 230, 70, "Tracking", "last chunk + 8 neighbours", stroke=BLUE, num=2, ncol=BLUE)
    s.line([(500, 465), (500, 494), (780, 494), (780, 465)], BLUE, head=False)
    s.line([(MM, 494), (MM, 518)], BLUE)
    box(s, MM, 552, 330, 66, "SuperPoint + LightGlue", "match every candidate, keep the best",
        stroke=BLUE, num=3, ncol=BLUE, sw=2.2)
    s.line([(MM, 585), (MM, 608)], BLUE)
    diamond(s, MM, 650, 100, 42, "30+ inliers?", "MAGSAC++")
    s.line([(MM + 100, 650), (774, 650)], RED)
    s.text(MM + 118, 642, "NO", 12.5, 800, RED)
    box(s, 845, 650, 140, 70, "Rejected", ["keep odometry", "3x → global search"],
        fill=RED_BG, stroke=RED, tcol=RED)
    s.line([(MM, 692), (MM, 714)], BLUE)
    s.text(MM + 10, 708, "YES", 12.5, 800, GREEN, "start")
    box(s, MM, 742, 330, 56, "Absolute position", "frame centre → UTM → lat/lon",
        stroke=BLUE, num=4, ncol=BLUE)
    s.line([(MM, 770), (MM, 810)], BLUE)
    s.text(MM + 10, 800, "map fix", 12.5, 600, BLUE_DK, "start")

    # fusion and output
    box(s, MID, 844, 540, 64, "EKF fusion", "predict with odometry, correct with every map fix",
        fill=TEAL_DK, stroke=TEAL_DK, tcol="#fff", scol="#ccfbf1", num=6, ncol=TEAL)
    s.line([(MID, 876), (MID, 902)], INK)
    box(s, MID, 934, 420, 60, "Latitude / longitude", "median error 1.4 – 3.1 m",
        fill=GREEN_BG, stroke=GREEN, tcol=INK, r=30, sw=2)

    # next frame loop
    s.line([(MID - 210, 934), (18, 934), (18, 50), (MID - 214, 50)], LINE, 1.6, dash="6 5")
    s.add(f'<text x="12" y="490" font-size="12.5" font-weight="600" fill="{MUTED}" '
          f'text-anchor="middle" transform="rotate(-90 12 490)">next frame</text>')
    s.add("</g>")
    # map features from the input section to the matcher (drawn last, over the lane)
    s.line([(1010, 128), (1010, D + 552), (807, D + 552)], LINE, 1.8, dash="6 4")
    s.text(1020, D + 400, "map features", 12.5, 600, MUTED, "start",
           extra=f' transform="rotate(90 1020 {D + 400})"')
    s.save(IMG / "pipeline.svg")


# ====================================================================== 2. step images
def uri(im, w, h):
    im = im.convert("RGB")
    k = min(1.0, 2 * w / im.width, 2 * h / im.height)
    if k < 1:
        im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def crop(im, x0, y0, x1, y1):
    W, H = im.size
    return im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))


def step_align():
    """Raw frame 197 of C (heading 135°) next to the same frame rotated to north."""
    raw = Image.open(FRAMES / "C_197.jpeg").convert("RGB")
    raw = raw.resize((640, 360), Image.LANCZOS).crop((80, 0, 560, 360))
    rot = raw.rotate(-134.77, expand=True, resample=Image.BICUBIC, fillcolor=(241, 245, 249))
    H = rot.height
    out = Image.new("RGB", (480 + 90 + rot.width, H), (241, 245, 249))
    out.paste(raw, (0, (H - 360) // 2))
    out.paste(rot, (480 + 90, 0))
    d = ImageDraw.Draw(out)
    ax, ay = 480 + 8, H // 2
    d.line([(ax, ay), (ax + 52, ay)], fill=(37, 99, 235), width=7)
    d.polygon([(ax + 52, ay - 14), (ax + 72, ay), (ax + 52, ay + 14)], fill=(37, 99, 235))
    return out


def step_search(cfg):
    raster = project_path(cfg["paths"]["reference_map"])
    _, chunks = load_chunks_sqlite(project_path(cfg["paths"]["cache_dir"]) / "chunks_s512_o50.sqlite")
    ov = Image.fromarray(read_overview_rgb(raster, 8)).convert("RGB").resize((800, 800), Image.LANCZOS)
    ov = Image.blend(ov, Image.new("RGB", ov.size, (15, 23, 42)), 0.35)
    k = 800 / 4352
    lay = Image.new("RGBA", ov.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for g in range(0, 4353, 512):          # the non-overlapping 512 px grid, for scale
        d.line([(g * k, 0), (g * k, 800)], fill=(255, 255, 255, 50), width=1)
        d.line([(0, g * k), (800, g * k)], fill=(255, 255, 255, 50), width=1)
    # DINOv2 top-10 for C frame 0 (outputs of the localization run, true chunk at rank 10)
    for cid in (185, 149, 186, 184, 74, 148, 169, 150, 72, 80):
        c = chunks[cid]
        box_ = (c.px_x0 * k, c.px_y0 * k, (c.px_x0 + c.px_size) * k, (c.px_y0 + c.px_size) * k)
        d.rectangle(box_, fill=(37, 99, 235, 70), outline=(147, 197, 253, 255), width=2)
    gx, gy = (273907.11 - 273750) / 0.45 * k, (4514500 - 4513854.27) / 0.45 * k
    d.ellipse((gx - 9, gy - 9, gx + 9, gy + 9), fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=2)
    return Image.alpha_composite(ov.convert("RGBA"), lay).convert("RGB")


def step_flow():
    """KLT optical flow between C frames 100 and 101 (forward-backward checked)."""
    a = cv2.imread(str(FRAMES / "C_100.jpeg"))
    b = cv2.imread(str(FRAMES / "C_101.jpeg"))
    a, b = (cv2.resize(x, (960, 540)) for x in (a, b))
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    p0 = cv2.goodFeaturesToTrack(ga, 120, 0.01, 40)
    lk = dict(winSize=(31, 31), maxLevel=4)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p0, None, **lk)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, p1, None, **lk)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1) < 0.5)
    print("KLT tracks:", int(good.sum()), "median motion px:",
          np.median(np.linalg.norm((p1 - p0).reshape(-1, 2)[good], axis=1)))
    out = (a * 0.8).astype(np.uint8)
    for (x0, y0), (x1, y1), ok in zip(p0.reshape(-1, 2), p1.reshape(-1, 2), good):
        if not ok:
            continue
        x2, y2 = x1, y1
        cv2.arrowedLine(out, (int(x0), int(y0)), (int(x2), int(y2)), (178, 230, 45), 2, cv2.LINE_AA,
                        tipLength=0.3)
        cv2.circle(out, (int(x0), int(y0)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def steps():
    cfg = load_config()
    live = Image.open(LIVE)
    match = Image.open(IMG / "06_match.jpg")
    panels = [
        (1, "Align", "raw frame (heading 135°) → rotated to north", step_align(), "meet"),
        (2, "Candidate chunks", "blue: DINOv2 top-10 of 256 · white: drone", step_search(cfg), "meet"),
        (3, "SuperPoint + LightGlue", "70 inlier matches between frame and chunk",
         crop(live, 0.02, 0.565, 0.505, 0.955), "meet"),
        (4, "Absolute position", "green: frame footprint on the map",
         crop(match, 0.6, 0.33, 0.9, 0.68), "slice"),
        (5, "KLT optical flow", "motion between two consecutive frames", step_flow(), "slice"),
        (6, "EKF track", "estimated route of flight C, median error 1.6 m",
         crop(live, 0.525, 0.127, 1.0, 0.852), "slice"),
    ]
    CW, IH, GAP, M = 340, 220, 20, 30
    s = Svg(M * 2 + 3 * CW + 2 * GAP, 2 * (IH + 74) + 22)
    for i, (n, title, sub, im, fit) in enumerate(panels):
        x = M + (i % 3) * (CW + GAP)
        y = 16 + (i // 3) * (IH + 74)
        s.image(x, y, CW, IH, uri(im, CW, IH), fit)
        col = TEAL if n in (5, 6) else (INK if n == 1 else BLUE)
        s.badge(x + 12, y + IH + 24, n, col)
        s.text(x + 30, y + IH + 29, title, 15, 700, INK, "start")
        s.text(x, y + IH + 50, sub, 12.5, 400, MUTED, "start")
    s.save(IMG / "pipeline_steps.svg")


if __name__ == "__main__":
    flowchart()
    steps()
