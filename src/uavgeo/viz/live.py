"""
Canlı izleme penceresi (sunum / demo için): konumlandırma çalışırken her kareyi gösterir.

Yerleşim (1600x900):
  ┌──────────── kamera karesi ────────────┐┌──────── referans harita ────────┐
  │ (HUD: kare, mod, inlier, hata, hız)   ││ gerçek rota (beyaz), EKF (mavi),│
  ├──────── son harita eşlemesi ──────────┤│ eşlemeler (yeşil/kırmızı),      │
  │ görünüm  <-- inlier çizgileri -->  chunk ││ %95 güven elipsi, yön oku,      │
  │                                        ││ eşleşen chunk ve görüş alanı     │
  └────────────────────────────────────────┘└──── hata grafiği ───────────────┘

Tuşlar: SPACE duraklat/devam, F tam ekran, Q/ESC çık.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uavgeo.mapdb import read_chunk_rgb, read_region_rgb

W, H = 1600, 900
LW = 840                    # sol panel genişliği
MW = W - LW                 # harita paneli genişliği
PLOT_H = 130                # hata grafiği yüksekliği
MH = H - PLOT_H             # harita paneli yüksekliği

# BGR renkler
WHITE, GRAY, CYAN, GREEN, RED, YELLOW, ORANGE = ((255, 255, 255), (150, 150, 150), (255, 200, 0),
                                                  (80, 230, 80), (60, 60, 255), (0, 230, 255), (0, 150, 255))
BG = (28, 28, 30)


def _font(size: int):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        for p in (Path("C:/Windows/Fonts") / name, Path(name)):
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fit(img: np.ndarray, w: int, h: int) -> tuple[np.ndarray, float]:
    """Görüntüyü en-boy oranını koruyarak (w, h) kutusuna sığdırır."""
    s = min(w / img.shape[1], h / img.shape[0])
    out = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, s


class LiveView:
    def __init__(self, raster_path, georef, chunks, title: str,
                 gt_track: np.ndarray | None = None, record_path: str | Path | None = None,
                 record_fps: float = 10.0, follow_m: float = 800.0, realtime: bool = False):
        # Harita bütünüyle belleğe alınmaz (şehir ölçeğinde 22 000 px'ten büyük olabilir): yalnızca
        # panelde görünen bölge panel çözünürlüğünde, eşleşen chunk ise gerektiğinde okunur.
        self.raster_path = raster_path
        self.georef, self.chunks, self.title = georef, chunks, title
        self.gt_track = gt_track
        self.f_big, self.f_mid, self.f_small = _font(26), _font(20), _font(16)
        self.texts: list = []

        # Harita kırpması: rota (+ pay) ya da -gerçek rota yoksa- önce tüm harita; ilk konum bulununca
        # tahmini konumu izleyen `follow_m` genişliğinde bir pencere (takip görünümü)
        mh, mw = georef.height, georef.width
        self.follow = gt_track is None or not len(gt_track)
        self.follow_px = follow_m / georef.gsd
        self.zoomed = False
        if not self.follow:
            px, py = georef.map_to_pixel(gt_track[:, 0], gt_track[:, 1])
            pad = 200.0 / georef.gsd
            x0, x1, y0, y1 = px.min() - pad, px.max() + pad, py.min() - pad, py.max() + pad
        else:
            x0, x1, y0, y1 = 0, mw, 0, mh
        self._set_view((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)

        import threading

        self.fused, self.gt_seen, self.fixes, self.errs, self.map_errs = [], [], [], [], []
        self.match_panel = self._empty_match_panel()
        self.paused, self.fullscreen = False, False
        self.lock = threading.Lock()
        self.cur, self.proc_times = None, []
        self.realtime, self.quit, self.done, self.t_offset = realtime, False, False, 0.0
        self.record_path, self.record_fps, self.writer = record_path, record_fps, None
        if not realtime:                               # gerçek zamanlı kipte pencere görüntü iş parçacığına ait
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, W, H)

    def _set_view(self, cx: float, cy: float, w: float, h: float) -> None:
        """Harita panelini harita pikseli (cx, cy) merkezli, en az w x h px'lik bölgeye ayarlar."""
        georef = self.georef
        mh, mw = georef.height, georef.width
        asp = MW / MH
        if w / h < asp:
            w = h * asp
        else:
            h = w / asp
        w, h = min(w, mw), min(h, mh)
        self.cx0 = int(np.clip(cx - w / 2, 0, mw - w))
        self.cy0 = int(np.clip(cy - h / 2, 0, mh - h))
        cw, chh = int(w), int(h)
        self.ms = min(MW / cw, MH / chh)                                 # panel px / harita px
        bw, bh = max(1, int(cw * self.ms)), max(1, int(chh * self.ms))
        crop = read_region_rgb(self.raster_path, self.cx0, self.cy0, cw, chh,
                               out_w=bw if self.ms < 1 else None, out_h=bh if self.ms < 1 else None)
        bg = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), (bw, bh),
                        interpolation=cv2.INTER_AREA if self.ms < 1 else cv2.INTER_LINEAR)
        self.map_bg = np.full((MH, MW, 3), BG, np.uint8)
        self.map_bg[:bg.shape[0], :bg.shape[1]] = (bg * 0.85).astype(np.uint8)   # biraz karart: çizimler öne çıksın
        self.px_per_m = self.ms / georef.gsd

    def _follow(self, en) -> None:
        """Takip görünümü: ilk konumda yakınlaş; konum panelin orta bölgesinden çıkınca kaydır."""
        q = self._en_to_panel(*en)
        inside = 0.2 * MW <= q[0] <= 0.8 * MW and 0.2 * MH <= q[1] <= 0.8 * MH
        if self.zoomed and inside:
            return
        px, py = self.georef.map_to_pixel(*en)
        self._set_view(float(px), float(py), self.follow_px, self.follow_px * MH / MW)
        self.zoomed = True

    # ------------------------------------------------------------------ yardımcılar
    def _en_to_panel(self, e, n) -> np.ndarray:
        x, y = self.georef.map_to_pixel(e, n)
        return np.stack([(np.asarray(x) - self.cx0) * self.ms, (np.asarray(y) - self.cy0) * self.ms], -1)

    def _mpx_to_panel(self, x, y) -> np.ndarray:
        return np.stack([(np.asarray(x) - self.cx0) * self.ms, (np.asarray(y) - self.cy0) * self.ms], -1)

    def _text(self, xy, s, color=WHITE, font=None, bg=None):
        self.texts.append((xy, s, color, font or self.f_mid, bg))

    def _empty_match_panel(self) -> np.ndarray:
        p = np.full((H - 472, LW, 3), BG, np.uint8)
        return p

    # ------------------------------------------------------------------ eşleme görseli
    def set_match(self, view_img: np.ndarray, chunk_id: int, p0: np.ndarray, p1: np.ndarray,
                  ok: bool, frame_idx: int, n_inliers: int) -> None:
        ph = H - 472
        box = (LW - 30) // 2, ph - 72
        ch = self.chunks[chunk_id]
        tile = cv2.cvtColor(read_chunk_rgb(self.raster_path, ch), cv2.COLOR_RGB2BGR)
        a, sa = _fit(cv2.cvtColor(view_img, cv2.COLOR_RGB2BGR), *box)
        b, sb = _fit(tile, *box)
        p = np.full((ph, LW, 3), BG, np.uint8)
        ax, ay = 10 + (box[0] - a.shape[1]) // 2, 40 + (box[1] - a.shape[0]) // 2
        bx, by = 20 + box[0] + (box[0] - b.shape[1]) // 2, 40 + (box[1] - b.shape[0]) // 2
        p[ay:ay + a.shape[0], ax:ax + a.shape[1]] = a
        p[by:by + b.shape[0], bx:bx + b.shape[1]] = b
        col = GREEN if ok else RED
        if len(p0):
            sel = np.linspace(0, len(p0) - 1, min(len(p0), 80)).astype(int)
            for (x0, y0), (x1, y1) in zip(p0[sel], p1[sel]):
                q0 = (int(ax + x0 * sa), int(ay + y0 * sa))
                q1 = (int(bx + x1 * sb), int(by + y1 * sb))
                cv2.line(p, q0, q1, col, 1, cv2.LINE_AA)
                cv2.circle(p, q0, 2, col, -1, cv2.LINE_AA)
                cv2.circle(p, q1, 2, col, -1, cv2.LINE_AA)
        cv2.rectangle(p, (bx - 1, by - 1), (bx + b.shape[1], by + b.shape[0]), YELLOW, 1)
        self.match_panel = p
        self.match_info = (frame_idx, chunk_id, n_inliers, ok)

    # ------------------------------------------------------------------ ana çizim
    def update(self, frame_rgb: np.ndarray, row: dict, gt_en, fused_en, cov2, fix_en, yaw_deg,
               footprint_mpx: np.ndarray | None, chunk_id: int | None, n_total: int) -> bool:
        """Bir işlenmiş karenin sonucunu alır. Normal kipte hemen çizer; gerçek zamanlı kipte çizimi
        görüntü iş parçacığı videonun kendi hızında yapar. Kullanıcı çıkmak isterse False döner."""
        self._ingest(row, gt_en, fused_en, cov2, fix_en, yaw_deg, footprint_mpx, chunk_id, n_total)
        if self.realtime:
            return not self.quit
        self._show(self._render(frame_rgb))
        return self._keys(1)

    def _ingest(self, row, gt_en, fused_en, cov2, fix_en, yaw_deg, footprint_mpx, chunk_id, n_total) -> None:
        import time

        with self.lock:
            if gt_en is not None and np.all(np.isfinite(gt_en)):
                self.gt_seen.append(gt_en)
            if chunk_id is not None and chunk_id >= 0:
                self.last_chunk, self.last_fp = chunk_id, footprint_mpx
            if fix_en is not None:
                self.fixes.append((fix_en, row.get("map_status") == "OK" and row.get("ekf_status") != "rejected"))
            if fused_en is not None:
                self.fused.append(fused_en)
            err = row.get("fused_err_m") if row.get("fused_err_m") != "" else row.get("map_err_m")
            self.errs.append(float(err) if err not in (None, "") else float("nan"))
            if self.follow:
                tgt = fused_en if fused_en is not None else (
                    fix_en if fix_en is not None and row.get("map_status") == "OK" else None)
                if tgt is not None:
                    self.follow_tgt = tgt
            self.cur = dict(row=row, gt_en=gt_en, fused_en=fused_en, cov2=cov2, yaw=yaw_deg, err=err,
                            n_total=n_total)
            now = time.perf_counter()
            self.proc_times.append(now)
            while len(self.proc_times) > 2 and now - self.proc_times[0] > 10.0:
                self.proc_times.pop(0)

    def _proc_rate(self) -> float:
        """Son ~10 s'de işlenen kare sayısı / süre (gerçek işlem hızı)."""
        t = self.proc_times
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def _render(self, frame_rgb: np.ndarray | None, video_t: float | None = None) -> np.ndarray:
        with self.lock:
            cur = dict(self.cur) if self.cur else None
            gt_seen, fixes, fused = list(self.gt_seen), list(self.fixes[-400:]), list(self.fused)
            n_done = len(self.errs)
            chunk_id, footprint_mpx = getattr(self, "last_chunk", None), getattr(self, "last_fp", None)
            tgt = getattr(self, "follow_tgt", None)
        self.texts = []
        canvas = np.full((H, W, 3), BG, np.uint8)
        row = cur["row"] if cur else {}
        fused_en = cur["fused_en"] if cur else None

        # --- Sol üst: kamera karesi
        if frame_rgb is not None:
            fr, _ = _fit(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), LW, 472)
            canvas[(472 - fr.shape[0]) // 2:(472 - fr.shape[0]) // 2 + fr.shape[0], :fr.shape[1]] = fr
        cv2.rectangle(canvas, (0, 0), (LW, 44), BG, -1)
        rate = self._proc_rate()
        if video_t is not None:                        # gerçek zamanlı: video akar, işlem arkadan gelir
            pt = row.get("t_s") if row else None
            # Zamanlar videonun kendi saatinde (ör. --start 40 ise 40.0 s'den başlar)
            self._text((12, 8), f"Video {self.t_offset + video_t:5.1f} s", WHITE, self.f_mid)
            if pt not in (None, ""):
                lag = max(0.0, video_t - (float(pt) - self.t_offset))
                self._text((170, 8), f"son işlenen kare {float(pt):5.1f} s  (gecikme {lag:.1f} s)",
                           GREEN if lag < 1.0 else YELLOW if lag < 3.0 else RED, self.f_mid)
            self._text((640, 8), f"işlem {rate:3.1f} kare/s", GRAY, self.f_mid)
        elif row:
            self._text((12, 8), f"Kare {row['frame']}  ({n_done}/{cur['n_total']})", WHITE, self.f_mid)
            self._text((690, 8), f"{rate:4.1f} kare/s", GRAY)
        if row:
            mode = row.get("map_mode") or "odometri"
            st = row.get("map_status") or ""
            y = 50 if video_t is not None else 8
            x = 12 if video_t is not None else 250
            if video_t is not None:
                cv2.rectangle(canvas, (0, 44), (LW, 80), BG, -1)
            self._text((x, y), f"Mod: {mode}" + (f"  [{st}]" if st else ""),
                       GREEN if st == "OK" else RED if st == "ZAYIF" else GRAY)
            if row.get("inliers") != "":
                self._text((x + 270, y), f"inlier: {row['inliers']}", WHITE)

        # --- Sol alt: son eşleme
        canvas[472:, :LW] = self.match_panel
        info = getattr(self, "match_info", None)
        if info:
            fi, cid, ni, ok = info
            self._text((12, 480), f"Son harita eşlemesi: kare {fi} → chunk #{cid}   "
                                  f"{ni} inlier  (SuperPoint + LightGlue + MAGSAC++)",
                       GREEN if ok else RED, self.f_small)
            self._text((12, 868), "kamera görüntüsü (kuzeye döndürülmüş)", GRAY, self.f_small)
            self._text((LW // 2 + 12, 868), "referans uydu haritası (chunk)", GRAY, self.f_small)
        else:
            self._text((12, 480), "Henüz harita eşlemesi yok", GRAY, self.f_small)

        # --- Sağ: harita
        if self.follow and tgt is not None:
            self._follow(tgt)
        m = self.map_bg.copy()
        if self.gt_track is not None and len(self.gt_track) > 1:
            cv2.polylines(m, [self._en_to_panel(self.gt_track[:, 0], self.gt_track[:, 1]).astype(np.int32)],
                          False, GRAY, 1, cv2.LINE_AA)
        if len(gt_seen) > 1:
            g = np.array(gt_seen)
            cv2.polylines(m, [self._en_to_panel(g[:, 0], g[:, 1]).astype(np.int32)], False, WHITE, 2, cv2.LINE_AA)
        if chunk_id is not None and chunk_id >= 0:
            ch = self.chunks[chunk_id]
            c = self._mpx_to_panel([ch.px_x0, ch.px_x0 + ch.px_size], [ch.px_y0, ch.px_y0 + ch.px_size]).astype(int)
            cv2.rectangle(m, tuple(c[0]), tuple(c[1]), YELLOW, 1, cv2.LINE_AA)
        if footprint_mpx is not None:
            fp = self._mpx_to_panel(footprint_mpx[:, 0], footprint_mpx[:, 1]).astype(np.int32)
            cv2.polylines(m, [fp], True, GREEN, 1, cv2.LINE_AA)
        for (e, n), good in fixes:
            q = self._en_to_panel(e, n).astype(int)
            cv2.circle(m, tuple(q), 2, GREEN if good else RED, -1, cv2.LINE_AA)
        if len(fused) > 1:
            f = np.array(fused)
            cv2.polylines(m, [self._en_to_panel(f[:, 0], f[:, 1]).astype(np.int32)], False, CYAN, 2, cv2.LINE_AA)
        if fused_en is not None:
            q = self._en_to_panel(*fused_en)
            cov2, yaw_deg = cur["cov2"], cur["yaw"]
            if cov2 is not None:                       # %95 güven elipsi
                w_, v_ = np.linalg.eigh(cov2)
                t = np.linspace(0, 2 * np.pi, 48)
                circ = np.stack([np.cos(t), np.sin(t)], 1) * (2.4477 * np.sqrt(np.maximum(w_, 0)))
                pts = (circ @ v_.T) + np.asarray(fused_en)
                cv2.polylines(m, [self._en_to_panel(pts[:, 0], pts[:, 1]).astype(np.int32)], True, ORANGE, 1,
                              cv2.LINE_AA)
            if yaw_deg is not None and np.isfinite(yaw_deg):
                r = math.radians(yaw_deg)
                tip = q + 28 * np.array([math.sin(r), -math.cos(r)])
                cv2.arrowedLine(m, tuple(q.astype(int)), tuple(tip.astype(int)), CYAN, 2, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(m, tuple(q.astype(int)), 6, CYAN, -1, cv2.LINE_AA)
            cv2.circle(m, tuple(q.astype(int)), 6, (0, 0, 0), 1, cv2.LINE_AA)
        gt_en = cur["gt_en"] if cur else None
        if gt_en is not None and np.all(np.isfinite(gt_en)):
            cv2.circle(m, tuple(self._en_to_panel(*gt_en).astype(int)), 5, WHITE, 2, cv2.LINE_AA)
        # ölçek çubuğu (100 m)
        L = int(100 * self.px_per_m)
        cv2.rectangle(m, (MW - L - 30, MH - 34), (MW - 10, MH - 8), BG, -1)
        cv2.line(m, (MW - L - 20, MH - 14), (MW - 20, MH - 14), WHITE, 2)
        canvas[:MH, LW:] = m
        self._text((LW + MW - L - 20, MH - 38), "100 m", WHITE, self.f_small)

        # gösterge kutusu
        err = cur["err"] if cur else None
        sig = row.get("sigma_m") if row else None
        cv2.rectangle(canvas, (LW, 0), (W, 112), BG, -1)
        self._text((LW + 14, 6), "GPS'siz konum", WHITE, self.f_big)
        if err not in (None, ""):
            self._text((LW + 14, 42), f"Hata: {float(err):.1f} m", GREEN if float(err) < 5 else
                       YELLOW if float(err) < 15 else RED, self.f_big)
        elif fused_en is None:
            self._text((LW + 14, 42), "Konum aranıyor…", ORANGE, self.f_big)
        else:                                          # gerçek konum yok: tahmini koordinat
            lat, lon = self.georef.map_to_latlon(*fused_en)
            self._text((LW + 14, 46), f"{lat:.5f}, {lon:.5f}", CYAN, self.f_mid)
        if sig not in (None, ""):
            self._text((LW + 230, 48), f"σ = {float(sig):.1f} m", ORANGE, self.f_mid)
        if row and row.get("est_yaw") != "":
            self._text((LW + 380, 48), f"yön {float(row['est_yaw']):.0f}°", CYAN, self.f_mid)
        if row and row.get("agl") != "":
            self._text((LW + 520, 48), f"irtifa {row['agl']} m  eğim {row['tilt']}°", GRAY, self.f_small)
        lx = LW + 14
        legend = (("gerçek rota", WHITE), ("EKF tahmini", CYAN), ("eşleme OK", GREEN),
                  ("red / zayıf", RED), ("%95 güven", ORANGE), ("chunk", YELLOW))
        for label, col in legend[1:] if self.follow else legend:
            cv2.circle(canvas, (lx + 6, 96), 5, col, -1, cv2.LINE_AA)
            self._text((lx + 16, 85), label, col, self.f_small)
            lx += 118

        # --- Sağ alt: hata grafiği
        with self.lock:
            errs = list(self.errs)
        self._plot(canvas, errs)

        # metinleri PIL ile yaz (Türkçe karakterler için)
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        for (x, y), s, col, font, _ in self.texts:
            d.text((x, y), s, fill=(col[2], col[1], col[0]), font=font)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def _show(self, canvas: np.ndarray) -> None:
        self.last = canvas
        if self.record_path:
            if self.writer is None:
                self.writer = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.record_fps, (W, H))
            self.writer.write(canvas)
        cv2.imshow(self.title, canvas)

    # ------------------------------------------------------------------ gerçek zamanlı kip
    def start_realtime(self, frame_at, duration_s: float, t_offset: float = 0.0, display_fps: float = 25.0) -> None:
        """Gerçek zamanlı kip: video `display_fps` hızında, kendi saatinde akar (ayrı iş parçacığı;
        pencere de o iş parçacığına aittir). `frame_at(t)` videonun t. saniyesindeki kareyi (RGB) verir.
        Konumlandırma döngüsü `clock()` ile o anki video zamanını okuyup en güncel kareyi işler."""
        import threading
        import time

        self.realtime, self.duration_s, self.t_offset = True, float(duration_s), float(t_offset)
        self.display_fps = float(display_fps)
        self.record_fps = self.display_fps
        self._frame_at = frame_at
        self._t0, self._paused_at, self._paused_total = time.perf_counter(), None, 0.0
        self._thread = threading.Thread(target=self._display_loop, daemon=True)
        self._thread.start()

    def clock(self) -> float:
        """Gerçek zamanlı kipte geçen video süresi (s; duraklatılan süre sayılmaz)."""
        import time

        now = self._paused_at if self._paused_at is not None else time.perf_counter()
        return min(self.duration_s, now - self._t0 - self._paused_total)

    def _display_loop(self) -> None:
        import time

        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, W, H)
        period = 1.0 / self.display_fps
        while not self.quit:
            t_start = time.perf_counter()
            vt = self.clock()
            try:
                fr = self._frame_at(vt)
            except Exception:                          # video sonu ya da okuma hatası: son kareyi tut
                fr = getattr(self, "_last_frame", None)
            self._last_frame = fr
            canvas = self._render(fr, video_t=vt)
            if self.done:                              # işlem bitti: kaydı kapat, son görüntüyü beklet
                if self.writer is not None:
                    self.writer.release()
                    self.writer = None
                self.record_path = None
                cv2.rectangle(canvas, (LW + 10, MH - 80), (LW + 420, MH - 46), BG, -1)
                cv2.putText(canvas, "Bitti - kapatmak icin bir tusa bas", (LW + 18, MH - 56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
                cv2.imshow(self.title, canvas)
            else:
                self._show(canvas)
            k = cv2.waitKey(max(1, int((period - (time.perf_counter() - t_start)) * 1000))) & 0xFF
            if k in (ord("q"), 27):
                self.quit = True
            elif k in (ord("f"), ord("F")):
                self.fullscreen = not self.fullscreen
                cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            elif k == ord(" ") and not self.done:
                if self._paused_at is None:
                    self._paused_at = time.perf_counter()
                else:
                    self._paused_total += time.perf_counter() - self._paused_at
                    self._paused_at = None
            elif k != 255 and self.done:
                self.quit = True
            try:
                if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    self.quit = True
            except cv2.error:
                self.quit = True
        cv2.destroyAllWindows()

    def _plot(self, canvas, errs):
        x0, y0, w, h = LW + 50, MH + 18, MW - 70, PLOT_H - 40
        cv2.rectangle(canvas, (LW, MH), (W, H), BG, -1)
        e = np.array(errs, dtype=float)
        top = max(10.0, float(np.nanpercentile(e, 98)) * 1.2) if np.isfinite(e).any() else 10.0
        top = min(top, 100.0)
        for v in (0, 5, top):
            yy = int(y0 + h - v / top * h)
            cv2.line(canvas, (x0, yy), (x0 + w, yy), (70, 70, 70), 1)
            self._text((LW + 8, yy - 9), f"{v:.0f} m", GRAY, self.f_small)
        n = len(e)
        if n > 1:
            xs = x0 + np.arange(n) / (n - 1) * w
            ys = y0 + h - np.clip(e, 0, top) / top * h
            seg = []
            for xv, yv in zip(xs, ys):
                if np.isfinite(yv):
                    seg.append((xv, yv))
                elif len(seg) > 1:
                    cv2.polylines(canvas, [np.int32(seg)], False, CYAN, 2, cv2.LINE_AA)
                    seg = []
                else:
                    seg = []
            if len(seg) > 1:
                cv2.polylines(canvas, [np.int32(seg)], False, CYAN, 2, cv2.LINE_AA)
        fe = e[np.isfinite(e)]
        lab = "Konum hatası (m)" + (f"   ortalama {fe.mean():.1f} m · medyan {np.median(fe):.1f} m" if len(fe) else "")
        if self.follow and not len(fe):
            lab = "Konum hatası: gerçek konum (GPS) yok, ölçülemez — doğruluk sol alttaki eşleşmeden gözle izlenir"
        self._text((x0, MH + 0), lab, WHITE, self.f_small)

    def _keys(self, wait: int) -> bool:
        while True:
            k = cv2.waitKey(wait) & 0xFF
            if k in (ord("q"), 27):
                return False
            if k in (ord("f"), ord("F")):
                self.fullscreen = not self.fullscreen
                cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            if k == ord(" "):
                self.paused = not self.paused
            try:
                if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
            if not self.paused:
                return True
            wait = 30

    def finish(self) -> None:
        """Son kareyi bekletir (bir tuşa basılınca ya da pencere kapanınca kapanır)."""
        if self.realtime:
            self.done = True
            self._thread.join()
            if self.writer is not None:
                self.writer.release()
            return
        if self.writer is not None:
            self.writer.release()
        if getattr(self, "last", None) is not None:
            img = self.last.copy()
            cv2.rectangle(img, (LW + 10, MH - 80), (LW + 420, MH - 46), BG, -1)
            cv2.putText(img, "Bitti - kapatmak icin bir tusa bas", (LW + 18, MH - 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
            cv2.imshow(self.title, img)
            while True:
                k = cv2.waitKey(100)
                try:
                    vis = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    break
                if k != -1 or vis < 1:
                    break
        cv2.destroyAllWindows()
