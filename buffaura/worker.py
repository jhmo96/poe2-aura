"""캡처 → 인식 → 추적 루프 (별도 스레드)."""
from __future__ import annotations

import logging
import os
import threading
import time
import traceback

import cv2

from .imgio import imwrite
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from . import winutil
from .config import DEBUG_DIR, Config
from .detector import BuffDetector
from .glyphs import DigitLibrary
from . import expedition, journal, loading
from .tracker import BuffTracker, CountdownLearner


class CaptureWorker(QThread):
    states = pyqtSignal(object)      # {"game_focused": bool, "game_found": bool, "buffs": {id: state}}
    events = pyqtSignal(object)      # [(kind, arg), ...]
    error = pyqtSignal(str)

    def __init__(self, cfg: Config, lib: DigitLibrary, rune_lib=None, poller=None):
        super().__init__()
        self.cfg = cfg
        self.lib = lib
        self._running = True
        self._rebuild = True
        self._lock = threading.Lock()
        self._last_frame: np.ndarray | None = None
        self._last_frame_info: dict = {}
        self._debug_request = False
        self._gui_cmds: list[str] = []
        self._need_frame_until = 0.0
        self.detectors: dict[str, BuffDetector] = {}
        self.loading_state = loading.LoadingState()
        self.rune_lib = rune_lib
        self.poller = poller
        self.selection = journal.SelectionTracker()
        self._was_loading = False
        self._last_rows_screen: list = []
        self._last_open_time = -1e9
        self._last_journal_roi = None
        self._jcache: dict = {}
        self._jsig = None
        self._jrow_runes: dict = {}     # 일지가 열려 있는 동안 줄마다 확인된 장식 룬 (툴팁에 가려져도 유지)
        self._last_cells: list = []
        self._last_roi_rect = None
        self._last_rows_debug: list = []
        self._last_open_roi = None
        self._journal_log_state = None
        self._session_rows: dict = {}   # 일지가 열려 있는 동안 본 줄: 위치 → 영역·칸 (마우스를 올려 안 보이는 줄 보완)
        self._rows_hist: list = []      # (캡처 시각, 줄 영역, 일지 화면, 원점, 배율) 최근 몇 프레임
        self._last_open_scale = 1.0
        self._exp_widget = None
        self._exp_watch = expedition.DetonationWatch()
        self._last_det_check = 0.0
        self.last_expedition: dict = {}
        self.loading_det: loading.LoadingDetector | None = None
        self._last_loading_strip = None
        self.trackers: dict[str, BuffTracker] = {}

    # ---- GUI 스레드에서 호출 ----
    def stop(self) -> None:
        self._running = False

    def request_rebuild(self) -> None:
        self._rebuild = True

    def request_frame(self, seconds: float = 15.0) -> None:
        """버프 등록용: 사용 중인 버프가 없어도 잠시 동안 버프창을 캡처."""
        self._need_frame_until = time.monotonic() + seconds

    def undo_selection(self) -> None:
        self._gui_cmds.append("undo")

    def reset_selection(self) -> None:
        self._gui_cmds.append("reset")

    def request_debug_dump(self) -> None:
        self._debug_request = True

    def snapshot(self) -> tuple[np.ndarray | None, dict]:
        with self._lock:
            f = None if self._last_frame is None else self._last_frame.copy()
            return f, dict(self._last_frame_info)

    # ---- 내부 ----
    def _build(self, settings: dict) -> None:
        self.detectors.clear()
        old = self.trackers
        self.trackers = {}
        for spec in settings["buffs"]:
            if not spec.get("enabled", True):
                continue
            try:
                self.detectors[spec["id"]] = BuffDetector(spec, self.lib, int(settings["text_threshold"]))
            except Exception as e:  # noqa: BLE001
                self.error.emit(f"[{spec.get('name')}] {e}")
                continue
            self.trackers[spec["id"]] = old.get(spec["id"]) or BuffTracker(spec, settings, CountdownLearner(self.lib))
            self.trackers[spec["id"]].spec = spec
            self.trackers[spec["id"]].alert_before = float(spec.get("alert", {}).get("before_seconds", 3.0))

    def _region(self, settings: dict, sct):
        """(left, top, width, height, game_height, game_hwnd, game_rect)"""
        hwnd = winutil.find_window(settings["game_window_titles"])
        rect = winutil.client_rect(hwnd) if hwnd else None
        if rect is None:
            mons = sct.monitors
            idx = int(settings.get("monitor_index", 1))
            m = mons[idx] if 0 < idx < len(mons) else mons[1]
            rect = (m["left"], m["top"], m["width"], m["height"])
        gx, gy, gw, gh = rect
        s = gh / float(settings.get("reference_height", 1080))
        r = settings["capture_region"]
        left = gx + int(r["x"] * s)
        top = gy + int(r["y"] * s)
        w = min(int(r["w"] * s), gw - int(r["x"] * s))
        h = min(int(r["h"] * s), gh - int(r["y"] * s))
        return left, top, max(8, w), max(8, h), gh, hwnd, rect

    def run(self) -> None:
        import mss

        try:
            sct = mss.mss()
        except Exception as e:  # noqa: BLE001
            self.error.emit(f"화면 캡처 초기화 실패: {e}")
            return
        settings = self.cfg.snapshot()
        last_region_check = 0.0
        region = None
        while self._running:
            t0 = time.monotonic()
            focused = False
            try:
                if self._rebuild:
                    self._rebuild = False
                    settings = self.cfg.snapshot()
                    self._build(settings)
                    self.loading_det = None
                    region = None
                if region is None or t0 - last_region_check > 1.0:
                    region = self._region(settings, sct)
                    last_region_check = t0
                left, top, w, h, game_h, hwnd, game_rect = region
                game_found = hwnd is not None
                fg = winutil.foreground_window()
                focused = (not winutil.IS_WIN) or (game_found and fg == hwnd)
                if winutil.IS_WIN and not game_found and not (t0 < self._need_frame_until or self._debug_request):
                    # 게임이 꺼져 있으면 아무것도 캡처하지 않음
                    self.states.emit({"game_focused": False, "game_found": False, "buffs": {},
                                      "loading": False, "journal": {}})
                    time.sleep(1.0)
                    continue

                # 사용 중인 버프가 없으면 버프창은 캡처하지 않음 (등록·디버그 요청 때만)
                frame = gray = None
                if self.detectors or t0 < self._need_frame_until or self._debug_request:
                    shot = sct.grab({"left": left, "top": top, "width": w, "height": h})
                    frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    with self._lock:
                        self._last_frame = frame
                        self._last_frame_info = {"game_height": game_h, "game_found": game_found}

                now = time.monotonic()
                out, evs, dets = {}, [], {}
                for bid, det in self.detectors.items():
                    d = det.detect(frame, gray, game_h)
                    dets[bid] = d
                    st, e = self.trackers[bid].update(d, now)
                    out[bid] = st
                    evs.extend(e)
                is_loading = False
                lcfg = {**loading.DEFAULT_LOADING, **settings.get("loading", {})}
                jset = {**journal.DEFAULT_JOURNAL, **settings.get("journal", {})}
                # 로딩 화면 판별이 필요한 경우만: 로딩 알림을 켰거나, 버프 표시(로딩 중 숨김)가 있거나,
                # '로딩 화면마다 초기화'를 켰고 지울 기록이 있을 때
                need_loading = (lcfg.get("enabled", True) or bool(self.detectors)
                                or (jset.get("reset_on_loading", False) and bool(self.selection.entries)))
                if need_loading:
                    if self.loading_det is None:
                        self.loading_det = loading.LoadingDetector(lcfg)
                    ll, lt, lw, lh = loading.region(lcfg, game_rect)
                    strip = cv2.cvtColor(np.asarray(sct.grab({"left": ll, "top": lt, "width": lw, "height": lh})),
                                         cv2.COLOR_BGRA2BGR)
                    self._last_loading_strip = strip
                    is_loading = self.loading_state.update(self.loading_det.detect(strip, game_h), now,
                                                           float(lcfg["hide_after"]))
                jstate = self._journal_step(settings, sct, game_rect, now, is_loading, evs, focused)
                self.states.emit({"game_focused": focused, "game_found": game_found, "buffs": out,
                                  "loading": is_loading, "journal": jstate})
                if evs:
                    self.events.emit(evs)
                if self._debug_request:
                    self._debug_request = False
                    self._dump(frame, dets)
            except Exception:  # noqa: BLE001
                self.error.emit(traceback.format_exc(limit=3))
                time.sleep(1.0)

            spent = time.monotonic() - t0
            if spent > 0.6:
                logging.warning("한 프레임 처리에 %.2f초 걸림 (클릭 판정이 늦어질 수 있음)", spent)
            fps = float(settings.get("fps", 10))
            if not focused:
                fps = min(fps, 3.0)
            dt = time.monotonic() - t0
            time.sleep(max(0.005, 1.0 / fps - dt))

    def _journal_step(self, settings: dict, sct, game_rect, now: float, is_loading: bool, evs: list,
                      focused: bool = True) -> dict:
        jcfg = {**journal.DEFAULT_JOURNAL, **settings.get("journal", {})}
        dbg = bool(settings.get("debug_logging", False))       # 트레이 메뉴 '디버그 기록'
        dlog = logging.info if dbg else (lambda *a, **k: None)
        sel = self.selection
        sel.commit_window = float(jcfg["commit_window"])
        # (선택) 로딩 화면이 시작될 때 초기화
        if jcfg.get("reset_on_loading", False) and is_loading and not self._was_loading and sel.entries:
            sel.reset()
            evs.append(("journal_reset", "loading"))
        self._was_loading = is_loading
        # 탐험 기폭 감지 → 초기화
        # 지울 기록이 있을 때만, 0.15초마다 확인 (기폭 상태는 몇 초씩 유지되므로 충분)
        if (jcfg.get("enabled", True) and jcfg.get("reset_on_detonate", True) and not is_loading and focused
                and sel.entries and now - self._last_det_check >= 0.15):
            self._last_det_check = now
            try:
                if self._exp_widget is None:
                    self._exp_widget = expedition.ExpeditionWidget()
                ex, ey, ew, eh = expedition.region(game_rect)
                wimg = cv2.cvtColor(np.asarray(sct.grab({"left": ex, "top": ey, "width": ew, "height": eh})),
                                    cv2.COLOR_BGRA2BGR)
                st = self._exp_widget.read(wimg, game_rect[3])
                self.last_expedition = st
                if self._exp_watch.update(st) and sel.entries:
                    sel.reset()
                    evs.append(("journal_reset", "detonate"))
            except FileNotFoundError as e:
                evs.append(("error", str(e)))
                jcfg["reset_on_detonate"] = False
        # 트레이 메뉴 / 단축키 명령
        cmds, self._gui_cmds = self._gui_cmds, []
        clicks = []
        if self.poller is not None:
            while not self.poller.events.empty():
                e = self.poller.events.get_nowait()
                if e[0] == "click":
                    clicks.append(e)
                elif e[0] == "hotkey":
                    cmds.append(e[2])
        for c in cmds:
            if c == "undo":
                evs.append(("journal_undo", sel.undo() or []))
            elif c == "reset":
                sel.reset()
                evs.append(("journal_reset", "manual"))

        rows_screen, cells_out, is_open, roi_rect = [], [], False, None
        switched = False
        cur_sig = None
        # 게임 창이 앞에 없을 때는 일지를 볼 필요 없음 (게임을 다시 누르면 바로 이어서 봄)
        if jcfg.get("enabled", True) and self.rune_lib is not None and not is_loading and focused:
            jl, jt, jw, jh, js = journal.roi_rect(jcfg, game_rect)
            rt = max(6, int(round(20 * js)))      # 같은 줄로 볼 위치 차이 (줄 간격은 최소 47px)
            cap_time = time.monotonic()
            roi = cv2.cvtColor(np.asarray(sct.grab({"left": jl, "top": jt, "width": jw, "height": jh})),
                               cv2.COLOR_BGRA2BGR)
            self._last_journal_roi = roi
            stats: dict = {}
            rows = journal.analyze(roi, jcfg, js, self.rune_lib, self._jcache, stats)
            sig = tuple(r.cells[0].y for r in rows)
            same = (self._jsig is not None and len(sig) == len(self._jsig)
                    and all(abs(a - b) <= 8 for a, b in zip(sig, self._jsig)))
            n_cells = sum(len(r.cells) for r in rows)
            if rows:
                if stats.get("changed", 0) >= max(2, int(0.3 * n_cells)):
                    switched = True                   # 내용이 다른 일지로 바뀜 (칸 지문으로 판단)
                elif not same and self._jsig is not None and abs(len(sig) - len(self._jsig)) >= 2:
                    switched = True                   # 줄 수가 크게 바뀜
                self._jsig = sig
                # 내용이 바뀐 줄은 그 줄의 기억만 지움 (줄 인식이 흔들리는 것만으로는 지우지 않음)
                for top in stats.get("changed_rows", ()):
                    for kt in [kt for kt in self._jrow_runes if abs(kt - top) <= rt]:
                        del self._jrow_runes[kt]
                self._last_open_roi = roi
                self._last_open_scale = js
                self._last_open_origin = (jl, jt)
            stable = bool(rows)
            is_open = len(rows) > 0
            roi_rect = (jl, jt, jw, jh)
            rows_debug = [[(c.name or "?", "★" if c.highlighted else "", "보류" if c.pending else "") for c in r.cells]
                          for r in rows]
            if switched:
                self._session_rows = {}
            tiers = jcfg.get("tiers", {})
            seen_keys = set()
            for i, r in enumerate(rows):
                top = r.cells[0].y
                kt = next((t for t in self._jrow_runes if abs(t - top) <= rt), top)
                known = self._jrow_runes.setdefault(kt, [])
                if stable:
                    for name in r.runes():
                        if name not in known:
                            known.append(name)
                sk = next((t for t in self._session_rows if abs(t - top) <= rt), top)
                seen_keys.add(sk)
                self._session_rows[sk] = {
                    "rect": (jl + r.x0, jt + r.y0, jl + r.x1, jt + r.y1),
                    "cells": [(jl + c.x, jt + c.y, c.w, c.h, c.highlighted, c.name,
                               stable and c.highlighted and not c.pending and bool(c.name)) for c in r.cells],
                    "pending": any(c.pending for c in r.cells),
                    "runes_key": kt,
                }
            # 유적 창 지문: 모든 줄의 룬 무늬 + 노란 장식 위치 (모든 칸을 다 읽었을 때만)
            if self._session_rows and not any(v["pending"] for v in self._session_rows.values()):
                cur_sig = tuple(tuple((c[5], c[4]) for c in v["cells"]) for _, v in sorted(self._session_rows.items()))
            # 같은 창을 다시 열었으면 그 창에서 고른 룬은 '중복'으로 보지 않음
            chosen = set(sel.chosen(exclude_sig=cur_sig))
            if rows:
                # 이번 프레임에 안 보인 줄(마우스를 올려 강조된 줄 등)은 기억해 둔 내용으로 채움
                srows = sorted(self._session_rows.items())
                for idx, (sk, info) in enumerate(srows):
                    x0_, y0_, x1_, y1_ = info["rect"]
                    if idx + 1 < len(srows):
                        # 아래 줄이 이번 프레임에 안 보였으면(마우스 강조) 이 줄 영역이 그 줄까지 늘어나 있으므로
                        # 기억해 둔 다음 줄 위쪽에서 자른다
                        y1_ = min(y1_, srows[idx + 1][1]["rect"][1])
                    rows_screen.append((x0_, y0_, x1_, y1_, list(self._jrow_runes.get(info["runes_key"], []))))
                    for (cx_, cy_, cw_, ch_, hl_, name_, ok_) in info["cells"]:
                        cells_out.append({"x": cx_, "y": cy_, "w": cw_, "h": ch_, "highlighted": hl_, "name": name_,
                                          "dup": ok_ and name_ in chosen,
                                          "tier": tiers.get(name_, "") if ok_ and name_ not in chosen else ""})
        reported_open = is_open
        if is_open:
            self._last_cells = cells_out
        elif now - self._last_open_time <= 0.35 and self._last_cells:
            # 한두 프레임 인식이 끊겨도 표시를 바로 지우지 않음
            reported_open, cells_out = True, self._last_cells
        else:
            self._jsig = None
            self._jcache = {}
            self._jrow_runes = {}
            self._session_rows = {}
            self._last_cells = []
            if now - self._last_open_time > 2.0:
                self._rows_hist = []
        if is_open:
            self._last_rows_screen, self._last_open_time = rows_screen, now
            self._last_rows_debug = rows_debug
            self._rows_hist.append((cap_time, rows_screen, roi, (jl, jt), js, cur_sig))
            self._rows_hist = self._rows_hist[-8:]
            summary = (len(rows_screen), tuple(tuple(r[4]) for r in rows_screen))
            if summary != self._journal_log_state:
                # 진단용: 일지 내용(줄 수, 줄마다 읽은 장식 룬)이 바뀔 때만 기록
                dlog("일지: %d줄, 줄별 장식 룬 %s | 칸 상태 %s", summary[0], [list(x) for x in summary[1]], rows_debug)
                self._journal_log_state = summary
        elif self._journal_log_state is not None and not reported_open:
            dlog("일지 닫힘")
            self._journal_log_state = None
        for _, t, x, y in clicks:
            # 클릭은 '클릭 전에 찍힌 화면'의 줄에 대응 (클릭 직후 다른 일지로 바뀌어도 이전 일지 기준)
            before = [h for h in self._rows_hist if h[0] <= t]
            if not before or t - before[-1][0] > 0.35:
                continue
            cap_t, rows_at, roi_at, origin_at, scale_at, sig_at = before[-1]
            hit = sel.on_click(t, x, y, rows_at, sig_at)
            if hit:
                runes = sel.pending[1] if sel.pending else []
                if not runes:
                    # 기억이 비어 있으면 그 화면에서 그 줄을 바로 다시 읽음
                    runes = self._reread_row(jcfg, x, y, roi_at, origin_at, scale_at)
                    if runes:
                        sel.pending = (sel.pending[0], runes, sel.pending[2])
                        dlog("  (클릭 직전 화면에서 다시 읽음)")
                dlog("일지 줄 클릭 (%d, %d) → 장식 룬 %s", x, y, runes)
                if not runes and dbg:
                    # 진단용: 그 순간의 일지 화면과 칸 상태를 남김
                    dlog("  장식 룬을 못 읽음. 줄별 칸 상태: %s", self._last_rows_debug)
                    os.makedirs(DEBUG_DIR, exist_ok=True)
                    path = os.path.join(DEBUG_DIR, time.strftime("journal_noread_%Y%m%d_%H%M%S.png"))
                    imwrite(path, roi_at)
                    dlog("  일지 화면 저장: %s", path)
            else:
                dlog("일지 열림 상태에서 줄 밖 클릭 (%d, %d), 줄 영역 %s", x, y,
                             [(r[0], r[1], r[2], r[3]) for r in rows_at])
                strip = [r for r in rows_at if r[0] <= x <= r[2]]
                if strip and dbg:
                    # 진단용: 일지 안쪽 가로 범위를 클릭했는데 줄을 못 찾은 경우 화면 저장
                    os.makedirs(DEBUG_DIR, exist_ok=True)
                    path = os.path.join(DEBUG_DIR, time.strftime("journal_missrow_%Y%m%d_%H%M%S.png"))
                    imwrite(path, roi_at)
                    dlog("  일지 화면 저장: %s", path)
        had_pending = sel.pending is not None
        done = sel.on_frame(now, is_open, switched)
        if done:
            if sel.last_replaced is not None:
                evs.append(("journal_replace", (sel.last_replaced, done)))
                dlog("같은 유적 창에서 다시 선택: %s → %s", sel.last_replaced, done)
            else:
                evs.append(("journal_commit", done))
            dlog("선택 기록: %s (%s)", done, "다른 일지로 바뀜" if switched else "일지 닫힘")
        elif had_pending and sel.pending is None:
            dlog("클릭했지만 선택으로 보지 않음 (일지가 %.1f초 안에 닫히지 않았거나 장식 룬 없음)", sel.commit_window)
        if roi_rect is None and reported_open and self._last_journal_roi is not None:
            roi_rect = self._last_roi_rect
        if roi_rect is not None:
            self._last_roi_rect = roi_rect
        return {"open": reported_open, "roi": roi_rect, "cells": cells_out, "chosen": sel.chosen(),
                "entries": len(sel.entries)}

    def _reread_row(self, jcfg: dict, sx: int, sy: int, roi, origin, scale) -> list[str]:
        ox, oy = origin
        try:
            rows = journal.analyze(roi, jcfg, scale, self.rune_lib)
        except Exception:  # noqa: BLE001
            logging.exception("줄 다시 읽기 실패")
            return []
        for r in rows:
            if ox + r.x0 <= sx <= ox + r.x1 and oy + r.y0 <= sy < oy + r.y1:
                return r.runes()
        return []

    def _dump(self, frame: np.ndarray, dets: dict) -> None:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        vis = frame.copy()
        for bid, d in dets.items():
            if d.rect:
                x, y, w, h = d.rect
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
                txt = f"{bid} {d.score:.2f} {d.word.text() if d.word else '-'}"
                cv2.putText(vis, txt, (x, min(vis.shape[0] - 3, y + h + 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        if self._last_journal_roi is not None:
            imwrite(os.path.join(DEBUG_DIR, f"journal_{ts}.png"), self._last_journal_roi)
        if self._last_loading_strip is not None:
            imwrite(os.path.join(DEBUG_DIR, f"loading_{ts}.png"), self._last_loading_strip)
        imwrite(os.path.join(DEBUG_DIR, f"capture_{ts}.png"), frame)
        imwrite(os.path.join(DEBUG_DIR, f"annotated_{ts}.png"), vis)
        self.events.emit([("debug_saved", DEBUG_DIR)])
