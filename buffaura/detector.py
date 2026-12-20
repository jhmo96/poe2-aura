"""버프 아이콘 템플릿 매칭 + 아이콘 아래 타이머 읽기."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2

from .imgio import imread
import numpy as np

from .config import asset_path
from .glyphs import DigitLibrary, Word, parse_seconds, segment_words


@dataclass
class Detection:
    found: bool
    score: float = 0.0
    rect: tuple[int, int, int, int] | None = None   # 캡처 영역 기준 아이콘(템플릿) 위치
    word: Word | None = None                         # 타이머 글자
    value: int | None = None                         # 완전히 읽힌 경우 초 단위 값
    partial: bool = False                            # 일부만 보여서 부분 인식으로 찾은 경우
    timer_only: bool = False                         # 아이콘은 안 보이고 그 자리 타이머만 읽은 경우


class BuffDetector:
    def __init__(self, spec: dict, library: DigitLibrary, text_threshold: int = 150):
        self.spec = spec
        self.id = spec["id"]
        self.lib = library
        self.text_threshold = text_threshold
        self.threshold = float(spec.get("match_threshold", 0.78))
        self.timer_cfg = spec.get("timer", {})
        tpl = imread(asset_path(spec["template"]), cv2.IMREAD_COLOR)
        if tpl is None:
            raise FileNotFoundError(f"템플릿 이미지를 열 수 없음: {spec['template']}")
        self.base_tpl = tpl
        self.ref_height = float(spec.get("ref_height", 1080))
        self._scaled_for: float | None = None
        self._tpl = tpl
        self._last_xy: tuple[int, int] | None = None
        self._anchor_xy: tuple[int, int] | None = None   # 마지막으로 확실히 찾은 위치
        self._anchor_time = 0.0
        self._last_unknown_save = 0.0
        self.partial_enabled = bool(spec.get("partial_match", True))
        self.partial_threshold = float(spec.get("partial_threshold", 0.86))
        self.partial_max_age = float(spec.get("partial_max_age", 30.0))
        self.timer_only_enabled = bool(spec.get("timer_only_match", True))
        self.partial_grid = int(spec.get("partial_grid", 4))
        self.partial_min_parts = int(spec.get("partial_min_parts", 4))

    def _template_for(self, frame_height_px: float) -> np.ndarray:
        scale = frame_height_px / self.ref_height
        if self._scaled_for is None or abs(scale - self._scaled_for) > 1e-3:
            if abs(scale - 1.0) < 1e-3:
                self._tpl = self.base_tpl
            else:
                h, w = self.base_tpl.shape[:2]
                self._tpl = cv2.resize(self.base_tpl, (max(4, round(w * scale)), max(4, round(h * scale))),
                                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            self._scaled_for = scale
            self._last_xy = None
            self._anchor_xy = None
        return self._tpl

    def _coarse_full_search(self, frame: np.ndarray, tpl: np.ndarray):
        """버프창 전체 탐색: 절반 크기로 먼저 훑고(계산량 1/4), 후보 근처만 원본 크기로 확인."""
        th, tw = tpl.shape[:2]
        if th < 24 or tw < 24:
            return self._match(frame, tpl)
        small = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        stpl = cv2.resize(tpl, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sc, (sx, sy) = self._match(small, stpl)
        if sc < self.threshold - 0.2:
            return sc, (0, 0)
        H, W = frame.shape[:2]
        x0, y0 = max(0, sx * 2 - 6), max(0, sy * 2 - 6)
        x1, y1 = min(W, sx * 2 + tw + 6), min(H, sy * 2 + th + 6)
        return self._match(frame[y0:y1, x0:x1], tpl, x0, y0)

    def _partial_match(self, frame: np.ndarray, tpl: np.ndarray, xy: tuple[int, int]) -> float:
        """아이콘이 일부 가려졌을 때: 마지막 위치에서 아이콘을 격자(기본 4x4)로 나눠 각각 비교한다.

        무늬가 뚜렷한 조각 여러 개(기본 4개)가 기준 이상으로 맞으면 '아이콘이 그 자리에 있다'고 본다.
        같은 자리에서만 비교하므로 다른 아이콘을 잘못 잡을 가능성은 낮다.
        반환값: 맞은 조각 점수들의 평균 (실패 시 -1)
        """
        x, y = xy
        th, tw = tpl.shape[:2]
        H, W = frame.shape[:2]
        pad = max(2, round(th * 0.06))
        n = self.partial_grid
        good = []
        for gy in range(n):
            for gx in range(n):
                px0, px1 = gx * tw // n, (gx + 1) * tw // n
                py0, py1 = gy * th // n, (gy + 1) * th // n
                part = tpl[py0:py1, px0:px1]
                if float(part.std()) < 14:      # 무늬 없는 조각은 아무 데나 잘 맞으므로 제외
                    continue
                x0, y0 = x + px0 - pad, y + py0 - pad
                x1, y1 = x + px1 + pad, y + py1 + pad
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                    continue
                sc, _ = self._match(frame[y0:y1, x0:x1], part)
                if sc >= self.partial_threshold:
                    good.append(sc)
        return float(np.mean(good)) if len(good) >= self.partial_min_parts else -1.0

    def _match(self, frame: np.ndarray, tpl: np.ndarray, x0=0, y0=0):
        th, tw = tpl.shape[:2]
        if frame.shape[0] < th or frame.shape[1] < tw:
            return -1.0, (0, 0)
        res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        return float(mx), (loc[0] + x0, loc[1] + y0)

    def detect(self, frame_bgr: np.ndarray, frame_gray: np.ndarray, game_height_px: float) -> Detection:
        tpl = self._template_for(game_height_px)
        th, tw = tpl.shape[:2]
        H, W = frame_bgr.shape[:2]

        score, xy = -1.0, (0, 0)
        if self._last_xy is not None:  # 직전 위치 주변 먼저 탐색 (빠름)
            lx, ly = self._last_xy
            pad_x, pad_y = int(tw * 1.6), int(th * 0.6)
            x0, y0 = max(0, lx - pad_x), max(0, ly - pad_y)
            x1, y1 = min(W, lx + tw + pad_x), min(H, ly + th + pad_y)
            score, xy = self._match(frame_bgr[y0:y1, x0:x1], tpl, x0, y0)
        if score < self.threshold:
            score, xy = self._coarse_full_search(frame_bgr, tpl)
        now = time.monotonic()
        partial = False
        if score >= self.threshold:
            self._anchor_xy, self._anchor_time = xy, now
        elif (self.partial_enabled and self._anchor_xy is not None
              and now - self._anchor_time <= self.partial_max_age):
            psc = self._partial_match(frame_bgr, tpl, self._anchor_xy)
            if psc > 0:
                partial, score, xy = True, psc, self._anchor_xy
                self._anchor_time = now
        if score < self.threshold and not partial:
            self._last_xy = None
            # 아이콘이 완전히 가려졌어도 그 자리 아래 타이머가 보이면 읽어서 넘긴다.
            # 같은 버프인지는 tracker 가 계산 중인 남은 시간과 비교해서 판단한다.
            if (self.timer_only_enabled and self._anchor_xy is not None
                    and now - self._anchor_time <= self.partial_max_age):
                ax, ay = self._anchor_xy
                word, value = self._read_timer(frame_gray, ax, ay, tw, th)
                if word is not None and value is not None:
                    self._anchor_time = now
                    return Detection(False, score, (ax, ay, tw, th), word, value, timer_only=True)
            return Detection(False, score)
        self._last_xy = xy
        x, y = xy
        det = Detection(True, score, (x, y, tw, th), partial=partial)
        det.word, det.value = self._read_timer(frame_gray, x, y, tw, th)
        return det

    def _read_timer(self, frame_gray: np.ndarray, x: int, y: int, tw: int, th: int):
        """아이콘 (x, y, tw, th) 바로 아래의 타이머를 읽는다. -> (Word | None, 초 | None)"""
        H, W = frame_gray.shape[:2]
        # 타이머 탐색 영역: 아이콘 바로 아래 (중첩 수 표시가 있으면 그 아래에 타이머가 옴)
        tc = self.timer_cfg
        side = float(tc.get("side", 0.35))
        rx0 = max(0, int(x - side * tw))
        rx1 = min(W, int(x + tw + side * tw))
        ry0 = max(0, int(y + float(tc.get("below_from", 0.95)) * th))
        ry1 = min(H, int(y + float(tc.get("below_to", 2.2)) * th))
        if ry1 - ry0 < 4 or rx1 - rx0 < 4:
            return None, None
        roi = frame_gray[ry0:ry1, rx0:rx1]
        words = segment_words(roi, unit=th, threshold=self.text_threshold)
        icon_cx = x + tw / 2 - rx0
        words = [w for w in words if abs(w.cx - icon_cx) <= 0.6 * tw]
        timer_words = [w for w in words if w.has_colon]
        if not timer_words and not tc.get("require_colon", True) and words:
            timer_words = [max(words, key=lambda w: w.y)]
        if not timer_words:
            return None, None
        word = min(timer_words, key=lambda w: abs(w.cx - icon_cx))
        self.lib.classify_word(word)
        if word.is_complete():
            return word, parse_seconds("".join(word.labels()), word.colon_index)
        now = time.monotonic()
        if now - self._last_unknown_save > 1.0:
            self._last_unknown_save = now
            for g in word.glyphs:
                if g.label is None:
                    self.lib.save_unknown(g.crop)
        return word, None
