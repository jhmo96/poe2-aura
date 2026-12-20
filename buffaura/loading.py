"""로딩 화면 감지.

로딩 화면 하단의 지역 이름 배너 양쪽 장식을 템플릿으로 찾는다.
배경 그림과 가운데 지역 이름은 매번 바뀌지만 양쪽 장식은 항상 같다.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .config import ASSETS_DIR
from .imgio import imread

DEFAULT_LOADING = {
    "enabled": False,
    "text": "격노 주얼 스왑",
    "text_color": "#F6E7C1",
    "border_color": "#C9A25A",
    "background_alpha": 150,
    "font_px": 64,
    "centered": True,      # 화면 중앙 고정. 편집 모드에서 옮기면 false 가 되고 x, y 사용
    "x": 760,
    "y": 480,
    "match_threshold": 0.7,
    "hide_after": 0.6,
    # 1080p 기준 탐색 범위: 화면 가로 중앙에서 ±560px, 아래 끝에서 255~130px 위
    "half_width": 560,
    "from_bottom": 255,
    "height": 125,
}

REF_HEIGHT = 1080.0


def region(cfg: dict, game_rect: tuple[int, int, int, int]):
    gx, gy, gw, gh = game_rect
    s = gh / REF_HEIGHT
    hw = int(round(cfg["half_width"] * s))
    left = gx + gw // 2 - hw
    top = gy + gh - int(round(cfg["from_bottom"] * s))
    return max(gx, left), top, min(2 * hw, gw), max(8, int(round(cfg["height"] * s)))


class LoadingDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        folder = os.path.join(ASSETS_DIR, "loading")
        self.base = [imread(os.path.join(folder, n)) for n in ("left.png", "right.png")]
        if any(t is None for t in self.base):
            raise FileNotFoundError("assets/loading 의 로딩 화면 템플릿을 열 수 없음")
        self._scale = None
        self._tpls = self.base
        self.last_scores = (0.0, 0.0)

    DOWN = 0.25    # 장식이 커서 1/4로 줄여 비교해도 충분 (계산량 약 1/16)

    def detect(self, strip_bgr: np.ndarray, game_height: float) -> bool:
        s = game_height / REF_HEIGHT
        k = self.DOWN
        if self._scale is None or abs(s - self._scale) > 1e-3:
            self._tpls = [cv2.resize(t, None, fx=s * k, fy=s * k, interpolation=cv2.INTER_AREA) for t in self.base]
            self._scale = s
        strip_bgr = cv2.resize(strip_bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        H, W = strip_bgr.shape[:2]
        found = []
        for t in self._tpls:
            if t.shape[0] > H or t.shape[1] > W:
                return False
            res = cv2.matchTemplate(strip_bgr, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            found.append((float(mx), loc[0] + t.shape[1] / 2))
        self.last_scores = (found[0][0], found[1][0])
        thr = float(self.cfg.get("match_threshold", 0.7))
        if found[0][0] < thr or found[1][0] < thr:
            return False
        # 양쪽 장식은 화면 가운데를 기준으로 좌우 대칭 위치에 있어야 함
        center = (found[0][1] + found[1][1]) / 2
        return found[0][1] < found[1][1] and abs(center - W / 2) <= 0.05 * W


class LoadingState:
    """켜질 때는 즉시, 꺼질 때는 hide_after 초 동안 안 보인 뒤."""

    def __init__(self):
        self.on = False
        self._last_seen = -1e9

    def update(self, detected: bool, now: float, hide_after: float) -> bool:
        if detected:
            self._last_seen = now
            self.on = True
        elif now - self._last_seen > hide_after:
            self.on = False
        return self.on
