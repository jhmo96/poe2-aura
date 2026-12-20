"""우하단 탐험 위젯(남은 폭발물 수 + 설치 취소 화살표 + 기폭 장치) 상태 판별.

- 위젯 있음: 기폭 장치 아이콘으로 확인
- 화살표 켜짐: 파란 바탕 (꺼지면 어두운 회색)
- 남은 수 0: 숫자 칸이 '0'

'기폭함' = 위젯 있음 + 화살표 꺼짐 + 남은 수 0.
(화살표는 아직 아무것도 설치하지 않았을 때도 꺼지므로, 남은 수 0 조건이 꼭 필요)
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .config import ASSETS_DIR
from .imgio import imread

REF = 1080.0
# 1080p 기준, 화면 가로 가운데 / 아래 끝에서 잰 탐색 범위
REGION = {"x_from_center": 280, "w": 140, "y_from_bottom": 175, "h": 150}
# 기폭 장치 아이콘 왼쪽 위 기준 상대 위치 (1080p)
ARROW = (48, -44, 28, 26)      # x, y, w, h
COUNTER = (0, -46, 42, 30)


def region(game_rect):
    gx, gy, gw, gh = game_rect
    s = gh / REF
    return (gx + gw // 2 + int(REGION["x_from_center"] * s), gy + gh - int(REGION["y_from_bottom"] * s),
            int(REGION["w"] * s), int(REGION["h"] * s))


class ExpeditionWidget:
    def __init__(self):
        folder = os.path.join(ASSETS_DIR, "expedition")
        self.base_det = imread(os.path.join(folder, "detonator.png"))
        self.base_zero = imread(os.path.join(folder, "counter_zero.png"))
        if self.base_det is None or self.base_zero is None:
            raise FileNotFoundError("assets/expedition 템플릿을 열 수 없음")
        self._s = None

    def _scale(self, s: float) -> None:
        if self._s is None or abs(s - self._s) > 1e-3:
            f = (lambda t: t) if abs(s - 1) < 1e-3 else (
                lambda t: cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
            self.det, self.zero, self._s = f(self.base_det), f(self.base_zero), s

    def read(self, img: np.ndarray, game_height: float) -> dict:
        """-> {"present", "arrow_on", "zero"}"""
        s = game_height / REF
        self._scale(s)
        out = {"present": False, "arrow_on": False, "zero": False}
        if img.shape[0] < self.det.shape[0] or img.shape[1] < self.det.shape[1]:
            return out
        _, mx, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(img, self.det, cv2.TM_CCOEFF_NORMED))
        if mx < 0.75:
            return out
        out["present"] = True

        def sub(rel):
            x, y, w, h = (int(round(v * s)) for v in rel)
            return img[max(0, dy + y):max(0, dy + y + h), max(0, dx + x):max(0, dx + x + w)]

        a = sub(ARROW).astype(np.int16)
        if a.size:
            b, r = a[..., 0], a[..., 2]
            out["arrow_on"] = float((b - r).mean()) > 20 and float(a.mean()) > 60
        c = sub(COUNTER)
        if c.shape[0] >= self.zero.shape[0] and c.shape[1] >= self.zero.shape[1]:
            out["zero"] = cv2.minMaxLoc(cv2.matchTemplate(c, self.zero, cv2.TM_CCOEFF_NORMED))[1] >= 0.88
        return out


class DetonationWatch:
    """설치 중(위젯 있음, 기폭 전)을 본 뒤에 '기폭함' 상태로 바뀌면 한 번 알려준다."""

    def __init__(self, frames: int = 3):
        self.frames = frames
        self.armed = False          # 기폭 전 상태를 봤는가
        self._det_count = 0

    def update(self, st: dict) -> bool:
        if not st["present"]:
            self._det_count = 0
            return False
        detonated = (not st["arrow_on"]) and st["zero"]
        if not detonated:
            self.armed = True
            self._det_count = 0
            return False
        self._det_count += 1
        if self.armed and self._det_count >= self.frames:
            self.armed = False
            return True
        return False
