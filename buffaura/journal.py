"""탐험 룬 일지 분석.

일지는 화면 왼쪽에 고정. 줄마다 룬 칸이 일정 간격(1080p 기준 x=57부터 40.5px)으로 3~10개 놓인다.
- 칸 위쪽 바로 위에 노란 뾰족 장식 3개가 있으면 '적용될 룬'
- 룬 무늬는 일지에서 잘라 둔 샘플(assets/runes/<이름>/*.png)과 비교해 알아낸다
- 처음 보는 무늬는 자동으로 '룬_새NN' 으로 등록해서 중복 체크에 쓴다
"""
from __future__ import annotations

import glob
import hashlib
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import ASSETS_DIR
from .imgio import imread, imwrite

REF = 1080.0

DEFAULT_JOURNAL = {
    "enabled": True,
    # 1080p 기준, 게임 화면 왼쪽 위 기준 좌표
    "roi": [40, 90, 560, 760],
    "x0": 57,
    "pitch": 40.5,
    "cell_w": 33,
    "cell_h": 32,
    "max_cells": 10,
    "strip_x": [50, 545],
    "match_threshold": 0.6,
    "auto_learn": False,         # 처음 보는 장식 룬을 '룬_새NN'으로 자동 등록 (룬 33종이 다 있어 기본 꺼짐)
    "commit_window": 1.5,
    "tiers": {"풍요": "SS", "권능": "S", "죽음": "S", "유대": "S", "시간": "A", "서약": "A", "부활": "A",
              "영혼": "C"},
    "tier_colors": {"SS": "#FFD54A", "S": "#FF9E80", "A": "#80D8FF", "C": "#9AA0A6", "": "#C8C8C8"},
    "list_x": 600,
    "list_y": 100,
    "list_icon": 34,
    "list_visible": True,
    "undo_key": "F9",
    "reset_key": "F10",
    "reset_on_detonate": True,     # 탐험 기폭(남은 폭발물 0 + 설치 취소 화살표 꺼짐) 때 초기화
    "reset_on_loading": False,     # 로딩 화면마다 초기화 (은신처 다녀오면 지워지므로 기본 끔)
}


@dataclass
class Cell:
    x: int
    y: int
    w: int
    h: int
    highlighted: bool
    name: str = ""
    score: float = 0.0
    pending: bool = False      # 새로 바뀐 칸: 이번 프레임은 읽기 보류 (다음 프레임에 깨끗한 화면으로 읽음)


@dataclass
class Row:
    y0: int          # 클릭 영역 위
    y1: int          # 클릭 영역 아래
    x0: int
    x1: int
    cells: list[Cell] = field(default_factory=list)

    def runes(self) -> list[str]:
        return [c.name for c in self.cells if c.highlighted and c.name]


# ---------------------------------------------------------------------------
# 무늬 비교
# ---------------------------------------------------------------------------
def ink_map(big_bgr: np.ndarray, s: float = 1.0) -> np.ndarray:
    """칸(테두리 ±2px 포함) 이미지 → 양피지와 색이 다른 정도(0~120). 파란 테두리는 제외."""
    m = max(3, int(round(5 * s)))
    inner = big_bgr[m:-m, m:-m]
    if inner.size == 0:
        return np.zeros((4, 4), np.float32)
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = np.concatenate([lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3),
                           lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)])
    bg = np.median(band, axis=0)
    d = np.linalg.norm(lab - bg, axis=2)
    px = inner.astype(np.int16)
    b, g, r = px[..., 0], px[..., 1], px[..., 2]
    blue = (r < g - 10) & (b > r + 25)               # 파란 테두리 (보라 잉크는 R > G)
    d[blue] = 0
    if abs(s - 1.0) > 1e-3:                          # 다른 해상도는 1080p 크기로 맞춤
        d = cv2.resize(d, (int(round(d.shape[1] / s)), int(round(d.shape[0] / s))), interpolation=cv2.INTER_AREA)
    return np.clip(d, 0, 120).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """위치가 2~3px 어긋나도 되도록 한쪽 가장자리를 깎아 다른 쪽에서 찾는다."""
    t = a[3:-3, 3:-3]
    if t.shape[0] > b.shape[0] or t.shape[1] > b.shape[1] or t.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(cv2.matchTemplate(b, t, cv2.TM_CCOEFF_NORMED).max())


# v1.0.1에서 룬 이름을 게임 이름으로 정리함 (이전 버전 폴더 → 새 이름)
RUNE_RENAMES = {
    "무명01": "적응형", "무명02": "폭풍", "무명03": "맹독성", "무명04": "분광", "무명05": "달", "무명06": "대지",
    "무명07": "환영", "무명08": "천공", "무명09": "회오리바람", "무명10": "하늘", "무명11": "격노", "무명12": "화산",
    "무명13": "돌", "무명14": "해일", "무명15": "비전", "무명16": "번개", "무명17": "전기 처형", "무명18": "수호",
    "무명19": "보호", "무명20": "화염", "무명21": "냉기",
}
_AUTO_RE = re.compile(r"^룬_새\d+$")
# 잘못 배포된 샘플 (v1.0.4에 섞여 들어간, 화면 표시가 찍힌 자동 등록 그림) → 있으면 지운다
_BAD_SAMPLES = {"207c3babf724a8540d53a2ad34aa85293f4cc41a"}


# 마우스 올린 줄처럼 칸 모양이 조금 달라 점수가 기준(0.6)에 못 미쳐도, 한 룬만 뚜렷하게 닮았으면 그 룬으로 본다.
# 서로 다른 룬끼리는 가장 비슷한 쌍도 0.52 (보호·달)라, 0.42 이상이면서 2등과 0.15 이상 차이 나면 안전하다.
CLEAR_MIN, CLEAR_GAP = 0.42, 0.15


def _best_two(per: dict[str, float]) -> tuple[str, float, float]:
    if not per:
        return "", 0.0, 0.0
    ranked = sorted(per.items(), key=lambda kv: -kv[1])
    return ranked[0][0], ranked[0][1], (ranked[1][1] if len(ranked) > 1 else 0.0)


def _clear_winner(best: float, second: float) -> bool:
    return best >= CLEAR_MIN and best - second >= CLEAR_GAP


def _sha1(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def _merge_folder(src: str, dst: str) -> None:
    """src 폴더의 샘플을 dst로 옮긴다 (같은 파일은 버림)."""
    os.makedirs(dst, exist_ok=True)
    have = {_sha1(os.path.join(dst, f)) for f in os.listdir(dst) if f.lower().endswith(".png")}
    for f in os.listdir(src):
        sp = os.path.join(src, f)
        if not os.path.isfile(sp):
            continue
        if f.lower().endswith(".png") and _sha1(sp) in have:
            os.remove(sp)
            continue
        dp, n = os.path.join(dst, f), 1
        while os.path.exists(dp):
            base, ext = os.path.splitext(f)
            dp, n = os.path.join(dst, f"{base}_{n}{ext}"), n + 1
        shutil.move(sp, dp)
    try:
        os.rmdir(src)
    except OSError:
        pass


def migrate_rune_names(root: str, refs_dir: str | None = None) -> list[tuple[str, str]]:
    """이전 이름(무명NN)과 자동 등록 이름(룬_새NN) 폴더를 게임 룬 이름으로 바꾼다.
    자동 등록 룬은 assets/rune_refs/<이름>.png 와 무늬가 같을 때만 옮기고, 직접 바꾼 이름은 건드리지 않는다."""
    done: list[tuple[str, str]] = []
    if not os.path.isdir(root):
        return done
    try:
        for f in glob.glob(os.path.join(root, "*", "*.png")):
            if _sha1(f) in _BAD_SAMPLES:
                os.remove(f)
                d = os.path.dirname(f)
                if not os.listdir(d):
                    os.rmdir(d)
                done.append((os.path.basename(d), "삭제"))
        for old, new in RUNE_RENAMES.items():
            src = os.path.join(root, old)
            if os.path.isdir(src):
                _merge_folder(src, os.path.join(root, new))
                done.append((old, new))
        refs_dir = refs_dir or os.path.join(os.path.dirname(root), "rune_refs")
        refs = []
        for f in sorted(glob.glob(os.path.join(refs_dir, "*.png"))):
            img = imread(f)
            if img is not None:
                refs.append((os.path.splitext(os.path.basename(f))[0], ink_map(img)))
        if refs:
            for d in sorted(os.listdir(root)):
                src = os.path.join(root, d)
                if not (_AUTO_RE.match(d) and os.path.isdir(src)):
                    continue
                per: dict[str, float] = {}
                for f in glob.glob(os.path.join(src, "*.png")):
                    img = imread(f)
                    if img is None:
                        continue
                    m = ink_map(img)
                    if float(m.max()) < 30:                 # 무늬 없는 빈 칸 그림 → 버림
                        os.remove(f)
                        continue
                    for name, ref in refs:
                        sc = max(similarity(m, ref), similarity(ref, m))
                        per[name] = max(per.get(name, 0.0), sc)
                best_name, best, second = _best_two(per)
                if best >= 0.8 or _clear_winner(best, second):
                    _merge_folder(src, os.path.join(root, best_name))
                    done.append((d, best_name))
                elif not glob.glob(os.path.join(src, "*.png")):
                    shutil.rmtree(src, ignore_errors=True)
                    done.append((d, "삭제"))
    except Exception:
        logging.getLogger("buffaura").exception("룬 이름 정리 실패")
    if done:
        logging.getLogger("buffaura").info("룬 이름 정리: %s", ", ".join(f"{a}→{b}" for a, b in done))
    return done


class RuneLibrary:
    def __init__(self, root: str | None = None, threshold: float = 0.6, auto_learn: bool = False):
        self.root = root or os.path.join(ASSETS_DIR, "runes")
        self.threshold = threshold
        # 게임 룬 33종이 모두 들어 있으므로 기본은 새로 등록하지 않음 (잘못 잘린 칸이 '룬_새'로 쌓이는 것 방지)
        self.auto_learn = auto_learn
        self._lock = threading.Lock()
        self.samples: list[tuple[str, np.ndarray, str]] = []   # (이름, ink map, 파일)
        self.icons: dict[str, str] = {}                        # 이름 → 대표 이미지 파일
        self._cache: dict[bytes, tuple[str, float]] = {}
        migrate_rune_names(self.root)
        self.reload()

    def reload(self) -> None:
        samples, icons = [], {}
        for d in sorted(glob.glob(os.path.join(self.root, "*"))):
            if not os.path.isdir(d):
                continue
            name = os.path.basename(d)
            for f in sorted(glob.glob(os.path.join(d, "*.png"))):
                img = imread(f)
                if img is None:
                    continue
                samples.append((name, ink_map(img), f))
                icons.setdefault(name, f)
        with self._lock:
            self.samples, self.icons = samples, icons
            self._cache.clear()

    def _next_auto_name(self) -> str:
        n = 1
        names = {s[0] for s in self.samples}
        while f"룬_새{n:02d}" in names:
            n += 1
        return f"룬_새{n:02d}"

    def identify(self, big_bgr: np.ndarray, s: float = 1.0, learn: bool = True) -> tuple[str, float]:
        key = cv2.resize(big_bgr, (12, 12), interpolation=cv2.INTER_AREA).tobytes()
        with self._lock:
            hit = self._cache.get(key)
        if hit:
            return hit
        m = ink_map(big_bgr, s)
        with self._lock:
            best: dict[str, float] = {}
            for name, ref, _ in self.samples:
                sc = max(similarity(m, ref), similarity(ref, m))
                if sc > best.get(name, -1):
                    best[name] = sc
        name, score, second = _best_two(best)
        if score < self.threshold and _clear_winner(score, second):
            pass                                     # 기준엔 못 미치지만 한 룬만 뚜렷하게 닮음 → 그 룬
        elif score < self.threshold:
            if not (learn and self.auto_learn) or float(m.max()) < 30:     # 무늬가 거의 없으면 칸이 아님
                return "", score
            name = self._next_auto_name()
            folder = os.path.join(self.root, name)
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"auto_{int(time.time() * 1000)}.png")
            imwrite(path, big_bgr if abs(s - 1) < 1e-3 else cv2.resize(
                big_bgr, (int(round(big_bgr.shape[1] / s)), int(round(big_bgr.shape[0] / s))), interpolation=cv2.INTER_AREA))
            with self._lock:
                self.samples.append((name, ink_map(imread(path)), path))
                self.icons.setdefault(name, path)
            score = 1.0
        with self._lock:
            if len(self._cache) > 500:
                self._cache.clear()
            self._cache[key] = (name, score)
        return name, score


# ---------------------------------------------------------------------------
# 일지 화면 분석
# ---------------------------------------------------------------------------
def _lum(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _dark_line(L: np.ndarray, x: int, y0: int, y1: int) -> float:
    """세로 x 줄이 양옆보다 얼마나 어두운가 (칸 테두리면 크게 나옴)."""
    H, W = L.shape
    best = 0.0
    for c in (x - 2, x - 1, x, x + 1, x + 2):
        if c - 2 < 0 or c + 2 >= W:
            continue
        col = L[y0:y1, c].mean()
        side = (L[y0:y1, c - 2].mean() + L[y0:y1, c + 2].mean()) / 2
        best = max(best, side - col)
    return best


def _blue_line(img: np.ndarray, x: int, y0: int, y1: int) -> bool:
    """파란 테두리(현재 선택 중인 룬 칸)가 x 근처 세로로 이어지는지."""
    H, W = img.shape[:2]
    best = 0.0
    for c in range(max(0, x - 2), min(W, x + 3)):
        col = img[y0:y1, c].astype(np.int16)
        if col.size:
            best = max(best, float(((col[:, 0] - col[:, 2]) > 35).mean()))
    return best >= 0.6


def _yellow(img: np.ndarray) -> np.ndarray:
    p = img.astype(np.int16)
    b, g, r = p[..., 0], p[..., 1], p[..., 2]
    return (r > 185) & (g > 165) & (r - b > 40)


def _fingerprint(big_bgr: np.ndarray, s: float) -> np.ndarray | None:
    """칸 무늬 위쪽 절반의 잉크 지도 ('지문').

    - 배경색은 위쪽·좌우 가장자리에서만 추정 (아래쪽에 그린 중복·티어 표시의 영향 없음)
    - 파란 테두리는 뺌
    """
    m = max(3, int(round(5 * s)))
    inner = big_bgr[m:-m, m:-m]
    top = inner[: int(inner.shape[0] * 0.50)]
    if top.shape[0] < 6 or top.shape[1] < 8:
        return None
    lab = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = np.concatenate([lab[:2].reshape(-1, 3), lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)])
    d = np.linalg.norm(lab - np.median(band, axis=0), axis=2)
    p = top.astype(np.int16)
    d[(p[..., 2] < p[..., 1] - 10) & (p[..., 0] > p[..., 2] + 25)] = 0
    if abs(s - 1.0) > 1e-3:
        d = cv2.resize(d, (int(round(d.shape[1] / s)), int(round(d.shape[0] / s))), interpolation=cv2.INTER_AREA)
    return np.clip(d, 0, 120).astype(np.float32)


def _fp_sim(a, b) -> float:
    """같은 칸이면 1에 가깝고(2px 어긋나도 0.98), 다른 룬이면 0.6 이하."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    if a.max() < 25 and b.max() < 25:
        return 1.0                          # 둘 다 위쪽이 거의 비어 있음
    best = 0.0
    for x, y in ((a, b), (b, a)):
        t = x[2:-2, 3:-3]
        if t.size and t.std() > 1e-3 and y.std() > 1e-3:
            best = max(best, float(cv2.matchTemplate(y, t, cv2.TM_CCOEFF_NORMED).max()))
    return best


FP_SAME = 0.8
UPPER = 0.46            # 칸 테두리 확인은 칸 위쪽 46%만 (아래쪽은 중복·티어 표시가 그려지는 자리)
HL_CONFIRM = 2          # 노란 장식은 연속 2프레임 이상 보여야 확정 (순간적인 오인식 방지)


_SPIKE_T: dict[float, np.ndarray] = {}


def _spike_template(s: float) -> np.ndarray | None:
    """노란 장식(칸 위 왕관 모양 세 갈래) 견본. 여러 일지에서 실제 장식을 평균낸 것 (칸 너비 33px, 1080p 기준)."""
    key = round(s, 3)
    if key not in _SPIKE_T:
        img = imread(os.path.join(ASSETS_DIR, "expedition", "spike.png"))
        if img is None:
            return None
        t = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        if abs(s - 1.0) > 0.01:
            t = cv2.resize(t, (max(8, int(round(t.shape[1] * s))), max(3, int(round(t.shape[0] * s)))),
                           interpolation=cv2.INTER_AREA)
        _SPIKE_T[key] = t
    return _SPIKE_T[key]


SPIKE_MATCH = 0.68      # 실제 장식 0.76 이상, 장식 없는 칸·테두리 0.57 이하 (받은 일지 화면들 기준)


def _row_spikes(yel: np.ndarray, top: int, s: float, x0: float, pitch: float, cw: float, max_cells: int, W: int) -> list[bool]:
    """줄의 칸마다 노란 장식이 있는지. 칸 위쪽에서 장식 견본과 모양을 맞춰 본다.
    줄 위치가 몇 px 어긋나도 되도록 위아래로 넉넉히 찾고, 가로로 긴 테두리 선은 모양이 달라 걸리지 않는다."""
    T = _spike_template(s)
    out = []
    yf = yel.astype(np.float32)
    th, tw = (T.shape if T is not None else (0, 0))
    for k in range(max_cells):
        cx = int(round(x0 + k * pitch))
        if cx + int(cw) + 3 >= W:
            break
        hl = False
        if T is not None:
            y0, y1 = max(0, top - int(round(14 * s))), max(0, top + int(round(4 * s)))
            xa, xb = max(0, cx - int(round(2 * s))), min(W, cx + int(round(cw)) + int(round(2 * s)))
            reg = yf[y0:y1, xa:xb]
            if reg.shape[0] >= th and reg.shape[1] >= tw and reg.any():
                hl = float(cv2.matchTemplate(reg, T, cv2.TM_CCOEFF_NORMED).max()) >= SPIKE_MATCH
        out.append(hl)
    # 장식은 한 줄에 몇 칸뿐이다. 대부분 칸이 장식으로 읽히면 뭔가 잘못 읽은 것 → 이번 화면에서는 장식 없음으로 본다
    n = sum(out)
    if (len(out) >= 4 and n == len(out)) or (len(out) >= 5 and n >= 0.6 * len(out)):
        out = [False] * len(out)
    return out


def analyze(roi: np.ndarray, cfg: dict, s: float, lib: RuneLibrary | None, cache: dict | None = None,
            stats: dict | None = None) -> list[Row]:
    """roi: 게임 화면에서 cfg['roi'] 영역을 잘라낸 이미지 (s = 게임 높이 / 1080)."""
    rx0 = cfg["roi"][0] * s
    x0 = cfg["x0"] * s - rx0
    pitch = cfg["pitch"] * s
    cw, ch = cfg["cell_w"] * s, cfg["cell_h"] * s
    L = _lum(roi)
    H, W = L.shape

    # 1) 첫 칸 왼쪽 테두리(어두운 세로선)가 있는 줄 찾기
    xs = int(round(x0))
    if xs + 3 >= W:
        return []
    # 1px 테두리가 위치에 따라 x±1~2 사이를 오가므로, 여러 열 중 가장 뚜렷한 쪽을 쓴다
    score = np.zeros(H, np.float32)
    left_only = np.zeros(H, np.float32)
    for c in range(xs - 2, xs + 3):
        if c - 3 < 0 or c + 3 >= W:
            continue
        score = np.maximum(score, (L[:, c - 3] + L[:, c + 3]) / 2 - L[:, c])
        # 칸 아래쪽에 '중복' 표시가 찍혀 오른쪽이 어두워진 경우: 왼쪽(칸 사이 밝은 띠)과만 비교
        left_only = np.maximum(left_only, L[:, c - 3] - L[:, c])
    vdark = (score > 28) | (left_only > 45)
    # 칸 위쪽 가로 테두리: 테두리(어두움) 바로 아래가 밝은 양피지
    cx0, cx1 = xs + int(4 * s), xs + int(cw) - int(4 * s)
    hmean = L[:, cx0:cx1].mean(axis=1)
    rows_top: list[int] = []
    chi = int(round(ch))
    def is_top(yy: int) -> bool:
        # 위쪽 테두리 = 가는 어두운 가로줄이고, 바로 아래부터 밝은 양피지가 시작됨
        return (hmean[yy] <= hmean[yy - 1] and hmean[yy] <= hmean[yy + 1]
                and hmean[yy + 2] > 165 and hmean[yy + 2] - hmean[yy] > 40)

    y = 2
    while y < H - chi:
        if is_top(y):
            best = y
            # 칸 아래쪽 절반은 이 프로그램이 '중복'·티어 표시를 그리는 자리라(캡처에 찍히는 경우) 위쪽만 본다
            frac = vdark[best + 3:best + chi - 3].mean() if chi > 8 else 0
            if frac >= 0.75:
                rows_top.append(best)
                y = best + chi
                continue
        y += 1

    # 2) 마우스를 올린 줄은 테두리가 금색으로 바뀌어 위 방법으로는 안 잡힌다.
    #    줄 간격이 일정하므로 빈자리(첫 줄 자리, 두 줄 간격만큼 벌어진 곳)에 칸 테두리가 있으면 줄로 넣는다.
    def cells_at(top: int) -> int:
        yb0, yb1 = top + int(4 * s), top + int(ch * UPPER)
        if top < 0 or yb1 >= H:
            return 0
        n = 0
        for k in range(int(cfg["max_cells"])):
            cx = int(round(x0 + k * pitch))
            xr = cx + int(round(cw)) - 1
            if xr + 3 >= W:
                break
            if not ((_dark_line(L, cx, yb0, yb1) >= 30 or _blue_line(roi, cx + int(3 * s), yb0, yb1))
                    and (_dark_line(L, xr, yb0, yb1) >= 30 or _blue_line(roi, xr - int(3 * s), yb0, yb1))):
                break
            n += 1
        return n

    def find_near(pred: float) -> int | None:
        best, best_n = None, 0
        for dy in (0, 1, -1, 2, -2, 3, -3):
            t = int(round(pred)) + dy
            n = cells_at(t)
            if n > best_n:
                best, best_n = t, n
        return best if best_n >= 3 else None

    first = cfg.get("first_row_y", 155) * s - cfg["roi"][1] * s

    # 2-1) 마우스 올린 줄의 금색 테두리 때문에 줄 위치가 몇 px 어긋나게 잡히는 경우가 있다.
    #      줄은 첫 줄 위치에서 일정한 간격으로 놓이므로, 간격에 맞지 않는 줄은 간격 위치로 다시 맞춘다.
    tol = 1.5 * s
    if not rows_top:
        # 줄이 하나뿐인 일지에서 그 줄에 마우스를 올리면 금색 테두리 때문에 줄이 하나도 안 잡힌다 → 첫 줄 자리를 직접 확인
        t0 = find_near(first)
        if t0 is not None:
            rows_top = [t0]
    else:
        # 줄마다 앞 줄 기준으로 맞춘다. 줄 간격은 일지 안에서도 81px(보상 글 두 줄)·47px(한 줄)이 섞일 수 있다.
        # 첫 줄은 항상 일지의 같은 자리에서 시작한다.
        gaps = [b - a for a, b in zip(rows_top, rows_top[1:])]
        pitches = sorted({int(round(47 * s)), int(round(81 * s))}
                         | {g for g in gaps if g >= chi + 6 and sum(abs(g - h) <= 1 for h in gaps) >= 2})
        snapped: list[int] = []
        for t in rows_top:
            if not snapped:
                g = first if abs(t - first) <= 8 * s else None
            else:
                gap = t - snapped[-1]
                p = min(pitches, key=lambda q: abs(gap - q))
                g = snapped[-1] + p if abs(gap - p) <= 8 * s else None
            if g is not None and abs(t - g) > tol:
                t2 = find_near(g)
                t = t2 if t2 is not None else t
            if not snapped or t - snapped[-1] >= chi + 6:
                snapped.append(t)
        rows_top = snapped

    if rows_top:
        gaps = [b - a for a, b in zip(rows_top, rows_top[1:])]
        pitches = sorted({g for g in gaps if g >= chi + 6}) or [int(round(47 * s)), int(round(81 * s))]
        rp = min(pitches)
        filled = [rows_top[0]]
        for a, b in zip(rows_top, rows_top[1:]):
            g = b - a
            for p in pitches:
                if g >= 1.6 * rp and abs(g - 2 * p) <= 4 * s:
                    t = find_near(a + p)
                    if t is not None:
                        filled.append(t)
                        break
            filled.append(b)
        # 첫 줄(일지 맨 위 줄)에 마우스가 있는 경우
        if filled[0] - first >= chi + 6:
            for p in pitches:
                if abs(filled[0] - p - first) <= 4 * s:
                    t = find_near(first)
                    if t is not None:
                        filled.insert(0, t)
                    break
        rows_top = filled

    yel = _yellow(roi)
    rows: list[Row] = []
    for i, top in enumerate(rows_top):
        yb0, yb1 = top + int(4 * s), top + int(ch * UPPER)
        cells: list[Cell] = []
        row_hl = _row_spikes(yel, top, s, x0, pitch, cw, int(cfg["max_cells"]), W)
        for k in range(int(cfg["max_cells"])):
            cx = int(round(x0 + k * pitch))
            if cx + int(cw) + 3 >= W:
                break
            xr = cx + int(round(cw)) - 1
            left_ok = _dark_line(L, cx, yb0, yb1) >= 30 or _blue_line(roi, cx + int(3 * s), yb0, yb1)
            right_ok = _dark_line(L, xr, yb0, yb1) >= 30 or _blue_line(roi, xr - int(3 * s), yb0, yb1)
            if not (left_ok and right_ok):
                break                                  # 칸이 더 없음
            # 노란 장식: 칸 위 4~7px 띠에서 왼쪽/가운데/오른쪽 세 곳 모두 노란 점
            hl = row_hl[k] if k < len(row_hl) else False
            cell = Cell(cx, top, int(round(cw)), int(round(ch)), hl)
            # 칸은 화면 위치로 기억 (줄 인식이 흔들리거나 한 줄이 잠깐 빠져도 같은 칸을 찾음)
            key = (top, k)
            if cache is not None and key not in cache:
                for dy in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
                    if (top + dy, k) in cache:
                        key = (top + dy, k)
                        break
            m2 = int(round(2 * s))
            big = roi[max(0, top - m2):top + int(round(ch)) + m2 + 1, max(0, cx - m2):cx + int(round(cw)) + m2 + 1]
            if cache is None:
                if lib is not None:
                    cell.name, cell.score = lib.identify(big, s, learn=hl)
            else:
                fp = _fingerprint(big, s)
                ent = cache.get(key)
                if ent and ent.get("name") is not None and _fp_sim(fp, ent["fp"]) >= FP_SAME:
                    # 같은 내용(반짝임 정도의 변화 포함): 처음 읽은 결과 유지, 장식은 한 번 확인되면 유지
                    cell.name, cell.score = ent["name"], ent["score"]
                    n = ent.get("hl_n", 0) + 1 if hl else 0
                    ent["hl_n"] = n
                    cell.highlighted = ent["hl"] = ent["hl"] or n >= HL_CONFIRM
                elif (ent and ent.get("pend") is not None and lib is not None
                      and (_fp_sim(fp, ent["pend"]) >= FP_SAME or ent.get("pend_n", 0) >= 3)):
                    # 바뀐 걸 확인한 다음 프레임(이전 표시가 지워진 화면)에 읽음. 계속 흔들리면 3프레임 뒤 그냥 읽음
                    cell.name, cell.score = lib.identify(big, s, learn=hl)
                    n = ent.get("hl_n", 0) + 1 if hl else 0
                    cache[key] = {"fp": fp, "name": cell.name, "score": cell.score,
                                  "hl": bool(ent.get("hl")) or n >= HL_CONFIRM, "hl_n": n, "pend": None}
                    cell.highlighted = cache[key]["hl"]
                else:
                    if ent and ent.get("name") is not None and stats is not None:
                        stats["changed"] = stats.get("changed", 0) + 1
                        stats.setdefault("changed_rows", set()).add(top)
                    n = (ent.get("pend_n", 0) + 1) if ent and ent.get("pend") is not None else 0
                    was_pending = bool(ent and ent.get("pend") is not None)
                    hn = ((ent.get("hl_n", 0) if was_pending else 0) + 1) if hl else 0
                    cache[key] = {"fp": None, "name": None, "score": 0.0,
                                  "hl": (was_pending and bool(ent.get("hl"))) or hn >= HL_CONFIRM, "hl_n": hn,
                                  "pend": fp, "pend_n": n}
                    cell.pending = True
            cells.append(cell)
        if not cells:
            continue
        # 클릭 영역: 장식 포함 칸 위쪽 ~ 다음 줄 직전 (마지막 줄은 띠가 끝나는 곳까지)
        y_click0 = top - int(round(8 * s))
        if i + 1 < len(rows_top):
            y_click1 = rows_top[i + 1] - int(round(8 * s))
        else:
            probe_x = int(round(cfg["strip_x"][1] * s - rx0 - 60 * s))
            yy = top + int(ch)
            while yy < H - 2 and not (L[yy, probe_x] < 95 and L[yy + 1, probe_x] < 95):
                yy += 1
            y_click1 = yy
        rows.append(Row(y_click0, y_click1, int(round(cfg["strip_x"][0] * s - rx0)),
                        int(round(cfg["strip_x"][1] * s - rx0)), cells))
    return rows


def roi_rect(cfg: dict, game_rect: tuple[int, int, int, int]) -> tuple[int, int, int, int, float]:
    gx, gy, gw, gh = game_rect
    s = gh / REF
    x0, y0, x1, y1 = cfg["roi"]
    return gx + int(x0 * s), gy + int(y0 * s), int((x1 - x0) * s), int((y1 - y0) * s), s


# ---------------------------------------------------------------------------
# 선택 기록
# ---------------------------------------------------------------------------
def sig_match(a, b) -> bool:
    """두 유적 창 지문이 같은 창인지. 줄 수·칸 수·노란 장식 위치·룬 이름이 모두 같아야 한다.
    단, 한쪽에서 못 읽은 칸(이름 없음)은 비교에서 뺀다."""
    if a is None or b is None or len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        for (na, ha), (nb, hb) in zip(ra, rb):
            if bool(ha) != bool(hb) or (na and nb and na != nb):
                return False
    return True


class SelectionTracker:
    """일지가 열린 상태에서 줄을 클릭하고 곧 일지가 닫히면, 그 줄의 장식 룬을 '선택함'으로 기록.

    같은 유적 창(모든 줄의 룬 무늬와 노란 장식 위치까지 동일)에서 다시 고르면
    이전 선택을 지우고 새 선택으로 바꾼다 (마음을 바꾼 경우).
    """

    def __init__(self, commit_window: float = 1.5):
        self.commit_window = commit_window
        self.entries: list[list[str]] = []      # 선택 1번 = 장식 룬 목록 1개
        self.sigs: list = []                    # 각 선택이 나온 유적 창의 지문 (없으면 None)
        self.pending: tuple | None = None       # (클릭 시각, 장식 룬, 창 지문)
        self.last_replaced: list[str] | None = None
        self._closed_frames = 0
        self.open = False

    def chosen(self, exclude_sig=None) -> list[str]:
        """선택한 룬 목록. exclude_sig: 이 유적 창에서 고른 것은 빼고 (같은 창을 다시 열었을 때 중복 표시 방지)"""
        out: list[str] = []
        for e, sg in zip(self.entries, self.sigs):
            if exclude_sig is not None and sig_match(sg, exclude_sig):
                continue
            for r in e:
                if r not in out:
                    out.append(r)
        return out

    def on_click(self, t: float, sx: int, sy: int, rows_screen: list[tuple[int, int, int, int, list[str]]],
                 sig=None) -> bool:
        if not self.open:
            return False
        for x0, y0, x1, y1, runes in rows_screen:
            if x0 <= sx <= x1 and y0 <= sy < y1:
                self.pending = (t, runes, sig)
                return True
        return False

    def _commit(self, runes: list[str], sig) -> list[str] | None:
        if not runes:
            return None
        self.last_replaced = None
        idx = [i for i, sg in enumerate(self.sigs) if sig_match(sg, sig)]
        if idx:
            i = idx[-1]                                             # 같은 창에서 고른 가장 최근 선택
            self.last_replaced = self.entries.pop(i)
            self.sigs.pop(i)
        self.entries.append(list(runes))
        self.sigs.append(sig)
        return list(runes)

    def on_frame(self, now: float, is_open: bool, switched: bool = False) -> list[str] | None:
        """프레임마다 호출. 선택이 확정되면 그 룬 목록을 반환.

        switched: 일지가 닫히지 않고 바로 다른 일지로 바뀐 경우 (선택 직후 다음 룬을 바로 연 경우)
        """
        if is_open:
            self._closed_frames = 0
            self.open = True
        else:
            self._closed_frames += 1
            if self._closed_frames >= 2:
                self.open = False
        if self.pending is None:
            return None
        t, runes, sig = self.pending
        if switched and now - t <= self.commit_window + 0.3:
            self.pending = None
            return self._commit(runes, sig)
        if not self.open:
            self.pending = None
            if now - t <= self.commit_window + 0.3:
                return self._commit(runes, sig)
            return None
        if now - t > self.commit_window:
            self.pending = None                  # 클릭했지만 일지가 안 닫힘 → 선택 아님
        return None

    def undo(self) -> list[str] | None:
        if not self.entries:
            return None
        self.sigs.pop()
        return self.entries.pop()

    def reset(self) -> None:
        self.entries.clear()
        self.sigs.clear()
        self.pending = None
