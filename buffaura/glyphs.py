"""버프 타이머 숫자(0:18 등) 분할 및 숫자 인식.

OCR 대신 게임 화면에서 잘라낸 숫자 이미지(샘플)와 비교하는 최근접 이웃 방식이다.
샘플은 assets/digits/<숫자>/*.png 에 저장되며, 플레이 중 자동 학습으로 늘어난다.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import dataclass, field

import cv2

from .imgio import imread, imwrite
import numpy as np

NORM_W, NORM_H = 8, 12


def glyph_features(gray_crop: np.ndarray) -> tuple[np.ndarray, float]:
    """글자 조각 -> (정규화 벡터, 가로세로비).

    조각 안에서 밝기 중간값으로 다시 이진화해 글자 경계를 잡으므로
    캡처 임계값이나 해상도가 달라도 같은 글자는 비슷한 벡터가 된다.
    """
    c = gray_crop
    lo, hi = int(c.min()), int(c.max())
    if hi - lo < 20:
        sub = c
    else:
        m = (c >= (lo + hi) / 2).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            sub = c
        else:
            areas = st[1:, cv2.CC_STAT_AREA]
            big = areas.max()
            keep = []
            W = c.shape[1]
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a < 0.15 * big:
                    continue
                if (x == 0 or x + w >= W) and w <= 2 and a < big:
                    continue
                keep.append((x, y, x + w, y + h))
            x0 = min(k[0] for k in keep); y0 = min(k[1] for k in keep)
            x1 = max(k[2] for k in keep); y1 = max(k[3] for k in keep)
            sub = c[y0:y1, x0:x1]
    g = cv2.resize(sub, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA)
    v = g.astype(np.float32).ravel()
    v -= v.mean()
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-6 else v), sub.shape[1] / max(1, sub.shape[0])


def glyph_vector(gray_crop: np.ndarray) -> np.ndarray:
    return glyph_features(gray_crop)[0]


@dataclass
class Glyph:
    x: int
    y: int
    w: int
    h: int
    crop: np.ndarray          # 회색조 원본 조각 (여백 포함)
    vec: np.ndarray = field(repr=False)
    aspect: float = 0.5
    label: str | None = None  # '0'~'9' 또는 None(미확인)
    score: float = 0.0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2


@dataclass
class Word:
    glyphs: list[Glyph]
    colon_index: int | None   # 콜론이 몇 번째 숫자 앞에 있는지 (0:18 이면 1)
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def has_colon(self) -> bool:
        return self.colon_index is not None

    def labels(self) -> list[str | None]:
        return [g.label for g in self.glyphs]

    def is_complete(self) -> bool:
        return all(g.label is not None for g in self.glyphs)

    def text(self) -> str:
        s = "".join(g.label if g.label is not None else "?" for g in self.glyphs)
        if self.colon_index is not None:
            s = s[: self.colon_index] + ":" + s[self.colon_index:]
        return s


def parse_seconds(digits: str, colon_index: int | None) -> int | None:
    """'018' + colon 1 -> 18초, '105' + colon 1 -> 65초."""
    if not digits or not digits.isdigit():
        return None
    if colon_index is None:
        return int(digits)
    mm, ss = digits[:colon_index], digits[colon_index:]
    if len(ss) != 2 or not mm:
        return None
    s = int(ss)
    if s >= 60:
        return None
    return int(mm) * 60 + s


def format_display(seconds: int, colon_index: int | None, n_digits: int) -> str | None:
    """초 값을 화면에 표시되는 숫자열(콜론 제외)로 되돌린다. 자릿수가 다르면 None."""
    if colon_index is None:
        s = str(seconds)
    else:
        s = f"{seconds // 60}{seconds % 60:02d}"
        if len(s) - 2 != colon_index:
            return None
    return s if len(s) == n_digits else None


def segment_words(roi_gray: np.ndarray, unit: float, threshold: int = 140) -> list[Word]:
    """ROI 안의 흰 글자들을 단어(숫자 묶음) 단위로 분할한다.

    unit: 아이콘 템플릿 높이(px). 글자 크기 판정 기준으로 쓴다.
    """
    binary = (roi_gray >= threshold).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    H, W = roi_gray.shape[:2]

    dh_min, dh_max = 0.17 * unit, 0.42 * unit
    dot_max = max(2.0, 0.11 * unit)

    digits: list[tuple[int, int, int, int]] = []
    dots: list[tuple[float, float]] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if dh_min <= h <= dh_max and w <= 1.2 * h and area >= 0.06 * h * h:
            digits.append((x, y, w, h))
        elif h <= dot_max and w <= dot_max and area >= 1:
            dots.append((x + w / 2, y + h / 2))

    # 세로 중심이 비슷한 숫자끼리 줄로 묶음
    digits.sort(key=lambda b: (b[1] + b[3] / 2))
    lines: list[list[tuple[int, int, int, int]]] = []
    tol = 0.12 * unit
    for b in digits:
        cy = b[1] + b[3] / 2
        for line in lines:
            lcy = np.mean([d[1] + d[3] / 2 for d in line])
            if abs(cy - lcy) <= tol:
                line.append(b)
                break
        else:
            lines.append([b])

    words: list[Word] = []
    gap_max = 0.30 * unit
    for line in lines:
        line.sort(key=lambda b: b[0])
        groups: list[list[tuple[int, int, int, int]]] = [[line[0]]]
        for b in line[1:]:
            prev = groups[-1][-1]
            if b[0] - (prev[0] + prev[2]) <= gap_max:
                groups[-1].append(b)
            else:
                groups.append([b])
        for grp in groups:
            gx0 = min(b[0] for b in grp)
            gy0 = min(b[1] for b in grp)
            gx1 = max(b[0] + b[2] for b in grp)
            gy1 = max(b[1] + b[3] for b in grp)
            gh = gy1 - gy0

            # 콜론: 글자 높이 범위 안에 위/아래로 놓인 작은 점 2개
            colon_index = None
            cands = [d for d in dots if gx0 - 0.15 * unit <= d[0] <= gx1 + 0.15 * unit and gy0 - 1 <= d[1] <= gy1 + 1]
            for a in cands:
                for b in cands:
                    if b is a or b[1] <= a[1]:
                        continue
                    if abs(a[0] - b[0]) <= max(1.5, 0.06 * unit) and (b[1] - a[1]) >= 0.3 * gh:
                        cx = (a[0] + b[0]) / 2
                        idx = sum(1 for g in grp if g[0] + g[2] / 2 < cx)
                        if 0 < idx < len(grp):
                            colon_index = idx
                if colon_index is not None:
                    break

            glyphs = []
            for (x, y, w, h) in grp:
                py = max(1, round(0.15 * h))
                x0, y0 = max(0, x - 1), max(0, y - py)
                x1, y1 = min(W, x + w + 1), min(H, y + h + py)
                crop = roi_gray[y0:y1, x0:x1].copy()
                vec, aspect = glyph_features(crop)
                glyphs.append(Glyph(x, y, w, h, crop, vec, aspect))
            words.append(Word(glyphs, colon_index, gx0, gy0, gx1 - gx0, gh))
    return words


class DigitLibrary:
    """숫자 샘플 저장소. 스레드 안전."""

    MAX_AUTO_PER_DIGIT = 25
    MAX_UNKNOWN_FILES = 150

    def __init__(self, root: str, min_score: float = 0.86, min_margin: float = 0.02):
        self.root = root
        self.min_score = min_score
        self.min_margin = min_margin
        self._lock = threading.Lock()
        self._labels: list[str] = []
        self._vecs = np.zeros((0, NORM_W * NORM_H), np.float32)
        self._aspects = np.zeros((0,), np.float32)
        self._unknown_vecs: list[np.ndarray] = []
        self.reload()

    # ---------- 로드/저장 ----------
    def reload(self) -> None:
        labels, vecs, aspects = [], [], []
        for d in "0123456789":
            for path in sorted(glob.glob(os.path.join(self.root, d, "*.png"))):
                img = imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None or img.size == 0:
                    continue
                v, a = glyph_features(img)
                labels.append(d)
                vecs.append(v)
                aspects.append(a)
        unknown = []
        for path in glob.glob(os.path.join(self.root, "_unknown", "*.png")):
            img = imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size:
                unknown.append(glyph_vector(img))
        with self._lock:
            self._labels = labels
            self._vecs = np.array(vecs, np.float32).reshape(-1, NORM_W * NORM_H)
            self._aspects = np.array(aspects, np.float32)
            self._unknown_vecs = unknown

    def known_digits(self) -> list[str]:
        with self._lock:
            return sorted(set(self._labels))

    def count(self) -> dict[str, int]:
        with self._lock:
            out = {d: 0 for d in "0123456789"}
            for l in self._labels:
                out[l] += 1
            return out

    def add(self, label: str, crop: np.ndarray, source: str = "auto") -> None:
        if label not in "0123456789" or len(label) != 1:
            return
        folder = os.path.join(self.root, label)
        os.makedirs(folder, exist_ok=True)
        if source == "auto":
            existing = sorted(glob.glob(os.path.join(folder, "auto_*.png")))
            for old in existing[: max(0, len(existing) - self.MAX_AUTO_PER_DIGIT + 1)]:
                try:
                    os.remove(old)
                except OSError:
                    pass
        name = f"{source}_{int(time.time() * 1000)}_{np.random.randint(1000):03d}.png"
        imwrite(os.path.join(folder, name), crop)
        v, a = glyph_features(crop)
        with self._lock:
            self._labels.append(label)
            self._vecs = np.vstack([self._vecs, v[None, :]])
            self._aspects = np.append(self._aspects, np.float32(a))

    def save_unknown(self, crop: np.ndarray) -> None:
        """수동 라벨링용으로 미확인 글자를 저장 (비슷한 것이 이미 있으면 생략)."""
        v = glyph_vector(crop)
        with self._lock:
            for u in self._unknown_vecs:
                if float(np.dot(u, v)) > 0.95:
                    return
            if len(self._unknown_vecs) >= self.MAX_UNKNOWN_FILES:
                return
            self._unknown_vecs.append(v)
        folder = os.path.join(self.root, "_unknown")
        os.makedirs(folder, exist_ok=True)
        imwrite(os.path.join(folder, f"u_{int(time.time() * 1000)}_{np.random.randint(1000):03d}.png"), crop)

    # ---------- 분류 ----------
    def classify(self, g: Glyph) -> tuple[str | None, float]:
        with self._lock:
            if len(self._labels) == 0:
                return None, 0.0
            sims = self._vecs @ g.vec
            ok = np.abs(self._aspects - g.aspect) <= 0.25
            sims = np.where(ok, sims, -1.0)
            best: dict[str, float] = {}
            for l, s in zip(self._labels, sims):
                if s > best.get(l, -2.0):
                    best[l] = float(s)
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        top_l, top_s = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if top_s >= self.min_score and (top_s - second) >= self.min_margin:
            return top_l, top_s
        return None, top_s

    def similarity_to(self, vec: np.ndarray, aspect: float, label: str) -> float | None:
        """특정 숫자 샘플들과의 최고 유사도. 샘플이 없으면 None."""
        with self._lock:
            idx = [i for i, l in enumerate(self._labels) if l == label]
            if not idx:
                return None
            sims = self._vecs[idx] @ vec
            pen = np.where(np.abs(self._aspects[idx] - aspect) <= 0.25, 0.0, 0.3)
            return float(np.max(sims - pen))

    def classify_word(self, word: Word) -> None:
        for g in word.glyphs:
            g.label, g.score = self.classify(g)
