"""남은 시간 추정, 갱신 감지, 알림 이벤트, 카운트다운 기반 숫자 자동 학습."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Detection
from .glyphs import DigitLibrary, Word, format_display


# ---------------------------------------------------------------------------
# 자동 학습
# ---------------------------------------------------------------------------
@dataclass
class _State:
    sig: tuple
    first_seen: float
    last_seen: float
    word: Word
    clusters: list = field(default_factory=list)  # 글자별 미확인 클러스터 id (확인된 글자는 None)


class CountdownLearner:
    """타이머는 1초마다 1씩 줄어든다는 점을 이용해 모르는 숫자를 스스로 배운다.

    예) 0:18(인식) → 0:1?(7을 모름) → 0:16(인식) 이 1초 간격으로 이어지면 ?=7.
    앞뒤 두 기준값이 서로 맞아떨어질 때만 학습하므로 버프 갱신 등으로 잘못 배울 위험이 낮다.
    """

    def __init__(self, lib: DigitLibrary):
        self.lib = lib
        self.chain: list[_State] = []
        self._protos: list[np.ndarray] = []

    def reset(self) -> None:
        self.chain.clear()

    def _cluster(self, v: np.ndarray) -> int:
        for i, p in enumerate(self._protos):
            if float(np.dot(p, v)) >= 0.93:
                return i
        if len(self._protos) > 60:
            self._protos.clear()
            self.chain.clear()
        self._protos.append(v)
        return len(self._protos) - 1

    def observe(self, word: Word, now: float) -> list[str]:
        clusters = [None if g.label is not None else self._cluster(g.vec) for g in word.glyphs]
        sig = (tuple(g.label if g.label is not None else f"u{c}" for g, c in zip(word.glyphs, clusters)),
               word.colon_index)
        if self.chain and self.chain[-1].sig == sig:
            self.chain[-1].last_seen = now
            return []
        if self.chain:
            prev = self.chain[-1]
            if now - prev.first_seen > 1.5 or now - prev.last_seen > 0.6:
                self.chain.clear()
        self.chain.append(_State(sig, now, now, word, clusters))
        if len(self.chain) > 12:
            self.chain = self.chain[-12:]
        return self._try_learn()

    def _try_learn(self) -> list[str]:
        """체인 전체가 1초씩 줄어드는 카운트다운이 되도록 하는 해석을 찾는다.

        가능한 마지막 값(0~1199초)을 모두 대입해 보고, 인식된 숫자와 모순이 없으며
        미확인 글자 묶음이 각각 하나의 숫자로 일관되게 대응되는 해석만 남긴다.
        해석이 여러 개면 기존 샘플과의 유사도로 고르되, 차이가 작으면 학습하지 않는다.
        """
        for start in range(0, len(self.chain) - 2):
            states = self.chain[start:]
            flat = [c for st in states for c in st.clusters]
            if all(c is None for c in flat) or not any(c is None for c in flat):
                continue  # 미확인 글자가 없거나, 기준이 될 인식 글자가 없음
            cands = self._solve(states)
            if cands:
                return self._commit(states, cands)
        return []

    @staticmethod
    def _check(st: _State, value: int, mapping: dict[int, str]) -> bool:
        digits = format_display(value, st.sig[1], len(st.word.glyphs))
        if digits is None:
            return False
        for g, c, d in zip(st.word.glyphs, st.clusters, digits):
            if c is None:
                if g.label != d:
                    return False
            elif mapping.setdefault(c, d) != d:
                return False
        return True

    def _solve(self, states: list[_State]) -> list[dict[int, str]]:
        L = len(states)
        out = []
        for v_end in range(0, 1200):
            mapping: dict[int, str] = {}
            if not self._check(states[-1], v_end, mapping):
                continue
            if all(self._check(states[j], v_end + (L - 1 - j), mapping) for j in range(L - 1)) and mapping:
                out.append(mapping)
        return out

    def _commit(self, states: list[_State], cands: list[dict[int, str]]) -> list[str]:
        crops: dict[int, np.ndarray] = {}
        vecs: dict[int, tuple] = {}
        for st in states:
            for g, c in zip(st.word.glyphs, st.clusters):
                if c is not None and c not in crops:
                    crops[c] = g.crop
                    vecs[c] = (g.vec, g.aspect)

        def score(m: dict[int, str]) -> float | None:
            # 서로 다른 글자 묶음은 서로 다른 숫자여야 함
            if len(set(m.values())) != len(m):
                return None
            total = 0.0
            for c, d in m.items():
                sim = self.lib.similarity_to(vecs[c][0], vecs[c][1], d)
                if sim is None:
                    total += 0.5          # 아직 샘플이 없는 숫자
                elif sim < 0.7:
                    return None           # 이미 아는 숫자와 모양이 다르면 그 숫자일 수 없음
                else:
                    total += sim
            return total / len(m)

        ranked = sorted(((sc, i) for i, m in enumerate(cands) if (sc := score(m)) is not None), reverse=True)
        if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.12):
            return []
        best = cands[ranked[0][1]]
        learned = []
        for c, d in best.items():
            self.lib.add(d, crops[c], source="auto")
            learned.append(d)
        self.chain.clear()
        self._protos.clear()
        return learned


# ---------------------------------------------------------------------------
# 시간 추적
# ---------------------------------------------------------------------------
class BuffTracker:
    def __init__(self, spec: dict, settings: dict, learner: CountdownLearner | None):
        self.spec = spec
        self.id = spec["id"]
        self.learner = learner
        self.hide_after = float(settings.get("hide_after", 0.35))
        # 아이콘이 다른 UI(몬스터 이름창 등)에 가려져도 남은 시간이 충분하면 이 시간까지 계속 표시
        self.occlusion_hold = float(settings.get("occlusion_hold", 8.0))
        self.occluded = False
        self.base = 1.0 if settings.get("display_rounding", "ceil") == "floor" else 0.0
        self.alert_before = float(spec.get("alert", {}).get("before_seconds", 3.0))
        self.active = False
        self.last_seen = 0.0
        self.value: int | None = None
        self.change_time = 0.0
        self.synced = False
        self.anchor: tuple[float, float] | None = None   # (시각, 그 시점 남은 시간)
        self.cycle_max: float | None = None
        self.alert_fired = False
        self.refreshed_at = -10.0
        self.score = 0.0
        self.raw_text = ""

    def estimate(self, now: float) -> float | None:
        if self.anchor is None:
            return None
        t, est = self.anchor
        return max(0.0, est - (now - t))

    def _reset_cycle(self) -> None:
        self.value = None
        self.anchor = None
        self.cycle_max = None
        self.alert_fired = False
        self.synced = False
        if self.learner:
            self.learner.reset()

    def update(self, det: Detection, now: float) -> tuple[dict, list[tuple[str, str]]]:
        events: list[tuple[str, str]] = []
        self.score = det.score
        if not det.found and det.timer_only and self.active and det.value is not None:
            # 아이콘은 가려졌지만 그 자리 타이머가 지금 계산 중인 시간과 맞으면 같은 버프로 인정
            est = self.estimate(now)
            hi = det.value + self.base
            if est is not None and hi - 1.6 <= est <= hi + 0.6:
                det = Detection(True, det.score, det.rect, det.word, det.value, partial=True)
        if det.found:
            self.last_seen = now
            self.occluded = False
            if not self.active:
                self.active = True
                self._reset_cycle()
                events.append(("appear", self.id))
            self.raw_text = det.word.text() if det.word else ""

            if det.word is not None and self.learner is not None:
                for d in self.learner.observe(det.word, now):
                    events.append(("learned", d))

            v = det.value
            if v is not None:
                prev_est = self.estimate(now)
                if v != self.value:
                    synced = (self.value is not None and v == self.value - 1 and now - self.change_time < 1.6)
                    if prev_est is not None and v > prev_est + 1.5:
                        events.append(("refresh", self.id))
                        self.refreshed_at = now
                        self.alert_fired = False
                        self.cycle_max = None
                    self.value = v
                    self.change_time = now
                    self.synced = synced
                    self.cycle_max = max(self.cycle_max or 0.0, v + self.base)
                elapsed = now - self.change_time + (0.0 if self.synced else 0.5)
                hi = v + self.base
                est = min(hi, max(hi - 0.999, hi - elapsed))
                self.anchor = (now, est)
        else:
            lost_for = now - self.last_seen
            est_now = self.estimate(now) if self.active else None
            if (self.active and est_now is not None and est_now > 1.2
                    and self.estimate(self.last_seen) > 1.5 and lost_for <= self.occlusion_hold):
                # 끝날 때가 아닌데 아이콘이 안 보임 → 가려진 것으로 보고 남은 시간을 계속 계산
                self.occluded = lost_for > self.hide_after
            elif self.active and lost_for > self.hide_after:
                last_est = self.estimate(self.last_seen)
                self.active = False
                self._reset_cycle()
                events.append(("expire" if (last_est is None or last_est < 2.0) else "lost", self.id))

        est = self.estimate(now) if self.active else None
        if (self.active and est is not None and not self.alert_fired and self.alert_before > 0
                and est <= self.alert_before and (self.cycle_max or 0) > self.alert_before + 0.5):
            self.alert_fired = True
            events.append(("warn", self.id))

        state = {
            "id": self.id,
            "active": self.active,
            "remaining": est,
            "cycle_max": self.cycle_max,
            "refreshed_at": self.refreshed_at,
            "score": self.score,
            "raw": self.raw_text,
            "occluded": self.occluded,
            "now": now,
        }
        return state, events
