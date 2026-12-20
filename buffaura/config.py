"""config.json 로드/저장."""
from __future__ import annotations

import copy
import json
import os
import sys
import threading

if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
DEBUG_DIR = os.path.join(BASE_DIR, "debug")

DEFAULT_COLORS = [
    {"above": 10, "color": "#4CFF5A", "bold": False, "blink": False},
    {"above": 5, "color": "#FFE04C", "bold": False, "blink": False},
    {"above": 3, "color": "#FF9A3C", "bold": True, "blink": False},
    {"above": 0, "color": "#FF3B3B", "bold": True, "blink": True},
]

DEFAULT_CONFIG = {
    "game_window_titles": ["Path of Exile 2"],
    "only_when_game_focused": True,
    "fps": 10,
    # 1080p 기준 좌표 (게임 창 클라이언트 영역 기준). 해상도가 다르면 높이 비율로 자동 환산
    "capture_region": {"x": 0, "y": 0, "w": 1250, "h": 135},
    "reference_height": 1080,
    "monitor_index": 1,
    "text_threshold": 150,
    "digit_min_score": 0.86,
    "display_rounding": "ceil",
    "decimals_below": 5.0,
    "hide_after": 0.35,
    "occlusion_hold": 1.0,
    "opacity": 1.0,
    "sound_enabled": True,
    "debug_logging": False,
    "auto_update_check": True,
    "last_update_check": 0,
    "colors": DEFAULT_COLORS,
    "missing_mode": "hide",
    "loading": {},
    "journal": {},
    "buffs": [],
}

DEFAULT_BUFF = {
    "id": "buff",
    "name": "버프",
    "enabled": True,
    "template": "",
    "display_icon": "",
    "ref_height": 1080,
    "match_threshold": 0.78,
    "partial_match": True,
    "timer_only_match": True,
    "partial_threshold": 0.86,
    "partial_grid": 4,
    "partial_min_parts": 4,
    "timer": {"require_colon": True, "below_from": 0.95, "below_to": 2.2, "side": 0.35},
    "overlay": {"x": 900, "y": 700, "size": 64, "layout": "side", "show_bar": True},
    "alert": {"before_seconds": 3.0, "on_expire": True, "sound_file": ""},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    def __init__(self, path: str = CONFIG_PATH):
        self.path = path
        self._lock = threading.RLock()
        self.data: dict = {}
        self.load()

    def load(self) -> None:
        raw = {}
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        with self._lock:
            self.data = _merge(DEFAULT_CONFIG, raw)
            from .loading import DEFAULT_LOADING
            self.data.pop("rage", None)
            self.data["loading"] = _merge(DEFAULT_LOADING, raw.get("loading", {}))
            from .journal import DEFAULT_JOURNAL
            self.data["journal"] = _merge(DEFAULT_JOURNAL, raw.get("journal", {}))
            self.data["buffs"] = [_merge(DEFAULT_BUFF, b) for b in raw.get("buffs", [])]

    def save(self) -> None:
        with self._lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)

    def __getitem__(self, k):
        with self._lock:
            return self.data[k]

    def __setitem__(self, k, v):
        with self._lock:
            self.data[k] = v

    def buffs(self) -> list[dict]:
        with self._lock:
            return copy.deepcopy(self.data["buffs"])

    def buff(self, buff_id: str) -> dict | None:
        with self._lock:
            for b in self.data["buffs"]:
                if b["id"] == buff_id:
                    return b
        return None

    def update_buff(self, buff_id: str, path: list[str], value) -> None:
        with self._lock:
            b = self.buff(buff_id)
            if b is None:
                return
            d = b
            for key in path[:-1]:
                d = d.setdefault(key, {})
            d[path[-1]] = value

    def add_buff(self, buff: dict) -> None:
        with self._lock:
            self.data["buffs"].append(_merge(DEFAULT_BUFF, buff))

    def remove_buff(self, buff_id: str) -> None:
        with self._lock:
            self.data["buffs"] = [b for b in self.data["buffs"] if b["id"] != buff_id]

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self.data)


def asset_path(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(ASSETS_DIR, rel)
