"""마우스 왼쪽 클릭과 단축키를 '읽기만' 하는 감시 스레드.

GetAsyncKeyState 로 버튼 상태를 100Hz로 확인한다. 게임에 입력을 보내거나 가로채지 않는다.
"""
from __future__ import annotations

import queue
import threading
import time

from . import winutil

VK = {"LBUTTON": 0x01, **{f"F{i}": 0x6F + i for i in range(1, 13)}}


class InputPoller(threading.Thread):
    def __init__(self, hotkeys: dict[str, str]):
        super().__init__(daemon=True)
        self.events: queue.Queue = queue.Queue()
        self.hotkeys = {name: VK.get(key.upper(), 0) for name, key in hotkeys.items()}
        self._running = True
        self._prev: dict[int, bool] = {}

    def stop(self) -> None:
        self._running = False

    def _pressed(self, vk: int) -> bool:
        now = winutil.key_down(vk)
        was = self._prev.get(vk, False)
        self._prev[vk] = now
        return now and not was

    def run(self) -> None:
        if not winutil.IS_WIN:
            return
        while self._running:
            if self._pressed(VK["LBUTTON"]):
                x, y = winutil.cursor_pos()
                self.events.put(("click", time.monotonic(), x, y))
            for name, vk in self.hotkeys.items():
                if vk and self._pressed(vk):
                    self.events.put(("hotkey", time.monotonic(), name))
            time.sleep(0.01)
