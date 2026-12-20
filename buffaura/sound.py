"""알림음. Windows 기본 winsound 사용 (별도 설치 불필요)."""
from __future__ import annotations

import os
import sys
import threading

PATTERNS = {
    "warn": [(880, 90), (880, 90)],
    "expire": [(660, 160), (440, 220)],
    "refresh": [(1200, 50)],
}


def play(kind: str, wav_path: str = "") -> None:
    def _run():
        try:
            if sys.platform == "win32":
                import winsound

                if wav_path and os.path.exists(wav_path):
                    winsound.PlaySound(wav_path, winsound.SND_FILENAME)
                    return
                for freq, dur in PATTERNS.get(kind, [(800, 100)]):
                    winsound.Beep(freq, dur)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_run, daemon=True).start()
