"""Windows 창 정보 (ctypes만 사용, 게임 프로세스에는 접근하지 않음)."""
from __future__ import annotations

import sys

IS_WIN = sys.platform == "win32"

if IS_WIN:
    import ctypes
    import ctypes.wintypes as wt

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    _EnumProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    # 64비트에서 핸들 값이 잘리지 않도록 인자/반환 타입 명시
    user32.EnumWindows.argtypes = [_EnumProc, wt.LPARAM]
    user32.EnumWindows.restype = wt.BOOL
    user32.IsWindowVisible.argtypes = [wt.HWND]
    user32.IsWindowVisible.restype = wt.BOOL
    user32.IsIconic.argtypes = [wt.HWND]
    user32.IsIconic.restype = wt.BOOL
    user32.GetWindowTextLengthW.argtypes = [wt.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.GetClientRect.restype = wt.BOOL
    user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    user32.ClientToScreen.restype = wt.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wt.HWND

    def _title(hwnd) -> str:
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value

    def find_window(titles: list[str]):
        """제목이 정확히 일치하는 창을 우선, 없으면 제목을 포함하는 창."""
        exact, partial = [], []

        def cb(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            t = _title(hwnd)
            if not t:
                return True
            for want in titles:
                if t == want:
                    exact.append(hwnd)
                elif want.lower() in t.lower() and "buff" not in t.lower():
                    partial.append(hwnd)
            return True

        proc = _EnumProc(cb)          # 호출 동안 콜백 객체가 살아 있도록 변수에 보관
        user32.EnumWindows(proc, 0)
        if exact:
            return exact[0]
        return partial[0] if partial else None

    def client_rect(hwnd):
        """화면 좌표 기준 클라이언트 영역 (x, y, w, h). 최소화 상태면 None."""
        if not hwnd or user32.IsIconic(hwnd):
            return None
        r = wt.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(r)):
            return None
        pt = wt.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        w, h = r.right - r.left, r.bottom - r.top
        if w <= 0 or h <= 0:
            return None
        return pt.x, pt.y, w, h

    def foreground_window():
        return user32.GetForegroundWindow()

    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
    user32.GetCursorPos.restype = wt.BOOL

    def key_down(vk: int) -> bool:
        """키/마우스 버튼이 눌려 있는지 읽기만 한다 (입력을 보내지 않음)."""
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    def cursor_pos():
        pt = wt.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

else:  # 개발/테스트용 (Windows가 아니면 게임 창 탐색 없이 모니터 전체 기준)

    def find_window(titles):
        return None

    def client_rect(hwnd):
        return None

    def foreground_window():
        return None

    def key_down(vk):
        return False

    def cursor_pos():
        return 0, 0
