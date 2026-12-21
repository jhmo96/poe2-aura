"""버프 하나당 하나의 투명 오버레이 창 (위크오라의 '오라' 1개)."""
from __future__ import annotations

import math
import time

from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QMenu, QWidget

from .config import Config, asset_path

def exclude_from_capture(widget) -> None:
    """이 창을 화면 캡처에서 제외 (Windows 10 2004 이상).

    프로그램이 화면을 캡처할 때 자기 오버레이가 찍혀서 인식이 흔들리는 것을 막는다.
    (부작용: OBS/디스코드 화면 공유에도 오버레이가 보이지 않음)
    """
    import sys

    if sys.platform != "win32" or not getattr(widget, "_exclude_capture", True):
        return
    try:
        import ctypes
        import logging

        ok = ctypes.windll.user32.SetWindowDisplayAffinity(int(widget.winId()), 0x11)  # WDA_EXCLUDEFROMCAPTURE
        if not ok and not getattr(exclude_from_capture, "_warned", False):
            exclude_from_capture._warned = True
            logging.warning("오버레이를 화면 캡처에서 제외하지 못함 (오류 %d). 인식할 때 표시가 함께 찍힐 수 있음",
                            ctypes.windll.kernel32.GetLastError())
    except Exception:  # noqa: BLE001
        pass


LAYOUTS = {"side": "아이콘 + 오른쪽 숫자", "overlay": "아이콘 위에 숫자", "text": "숫자만"}


def color_rule(remaining: float, rules: list[dict]) -> dict:
    for r in sorted(rules, key=lambda r: -float(r["above"])):
        if remaining > float(r["above"]):
            return r
    return rules[-1] if rules else {"color": "#FFFFFF"}


def format_time(remaining: float, decimals_below: float) -> str:
    if remaining >= 60:
        s = int(math.ceil(remaining))
        return f"{s // 60}:{s % 60:02d}"
    if remaining < decimals_below:
        return f"{remaining:.1f}"
    return str(int(math.ceil(remaining)))


class AuraWindow(QWidget):
    def showEvent(self, ev) -> None:  # noqa: N802
        exclude_from_capture(self)        # 창이 새로 만들어질 때마다(플래그 변경 포함) 다시 적용
        super().showEvent(ev)

    geometry_changed = pyqtSignal(str)      # buff_id
    request_edit_exit = pyqtSignal()

    def __init__(self, cfg: Config, buff_id: str):
        super().__init__(None)
        self.cfg = cfg
        self.buff_id = buff_id
        self.edit_mode = False
        self.preview_until = 0.0
        self.state: dict | None = None
        self._drag_off: QPoint | None = None
        self._icon: QPixmap | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self._apply_flags()
        self.reload_spec()

    # ---------------- 설정 ----------------
    def spec(self) -> dict:
        return self.cfg.buff(self.buff_id) or {}

    def reload_spec(self) -> None:
        spec = self.spec()
        path = asset_path(spec.get("display_icon") or spec.get("template", ""))
        pm = QPixmap(path)
        self._icon = pm if not pm.isNull() else None
        ov = spec.get("overlay", {})
        self.move(int(ov.get("x", 800)), int(ov.get("y", 600)))
        self._resize_for_layout()
        self.setWindowOpacity(float(self.cfg["opacity"]))
        self.setWindowTitle(f"BuffAura - {spec.get('name', '')}")
        self.update()

    def _ov(self) -> dict:
        return self.spec().get("overlay", {})

    def _size(self) -> int:
        return int(self._ov().get("size", 64))

    def _bar_h(self) -> int:
        return max(4, self._size() // 11) if self._ov().get("show_bar", True) else 0

    def _resize_for_layout(self) -> None:
        S = self._size()
        layout = self._ov().get("layout", "side")
        pad = 6
        bar = self._bar_h()
        if layout == "side":
            w, h = S + int(S * 2.0) + pad * 2, S + bar + 4 + pad * 2
        elif layout == "overlay":
            w, h = S + pad * 2, S + bar + 4 + pad * 2
        else:
            w, h = int(S * 2.0) + pad * 2, int(S * 0.8) + bar + 4 + pad * 2
        self.setFixedSize(w, h)

    def _apply_flags(self) -> None:
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)
        if not self.edit_mode:
            flags |= Qt.WindowType.WindowTransparentForInput   # 마우스 클릭 통과
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def set_edit_mode(self, on: bool) -> None:
        if on == self.edit_mode:
            return
        self.edit_mode = on
        self._apply_flags()
        self.update()

    def in_preview(self) -> bool:
        return time.monotonic() < self.preview_until

    def set_state(self, state: dict | None) -> None:
        self.state = state

    # ---------------- 남은 시간 ----------------
    def current_remaining(self) -> float | None:
        st = self.state
        if not st or not st.get("active") or st.get("remaining") is None:
            return None
        return max(0.0, st["remaining"] - (time.monotonic() - st["now"]))

    # ---------------- 그리기 ----------------
    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        settings = self.cfg.snapshot()
        spec = self.spec()
        ov = spec.get("overlay", {})
        layout = ov.get("layout", "side")
        S = self._size()
        pad = 6
        now = time.monotonic()

        st = self.state or {}
        active = bool(st.get("active"))
        remaining = self.current_remaining()
        demo = False
        if (self.edit_mode or self.in_preview()) and not active:
            demo = True
            remaining = 12.0 - (time.time() % 12.0)
        missing = not active and not demo

        if self.edit_mode or (self.in_preview() and not active):
            p.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.PenStyle.DashLine))
            p.setBrush(QColor(0, 0, 0, 90))
            p.drawRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1))
            p.setPen(QColor(255, 255, 255, 230))
            f = QFont("Malgun Gothic", 8)
            p.setFont(f)
            hint = "(드래그: 이동 / 휠: 크기)" if self.edit_mode else "(실행됨 - 미리보기)"
            p.drawText(QRectF(3, 1, self.width() - 6, 14), Qt.AlignmentFlag.AlignLeft,
                       f"{spec.get('name', '')}  {hint}")

        rule = color_rule(remaining if remaining is not None else 999, settings["colors"])
        color = QColor(rule.get("color", "#FFFFFF"))
        alpha = 1.0
        if rule.get("blink") and remaining is not None and not missing:
            alpha = 0.35 + 0.65 * (0.5 + 0.5 * math.cos(now * 2 * math.pi * 2.5))
        if missing:
            color = QColor("#FF4444")

        # 아이콘
        icon_rect = None
        if layout in ("side", "overlay"):
            icon_rect = QRectF(pad, pad, S, S)
            if self._icon is not None:
                if missing:
                    p.setOpacity(0.45)
                p.drawPixmap(icon_rect.toRect(), self._icon)
                p.setOpacity(1.0)
            else:
                p.fillRect(icon_rect, QColor(40, 40, 40, 200))
            if now - st.get("refreshed_at", -10) < 0.6 and active:
                k = 1.0 - (now - st["refreshed_at"]) / 0.6
                p.setPen(QPen(QColor(255, 255, 255, int(255 * k)), 3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(icon_rect.adjusted(1, 1, -1, -1))
            if layout == "overlay" and not missing:
                p.fillRect(icon_rect, QColor(0, 0, 0, 110))

        # 숫자
        if missing:
            text = "없음"
        elif remaining is None:
            text = "?"
        else:
            text = format_time(remaining, float(settings.get("decimals_below", 5.0)))

        if layout == "side":
            text_rect = QRectF(pad + S + 6, pad, self.width() - S - pad * 2 - 6, S)
            px = S * 0.62
            align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        elif layout == "overlay":
            text_rect = QRectF(pad, pad, S, S)
            px = S * 0.42
            align = Qt.AlignmentFlag.AlignCenter
        else:
            text_rect = QRectF(pad, pad, self.width() - pad * 2, S * 0.8)
            px = S * 0.62
            align = Qt.AlignmentFlag.AlignCenter
        if missing:
            px *= 0.6
        elif rule.get("bold"):
            px *= 1.12   # 강조 구간은 글자를 조금 키움
        self._draw_outlined_text(p, text_rect, text, px, True, color, alpha, align)

        # 진행 막대
        bar = self._bar_h()
        cmax = st.get("cycle_max") if not demo else 12.0
        if bar and remaining is not None and cmax and not missing:
            x0 = pad
            w = self.width() - pad * 2
            y0 = self.height() - pad - bar
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            p.drawRoundedRect(QRectF(x0, y0, w, bar), 2, 2)
            frac = max(0.0, min(1.0, remaining / float(cmax)))
            c = QColor(color)
            c.setAlphaF(0.9 * alpha)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x0 + 1, y0 + 1, (w - 2) * frac, bar - 2), 2, 2)
        p.end()

    @staticmethod
    def _draw_outlined_text(p: QPainter, rect: QRectF, text: str, px: float, bold: bool,
                            color: QColor, alpha: float, align) -> None:
        font = QFont("Segoe UI")
        font.setPixelSize(max(8, int(px)))
        font.setBold(bold)
        path = QPainterPath()
        path.addText(QPointF(0, 0), font, text)
        br = path.boundingRect()
        if align & Qt.AlignmentFlag.AlignHCenter:
            x = rect.center().x() - br.width() / 2 - br.left()
        else:
            x = rect.left() - br.left()
        y = rect.center().y() - br.height() / 2 - br.top()
        path.translate(x, y)
        p.setOpacity(alpha)
        p.setPen(QPen(QColor(0, 0, 0, 230), max(2.0, px / 11), Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPath(path)
        p.setOpacity(1.0)

    # ---------------- 편집 모드 마우스 ----------------
    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if not self.edit_mode:
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_off = ev.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif ev.button() == Qt.MouseButton.RightButton:
            self._context_menu(ev.globalPosition().toPoint())

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if self.edit_mode and self._drag_off is not None:
            self.move(ev.globalPosition().toPoint() - self._drag_off)

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        if self.edit_mode and self._drag_off is not None:
            self._drag_off = None
            self.cfg.update_buff(self.buff_id, ["overlay", "x"], self.x())
            self.cfg.update_buff(self.buff_id, ["overlay", "y"], self.y())
            self.geometry_changed.emit(self.buff_id)

    def wheelEvent(self, ev) -> None:  # noqa: N802
        if not self.edit_mode:
            return
        step = 4 if ev.angleDelta().y() > 0 else -4
        size = max(24, min(220, self._size() + step))
        self.cfg.update_buff(self.buff_id, ["overlay", "size"], size)
        self._resize_for_layout()
        self.update()
        self.geometry_changed.emit(self.buff_id)

    def _context_menu(self, pos: QPoint) -> None:
        m = QMenu()
        cur = self._ov().get("layout", "side")
        for key, label in LAYOUTS.items():
            a = QAction(label, m, checkable=True)
            a.setChecked(key == cur)
            a.triggered.connect(lambda _=False, k=key: self._set_ov("layout", k))
            m.addAction(a)
        m.addSeparator()
        bar = QAction("진행 막대 표시", m, checkable=True)
        bar.setChecked(bool(self._ov().get("show_bar", True)))
        bar.triggered.connect(lambda v: self._set_ov("show_bar", bool(v)))
        m.addAction(bar)
        m.addSeparator()
        done = QAction("편집 완료 (위치 잠금)", m)
        done.triggered.connect(self.request_edit_exit.emit)
        m.addAction(done)
        m.exec(pos)

    def _set_ov(self, key: str, value) -> None:
        self.cfg.update_buff(self.buff_id, ["overlay", key], value)
        self._resize_for_layout()
        self.update()
        self.geometry_changed.emit(self.buff_id)


class LoadingAlertWindow(QWidget):
    def showEvent(self, ev) -> None:  # noqa: N802
        exclude_from_capture(self)        # 창이 새로 만들어질 때마다(플래그 변경 포함) 다시 적용
        super().showEvent(ev)

    """로딩 화면에서 화면 중앙에 띄우는 알림 문구 (예: 격노 주얼 스왑)."""

    geometry_changed = pyqtSignal()
    request_edit_exit = pyqtSignal()
    request_center = pyqtSignal()

    def __init__(self, cfg: Config):
        super().__init__(None)
        self.cfg = cfg
        self.edit_mode = False
        self.preview_until = 0.0
        self._drag_off: QPoint | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setWindowTitle("BuffAura - Loading")
        self._apply_flags()
        self.reload()

    def lc(self) -> dict:
        return self.cfg["loading"]

    def _font(self) -> QFont:
        f = QFont("Malgun Gothic")
        f.setPixelSize(int(self.lc().get("font_px", 64)))
        f.setBold(True)
        return f

    def reload(self) -> None:
        from PyQt6.QtGui import QFontMetrics

        fm = QFontMetrics(self._font())
        px = int(self.lc().get("font_px", 64))
        self.setFixedSize(fm.horizontalAdvance(self.lc()["text"]) + px, fm.height() + px // 2)
        self.setWindowOpacity(float(self.cfg["opacity"]))
        self.update()

    def place(self, screen_rect) -> None:
        lc = self.lc()
        if lc.get("centered", True):
            x = screen_rect.x() + (screen_rect.width() - self.width()) // 2
            y = screen_rect.y() + (screen_rect.height() - self.height()) // 2
        else:
            x, y = int(lc.get("x", 0)), int(lc.get("y", 0))
        if (self.x(), self.y()) != (x, y):
            self.move(x, y)

    def _apply_flags(self) -> None:
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)
        if not self.edit_mode:
            flags |= Qt.WindowType.WindowTransparentForInput
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def set_edit_mode(self, on: bool) -> None:
        if on != self.edit_mode:
            self.edit_mode = on
            self._apply_flags()
            self.update()

    def in_preview(self) -> bool:
        return time.monotonic() < self.preview_until

    def paintEvent(self, _ev) -> None:  # noqa: N802
        lc = self.lc()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(1.5, 1.5, self.width() - 3, self.height() - 3)
        radius = r.height() / 2.6
        p.setPen(QPen(QColor(lc.get("border_color", "#C9A25A")), 2,
                      Qt.PenStyle.DashLine if self.edit_mode else Qt.PenStyle.SolidLine))
        p.setBrush(QColor(0, 0, 0, int(lc.get("background_alpha", 150))))
        p.drawRoundedRect(r, radius, radius)

        font = self._font()
        path = QPainterPath()
        path.addText(QPointF(0, 0), font, lc["text"])
        br = path.boundingRect()
        path.translate(self.width() / 2 - br.width() / 2 - br.left(),
                       self.height() / 2 - br.height() / 2 - br.top())
        p.setPen(QPen(QColor(0, 0, 0, 220), max(2.0, font.pixelSize() / 12), Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(lc.get("text_color", "#F6E7C1")))
        p.drawPath(path)
        p.end()

    # 편집 모드: 드래그로 위치 고정, 휠로 크기, 우클릭으로 중앙 복귀
    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if not self.edit_mode:
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_off = ev.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif ev.button() == Qt.MouseButton.RightButton:
            m = QMenu()
            a = QAction("화면 중앙으로", m)
            a.triggered.connect(self.request_center.emit)
            m.addAction(a)
            b = QAction("편집 완료 (위치 잠금)", m)
            b.triggered.connect(self.request_edit_exit.emit)
            m.addAction(b)
            m.exec(ev.globalPosition().toPoint())

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if self.edit_mode and self._drag_off is not None:
            self.move(ev.globalPosition().toPoint() - self._drag_off)

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        if self.edit_mode and self._drag_off is not None:
            self._drag_off = None
            lc = self.lc()
            lc["centered"] = False
            lc["x"], lc["y"] = self.x(), self.y()
            self.geometry_changed.emit()

    def wheelEvent(self, ev) -> None:  # noqa: N802
        if not self.edit_mode:
            return
        lc = self.lc()
        lc["font_px"] = max(16, min(160, int(lc.get("font_px", 64)) + (4 if ev.angleDelta().y() > 0 else -4)))
        self.reload()
        self.geometry_changed.emit()


def phys_to_logical(app_screen, x: float, y: float) -> tuple[int, int]:
    """mss/Win32 실제 픽셀 좌표 → Qt 창 좌표 (윈도우 배율 125%, 150% 대응)."""
    dpr = app_screen.devicePixelRatio() if app_screen else 1.0
    return int(round(x / dpr)), int(round(y / dpr))


class JournalOverlay(QWidget):
    def showEvent(self, ev) -> None:  # noqa: N802
        exclude_from_capture(self)        # 창이 새로 만들어질 때마다(플래그 변경 포함) 다시 적용
        super().showEvent(ev)

    """룬 일지 위에 겹쳐서, 이미 선택한 룬(장식 붙은 칸)에 '중복' 표시. 항상 클릭 통과."""

    def __init__(self, cfg: Config):
        super().__init__(None)
        self.cfg = cfg
        self.cells: list[dict] = []
        self._origin = (0, 0)
        self._dpr = 1.0
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus
                            | Qt.WindowType.WindowTransparentForInput)
        self.setWindowTitle("BuffAura - Journal")

    def set_state(self, js: dict, screen) -> None:
        self.cells = js.get("cells", []) if js else []
        roi = js.get("roi") if js else None
        if not roi:
            return
        self._dpr = screen.devicePixelRatio() if screen else 1.0
        x, y = phys_to_logical(screen, roi[0], roi[1])
        w, h = int(roi[2] / self._dpr) + 2, int(roi[3] / self._dpr) + 2
        self._origin = (roi[0], roi[1])
        if (self.x(), self.y(), self.width(), self.height()) != (x, y, w, h):
            self.setGeometry(x, y, w, h)
        sig = [(c.get("x"), c.get("y"), c.get("highlighted"), c.get("dup"), c.get("tier")) for c in self.cells]
        if sig != getattr(self, "_last_sig", None):        # 표시가 바뀔 때만 다시 그림
            self._last_sig = sig
            self.update()

    def needs_tick(self) -> bool:
        return False                                       # 움직이는 표시 없음

    def has_marks(self) -> bool:
        return any(c.get("dup") or c.get("tier") for c in self.cells if c.get("highlighted"))

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        ox, oy = self._origin
        d = self._dpr
        jc = self.cfg["journal"]
        tcol = jc.get("tier_colors", {})
        font = QFont("Malgun Gothic")
        font.setBold(True)
        for c in self.cells:
            if not c.get("highlighted"):
                continue
            r = QRectF((c["x"] - ox) / d, (c["y"] - oy) / d, c["w"] / d, c["h"] / d)
            if c.get("dup"):
                # 이미 고른 룬: 칸 아래쪽 절반에 반투명 띠 + '중복' (깜빡임 없음)
                # 칸 위쪽 절반과 테두리는 비워 둠 → 이 표시가 캡처에 찍혀도 칸 인식에 영향 없음
                band = QRectF(r.left() + 2, r.top() + r.height() * 0.50, r.width() - 4, r.height() * 0.46)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 150))
                p.drawRoundedRect(band, 3, 3)
                font.setPixelSize(max(9, int(r.height() * 0.32)))
                p.setFont(font)
                p.setPen(QColor(255, 220, 220, 225))
                p.drawText(band, Qt.AlignmentFlag.AlignCenter, "중복")
            elif c.get("tier"):
                # 아직 안 고른 좋은 룬: 칸 아래쪽에 티어 표시
                tier = c["tier"]
                col = QColor(tcol.get(tier, "#FFFFFF"))
                font.setPixelSize(max(9, int(r.height() * 0.32)))
                p.setFont(font)
                tag = QRectF(r.left() + r.width() * 0.18, r.top() + r.height() * 0.56,
                             r.width() * 0.64, r.height() * 0.36)
                p.setPen(QPen(col, 1.2))
                p.setBrush(QColor(0, 0, 0, 165))
                p.drawRoundedRect(tag, 3, 3)
                p.setPen(col)
                p.drawText(tag, Qt.AlignmentFlag.AlignCenter, tier)
        p.end()


class ChosenListWindow(QWidget):
    def showEvent(self, ev) -> None:  # noqa: N802
        exclude_from_capture(self)        # 창이 새로 만들어질 때마다(플래그 변경 포함) 다시 적용
        super().showEvent(ev)

    """이번 탐험에서 선택한 룬 목록 (화면 구석)."""

    geometry_changed = pyqtSignal()
    request_edit_exit = pyqtSignal()
    request_undo = pyqtSignal()
    request_reset = pyqtSignal()

    def __init__(self, cfg: Config, icon_lookup):
        super().__init__(None)
        self.cfg = cfg
        self.icon_lookup = icon_lookup          # 룬 이름 → 이미지 파일 경로
        self.edit_mode = False
        self.preview_until = 0.0
        self.chosen: list[str] = []
        self.notice = ""
        self.notice_until = 0.0
        self._pix: dict[str, QPixmap] = {}
        self._drag_off: QPoint | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setWindowTitle("BuffAura - Runes")
        self._apply_flags()
        self.move(int(self.jc().get("list_x", 20)), int(self.jc().get("list_y", 260)))
        self._relayout()

    def jc(self) -> dict:
        return self.cfg["journal"]

    def _apply_flags(self) -> None:
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)
        if not self.edit_mode:
            flags |= Qt.WindowType.WindowTransparentForInput
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def set_edit_mode(self, on: bool) -> None:
        if on != self.edit_mode:
            self.edit_mode = on
            self._apply_flags()
            self._relayout()

    def in_preview(self) -> bool:
        return time.monotonic() < self.preview_until

    def set_chosen(self, chosen: list[str]) -> None:
        if chosen != self.chosen:
            self.chosen = list(chosen)
            self._relayout()

    def flash(self, text: str) -> None:
        self.notice, self.notice_until = text, time.monotonic() + 2.0
        self._relayout()

    def needs_tick(self) -> bool:
        # 알림 글이 떠 있는 동안만 주기적으로 다시 그림 (사라질 때 크기도 되돌림)
        if self.notice and time.monotonic() >= self.notice_until:
            self.notice = ""
            self._relayout()
        return bool(self.notice)

    def _items(self) -> list[str]:
        if not self.chosen and self.edit_mode:
            return ["풍요", "권능", "부활"]        # 위치 잡기용 예시 (편집 모드에서만)
        return self.chosen

    def _pixmap(self, name: str) -> QPixmap | None:
        if name not in self._pix:
            path = self.icon_lookup(name)
            pm = QPixmap(path) if path else QPixmap()
            self._pix[name] = pm if not pm.isNull() else None
        return self._pix[name]

    def _relayout(self) -> None:
        n = len(self._items())
        S = int(self.jc().get("list_icon", 34))
        per_row = 6
        cols = max(1, min(per_row, n))
        rows = max(1, (n + per_row - 1) // per_row)
        w = max(170, cols * (S + 8) + 16)
        h = 26 + rows * (S + 22) + (20 if self.notice and time.monotonic() < self.notice_until else 0) + 6
        self.setFixedSize(w, h)
        self.update()

    def paintEvent(self, _ev) -> None:  # noqa: N802
        jc = self.jc()
        tiers = jc.get("tiers", {})
        tcol = jc.get("tier_colors", {})
        S = int(jc.get("list_icon", 34))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setPen(QPen(QColor(201, 162, 90, 200), 1, Qt.PenStyle.DashLine if self.edit_mode else Qt.PenStyle.SolidLine))
        p.setBrush(QColor(0, 0, 0, 165))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 6, 6)
        f = QFont("Malgun Gothic")
        f.setPixelSize(13)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#F6E7C1"))
        items = self._items()
        title = f"선택한 룬 ({len(items)})" if not (self.edit_mode and not self.chosen) else "선택한 룬 (예시)"
        p.drawText(QRectF(8, 4, self.width() - 16, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        f.setPixelSize(11)
        p.setFont(f)
        for i, name in enumerate(items):
            r, c = divmod(i, 6)
            x, y = 8 + c * (S + 8), 26 + r * (S + 22)
            pm = self._pixmap(name)
            if pm is not None:
                p.drawPixmap(QRectF(x, y, S, S).toRect(), pm)
            else:
                p.fillRect(QRectF(x, y, S, S), QColor(80, 80, 80))
            tier = tiers.get(name, "")
            label = f"{name}{(' ' + tier) if tier else ''}" if tier else ""
            p.setPen(QColor(tcol.get(tier, "#C8C8C8")))
            p.drawText(QRectF(x - 6, y + S + 1, S + 12, 18), Qt.AlignmentFlag.AlignCenter, label)
        if self.notice and time.monotonic() < self.notice_until:
            p.setPen(QColor("#FFB4A8"))
            p.drawText(QRectF(8, self.height() - 22, self.width() - 16, 18),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.notice)
        p.end()

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if not self.edit_mode:
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_off = ev.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif ev.button() == Qt.MouseButton.RightButton:
            m = QMenu()
            for text, sig in (("마지막 선택 취소", self.request_undo), ("선택 기록 초기화", self.request_reset),
                              ("편집 완료 (위치 잠금)", self.request_edit_exit)):
                a = QAction(text, m)
                a.triggered.connect(sig.emit)
                m.addAction(a)
            m.exec(ev.globalPosition().toPoint())

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if self.edit_mode and self._drag_off is not None:
            self.move(ev.globalPosition().toPoint() - self._drag_off)

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        if self.edit_mode and self._drag_off is not None:
            self._drag_off = None
            jc = self.jc()
            jc["list_x"], jc["list_y"] = self.x(), self.y()
            self.geometry_changed.emit()

    def wheelEvent(self, ev) -> None:  # noqa: N802
        if not self.edit_mode:
            return
        jc = self.jc()
        jc["list_icon"] = max(20, min(80, int(jc.get("list_icon", 34)) + (2 if ev.angleDelta().y() > 0 else -2)))
        self._relayout()
        self.geometry_changed.emit()
