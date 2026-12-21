"""POE2 Buff Aura — 버프 남은 시간 오버레이.

화면 캡처 + 이미지 매칭만 사용합니다. (메모리 읽기 / 패킷 / DLL / 자동 입력 없음)
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "buffaura.log")
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

# pythonw 로 실행하면 콘솔이 없어서 오류가 보이지 않으므로 전부 로그 파일로 남긴다
logging.basicConfig(filename=LOG_PATH, level=logging.INFO, encoding="utf-8",
                    format="%(asctime)s %(levelname)s %(message)s")
if sys.stderr is not None:
    logging.getLogger().addHandler(logging.StreamHandler(sys.stderr))   # run_console.bat 에서 바로 보이게
if sys.stdout is None or sys.stderr is None:
    _logf = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _logf
    sys.stderr = sys.stderr or _logf


def message_box(text: str, title: str = "POE2 Buff Aura") -> None:
    """Qt 없이도 뜨는 Windows 메시지 상자 (패키지 설치 전 오류 안내용)."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10 | 0x40000)
    else:
        print(title, text, file=sys.stderr)


logging.info("=== 시작 (Python %s, %s) ===", sys.version.split()[0], BASE_DIR)
try:
    import cv2  # noqa: F401
    import mss  # noqa: F401
    import numpy  # noqa: F401
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPixmap
    from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon

    from buffaura import sound
    from buffaura.config import ASSETS_DIR, Config, asset_path
    from buffaura.dialogs import DigitLabelDialog, RegisterDialog
    from buffaura.glyphs import DigitLibrary
    from buffaura.overlay import AuraWindow, ChosenListWindow, JournalOverlay, LoadingAlertWindow
    from buffaura.journal import RuneLibrary
    from buffaura.inputpoll import InputPoller
    from buffaura import updater
    from PyQt6.QtCore import QObject, pyqtSignal
    from buffaura.worker import CaptureWorker
except Exception:  # noqa: BLE001
    err = traceback.format_exc()
    logging.error(err)
    message_box("실행에 필요한 구성 요소를 불러오지 못했습니다.\n"
                "install.bat 을 먼저 실행했는지 확인하세요.\n\n" + err[-900:])
    sys.exit(1)

_error_shown = 0.0


def _excepthook(etype, value, tb):
    global _error_shown
    err = "".join(traceback.format_exception(etype, value, tb))
    logging.error("처리되지 않은 오류\n%s", err)
    # PyQt6는 excepthook 이 기본값이면 오류 시 프로그램을 즉시 종료하므로 직접 처리
    if time.monotonic() - _error_shown > 30 and QApplication.instance() is not None:
        _error_shown = time.monotonic()
        QMessageBox.warning(None, "POE2 Buff Aura 오류",
                            f"오류가 발생했습니다. 내용은 buffaura.log 에 저장됩니다.\n\n{err[-700:]}")


sys.excepthook = _excepthook
threading.excepthook = lambda a: logging.error("스레드 오류\n%s",
                                                "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))


def acquire_single_instance(wait_seconds: float = 0.0) -> bool:
    """중복 실행 방지. wait_seconds: 업데이트 후 재실행처럼 이전 프로세스가 끝나길 기다릴 시간."""
    if sys.platform != "win32":
        return True
    import ctypes

    k32 = ctypes.windll.kernel32
    global _mutex
    deadline = time.monotonic() + wait_seconds
    while True:
        _mutex = k32.CreateMutexW(None, False, "POE2BuffAura_SingleInstance")
        if k32.GetLastError() != 183:  # ERROR_ALREADY_EXISTS
            return True
        k32.CloseHandle(_mutex)       # 핸들을 들고 있으면 이전 프로세스가 끝나도 계속 '이미 있음'이 됨
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


class UpdateHelper(QObject):
    """업데이트 확인/설치를 백그라운드에서 하고 결과를 GUI 스레드로 전달."""

    checked = pyqtSignal(object, bool)    # (결과 dict 또는 오류 문자열, 사용자가 직접 누른 것인지)
    progress = pyqtSignal(str)
    applied = pyqtSignal(object)          # True 성공 / 오류 문자열

    def check(self, manual: bool) -> None:
        def run():
            try:
                self.checked.emit(updater.check_latest(), manual)
            except Exception as e:  # noqa: BLE001
                logging.warning("업데이트 확인 실패: %s", e)
                self.checked.emit(f"{type(e).__name__}: {e}", manual)
        threading.Thread(target=run, daemon=True).start()

    def apply(self, info: dict) -> None:
        def run():
            try:
                updater.apply_update(info, log=self.progress.emit)
                self.applied.emit(True)
            except Exception as e:  # noqa: BLE001
                logging.exception("업데이트 설치 실패")
                self.applied.emit(f"{type(e).__name__}: {e}")
        threading.Thread(target=run, daemon=True).start()


class BuffAuraApp:
    def __init__(self, app: QApplication):
        self.app = app
        self.cfg = Config()
        self.lib = DigitLibrary(os.path.join(ASSETS_DIR, "digits"), min_score=float(self.cfg["digit_min_score"]))
        self.edit_mode = False
        self.latest: dict = {"buffs": {}, "game_focused": False, "game_found": False}
        self.windows: dict[str, AuraWindow] = {}
        self.load_win: LoadingAlertWindow | None = None
        self._last_learn_msg = 0.0
        self._learned_pending: set[str] = set()

        jc = self.cfg["journal"]
        self.rune_lib = RuneLibrary(threshold=float(jc.get("match_threshold", 0.6)),
                                    auto_learn=bool(jc.get("auto_learn", False)))
        self.poller = InputPoller({"undo": jc.get("undo_key", "F9"), "reset": jc.get("reset_key", "F10")})
        self.poller.start()
        self.jwin: JournalOverlay | None = None
        self.list_win: ChosenListWindow | None = None
        self.worker = CaptureWorker(self.cfg, self.lib, self.rune_lib, self.poller)
        self.worker.states.connect(self.on_states)
        self.worker.events.connect(self.on_events)
        self.worker.error.connect(self.on_error)

        self.updater = UpdateHelper()
        self.updater.checked.connect(self.on_update_checked)
        self.updater.progress.connect(lambda m: self.tray.showMessage("업데이트", m))
        self.updater.applied.connect(self.on_update_applied)
        self._update_info: dict | None = None
        self._updating = False

        self.tray = QSystemTrayIcon(self._tray_icon())
        self.tray.setToolTip("POE2 Buff Aura")
        self.menu = QMenu()
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.messageClicked.connect(self._tray_message_clicked)
        self._build_windows()
        self._build_menu()
        self.tray.show()

        self.repaint_timer = QTimer()
        self.repaint_timer.timeout.connect(self._tick)
        self.repaint_timer.start(33)
        self.save_timer = QTimer()
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self.cfg.save)

        self.worker.start()
        # 실행 직후 5초 동안 오버레이를 미리보기로 띄워서 실행됐다는 걸 바로 알 수 있게 함
        until = time.monotonic() + 5.0
        for w in self.all_windows():
            w.preview_until = until
        self._update_visibility()
        if not self.cfg["buffs"]:
            self.tray.showMessage("POE2 Buff Aura", "등록된 버프가 없습니다. 트레이 메뉴 → '새 버프 등록'을 눌러주세요.")
        else:
            self.tray.showMessage("POE2 Buff Aura 실행됨",
                                  "작업 표시줄 오른쪽 트레이(^ 안쪽)의 아이콘을 우클릭하면 설정 메뉴가 열립니다.\n"
                                  "오버레이는 버프가 켜져 있고 POE2 창이 활성일 때만 보입니다.")
        logging.info("시작 완료: 버프 %d개, 버전 %s", len(self.windows), updater.current_version())
        if self.cfg["auto_update_check"] and time.time() - float(self.cfg["last_update_check"]) > 20 * 3600:
            QTimer.singleShot(8000, lambda: self.updater.check(manual=False))

    # ------------------------------------------------------------------ UI 구성
    def _tray_icon(self) -> QIcon:
        for b in self.cfg.buffs():
            pm = QPixmap(asset_path(b.get("display_icon") or b.get("template", "")))
            if not pm.isNull():
                return QIcon(pm)
        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor("#4CFF5A"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(6, 6, 52, 52)
        p.end()
        return QIcon(pm)

    def _build_windows(self) -> None:
        for w in self.windows.values():
            w.close()
            w.deleteLater()
        self.windows = {}
        for b in self.cfg.buffs():
            if not b.get("enabled", True):
                continue
            w = AuraWindow(self.cfg, b["id"])
            w.geometry_changed.connect(lambda _id: self.save_timer.start(400))
            w.request_edit_exit.connect(lambda: self.set_edit_mode(False))
            w.set_edit_mode(self.edit_mode)
            self.windows[b["id"]] = w
        if self.load_win is not None:
            self.load_win.close()
            self.load_win.deleteLater()
            self.load_win = None
        if self.cfg["loading"].get("enabled", True):
            self.load_win = LoadingAlertWindow(self.cfg)
            self.load_win.geometry_changed.connect(lambda: self.save_timer.start(400))
            self.load_win.request_edit_exit.connect(lambda: self.set_edit_mode(False))
            self.load_win.request_center.connect(self.center_loading)
            self.load_win.set_edit_mode(self.edit_mode)
        for w in (self.jwin, self.list_win):
            if w is not None:
                w.close()
                w.deleteLater()
        self.jwin = self.list_win = None
        if self.cfg["journal"].get("enabled", True):
            self.jwin = JournalOverlay(self.cfg)
            self.list_win = ChosenListWindow(self.cfg, lambda n: self.rune_lib.icons.get(n))
            self.list_win.geometry_changed.connect(lambda: self.save_timer.start(400))
            self.list_win.request_edit_exit.connect(lambda: self.set_edit_mode(False))
            self.list_win.request_undo.connect(self.worker.undo_selection)
            self.list_win.request_reset.connect(self.worker.reset_selection)
            self.list_win.set_edit_mode(self.edit_mode)

    def _build_menu(self) -> None:
        m = self.menu
        m.clear()
        title = QAction(f"POE2 Buff Aura v{updater.current_version()}", m)
        title.setEnabled(False)
        m.addAction(title)
        m.addSeparator()

        a = QAction("위치/크기 편집 모드", m, checkable=True)
        a.setChecked(self.edit_mode)
        a.triggered.connect(self.set_edit_mode)
        m.addAction(a)

        a = QAction("새 버프 등록 (3초 뒤 화면 캡처)…", m)
        a.triggered.connect(self.start_register)
        m.addAction(a)

        buffs_menu = m.addMenu("버프 관리")
        if not self.cfg["buffs"]:
            x = QAction("(등록된 버프 없음)", buffs_menu)
            x.setEnabled(False)
            buffs_menu.addAction(x)
        for b in self.cfg.buffs():
            sub = buffs_menu.addMenu(b["name"])
            en = QAction("사용", sub, checkable=True)
            en.setChecked(b.get("enabled", True))
            en.triggered.connect(lambda v, bid=b["id"]: self.toggle_buff(bid, v))
            sub.addAction(en)
            warn_menu = sub.addMenu("만료 전 알림")
            grp = QActionGroup(warn_menu)
            cur = float(b.get("alert", {}).get("before_seconds", 3.0))
            for sec in (0, 2, 3, 5, 10):
                act = QAction("끔" if sec == 0 else f"{sec}초 전", warn_menu, checkable=True)
                act.setChecked(abs(cur - sec) < 1e-6)
                act.triggered.connect(lambda _=False, bid=b["id"], s=sec: self.set_buff_value(bid, ["alert", "before_seconds"], float(s)))
                grp.addAction(act)
                warn_menu.addAction(act)
            ex = QAction("버프 사라질 때 알림", sub, checkable=True)
            ex.setChecked(bool(b.get("alert", {}).get("on_expire", True)))
            ex.triggered.connect(lambda v, bid=b["id"]: self.set_buff_value(bid, ["alert", "on_expire"], bool(v)))
            sub.addAction(ex)
            sub.addSeparator()
            de = QAction("삭제…", sub)
            de.triggered.connect(lambda _=False, bid=b["id"]: self.delete_buff(bid))
            sub.addAction(de)

        a = QAction(f"로딩 화면 알림 ({self.cfg['loading']['text']})", m, checkable=True)
        a.setChecked(bool(self.cfg["loading"].get("enabled", True)))
        a.triggered.connect(self.toggle_loading)
        m.addAction(a)

        jm = m.addMenu("탐험 룬 중복 표시")
        a = QAction("사용", jm, checkable=True)
        a.setChecked(bool(self.cfg["journal"].get("enabled", True)))
        a.triggered.connect(self.toggle_journal)
        jm.addAction(a)
        a = QAction("선택한 룬 목록 표시", jm, checkable=True)
        a.setChecked(bool(self.cfg["journal"].get("list_visible", True)))
        a.triggered.connect(lambda v: self.set_journal_value("list_visible", bool(v)))
        jm.addAction(a)
        a = QAction("탐험 시작(기폭) 때 자동 초기화", jm, checkable=True)
        a.setChecked(bool(self.cfg["journal"].get("reset_on_detonate", True)))
        a.triggered.connect(lambda v: self.set_journal_value("reset_on_detonate", bool(v)))
        jm.addAction(a)
        a = QAction("로딩 화면마다 자동 초기화", jm, checkable=True)
        a.setChecked(bool(self.cfg["journal"].get("reset_on_loading", False)))
        a.triggered.connect(lambda v: self.set_journal_value("reset_on_loading", bool(v)))
        jm.addAction(a)
        jm.addSeparator()
        a = QAction(f"마지막 선택 취소 ({self.cfg['journal'].get('undo_key', 'F9')})", jm)
        a.triggered.connect(self.worker.undo_selection)
        jm.addAction(a)
        a = QAction(f"선택 기록 초기화 ({self.cfg['journal'].get('reset_key', 'F10')})", jm)
        a.triggered.connect(self.worker.reset_selection)
        jm.addAction(a)

        a = QAction("타이머 숫자 학습…", m)
        a.triggered.connect(self.open_label_dialog)
        m.addAction(a)
        m.addSeparator()

        op = m.addMenu("투명도")
        grp = QActionGroup(op)
        for v in (1.0, 0.9, 0.75, 0.6, 0.45):
            act = QAction(f"{int(v * 100)}%", op, checkable=True)
            act.setChecked(abs(float(self.cfg["opacity"]) - v) < 1e-3)
            act.triggered.connect(lambda _=False, val=v: self.set_opacity(val))
            grp.addAction(act)
            op.addAction(act)

        a = QAction("소리 알림", m, checkable=True)
        a.setChecked(bool(self.cfg["sound_enabled"]))
        a.triggered.connect(lambda v: self.set_global("sound_enabled", bool(v)))
        m.addAction(a)

        a = QAction("POE2 창이 활성일 때만 표시", m, checkable=True)
        a.setChecked(bool(self.cfg["only_when_game_focused"]))
        a.triggered.connect(lambda v: self.set_global("only_when_game_focused", bool(v)))
        m.addAction(a)

        a = QAction("버프 없을 때 '없음' 표시", m, checkable=True)
        a.setChecked(self.cfg["missing_mode"] == "dim")
        a.triggered.connect(lambda v: self.set_global("missing_mode", "dim" if v else "hide"))
        m.addAction(a)
        m.addSeparator()

        a = QAction("디버그 기록 (로그·화면 자동 저장)", m, checkable=True)
        a.setChecked(bool(self.cfg["debug_logging"]))
        a.triggered.connect(lambda v: self.set_global("debug_logging", bool(v)))
        m.addAction(a)
        a = QAction("디버그 캡처 저장 (지금 화면)", m)
        a.triggered.connect(self.worker.request_debug_dump)
        m.addAction(a)
        a = QAction("업데이트 확인…", m)
        a.triggered.connect(lambda: self.updater.check(manual=True))
        a.setEnabled(not self._updating)
        m.addAction(a)
        a = QAction("시작할 때 업데이트 자동 확인", m, checkable=True)
        a.setChecked(bool(self.cfg["auto_update_check"]))
        a.triggered.connect(lambda v: self.set_global("auto_update_check", bool(v)))
        m.addAction(a)
        a = QAction("설정 다시 불러오기", m)
        a.triggered.connect(self.reload_all)
        m.addAction(a)
        a = QAction("종료", m)
        a.triggered.connect(self.quit)
        m.addAction(a)

    def _tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.set_edit_mode(not self.edit_mode)

    # ------------------------------------------------------------------ 동작
    def set_edit_mode(self, on: bool) -> None:
        self.edit_mode = bool(on)
        for w in self.all_windows():
            w.set_edit_mode(self.edit_mode)
        if not self.edit_mode:
            self.cfg.save()
        self._build_menu()
        self._update_visibility()

    def set_opacity(self, v: float) -> None:
        self.cfg["opacity"] = v
        for w in self.all_windows():
            w.setWindowOpacity(v)
        self.cfg.save()

    def set_global(self, key: str, value) -> None:
        self.cfg[key] = value
        self.cfg.save()
        self.worker.request_rebuild()
        self._build_menu()

    def set_buff_value(self, bid: str, path: list[str], value) -> None:
        self.cfg.update_buff(bid, path, value)
        self.cfg.save()
        self.worker.request_rebuild()
        self._build_menu()

    def toggle_buff(self, bid: str, on: bool) -> None:
        self.cfg.update_buff(bid, ["enabled"], bool(on))
        self.cfg.save()
        self.reload_all(reload_file=False)

    def delete_buff(self, bid: str) -> None:
        b = self.cfg.buff(bid)
        if not b:
            return
        if QMessageBox.question(None, "버프 삭제", f"'{b['name']}' 버프를 삭제할까요?") != QMessageBox.StandardButton.Yes:
            return
        self.cfg.remove_buff(bid)
        self.cfg.save()
        self.reload_all(reload_file=False)

    def reload_all(self, reload_file: bool = True) -> None:
        if reload_file:
            self.cfg.load()
            self.lib.reload()
        self._build_windows()
        self._build_menu()
        self.worker.request_rebuild()

    def all_windows(self) -> list:
        ws = list(self.windows.values())
        if self.load_win is not None:
            ws.append(self.load_win)
        if self.list_win is not None:
            ws.append(self.list_win)
        return ws

    def toggle_journal(self, on: bool) -> None:
        self.set_journal_value("enabled", bool(on))
        self.reload_all(reload_file=False)

    def set_journal_value(self, key: str, value) -> None:
        self.cfg["journal"][key] = value
        self.cfg.save()
        self.worker.request_rebuild()
        self._build_menu()
        self._update_visibility()

    def toggle_loading(self, on: bool) -> None:
        self.cfg["loading"]["enabled"] = bool(on)
        self.cfg.save()
        self.reload_all(reload_file=False)

    def center_loading(self) -> None:
        self.cfg["loading"]["centered"] = True
        self.cfg.save()
        self._position_loading()

    def _position_loading(self) -> None:
        if self.load_win is None:
            return
        # 버프 표시가 있는 모니터(없으면 주 모니터)의 중앙
        scr = None
        if self.windows:
            scr = next(iter(self.windows.values())).screen()
        scr = scr or self.app.primaryScreen()
        self.load_win.place(scr.geometry())

    # ---------------------------------------------------------------- 업데이트
    def on_update_checked(self, res, manual: bool) -> None:
        self.cfg["last_update_check"] = time.time()
        self.cfg.save()
        if isinstance(res, str):
            if manual:
                QMessageBox.warning(None, "업데이트 확인", f"업데이트를 확인하지 못했습니다.\n인터넷 연결을 확인하세요.\n\n{res}")
            return
        if not res.get("newer"):
            if manual:
                QMessageBox.information(None, "업데이트 확인", f"최신 버전입니다. (v{res['current']})")
            return
        self._update_info = res
        if manual:
            self._ask_update()
        else:
            self.tray.showMessage("새 버전이 있습니다", f"v{res['current']} → v{res['version']}\n이 알림을 누르거나 트레이 메뉴 → 업데이트 확인")

    def _tray_message_clicked(self) -> None:
        if self._update_info and not self._updating:
            self._ask_update()

    def _ask_update(self) -> None:
        info = self._update_info
        notes = info.get("notes") or "(변경 내용 없음)"
        if len(notes) > 900:
            notes = notes[:900] + "…"
        box = QMessageBox(QMessageBox.Icon.Question, "업데이트",
                          f"새 버전이 있습니다: v{info['current']} → v{info['version']}\n\n{notes}\n\n"
                          "지금 업데이트할까요? 설정과 학습된 데이터는 그대로 유지되고, 끝나면 자동으로 다시 실행됩니다.")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.button(QMessageBox.StandardButton.Yes).setText("업데이트")
        box.button(QMessageBox.StandardButton.No).setText("나중에")
        box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        if box.exec() == QMessageBox.StandardButton.Yes:
            self._updating = True
            self._build_menu()
            self.tray.showMessage("업데이트", f"v{info['version']} 설치를 시작합니다.")
            self.updater.apply(info)

    def on_update_applied(self, res) -> None:
        self._updating = False
        if res is True:
            logging.info("업데이트 완료 → 다시 실행")
            try:
                updater.restart_app()
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(None, "업데이트", f"업데이트는 끝났지만 자동 재실행에 실패했습니다. 직접 다시 실행해 주세요.\n{e}")
            self.quit()
        else:
            self._build_menu()
            QMessageBox.warning(None, "업데이트", f"업데이트에 실패했습니다. 기존 버전은 그대로입니다.\n\n{res}")

    def start_register(self) -> None:
        self.worker.request_frame()
        self.tray.showMessage("버프 등록", "3초 뒤 화면을 캡처합니다. 게임으로 돌아가 버프가 켜진 상태로 두세요.")
        QTimer.singleShot(3300, self._do_register)

    def _do_register(self) -> None:
        frame, info = self.worker.snapshot()
        if frame is None:
            QMessageBox.warning(None, "버프 등록", "화면 캡처 이미지가 없습니다. 잠시 후 다시 시도하세요.")
            return
        dlg = RegisterDialog(frame, int(info.get("game_height", 1080)))
        dlg.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        if dlg.exec() and dlg.result_buff:
            n = len(self.cfg["buffs"])
            scr = self.app.primaryScreen().geometry()
            buff = dict(dlg.result_buff)
            buff["overlay"] = {"x": scr.center().x() - 110, "y": int(scr.height() * 0.62) + n * 90,
                               "size": 64, "layout": "side", "show_bar": True}
            self.cfg.add_buff(buff)
            self.cfg.save()
            self.reload_all(reload_file=False)
            self.set_edit_mode(True)
            self.tray.showMessage("버프 등록", f"'{buff['name']}' 등록 완료. 오버레이를 원하는 위치로 끌어다 놓고 "
                                              "트레이 아이콘을 더블클릭하면 위치가 잠깁니다.")

    def open_label_dialog(self) -> None:
        dlg = DigitLabelDialog(self.lib)
        dlg.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        dlg.exec()

    def quit(self) -> None:
        self.cfg.save()
        self.worker.stop()
        self.worker.wait(2000)
        self.poller.stop()
        self.tray.hide()
        self.app.quit()

    # ------------------------------------------------------------------ 신호 처리
    def on_states(self, st: dict) -> None:
        self.latest = st
        for bid, w in self.windows.items():
            w.set_state(st["buffs"].get(bid))
        js = st.get("journal") or {}
        if self.jwin is not None:
            self.jwin.set_state(js, self.app.primaryScreen())
        if self.list_win is not None:
            self.list_win.set_chosen(js.get("chosen", []))
        self._update_visibility()

    def _update_visibility(self) -> None:
        only_focus = bool(self.cfg["only_when_game_focused"])
        focus_ok = self.latest.get("game_focused", False) or not only_focus
        dim = self.cfg["missing_mode"] == "dim"
        for bid, w in self.windows.items():
            s = self.latest["buffs"].get(bid) or {}
            loading_now = bool(self.latest.get("loading"))   # 로딩 화면에서는 버프 표시 숨김
            show = (self.edit_mode or w.in_preview()
                    or (focus_ok and not loading_now and (bool(s.get("active")) or dim)))
            if show and not w.isVisible():
                w.show()
            elif not show and w.isVisible():
                w.hide()
        js = self.latest.get("journal") or {}
        if self.jwin is not None:
            show = focus_ok and bool(js.get("open")) and self.jwin.has_marks()
            if show != self.jwin.isVisible():
                self.jwin.setVisible(show)
        if self.list_win is not None:
            lw2 = self.list_win
            # 선택한 룬이 0개면 숨김 (편집 모드에서만 위치 잡기용으로 보임)
            show = self.edit_mode or (focus_ok and bool(self.cfg["journal"].get("list_visible", True))
                                      and bool(js.get("chosen")) and not bool(self.latest.get("loading")))
            if show != lw2.isVisible():
                lw2.setVisible(show)
        if self.load_win is not None:
            lw = self.load_win
            show = (self.edit_mode or lw.in_preview()
                    or (focus_ok and bool(self.latest.get("loading"))))
            self._position_loading()
            if show and not lw.isVisible():
                lw.show()
            elif not show and lw.isVisible():
                lw.hide()

    def _tick(self) -> None:
        if any(w.preview_until for w in self.all_windows()):
            for w in self.all_windows():
                if w.preview_until and not w.in_preview():
                    w.preview_until = 0.0
            self._update_visibility()
        for w in self.all_windows():
            # 시간·깜빡임처럼 움직이는 표시가 있는 창만 주기적으로 다시 그림
            if w.isVisible() and (not hasattr(w, "needs_tick") or w.needs_tick()):
                w.update()

    def on_events(self, evs: list) -> None:
        snd = bool(self.cfg["sound_enabled"])
        for kind, arg in evs:
            b = self.cfg.buff(arg) if kind in ("warn", "expire", "refresh", "appear", "lost") else None
            alert = (b or {}).get("alert", {})
            if kind == "warn" and snd:
                sound.play("warn", alert.get("sound_file", ""))
            elif kind == "expire" and snd and alert.get("on_expire", True):
                sound.play("expire")
            elif kind == "learned":
                self._learned_pending.add(arg)
            elif kind == "journal_commit" and self.list_win is not None:
                self.list_win.flash("기록: " + ", ".join(arg))
            elif kind == "journal_replace" and self.list_win is not None:
                self.list_win.flash("선택 변경: " + ", ".join(arg[0]) + " → " + ", ".join(arg[1]))
            elif kind == "journal_undo" and self.list_win is not None:
                self.list_win.flash("마지막 선택 취소" + (f": {', '.join(arg)}" if arg else " (기록 없음)"))
            elif kind == "journal_reset" and self.list_win is not None:
                self.list_win.flash({"loading": "로딩 화면: 기록 초기화", "detonate": "탐험 시작: 기록 초기화"}.get(arg, "선택 기록 초기화"))
            elif kind == "debug_saved":
                self.tray.showMessage("디버그", f"캡처를 저장했습니다: {arg}")
        if self._learned_pending and time.monotonic() - self._last_learn_msg > 10:
            self._last_learn_msg = time.monotonic()
            known = " ".join(self.lib.known_digits())
            self.tray.showMessage("숫자 자동 학습",
                                  f"새로 배운 숫자: {' '.join(sorted(self._learned_pending))}\n현재 인식 가능: {known}")
            self._learned_pending.clear()

    def on_error(self, msg: str) -> None:
        logging.error(msg)
        self.tray.showMessage("오류", msg[-300:], QSystemTrayIcon.MessageIcon.Warning)


def main() -> None:
    if not acquire_single_instance(wait_seconds=15.0 if "--after-update" in sys.argv else 0.0):
        message_box("이미 실행 중입니다.\n작업 표시줄 오른쪽 트레이(^ 안쪽)에서 아이콘을 찾아 보세요.")
        return
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.critical(None, "POE2 Buff Aura", "시스템 트레이를 사용할 수 없습니다.")
        return
    try:
        _app_ref = BuffAuraApp(app)  # noqa: F841  (가비지 컬렉션 방지)
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        logging.error(err)
        message_box("시작 중 오류가 발생했습니다.\n\n" + err[-900:])
        return
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
