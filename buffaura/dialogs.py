"""버프 등록 / 숫자 라벨링 대화상자."""
from __future__ import annotations

import glob
import os
import shutil
import time

import cv2

from .imgio import imread, imwrite
import numpy as np
from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtGui import QImage, QPixmap, QRegularExpressionValidator
from PyQt6.QtCore import QRegularExpression
from PyQt6.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                             QMessageBox, QPushButton, QRubberBand, QScrollArea, QVBoxLayout, QWidget)

from .config import ASSETS_DIR
from .glyphs import DigitLibrary

TEMPLATE_MARGIN = 0.12   # 아이콘 테두리(지속시간 막대 등 변하는 부분)를 빼고 안쪽만 매칭


def to_pixmap(bgr: np.ndarray, zoom: float = 1.0) -> QPixmap:
    if zoom != 1.0:
        bgr = cv2.resize(bgr, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class _SelectLabel(QLabel):
    def __init__(self, on_select):
        super().__init__()
        self._band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self._origin: QPoint | None = None
        self._on_select = on_select
        self.setCursor(Qt.CursorShape.CrossCursor)

    def mousePressEvent(self, ev):  # noqa: N802
        self._origin = ev.position().toPoint()
        self._band.setGeometry(QRect(self._origin, QSize()))
        self._band.show()

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._origin is not None:
            self._band.setGeometry(QRect(self._origin, ev.position().toPoint()).normalized())

    def mouseReleaseEvent(self, ev):  # noqa: N802
        if self._origin is not None:
            r = QRect(self._origin, ev.position().toPoint()).normalized()
            self._origin = None
            self._on_select(r)


class RegisterDialog(QDialog):
    """캡처한 버프창 이미지에서 아이콘을 드래그로 선택해 등록."""

    ZOOM = 2

    def __init__(self, frame: np.ndarray, game_height: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("버프 아이콘 등록")
        self.frame = frame
        self.game_height = game_height
        self.sel: tuple[int, int, int, int] | None = None
        self.result_buff: dict | None = None

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("등록할 버프 아이콘의 테두리를 꼭 맞게 드래그하세요. (아래 숫자 부분은 제외)"))
        self.view = _SelectLabel(self._on_select)
        self.view.setPixmap(to_pixmap(frame, self.ZOOM))
        sc = QScrollArea()
        sc.setWidget(self.view)
        sc.setMinimumSize(min(1400, frame.shape[1] * self.ZOOM + 30), min(500, frame.shape[0] * self.ZOOM + 30))
        lay.addWidget(sc)

        row = QHBoxLayout()
        self.preview = QLabel("선택 영역 미리보기")
        self.preview.setFixedSize(130, 130)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("background:#222;color:#aaa;")
        row.addWidget(self.preview)
        form = QVBoxLayout()
        form.addWidget(QLabel("버프 이름"))
        self.name = QLineEdit()
        self.name.setPlaceholderText("예: 서리 보호막")
        form.addWidget(self.name)
        self.info = QLabel("")
        form.addWidget(self.info)
        form.addStretch(1)
        row.addLayout(form, 1)
        lay.addLayout(row)

        btns = QHBoxLayout()
        btns.addStretch(1)
        ok = QPushButton("저장")
        ok.setDefault(True)
        ok.clicked.connect(self._save)
        cancel = QPushButton("취소")
        cancel.clicked.connect(self.reject)
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)

    def _on_select(self, r: QRect) -> None:
        x, y = r.x() // self.ZOOM, r.y() // self.ZOOM
        w, h = r.width() // self.ZOOM, r.height() // self.ZOOM
        H, W = self.frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w < 12 or h < 12:
            self.info.setText("선택 영역이 너무 작습니다.")
            self.sel = None
            return
        self.sel = (x, y, w, h)
        crop = self.frame[y:y + h, x:x + w]
        self.preview.setPixmap(to_pixmap(crop).scaled(124, 124, Qt.AspectRatioMode.KeepAspectRatio,
                                                      Qt.TransformationMode.SmoothTransformation))
        self.info.setText(f"{w} x {h} px")

    def _save(self) -> None:
        if self.sel is None:
            QMessageBox.warning(self, "버프 등록", "아이콘 영역을 먼저 드래그해서 선택하세요.")
            return
        name = self.name.text().strip() or "새 버프"
        x, y, w, h = self.sel
        mx, my = round(w * TEMPLATE_MARGIN), round(h * TEMPLATE_MARGIN)
        display = self.frame[y:y + h, x:x + w].copy()
        tpl = self.frame[y + my:y + h - my, x + mx:x + w - mx].copy()
        bid = f"buff_{int(time.time())}"
        tdir = os.path.join(ASSETS_DIR, "templates")
        os.makedirs(tdir, exist_ok=True)
        imwrite(os.path.join(tdir, f"{bid}.png"), tpl)
        imwrite(os.path.join(tdir, f"{bid}_display.png"), display)
        self.result_buff = {
            "id": bid,
            "name": name,
            "template": f"templates/{bid}.png",
            "display_icon": f"templates/{bid}_display.png",
            "ref_height": int(self.game_height),
        }
        self.accept()


class DigitLabelDialog(QDialog):
    """자동 학습이 안 된 숫자 이미지를 직접 지정."""

    def __init__(self, lib: DigitLibrary, parent=None):
        super().__init__(parent)
        self.lib = lib
        self.setWindowTitle("타이머 숫자 학습")
        self.edits: list[tuple[str, QLineEdit]] = []
        lay = QVBoxLayout(self)
        counts = lib.count()
        status = "  ".join(f"{d}:{counts[d]}" for d in "0123456789")
        lay.addWidget(QLabel(f"숫자별 샘플 수  —  {status}"))
        lay.addWidget(QLabel("아래 글자가 어떤 숫자인지 입력하세요. (모르면 비워두기, 숫자가 아니면 x)"))

        files = sorted(glob.glob(os.path.join(lib.root, "_unknown", "*.png")))[:80]
        grid_w = QWidget()
        grid = QGridLayout(grid_w)
        validator = QRegularExpressionValidator(QRegularExpression("[0-9xX]?"))
        for i, f in enumerate(files):
            img = imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            lbl = QLabel()
            lbl.setPixmap(to_pixmap(img, max(1.0, 48 / max(1, img.shape[0]))))
            e = QLineEdit()
            e.setMaxLength(1)
            e.setFixedWidth(32)
            e.setValidator(validator)
            cell = QVBoxLayout()
            cell.addWidget(lbl, alignment=Qt.AlignmentFlag.AlignCenter)
            cell.addWidget(e, alignment=Qt.AlignmentFlag.AlignCenter)
            box = QWidget()
            box.setLayout(cell)
            grid.addWidget(box, i // 10, i % 10)
            self.edits.append((f, e))
        if not files:
            grid.addWidget(QLabel("미확인 숫자가 없습니다. 버프를 켠 상태로 잠시 플레이하면 자동으로 모입니다."), 0, 0)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(grid_w)
        sc.setMinimumSize(640, 300)
        lay.addWidget(sc)

        row = QHBoxLayout()
        clear = QPushButton("미확인 목록 비우기")
        clear.clicked.connect(self._clear)
        row.addWidget(clear)
        row.addStretch(1)
        save = QPushButton("저장")
        save.clicked.connect(self._save)
        row.addWidget(save)
        close = QPushButton("닫기")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        lay.addLayout(row)

    def _save(self) -> None:
        n = 0
        for f, e in self.edits:
            t = e.text().strip().lower()
            if not t:
                continue
            if t == "x":
                os.remove(f)
                continue
            dst = os.path.join(self.lib.root, t)
            os.makedirs(dst, exist_ok=True)
            shutil.move(f, os.path.join(dst, "manual_" + os.path.basename(f)))
            n += 1
        self.lib.reload()
        QMessageBox.information(self, "숫자 학습", f"{n}개 저장했습니다.")
        self.accept()

    def _clear(self) -> None:
        for f in glob.glob(os.path.join(self.lib.root, "_unknown", "*.png")):
            os.remove(f)
        self.lib.reload()
        self.accept()
