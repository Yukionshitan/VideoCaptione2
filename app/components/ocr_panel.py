"""Inline, per-video MangaOCR controls. No ML imports in the GUI."""
from PyQt5.QtCore import QProcess, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFormLayout, QHBoxLayout, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)
from qfluentwidgets import BodyLabel, CaptionLabel, CardWidget, ComboBox, LineEdit, PushButton, Slider

from app.config import BIN_PATH
from scripts.ocr_layout import OcrOptions


class RegionPreview(QWidget):
    selected = pyqtSignal(tuple)

    def __init__(self, parent):
        super().__init__(parent)
        self.image = QPixmap()
        self.box = (0., 0., 1., 1.)
        self.anchor = None
        self.setMinimumHeight(155)
        self.setMaximumHeight(420)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("在画面上拖动框选字幕范围，包含两行字幕和少量边距")

    def frame_rect(self):
        if self.image.isNull():
            return QRectF()
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                      size.width(), size.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#17202b"))
        area = self.frame_rect()
        if area.isEmpty():
            painter.setPen(QColor("#d0d9e5"))
            painter.drawText(self.rect(), Qt.AlignCenter, "视频预览")
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(area.toRect(), self.image)
        x, y, right, bottom = self.box
        rect = QRectF(area.left() + x * area.width(), area.top() + y * area.height(),
                      (right-x) * area.width(), (bottom-y) * area.height())
        if self.box != (0., 0., 1., 1.):
            painter.save()
            painter.setClipRegion(self.visibleRegion().subtracted(
                self.visibleRegion().intersected(rect.toRect())))
            painter.fillRect(area, QColor(0, 0, 0, 112))
            painter.restore()
            painter.setPen(QPen(QColor("#4dd7ff"), 2))
            painter.drawRect(rect.adjusted(1, 1, -1, -1))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.frame_rect().contains(event.localPos()):
            self.anchor = event.localPos()
            self.previous = self.box

    def mouseMoveEvent(self, event):
        if self.anchor is None:
            return
        area = self.frame_rect()
        if area.isEmpty():
            return
        rect = QRectF(self.anchor, event.localPos()).normalized().intersected(area)
        self.box = tuple(max(0., min(1., v)) for v in (
            (rect.left()-area.left())/area.width(), (rect.top()-area.top())/area.height(),
            (rect.right()-area.left())/area.width(), (rect.bottom()-area.top())/area.height()))
        self.update()

    def mouseReleaseEvent(self, event):
        if self.anchor is None:
            return
        self.mouseMoveEvent(event)
        self.anchor = None
        try:
            OcrOptions(region="custom", box=self.box)
        except ValueError:
            self.box = self.previous
            self.update()
            return
        self.selected.emit(self.box)


class OcrPanel(CardWidget):
    REGIONS = ("auto", "bottom", "center", "left", "top", "custom", "legacy")
    STYLES = ("auto", "light", "dark")

    def __init__(self, parent):
        super().__init__(parent)
        self.media = None
        self.process = None
        self.custom = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._seek)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea {border: none; background: transparent;}")
        scroll.viewport().setAutoFillBackground(False)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        content.setAutoFillBackground(False)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(BodyLabel("日文硬字幕 · MangaOCR"))
        self.device = CaptionLabel("")
        self.device.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.device.setWordWrap(True)
        heading.addWidget(self.device, 1)
        layout.addLayout(heading)
        body = QHBoxLayout()
        body.setSpacing(16)
        left = QVBoxLayout()
        self.preview = RegionPreview(self)
        self.preview.selected.connect(self._selected)
        left.addWidget(self.preview, 1)
        controls = QHBoxLayout()
        self.position = Slider(Qt.Horizontal, self)
        self.position.setRange(0, 0)
        self._resetting = False
        self.position.valueChanged.connect(self._moved)
        self.time = CaptionLabel("00:00")
        controls.addWidget(self.position, 1)
        controls.addWidget(self.time)
        left.addLayout(controls)
        body.addLayout(left, 3)
        right = QVBoxLayout()
        form = QFormLayout()
        form.setVerticalSpacing(9)
        self.region = ComboBox(self)
        self.region.addItems(["全画面自动", "底部", "底部居中", "底部靠左", "顶部", "手动框选", "经典左下 · 720p 版式"])
        self.style = ComboBox(self)
        self.style.addItems(["自动判断", "亮字 / 黑边", "暗字 / 白边"])
        self.lines = ComboBox(self)
        self.lines.addItems(["自动 · 最多两行", "仅单行"])
        for title, field in (("区域", self.region), ("样式", self.style), ("行数", self.lines)):
            field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            form.addRow(CaptionLabel(title), field)
            field.currentIndexChanged.connect(self._changed)
        right.addLayout(form)
        self.try_button = PushButton("试识别 8 秒", self)
        right.addWidget(self.try_button)
        right.addStretch()
        body.addLayout(right, 2)
        layout.addLayout(body, 1)
        self.result = BodyLabel("")
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.PlainText)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.result)
        model_row = QHBoxLayout()
        model_row.addWidget(CaptionLabel("本地模型目录"))
        self.path = LineEdit(self)
        self.path.setPlaceholderText("MangaOCR 模型文件夹")
        model_row.addWidget(self.path, 1)
        layout.addLayout(model_row)
        self.set_media(None)

    def _selected(self, box):
        self.custom = box
        self.region.setCurrentIndex(self.REGIONS.index("custom"))
        self._changed()

    def _changed(self):
        self.result.setToolTip("")
        region = self.REGIONS[self.region.currentIndex()]
        for field in (self.lines, self.style):
            field.setEnabled(region != "legacy")
        if region == "custom":
            self.preview.box = self.custom or (0., 0., 1., 1.)
        else:
            bounds = OcrOptions(region=region).bounds(1280, 720)
            self.preview.box = tuple(v/s for v, s in zip(bounds, (1280, 720, 1280, 720)))
        self.preview.update()
        self.result.setText("拖动时间条定位，在画面上框选字幕。试识别不会保存文件。"
                            if region != "legacy" else "经典模式沿用原 720p 左下白描边双行布局，按画面比例缩放。")

    def settings(self, trial=False):
        region = self.REGIONS[self.region.currentIndex()]
        if region == "custom" and not self.custom:
            raise ValueError("请先在预览画面上拖动框选字幕区域")
        return OcrOptions(region=region, box=self.custom if region == "custom" else (0., 0., 1., 1.),
                          style="dark" if region == "legacy" else self.STYLES[self.style.currentIndex()],
                          lines=2 if region == "legacy" else 2 - self.lines.currentIndex(),
                          preview_ms=self.start_ms() if trial else None)

    def start_ms(self):
        return self.position.value()

    def set_media(self, info):
        if info is not None and info is self.media:
            return
        self.stop()
        self.media = info
        self.custom = None
        self.preview.anchor = None
        self.region.setCurrentIndex(0)
        self.style.setCurrentIndex(0)
        self.lines.setCurrentIndex(0)
        self.preview.image = QPixmap(getattr(info, "thumbnail_path", "") or "")
        # Allow Slider's own valueChanged handler to position its handle.
        self._resetting = True
        duration = getattr(info, "duration_seconds", 0) or 0
        total_ms = min(2**31 - 1, max(0, round(duration * 1000)))
        self.position.setRange(0, max(0, total_ms - 250))
        self.position.setValue(round(total_ms * .3))
        self.position.setSingleStep(1000)
        self._resetting = False
        self._set_time()
        self.position.setEnabled(bool(duration and getattr(info, "width", 0)))
        self.try_button.setEnabled(bool(getattr(info, "width", 0)))
        self._changed()

    def _set_time(self):
        seconds = self.start_ms() // 1000
        self.time.setText(f"{seconds//60:02d}:{seconds%60:02d}")

    def _moved(self):
        if self._resetting:
            return
        self._set_time()
        self.stop()
        self.preview.image = QPixmap()
        self.preview.update()
        self.result.setToolTip("")
        self.result.setText("正在读取预览帧…")
        self.timer.start(220)

    def _seek(self):
        if not self.media or not self.isVisible():
            return
        process = self.process = QProcess(self)
        process.finished.connect(self._frame_ready)
        process.errorOccurred.connect(self._frame_error)
        process.start(str(BIN_PATH / "ffmpeg.exe"), [
            "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{self.start_ms()/1000:.3f}",
            "-threads", "1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", self.media.file_path,
            "-map", "0:V:0", "-frames:v", "1", "-vf",
            "scale_cuda=960:540:force_original_aspect_ratio=decrease:format=nv12,hwdownload,format=nv12",
            "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"])

    def _frame_error(self, code):
        if code == QProcess.FailedToStart:
            self._frame_ready()

    def _frame_ready(self, *args):
        process = self.sender()
        if process is not self.process:
            return
        self.process = None
        raw = bytes(process.readAllStandardOutput())
        process.deleteLater()
        if self.preview.image.loadFromData(raw):
            self.preview.update()
            self._changed()
        else:
            self.result.setText("此位置无法读取 GPU 预览帧。请尝试其他时间或检查 NVDEC 支持。")

    def stop(self):
        self.timer.stop()
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.waitForFinished(1000)
            process.deleteLater()
