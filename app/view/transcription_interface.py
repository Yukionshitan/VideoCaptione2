# -*- coding: utf-8 -*-

import datetime
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from PyQt5.QtCore import *
from PyQt5.QtGui import QColor, QFont, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    IndeterminateProgressRing,
    PrimaryPushButton,
    ProgressRing,
    PushButton,
    RoundMenu,
    TransparentDropDownPushButton,
    TransparentToolButton,
    setCustomStyleSheet,
    setFont,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.ocr_panel import OcrPanel
from app.components.LanguageSettingDialog import LanguageSettingDialog
from app.components.page_style import (
    CONTROL_HEIGHT,
    DesignTokens,
    PageHeader,
    TaskErrorBar,
    RADIUS_MD,
    RADIUS_SM,
    _connect_theme_listener,
    apply_page_font,
    mono_font,
    rgba_css,
)
from app.components.transcription_setting_card import TranscriptionSettingCard
from app.core.entities import (
    SupportedAudioFormats,
    SupportedVideoFormats,
    TranscribeModelEnum,
    TranscribeTask,
    VideoInfo,
)
from app.core.task_factory import TaskFactory
from app.thread.transcript_thread import TranscriptThread
from app.thread.video_info_thread import VideoInfoThread

OCR_LABEL = "硬字幕 OCR"


class VideoInfoCard(CardWidget):
    """Compact horizontal media bar with thumbnail, metadata, live progress, and inline actions."""

    finished = pyqtSignal(TranscribeTask)
    processing_changed = pyqtSignal(bool)
    select_file_requested = pyqtSignal()

    IDLE_HEIGHT = 78
    ACTIVE_HEIGHT = 110

    def __init__(self, parent=None):
        super().__init__(parent)
        self.host_busy_reason = None
        self.ocr_job = None
        self.task = None
        self.video_info = None
        self.transcription_interface = parent
        self.setup_ui()
        self.setup_signals()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def setup_ui(self):
        self.setFixedHeight(self.IDLE_HEIGHT)
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(14, 10, 14, 10)
        self.layout.setSpacing(14)

        self.setup_thumbnail()
        self.setup_info_layout()
        self.setup_button_layout()

    def setup_thumbnail(self):
        self.video_thumbnail = QLabel(self)
        self.video_thumbnail.setFixedSize(96, 54)
        self.video_thumbnail.setAlignment(Qt.AlignCenter)
        self.video_thumbnail.setCursor(Qt.PointingHandCursor)
        self.video_thumbnail.setToolTip(self.tr("点击选择视频或音频文件"))
        self._set_placeholder_thumbnail()
        self.layout.addWidget(self.video_thumbnail, 0, Qt.AlignVCenter)

    def _set_placeholder_thumbnail(self):
        self.video_thumbnail.setPixmap(
            FluentIcon.VIDEO.colored(QColor("#7d8794"), QColor("#98a2b0")).icon().pixmap(26, 26)
        )

    def setup_info_layout(self):
        self.info_layout = QVBoxLayout()
        self.info_layout.setContentsMargins(0, 2, 0, 2)
        self.info_layout.setSpacing(5)

        self.video_title = BodyLabel(self.tr("选择或拖入音视频文件以开始转录"), self)
        setFont(self.video_title, 14, QFont.DemiBold)
        self.video_title.setWordWrap(False)
        self.video_title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.info_layout.addWidget(self.video_title)

        self.details_layout = QHBoxLayout()
        self.details_layout.setContentsMargins(0, 0, 0, 0)
        self.details_layout.setSpacing(8)

        self.empty_hint_label = CaptionLabel(
            self.tr("支持 MP4 · MKV · MOV · MP3 · WAV · FLAC，点击选择或直接拖入"), self
        )
        self.empty_hint_label.setFont(mono_font(11))
        self.empty_hint_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.details_layout.addWidget(self.empty_hint_label, 1)

        self.resolution_info = self._create_meta_chip(self.tr("画质"))
        self.file_size_info = self._create_meta_chip(self.tr("文件大小"))
        self.duration_info = self._create_meta_chip(self.tr("时长"))
        for chip in (self.resolution_info, self.file_size_info, self.duration_info):
            chip.hide()
            self.details_layout.addWidget(chip)
        self.details_layout.addStretch(1)
        self.info_layout.addLayout(self.details_layout)

        self.setup_progress_layout()
        self.layout.addLayout(self.info_layout, 1)

    def _create_meta_chip(self, text: str) -> CaptionLabel:
        label = CaptionLabel(text, self)
        label.setFont(mono_font(11))
        label.setFixedHeight(22)
        label.setAlignment(Qt.AlignCenter)
        return label

    def setup_progress_layout(self):
        self.progress_widget = QWidget(self)
        progress_layout = QHBoxLayout(self.progress_widget)
        progress_layout.setContentsMargins(0, 2, 0, 0)
        progress_layout.setSpacing(8)

        self.progress_ring = ProgressRing(self.progress_widget)
        self.progress_ring.setFixedSize(18, 18)
        self.progress_ring.setStrokeWidth(3)
        self.busy_ring = IndeterminateProgressRing(self.progress_widget, start=False)
        self.busy_ring.setFixedSize(18, 18)
        self.busy_ring.setStrokeWidth(3)
        self.busy_ring.hide()

        self.progress_label = BodyLabel("0%", self.progress_widget)
        self.progress_label.setFont(mono_font(12, QFont.Medium))
        self.progress_label.setToolTip(self.tr("显示人声分离或语音识别的当前阶段进度"))
        self.progress_label.setMinimumWidth(
            self.progress_label.fontMetrics().horizontalAdvance("100%")
        )
        self.progress_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

        self.progress_status = BodyLabel("", self.progress_widget)
        setFont(self.progress_status, 12)
        self.progress_status.setWordWrap(True)
        self.progress_status.setMaximumHeight(self.progress_status.fontMetrics().lineSpacing() * 2)
        self.progress_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        self.progress_elapsed = CaptionLabel("", self.progress_widget)
        self.progress_elapsed.setFont(mono_font(11))
        self.progress_elapsed.setToolTip(self.tr("本次任务已用时，包含音频提取和初始化"))
        self.progress_elapsed.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

        self._progress_started_at = None
        self.progress_timer = QTimer(self)
        self.progress_timer.setInterval(1000)
        self.progress_timer.timeout.connect(self._update_progress_elapsed)

        progress_layout.addWidget(self.progress_ring)
        progress_layout.addWidget(self.busy_ring)
        progress_layout.addWidget(self.progress_label)
        progress_layout.addWidget(self.progress_status, 1)
        progress_layout.addWidget(self.progress_elapsed)
        self.info_layout.addWidget(self.progress_widget)
        self.progress_widget.hide()
        self.task_error = TaskErrorBar(self)
        self.info_layout.addWidget(self.task_error)

    def setup_button_layout(self):
        self.button_layout = QHBoxLayout()
        self.button_layout.setContentsMargins(0, 0, 0, 0)
        self.button_layout.setSpacing(6)

        self.open_file_button = PushButton(FluentIcon.FOLDER_ADD, self.tr("选择文件"), self)
        self.open_file_button.setFixedHeight(34)
        setFont(self.open_file_button, 12)
        self.open_file_button.setToolTip(self.tr("选择本地视频或音频文件"))

        self.open_folder_button = TransparentToolButton(FluentIcon.FOLDER, self)
        self.open_folder_button.setFixedSize(34, 34)
        self.open_folder_button.setToolTip(self.tr("打开输出文件夹"))

        self.start_button = PrimaryPushButton(FluentIcon.PLAY, self.tr("开始转录"), self)
        self.start_button.setFixedHeight(34)
        self.start_button.setMinimumWidth(98)
        setFont(self.start_button, 12)
        self.start_button.setDisabled(True)

        self.button_layout.addWidget(self.open_file_button)
        self.button_layout.addWidget(self.open_folder_button)
        self.button_layout.addWidget(self.start_button)
        self.cancel_button = PushButton(FluentIcon.CLOSE, self.tr("取消转录"), self)
        self.cancel_button.setFixedHeight(34)
        self.cancel_button.hide()
        self.button_layout.addWidget(self.cancel_button)
        self.layout.addLayout(self.button_layout)

    def _apply_theme_style(self):
        thumb_bg = rgba_css(DesignTokens.surface_subtle())
        thumb_border = rgba_css(DesignTokens.border_subtle())
        self.video_thumbnail.setStyleSheet(
            f"background-color: {thumb_bg};"
            f"border: 1px solid {thumb_border};"
            f"border-radius: {RADIUS_SM}px;"
        )
        chip_bg = rgba_css(DesignTokens.surface_subtle())
        chip_border = rgba_css(DesignTokens.border_subtle())
        chip_text = rgba_css(DesignTokens.text_muted())
        chip_qss = (
            f"QLabel {{"
            f"  background-color: {chip_bg};"
            f"  border: 1px solid {chip_border};"
            f"  border-radius: 5px;"
            f"  color: {chip_text};"
            f"  padding: 0px 8px;"
            f"}}"
        )
        for chip in (self.resolution_info, self.file_size_info, self.duration_info):
            chip.setStyleSheet(chip_qss)
        self.empty_hint_label.setStyleSheet(f"color: {chip_text};")
        self.progress_elapsed.setStyleSheet(f"color: {chip_text};")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            child = self.childAt(event.pos())
            if child not in (self.open_file_button, self.open_folder_button, self.start_button, self.cancel_button):
                if not (self.transcription_interface and getattr(self.transcription_interface, "is_processing", False)):
                    if self.video_info is None or child is self.video_thumbnail:
                        self.select_file_requested.emit()
        super().mouseReleaseEvent(event)

    def update_info(self, video_info: VideoInfo):
        """更新视频信息显示"""
        if not self.transcription_interface or not self.transcription_interface.is_processing:
            self.reset_ui()
        self.video_info = video_info

        self.video_title.setText(video_info.file_name.rsplit(".", 1)[0])
        self.video_title.setToolTip(video_info.file_path)
        self.empty_hint_label.hide()
        for chip in (self.resolution_info, self.file_size_info, self.duration_info):
            chip.show()
        if video_info.width and video_info.height:
            self.resolution_info.setText(self.tr("画质: ") + f"{video_info.width}x{video_info.height}")
        else:
            rate = f" · {video_info.audio_sampling_rate} Hz" if video_info.audio_sampling_rate else ""
            self.resolution_info.setText(self.tr("音频: ") + video_info.audio_codec.upper() + rate)
        file_size_mb = os.path.getsize(video_info.file_path) / 1024 / 1024
        self.file_size_info.setText(self.tr("大小: ") + f"{file_size_mb:.1f} MB")
        duration = datetime.timedelta(seconds=int(video_info.duration_seconds))
        self.duration_info.setText(self.tr("时长: ") + f"{duration}")
        self.open_file_button.setText(self.tr("更换文件"))
        if self.transcription_interface and self.transcription_interface.is_processing:
            self.start_button.setEnabled(False)
        else:
            self.start_button.setEnabled(True)
        self.update_thumbnail(video_info.thumbnail_path)

    def update_thumbnail(self, thumbnail_path):
        """更新视频缩略图"""
        if not Path(thumbnail_path).is_file():
            self.video_thumbnail.setPixmap(
                FluentIcon.MUSIC.colored(QColor("#7d8794"), QColor("#98a2b0")).icon().pixmap(26, 26)
            )
            return

        pixmap = QPixmap(str(thumbnail_path)).scaled(
            self.video_thumbnail.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_thumbnail.setPixmap(pixmap)

    def setup_signals(self):
        self.start_button.clicked.connect(self.on_start_button_clicked)
        self.cancel_button.clicked.connect(self.cancel_transcription)
        self.open_folder_button.clicked.connect(self.on_open_folder_clicked)
        self.open_file_button.clicked.connect(self.select_file_requested.emit)

    def show_language_settings(self):
        """显示语言设置对话框"""
        dialog = LanguageSettingDialog(self.window())
        if dialog.exec_():
            return True
        return False

    def on_start_button_clicked(self):
        """开始转录按钮点击事件"""
        if not getattr(self.transcription_interface, "use_ocr", False) and self.task and not self.task.need_next_task:
            need_language_settings = cfg.transcribe_model.value in [
                TranscribeModelEnum.WHISPER_CPP,
                TranscribeModelEnum.WHISPER_API,
                TranscribeModelEnum.FASTER_WHISPER,
            ]
            if need_language_settings and not self.show_language_settings():
                return
        self.start_transcription()

    def on_open_folder_clicked(self):
        """打开文件夹按钮点击事件"""
        if self.task and self.task.output_path:
            original_subtitle_save_path = Path(self.task.output_path)
            target_dir = str(
                original_subtitle_save_path.parent
                if original_subtitle_save_path.exists()
                else Path(self.task.file_path).parent
            )
            if sys.platform == "win32":
                os.startfile(target_dir)
            elif sys.platform == "darwin":
                subprocess.run(["open", target_dir])
            else:
                subprocess.run(["xdg-open", target_dir])
        else:
            InfoBar.warning(
                self.tr("警告"),
                self.tr("没有可用的字幕文件夹"),
                duration=2000,
                parent=self,
            )

    def start_transcription(self, need_create_task=True, *, trial=False):
        """开始转录过程"""
        if self.transcription_interface.is_processing:
            return
        if self.host_busy_reason:
            path = getattr(self.video_info, "file_path", None) if need_create_task else getattr(self.task, "file_path", None)
            reason = self.host_busy_reason(media_path=path)
            if reason:
                InfoBar.warning(self.tr("任务处理中"), reason, duration=3500, parent=self)
                return
        self.transcription_interface.is_processing = True
        self.processing_changed.emit(True)
        self.task_error.clear()
        self._cancelling = False
        self.cancel_button.show()
        self.cancel_button.setEnabled(True)
        self._progress_started_at = time.monotonic()
        self._update_progress_elapsed()
        self.progress_timer.start()
        self.progress_ring.resume()
        self.on_transcript_progress(0, self.tr("准备转录"))
        self.start_button.setText(self.tr("转录中"))
        self.start_button.setEnabled(False)
        self.start_button.hide()

        try:
            if getattr(self.transcription_interface, "use_ocr", False):
                self.start_ocr(need_create_task, trial=trial)
                return
            if need_create_task:
                if self.video_info is None:
                    raise ValueError(self.tr("请先加载媒体文件"))
                prev_task = self.task
                same_file = bool(
                    prev_task is not None
                    and prev_task.file_path
                    and os.path.normcase(os.path.abspath(prev_task.file_path))
                    == os.path.normcase(os.path.abspath(self.video_info.file_path))
                )
                # A speech retry can reuse speech settings and its destination.
                # A previous OCR run always requests review, even in manual mode.
                if same_file and not getattr(prev_task, "use_ocr", False):
                    refreshed = TaskFactory.create_transcribe_task(
                        self.video_info.file_path,
                        need_next_task=bool(prev_task.need_next_task),
                        downloaded_subtitle_path=getattr(prev_task, "downloaded_subtitle_path", None),
                    )
                    if prev_task.output_path:
                        refreshed.output_path = prev_task.output_path
                    self.task = refreshed
                else:
                    self.task = TaskFactory.create_transcribe_task(self.video_info.file_path)
                if self.transcription_interface is not None:
                    self.transcription_interface.task = self.task
            self.transcript_thread = TranscriptThread(self.task)
            self.transcript_thread.finished.connect(self.on_transcript_finished)
            self.transcript_thread.progress.connect(self.on_transcript_progress)
            self.transcript_thread.error.connect(self.on_transcript_error)
            self.transcript_thread.cancelled.connect(self.on_transcript_cancelled)
            self.transcript_thread.start()
        except Exception as error:
            self.on_transcript_error(str(error))

    def start_ocr(self, manual, *, trial=False):
        from scripts.ocr_app import OcrJob

        page = self.transcription_interface
        page.ocr_card.stop()
        options = page.ocr_card.settings(trial)
        task = self.task
        if manual:
            if not self.video_info:
                raise ValueError("请先加载视频")
            task = TranscribeTask(file_path=self.video_info.file_path, use_ocr=True, need_next_task=True)
            if not trial:
                self.task = page.task = task
        page.ocr_device.setText("正在初始化 NVIDIA GPU…")
        page.ocr_card.result.setToolTip("")
        page.ocr_card.result.setText("试识别中…" if trial else "识别完成后进入原文核查")
        self.ocr_job = OcrJob(task, page.ocr_path.text().strip(), self, options=options)
        self.ocr_job.previewed.connect(self.on_ocr_preview)
        self.ocr_job.progress.connect(self.on_transcript_progress)
        self.ocr_job.detail.connect(page.ocr_device.setText)
        self.ocr_job.completed.connect(self.on_transcript_finished)
        self.ocr_job.cancelled.connect(self.on_transcript_cancelled)
        self.ocr_job.error.connect(self.on_transcript_error)
        if not manual and self.video_info is None and page.video_info_thread is not None:
            self.on_transcript_progress(0, "正在读取视频信息")
            return
        self.launch_ocr()

    def on_ocr_preview(self, rows):
        panel = self.transcription_interface.ocr_card
        self._finish_transcription(self.tr("开始转录"))
        self.on_transcript_progress(100, "试识别完成 · 未保存")
        if not rows:
            panel.device.setText("未找到字幕")
            panel.result.setText("此片段未读出字幕。请调整时间、区域或文字样式后重试。")
            return
        result = "  /  ".join(row["text"].replace("\n", " ") for row in rows)
        panel.result.setText(result[:180] + ("…" if len(result) > 180 else ""))
        panel.result.setToolTip(result)

    def launch_ocr(self):
        info = self.video_info
        if not info or Path(info.file_path).absolute() != Path(self.ocr_job.task.file_path).absolute():
            self.ocr_job.fail("视频信息与当前任务不匹配，请重新选择视频")
            return
        if not info.width or not info.height:
            self.ocr_job.fail("硬字幕 OCR 需要视频画面。音频文件请切换到语音引擎")
            return
        self.ocr_job.duration = info.duration_seconds or 0
        self.ocr_job.start()

    def on_transcript_progress(self, value, message):
        """更新转录进度"""
        if getattr(self, "_cancelling", False):
            return
        value = max(0, min(int(value), 100))
        prefix = re.match(r"^\s*(\d{1,3})(?:\.\d+)?\s*%\s*", message)
        status = message[prefix.end():] if prefix else message
        if value == 0 and prefix:
            value = min(int(prefix.group(1)), 100)
        reviewing = value == 99 and ("复查" in status or "复转写" in status)
        preparing = value == 0 and not prefix
        self._set_progress_busy(preparing or reviewing)
        self.progress_label.setText("复查中" if reviewing else ("—" if preparing else f"{value}%"))
        self.progress_status.setText(status)
        self.progress_status.setToolTip(status)
        self.progress_ring.setValue(value)
        if self.progress_widget.isHidden():
            self.setFixedHeight(self.ACTIVE_HEIGHT)
            self.progress_widget.show()

    def _set_progress_busy(self, busy):
        self.progress_ring.setVisible(not busy)
        if busy:
            if self.busy_ring.isHidden():
                self.busy_ring.start()
            self.busy_ring.show()
        else:
            self.busy_ring.stop()
            self.busy_ring.hide()

    def _update_progress_elapsed(self):
        if self._progress_started_at is None:
            return
        elapsed = max(0, int(time.monotonic() - self._progress_started_at))
        minutes, seconds = divmod(elapsed, 60)
        hours, minutes = divmod(minutes, 60)
        self.progress_elapsed.setText(
            self.tr("已用时 {0}").format(f"{hours:02d}:{minutes:02d}:{seconds:02d}")
        )

    def _stop_progress_tracking(self):
        self._update_progress_elapsed()
        self.progress_timer.stop()
        self._progress_started_at = None
        self._set_progress_busy(False)

    def _finish_transcription(self, label):
        self.ocr_job = None
        self._cancelling = False
        self._stop_progress_tracking()
        self.transcription_interface.is_processing = False
        self.processing_changed.emit(False)
        self.start_button.setEnabled(self.video_info is not None or not getattr(self.task, "use_ocr", False))
        self.start_button.setText(label)
        self.start_button.show()
        self.cancel_button.hide()

    def cancel_transcription(self):
        if self.transcription_interface.is_processing and not self._cancelling:
            self._cancelling = True
            self.cancel_button.setEnabled(False)
            self.progress_status.setText(self.tr("正在取消转录"))
            if self.ocr_job is not None:
                self.ocr_job.stop()
            else:
                self.transcript_thread.stop()

    def on_transcript_cancelled(self):
        if self.ocr_job is not None:
            self.transcription_interface.ocr_card.result.clear()
            self.transcription_interface.ocr_device.setText("已取消 · 未导出字幕")
        self._finish_transcription(self.tr("重新转录"))
        self.progress_ring.setValue(0)
        self.progress_label.setText("")
        self.progress_status.setText(self.tr("已取消转录"))
        self.progress_status.setToolTip("")

    def on_transcript_error(self, error):
        if getattr(self.transcription_interface, "use_ocr", False):
            self.transcription_interface.ocr_card.result.clear()
            self.transcription_interface.ocr_device.setText("识别失败，请查看上方错误信息")
        self._finish_transcription(self.tr("重新转录"))
        self._set_progress_busy(False)
        self.progress_ring.error()
        self.progress_status.setText(self.tr("转录失败"))
        self.progress_status.setToolTip(error)
        self.task_error.show_error(error)
        self.setFixedHeight(self.ACTIVE_HEIGHT + self.task_error.sizeHint().height() + 5)

    def on_transcript_finished(self, task):
        self._finish_transcription(self.tr("转录完成"))
        self.on_transcript_progress(100, self.tr("转录完成"))
        self.finished.emit(task)

    def reset_ui(self):
        """重置UI状态"""
        self._stop_progress_tracking()
        self._progress_started_at = None
        self.progress_elapsed.clear()
        self.start_button.setDisabled(False)
        self.start_button.setText(self.tr("开始转录"))
        self.progress_ring.resume()
        self.progress_ring.setValue(0)
        self.progress_label.setText("0%")
        self.progress_status.clear()
        self.progress_status.setToolTip("")
        self.task_error.clear()
        self.progress_widget.hide()
        self.setFixedHeight(self.IDLE_HEIGHT)

    def set_task(self, task):
        """设置任务并更新UI"""
        self.task = task
        self.reset_ui()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.width() < 760
        self.video_thumbnail.setVisible(not narrow)

    def stop(self):
        self._stop_progress_tracking()
        if self.ocr_job is not None:
            job = self.ocr_job
            job.stop()
            job.process.waitForFinished(3000)
        elif hasattr(self, "transcript_thread"):
            self.transcript_thread.stop()


class TranscriptionInterface(QWidget):
    """转录界面类：精简页头引擎切换 + 紧凑媒体操作条 + 宽敞转录参数区。"""

    finished = pyqtSignal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)
        self.task = None
        self.is_processing = False
        self._info_threads = set()
        self.use_ocr = False
        self.video_info_thread = None

        self._init_ui()
        self._setup_signals()
        self._set_value()
        apply_page_font(self)

    def _init_ui(self):
        """初始化UI"""
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setObjectName("main_layout")
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(12)

        self.page_header = PageHeader(
            self.tr("语音转录"),
            self.tr("选择或拖入文件，在识别引擎中选择语音转录或硬字幕 OCR"),
            self,
        )
        self._setup_header_engine_picker()
        self.main_layout.addWidget(self.page_header)

        self.video_info_card = VideoInfoCard(self)
        # Compatibility alias: callers/tests check open_file_action.isEnabled()
        self.open_file_action = self.video_info_card.open_file_button
        self.main_layout.addWidget(self.video_info_card)

        self.transcription_setting_card = TranscriptionSettingCard(self)
        self.transcription_setting_card.setMinimumHeight(220)
        self.main_layout.addWidget(self.transcription_setting_card, 1)

        self.ocr_card = OcrPanel(self)
        self.ocr_device = self.ocr_card.device
        self.ocr_path = self.ocr_card.path
        self.ocr_card.try_button.clicked.connect(lambda: self.video_info_card.start_transcription(trial=True))
        self.main_layout.addWidget(self.ocr_card, 1)
        self.ocr_card.hide()

    def _setup_header_engine_picker(self):
        """Place the transcription engine switcher cleanly in the page header instead of a redundant toolbar."""
        self.engine_caption = CaptionLabel(self.tr("识别引擎"), self.page_header)
        self.page_header.actions.addWidget(self.engine_caption)

        self.model_button = TransparentDropDownPushButton(
            self.tr("转录模型"), self.page_header, FluentIcon.MICROPHONE
        )
        self.model_button.setFixedHeight(34)
        self.model_button.setMinimumWidth(164)
        setFont(self.model_button, 12)

        self.model_menu = RoundMenu(parent=self)
        for model in TranscribeModelEnum:
            if "接口" in model.value or "api" in model.value.lower():
                self.model_menu.addActions([Action(FluentIcon.GLOBE, model.value)])
            else:
                self.model_menu.addActions([Action(FluentIcon.ROBOT, model.value)])
        self.ocr_action = Action(FluentIcon.VIDEO, OCR_LABEL)
        self.model_menu.addAction(self.ocr_action)
        self.model_button.setMenu(self.model_menu)
        self.page_header.actions.addWidget(self.model_button)

        self._apply_header_style()
        _connect_theme_listener(self, self._apply_header_style)

    def _apply_header_style(self):
        self.engine_caption.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_muted())}; font-size: 12px;"
        )
        bg = rgba_css(DesignTokens.surface_card())
        hover = rgba_css(DesignTokens.surface_hover())
        border = rgba_css(DesignTokens.border_subtle())
        qss = (
            f"TransparentDropDownPushButton {{"
            f"  background-color: {bg};"
            f"  border: 1px solid {border};"
            f"  border-radius: {RADIUS_MD}px;"
            f"  padding: 4px 12px;"
            f"}}"
            f"TransparentDropDownPushButton:hover {{"
            f"  background-color: {hover};"
            f"}}"
        )
        setCustomStyleSheet(self.model_button, qss, qss)

    def _setup_signals(self):
        """设置信号连接"""
        self.video_info_card.finished.connect(self._on_transcript_finished)
        self.video_info_card.processing_changed.connect(self.set_processing)
        self.video_info_card.select_file_requested.connect(self._on_file_select)

        for action in self.model_menu.actions():
            action.triggered.connect(
                lambda checked, text=action.text(): self.on_transcription_model_changed(
                    text
                )
            )

        signalBus.transcription_model_changed.connect(
            self.on_transcription_model_changed
        )

    def _set_value(self):
        """设置转录模型"""
        model_name = cfg.get(cfg.transcribe_model).value
        self.on_transcription_model_changed(model_name)

    def on_transcription_model_changed(self, model_name: str):
        """处理转录模型改变"""
        if self.is_processing:
            return
        self.use_ocr = model_name == OCR_LABEL
        self.ocr_card.setVisible(self.use_ocr)
        self.transcription_setting_card.setVisible(not self.use_ocr)
        self.model_button.setText(self.tr(model_name))
        self.model_button.setIcon(FluentIcon.VIDEO if self.use_ocr else FluentIcon.MICROPHONE)
        self.page_header.title_label.setText(self.tr("硬字幕转录" if self.use_ocr else "语音转录"))
        self.video_info_card.empty_hint_label.setText(
            self.tr("拖入带日文硬字幕的视频") if self.use_ocr else self.tr("支持常见音视频格式，可直接拖入")
        )
        if self.use_ocr:
            from scripts.ocr_app import default_model
            self.ocr_card.set_media(self.video_info_card.video_info)
            if not self.ocr_path.text():
                self.ocr_path.setText(str(default_model()))
            self.ocr_device.setText("NVIDIA GPU · CUDA FP16 + NVDEC")
            return
        self.ocr_card.stop()
        self.transcription_setting_card.on_model_changed(model_name)
        for model in TranscribeModelEnum:
            if model.value == model_name:
                cfg.set(cfg.transcribe_model, model)
                break

    def _on_transcript_finished(self, task: TranscribeTask):
        """转录完成处理"""
        self.is_processing = False
        if getattr(task, "use_ocr", False):
            self.finished.emit(task.output_path, task.file_path)
            return
        if task.need_next_task:
            self.finished.emit(task.output_path, task.file_path)

            InfoBar.success(
                self.tr("转录完成"),
                self.tr("开始字幕优化..."),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self.parent(),
            )
        elif task.output_path:
            InfoBar.success(
                self.tr("转录完成"),
                str(task.output_path),
                duration=4500,
                position=InfoBarPosition.BOTTOM,
                parent=self.parent() or self,
            )

    def _on_file_select(self):
        """文件选择处理"""
        if self.is_processing:
            return
        desktop_path = cfg.last_media_directory.value
        if not desktop_path or not Path(desktop_path).is_dir():
            desktop_path = QStandardPaths.writableLocation(QStandardPaths.DesktopLocation)
        file_dialog = QFileDialog()

        video_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedVideoFormats)
        audio_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedAudioFormats)
        filter_str = f"{self.tr('媒体文件')} ({video_formats} {audio_formats});;{self.tr('视频文件')} ({video_formats});;{self.tr('音频文件')} ({audio_formats})"

        file_path, _ = file_dialog.getOpenFileName(
            self, self.tr("选择媒体文件"), desktop_path, filter_str
        )
        if file_path:
            cfg.set(cfg.last_media_directory, str(Path(file_path).parent))
            self.update_info(file_path)

    def update_info(self, file_path):
        """设置UI"""
        if self.is_processing:
            return
        if (self.use_ocr and getattr(self.task, "use_ocr", False)
                and self.task.file_path != file_path):
            self._set_value()
        if self.use_ocr or self.ocr_card.media is not None:
            self.ocr_card.set_media(None)
        self.video_info_card.video_info = None
        self.video_info_card.start_button.setEnabled(False)
        for previous in tuple(self._info_threads):
            previous.stop()
        thread = VideoInfoThread(file_path)
        self._info_threads.add(thread)
        self.video_info_thread = thread
        thread.info_ready.connect(self._on_video_info_ready)
        thread.error.connect(self._on_probe_error)
        thread.finished.connect(self._release_info_thread)
        self.destroyed.connect(thread.stop)
        thread.start()

    def _on_video_info_ready(self, info):
        if self.video_info_thread is not None and self.sender() is self.video_info_thread:
            try:
                self.video_info_card.update_info(info)
                if self.use_ocr:
                    self.ocr_card.set_media(info)
                if self.video_info_card.ocr_job is not None:
                    self.video_info_card.launch_ocr()
            except OSError as error:
                self._on_video_info_error(str(error))

    def _on_probe_error(self, message):
        if self.video_info_thread is not None and self.sender() is self.video_info_thread:
            self._on_video_info_error(message)

    def _release_info_thread(self):
        thread = self.sender()
        if thread is self.video_info_thread:
            self.video_info_thread = None
        self._info_threads.discard(thread)
        thread.deleteLater()

    def set_processing(self, processing):
        self.is_processing = processing
        self.open_file_action.setEnabled(not processing)
        self.model_button.setEnabled(not processing)
        self.transcription_setting_card.setEnabled(not processing)
        self.ocr_card.setEnabled(not processing)

    def _on_video_info_error(self, error_msg):
        """处理视频信息提取错误"""
        self.video_info_card.video_info = None
        if self.video_info_card.ocr_job is not None:
            self.video_info_card.ocr_job.fail(str(error_msg))
            return
        if not self.is_processing:
            self.video_info_card.start_button.setEnabled(False)
        InfoBar.error(self.tr("错误"), self.tr(error_msg), duration=3000, parent=self)

    def set_task(self, task: TranscribeTask):
        """设置任务并更新UI"""
        if self.is_processing:
            return False
        self.task = task
        if getattr(task, "use_ocr", False):
            self.on_transcription_model_changed(OCR_LABEL)
        elif self.use_ocr:
            self._set_value()
        self.video_info_card.set_task(self.task)
        self.update_info(self.task.file_path)
        return True

    def process(self):
        """主处理函数"""
        self.video_info_card.start_transcription(need_create_task=False)

    def dragEnterEvent(self, event):
        """拖拽进入事件处理"""
        event.accept() if event.mimeData().hasUrls() else event.ignore()

    def dropEvent(self, event):
        """拖拽放下事件处理"""
        if self.is_processing:
            InfoBar.warning(
                self.tr("警告"),
                self.tr("正在处理中，请等待当前任务完成"),
                duration=3000,
                parent=self,
            )
            return

        files = [u.toLocalFile() for u in event.mimeData().urls()]
        for file_path in files:
            if not os.path.isfile(file_path):
                continue

            file_ext = os.path.splitext(file_path)[1][1:].lower()
            supported_formats = {fmt.value for fmt in SupportedVideoFormats} | {
                fmt.value for fmt in SupportedAudioFormats
            }
            if file_ext in supported_formats:
                self.update_info(file_path)
                InfoBar.success(
                    self.tr("导入成功"),
                    self.tr("开始语音转文字"),
                    duration=3000,
                    parent=self,
                )
                break
            else:
                InfoBar.error(
                    self.tr("格式错误") + file_ext,
                    self.tr("请拖入音频或视频文件"),
                    duration=3000,
                    parent=self,
                )

    def begin_shutdown(self):
        # Invalidate already queued probe results before they can start OCR.
        self.video_info_thread = None
        self.ocr_card.stop()
        job = self.video_info_card.ocr_job
        if job is not None:
            job.stop()

    def ocr_shutdown_pending(self, *, wait=False):
        job = self.video_info_card.ocr_job
        if job is None or job.process.state() == QProcess.NotRunning:
            return False
        if wait:
            job.process.waitForFinished(-1)
        return job.process.state() != QProcess.NotRunning

    def closeEvent(self, event):
        self.video_info_thread = None
        self.ocr_card.stop()
        self.video_info_card.stop()
        for thread in tuple(self._info_threads):
            thread.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)

    app = QApplication(sys.argv)
    window = TranscriptionInterface()
    window.show()
    sys.exit(app.exec_())
