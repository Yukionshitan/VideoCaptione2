# -*- coding: utf-8 -*-

import os
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QDropEvent
from PyQt5.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QMessageBox, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import BodyLabel, CaptionLabel, CardWidget, CheckBox, SubtitleLabel
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    InfoBar,
    InfoBarPosition,
    ComboBox,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    ToolTipFilter,
    ToolTipPosition,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.page_style import CONTROL_HEIGHT, PageHeader, TaskErrorBar, TaskProgressWidget, apply_page_font
from app.core.entities import (
    SupportedSubtitleFormats,
    SupportedVideoFormats,
    SynthesisConfig,
    SynthesisTask,
    VIDEO_BITRATES_MBPS,
    VIDEO_CODECS,
)
from app.core.task_factory import TaskFactory
from app.core.utils.video_utils import available_video_output, is_audio_only_media
from app.thread.video_synthesis_thread import VideoSynthesisThread


class VideoSynthesisInterface(QWidget):
    finished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("VideoSynthesisInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)  # 启用拖放功能
        self.is_processing = False
        self.host_busy_reason = None
        self._cancelling = False
        self.task = None
        self.setup_ui()
        self.setup_style()
        self.set_value()
        self.setup_signals()
        apply_page_font(self)

        self.installEventFilter(ToolTipFilter(self, 100, ToolTipPosition.BOTTOM))

    def setup_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(16)

        self.page_header = PageHeader(self.tr("视频合成"), self.tr("添加素材，选择字幕模式与导出码率"), self)
        top_layout = self.page_header.actions
        self.open_folder_button = PushButton(self.tr("输出文件夹"), self, icon=FIF.FOLDER)
        top_layout.addWidget(self.open_folder_button)
        self.synthesize_button = PrimaryPushButton(
            self.tr("开始合成"), self, icon=FIF.PLAY
        )
        self.synthesize_button.setFixedHeight(36)
        self.open_folder_button.setFixedHeight(36)
        top_layout.addWidget(self.synthesize_button)
        self.cancel_button = PushButton(self.tr("取消合成"), self, icon=FIF.CLOSE)
        self.cancel_button.setFixedHeight(36)
        self.cancel_button.hide()
        top_layout.addWidget(self.cancel_button)
        self.main_layout.addWidget(self.page_header)

        self.config_card = CardWidget(self)
        self.config_layout = QVBoxLayout(self.config_card)
        self.config_layout.setContentsMargins(20, 20, 20, 20)
        self.config_layout.setSpacing(16)
        self.config_layout.addWidget(SubtitleLabel(self.tr("素材文件"), self.config_card))

        # 字幕文件选择
        self.subtitle_layout = QHBoxLayout()
        self.subtitle_layout.setSpacing(15)
        self.subtitle_label = BodyLabel(self.tr("字幕文件"), self)
        self.subtitle_label.setFixedWidth(64)
        self.subtitle_input = LineEdit(self)
        self.subtitle_input.setPlaceholderText(self.tr("选择或者拖拽字幕文件"))
        self.subtitle_input.setAcceptDrops(False)
        self.subtitle_input.setClearButtonEnabled(True)
        self.subtitle_button = PushButton(self.tr("浏览"))
        self.subtitle_layout.addWidget(self.subtitle_label)
        self.subtitle_layout.addWidget(self.subtitle_input)
        self.subtitle_layout.addWidget(self.subtitle_button)
        self.config_layout.addLayout(self.subtitle_layout)

        # 视频文件选择
        self.video_layout = QHBoxLayout()
        self.video_layout.setSpacing(15)
        self.video_label = BodyLabel(self.tr("视频文件"), self)
        self.video_label.setFixedWidth(64)
        self.video_input = LineEdit(self)
        self.video_input.setPlaceholderText(self.tr("选择或者拖拽视频文件"))
        self.video_input.setAcceptDrops(False)
        self.video_input.setClearButtonEnabled(True)
        self.video_button = PushButton(self.tr("浏览"))
        self.video_layout.addWidget(self.video_label)
        self.video_layout.addWidget(self.video_input)
        self.video_layout.addWidget(self.video_button)
        self.config_layout.addLayout(self.video_layout)

        self.main_layout.addWidget(self.config_card)
        self._setup_export_options()
        self.output_preview = CaptionLabel("", self)
        self.output_preview.setTextFormat(Qt.PlainText)
        self.output_preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.output_preview.setWordWrap(True)
        self.output_preview.hide()
        self.main_layout.addWidget(self.output_preview)
        self.main_layout.addStretch(1)
        self.task_error = TaskErrorBar(self)
        self.main_layout.addWidget(self.task_error)

        # 底部进度条和状态信息
        self.task_progress = TaskProgressWidget(self)
        self.bottom_layout = self.task_progress.layout()
        self.progress_bar = self.task_progress.progress_bar
        self.status_label = self.task_progress.status_label
        self.main_layout.addWidget(self.task_progress)

    def _setup_export_options(self):
        self.options_card = CardWidget(self)
        options_layout = QVBoxLayout(self.options_card)
        options_layout.setContentsMargins(20, 20, 20, 20)
        options_layout.setSpacing(16)
        header_layout = QHBoxLayout()
        header_layout.addWidget(SubtitleLabel(self.tr("导出设置"), self.options_card))
        header_layout.addStretch(1)
        header_layout.addWidget(BodyLabel(self.tr("视频编码"), self.options_card))
        self.codec_combo = ComboBox(self.options_card)
        for codec in VIDEO_CODECS:
            self.codec_combo.addItem(codec, userData=codec)
        self.codec_combo.setMinimumWidth(96)
        self.codec_combo.setToolTip(self.tr("VP9 导出 WebM。H.264、H.265 和 AV1 导出 MP4。"))
        header_layout.addWidget(self.codec_combo)
        header_layout.addWidget(BodyLabel(self.tr("编码器"), self.options_card))
        self.encoder_combo = ComboBox(self.options_card)
        self.encoder_combo.setMinimumWidth(136)
        header_layout.addWidget(self.encoder_combo)
        options_layout.addLayout(header_layout)

        mode_layout = QHBoxLayout()
        mode_layout.setSpacing(15)
        mode_label = BodyLabel(self.tr("字幕模式"), self.options_card)
        mode_label.setFixedWidth(64)
        self.subtitle_mode_combo = ComboBox(self.options_card)
        self.subtitle_mode_combo.addItems([
            self.tr("硬字幕（烧录到画面）"),
            self.tr("软字幕（独立字幕文件）"),
        ])
        self.subtitle_mode_combo.setMinimumWidth(208)
        self.mode_description = CaptionLabel("", self.options_card)
        self.mode_description.setWordWrap(True)
        self.mode_description.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        mode_layout.addWidget(mode_label)
        mode_layout.addWidget(self.subtitle_mode_combo)
        mode_layout.addWidget(self.mode_description, 1)
        options_layout.addLayout(mode_layout)

        bitrate_layout = QHBoxLayout()
        bitrate_layout.setSpacing(15)
        bitrate_label = BodyLabel(self.tr("视频码率"), self.options_card)
        bitrate_label.setFixedWidth(64)
        self.bitrate_combo = ComboBox(self.options_card)
        for value in VIDEO_BITRATES_MBPS:
            text = self.tr("自动画质（推荐）") if value == 0 else f"{value} Mbps"
            self.bitrate_combo.addItem(text, userData=value)
        self.bitrate_combo.setMinimumWidth(208)
        self.bitrate_combo.setMaxVisibleItems(8)
        self.bitrate_hint = CaptionLabel("", self.options_card)
        self.bitrate_hint.setWordWrap(True)
        self.bitrate_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bitrate_layout.addWidget(bitrate_label)
        bitrate_layout.addWidget(self.bitrate_combo)
        bitrate_layout.addWidget(self.bitrate_hint, 1)
        options_layout.addLayout(bitrate_layout)

        self.need_video_checkbox = CheckBox(self.tr("字幕处理完成后自动合成视频"), self.options_card)
        self.need_video_checkbox.setToolTip(self.tr("硬字幕可在字幕处理完成后自动合成，也可在此页手动合成"))
        options_layout.addWidget(self.need_video_checkbox)
        self.main_layout.addWidget(self.options_card)

    def setup_style(self):
        for widget in (self.subtitle_input, self.video_input, self.subtitle_button, self.video_button,
                       self.subtitle_mode_combo, self.bitrate_combo, self.codec_combo, self.encoder_combo):
            widget.setFixedHeight(CONTROL_HEIGHT)

    def setup_signals(self):
        # 文件选择相关信号
        self.subtitle_button.clicked.connect(self.choose_subtitle_file)
        self.video_button.clicked.connect(self.choose_video_file)
        self.open_folder_button.clicked.connect(self.open_video_folder)
        self.subtitle_mode_combo.currentIndexChanged.connect(
            lambda index: self.on_soft_subtitle_changed(index == 1)
        )
        self.bitrate_combo.currentIndexChanged.connect(self.on_video_bitrate_changed)
        self.codec_combo.currentIndexChanged.connect(self.on_video_codec_changed)
        self.encoder_combo.currentIndexChanged.connect(self.on_video_encoder_changed)
        self.need_video_checkbox.toggled.connect(self.on_need_video_changed)
        self.cancel_button.clicked.connect(self.cancel_synthesis)
        self.video_input.textChanged.connect(self.update_output_preview)
        self.subtitle_input.textChanged.connect(self.update_output_preview)
        self.codec_combo.currentIndexChanged.connect(self.update_output_preview)
        self.subtitle_mode_combo.currentIndexChanged.connect(self.update_output_preview)

        # 合成和文件夹相关信号
        self.synthesize_button.clicked.connect(
            lambda: self.start_video_synthesis(need_create_task=True)
        )

        # 全局 signalBus
        signalBus.soft_subtitle_changed.connect(self.on_soft_subtitle_changed)
        signalBus.need_video_changed.connect(self.on_need_video_changed)

    def set_value(self):
        """设置初始值"""
        with QSignalBlocker(self.subtitle_mode_combo):
            self.subtitle_mode_combo.setCurrentIndex(int(cfg.soft_subtitle.value))
        self.need_video_checkbox.setChecked(cfg.need_video.value)
        with QSignalBlocker(self.bitrate_combo):
            self.bitrate_combo.setCurrentIndex(VIDEO_BITRATES_MBPS.index(cfg.video_bitrate_mbps.value))
        with QSignalBlocker(self.codec_combo):
            self.codec_combo.setCurrentText(cfg.video_codec.value)
        self.update_encoder_options(cfg.video_encoder.value)
        self.update_mode_description()

    def on_soft_subtitle_changed(self, checked: bool):
        """处理软字幕选项变更"""
        cfg.set(cfg.soft_subtitle, checked)
        with QSignalBlocker(self.subtitle_mode_combo):
            self.subtitle_mode_combo.setCurrentIndex(int(checked))
        self.update_mode_description()

    def on_need_video_changed(self, checked: bool):
        """处理视频合成选项变更"""
        cfg.set(cfg.need_video, checked)
        with QSignalBlocker(self.need_video_checkbox):
            self.need_video_checkbox.setChecked(checked)

    def on_video_bitrate_changed(self, index):
        cfg.set(cfg.video_bitrate_mbps, self.bitrate_combo.currentData())
        self.update_bitrate_description()

    def on_video_codec_changed(self, index):
        cfg.set(cfg.video_codec, self.codec_combo.currentData())
        # VP9 forces CPU for this task. Keep the preference for codecs that support it.
        self.update_encoder_options(cfg.video_encoder.value)
        self.update_mode_description()

    def on_video_encoder_changed(self, index):
        cfg.set(cfg.video_encoder, self.encoder_combo.currentData())

    def update_encoder_options(self, preferred):
        labels = {"nvenc": self.tr("NVIDIA NVENC"), "cpu": self.tr("CPU 软件编码")}
        options = VIDEO_CODECS[self.codec_combo.currentData()]
        with QSignalBlocker(self.encoder_combo):
            self.encoder_combo.clear()
            for encoder in options:
                self.encoder_combo.addItem(labels[encoder], userData=encoder)
            if preferred in options:
                self.encoder_combo.setCurrentIndex(self.encoder_combo.findData(preferred))

    def update_mode_description(self):
        soft_subtitle = self.subtitle_mode_combo.currentIndex() == 1
        if soft_subtitle:
            description = self.tr("播放时加载独立字幕文件")
        else:
            description = self.tr("字幕烧录到成片画面")
        self.mode_description.setText(description)
        self.codec_combo.setEnabled(not soft_subtitle)
        self.encoder_combo.setEnabled(not soft_subtitle and self.encoder_combo.count() > 1)
        self.need_video_checkbox.setEnabled(not soft_subtitle)
        self.synthesize_button.setText(self.tr("确认字幕") if soft_subtitle else self.tr("开始合成"))
        self.update_bitrate_description()

    def update_bitrate_description(self):
        soft_subtitle = self.subtitle_mode_combo.currentIndex() == 1
        self.bitrate_combo.setEnabled(not soft_subtitle)
        value = self.bitrate_combo.currentData()
        if soft_subtitle:
            text = ""
        elif value:
            text = self.tr("视频约 {0:.2f} GB / 小时，音频另计").format(value * 0.45)
        else:
            text = self.tr("优先保持画质，体积随画面复杂度变化")
        self.bitrate_hint.setText(text)
        self.bitrate_combo.setToolTip(self.tr("固定码率模式按目标值编码，实际体积会略有浮动；仅控制视频，不包含音频"))

    def choose_subtitle_file(self):
        # 构建文件过滤器
        subtitle_formats = " ".join(
            f"*.{fmt.value}" for fmt in SupportedSubtitleFormats
        )
        filter_str = f"{self.tr('字幕文件')} ({subtitle_formats})"

        file_path, _ = QFileDialog.getOpenFileName(
            self, self.tr("选择字幕文件"), "", filter_str
        )
        if file_path:
            self.subtitle_input.setText(file_path)

    def choose_video_file(self):
        # 构建文件过滤器
        video_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedVideoFormats)
        filter_str = f"{self.tr('视频文件')} ({video_formats})"

        file_path, _ = QFileDialog.getOpenFileName(
            self, self.tr("选择视频文件"), "", filter_str
        )
        if file_path:
            self.video_input.setText(file_path)

    def update_output_preview(self, *_):
        video_path = self.video_input.text().strip()
        subtitle_path = self.subtitle_input.text().strip()
        soft = self.subtitle_mode_combo.currentIndex() == 1
        config = SynthesisConfig(soft_subtitle=soft, video_codec=self.codec_combo.currentData())
        try:
            path = subtitle_path if soft else TaskFactory.synthesis_output_path(video_path, config)
            if path and not soft:
                path = str(available_video_output(Path(path)))
        except (OSError, ValueError):
            path = None
        self._show_output_path(path)

    def _show_output_path(self, path):
        self.output_preview.setText(self.tr("输出位置  {0}").format(path) if path else "")
        self.output_preview.setVisible(bool(path))

    def _choose_conflicting_output(self, task):
        if not task.output_path:
            return True
        path = Path(task.output_path)
        if not path.exists():
            return True
        alternate = available_video_output(path)
        prompt = QMessageBox(self)
        prompt.setWindowTitle(self.tr("已有同名成片"))
        prompt.setText(self.tr("目标文件已存在\n{0}").format(path))
        prompt.setInformativeText(self.tr("可保留旧成片，另存为 {0}。").format(alternate.name))
        save_new = prompt.addButton(self.tr("另存新版本"), QMessageBox.AcceptRole)
        replace = prompt.addButton(self.tr("覆盖旧成片"), QMessageBox.DestructiveRole)
        cancel = prompt.addButton(self.tr("取消"), QMessageBox.RejectRole)
        prompt.setDefaultButton(save_new)
        prompt.setEscapeButton(cancel)
        prompt.exec_()
        if prompt.clickedButton() is replace:
            task.overwrite_output = True
        elif prompt.clickedButton() is not save_new:
            return False
        return True

    def create_task(self):
        subtitle_file = self.subtitle_input.text().strip()
        video_file = self.video_input.text().strip()
        if not Path(subtitle_file).is_file() or not Path(video_file).is_file():
            InfoBar.error(
                self.tr("错误"),
                self.tr("请选择存在的字幕文件和视频文件"),
                duration=3000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return None
        if is_audio_only_media(video_file) and self.subtitle_mode_combo.currentIndex() == 0:
            InfoBar.warning(
                self.tr("纯音频文件无法烧录硬字幕"),
                self.tr("当前输入不含视频画面，已生成独立字幕文件，无需视频合成"),
                duration=4000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return None
        return TaskFactory.create_synthesis_task(
            video_file, subtitle_file,
            synthesis_config=SynthesisConfig(
                need_video=True,
                soft_subtitle=self.subtitle_mode_combo.currentIndex() == 1,
                video_bitrate_mbps=self.bitrate_combo.currentData(),
                video_codec=self.codec_combo.currentData(),
                video_encoder=self.encoder_combo.currentData(),
            ),
        )

    def set_task(self, task: SynthesisTask):
        if self.is_processing:
            return False
        self.task = task
        self.update_info()
        self.task_progress.reset()
        self.task_error.clear()
        self._show_output_path(str(available_video_output(Path(task.output_path))) if task.output_path else task.subtitle_path)
        return True

    def update_info(self):
        if self.task:
            self.video_input.setText(self.task.video_path)
            self.subtitle_input.setText(self.task.subtitle_path)
            with QSignalBlocker(self.subtitle_mode_combo), QSignalBlocker(self.bitrate_combo):
                self.subtitle_mode_combo.setCurrentIndex(int(self.task.synthesis_config.soft_subtitle))
                self.bitrate_combo.setCurrentIndex(VIDEO_BITRATES_MBPS.index(self.task.synthesis_config.video_bitrate_mbps))
            with QSignalBlocker(self.codec_combo):
                self.codec_combo.setCurrentText(self.task.synthesis_config.video_codec)
            self.update_encoder_options(self.task.synthesis_config.video_encoder)
            self.update_mode_description()

    def start_video_synthesis(self, need_create_task=True):
        if self.is_processing:
            return
        try:
            if need_create_task:
                self.task = self.create_task()
            if not self.task:
                return
            if self.host_busy_reason:
                reason = self.host_busy_reason(media_path=self.task.video_path)
                if reason:
                    InfoBar.warning(self.tr("任务处理中"), reason, duration=3500, parent=self)
                    return
            if need_create_task and not self._choose_conflicting_output(self.task):
                return
            output = self.task.output_path
            if output and not self.task.overwrite_output:
                output = str(available_video_output(Path(output)))
            self._show_output_path(output or self.task.subtitle_path)
            self._cancelling = False
            self.task_error.clear()
            self.set_processing(True)
            self.task_progress.begin(
                self.tr("准备合成") if self.task.synthesis_config.should_render_video else self.tr("检查字幕")
            )
            self.video_synthesis_thread = VideoSynthesisThread(self.task)
            self.video_synthesis_thread.finished.connect(
                self.on_video_synthesis_finished
            )
            self.video_synthesis_thread.progress.connect(
                self.on_video_synthesis_progress
            )
            self.video_synthesis_thread.error.connect(self.on_video_synthesis_error)
            self.video_synthesis_thread.cancelled.connect(self.on_video_synthesis_cancelled)
            self.video_synthesis_thread.start()
        except Exception as error:
            self.on_video_synthesis_error(str(error))

    def set_processing(self, processing):
        self.is_processing = processing
        self.synthesize_button.setVisible(not processing)
        self.synthesize_button.setEnabled(not processing)
        self.cancel_button.setVisible(processing)
        self.cancel_button.setEnabled(processing)
        self.config_card.setEnabled(not processing)
        self.options_card.setEnabled(not processing)

    def cancel_synthesis(self):
        if self.is_processing and not self._cancelling:
            self._cancelling = True
            self.cancel_button.setEnabled(False)
            self.status_label.setText(self.tr("正在取消合成"))
            self.video_synthesis_thread.stop()

    def on_video_synthesis_cancelled(self):
        self._cancelling = False
        self.set_processing(False)
        self.task_progress.reset(self.tr("已取消合成"))

    def process(self):
        self.start_video_synthesis(need_create_task=False)

    def closeEvent(self, event):
        worker = getattr(self, "video_synthesis_thread", None)
        if worker is not None and worker.isRunning():
            worker.stop()
        super().closeEvent(event)

    def on_video_synthesis_finished(self, task):
        self.set_processing(False)
        if not task.synthesis_config.need_video:
            self.task_progress.reset(self.tr("已跳过视频合成"))
            return
        if task.synthesis_config.soft_subtitle:
            self.task_progress.finish(self.tr("字幕文件已就绪"))
            self.status_label.setToolTip(str(task.subtitle_path))
            self.finished.emit()
            InfoBar.success(
                self.tr("字幕文件已就绪"), str(task.subtitle_path),
                duration=4500, position=InfoBarPosition.TOP, parent=self,
            )
            return
        self.task_progress.finish(self.tr("合成完成"))
        self._show_output_path(task.output_path)
        self.finished.emit()
        self.open_video_folder()
        InfoBar.success(
            self.tr("成功"),
            self.tr("视频合成已完成"),
            duration=3000,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def on_video_synthesis_progress(self, progress, message):
        if self.is_processing and not self._cancelling:
            self.task_progress.update_progress(progress, message)

    def on_video_synthesis_error(self, error):
        self.set_processing(False)
        self.task_progress.fail(self.tr("合成失败"))
        self.status_label.setToolTip(str(error))
        self.task_error.show_error(error)

    def open_video_folder(self):
        result_path = (self.task.output_path or self.task.subtitle_path) if self.task else None
        if result_path:
            file_path = Path(result_path)
            target_dir = str(
                file_path.parent
                if file_path.exists() or not self.task.video_path
                else Path(self.task.video_path).parent
            )
            # Cross-platform folder opening
            if sys.platform == "win32":
                os.startfile(target_dir)
            elif sys.platform == "darwin":  # macOS
                subprocess.run(["open", target_dir])
            else:  # Linux
                subprocess.run(["xdg-open", target_dir])
        else:
            InfoBar.warning(
                self.tr("警告"),
                self.tr("没有可用的输出文件夹"),
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )

    def dragEnterEvent(self, event):
        """拖拽进入事件处理"""
        event.accept() if event.mimeData().hasUrls() else event.ignore()

    def dropEvent(self, event: QDropEvent):
        if self.is_processing:
            event.ignore()
            return
        selected = {}
        subtitle_formats = {("." + fmt.value) for fmt in SupportedSubtitleFormats}
        video_formats = {("." + fmt.value) for fmt in SupportedVideoFormats}
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in subtitle_formats:
                selected.setdefault("subtitle", str(path))
            elif suffix in video_formats:
                selected.setdefault("video", str(path))
        if "subtitle" in selected:
            self.subtitle_input.setText(selected["subtitle"])
        if "video" in selected:
            self.video_input.setText(selected["video"])
        if selected:
            event.acceptProposedAction()
            description = self.tr("已添加视频和字幕") if len(selected) == 2 else (
                self.tr("已添加视频文件") if "video" in selected else self.tr("已添加字幕文件")
            )
            InfoBar.success(self.tr("导入成功"), description, duration=1500, parent=self)
        else:
            event.ignore()
            InfoBar.warning(self.tr("未导入文件"), self.tr("请拖入视频或字幕文件"), duration=2500, parent=self)
