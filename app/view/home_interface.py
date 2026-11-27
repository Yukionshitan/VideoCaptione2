from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import InfoBar, SegmentedWidget, SingleDirectionScrollArea

from app.common.config import cfg
from app.components.audition_controller import AuditionController
from app.components.current_page_stack import CurrentPageStack
from app.components.page_style import FONT_STYLE, PAGE_MARGINS, PAGE_SPACING
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.view.asr_review_interface import ASRReviewInterface
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface
from app.view.task_creation_interface import TaskCreationInterface
from app.view.transcription_interface import TranscriptionInterface
from app.view.video_synthesis_interface import VideoSynthesisInterface


class HomeInterface(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        # 设置对象名称和样式
        self.setObjectName("HomeInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(FONT_STYLE)

        # 创建分段控件和堆叠控件
        self.pivot = SegmentedWidget(self)
        self.pivot.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.pivot.setFixedHeight(36)

        self.stackedWidget = CurrentPageStack(self)
        self.page_scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self)
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.page_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.page_scroll.setWidget(self.stackedWidget)
        self.page_scroll.viewport().setAutoFillBackground(False)
        self.stackedWidget.setAutoFillBackground(False)
        self.vBoxLayout = QVBoxLayout(self)

        # 共享字幕工作区与单一试听控制器（让 3/4/5 页共享同一状态源与音频播放器，避免三份后台预加载）
        self.subtitle_workspace = SubtitleWorkspace(model=SubtitleTableModel(""), parent=self)
        self.audition_controller = AuditionController(
            self.subtitle_workspace, self, prefix="caption-audition-"
        )

        # 添加 6 步子界面
        self.task_creation_interface = TaskCreationInterface(self)
        self.transcription_interface = TranscriptionInterface(self)
        self.asr_review_interface = ASRReviewInterface(
            self,
            workspace=self.subtitle_workspace,
            audition_controller=self.audition_controller,
        )
        self.subtitle_optimization_interface = SubtitleInterface(
            self,
            workspace=self.subtitle_workspace,
            delegate_review_to_parent=True,
            audition_controller=self.audition_controller,
        )
        self.subtitle_review_interface = SubtitleReviewInterface(
            self,
            workspace=self.subtitle_workspace,
            audition_controller=self.audition_controller,
        )
        self.video_synthesis_interface = VideoSynthesisInterface(self)
        self.asr_review_interface.set_tab_active(False)
        self.subtitle_optimization_interface.set_tab_active(False)
        self.subtitle_review_interface.set_tab_active(False)

        self.addSubInterface(
            self.task_creation_interface, "TaskCreationInterface", self.tr("1  创建任务")
        )
        self.addSubInterface(
            self.transcription_interface, "TranscriptionInterface", self.tr("2  语音转录")
        )
        self.addSubInterface(
            self.asr_review_interface, "ASRReviewInterface", self.tr("3  ASR 核查")
        )
        self.addSubInterface(
            self.subtitle_optimization_interface,
            "SubtitleInterface",
            self.tr("4  字幕翻译"),
        )
        self.addSubInterface(
            self.subtitle_review_interface,
            "SubtitleReviewInterface",
            self.tr("5  字幕审校"),
        )
        self.addSubInterface(
            self.video_synthesis_interface,
            "VideoSynthesisInterface",
            self.tr("6  视频合成"),
        )

        self.vBoxLayout.addWidget(self.pivot)
        self.vBoxLayout.addWidget(self.page_scroll, 1)
        self.vBoxLayout.setContentsMargins(*PAGE_MARGINS)
        self.vBoxLayout.setSpacing(PAGE_SPACING)

        self.stackedWidget.currentChanged.connect(self.onCurrentIndexChanged)
        self.stackedWidget.setCurrentWidget(self.task_creation_interface)
        self.pivot.setCurrentItem("TaskCreationInterface")

        self.task_creation_interface.finished.connect(self.switch_to_transcription)
        self.transcription_interface.finished.connect(self.switch_to_asr_review)
        self.asr_review_interface.proceed_to_translation.connect(
            self.switch_to_subtitle_optimization
        )
        self.subtitle_optimization_interface.review_requested.connect(
            self.switch_to_subtitle_review
        )
        self.subtitle_optimization_interface.go_to_review_requested.connect(
            self.open_subtitle_review
        )
        self.subtitle_optimization_interface.finished.connect(
            self.switch_to_video_synthesis
        )
        self.subtitle_review_interface.finished.connect(
            self.switch_to_video_synthesis
        )

    def switch_to_transcription(self, file_path):
        pages = (
            self.transcription_interface,
            self.asr_review_interface,
            self.subtitle_optimization_interface,
            self.subtitle_review_interface,
            self.video_synthesis_interface,
        )
        if any(page.is_processing for page in pages):
            self._show_busy_message()
            return
        self._start_stage(self.transcription_interface, TaskFactory.create_transcribe_task, file_path)

    def switch_to_asr_review(self, file_path, video_path):
        """Enter `3 ASR 核查` after transcription; auto-advances in `fast`/`smart` modes, pauses in `pro`."""
        pages = (
            self.asr_review_interface,
            self.subtitle_optimization_interface,
            self.subtitle_review_interface,
            self.video_synthesis_interface,
        )
        if any(page.is_processing for page in pages):
            self._show_busy_message()
            return
        self.stackedWidget.setCurrentWidget(self.asr_review_interface)
        self.pivot.setCurrentItem(self.asr_review_interface.objectName())
        self.asr_review_interface.enter_from_transcription(
            file_path, video_path, mode=cfg.asr_review_mode.value
        )

    def switch_to_subtitle_optimization(self, file_path, video_path):
        normalized_video = video_path or None
        self._start_stage(
            self.subtitle_optimization_interface,
            TaskFactory.create_subtitle_task,
            file_path,
            normalized_video,
            need_next_task=bool(normalized_video),
        )

    def switch_to_subtitle_review(self, video_path, subtitle_path):
        """Transition seamlessly from `4 字幕翻译` into `5 字幕审校` with shared live state."""
        self.subtitle_workspace.pending_synthesis = (video_path, subtitle_path)
        self.open_subtitle_review()

    def open_subtitle_review(self):
        self.stackedWidget.setCurrentWidget(self.subtitle_review_interface)
        self.pivot.setCurrentItem(self.subtitle_review_interface.objectName())
        self.subtitle_review_interface.on_activated()

    def switch_to_video_synthesis(self, video_path, subtitle_path):
        if not video_path:
            return
        page = self.video_synthesis_interface
        if page.is_processing:
            self._show_busy_message()
            return
        subtitle_task = self.subtitle_optimization_interface.task
        try:
            task = TaskFactory.create_synthesis_task(
                video_path,
                subtitle_path,
                need_next_task=True,
                subtitle_config=subtitle_task.subtitle_config if subtitle_task else None,
            )
            if page.set_task(task) is False:
                return
            self.stackedWidget.setCurrentWidget(page)
            self.pivot.setCurrentItem(page.objectName())
            if task.synthesis_config.need_video:
                page.process()
        except Exception as error:
            InfoBar.error(self.tr("无法启动任务"), str(error), duration=8000, parent=self)

    def _show_busy_message(self):
        InfoBar.warning(self.tr("任务处理中"), self.tr("请等待当前任务完成后再开始新任务"), duration=3000, parent=self)

    def _start_stage(self, page, factory, *paths, need_next_task: bool = True, **kwargs):
        if page.is_processing:
            self._show_busy_message()
            return
        try:
            task = factory(*paths, need_next_task=need_next_task, **kwargs)
            if page.set_task(task) is False:
                return
            self.stackedWidget.setCurrentWidget(page)
            self.pivot.setCurrentItem(page.objectName())
            page.process()
        except Exception as error:
            InfoBar.error(self.tr("无法启动任务"), str(error), duration=8000, parent=self)

    def addSubInterface(self, widget, objectName, text):
        # 添加子界面到堆叠控件和分段控件
        widget.setObjectName(objectName)
        self.stackedWidget.addWidget(widget)
        self.pivot.addItem(
            routeKey=objectName,
            text=text,
            onClick=lambda: self.stackedWidget.setCurrentWidget(widget),
        )

    def onCurrentIndexChanged(self, index):
        # 切换页面时自动停止试听，避免跨页音频串播；非当前页休眠队列重建，切回时统一刷新
        self.asr_review_interface.stop_audition()
        self.subtitle_optimization_interface.stop_audition()
        self.subtitle_review_interface.stop_audition()
        widget = self.stackedWidget.widget(index)
        self.asr_review_interface.set_tab_active(widget is self.asr_review_interface)
        self.subtitle_optimization_interface.set_tab_active(widget is self.subtitle_optimization_interface)
        self.subtitle_review_interface.set_tab_active(widget is self.subtitle_review_interface)
        if widget:
            self.page_scroll.verticalScrollBar().setValue(0)
            self.pivot.setCurrentItem(widget.objectName())
            if widget is self.asr_review_interface:
                self.asr_review_interface.on_activated()
            elif widget is self.subtitle_review_interface:
                self.subtitle_review_interface.on_activated()

    def closeEvent(self, event):
        # 关闭事件，关闭所有子界面并清理共享播放器
        self.task_creation_interface.close()
        self.transcription_interface.close()
        self.asr_review_interface.close()
        self.subtitle_optimization_interface.close()
        self.subtitle_review_interface.close()
        self.video_synthesis_interface.close()
        self.audition_controller.player.cleanup()
        super().closeEvent(event)
