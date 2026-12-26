import os
from pathlib import Path

from PyQt5.QtCore import QTimer, Qt, pyqtSignal
from PyQt5.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import InfoBar, SegmentedWidget, SingleDirectionScrollArea

from app.common.config import cfg
from app.components.audition_controller import AuditionController
from app.components.current_page_stack import CurrentPageStack
from app.components.page_style import FONT_STYLE, PAGE_MARGINS, PAGE_SPACING
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.utils.video_utils import is_audio_only_media
from app.view.asr_review_interface import ASRReviewInterface
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface
from app.view.task_creation_interface import (
    TaskCreationInterface,
    _clear_last_session,
    _load_last_session,
    _save_last_session,
)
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
        self._completed_review_source = None
        self._synthesis_review_session = None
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
        self.subtitle_optimization_interface.focus_review_item = self._focus_review_item
        self.subtitle_review_interface.focus_review_item = self._focus_review_item
        self.video_synthesis_interface = VideoSynthesisInterface(self)
        self.task_creation_interface.host_busy_reason = self.busy_reason
        self.transcription_interface.video_info_card.host_busy_reason = self.busy_reason
        self.video_synthesis_interface.host_busy_reason = self.busy_reason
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
        self._sync_workflow_tabs()
        cfg.asr_review_mode.valueChanged.connect(self._sync_workflow_tabs)

        self.task_creation_interface.finished.connect(self.switch_to_transcription)
        self.task_creation_interface.subtitle_file_selected.connect(self.open_subtitle_file_from_home)
        self.task_creation_interface.resume_session_requested.connect(self.resume_last_session)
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
        self.subtitle_review_interface.review_completed.connect(self._complete_review_session)
        self.video_synthesis_interface.finished.connect(self._on_workflow_finished)

        self._review_position_timer = QTimer(self)
        self._review_position_timer.setSingleShot(True)
        self._review_position_timer.setInterval(350)
        self._review_position_timer.timeout.connect(self._remember_last_session)
        review = self.subtitle_review_interface
        review.subtitle_table.selectionModel().currentRowChanged.connect(self._schedule_review_position)
        review.queue_table.currentCellChanged.connect(self._schedule_review_position)
        for control in review._filter_buttons.values():
            control.clicked.connect(self._schedule_review_position)
        for control in (review.high_priority_only_checkbox, review.hide_low_risk_checkbox, review.hide_dismissed_checkbox):
            control.stateChanged.connect(self._schedule_review_position)
        cfg.subtitle_layout.valueChanged.connect(self._schedule_review_position)
        self.subtitle_workspace.batch_layout_changed.connect(self._schedule_review_position)

        self._draft_timer = QTimer(self)
        self._draft_timer.setSingleShot(True)
        self._draft_timer.setInterval(900)
        self._draft_timer.timeout.connect(self.flush_subtitle_draft)
        self._draft_save_failed = False
        self._exit_draft_finalized = False
        self._batch_conflict_checker = None
        self._pending_transcription_result = None
        workspace = self.subtitle_workspace
        workspace.dirty_changed.connect(self._schedule_subtitle_draft)
        workspace.dirty_changed.connect(self._on_review_edits_changed)
        workspace.processing_changed.connect(self._on_draft_processing_changed)
        workspace.model.dataChanged.connect(self._schedule_subtitle_draft)
        workspace.model.modelReset.connect(self._schedule_subtitle_draft)
        workspace.model.layoutChanged.connect(self._schedule_subtitle_draft)
        workspace.gap_scan_changed.connect(self._schedule_subtitle_draft)
        workspace.review_state_changed.connect(self._schedule_subtitle_draft)
        workspace.review_draft_recovered.connect(self._show_draft_recovered)
        workspace.review_draft_stale.connect(self._show_stale_draft)
        workspace.project_loaded.connect(self._on_review_project_loaded)

    def _sync_workflow_tabs(self, *_args) -> None:
        """Show `ASR 核查` tab only in `pro` mode (or while currently inspecting it), keeping default flow to 5 steps."""
        show_asr = (
            str(cfg.asr_review_mode.value or "smart").strip().lower() == "pro"
            or self.stackedWidget.currentWidget() is self.asr_review_interface
        )
        asr_item = self.pivot.items.get("ASRReviewInterface")
        if asr_item is not None:
            asr_item.setVisible(show_asr)
        if show_asr:
            labels = (
                ("TaskCreationInterface", self.tr("1  创建任务")),
                ("TranscriptionInterface", self.tr("2  语音转录")),
                ("ASRReviewInterface", self.tr("3  ASR 核查")),
                ("SubtitleInterface", self.tr("4  字幕翻译")),
                ("SubtitleReviewInterface", self.tr("5  字幕审校")),
                ("VideoSynthesisInterface", self.tr("6  视频合成")),
            )
        else:
            labels = (
                ("TaskCreationInterface", self.tr("1  创建任务")),
                ("TranscriptionInterface", self.tr("2  语音转录")),
                ("SubtitleInterface", self.tr("3  字幕翻译")),
                ("SubtitleReviewInterface", self.tr("4  字幕审校")),
                ("VideoSynthesisInterface", self.tr("5  视频合成")),
            )
        for route_key, text in labels:
            if route_key in self.pivot.items:
                self.pivot.setItemText(route_key, text)
        self.pivot._adjustIndicatorPos()
        self.pivot.update()

    def set_batch_conflict_checker(self, checker) -> None:
        self._batch_conflict_checker = checker

    def busy_reason(self, *, media_path=None, ignore_transcription: bool = False):
        if self.task_creation_interface.is_downloading:
            return self.tr("请等待当前链接下载完成")
        if self.subtitle_workspace.is_processing:
            return self.tr("请等待当前字幕处理或审校任务完成后再开始新任务")
        if not ignore_transcription and self.transcription_interface.is_processing:
            return self.tr("请等待当前语音转录任务完成后再开始新任务")
        if self.video_synthesis_interface.is_processing:
            return self.tr("请等待当前视频合成任务完成后再开始新任务")
        if media_path and callable(self._batch_conflict_checker):
            reason = self._batch_conflict_checker(media_path)
            if reason:
                return reason
        return None

    def mark_exit_draft_finalized(self) -> None:
        self._exit_draft_finalized = True

    @property
    def is_processing(self) -> bool:
        return (self.task_creation_interface.is_downloading
                or self.subtitle_workspace.is_processing or self.transcription_interface.is_processing
                or self.video_synthesis_interface.is_processing)

    def _schedule_review_position(self, *_):
        if self.stackedWidget.currentWidget() is self.subtitle_review_interface:
            self._review_position_timer.start()

    def _remember_last_session(self, *, leaving_review=False) -> None:
        if not leaving_review and self.stackedWidget.currentWidget() is not self.subtitle_review_interface:
            return
        target = self.subtitle_workspace.subtitle_path
        if not target or Path(target).resolve() == self._completed_review_source:
            return
        media = str(
            self.subtitle_workspace.audition_media_path
            or getattr(self.subtitle_workspace.task, "video_path", "")
            or ""
        ).strip()
        work_out = str(self.subtitle_workspace.project_service.resolve_save_target(publish=False) or "").strip()
        pub_out = str(self.subtitle_workspace.project_service.resolve_save_target(publish=True) or "").strip()
        _save_last_session(
            target,
            media,
            target_language=self.subtitle_workspace.effective_target_language(),
            work_output_path=work_out,
            publish_output_path=pub_out,
            review_position={
                **self.subtitle_review_interface.review_position(),
                "batch_file": self.subtitle_workspace.batch_review_file_path or "",
                "batch_layout": self.subtitle_workspace.batch_review_layout,
            },
        )
        self.task_creation_interface.refresh_last_session()

    def _on_review_project_loaded(self, _path: str) -> None:
        self._exit_draft_finalized = False
        self._completed_review_source = None
        if self.stackedWidget.currentWidget() is self.subtitle_review_interface:
            self._remember_last_session()

    def _on_review_edits_changed(self, dirty: bool) -> None:
        if dirty:
            self._exit_draft_finalized = False
        if dirty and self.stackedWidget.currentWidget() is self.subtitle_review_interface:
            self._completed_review_source = None
            self._remember_last_session()

    def _complete_review_session(self, subtitle_path: str) -> None:
        if not subtitle_path:
            return
        source = Path(subtitle_path).resolve()
        current = self.subtitle_workspace.subtitle_path
        if current and Path(current).resolve() == source:
            self._completed_review_source = source
        last_session = _load_last_session()
        if last_session and Path(last_session["subtitle_path"]).resolve() == source:
            _clear_last_session()
        self.task_creation_interface.refresh_last_session()

    def _on_workflow_finished(self) -> None:
        session = self._synthesis_review_session
        self._synthesis_review_session = None
        if session is None:
            return
        output_subtitle, source, snapshot = session
        task = self.video_synthesis_interface.task
        if not task or not task.subtitle_path or Path(task.subtitle_path).resolve() != output_subtitle:
            return
        workspace = self.subtitle_workspace
        if (workspace.subtitle_path and Path(workspace.subtitle_path).resolve() == source
                and (workspace.has_unsaved_changes or workspace.state_snapshot != snapshot)):
            return
        self._complete_review_session(str(source))

    def _focus_review_item(self, item_id):
        from app.components.subtitle_edit_controls import reveal_review_item

        source = self.subtitle_workspace.review_service.build_queue(scope="source")
        page = (self.asr_review_interface if any(it.item_id == item_id for it in source)
                else self.subtitle_review_interface)
        self.stackedWidget.setCurrentWidget(page)
        self.pivot.setCurrentItem(page.objectName())
        return reveal_review_item(page, item_id)

    def resume_last_session(
        self,
        subtitle_path: str,
        video_path: str = "",
        target_language: str = "",
        *,
        work_output_path: str = "",
        publish_output_path: str = "",
        batch_review: bool = False,
        batch_config=None,
    ) -> bool:
        busy = self.busy_reason(media_path=video_path or None)
        if busy:
            self._show_busy_message(busy)
            return False
        resolved_lang = str(target_language or "").strip()
        resolved_work = str(work_output_path or "").strip()
        resolved_pub = str(publish_output_path or "").strip()
        last = _load_last_session()
        review_position = {}
        if last and Path(last["subtitle_path"]).resolve() == Path(subtitle_path).resolve():
            review_position = last.get("review_position") or {}
            if not resolved_lang:
                resolved_lang = str(last.get("target_language") or "").strip()
            if not resolved_work:
                resolved_work = str(last.get("work_output_path") or "").strip()
            if not resolved_pub:
                resolved_pub = str(last.get("publish_output_path") or "").strip()
        batch_layout = None
        if not batch_review and review_position.get("batch_file"):
            from app.core.entities import BatchTaskStatus

            batch = getattr(self.window(), "batchProcessInterface", None)
            key = review_position["batch_file"]
            task = batch.batch_thread.current_tasks.get(key) if batch and isinstance(key, str) else None
            source = task.source_subtitle_path if task else None
            if task and (not source or not Path(source).is_file()):
                source = task.subtitle_output_path
            if (not source or task.status != BatchTaskStatus.NEEDS_REVIEW
                    or Path(source).resolve() != Path(subtitle_path).resolve()
                    or not video_path or Path(key).resolve() != Path(video_path).resolve()):
                InfoBar.warning(self.tr("无法恢复批量审校"), self.tr("任务状态已变化，请从批量队列重新打开。"),
                                duration=4000, parent=self)
                return False
            batch_review = True
            batch_config = task.subtitle_config
            video_path = key
            resolved_work = task.subtitle_output_path or resolved_work
            batch_layout = review_position.get("batch_layout")
            if batch_layout not in ("原文在上", "译文在上", "仅原文", "仅译文"):
                batch_layout = getattr(task.subtitle_config, "subtitle_layout", None) or cfg.subtitle_layout.value
        if not self.subtitle_review_interface.load_subtitle_file(
            subtitle_path,
            video_path=video_path or None,
            target_language=resolved_lang or None,
            work_output_path=resolved_work or None,
            publish_output_path=resolved_pub or None,
        ):
            return False
        if batch_review:
            self.subtitle_workspace.batch_review_file_path = video_path
            self.subtitle_workspace.batch_review_config = batch_config
            if batch_layout:
                self.subtitle_review_interface._set_delivery_layout(batch_layout)
        self.open_subtitle_review()
        self.subtitle_review_interface._refresh_confirm_action_text()
        self.subtitle_review_interface.restore_review_position(review_position)
        self._remember_last_session()
        return True

    def open_subtitle_file_from_home(self, file_path: str) -> bool:
        """Route an imported subtitle file directly to Translation or Review without speech transcription."""
        busy = self.busy_reason()
        if busy:
            self._show_busy_message(busy)
            return False
        try:
            parsed = ASRData.from_subtitle_file(file_path)
            has_translations = any(bool((seg.translated_text or "").strip()) for seg in parsed.segments)
        except Exception:
            has_translations = False
        if has_translations or not cfg.need_translate.value:
            if not self.subtitle_review_interface.load_subtitle_file(file_path):
                return False
            self.open_subtitle_review()
            return True
        if not self.subtitle_optimization_interface.load_subtitle_file(file_path):
            return False
        self.stackedWidget.setCurrentWidget(self.subtitle_optimization_interface)
        self.pivot.setCurrentItem(self.subtitle_optimization_interface.objectName())
        return True

    def _schedule_subtitle_draft(self, *_args) -> None:
        if self.subtitle_workspace.has_unsaved_changes and not self.subtitle_workspace.is_processing:
            self._draft_timer.start()
        else:
            self._draft_timer.stop()

    def flush_subtitle_draft(self) -> None:
        if self._exit_draft_finalized:
            return
        if not self.subtitle_workspace.is_processing:
            self._write_subtitle_draft()

    def save_subtitle_draft_on_exit(self) -> bool:
        workspace = self.subtitle_workspace
        if (workspace.is_processing and not workspace.is_processing_for(self.subtitle_review_interface)
                and not workspace.is_processing_for(self.asr_review_interface)):
            # The translation pipeline can temporarily display intermediate rows.
            ok = workspace.project_service.has_current_review_draft()
            if ok:
                self._exit_draft_finalized = True
            return ok
        ok = self._write_subtitle_draft()
        if ok:
            self._exit_draft_finalized = True
        return ok

    def _on_draft_processing_changed(self, busy: bool) -> None:
        self._schedule_subtitle_draft()
        if busy:
            # Processing starts after this signal, while the editor still contains the reviewed rows.
            self._write_subtitle_draft()

    def _write_subtitle_draft(self) -> bool:
        try:
            written = self.subtitle_workspace.project_service.save_review_draft()
        except (OSError, ValueError) as error:
            if not self._draft_save_failed:
                InfoBar.warning(self.tr("字幕草稿保存失败"), str(error), duration=5000, parent=self)
            self._draft_save_failed = True
            return False
        self._draft_save_failed = False
        if written:
            self.subtitle_review_interface.note_draft_saved()
        return written

    def _show_draft_recovered(self, _path: str) -> None:
        InfoBar.info(self.tr("已恢复字幕草稿"), self.tr("可以继续审校或保存正式字幕"), duration=4500, parent=self)

    def _show_stale_draft(self, path: str) -> None:
        notice = InfoBar.warning(
            self.tr("发现未载入的字幕草稿"), self.tr("项目版本已更新或草稿无法读取，草稿文件仍保留。"),
            duration=6500, parent=self,
        )
        notice.setToolTip(path)

    def switch_to_transcription(self, file_path):
        busy = self.busy_reason(media_path=file_path)
        if busy:
            self._show_busy_message(busy)
            return
        downloaded_sub = self.task_creation_interface.consume_downloaded_subtitle(file_path)
        if self.task_creation_interface.ocr_selected:
            from app.core.entities import TranscribeTask
            self.task_creation_interface.set_ocr_selected(False)
            self._start_stage(self.transcription_interface, lambda path, **kw: TranscribeTask(
                file_path=path, use_ocr=True, **kw), file_path)
            return
        extra = {"downloaded_subtitle_path": downloaded_sub} if downloaded_sub else {}
        self._start_stage(self.transcription_interface, TaskFactory.create_transcribe_task, file_path, **extra)

    def switch_to_asr_review(self, file_path, video_path):
        """Enter `ASR 核查` after transcription; auto-advances in `fast`/`smart` modes without flashing hidden tab, pauses in `pro`."""
        busy = self.busy_reason(media_path=video_path, ignore_transcription=True)
        if busy:
            self._show_busy_message(busy)
            return
        current_widget = self.stackedWidget.currentWidget()
        current_sub = self.subtitle_workspace.subtitle_path
        editing_other_project = bool(
            current_sub
            and os.path.normcase(os.path.abspath(current_sub))
            != os.path.normcase(os.path.abspath(str(file_path)))
            and (
                self.subtitle_workspace.has_unsaved_changes
                or current_widget in (self.subtitle_optimization_interface, self.subtitle_review_interface)
            )
        )
        if editing_other_project:
            self._pending_transcription_result = (str(file_path), str(video_path or ""))
            InfoBar.info(
                self.tr("后台转录已完成"),
                self.tr("已保存为 {0}；检测到正在编辑其他字幕，未自动切换或启动翻译。").format(Path(file_path).name),
                duration=6000,
                parent=self,
            )
            return
        self._pending_transcription_result = None
        mode = str(cfg.asr_review_mode.value or "smart").strip().lower()
        task = self.transcription_interface.task
        if getattr(task, "use_ocr", False) and task.output_path == file_path:
            mode = "pro"
        if mode == "pro":
            self.stackedWidget.setCurrentWidget(self.asr_review_interface)
            self._sync_workflow_tabs()
            self.pivot.setCurrentItem(self.asr_review_interface.objectName())
        self.asr_review_interface.enter_from_transcription(
            file_path, video_path, mode=mode
        )

    def switch_to_subtitle_optimization(self, file_path, video_path):
        normalized_video = video_path or None
        self._start_stage(
            self.subtitle_optimization_interface,
            TaskFactory.create_subtitle_task,
            file_path,
            normalized_video,
            need_next_task=bool(normalized_video),
            reuse_loaded_project=True,
        )

    def switch_to_subtitle_review(self, video_path, subtitle_path):
        """Transition seamlessly from `4 字幕翻译` into `5 字幕审校` with shared live state."""
        self.subtitle_workspace.pending_synthesis = (video_path, subtitle_path)
        self.open_subtitle_review()

    def open_subtitle_review(self):
        self.stackedWidget.setCurrentWidget(self.subtitle_review_interface)
        self.pivot.setCurrentItem(self.subtitle_review_interface.objectName())

    def switch_to_video_synthesis(self, video_path, subtitle_path):
        if not video_path:
            return
        if is_audio_only_media(video_path):
            source = self.subtitle_workspace.subtitle_path
            if source:
                self._complete_review_session(str(source))
            InfoBar.success(
                self.tr("字幕文件已就绪"),
                str(subtitle_path),
                duration=4500,
                parent=self,
            )
            return
        busy = self.busy_reason(media_path=video_path)
        if busy:
            self._show_busy_message(busy)
            return
        page = self.video_synthesis_interface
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
            source = self.subtitle_workspace.subtitle_path
            self._synthesis_review_session = (
                Path(task.subtitle_path).resolve(), Path(source).resolve(), self.subtitle_workspace.state_snapshot,
            ) if source and task.subtitle_path else None
            self.stackedWidget.setCurrentWidget(page)
            self.pivot.setCurrentItem(page.objectName())
            if task.synthesis_config.need_video:
                page.process()
        except Exception as error:
            InfoBar.error(self.tr("无法启动任务"), str(error), duration=8000, parent=self)

    def _show_busy_message(self, message: str = ""):
        InfoBar.warning(
            self.tr("任务处理中"),
            message or self.tr("请等待当前任务完成后再开始新任务"),
            duration=3000,
            parent=self,
        )

    def _start_stage(
        self, page, factory, *paths, need_next_task: bool = True, reuse_loaded_project: bool = False, **kwargs
    ):
        media_hint = paths[1] if len(paths) >= 2 else (paths[0] if page is self.transcription_interface and paths else None)
        busy = self.busy_reason(media_path=media_hint)
        if busy:
            self._show_busy_message(busy)
            return
        try:
            task = factory(*paths, need_next_task=need_next_task, **kwargs)
            task_options = {"reuse_loaded_project": True} if reuse_loaded_project else {}
            if page.set_task(task, **task_options) is False:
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
        if self.subtitle_review_interface._tab_active and widget is not self.subtitle_review_interface:
            self._review_position_timer.stop()
            self._remember_last_session(leaving_review=True)
        self.asr_review_interface.set_tab_active(widget is self.asr_review_interface)
        self.subtitle_optimization_interface.set_tab_active(widget is self.subtitle_optimization_interface)
        self.subtitle_review_interface.set_tab_active(widget is self.subtitle_review_interface)
        if widget:
            self.page_scroll.verticalScrollBar().setValue(0)
            self._sync_workflow_tabs()
            self.pivot.setCurrentItem(widget.objectName())
            if widget is self.task_creation_interface:
                self.task_creation_interface.refresh_last_session()
            elif widget is self.asr_review_interface:
                self.asr_review_interface.on_activated()
            elif widget is self.subtitle_review_interface:
                self.subtitle_review_interface.on_activated()
                self._remember_last_session()

    def _preferred_subtitle_page(self):
        current = self.stackedWidget.currentWidget()
        if current in (self.subtitle_review_interface, self.subtitle_optimization_interface):
            return current
        model = self.subtitle_workspace.model
        has_translations = bool(
            model is not None
            and any((row.get("translated_subtitle") or "").strip() for row in (model._data or {}).values())
        )
        return self.subtitle_review_interface if has_translations else self.subtitle_optimization_interface

    def focus_subtitle_row(self, row_index: int, term_label: str = "") -> None:
        target = self._preferred_subtitle_page()
        self.stackedWidget.setCurrentWidget(target)
        self.pivot.setCurrentItem(target.objectName())
        if hasattr(target, "focus_subtitle_row"):
            target.focus_subtitle_row(row_index, term_label=term_label)

    def retranslate_subtitle_rows(self, row_indices: list) -> None:
        if not row_indices:
            return
        target = self._preferred_subtitle_page()
        self.stackedWidget.setCurrentWidget(target)
        self.pivot.setCurrentItem(target.objectName())
        if hasattr(target, "retranslate_selected_rows"):
            target.retranslate_selected_rows(row_indices)

    def begin_shutdown(self):
        # Keep receiving worker cleanup signals, but never chain a queued
        # result into the next page once the user has confirmed exit.
        for page in (self.task_creation_interface, self.transcription_interface,
                     self.asr_review_interface, self.subtitle_optimization_interface,
                     self.subtitle_review_interface, self.video_synthesis_interface):
            page.blockSignals(True)
        self.task_creation_interface.cancel_downloads()
        self.transcription_interface.begin_shutdown()

    def closeEvent(self, event):
        # 关闭事件，关闭所有子界面并清理共享播放器
        try:
            cfg.asr_review_mode.valueChanged.disconnect(self._sync_workflow_tabs)
        except (TypeError, RuntimeError):
            pass
        self._draft_timer.stop()
        self._review_position_timer.stop()
        self._remember_last_session()
        try:
            cfg.subtitle_layout.valueChanged.disconnect(self._schedule_review_position)
        except (TypeError, RuntimeError):
            pass
        self.flush_subtitle_draft()
        self.task_creation_interface.close()
        self.transcription_interface.close()
        self.asr_review_interface.close()
        self.subtitle_optimization_interface.close()
        self.subtitle_review_interface.close()
        self.video_synthesis_interface.close()
        self.audition_controller.player.cleanup()
        super().closeEvent(event)
