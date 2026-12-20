# -*- coding: utf-8 -*-
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from PyQt5.QtCore import QAbstractTableModel, QEvent, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent, QFont, QFontMetrics, QKeySequence, QPainter
from PyQt5.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QShortcut,
    QSizePolicy,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import Action, BodyLabel, CaptionLabel
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    FlowLayout,
    InfoBar,
    InfoBarPosition,
    MessageBoxBase,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    TableItemDelegate,
    TableView,
    TextEdit,
    TransparentDropDownPushButton,
    TransparentPushButton,
    TransparentToolButton,
    isDarkTheme,
    setFont,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.SubtitleSettingDialog import SubtitleSettingDialog
from app.components.audition_controller import AuditionController
from app.components.review_dialog_coordinator import ReviewDialogCoordinator
from app.components.subtitle_edit_controls import (
    bind_subtitle_edit_shortcuts, confirm_batch_subtitle_delete, confirm_subtitle_output,
    prompt_shift_subtitle_rows,
)
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    PageHeader,
    RADIUS_MD,
    SoftToggleButton,
    SurfaceCard,
    TaskProgressWidget,
    _connect_theme_listener,
    apply_page_font,
    apply_table_polish,
    mono_font,
    rgba_css,
)
from app.core.utils.get_subtitle_style import get_subtitle_style
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_MISMATCH,
    BASIS_STATUS_PROPOSED_CORRECTION,
    BASIS_STATUS_SOURCE_CHANGED,
    compute_basis_text_hash,
    is_manual_review_flag,
    is_translation_basis_mismatched,
    matches_trimmed_correction,
    trim_subtitle_ending,
)
from app.core.bk_asr.gap_review import (
    gap_store_path, load_gap_store, replace_gap_scan_records, save_gap_store, sync_gap_records,
)
from app.core.entities import (
    OutputSubtitleFormatEnum,
    SubtitleConfig,
    SubtitleTask,
    SupportedSubtitleFormats,
    TargetLanguageEnum,
    TranslatorServiceEnum,
)
from app.core.subtitle_processor.errors import (
    format_row_keys,
    stage_display_name,
    truncate_preview,
)
from app.core.subtitle_processor.rate_limit import normalize_llm_credentials
from app.core.utils.logger import setup_logger
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.subtitle_cleaner import recheck_ignored_cues
from app.core.subtitle_processor.translate import OpenAITranslator, TranslatorFactory, TranslatorType
from app.core.subtitle_processor.translation_alignment import assess_content_risks, make_translation_row
from app.core.subtitle_processor.translation_context import (
    ProjectTranslationContext,
    format_glossary_lines,
    parse_glossary_lines,
)
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    load_review_subtitle,
    remember_translation_project,
)
from app.core.subtitle_workspace import AsyncWriteGuard, SubtitleWorkspace
from app.core.task_factory import TaskFactory, clean_subtitle_stem
from app.core.subtitle_media import MEDIA_SUFFIXES, find_media, remember_media
from app.core.utils.cancellation import check_cancelled
from app.core.utils.get_subtitle_style import get_subtitle_style
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from app.thread.subtitle_thread import SubtitleThread


# Compatibility re-exports for components/threads extracted in Phase 2A.
from app.components.prompt_dialog import (  # noqa: F401
    PromptDialog,
    format_structured_prompt,
    parse_structured_prompt,
)
from app.components.subtitle_table_model import (  # noqa: F401
    ROLE_CELL_BADGE,
    ROLE_ROW_SEMANTIC,
    SubtitleTableDelegate,
    SubtitleTableModel,
)
from app.thread.retranslate_rows_thread import RetranslateRowsThread  # noqa: F401


class SubtitleInterface(QWidget):
    finished = pyqtSignal(str, str)
    review_requested = pyqtSignal(str, str)
    go_to_review_requested = pyqtSignal()

    def __init__(
        self,
        parent=None,
        *,
        workspace: SubtitleWorkspace | None = None,
        delegate_review_to_parent: bool = False,
        audition_controller: AuditionController | None = None,
    ):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._delegate_review_to_parent = bool(delegate_review_to_parent)
        self._tab_active = True
        if workspace is None:
            workspace = SubtitleWorkspace(model=SubtitleTableModel(""), parent=self)
        elif workspace.model is None:
            workspace.model = SubtitleTableModel("")
        self.workspace = workspace
        self.edit_service = workspace.edit_service
        self.project_service = workspace.project_service
        self.review_service = workspace.review_service
        self.workspace.register_processing_snapshot_provider(self.snapshot_processing_rows)
        if not self.workspace.custom_prompt_text:
            self.workspace.custom_prompt_text = cfg.custom_prompt_text.value

        self._audition_row = -1
        self._review_filter = "all"
        self._has_hidden_rows = False
        self._hidden_review_rows = set()
        self._review_ui_dirty = False
        self._review_refresh_timer = QTimer(self)
        self._review_refresh_timer.setSingleShot(True)
        self._review_refresh_timer.setInterval(80)
        self._review_refresh_timer.timeout.connect(self._flush_review_ui_refresh)
        self._last_error_detail = None
        self._pending_error_detail = None
        self._last_skipped_rows = []
        self._skip_optimize_keys = set()
        self._skip_translate_keys = set()
        self._resume_checkpoint = None
        self._failed_nav_cursor = -1
        self._confirm_tone = "success"
        self.retranslate_thread = None
        self._retranslate_applied_count = 0
        self._retranslate_rejected_count = 0
        self._last_bottom_error = ""
        self._owns_audition_controller = audition_controller is None
        self.audition_controller = audition_controller or AuditionController(
            self.workspace, self, prefix="caption-sub-audition-"
        )
        self._audio_player = self.audition_controller.player
        self.dialog_coordinator = ReviewDialogCoordinator(
            self, self.workspace, self.audition_controller
        )
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._init_ui()
        self._setup_signals()
        self._update_prompt_button_style()
        self.set_values()
        self._sync_processing_controls(self.is_processing)
        apply_page_font(self)

    @property
    def task(self):
        return self.workspace.task

    @task.setter
    def task(self, value):
        self.workspace.task = value

    @property
    def subtitle_path(self):
        return self.workspace.subtitle_path

    @subtitle_path.setter
    def subtitle_path(self, value):
        self.workspace.subtitle_path = value

    @property
    def _audition_media_path(self):
        return self.workspace.audition_media_path

    @_audition_media_path.setter
    def _audition_media_path(self, value):
        self.workspace.audition_media_path = value

    @property
    def _state_snapshot(self):
        return self.workspace.state_snapshot

    @_state_snapshot.setter
    def _state_snapshot(self, value):
        self.workspace.state_snapshot = value

    @property
    def _gap_records(self):
        return self.workspace.gap_records

    @_gap_records.setter
    def _gap_records(self, value):
        self.workspace.gap_records = list(value) if value is not None else []

    @property
    def _pending_synthesis(self):
        return self.workspace.pending_synthesis

    @_pending_synthesis.setter
    def _pending_synthesis(self, value):
        self.workspace.pending_synthesis = value

    @property
    def _dirty(self) -> bool:
        return self.workspace.dirty

    @_dirty.setter
    def _dirty(self, value: bool):
        self.workspace.dirty = bool(value)

    @property
    def is_processing(self) -> bool:
        return self.workspace.is_processing

    @is_processing.setter
    def is_processing(self, value: bool):
        self.workspace.set_processing(self, bool(value))

    @property
    def custom_prompt_text(self) -> str:
        return self.workspace.custom_prompt_text

    @custom_prompt_text.setter
    def custom_prompt_text(self, value: str):
        self.workspace.custom_prompt_text = value or ""

    def _init_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setObjectName("main_layout")
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(10)
        subtitle_hint = (
            self.tr("配置翻译参数与文稿提示 · 完成后自动进入「字幕审校」")
            if self._delegate_review_to_parent
            else self.tr("点击「试听」听原声 · 双击编辑 · Esc 停止试听")
        )
        self.page_header = PageHeader(
            self.tr("字幕翻译"),
            subtitle_hint,
            self,
        )
        self.main_layout.addWidget(self.page_header)

        self._setup_top_layout()
        self._setup_review_bar()
        self._setup_failure_banner()
        self._setup_confirm_banner()
        self._setup_subtitle_table()
        self._setup_row_detail_bar()
        self._setup_bottom_layout()

    def set_values(self):
        self.layout_button.setText(cfg.subtitle_layout.value)
        self.optimize_button.setChecked(cfg.need_optimize.value)
        self.target_language_button.setText(cfg.target_language.value.value)
        self._sync_translation_controls(cfg.need_translate.value)

    def _sync_translation_controls(self, checked: bool):
        self.translate_button.setChecked(checked)
        self.target_language_button.setEnabled(checked)
        self._update_optimize_hint()

    def _update_optimize_hint(self):
        llm_translate = (
            cfg.need_translate.value
            and cfg.translator_service.value == TranslatorServiceEnum.OPENAI
        )
        self.optimize_button.setEnabled(not llm_translate)
        if llm_translate:
            self.optimize_button.setToolTip(
                self.tr("当前由 LLM 在翻译时一并校对原文（已内置同音词与专名校对），自动跳过单独字幕校正")
            )
        else:
            self.optimize_button.setToolTip(self.tr("使用大模型单独校正字幕原文"))

    def _setup_review_bar(self):
        """Compact filter & quick-action bar for failed/flagged/corrected/untranslated rows."""
        self.review_bar = QWidget(self)
        bar_layout = QHBoxLayout(self.review_bar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        bar_layout.setSpacing(8)

        self.filter_all_btn = SoftToggleButton(
            self.tr("全部"), parent=self.review_bar, tone="accent", pill=True, show_dot=False, compact=True
        )
        self.filter_failed_btn = SoftToggleButton(
            self.tr("处理失败"), parent=self.review_bar, tone="danger", pill=True, show_dot=True, compact=True
        )
        self.filter_flagged_btn = SoftToggleButton(
            self.tr("需复核译文"), parent=self.review_bar, tone="warning", pill=True, show_dot=True, compact=True
        )
        self.filter_corrected_btn = SoftToggleButton(
            self.tr("有校正原文"), parent=self.review_bar, tone="info", pill=True, show_dot=True, compact=True
        )
        self.filter_untranslated_btn = SoftToggleButton(
            self.tr("待补翻"), parent=self.review_bar, tone="success", pill=True, show_dot=True, compact=True
        )
        self._filter_buttons = {
            "all": self.filter_all_btn,
            "failed": self.filter_failed_btn,
            "flagged": self.filter_flagged_btn,
            "corrected": self.filter_corrected_btn,
            "untranslated": self.filter_untranslated_btn,
        }
        for mode, btn in self._filter_buttons.items():
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            btn.clicked.connect(lambda checked, m=mode: self._set_review_filter(m))
            bar_layout.addWidget(btn)
        self.filter_all_btn.setChecked(True)

        bar_layout.addStretch(1)

        self.adopt_all_corrected_btn = TransparentPushButton(
            FIF.ACCEPT, self.tr("全部采用校正原文"), self.review_bar
        )
        self.adopt_all_corrected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.adopt_all_corrected_btn, 12)
        self.adopt_all_corrected_btn.clicked.connect(self.adopt_all_corrected_rows)
        bar_layout.addWidget(self.adopt_all_corrected_btn)

        self.translate_untranslated_btn = TransparentPushButton(
            FIF.SYNC, self.tr("补翻未译行"), self.review_bar
        )
        self.translate_untranslated_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.translate_untranslated_btn, 12)
        self.translate_untranslated_btn.clicked.connect(self.retranslate_untranslated_rows)
        bar_layout.addWidget(self.translate_untranslated_btn)

        self.review_bar.hide()
        self.main_layout.addWidget(self.review_bar)

    def _setup_failure_banner(self):
        """Inline diagnostic banner highlighting failed rows with one-click locate & skip actions."""
        self.failure_banner = QFrame(self)
        self.failure_banner.setObjectName("SubtitleFailureBanner")
        self.failure_banner.setAttribute(Qt.WA_StyledBackground, True)

        banner_layout = QVBoxLayout(self.failure_banner)
        banner_layout.setContentsMargins(14, 10, 12, 10)
        banner_layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)

        self.failure_title_label = BodyLabel("", self.failure_banner)
        header_row.addWidget(self.failure_title_label)
        header_row.addStretch(1)

        self.locate_failed_btn = TransparentPushButton(
            FIF.SEARCH, self.tr("定位失败行"), self.failure_banner
        )
        self.locate_failed_btn.setFixedHeight(28)
        setFont(self.locate_failed_btn, 12)
        self.locate_failed_btn.setToolTip(self.tr("在字幕列表中高亮并滚动到失败行"))
        self.locate_failed_btn.clicked.connect(lambda: self.locate_failed_row())
        header_row.addWidget(self.locate_failed_btn)

        self.skip_failed_btn = PushButton(
            FIF.RIGHT_ARROW, self.tr("跳过失败行并继续"), self.failure_banner
        )
        self.skip_failed_btn.setFixedHeight(28)
        setFont(self.skip_failed_btn, 12)
        self.skip_failed_btn.setToolTip(self.tr("跳过当前失败行（校正保留原文 / 翻译留空待补翻）并继续处理"))
        self.skip_failed_btn.clicked.connect(
            lambda: self.skip_failed_rows_and_continue(skip_all_future=False)
        )
        header_row.addWidget(self.skip_failed_btn)

        self.skip_all_failed_btn = TransparentPushButton(
            FIF.PLAY, self.tr("自动跳过后续失败"), self.failure_banner
        )
        self.skip_all_failed_btn.setFixedHeight(28)
        setFont(self.skip_all_failed_btn, 12)
        self.skip_all_failed_btn.setToolTip(self.tr("跳过本次及后续所有异常行并完成处理，结束后统一汇总"))
        self.skip_all_failed_btn.clicked.connect(
            lambda: self.skip_failed_rows_and_continue(skip_all_future=True)
        )
        header_row.addWidget(self.skip_all_failed_btn)

        self.toggle_error_detail_btn = TransparentPushButton(
            FIF.INFO, self.tr("查看详情"), self.failure_banner
        )
        self.toggle_error_detail_btn.setFixedHeight(28)
        setFont(self.toggle_error_detail_btn, 12)
        self.toggle_error_detail_btn.clicked.connect(self._toggle_failure_detail)
        header_row.addWidget(self.toggle_error_detail_btn)

        self.dismiss_failure_btn = TransparentToolButton(FIF.CLOSE, self.failure_banner)
        self.dismiss_failure_btn.setFixedSize(28, 28)
        self.dismiss_failure_btn.setToolTip(self.tr("收起提示栏"))
        self.dismiss_failure_btn.clicked.connect(self.failure_banner.hide)
        header_row.addWidget(self.dismiss_failure_btn)

        banner_layout.addLayout(header_row)

        self.failure_summary_label = CaptionLabel("", self.failure_banner)
        self.failure_summary_label.setWordWrap(True)
        self.failure_summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        banner_layout.addWidget(self.failure_summary_label)

        self.failure_detail_label = CaptionLabel("", self.failure_banner)
        self.failure_detail_label.setWordWrap(True)
        self.failure_detail_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.failure_detail_label.hide()
        banner_layout.addWidget(self.failure_detail_label)

        self.failure_banner.hide()
        self.main_layout.addWidget(self.failure_banner)

    def _setup_confirm_banner(self):
        """Post-translation human review checkpoint banner before video synthesis."""
        self.confirm_banner = QFrame(self)
        self.confirm_banner.setObjectName("SubtitleConfirmBanner")
        self.confirm_banner.setAttribute(Qt.WA_StyledBackground, True)

        banner_layout = QVBoxLayout(self.confirm_banner)
        banner_layout.setContentsMargins(14, 10, 12, 10)
        banner_layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)

        self.confirm_title_label = BodyLabel("", self.confirm_banner)
        header_row.addWidget(self.confirm_title_label)
        header_row.addStretch(1)

        self.confirm_adopt_btn = TransparentPushButton(
            FIF.ACCEPT, self.tr("采用校正原文"), self.confirm_banner
        )
        self.confirm_adopt_btn.setFixedHeight(28)
        setFont(self.confirm_adopt_btn, 12)
        self.confirm_adopt_btn.setToolTip(self.tr("将所有校正原文建议写入原文列"))
        self.confirm_adopt_btn.clicked.connect(self.adopt_all_corrected_rows)
        header_row.addWidget(self.confirm_adopt_btn)

        self.confirm_save_btn = TransparentPushButton(
            FIF.SAVE, self.tr("保存字幕"), self.confirm_banner
        )
        self.confirm_save_btn.setFixedHeight(28)
        setFont(self.confirm_save_btn, 12)
        self.confirm_save_btn.setToolTip(self.tr("将当前表格修改同步保存到输出字幕文件 (Ctrl+S)"))
        self.confirm_save_btn.clicked.connect(lambda: self.save_current_subtitle(notify=True))
        header_row.addWidget(self.confirm_save_btn)

        self.confirm_synthesis_btn = PushButton(
            FIF.VIDEO, self.tr("确认并合成视频"), self.confirm_banner
        )
        self.confirm_synthesis_btn.setFixedHeight(28)
        setFont(self.confirm_synthesis_btn, 12)
        self.confirm_synthesis_btn.setToolTip(self.tr("同步保存当前字幕并进入视频合成"))
        self.confirm_synthesis_btn.clicked.connect(self.confirm_and_proceed_to_synthesis)
        header_row.addWidget(self.confirm_synthesis_btn)

        self.dismiss_confirm_btn = TransparentToolButton(FIF.CLOSE, self.confirm_banner)
        self.dismiss_confirm_btn.setFixedSize(28, 28)
        self.dismiss_confirm_btn.setToolTip(self.tr("暂不合成，收起确认栏"))
        self.dismiss_confirm_btn.clicked.connect(self.confirm_banner.hide)
        header_row.addWidget(self.dismiss_confirm_btn)

        banner_layout.addLayout(header_row)

        self.confirm_summary_label = CaptionLabel("", self.confirm_banner)
        self.confirm_summary_label.setWordWrap(True)
        banner_layout.addWidget(self.confirm_summary_label)

        self.confirm_banner.hide()
        self.main_layout.addWidget(self.confirm_banner)

    def _setup_row_detail_bar(self):
        """Compact detail strip for inspecting the selected row's failure, correction, or review note."""
        self.row_detail_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        detail_layout = QHBoxLayout(self.row_detail_card)
        detail_layout.setContentsMargins(14, 8, 14, 8)
        detail_layout.setSpacing(8)

        self.row_detail_label = CaptionLabel("", self.row_detail_card)
        self.row_detail_label.setWordWrap(True)
        detail_layout.addWidget(self.row_detail_label, 1)

        self.audition_row_btn = TransparentPushButton(FIF.VOLUME, self.tr("试听"), self.row_detail_card)
        self.audition_row_btn.setFixedHeight(28)
        setFont(self.audition_row_btn, 12)
        self.audition_row_btn.setToolTip(self.tr("试听当前行原声 (Space / Alt+P)"))
        self.audition_row_btn.clicked.connect(lambda: self.audition_row())
        detail_layout.addWidget(self.audition_row_btn)

        self.retranscribe_row_btn = TransparentPushButton(FIF.MICROPHONE, self.tr("重听识别"), self.row_detail_card)
        self.retranscribe_row_btn.setFixedHeight(28)
        setFont(self.retranscribe_row_btn, 12)
        self.retranscribe_row_btn.setToolTip(self.tr("使用本地双模型重新识别当前行原声并对比替换"))
        self.retranscribe_row_btn.clicked.connect(self._retranscribe_current_row)
        detail_layout.addWidget(self.retranscribe_row_btn)

        self.skip_row_btn = PushButton(FIF.RIGHT_ARROW, self.tr("跳过此行并继续"), self.row_detail_card)
        self.skip_row_btn.setFixedHeight(28)
        setFont(self.skip_row_btn, 12)
        self.skip_row_btn.clicked.connect(self._skip_current_failed_row)
        self.skip_row_btn.hide()
        detail_layout.addWidget(self.skip_row_btn)

        self.delete_failed_row_btn = TransparentPushButton(FIF.DELETE, self.tr("删除此行"), self.row_detail_card)
        self.delete_failed_row_btn.setFixedHeight(28)
        setFont(self.delete_failed_row_btn, 12)
        self.delete_failed_row_btn.clicked.connect(self._delete_current_row)
        self.delete_failed_row_btn.hide()
        detail_layout.addWidget(self.delete_failed_row_btn)

        self.adopt_row_btn = PushButton(self.tr("采用此校正"), self.row_detail_card)
        self.adopt_row_btn.setFixedHeight(28)
        setFont(self.adopt_row_btn, 12)
        self.adopt_row_btn.clicked.connect(self._adopt_current_row_correction)
        detail_layout.addWidget(self.adopt_row_btn)

        self.reject_row_btn = TransparentPushButton(self.tr("拒绝此校正"), self.row_detail_card)
        self.reject_row_btn.setFixedHeight(28)
        setFont(self.reject_row_btn, 12)
        self.reject_row_btn.setToolTip(self.tr("保留原始 ASR 文本，并自动检测译文依据是否失配"))
        self.reject_row_btn.clicked.connect(self._reject_current_row_correction)
        detail_layout.addWidget(self.reject_row_btn)

        self.mark_reviewed_btn = PushButton(self.tr("标记已复核"), self.row_detail_card)
        self.mark_reviewed_btn.setFixedHeight(28)
        setFont(self.mark_reviewed_btn, 12)
        self.mark_reviewed_btn.clicked.connect(self._clear_current_row_note)
        detail_layout.addWidget(self.mark_reviewed_btn)

        # Keep secondary styling so the page retains strictly 1 solid primary CTA.
        self.retranslate_row_btn = PushButton(FIF.SYNC, self.tr("重新翻译此行"), self.row_detail_card)
        self.retranslate_row_btn.setFixedHeight(28)
        setFont(self.retranslate_row_btn, 12)
        self.retranslate_row_btn.clicked.connect(self._retranslate_current_row)
        detail_layout.addWidget(self.retranslate_row_btn)

        self.row_detail_card.hide()
        self.main_layout.addWidget(self.row_detail_card)

    def _setup_top_layout(self):
        # Header right actions: Export dropdown (secondary) + THE single Primary CTA
        save_menu = RoundMenu(parent=self)
        save_menu.view.setMaxVisibleItems(10)
        save_current_action = Action(FIF.SAVE, self.tr("保存当前字幕 (Ctrl+S)"))
        save_current_action.triggered.connect(lambda: self.save_current_subtitle(notify=True))
        save_menu.addAction(save_current_action)
        save_menu.addSeparator()
        for fmt in OutputSubtitleFormatEnum:
            action = Action(text=fmt.value)
            action.triggered.connect(
                lambda checked, f=fmt.value: self.on_save_format_clicked(f)
            )
            save_menu.addAction(action)
        save_menu.addSeparator()
        export_all_action = Action(FIF.LAYOUT, self.tr("导出全部排布 (.srt)"))
        export_all_action.triggered.connect(self.on_export_all_layouts_clicked)
        save_menu.addAction(export_all_action)

        if self._delegate_review_to_parent:
            self.go_review_button = PushButton(FIF.SEARCH, self.tr("前往审校"), self)
            self.go_review_button.setFixedHeight(CONTROL_HEIGHT)
            self.go_review_button.setToolTip(self.tr("进入「字幕审校」查看漏句复查、异常核查与译文对比"))
            self.go_review_button.clicked.connect(self.go_to_review_requested.emit)
            self.page_header.actions.addWidget(self.go_review_button)

        self.save_button = TransparentDropDownPushButton(self.tr("导出"), self, FIF.SAVE)
        self.save_button.setMenu(save_menu)
        self.save_button.setFixedHeight(CONTROL_HEIGHT)
        self.save_button.setToolTip(self.tr("保存或导出字幕文件"))
        self.page_header.actions.addWidget(self.save_button)

        self.start_button = PrimaryPushButton(self.tr("开始处理"), self, icon=FIF.PLAY)
        self.start_button.clicked.connect(
            lambda: self.start_subtitle_optimization(need_create_task=True)
        )
        self.start_button.setFixedHeight(CONTROL_HEIGHT)
        self.page_header.actions.addWidget(self.start_button)

        # Keep the controls at their preferred widths as the toolbar wraps.
        self.command_bar = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        bar_layout = FlowLayout(self.command_bar)
        bar_layout.setContentsMargins(8, 5, 8, 5)
        bar_layout.setHorizontalSpacing(6)
        bar_layout.setVerticalSpacing(4)

        # Group 1: File & Folder
        self.open_file_button = TransparentPushButton(FIF.FOLDER_ADD, self.tr("打开"), self.command_bar)
        self.open_file_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.open_file_button, 12)
        self.open_file_button.setToolTip(self.tr("打开字幕文件 (SRT / ASS / VTT)"))
        self.open_file_button.clicked.connect(self.on_file_select)
        bar_layout.addWidget(self.open_file_button)

        self.open_folder_button = TransparentToolButton(FIF.FOLDER, self.command_bar)
        self.open_folder_button.setFixedSize(COMPACT_CONTROL_HEIGHT, COMPACT_CONTROL_HEIGHT)
        self.open_folder_button.setToolTip(self.tr("打开字幕所在文件夹"))
        self.open_folder_button.clicked.connect(self.on_open_folder_clicked)
        bar_layout.addWidget(self.open_folder_button)

        # Group 2: Processing mode (soft translucent toggles + dropdowns)
        self.optimize_button = SoftToggleButton(
            FIF.EDIT, self.tr("字幕校正"), self.command_bar, tone="accent", compact=True
        )
        self.optimize_button.clicked.connect(self.on_subtitle_optimization_changed)
        bar_layout.addWidget(self.optimize_button)

        self.translate_button = SoftToggleButton(
            FIF.LANGUAGE, self.tr("字幕翻译"), self.command_bar, tone="accent", compact=True
        )
        self.translate_button.clicked.connect(self.on_subtitle_translation_changed)
        bar_layout.addWidget(self.translate_button)

        self.target_language_button = TransparentDropDownPushButton(
            self.tr("翻译语言"), self.command_bar, FIF.GLOBE
        )
        self.target_language_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.target_language_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        setFont(self.target_language_button, 12)
        self.target_language_menu = RoundMenu(parent=self)
        self.target_language_menu.setMaxVisibleItems(10)
        for lang in TargetLanguageEnum:
            action = Action(text=lang.value)
            action.triggered.connect(
                lambda checked, l=lang.value: signalBus.target_language_changed.emit(l)
            )
            self.target_language_menu.addAction(action)
        self.target_language_button.setMenu(self.target_language_menu)
        bar_layout.addWidget(self.target_language_button)

        self.layout_button = TransparentDropDownPushButton(
            self.tr("字幕排布"), self.command_bar, FIF.LAYOUT
        )
        self.layout_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.layout_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        setFont(self.layout_button, 12)
        self.layout_menu = RoundMenu(parent=self)
        for layout_name in ["译文在上", "原文在上", "仅译文", "仅原文"]:
            action = Action(text=layout_name)
            action.triggered.connect(
                lambda checked, l=layout_name: signalBus.subtitle_layout_changed.emit(l)
            )
            self.layout_menu.addAction(action)
        self.layout_button.setMenu(self.layout_menu)
        bar_layout.addWidget(self.layout_button)

        # Group 3: Translation prompt & lightweight audition/relisten tools
        # (漏句复查与异常核查已独立收口至「4 字幕核查」页面)
        self.prompt_button = SoftToggleButton(
            FIF.DOCUMENT, self.tr("文稿提示"), self.command_bar, tone="success", compact=True, checkable=False
        )
        self.prompt_button.setToolTip(self.tr("配置作品背景、专有名词表与翻译风格"))
        self.prompt_button.clicked.connect(self.show_prompt_dialog)
        bar_layout.addWidget(self.prompt_button)

        self.audition_button = SoftToggleButton(
            FIF.VOLUME, self.tr("试听"), self.command_bar, tone="accent", compact=True, checkable=False
        )
        self.audition_button.setToolTip(self.tr("试听当前选中行原声 (Space / Alt+P，Esc 停止)"))
        self.audition_button.clicked.connect(lambda: self.audition_row())
        if self._delegate_review_to_parent:
            self.audition_button.hide()
        else:
            bar_layout.addWidget(self.audition_button)

        self.retranscribe_button = TransparentPushButton(FIF.MICROPHONE, self.tr("重听"), self.command_bar)
        self.retranscribe_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.retranscribe_button, 12)
        self.retranscribe_button.setToolTip(self.tr("使用本地双模型（Whisper + Qwen3-ASR）重新识别选中行原声"))
        self.retranscribe_button.clicked.connect(lambda: self.retranscribe_selected_rows())
        if self._delegate_review_to_parent:
            self.retranscribe_button.hide()
        else:
            bar_layout.addWidget(self.retranscribe_button)

        self.settings_button = TransparentToolButton(FIF.SETTING, self.command_bar)
        self.settings_button.setFixedSize(COMPACT_CONTROL_HEIGHT, COMPACT_CONTROL_HEIGHT)
        self.settings_button.setToolTip(self.tr("字幕分段与去标点设置"))
        self.settings_button.clicked.connect(self.show_subtitle_settings)
        bar_layout.addWidget(self.settings_button)

        self.main_layout.addWidget(self.command_bar)

    def _setup_subtitle_table(self):
        self.subtitle_table = TableView(self)
        self.model = self.workspace.model
        self.subtitle_table.setModel(self.model)
        self.subtitle_table.setItemDelegate(SubtitleTableDelegate(self.subtitle_table))
        apply_table_polish(self.subtitle_table, radius=RADIUS_MD)

        self.empty_state = QWidget(self.subtitle_table.viewport())
        self.empty_state.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setAlignment(Qt.AlignVCenter)
        empty_layout.setSpacing(6)
        empty_title = BodyLabel(self.tr("还没有字幕"), self.empty_state)
        empty_title.setAlignment(Qt.AlignCenter)
        empty_hint = CaptionLabel(self.tr("拖入 SRT / ASS 文件，或等待语音转录完成"), self.empty_state)
        empty_hint.setAlignment(Qt.AlignCenter)
        empty_hint.setWordWrap(True)
        empty_layout.addWidget(empty_title)
        empty_layout.addWidget(empty_hint)
        viewport_layout = QVBoxLayout(self.subtitle_table.viewport())
        viewport_layout.addWidget(self.empty_state)
        self.model.layoutChanged.connect(self.update_empty_state)
        self.model.modelReset.connect(self.update_empty_state)
        self.model.layoutChanged.connect(self.stop_audition)
        self.model.modelReset.connect(self.stop_audition)
        self.model.layoutChanged.connect(self._reset_review_filter)
        self.model.modelReset.connect(self._reset_review_filter)
        self.model.dataChanged.connect(self._on_table_data_changed)
        self.workspace.project_about_to_change.connect(self._commit_subtitle_editor)

        self.subtitle_table.setWordWrap(True)
        self.subtitle_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.subtitle_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.subtitle_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.subtitle_table.setColumnWidth(0, 124)
        self.subtitle_table.setColumnWidth(1, 114)

        # 配置垂直表头
        self.subtitle_table.verticalHeader().setVisible(True)
        self.subtitle_table.verticalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.subtitle_table.verticalHeader().setDefaultSectionSize(46)
        self.subtitle_table.verticalHeader().setMinimumWidth(32)

        self.subtitle_table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.subtitle_table.installEventFilter(self)
        if self.subtitle_table.selectionModel() is not None:
            self.subtitle_table.selectionModel().currentRowChanged.connect(
                lambda current, _prev: self._update_row_detail(current.row() if current.isValid() else -1)
            )
        # 添加右键菜单支持
        self.subtitle_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.subtitle_table.customContextMenuRequested.connect(self.show_context_menu)
        self.main_layout.addWidget(self.subtitle_table, 1)

    def update_empty_state(self):
        self.empty_state.setVisible(self.model.rowCount() == 0)

    def _set_review_filter(self, mode: str):
        self._review_filter = mode if mode in self._filter_buttons else "all"
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == self._review_filter)
        self._apply_review_filter()

    def set_tab_active(self, active: bool) -> None:
        self._tab_active = bool(active)
        if self._tab_active and self._review_ui_dirty:
            self._flush_review_ui_refresh()

    def _is_tab_sleeping(self) -> bool:
        if self._tab_active:
            return False
        host = self.parentWidget()
        return bool(host is not None and host.isVisible())

    def _reset_review_filter(self, *_):
        # Row numbers may now refer to another file or a different segment.
        self._hidden_review_rows = None
        self._refresh_review_ui()

    def _apply_review_filter(self, groups=None):
        if groups is None:
            groups = self.model.review_groups()
        matching = groups.get(self._review_filter)
        if matching is None and not self._has_hidden_rows:
            self._hidden_review_rows = set()
            return
        rows = range(self.model.rowCount())
        hidden = set(rows).difference(matching) if matching is not None else set()
        previous = self._hidden_review_rows
        changed = rows if previous is None else sorted(previous ^ hidden)
        if not changed:
            self._hidden_review_rows = hidden
            self._has_hidden_rows = bool(hidden)
            return
        updates = self.subtitle_table.updatesEnabled()
        self.subtitle_table.setUpdatesEnabled(False)
        try:
            for row in changed:
                if row < self.model.rowCount():
                    self.subtitle_table.setRowHidden(row, row in hidden)
        finally:
            self.subtitle_table.setUpdatesEnabled(updates)
        self._hidden_review_rows = hidden
        self._has_hidden_rows = bool(hidden)

    def _schedule_review_ui_refresh(self):
        self._review_ui_dirty = True
        if not self._review_refresh_timer.isActive():
            self._review_refresh_timer.start()

    def _flush_review_ui_refresh(self):
        if self._review_refresh_timer.isActive():
            self._review_refresh_timer.stop()
        if not self._review_ui_dirty:
            return
        self._review_ui_dirty = False
        self._refresh_review_ui()

    def _on_table_data_changed(self, top_left, bottom_right, roles):
        is_data_edit = (not roles) or (Qt.EditRole in roles)
        if not self.is_processing and is_data_edit:
            self._dirty = True
        if bottom_right.column() >= 2:
            if self.is_processing or self._is_tab_sleeping():
                self._schedule_review_ui_refresh()
            else:
                self._refresh_review_ui()
        else:
            if top_left.row() <= self._audition_row <= bottom_right.row():
                self.stop_audition()
            if self._pending_synthesis is not None:
                self._refresh_confirm_banner()

    def _refresh_review_ui(self, *_):
        self._review_ui_dirty = False
        if self._review_refresh_timer.isActive():
            self._review_refresh_timer.stop()
        groups = self.model.review_groups()
        counts = self.model.review_counts(groups)
        has_review_items = bool(
            counts["failed"] or counts["flagged"] or counts["corrected"] or counts["untranslated"]
        )
        if not has_review_items and self._review_filter != "all":
            self._review_filter = "all"
            for key, btn in self._filter_buttons.items():
                btn.setChecked(key == "all")
        if (
            self._last_error_detail
            and self._last_error_detail.get("failed_rows")
            and counts["failed"] == 0
        ):
            self.failure_banner.hide()
            self._last_error_detail = None
        self.filter_all_btn.setText(self.tr(f"全部 ({counts['total']})"))
        self.filter_failed_btn.setText(self.tr(f"处理失败 ({counts['failed']})"))
        self.filter_flagged_btn.setText(self.tr(f"需复核译文 ({counts['flagged']})"))
        self.filter_corrected_btn.setText(self.tr(f"有校正原文 ({counts['corrected']})"))
        self.filter_untranslated_btn.setText(self.tr(f"待补翻 ({counts['untranslated']})"))
        self.filter_failed_btn.setVisible(counts["failed"] > 0 or self._review_filter == "failed")
        self.filter_flagged_btn.setVisible(counts["flagged"] > 0 or self._review_filter == "flagged")
        self.filter_corrected_btn.setVisible(counts["corrected"] > 0 or self._review_filter == "corrected")
        self.filter_untranslated_btn.setVisible(counts["untranslated"] > 0 or self._review_filter == "untranslated")
        self.adopt_all_corrected_btn.setVisible(counts["corrected"] > 0)
        self.translate_untranslated_btn.setVisible(counts["untranslated"] > 0)
        if self._delegate_review_to_parent:
            # 审校操作已统一收口至「字幕审校」页，翻译页仅在存在处理失败行时显示筛选条
            self.review_bar.setVisible(counts["total"] > 0 and (counts["failed"] > 0 or self._review_filter != "all"))
        else:
            self.review_bar.setVisible(counts["total"] > 0 and (has_review_items or self._review_filter != "all"))
        self._apply_review_filter(groups)
        if self._pending_synthesis is not None:
            self._refresh_confirm_banner(counts)
        current = self.subtitle_table.currentIndex()
        self._update_row_detail(current.row() if current.isValid() else -1)

    def _clear_confirm_state(self):
        self._pending_synthesis = None
        if hasattr(self, "confirm_banner"):
            self.confirm_banner.hide()

    def _style_confirm_banner(self, tone: str | None = None):
        if tone:
            self._confirm_tone = tone
        pal = DesignTokens.semantic(self._confirm_tone)
        self.confirm_banner.setStyleSheet(
            f"#SubtitleConfirmBanner {{"
            f"  background-color: {rgba_css(pal['bg'])};"
            f"  border: 1px solid {rgba_css(pal['border'])};"
            f"  border-left: 3px solid {rgba_css(pal['bar'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.confirm_title_label.setStyleSheet(
            f"color: {rgba_css(pal['text'])}; font-weight: 600; font-size: 13px;"
        )
        self.confirm_summary_label.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_primary())}; font-size: 12px;"
        )

    def _refresh_confirm_banner(self, counts=None):
        if self._pending_synthesis is None or not hasattr(self, "confirm_banner"):
            return
        if not isinstance(counts, dict):
            counts = self.model.review_counts()
        pending_parts = []
        if counts["corrected"]:
            pending_parts.append(f"{counts['corrected']} 行有校正原文")
        if counts["flagged"]:
            pending_parts.append(f"{counts['flagged']} 行需复核译文")
        if counts["untranslated"]:
            pending_parts.append(f"{counts['untranslated']} 行待补翻")

        has_pending = bool(pending_parts)
        soft_mode = bool(cfg.soft_subtitle.value)
        auto_video = bool(cfg.need_video.value)

        if soft_mode:
            title = self.tr("字幕处理完成 · 请人工复核后确认输出")
            action_text = self.tr("确认字幕并完成")
            action_hint = self.tr("确认后将同步保存独立字幕文件")
        elif auto_video:
            title = self.tr("字幕处理完成 · 请人工复核后再合成视频")
            action_text = self.tr("确认并合成视频")
            action_hint = self.tr("确认后将同步保存字幕并开始合成视频")
        else:
            title = self.tr("字幕处理完成 · 请人工复核字幕")
            action_text = self.tr("保存并前往合成")
            action_hint = self.tr("确认后将同步保存字幕并进入视频合成页")

        self.confirm_title_label.setText(title)
        self.confirm_synthesis_btn.setText(action_text)
        self.confirm_adopt_btn.setVisible(counts["corrected"] > 0)
        self.confirm_save_btn.setText(self.tr("保存更改 *") if self._dirty else self.tr("保存字幕"))

        summary_items = []
        if has_pending:
            summary_items.append("待确认：" + "、".join(pending_parts))
        else:
            summary_items.append(self.tr("全部字幕已就绪"))
        summary_items.append(f"当前排布：{cfg.subtitle_layout.value}")
        if self._dirty:
            summary_items.append(self.tr("表格有未保存修改"))
        summary_items.append(action_hint)
        self.confirm_summary_label.setText("  ·  ".join(summary_items))
        self._style_confirm_banner("warning" if has_pending else "success")

    def _update_row_detail(self, row: int):
        self._update_audition_buttons(row)
        seg = self.model._data.get(str(row + 1)) if row >= 0 else None
        if not seg:
            self.row_detail_card.hide()
            return
        row_err = self.model.row_error(row)
        corrected = (seg.get("corrected_text") or "").strip()
        note = (seg.get("translation_note") or "").strip()
        gap_pending = (seg.get("review_status") != "ignored" and bool(seg.get("source_gap_id"))
                       and not (seg.get("translated_subtitle") or "").strip())
        if self._delegate_review_to_parent and not row_err:
            self.row_detail_card.hide()
            return
        if not (row_err or corrected or note or gap_pending):
            self.row_detail_card.hide()
            return
        parts = [f"第 {row + 1} 行"]
        if row_err:
            stage_name = stage_display_name(row_err.get("stage", ""))
            reason = row_err.get("reason") or "处理异常"
            parts.append(f"{stage_name}失败：{reason}")
            if row_err.get("returned_value"):
                parts.append(f"模型返回：{row_err['returned_value']}")
            if row_err.get("suggestion"):
                parts.append(f"建议：{row_err['suggestion']}")
        if corrected:
            parts.append(f"校正原文建议：{corrected}")
        if note:
            parts.append(f"译文复核提示：{note}")
        if gap_pending:
            parts.append("来自漏句复查，尚未翻译")
        self.row_detail_label.setText("  ·  ".join(parts))
        is_failed = bool(row_err)
        failed_count = len(self.model.failed_row_indices())
        self.skip_row_btn.setText(
            self.tr("跳过此行并继续") if failed_count <= 1 else self.tr("跳过失败行并继续")
        )
        self.skip_row_btn.setVisible(is_failed)
        self.delete_failed_row_btn.setVisible(is_failed)
        self.adopt_row_btn.setVisible(bool(corrected))
        self.reject_row_btn.setVisible(bool(corrected))
        self.mark_reviewed_btn.setVisible(bool(note))
        self.retranslate_row_btn.setVisible(not is_failed or row_err.get("stage") == "translate")
        self.retranscribe_row_btn.setEnabled(not self.is_processing)
        self.skip_row_btn.setEnabled(not self.is_processing)
        self.delete_failed_row_btn.setEnabled(not self.is_processing)
        self.retranslate_row_btn.setEnabled(not self.is_processing)
        self.adopt_row_btn.setEnabled(not self.is_processing)
        self.reject_row_btn.setEnabled(not self.is_processing)
        self.mark_reviewed_btn.setEnabled(not self.is_processing)
        self.row_detail_card.show()

    def _setup_bottom_layout(self):
        self.task_progress = TaskProgressWidget(self)
        self.bottom_layout = self.task_progress.layout()
        self.progress_bar = self.task_progress.progress_bar
        self.status_label = self.task_progress.status_label

        # 常驻报错 / 试听状态显示区（移除静态快捷键提示，错误常驻且可选中复制）
        self.bottom_error_label = CaptionLabel("", self.task_progress)
        self.bottom_error_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.bottom_error_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.shortcut_hint_label = self.bottom_error_label
        self.bottom_layout.addWidget(self.bottom_error_label, 1)

        self.copy_error_btn = TransparentPushButton(FIF.COPY, self.tr("复制报错"), self.task_progress)
        self.copy_error_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.copy_error_btn, 11)
        self.copy_error_btn.hide()
        self.copy_error_btn.clicked.connect(self._copy_last_bottom_error)
        self.bottom_layout.addWidget(self.copy_error_btn)

        # 添加取消按钮
        self.cancel_button = PushButton(self.tr("取消"), self, icon=FIF.CANCEL)
        self.cancel_button.setFixedHeight(CONTROL_HEIGHT)
        self.cancel_button.hide()  # 初始隐藏
        self.cancel_button.clicked.connect(self.cancel_optimization)

        self.bottom_layout.addWidget(self.cancel_button)
        self.main_layout.addWidget(self.task_progress)
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _style_bottom_message_label(self):
        if self._last_bottom_error:
            danger = rgba_css(DesignTokens.semantic("danger")["text"])
            self.bottom_error_label.setStyleSheet(
                f"color: {danger}; font-size: 12px; font-weight: 500;"
            )
        else:
            self.bottom_error_label.setStyleSheet(
                f"color: {rgba_css(DesignTokens.text_muted())}; font-size: 11px;"
            )

    def _set_persistent_error(self, title: str, message: str):
        full_text = f"{title}：{message}".strip("：") if message else title
        compact = " ".join(full_text.splitlines()).strip()
        if len(compact) > 160:
            compact = compact[:157] + "…"
        self._last_bottom_error = full_text
        self.bottom_error_label.setText(compact)
        self.bottom_error_label.setToolTip(full_text)
        self.bottom_error_label.show()
        self.copy_error_btn.show()
        self._style_bottom_message_label()

    def _clear_persistent_error(self):
        self._last_bottom_error = ""
        self.bottom_error_label.setText("")
        self.bottom_error_label.setToolTip("")
        self.copy_error_btn.hide()
        self._style_bottom_message_label()

    def _copy_last_bottom_error(self):
        if not self._last_bottom_error:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self._last_bottom_error)
        InfoBar.success(self.tr("已复制报错信息"), self.tr("可直接粘贴发给排查助手"), duration=2000, parent=self)

    def _apply_theme_style(self):
        danger = DesignTokens.semantic("danger")
        self._style_bottom_message_label()
        self.row_detail_label.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_secondary())}; font-size: 12px;"
        )
        self.failure_banner.setStyleSheet(
            f"#SubtitleFailureBanner {{"
            f"  background-color: {rgba_css(danger['bg'])};"
            f"  border: 1px solid {rgba_css(danger['border'])};"
            f"  border-left: 3px solid {rgba_css(danger['bar'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.failure_title_label.setStyleSheet(
            f"color: {rgba_css(danger['text'])}; font-weight: 600; font-size: 13px;"
        )
        self.failure_summary_label.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_primary())}; font-size: 12px;"
        )
        self.failure_detail_label.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_secondary())}; font-size: 11px;"
        )
        self._style_confirm_banner()
        self.subtitle_table.viewport().update()

    def _setup_signals(self):
        self.workspace.processing_changed.connect(self._sync_processing_controls)
        self.workspace.structural_edit_occurred.connect(
            lambda: self._clear_failure_state(clear_skips=True)
        )
        self.workspace.processing_rows_remapped.connect(self._remap_processing_rows)
        self.workspace.processing_rows_restored.connect(self.restore_processing_rows)
        self.workspace.project_context_loaded.connect(self._apply_project_context)
        self.workspace.project_context_updated.connect(self._apply_project_context)
        self.workspace.dirty_changed.connect(lambda _flag: self._refresh_confirm_banner())
        signalBus.subtitle_layout_changed.connect(self.on_subtitle_layout_changed)
        signalBus.target_language_changed.connect(self.on_target_language_changed)
        signalBus.subtitle_optimization_changed.connect(
            self.on_subtitle_optimization_changed
        )
        signalBus.subtitle_translation_changed.connect(
            self.on_subtitle_translation_changed
        )
        cfg.need_translate.valueChanged.connect(self._sync_translation_controls)
        cfg.translator_service.valueChanged.connect(self._update_optimize_hint)
        cfg.soft_subtitle.valueChanged.connect(self._refresh_confirm_banner)
        cfg.need_video.valueChanged.connect(self._refresh_confirm_banner)

        self.audition_controller.state_changed.connect(self._on_audition_state_changed)
        self.audition_controller.playback_error.connect(self._on_audition_error)
        self.audition_controller.missing_audio.connect(self._show_missing_audio)

        self._audition_shortcut = QShortcut(QKeySequence("Alt+P"), self)
        self._audition_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._audition_shortcut.activated.connect(self._on_shortcut_audition)

        self._stop_audition_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._stop_audition_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._stop_audition_shortcut.activated.connect(self.stop_audition)
        self._stop_audition_shortcut.setEnabled(False)

        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self._save_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self._on_shortcut_save)
        bind_subtitle_edit_shortcuts(self)

    def _on_shortcut_audition(self):
        if self.isVisible() or not self._delegate_review_to_parent:
            self.audition_row()

    def _on_shortcut_save(self):
        if self.isVisible() or not self._delegate_review_to_parent:
            self.save_current_subtitle(notify=True)

    def _apply_project_context(self, _ctx):
        # ProjectService has already installed the project prompt and the saved glossary.
        self._update_prompt_button_style()

    def show_prompt_dialog(self):
        try:
            dialog = PromptDialog(
                self,
                subtitle_path=self.subtitle_path,
                video_path=self._resolve_audition_media(),
                target_language=self.workspace.effective_target_language(),
            )
        except Exception as error:
            InfoBar.error(self.tr("无法读取文稿提示"), str(error), duration=8000, parent=self)
            return
        if dialog.exec_():
            self.custom_prompt_text = dialog.get_prompt()
            if dialog._project_ctx is not None:
                self.workspace.active_project_context = dialog._project_ctx
                self.workspace.auto_glossary_prompt = ""
                self.workspace.project_context_updated.emit(dialog._project_ctx)
            self._update_prompt_button_style()

    def _update_prompt_button_style(self):
        ctx = getattr(self.workspace, "active_project_context", None)
        lang = self.workspace.effective_target_language()
        g_cnt = len(ctx.active_glossary_entries(lang, include_suggested=True)) if (ctx is not None and ctx.has_context) else 0
        d_cnt = len(ctx.active_do_not_translate()) if (ctx is not None and ctx.has_context) else 0
        has_prompt = bool(self.custom_prompt_text.strip() or g_cnt or d_cnt)
        self.prompt_button.set_active_highlight(has_prompt)
        if g_cnt or d_cnt:
            parts = []
            if g_cnt:
                parts.append(f"术语 {g_cnt}")
            if d_cnt:
                parts.append(f"禁翻 {d_cnt}")
            self.prompt_button.setText(self.tr(f"术语与提示 · {' / '.join(parts)}"))
        else:
            self.prompt_button.setText(self.tr("文稿提示 · 已设") if has_prompt else self.tr("文稿提示"))

    def focus_subtitle_row(self, row_index: int, *, term_label: str = "") -> None:
        if not (0 <= row_index < self.model.rowCount()):
            return
        index = self.model.index(row_index, 3)
        self.subtitle_table.setCurrentIndex(index)
        self.subtitle_table.selectRow(row_index)
        self.subtitle_table.scrollTo(index, QAbstractItemView.PositionAtCenter)
        if term_label:
            detail = term_label if "：" in term_label else self.tr(f"未遵守术语：{term_label}")
            InfoBar.info(
                self.tr(f"已定位到第 {row_index + 1} 行"),
                detail,
                duration=3500,
                parent=self,
            )

    def set_task(self, task: SubtitleTask, *, reuse_loaded_project: bool = False):
        """设置任务并更新UI"""
        if self.is_processing:
            return False
        if reuse_loaded_project:
            return self.load_subtitle_file(task.subtitle_path, task=task, reuse_loaded_project=True)
        return self.update_info(task)

    def update_info(self, task: SubtitleTask):
        """更新页面信息"""
        return self.load_subtitle_file(task.subtitle_path, task=task)

    def _host_busy_reason(self, media_path=None):
        parent = self.parentWidget()
        while parent is not None:
            busy_fn = getattr(parent, "busy_reason", None)
            if callable(busy_fn):
                return busy_fn(media_path=media_path)
            parent = parent.parentWidget()
        return None

    def start_subtitle_optimization(self, need_create_task=True, *, skip_failed_rows: bool = False):
        if self.is_processing:
            return
        host_busy = self._host_busy_reason(media_path=self._resolve_audition_media())
        if host_busy:
            InfoBar.warning(self.tr("任务处理中"), host_busy, duration=3000, parent=self)
            return
        # 检查是否有任务
        if not self.subtitle_path:
            InfoBar.warning(
                self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self
            )
            return
        self._commit_subtitle_editor()
        self.workspace.editing_source_subtitle = False
        self._clear_confirm_state()
        self._clear_failure_state(clear_skips=False)
        self._last_skipped_rows = []
        self.start_button.setFocus(Qt.OtherFocusReason)
        self.set_processing(True)
        self.task_progress.begin(self.tr("准备处理"))
        try:
            prev_task = (
                self.task
                if self.task is not None and self.task.subtitle_path == self.subtitle_path
                else None
            )
            if need_create_task:
                self.task = TaskFactory.create_subtitle_task(
                    file_path=self.subtitle_path, video_path=prev_task.video_path if prev_task else None,
                    need_next_task=bool(prev_task and prev_task.need_next_task),
                )
                self.task.subtitle_data = deepcopy(self.model._data)
            elif self.model._data:
                self.task.subtitle_data = deepcopy(self.model._data)
            self.task.skip_optimize_keys = sorted(
                self._skip_optimize_keys, key=lambda k: (int(k) if k.isdigit() else 0, k)
            )
            self.task.skip_translate_keys = sorted(
                self._skip_translate_keys, key=lambda k: (int(k) if k.isdigit() else 0, k)
            )
            self.task.skip_failed_rows = bool(skip_failed_rows)
            self.subtitle_optimization_thread = SubtitleThread(self.task)
            self.subtitle_optimization_thread.project_media_path = self._resolve_audition_media()
            self.subtitle_optimization_thread.state_snapshot = self._state_snapshot
            self.subtitle_optimization_thread.checkpoint = self._resume_checkpoint
            self.subtitle_optimization_thread.finished.connect(self.on_subtitle_optimization_finished)
            self.subtitle_optimization_thread.progress.connect(self.on_subtitle_optimization_progress)
            self.subtitle_optimization_thread.update.connect(self.update_data)
            self.subtitle_optimization_thread.update_all.connect(self.update_all)
            self.subtitle_optimization_thread.error_detail.connect(self._on_subtitle_optimization_error_detail)
            self.subtitle_optimization_thread.skipped_summary.connect(self._on_subtitle_skipped_summary)
            self.subtitle_optimization_thread.error.connect(self.on_subtitle_optimization_error)
            self.subtitle_optimization_thread.cancelled.connect(self.on_subtitle_optimization_cancelled)
            ctx = self.workspace.active_project_context
            if not (ctx and ctx.has_context):
                self.subtitle_optimization_thread.set_custom_prompt_text(self.workspace.base_prompt_text)
            self.subtitle_optimization_thread.start()
        except Exception as error:
            self.on_subtitle_optimization_error(str(error))

    def set_processing(self, processing):
        self.is_processing = processing

    def _sync_processing_controls(self, processing):
        self.start_button.setEnabled(not processing)
        self.save_button.setEnabled(not processing)
        if hasattr(self, "go_review_button"):
            self.go_review_button.setEnabled(not processing)
        self.command_bar.setEnabled(not processing)
        self.review_bar.setEnabled(not processing)
        self.locate_failed_btn.setEnabled(not processing)
        self.skip_failed_btn.setEnabled(not processing)
        self.skip_all_failed_btn.setEnabled(not processing)
        self.confirm_adopt_btn.setEnabled(not processing)
        self.confirm_save_btn.setEnabled(not processing)
        self.confirm_synthesis_btn.setEnabled(not processing)
        self.audition_row_btn.setEnabled(not processing)
        self.retranscribe_row_btn.setEnabled(not processing)
        self.skip_row_btn.setEnabled(not processing)
        self.delete_failed_row_btn.setEnabled(not processing)
        self.adopt_row_btn.setEnabled(not processing)
        self.reject_row_btn.setEnabled(not processing)
        self.mark_reviewed_btn.setEnabled(not processing)
        self.retranslate_row_btn.setEnabled(not processing)
        self.subtitle_table.setEditTriggers(QAbstractItemView.NoEditTriggers if processing else
                                           QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.shortcut_hint_label.setVisible((not processing) or bool(self._last_bottom_error))
        self.copy_error_btn.setVisible((not processing) and bool(self._last_bottom_error))
        self.cancel_button.setVisible(self.workspace.is_processing_for(self))
        if not processing and self._review_ui_dirty:
            self._flush_review_ui_refresh()

    def _clear_failure_state(self, *, clear_skips: bool = False):
        self._pending_error_detail = None
        self._last_error_detail = None
        self._failed_nav_cursor = -1
        if clear_skips:
            self._resume_checkpoint = None
            self.start_button.setText(self.tr("开始处理"))
            self._skip_optimize_keys.clear()
            self._skip_translate_keys.clear()
        if hasattr(self, "model"):
            self.model.clear_row_errors()
        if hasattr(self, "failure_banner"):
            self.failure_detail_label.clear()
            self.failure_detail_label.hide()
            self.toggle_error_detail_btn.setText(self.tr("查看详情"))
            self.failure_banner.hide()
        if hasattr(self, "bottom_error_label"):
            self._clear_persistent_error()

    def _remap_processing_rows(self, new_keys: dict[str, str]):
        self._skip_optimize_keys = {new_keys[key] for key in self._skip_optimize_keys if key in new_keys}
        self._skip_translate_keys = {new_keys[key] for key in self._skip_translate_keys if key in new_keys}
        if self._resume_checkpoint is not None:
            self._resume_checkpoint = None
            self.start_button.setText(self.tr("开始处理"))
        detail = self._last_error_detail
        if detail and detail.get("failed_rows"):
            detail["failed_rows"] = list(self.model._row_errors.values())
            if not self.failure_banner.isHidden():
                self._populate_failure_banner(detail.get("message", ""), detail)

    def snapshot_processing_rows(self) -> dict:
        return {
            "skip_optimize": set(self._skip_optimize_keys), "skip_translate": set(self._skip_translate_keys),
            "checkpoint": self._resume_checkpoint, "start_text": self.start_button.text(),
            "error_detail": deepcopy(self._last_error_detail), "show_errors": not self.failure_banner.isHidden(),
        }

    def restore_processing_rows(self, snapshot: dict) -> None:
        self._skip_optimize_keys = set(snapshot["skip_optimize"])
        self._skip_translate_keys = set(snapshot["skip_translate"])
        self._resume_checkpoint = snapshot["checkpoint"]
        self.start_button.setText(snapshot["start_text"])
        self._last_error_detail = snapshot["error_detail"]
        if snapshot["show_errors"] and self._last_error_detail:
            self._populate_failure_banner(self._last_error_detail.get("message", ""), self._last_error_detail)
        self.failure_banner.setVisible(snapshot["show_errors"])

    def _toggle_failure_detail(self):
        showing = self.failure_detail_label.isHidden()
        self.failure_detail_label.setVisible(showing)
        self.toggle_error_detail_btn.setText(self.tr("收起详情") if showing else self.tr("查看详情"))

    def _on_subtitle_optimization_error_detail(self, payload: dict):
        self._pending_error_detail = dict(payload or {})

    def _on_subtitle_skipped_summary(self, skipped_rows: list):
        self._last_skipped_rows = list(skipped_rows or [])

    def locate_failed_row(self, position: int | None = None) -> int:
        """Scroll to and select a failed row in the table; repeats cycle through failed rows."""
        indices = self.model.failed_row_indices()
        if not indices:
            return -1
        if position is not None:
            cursor = position % len(indices)
        else:
            cursor = (self._failed_nav_cursor + 1) % len(indices)
        self._failed_nav_cursor = cursor
        row = indices[cursor]
        if self._review_filter not in ("all", "failed"):
            self._set_review_filter("all")
        row_err = self.model.row_error(row) or {}
        col = 3 if row_err.get("stage") == "translate" else 2
        index = self.model.index(row, col)
        self.subtitle_table.setCurrentIndex(index)
        self.subtitle_table.selectRow(row)
        self.subtitle_table.scrollTo(index, QAbstractItemView.PositionAtCenter)
        self._update_row_detail(row)
        return row

    def skip_failed_rows_and_continue(self, rows=None, *, skip_all_future: bool = False):
        """Skip failed row(s) and immediately resume subtitle processing."""
        if self.is_processing or not self.subtitle_path:
            return
        detail = self._last_error_detail or {}
        default_stage = detail.get("stage") or "optimize"
        target_items = []
        if rows is not None:
            for r in sorted(set(rows)):
                key = str(r + 1)
                err = self.model.row_error(r) or {}
                target_items.append((key, err.get("stage") or default_stage))
        else:
            for key, err in self.model._row_errors.items():
                target_items.append((str(key), err.get("stage") or default_stage))
            if not target_items:
                for item in detail.get("failed_rows") or ():
                    key = str(item.get("row_key", "")).strip()
                    if key:
                        target_items.append((key, item.get("stage") or default_stage))
        for key, stage in target_items:
            if stage == "translate":
                self._skip_translate_keys.add(key)
            else:
                self._skip_optimize_keys.add(key)
        self.start_subtitle_optimization(
            need_create_task=True,
            skip_failed_rows=skip_all_future,
        )

    def _commit_subtitle_editor(self):
        if self.subtitle_table.state() == QAbstractItemView.EditingState:
            for editor in self.subtitle_table.viewport().findChildren(QLineEdit, options=Qt.FindDirectChildrenOnly):
                if not editor.isHidden():
                    self.subtitle_table.commitData(editor)
                    self.subtitle_table.closeEditor(editor, QAbstractItemDelegate.NoHint)

    def process(self):
        """主处理函数"""
        # 检查是否有任务
        self.start_subtitle_optimization(need_create_task=False)

    def on_subtitle_optimization_finished(self, video_path, output_path):
        worker = getattr(self, "subtitle_optimization_thread", None)
        saved_snapshot = getattr(worker, "saved_state_snapshot", None) if worker is not None else None
        committed = isinstance(saved_snapshot, tuple)
        if worker is not None and not committed and worker.cancel_token.event.is_set():
            self.on_subtitle_optimization_cancelled()
            return
        if getattr(worker, "saved_state_snapshot", None) is not None:
            self._state_snapshot = worker.saved_state_snapshot
            self.project_service.note_pipeline_output(output_path)
            if isinstance(getattr(worker, "auto_glossary_prompt", None), str):
                active_ctx = self.workspace.active_project_context
                self.workspace.auto_glossary_prompt = (
                    "" if active_ctx and active_ctx.has_context else worker.auto_glossary_prompt
                )
            if getattr(worker, "context_updated", False) and self.subtitle_path:
                try:
                    refreshed_ctx, _ = ProjectTranslationContext.load(
                        self.subtitle_path, self._resolve_audition_media()
                    )
                    self.workspace.active_project_context = refreshed_ctx
                    self.workspace.base_prompt_text = refreshed_ctx.compile_prompt_text(self.workspace.effective_target_language())
                    self.workspace.auto_glossary_prompt = ""
                    self.workspace.project_context_updated.emit(refreshed_ctx)
                except Exception:
                    pass
            self._update_prompt_button_style()
        if output_path:
            self.workspace.work_output_path = output_path
            self.workspace.publish_output_path = self.project_service.resolve_save_target(publish=True) or output_path
        task_cfg = getattr(self.task, "subtitle_config", None)
        if task_cfg is not None and getattr(task_cfg, "need_translate", False) and getattr(task_cfg, "target_language", None):
            lang_val = task_cfg.target_language
            self.workspace.target_language = str(getattr(lang_val, "value", lang_val) or "").strip()
        skipped = list(self._last_skipped_rows)
        self._last_skipped_rows = []
        if output_path:
            staged = getattr(self.task, "stage_for_review", False)
            self.workspace.output_status = "draft" if staged or skipped else "published"
        self._dirty = False
        self.project_service.clear_review_drafts()
        self._clear_failure_state(clear_skips=True)
        self.set_processing(False)
        counts = self.model.review_counts()
        notes = []
        if skipped:
            opt_keys = [str(item.get("row_key", "")) for item in skipped if item.get("stage") == "optimize" and item.get("row_key")]
            tr_keys = [str(item.get("row_key", "")) for item in skipped if item.get("stage") == "translate" and item.get("row_key")]
            if opt_keys:
                notes.append(f"已跳过校正保留原文（{format_row_keys(opt_keys)}）")
            if tr_keys:
                notes.append(f"已跳过翻译待补翻（{format_row_keys(tr_keys)}）")
        if counts["flagged"]:
            notes.append(f"{counts['flagged']} 行需复核译文")
        if counts["corrected"]:
            notes.append(f"{counts['corrected']} 行有校正原文")

        task_review_pref = getattr(self.task, "review_before_synthesis", None)
        should_pause_for_review = bool(
            getattr(self.task, "need_next_task", False)
            and video_path
            and (
                cfg.review_before_synthesis.value
                if task_review_pref is None
                else task_review_pref
            )
        )
        if should_pause_for_review:
            self._pending_synthesis = (video_path, output_path)
            if self._delegate_review_to_parent:
                self._clear_confirm_state()
                self._pending_synthesis = (video_path, output_path)
                self.task_progress.finish(self.tr("翻译完成，进入字幕审校"))
                summary_msg = (
                    self.tr("翻译已完成（") + "，".join(notes) + self.tr("），已进入「字幕审校」")
                    if notes
                    else self.tr("字幕翻译完成，已自动进入「字幕审校」")
                )
                InfoBar.success(
                    self.tr("翻译完成，进入审校"),
                    summary_msg,
                    duration=5000 if notes else 3500,
                    position=InfoBarPosition.BOTTOM,
                    parent=self.parent(),
                )
                self.review_requested.emit(video_path, output_path)
                return
            self._refresh_confirm_banner(counts)
            self.confirm_banner.show()
            self.task_progress.finish(self.tr("翻译完成，等待人工确认"))
            summary_msg = (
                self.tr("已完成处理（") + "，".join(notes) + self.tr("），请复核后点击上方确认按钮继续")
                if notes
                else self.tr("字幕处理完成，请复核后点击上方确认按钮进入视频合成")
            )
            InfoBar.success(
                self.tr("处理完成，等待确认"),
                summary_msg,
                duration=6000 if notes else 4000,
                position=InfoBarPosition.BOTTOM,
                parent=self.parent(),
            )
            return

        self._clear_confirm_state()
        self.task_progress.finish(self.tr("处理完成"))
        if getattr(self.task, "need_next_task", False) and video_path:
            self.finished.emit(video_path, output_path)
        summary_msg = (
            self.tr("已完成处理（") + "，".join(notes) + self.tr("，可通过上方筛选栏查看）")
            if notes
            else self.tr("优化完成字幕...")
        )
        InfoBar.success(
            self.tr("优化完成"),
            summary_msg,
            duration=5000 if notes else 3000,
            position=InfoBarPosition.BOTTOM,
            parent=self.parent(),
        )

    def _resolve_save_target(self, *, publish: bool = False) -> str | None:
        return self.project_service.resolve_save_target(publish=publish)

    def save_current_subtitle(
        self, *, notify: bool = True, freeze_all: bool = False, publish: bool = False
    ) -> str | None:
        """将当前表格中的最新修改同步保存到主输出字幕文件，并持久化项目审校/冻结状态。"""
        if self.is_processing:
            return None
        self._commit_subtitle_editor()
        if not self.model._data and not self.subtitle_path and not (self._pending_synthesis and not self._dirty):
            if notify:
                InfoBar.warning(self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self)
            return None
        target_path = self._resolve_save_target(publish=publish)
        if not target_path:
            return None
        return self._save_project_subtitle(target_path, notify=notify, freeze_all=freeze_all)

    def _project_subtitle_paths(self) -> set[Path]:
        return self.project_service.project_subtitle_paths()

    def _save_project_subtitle(
        self, target_path: str, *, notify: bool, freeze_all: bool, is_main_output: bool = True,
    ) -> str | None:
        try:
            result = self.project_service.save_project_subtitle(
                target_path,
                freeze_all=freeze_all,
                is_main_output=is_main_output,
            )
            self._refresh_confirm_banner()
            self.status_label.setText(self.tr("已保存字幕"))
            if notify:
                InfoBar.success(
                    self.tr("保存成功"),
                    self.tr("字幕已同步保存至: ") + result.target_path,
                    duration=2500,
                    parent=self,
                )
            return result.target_path
        except Exception as exc:
            self._refresh_confirm_banner()
            subtitle_written = bool(getattr(exc, "_subtitle_written", False))
            message = self.tr("字幕文件已写入，但审校状态或关联信息保存失败：") if subtitle_written else self.tr("保存失败：")
            InfoBar.error(
                self.tr("保存失败"),
                message + str(exc),
                duration=5000,
                parent=self,
            )
            return None

    def confirm_and_proceed_to_synthesis(self):
        """人工审校确认后，同步保存最新字幕并进入视频合成阶段。"""
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if not confirm_subtitle_output(self, main_output=True):
            return
        video_path = (
            self._pending_synthesis[0]
            if self._pending_synthesis
            else (getattr(self.task, "video_path", None) or self._resolve_audition_media())
        )
        output_path = self.save_current_subtitle(notify=False, freeze_all=True, publish=True)
        if not output_path:
            return
        self._clear_confirm_state()
        self.task_progress.finish(self.tr("已确认字幕"))
        if video_path:
            self.finished.emit(video_path, output_path)
        else:
            InfoBar.success(
                self.tr("已保存字幕"),
                output_path,
                duration=3000,
                parent=self,
            )

    def _export_all_layouts_to_dir(self, asr_data: ASRData, directory: Path, stem: str, *, skip_path: Path | None = None):
        return self.project_service.export_all_layouts_to_dir(asr_data, directory, stem, skip_path=skip_path)

    def on_export_all_layouts_clicked(self):
        """按需一次性导出 4 种排布的 SRT 字幕文件。"""
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if not self.model._data:
            InfoBar.warning(self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self)
            return
        task_output = getattr(self.task, "output_path", None)
        default_dir = str(
            Path(task_output).parent
            if task_output
            else (Path(self.subtitle_path).parent if self.subtitle_path else Path.cwd())
        )
        folder = QFileDialog.getExistingDirectory(self, self.tr("选择导出文件夹"), default_dir)
        if not folder or self.is_processing or not confirm_subtitle_output(self, all_layouts=True):
            return
        try:
            asr_data = ASRData.from_json(self.model._data)
            stem = clean_subtitle_stem(
                self.subtitle_path or "subtitle.srt",
                getattr(self.task, "video_path", None),
            )
            written = self._export_all_layouts_to_dir(asr_data, Path(folder), stem)
            InfoBar.success(
                self.tr("导出成功"),
                self.tr(f"已导出 {len(written)} 种排布字幕至: ") + folder,
                duration=3500,
                parent=self,
            )
        except Exception as exc:
            InfoBar.error(
                self.tr("导出失败"),
                self.tr("导出全部排布失败: ") + str(exc),
                duration=5000,
                parent=self,
            )

    def _populate_failure_banner(self, error: str, detail: dict):
        stage = detail.get("stage") or ""
        stage_name = stage_display_name(stage) if stage else "字幕处理"
        failed_rows = detail.get("failed_rows") or []
        skippable = bool(detail.get("skippable") and failed_rows)
        failed_indices = self.model.set_row_errors(failed_rows)
        keys = [str(item.get("row_key", "")) for item in failed_rows if item.get("row_key")]

        if keys:
            title = f"{stage_name}失败 · {format_row_keys(keys)}"
        else:
            title = f"{stage_name}失败"
        self.failure_title_label.setText(title)

        summary_parts = []
        if len(failed_rows) == 1:
            first = failed_rows[0]
            orig = truncate_preview(first.get("original_text", ""), 36)
            orig_part = f"「{orig}」" if orig else ""
            summary_parts.append(f"第 {first['row_key']} 行{orig_part}：{first.get('reason') or error}")
            if first.get("returned_value"):
                summary_parts.append(f"模型返回：{first['returned_value']}")
            suggestion = first.get("suggestion") or detail.get("suggestion") or ""
            if suggestion:
                summary_parts.append(f"建议：{suggestion}")
        elif failed_rows:
            first = failed_rows[0]
            summary_parts.append(error)
            suggestion = detail.get("suggestion") or first.get("suggestion") or ""
            if suggestion:
                summary_parts.append(f"建议：{suggestion}")
        else:
            summary_parts.append(error)
            if detail.get("suggestion"):
                summary_parts.append(f"建议：{detail['suggestion']}")
        self.failure_summary_label.setText("  ·  ".join(part for part in summary_parts if part))

        detail_lines = []
        if len(failed_rows) > 1:
            for item in failed_rows[:10]:
                orig = truncate_preview(item.get("original_text", ""), 36)
                ret = f" | 返回：{item['returned_value']}" if item.get("returned_value") else ""
                detail_lines.append(f"第 {item['row_key']} 行「{orig}」：{item.get('reason', '')}{ret}")
            if len(failed_rows) > 10:
                detail_lines.append(f"……另有 {len(failed_rows) - 10} 行失败，可点击“处理失败”筛选查看")
        if detail.get("raw_response"):
            detail_lines.append(f"模型原始返回片段：{detail['raw_response']}")

        has_detail = bool(detail_lines)
        self.failure_detail_label.setText("\n".join(detail_lines))
        self.failure_detail_label.hide()
        self.toggle_error_detail_btn.setText(self.tr("查看详情"))
        self.toggle_error_detail_btn.setVisible(has_detail)

        self.locate_failed_btn.setVisible(bool(failed_indices))
        if len(failed_indices) == 1:
            self.locate_failed_btn.setText(self.tr(f"定位第 {failed_indices[0] + 1} 行"))
            self.skip_failed_btn.setText(self.tr(f"跳过第 {failed_indices[0] + 1} 行并继续"))
        elif len(failed_indices) > 1:
            self.locate_failed_btn.setText(self.tr("定位下一个失败行"))
            self.skip_failed_btn.setText(self.tr(f"跳过这 {len(failed_indices)} 行并继续"))
        else:
            self.locate_failed_btn.setText(self.tr("定位失败行"))
            self.skip_failed_btn.setText(self.tr("跳过失败行并继续"))

        self.skip_failed_btn.setVisible(skippable)
        self.skip_all_failed_btn.setVisible(skippable)
        self.failure_banner.show()
        self._failed_nav_cursor = -1
        if failed_indices:
            self.locate_failed_row(0)

    def on_subtitle_optimization_error(self, error):
        self._remember_interrupted_stage()
        detail = self._pending_error_detail or {}
        self._pending_error_detail = None
        self._last_error_detail = detail if detail else None
        self._populate_failure_banner(error, detail)
        self.set_processing(False)
        self.task_progress.fail(self.tr("处理失败"))
        self.status_label.setToolTip(error)
        stage_name = stage_display_name(detail.get("stage", "")) if detail.get("stage") else self.tr("优化")
        title = f"{stage_name}失败" if not stage_name.endswith("失败") else stage_name
        toast_msg = self.failure_summary_label.text() or error
        self._set_persistent_error(title, toast_msg)
        InfoBar.error(title, toast_msg, duration=20000, parent=self)

    def on_subtitle_optimization_progress(self, value, status):
        if self.workspace.is_processing_for(self):
            self.task_progress.update_progress(value, status)

    def update_data(self, data):
        if self.workspace.is_processing_for(self):
            language = self.task.subtitle_config.target_language
            updates = {}
            for key, text in data.items():
                row = self.model._data.get(key)
                if row is None or (row.get("review_status") == "frozen" and row.get("translation_language") == language):
                    continue
                row["translation_language"] = language
                updates[key] = text
            self.model.update_data(updates)

    def update_all(self, data):
        if self.workspace.is_processing_for(self):
            self.model.update_all(data)

    def remove_widget(self):
        """隐藏顶部开始按钮和底部进度条"""
        self.start_button.hide()
        for i in range(self.bottom_layout.count()):
            widget = self.bottom_layout.itemAt(i).widget()
            if widget:
                widget.hide()

    def on_file_select(self):
        if self.is_processing:
            return
        # 构建文件过滤器
        subtitle_formats = " ".join(
            f"*.{fmt.value}" for fmt in SupportedSubtitleFormats
        )
        filter_str = f"{self.tr('字幕文件')} ({subtitle_formats})"

        layouts = {f"{self.tr(label)} (*.srt *.ass)": layout for label, layout in (
            ("双语字幕（原文在上）", "原文在上"), ("双语字幕（译文在上）", "译文在上"), ("单语字幕", "仅原文"),
        )}
        file_path, selected = QFileDialog.getOpenFileName(
            self, self.tr("选择字幕文件"), "", ";;".join([filter_str, *layouts])
        )
        if file_path:
            self.load_subtitle_file(file_path, layout=layouts.get(selected))

    def on_save_format_clicked(self, format: str):
        """处理保存格式的选择"""
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if not self.subtitle_path:
            InfoBar.warning(
                self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self
            )
            return

        # 获取保存路径（定位到当前输出/字幕目录，并使用去噪后的干净文件名）
        task_output = getattr(self.task, "output_path", None)
        default_dir = (
            Path(task_output).parent
            if task_output
            else Path(self.subtitle_path).parent
        )
        default_stem = clean_subtitle_stem(
            self.subtitle_path,
            getattr(self.task, "video_path", None),
        )
        default_path = str(default_dir / f"{default_stem}.{format}")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("保存字幕文件"),
            default_path,
            f"{self.tr('字幕文件')} (*.{format})",
        )
        if not file_path or self.is_processing or (format != "json" and not confirm_subtitle_output(self)):
            return

        try:
            self.project_service.export_subtitle_to_path(file_path)
            self._refresh_confirm_banner()
            InfoBar.success(
                self.tr("保存成功"),
                self.tr(f"字幕已保存至:") + file_path,
                duration=3000,
                parent=self,
            )
        except Exception as e:
            self._refresh_confirm_banner()
            InfoBar.error(
                self.tr("保存失败"),
                self.tr("保存字幕文件失败: ") + str(e),
                duration=5000,
                parent=self,
            )

    def on_open_folder_clicked(self):
        """打开文件夹按钮点击事件"""
        output = getattr(self.task, "output_path", None)
        source = self.subtitle_path or getattr(self.task, "subtitle_path", None)
        path = output if output and Path(output).exists() else source
        if not path:
            InfoBar.warning(self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self)
            return
        target_dir = str(Path(path).resolve().parent)
        if sys.platform == "win32":
            os.startfile(target_dir)
        elif sys.platform == "darwin":  # macOS
            subprocess.run(["open", target_dir])
        else:  # Linux
            subprocess.run(["xdg-open", target_dir])

    def load_subtitle_file(self, file_path, layout=None, *, task=None, reuse_loaded_project=False):
        if self.is_processing:
            return False
        if not reuse_loaded_project and task is None:
            host_busy = self._host_busy_reason()
            if host_busy:
                InfoBar.warning(self.tr("任务处理中"), host_busy, duration=3000, parent=self)
                return False
        self._commit_subtitle_editor()
        self.stop_audition()
        try:
            if reuse_loaded_project and task is not None and self.project_service.reuse_loaded_project(task):
                self._clear_failure_state(clear_skips=True)
            else:
                self.project_service.load_subtitle_project(file_path, layout=layout, task=task)
        except Exception as error:
            title = self.tr("无法启动任务") if task is not None else self.tr("导入失败")
            InfoBar.error(title, str(error), duration=5000, parent=self)
            return False
        self._clear_confirm_state()
        self.start_button.setEnabled(True)
        self.task_progress.reset(self.tr("已加载文件"))
        self._prepare_audition()
        return True

    def dragEnterEvent(self, event: QDragEnterEvent):
        event.accept() if event.mimeData().hasUrls() else event.ignore()

    def dropEvent(self, event: QDropEvent):
        if self.is_processing:
            event.ignore()
            return
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        for file_path in files:
            if not os.path.isfile(file_path):
                continue

            file_ext = os.path.splitext(file_path)[1][1:].lower()

            # 检查文件格式是否支持
            supported_formats = {fmt.value for fmt in SupportedSubtitleFormats}
            is_supported = file_ext in supported_formats

            if is_supported:
                if not self.load_subtitle_file(file_path):
                    break
                InfoBar.success(
                    self.tr("导入成功"),
                    self.tr(f"成功导入") + os.path.basename(file_path),
                    duration=3000,
                    position=InfoBarPosition.BOTTOM,
                    parent=self,
                )
                break
            else:
                InfoBar.error(
                    self.tr(f"格式错误") + file_ext,
                    self.tr(f"支持的字幕格式:") + str(supported_formats),
                    duration=3000,
                    parent=self,
                )
        event.accept()

    def closeEvent(self, event):
        for cfg_item, slot in (
            (cfg.need_translate, self._sync_translation_controls),
            (cfg.translator_service, self._update_optimize_hint),
            (cfg.soft_subtitle, self._refresh_confirm_banner),
            (cfg.need_video, self._refresh_confirm_banner),
        ):
            try:
                cfg_item.valueChanged.disconnect(slot)
            except TypeError:
                pass
        if hasattr(self, "subtitle_optimization_thread"):
            self.subtitle_optimization_thread.stop()
        if self.retranslate_thread is not None:
            self.retranslate_thread.stop()
            self.retranslate_thread = None
        self.set_processing(False)
        if self._review_refresh_timer.isActive():
            self._review_refresh_timer.stop()
        if self._owns_audition_controller and hasattr(self, "_audio_player"):
            self._audio_player.cleanup()
        super().closeEvent(event)

    def show_subtitle_settings(self):
        """显示字幕设置对话框"""
        dialog = SubtitleSettingDialog(self.window())
        dialog.exec_()

    def locate_subtitle_at(self, start_ms: int, segment_id: str = "") -> int:
        """Scroll to and highlight the row matching segment_id or closest to start_ms (read-only)."""
        keys = list(self.model._data.keys())
        if not keys:
            return -1
        target_row = -1
        if segment_id:
            for idx, key in enumerate(keys):
                if self.model._data[key].get("segment_id") == segment_id:
                    target_row = idx
                    break
        if target_row < 0:
            best_dist = None
            for idx, key in enumerate(keys):
                row_data = self.model._data[key]
                rs = int(row_data.get("start_time", 0))
                re_ = int(row_data.get("end_time", rs))
                if rs <= start_ms <= re_:
                    target_row = idx
                    break
                dist = min(abs(rs - start_ms), abs(re_ - start_ms))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    target_row = idx
        if target_row < 0:
            return -1
        if self._review_filter != "all":
            self._set_review_filter("all")
        index = self.model.index(target_row, 2)
        self.subtitle_table.setCurrentIndex(index)
        self.subtitle_table.selectRow(target_row)
        self.subtitle_table.scrollTo(index, QAbstractItemView.PositionAtCenter)
        self._update_row_detail(target_row)
        return target_row

    def open_shadow_verifier_dialog(self):
        """Open read-only Shadow ASRVerifier dialog (never mutates official subtitles)."""
        self.dialog_coordinator.open_shadow_verifier_dialog(
            on_locate=self.locate_subtitle_at,
            refresh_if_missing=True,
        )

    def review_speech_gaps(self):
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        outcome = self.dialog_coordinator.open_gap_review_dialog()
        if outcome.inserted_rows:
            self._refresh_confirm_banner()
            self.status_label.setText(self.tr("已加入 %s 条漏句，请保存字幕") % len(outcome.inserted_rows))
        if outcome.should_translate and outcome.inserted_rows:
            self.retranslate_selected_rows(outcome.inserted_rows)

    def show_video_player(self):
        """显示视频播放器窗口"""
        # 创建视频播放器窗口
        from ..components.MyVideoWidget import MyVideoWidget

        self.video_player = MyVideoWidget()
        self.video_player.resize(800, 600)

        def signal_update():
            if not self.model._data:
                return
            subtitle_style_srt = get_subtitle_style(cfg.subtitle_style_name.value)
            temp_srt_path = os.path.join(tempfile.gettempdir(), "temp_subtitle.ass")
            asr_data = ASRData.from_json(self.model._data)
            asr_data.save(
                temp_srt_path,
                layout=cfg.subtitle_layout.value,
                ass_style=subtitle_style_srt,
            )
            signalBus.add_subtitle(temp_srt_path)

        # 如果有字幕文件,则添加字幕
        signal_update()

        signalBus.subtitle_layout_changed.connect(signal_update)
        self.model.dataChanged.connect(signal_update)
        self.model.layoutChanged.connect(signal_update)

        # 如果有关联的视频文件,则自动加载
        if self.task and hasattr(self.task, "file_path") and self.task.file_path:
            self.video_player.setVideo(QUrl.fromLocalFile(self.task.file_path))

        self.video_player.show()
        self.video_player.play()

    def on_subtitle_clicked(self, index):
        """Selecting a subtitle cell never auto-plays audio; playback starts only on explicit 试听."""
        return

    def eventFilter(self, obj, event):
        if (
            obj is self.subtitle_table
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and event.modifiers() == Qt.NoModifier
            and self.subtitle_table.state() != QAbstractItemView.EditingState
            and self.model.rowCount() > 0
        ):
            self.audition_row()
            return True
        return super().eventFilter(obj, event)

    def _resolve_audition_media(self) -> str | None:
        return self.audition_controller.resolve_media()

    def _show_missing_audio(self):
        self.shortcut_hint_label.setText(self.tr("找不到对应的原声，可右键字幕行选择「关联原音视频」"))

    def _prepare_audition(self):
        self.audition_controller.prepare_first_row()

    def _link_audition_media(self):
        self._commit_subtitle_editor()
        self.dialog_coordinator.link_media_interactive()

    def audition_row(self, row: int | None = None, *, prompt_if_missing: bool = True, toggle: bool = True) -> bool:
        """Directly audition the original audio of the selected subtitle row."""
        if self.subtitle_table.currentIndex().column() in (0, 1):
            self._commit_subtitle_editor()
        if row is None:
            row = self._current_row()
        started = self.audition_controller.play_row(
            row,
            pad_ms=250,
            toggle=toggle,
            prompt_if_missing=prompt_if_missing,
            prepare_after=True,
        )
        self._audition_row = self.audition_controller.active_row
        return started

    def stop_audition(self):
        self.audition_controller.stop()

    def _update_audition_buttons(self, row):
        current_active = self._audio_player.state != "idle" and self._audition_row == max(row, 0)
        label = self.tr("停止") if current_active else self.tr("试听")
        self.audition_button.set_active_highlight(current_active)
        self.audition_button.setText(label)
        self.audition_row_btn.setText(label)

    def _on_audition_state_changed(self, state):
        self._update_audition_buttons(self._current_row())
        active = state != "idle"
        self._stop_audition_shortcut.setEnabled(active)
        if active:
            action = self.tr("准备试听") if state == "preparing" else self.tr("正在试听")
            hint = self.tr(f"{action}第 {self._audition_row + 1} 行原声  ·  按 Esc 停止")
            self.shortcut_hint_label.setText(hint)
            self.shortcut_hint_label.setStyleSheet(
                f"color: {rgba_css(DesignTokens.text_muted())}; font-size: 11px;"
            )
        else:
            self._audition_row = -1
            if self._last_bottom_error:
                compact = " ".join(self._last_bottom_error.splitlines()).strip()
                if len(compact) > 160:
                    compact = compact[:157] + "…"
                self.shortcut_hint_label.setText(compact)
                self.shortcut_hint_label.setToolTip(self._last_bottom_error)
            else:
                self.shortcut_hint_label.setText("")
                self.shortcut_hint_label.setToolTip("")
            self._style_bottom_message_label()

    def _on_audition_error(self, message: str):
        if self._tab_active:
            InfoBar.warning(self.tr("试听失败"), message, duration=3000, parent=self)

    def show_context_menu(self, pos):
        """显示右键菜单"""
        if self.is_processing:
            return
        menu = RoundMenu(parent=self)
        shift_action = Action(FIF.HISTORY, self.tr("平移选中行时间轴"))
        shift_action.triggered.connect(lambda: prompt_shift_subtitle_rows(self, rows))
        menu.addAction(shift_action)

        # 获取选中的行
        indexes = self.subtitle_table.selectedIndexes()
        if not indexes:
            return

        # 获取唯一的行号
        rows = sorted(set(index.row() for index in indexes))
        if not rows:
            return

        has_failed = any(self.model.row_error(r) is not None for r in rows)
        has_corrected = any(self.model._data.get(str(r + 1), {}).get("corrected_text") for r in rows)
        has_note = any(self.model._data.get(str(r + 1), {}).get("translation_note") for r in rows)

        if has_failed:
            failed_selected = [r for r in rows if self.model.row_error(r) is not None]
            skip_action = Action(FIF.RIGHT_ARROW, self.tr("跳过失败行并继续处理"))
            skip_action.triggered.connect(lambda: self.skip_failed_rows_and_continue(failed_selected))
            menu.addAction(skip_action)
            menu.addSeparator()

        audition_action = Action(FIF.VOLUME, self.tr("试听当前行原声"))
        audition_action.setShortcut("Alt+P")
        audition_action.triggered.connect(lambda: self.audition_row(rows[0]))
        menu.addAction(audition_action)

        retranscribe_action = Action(FIF.MICROPHONE, self.tr("重听识别选中行"))
        retranscribe_action.triggered.connect(lambda: self.retranscribe_selected_rows(rows))
        menu.addAction(retranscribe_action)

        link_action = Action(FIF.FOLDER, self.tr("关联原音视频"))
        link_action.setEnabled(bool(self.subtitle_path))
        link_action.triggered.connect(self._link_audition_media)
        menu.addAction(link_action)

        menu.addSeparator()

        retranslate_action = Action(FIF.SYNC, self.tr("重新翻译选中行"))
        retranslate_action.setShortcut("Ctrl+R")
        retranslate_action.triggered.connect(lambda: self.retranslate_selected_rows(rows))
        menu.addAction(retranslate_action)

        adopt_action = Action(FIF.ACCEPT, self.tr("采用校正原文"))
        adopt_action.setEnabled(has_corrected)
        adopt_action.triggered.connect(lambda: self.adopt_corrected_rows(rows))
        menu.addAction(adopt_action)

        reject_action = Action(FIF.CANCEL, self.tr("拒绝校正原文"))
        reject_action.setEnabled(has_corrected)
        reject_action.triggered.connect(lambda: self.reject_corrected_rows(rows))
        menu.addAction(reject_action)

        clear_note_action = Action(FIF.CHECKBOX, self.tr("标记为已复核"))
        clear_note_action.setEnabled(has_note)
        clear_note_action.triggered.connect(lambda: self.clear_review_notes_rows(rows))
        menu.addAction(clear_note_action)

        menu.addSeparator()

        merge_action = Action(FIF.LINK, self.tr("合并"))
        merge_action.setShortcut("Ctrl+M")
        merge_action.setEnabled(len(rows) > 1)
        merge_action.triggered.connect(lambda: self.merge_selected_rows(rows))
        menu.addAction(merge_action)

        insert_action = Action(FIF.ADD, self.tr("在下方插入空行"))
        insert_action.triggered.connect(lambda: self.insert_row_below(rows[-1]))
        menu.addAction(insert_action)

        delete_action = Action(FIF.DELETE, self.tr("删除选中行"))
        delete_action.triggered.connect(lambda: self.delete_selected_rows(rows))
        menu.addAction(delete_action)

        # 显示菜单
        menu.exec(self.subtitle_table.viewport().mapToGlobal(pos))

    def _current_row(self) -> int:
        index = self.subtitle_table.currentIndex()
        return index.row() if index.isValid() else -1

    def _skip_current_failed_row(self):
        failed = self.model.failed_row_indices()
        if len(failed) > 1:
            self.skip_failed_rows_and_continue(skip_all_future=False)
            return
        row = self._current_row()
        if row >= 0 and self.model.row_error(row) is not None:
            self.skip_failed_rows_and_continue([row], skip_all_future=False)
        else:
            self.skip_failed_rows_and_continue(skip_all_future=False)

    def _delete_current_row(self):
        row = self._current_row()
        if row >= 0:
            self.delete_selected_rows([row])

    def _adopt_current_row_correction(self):
        row = self._current_row()
        if row >= 0:
            self.adopt_corrected_rows([row])

    def _reject_current_row_correction(self):
        row = self._current_row()
        if row >= 0:
            self.reject_corrected_rows([row])

    def reject_corrected_rows(self, rows):
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        rejected, mismatched = self.review_service.reject_corrected_rows(rows)
        if not rejected:
            return
        if mismatched:
            InfoBar.warning(
                self.tr("已拒绝校正原文 · 请核对译文"),
                self.tr(f"已保留 {rejected} 行原 ASR 文本，其中 {mismatched} 行译文基于旧校正稿生成，已标疑提示核对或重译"),
                duration=4500,
                parent=self,
            )
        else:
            InfoBar.success(
                self.tr("已拒绝校正原文"),
                self.tr(f"已保留 {rejected} 行原始 ASR 文本"),
                duration=1500,
                parent=self,
            )

    def _clear_current_row_note(self):
        row = self._current_row()
        if row >= 0:
            self.clear_review_notes_rows([row])

    def _retranslate_current_row(self):
        row = self._current_row()
        if row >= 0:
            self.retranslate_selected_rows([row])

    def _retranscribe_current_row(self):
        row = self._current_row()
        if row >= 0:
            self.retranscribe_selected_rows([row])

    def retranscribe_selected_rows(self, rows=None):
        """使用本地双模型（Faster-Whisper + Qwen3-ASR）重听并对比替换选中行原文"""
        if self.is_processing or not self.model._data:
            return
        self._commit_subtitle_editor()
        if rows is None:
            indexes = self.subtitle_table.selectedIndexes()
            if indexes:
                rows = sorted(set(index.row() for index in indexes))
            else:
                cur = self._current_row()
                rows = [cur] if cur >= 0 else []
        outcome = self.dialog_coordinator.open_row_retranscribe_dialog(rows or ())
        retranslate_targets = outcome.rows_to_retranslate or outcome.applied_rows
        if outcome.should_retranslate and retranslate_targets:
            self.retranslate_selected_rows(retranslate_targets)

    def _apply_retranscribed_rows(
        self,
        replacements: list[dict],
        *,
        write_guards: dict[str, AsyncWriteGuard] | None = None,
    ) -> list[int]:
        return self.edit_service.apply_retranscribed_rows(replacements, write_guards=write_guards)

    def adopt_corrected_rows(self, rows, *, skip_high_risk: bool = False):
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        rows_list = list(rows)
        skipped = self.review_service.count_bulk_adopt_skipped(rows_list) if skip_high_risk else 0
        updated = self.review_service.adopt_corrected_rows(rows_list, skip_high_risk=skip_high_risk)
        if updated and skipped:
            InfoBar.warning(
                self.tr("已采用安全校正原文"),
                self.tr(f"已更新 {updated} 行字幕原文，已跳过 {skipped} 行高风险或受保护校正，请逐行试听后确认"),
                duration=3500,
                parent=self,
            )
        elif updated:
            InfoBar.success(
                self.tr("已采用校正原文"),
                self.tr(f"已更新 {updated} 行字幕原文"),
                duration=1500,
                parent=self,
            )
        elif skipped:
            InfoBar.warning(
                self.tr("高风险校正已跳过"),
                self.tr(f"当前 {skipped} 行校正存在高风险或受保护状态，批量采纳已自动跳过，请逐行试听后确认"),
                duration=3500,
                parent=self,
            )

    def adopt_all_corrected_rows(self):
        self.adopt_corrected_rows(range(self.model.rowCount()), skip_high_risk=True)

    def clear_review_notes_rows(self, rows):
        if self.is_processing:
            return
        updated = self.review_service.clear_review_notes(rows)
        if updated:
            InfoBar.success(
                self.tr("已标记复核"),
                self.tr(f"已清除 {updated} 行复核提示"),
                duration=1500,
                parent=self,
            )

    def retranslate_untranslated_rows(self):
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        rows = sorted(self.model.review_groups()["untranslated"])
        if rows:
            resume_keys = self.model.translation_resume_keys(rows)
            if resume_keys:
                self.retranslate_selected_rows(rows, resume_keys=resume_keys)
            else:
                self.retranslate_selected_rows(rows)

    def retranslate_selected_rows(self, rows, *, resume_keys=()):
        """使用前后句语境局部重新翻译选中行"""
        if self.is_processing or not self.model._data:
            return
        self._commit_subtitle_editor()
        rows = sorted(set(r for r in rows if 0 <= r < self.model.rowCount()))
        if not rows:
            return
        self.set_processing(True)
        self._retranslate_applied_count = 0
        self._retranslate_rejected_count = 0
        self.task_progress.begin(self.tr(f"准备补翻 {len(rows)} 条字幕"))
        try:
            worker = RetranslateRowsThread.for_workspace(
                self.workspace, rows, self._resolve_audition_media(), resume_keys=resume_keys,
            )
            self.retranslate_thread = worker
            worker.progress.connect(self.on_subtitle_optimization_progress)
            worker.row_updated.connect(self._on_retranslate_row_updated)
            worker.finished.connect(self._on_retranslate_finished)
            worker.error.connect(self._on_retranslate_error)
            worker.cancelled.connect(self.on_subtitle_optimization_cancelled)
            worker.start()
        except Exception as error:
            self.retranslate_thread = None
            self._report_retranslate_error(str(error))

    def _is_current_retranslation(self):
        return (
            self.retranslate_thread is not None
            and self.sender() is self.retranslate_thread
            and self.workspace.is_processing_for(self)
        )

    def _on_retranslate_row_updated(self, key: str, translated: str):
        if self._is_current_retranslation():
            if self.edit_service.apply_retranslate_result(self.retranslate_thread, key, translated):
                self._retranslate_applied_count += 1
            else:
                self._retranslate_rejected_count += 1

    def _on_retranslate_finished(self, count: int):
        if not self._is_current_retranslation():
            return
        if self.retranslate_thread.cancel_token.event.is_set():
            self.on_subtitle_optimization_cancelled()
            return
        applied = self._retranslate_applied_count
        rejected = self._retranslate_rejected_count
        self.retranslate_thread = None
        self.set_processing(False)
        if rejected > 0 and applied == 0:
            self.task_progress.finish(self.tr("未更新字幕（已冻结或内容已变）"))
            InfoBar.warning(
                self.tr("未更新译文"),
                self.tr(f"有 {rejected} 条字幕已冻结或内容已变化，已安全跳过写回"),
                duration=3500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
            return
        effective_count = applied if (applied > 0 or rejected > 0) else count
        if rejected > 0:
            self.task_progress.finish(self.tr(f"已补翻 {effective_count} 条，跳过 {rejected} 条"))
            InfoBar.warning(
                self.tr("补翻完成（部分跳过）"),
                self.tr(f"已更新 {effective_count} 条字幕译文，另有 {rejected} 条因冻结或内容已变化已跳过"),
                duration=3500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
            return
        self.task_progress.finish(self.tr(f"已补翻 {effective_count} 条字幕"))
        InfoBar.success(
            self.tr("补翻完成"),
            self.tr(f"已更新 {effective_count} 条字幕译文，请记得保存字幕"),
            duration=2500,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    def _on_retranslate_error(self, error: str):
        if not self._is_current_retranslation():
            return
        if self.retranslate_thread.cancel_token.event.is_set():
            self.on_subtitle_optimization_cancelled()
            return
        self.retranslate_thread = None
        self._report_retranslate_error(error)

    def _report_retranslate_error(self, error: str):
        self.set_processing(False)
        self.task_progress.fail(self.tr("补翻失败"))
        self.status_label.setToolTip(error)
        self._set_persistent_error(self.tr("补翻失败"), error)
        InfoBar.error(self.tr("补翻失败"), error, duration=12000, parent=self)

    def insert_row_below(self, row: int):
        """在指定行下方插入一条空白字幕行"""
        if self.is_processing or not 0 <= row < self.model.rowCount():
            return
        self._commit_subtitle_editor()
        inserted = self.edit_service.insert_row_below(row)
        if inserted is None:
            return
        self._refresh_confirm_banner()
        new_index = self.model.index(inserted, 2)
        self.subtitle_table.setCurrentIndex(new_index)
        self.subtitle_table.edit(new_index)

    def delete_selected_rows(self, rows):
        """删除选中的字幕行"""
        if self.is_processing or not confirm_batch_subtitle_delete(self, rows):
            return
        self._commit_subtitle_editor()
        deleted = self.edit_service.delete_rows(rows)
        if not deleted:
            return
        self._refresh_confirm_banner()
        InfoBar.success(
            self.tr("删除成功"),
            self.tr(f"已删除 {deleted} 行字幕"),
            duration=1200,
            parent=self,
        )

    def merge_selected_rows(self, rows):
        """合并选中的字幕行"""
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if self.edit_service.merge_rows(rows) is None:
            return
        InfoBar.success(
            self.tr("合并成功"),
            self.tr("已成功合并选中的字幕行"),
            duration=1000,
            parent=self,
        )

    def keyPressEvent(self, event):
        """处理键盘事件"""
        if event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_M:
            indexes = self.subtitle_table.selectedIndexes()
            if indexes:
                rows = sorted(set(index.row() for index in indexes))
                if len(rows) > 1:
                    self.merge_selected_rows(rows)
            event.accept()
        elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_R:
            indexes = self.subtitle_table.selectedIndexes()
            if indexes:
                rows = sorted(set(index.row() for index in indexes))
                if rows:
                    self.retranslate_selected_rows(rows)
            event.accept()
        else:
            super().keyPressEvent(event)

    def cancel_optimization(self):
        """取消字幕校正或局部补翻"""
        if not self.workspace.is_processing_for(self):
            return
        stopped = False
        if hasattr(self, "subtitle_optimization_thread") and self.subtitle_optimization_thread.isRunning():
            self.subtitle_optimization_thread.stop()
            stopped = True
        if self.retranslate_thread is not None and self.retranslate_thread.isRunning():
            self.retranslate_thread.stop()
            stopped = True
        if stopped or hasattr(self, "subtitle_optimization_thread"):
            if not stopped and hasattr(self, "subtitle_optimization_thread"):
                self.subtitle_optimization_thread.stop()
            self.cancel_button.setEnabled(False)
            self.status_label.setText(self.tr("正在取消，等待当前请求结束"))

    def on_subtitle_optimization_cancelled(self):
        sender = self.sender()
        if sender is not None and (
            not self.workspace.is_processing_for(self)
            or sender not in (getattr(self, "subtitle_optimization_thread", None), self.retranslate_thread)
        ):
            return
        if sender is self.retranslate_thread:
            self.retranslate_thread = None
        self._remember_interrupted_stage()
        self.set_processing(False)
        self.cancel_button.setEnabled(True)
        self.task_progress.cancel(self.tr("已取消处理"))

    def _remember_interrupted_stage(self):
        worker = getattr(self, "subtitle_optimization_thread", None)
        if worker is None or self.sender() is not worker:
            return
        if worker.saved_state_snapshot is not None:
            self._state_snapshot = worker.saved_state_snapshot
        self._resume_checkpoint = worker.checkpoint
        stage = getattr(self._resume_checkpoint, "stage", None)
        label = {"optimize": "继续校正", "translate": "继续翻译"}.get(stage, "开始处理")
        self.start_button.setText(self.tr(label))

    def on_target_language_changed(self, language: str):
        """处理翻译语言变更"""
        for lang in TargetLanguageEnum:
            if lang.value == language:
                self.target_language_button.setText(lang.value)
                cfg.set(cfg.target_language, lang)
                break

    def on_subtitle_optimization_changed(self, checked: bool):
        """处理字幕优化开关变更"""
        cfg.set(cfg.need_optimize, checked)
        self.optimize_button.setChecked(checked)
        self._update_optimize_hint()

    def on_subtitle_translation_changed(self, checked: bool):
        """处理字幕翻译开关变更"""
        cfg.set(cfg.need_translate, checked)

    def on_subtitle_layout_changed(self, layout: str):
        """处理字幕排布变更"""
        cfg.set(cfg.subtitle_layout, layout)
        self.layout_button.setText(layout)
        if self._pending_synthesis is not None:
            self._dirty = True
            self._refresh_confirm_banner()


if __name__ == "__main__":
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)

    app = QApplication(sys.argv)
    window = SubtitleInterface()
    window.show()
    sys.exit(app.exec_())
