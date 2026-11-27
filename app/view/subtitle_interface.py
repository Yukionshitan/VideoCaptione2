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

from PyQt5.QtCore import QAbstractTableModel, QEvent, QRectF, Qt, QUrl, pyqtSignal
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
from app.components.audio_segment_player import AudioSegmentPlayer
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
from app.config import SUBTITLE_STYLE_PATH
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
    ):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._delegate_review_to_parent = bool(delegate_review_to_parent)
        if workspace is None:
            workspace = SubtitleWorkspace(model=SubtitleTableModel(""), parent=self)
        elif workspace.model is None:
            workspace.model = SubtitleTableModel("")
        self.workspace = workspace
        if not self.workspace.custom_prompt_text:
            self.workspace.custom_prompt_text = cfg.custom_prompt_text.value

        self._audition_row = -1
        self._review_filter = "all"
        self._last_error_detail = None
        self._pending_error_detail = None
        self._last_skipped_rows = []
        self._skip_optimize_keys = set()
        self._skip_translate_keys = set()
        self._resume_checkpoint = None
        self._failed_nav_cursor = -1
        self._confirm_tone = "success"
        self.retranslate_thread = None
        self._audio_player = AudioSegmentPlayer(self, prefix="caption-sub-audition-")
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
            self.tr("配置翻译参数与文稿提示 · 完成后自动进入「4 字幕核查」")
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
        self.translate_button.setChecked(cfg.need_translate.value)
        self.optimize_button.setChecked(cfg.need_optimize.value)
        self.target_language_button.setText(cfg.target_language.value.value)
        self.target_language_button.setEnabled(cfg.need_translate.value)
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
            self.go_review_button = PushButton(FIF.SEARCH, self.tr("前往核查"), self)
            self.go_review_button.setFixedHeight(CONTROL_HEIGHT)
            self.go_review_button.setToolTip(self.tr("进入「4 字幕核查」查看漏句复查、异常核查与译文对比"))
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
        bar_layout.addWidget(self.audition_button)

        self.retranscribe_button = TransparentPushButton(FIF.MICROPHONE, self.tr("重听"), self.command_bar)
        self.retranscribe_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.retranscribe_button, 12)
        self.retranscribe_button.setToolTip(self.tr("使用本地双模型（Whisper + Qwen3-ASR）重新识别选中行原声"))
        self.retranscribe_button.clicked.connect(lambda: self.retranscribe_selected_rows())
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
        self.model.layoutChanged.connect(self._refresh_review_ui)
        self.model.modelReset.connect(self._refresh_review_ui)
        self.model.dataChanged.connect(self._on_table_data_changed)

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

    def _apply_review_filter(self, groups=None):
        if groups is None:
            groups = self.model.review_groups()
        matching = groups.get(self._review_filter)
        for row in range(self.model.rowCount()):
            self.subtitle_table.setRowHidden(row, matching is not None and row not in matching)

    def _on_table_data_changed(self, top_left, bottom_right, roles):
        if not self.is_processing:
            self._dirty = True
        if bottom_right.column() >= 2:
            self._refresh_review_ui()
        else:
            if top_left.row() <= self._audition_row <= bottom_right.row():
                self.stop_audition()
            if self._pending_synthesis is not None:
                self._refresh_confirm_banner()

    def _refresh_review_ui(self, *_):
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

        self.shortcut_hint_label = CaptionLabel(
            self.tr("点击「试听」听原声 (Space / Alt+P)  ·  Ctrl+R 补翻  ·  Ctrl+M 合并"),
            self.task_progress,
        )
        self.bottom_layout.addWidget(self.shortcut_hint_label)

        # 添加取消按钮
        self.cancel_button = PushButton(self.tr("取消"), self, icon=FIF.CANCEL)
        self.cancel_button.setFixedHeight(CONTROL_HEIGHT)
        self.cancel_button.hide()  # 初始隐藏
        self.cancel_button.clicked.connect(self.cancel_optimization)

        self.bottom_layout.addWidget(self.cancel_button)
        self.main_layout.addWidget(self.task_progress)
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _apply_theme_style(self):
        danger = DesignTokens.semantic("danger")
        self.shortcut_hint_label.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_muted())}; font-size: 11px;"
        )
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
        signalBus.subtitle_layout_changed.connect(self.on_subtitle_layout_changed)
        signalBus.target_language_changed.connect(self.on_target_language_changed)
        signalBus.subtitle_optimization_changed.connect(
            self.on_subtitle_optimization_changed
        )
        signalBus.subtitle_translation_changed.connect(
            self.on_subtitle_translation_changed
        )
        cfg.translator_service.valueChanged.connect(self._update_optimize_hint)
        cfg.soft_subtitle.valueChanged.connect(self._refresh_confirm_banner)
        cfg.need_video.valueChanged.connect(self._refresh_confirm_banner)

        self._audio_player.state_changed.connect(self._on_audition_state_changed)
        self._audio_player.playback_error.connect(self._on_audition_error)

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

    def _on_shortcut_audition(self):
        if self.isVisible() or not self._delegate_review_to_parent:
            self.audition_row()

    def _on_shortcut_save(self):
        if self.isVisible() or not self._delegate_review_to_parent:
            self.save_current_subtitle(notify=True)

    def _apply_project_context(self, ctx):
        self.custom_prompt_text = ctx.compile_prompt_text() if ctx.exists_on_disk else cfg.custom_prompt_text.value
        self._update_prompt_button_style()

    def show_prompt_dialog(self):
        try:
            dialog = PromptDialog(self, subtitle_path=self.subtitle_path, video_path=self._resolve_audition_media())
        except Exception as error:
            InfoBar.error(self.tr("无法读取文稿提示"), str(error), duration=8000, parent=self)
            return
        if dialog.exec_():
            self.custom_prompt_text = dialog.get_prompt()
            self._update_prompt_button_style()

    def _update_prompt_button_style(self):
        has_prompt = bool(self.custom_prompt_text.strip())
        self.prompt_button.set_active_highlight(has_prompt)
        self.prompt_button.setText(self.tr("文稿提示 · 已设") if has_prompt else self.tr("文稿提示"))

    def set_task(self, task: SubtitleTask):
        """设置任务并更新UI"""
        if self.is_processing:
            return False
        return self.update_info(task)

    def update_info(self, task: SubtitleTask):
        """更新页面信息"""
        return self.load_subtitle_file(task.subtitle_path, task=task)

    def start_subtitle_optimization(self, need_create_task=True, *, skip_failed_rows: bool = False):
        if self.is_processing:
            return
        # 检查是否有任务
        if not self.subtitle_path:
            InfoBar.warning(
                self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self
            )
            return
        self._commit_subtitle_editor()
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
            self.subtitle_optimization_thread.set_custom_prompt_text(self.custom_prompt_text)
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
        self.shortcut_hint_label.setVisible(not processing)
        self.cancel_button.setVisible(self.workspace.is_processing_for(self))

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
        if worker is not None and worker.cancel_token.event.is_set():
            self.on_subtitle_optimization_cancelled()
            return
        if getattr(worker, "saved_state_snapshot", None) is not None:
            self._state_snapshot = worker.saved_state_snapshot
        skipped = list(self._last_skipped_rows)
        self._last_skipped_rows = []
        self._dirty = False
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

        should_pause_for_review = bool(
            getattr(self.task, "need_next_task", False)
            and video_path
            and cfg.review_before_synthesis.value
        )
        if should_pause_for_review:
            self._pending_synthesis = (video_path, output_path)
            if self._delegate_review_to_parent:
                self._clear_confirm_state()
                self._pending_synthesis = (video_path, output_path)
                self.task_progress.finish(self.tr("翻译完成，进入字幕核查"))
                summary_msg = (
                    self.tr("翻译已完成（") + "，".join(notes) + self.tr("），已进入「4 字幕核查」")
                    if notes
                    else self.tr("字幕翻译完成，已自动进入「4 字幕核查」")
                )
                InfoBar.success(
                    self.tr("翻译完成，进入核查"),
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
        if getattr(self.task, "need_next_task", False):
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

    def _resolve_save_target(self) -> str | None:
        task_video = getattr(self.task, "video_path", None)
        task_output = getattr(self.task, "output_path", None)
        task_need_next = bool(getattr(self.task, "need_next_task", False))
        video_path = self._pending_synthesis[0] if self._pending_synthesis else task_video
        if self._pending_synthesis or (task_need_next and video_path):
            base_stem = clean_subtitle_stem(self.subtitle_path or video_path, video_path)
            if cfg.soft_subtitle.value:
                return str(Path(video_path).parent / f"{base_stem}.srt")
            if task_output and str(task_output).lower().endswith(".ass"):
                return task_output
            parent = Path(self.subtitle_path).parent if self.subtitle_path else Path(video_path).parent
            return str(parent / f"{base_stem}.ass")
        if task_output:
            return task_output
        return self.subtitle_path

    def save_current_subtitle(self, *, notify: bool = True, freeze_all: bool = False) -> str | None:
        """将当前表格中的最新修改同步保存到主输出字幕文件，并持久化项目审校/冻结状态。"""
        if self.is_processing:
            return None
        self._commit_subtitle_editor()
        if not self.model._data and not self.subtitle_path and not (self._pending_synthesis and not self._dirty):
            if notify:
                InfoBar.warning(self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self)
            return None
        target_path = self._resolve_save_target()
        if not target_path:
            return None
        return self._save_project_subtitle(target_path, notify=notify, freeze_all=freeze_all)

    def _project_subtitle_paths(self) -> set[Path]:
        paths = (
            self.subtitle_path, self._resolve_save_target(), getattr(self.task, "output_path", None),
            self._pending_synthesis[1] if self._pending_synthesis else None,
        )
        return {Path(path).resolve() for path in paths if path}

    def _save_project_subtitle(
        self, target_path: str, *, notify: bool, freeze_all: bool, is_main_output: bool = True,
    ) -> str | None:
        subtitle_written = False
        try:
            rows_by_id = {}
            for row in self.model._data.values():
                sid = row.get("segment_id")
                if not sid or sid in rows_by_id:
                    sid = row["segment_id"] = new_segment_id()
                rows_by_id[sid] = row
            asr_data = ASRData.from_json(self.model._data)
            layout = cfg.subtitle_layout.value
            style_str = get_subtitle_style(cfg.subtitle_style_name.value)
            media_path = self._resolve_audition_media()
            state_source = self.subtitle_path or target_path
            proj_state, state_path = ProjectTranslationState.load(state_source, media_path)
            if self._state_snapshot is not None and self._state_snapshot != (state_path, proj_state.state_revision):
                raise StateConflictError(self.tr("项目已被修改，请重新打开字幕并核对后保存"))
            for seg in asr_data.segments:
                if freeze_all and seg.translated_text and not seg.translation_language:
                    seg.translation_language = cfg.target_language.value.value
            proj_state.sync_from_segments(
                asr_data.segments, freeze_all=freeze_all,
                action="confirm_freeze" if freeze_all else "manual_save",
            )
            proj_state.agent_review_dismissals = self.workspace.persistent_review_dismissals
            with proj_state.saving(state_path):
                if target_path.lower().endswith(".ass"):
                    asr_data.to_ass(style_str, layout, target_path)
                else:
                    asr_data.save(target_path, ass_style=style_str, layout=layout)
                subtitle_written = True
                if not asr_data.segments or self._gap_records or gap_store_path(target_path).exists():
                    save_gap_store(target_path, self._gap_records, subtitles=asr_data.segments)
                remember_media(target_path, media_path)
                remember_translation_project(target_path, state_source, media_path)

            self._state_snapshot = (state_path, proj_state.state_revision)
            for seg in asr_data.segments:
                row = rows_by_id[seg.segment_id]
                row["review_status"] = seg.review_status
                row["basis_text_hash"] = seg.basis_text_hash
                row["basis_status"] = seg.basis_status
                row["row_version"] = seg.row_version
                row["translation_language"] = seg.translation_language
            if is_main_output and self.task is not None:
                self.task.output_path = target_path
                sub_cfg = getattr(self.task, "subtitle_config", None)
                if sub_cfg is not None:
                    sub_cfg.subtitle_layout = layout
                    sub_cfg.subtitle_style = style_str
                if cfg.export_all_layouts.value and sub_cfg is not None and getattr(sub_cfg, "need_translate", False):
                    self._export_all_layouts_to_dir(
                        asr_data,
                        Path(target_path).parent,
                        clean_subtitle_stem(self.subtitle_path or target_path, getattr(self.task, "video_path", None)),
                        skip_path=Path(target_path),
                    )
            if is_main_output:
                if self._pending_synthesis is not None:
                    self._pending_synthesis = (self._pending_synthesis[0], target_path)
                self._dirty = False
            self._refresh_confirm_banner()
            self.status_label.setText(self.tr("已保存字幕"))
            if notify:
                InfoBar.success(
                    self.tr("保存成功"),
                    self.tr("字幕已同步保存至: ") + target_path,
                    duration=2500,
                    parent=self,
                )
            return target_path
        except Exception as exc:
            self._dirty = True
            self._refresh_confirm_banner()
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
        video_path = (
            self._pending_synthesis[0]
            if self._pending_synthesis
            else (getattr(self.task, "video_path", None) or self._resolve_audition_media())
        )
        output_path = self.save_current_subtitle(notify=False, freeze_all=True)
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
        protected_paths = self._project_subtitle_paths()
        if skip_path is not None:
            protected_paths.add(skip_path.resolve())
        media_path = self._resolve_audition_media()
        style_str = get_subtitle_style(cfg.subtitle_style_name.value)
        written = []
        for layout_name in ("原文在上", "译文在上", "仅原文", "仅译文"):
            out_path = directory / f"{stem}-{layout_name}.srt"
            if out_path.resolve() in protected_paths:
                continue
            asr_data.save(str(out_path), ass_style=style_str, layout=layout_name)
            remember_media(str(out_path), media_path)
            remember_translation_project(out_path, self.subtitle_path, media_path)
            written.append(out_path)
        return written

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
        if not folder or self.is_processing:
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
        self.set_processing(False)
        self.task_progress.fail(self.tr("处理失败"))
        self.status_label.setToolTip(error)
        self._populate_failure_banner(error, detail)
        stage_name = stage_display_name(detail.get("stage", "")) if detail.get("stage") else self.tr("优化")
        title = f"{stage_name}失败" if not stage_name.endswith("失败") else stage_name
        toast_msg = self.failure_summary_label.text() or error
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
        if not file_path or self.is_processing:
            return

        try:
            resolved = Path(file_path).resolve()
            if resolved in self._project_subtitle_paths():
                main_path = self._resolve_save_target()
                self._save_project_subtitle(
                    file_path, notify=True, freeze_all=False,
                    is_main_output=bool(main_path and resolved == Path(main_path).resolve()),
                )
                return
            # 转换并保存字幕
            asr_data = ASRData.from_json(self.model._data)
            layout = cfg.subtitle_layout.value

            if file_path.endswith(".ass"):
                style_str = get_subtitle_style(cfg.subtitle_style_name.value)
                asr_data.to_ass(style_str, layout, file_path)
            else:
                asr_data.save(file_path, layout=layout)
            if not asr_data.segments or self._gap_records or gap_store_path(file_path).exists():
                save_gap_store(file_path, self._gap_records, subtitles=asr_data.segments)
            remember_media(file_path, self._resolve_audition_media())
            InfoBar.success(
                self.tr("保存成功"),
                self.tr(f"字幕已保存至:") + file_path,
                duration=3000,
                parent=self,
            )
        except Exception as e:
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

    def load_subtitle_file(self, file_path, layout=None, *, task=None):
        if self.is_processing:
            return False
        try:
            from app.view.task_creation_interface import _load_recent_tasks
            video_path = getattr(task, "video_path", None)
            if not video_path or not Path(video_path).is_file():
                video_path = find_media(file_path, _load_recent_tasks)
            ctx, _ = ProjectTranslationContext.load(file_path, video_path)
            data, records, state, state_path = load_review_subtitle(file_path, layout=layout, video_path=video_path)
        except Exception as error:
            title = self.tr("无法启动任务") if task is not None else self.tr("导入失败")
            InfoBar.error(title, str(error), duration=5000, parent=self)
            return False
        self.stop_audition()
        self._audition_media_path = video_path
        self._clear_confirm_state()
        self._clear_failure_state(clear_skips=True)
        self._dirty = False
        self.subtitle_path = file_path
        self.task = task
        self._state_snapshot = (state_path, state.state_revision)
        self.workspace.reset_review_ephemera(gap_records=records, dismissed_ids=state.agent_review_dismissals)
        self.model.update_all(data.to_json())
        self.start_button.setEnabled(True)
        self.task_progress.reset(self.tr("已加载文件"))
        self._prepare_audition()
        self._apply_project_context(ctx)
        self.workspace.project_loaded.emit(str(file_path))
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
        if hasattr(self, "_audio_player"):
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
        if not self.subtitle_path:
            InfoBar.warning(self.tr("异常核查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        from app.components.shadow_verifier_dialog import ShadowVerifierDialog
        from app.core.bk_asr.asr_evidence import load_project_evidence
        from app.core.bk_asr.asr_verifier import (
            ASRVerifier,
            deduplicate_against_gap_review,
            load_project_shadow_verifier,
            save_project_shadow_verifier,
        )

        media = self._resolve_audition_media()
        report, _rep_path = load_project_shadow_verifier(self.subtitle_path, media)
        gap_records = list(self._gap_records or ())
        if not gap_records and Path(self.subtitle_path).is_file():
            gap_records = list(load_gap_store(self.subtitle_path).get("records") or ())

        track, _ev_path = load_project_evidence(self.subtitle_path, media)
        if track is None or not track.is_reliable_word_timing():
            InfoBar.info(
                self.tr("异常核查"), self.tr("当前项目尚无可核对的词级 ASR 证据"), parent=self,
            )
            return
        if report is None or not report.matches_track(track):
            report = ASRVerifier().run_shadow(
                track,
                gap_records=gap_records,
                run_secondary=False,
            )
            try:
                if report.telemetry.get("missing_speech_checked"):
                    save_project_shadow_verifier(report, self.subtitle_path, media)
            except OSError:
                pass
        else:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence,
                gap_records,
                audio_hash=report.audio_hash,
            )

        self.stop_audition()
        dialog = ShadowVerifierDialog(report, media_path=media, parent=self)
        dialog.locate_requested.connect(self.locate_subtitle_at)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def review_speech_gaps(self):
        if not self.subtitle_path:
            InfoBar.warning(self.tr("漏句复查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            return
        from app.components.gap_review_dialog import GapReviewDialog
        self.stop_audition()
        source_path = self.subtitle_path
        snapshot = deepcopy(self.model._data)
        data = ASRData.from_json(snapshot)
        config = TaskFactory.create_transcribe_task(media).transcribe_config
        previous_records = self._gap_records
        gap_revision = self.workspace.gap_review_revision
        dialog = GapReviewDialog(media, data.segments, config, self, previous_records=previous_records)
        inserted_rows = []
        should_translate = False
        try:
            accepted = bool(dialog.exec_())
            additions = dialog.selected_cues() if accepted else []
            should_translate = accepted and getattr(dialog, "translate_after_accept", False) is True
            records = dialog.gap_records()
            if (self.is_processing or self.subtitle_path != source_path or self.model._data != snapshot
                    or self.workspace.gap_review_revision != gap_revision):
                InfoBar.warning(self.tr("漏句复查"), self.tr("字幕已更新，请重新复查"), parent=self)
                return
            if additions:
                added_json = list(ASRData(additions).to_json().values())
                added_tokens = {
                    (row.get("segment_id"), row.get("source_gap_id"), row["start_time"], row["end_time"], row["original_subtitle"])
                    for row in added_json
                }
                rows = [*snapshot.values(), *added_json]
                rows.sort(key=lambda row: row["start_time"])
                self._clear_failure_state(clear_skips=True)
                self.model.beginResetModel()
                self.model._data = {str(i): row for i, row in enumerate(rows, 1)}
                self.model.endResetModel()
                inserted_rows = [
                    idx for idx, row in enumerate(rows)
                    if (row.get("segment_id"), row.get("source_gap_id"), row["start_time"], row["end_time"], row["original_subtitle"]) in added_tokens
                ]
                self._dirty = True
                self._refresh_confirm_banner()
                self.status_label.setText(self.tr("已加入 %s 条漏句，请保存字幕") % len(additions))
            if records or dialog.scan_completed is True:
                current = ASRData.from_json(self.model._data).segments
                updated_records = replace_gap_scan_records(previous_records, records, current)
                self._gap_records = updated_records
                if updated_records != previous_records:
                    self._dirty = True
        except (OSError, ValueError) as error:
            InfoBar.error(self.tr("漏句记录保存失败"), str(error), parent=self)
        finally:
            dialog.deleteLater()
        if should_translate and inserted_rows:
            self.retranslate_selected_rows(inserted_rows)

    def show_video_player(self):
        """显示视频播放器窗口"""
        # 创建视频播放器窗口
        from ..components.MyVideoWidget import MyVideoWidget

        self.video_player = MyVideoWidget()
        self.video_player.resize(800, 600)

        def signal_update():
            if not self.model._data:
                return
            ass_style_name = cfg.subtitle_style_name.value
            ass_style_path = SUBTITLE_STYLE_PATH / f"{ass_style_name}.txt"
            if ass_style_path.exists():
                subtitle_style_srt = ass_style_path.read_text(encoding="utf-8")
            else:
                subtitle_style_srt = None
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
        for candidate in (
            self._audition_media_path,
            getattr(self.task, "video_path", None),
        ):
            if candidate and Path(candidate).is_file():
                return str(candidate)
        from app.view.task_creation_interface import _load_recent_tasks
        self._audition_media_path = find_media(self.subtitle_path, _load_recent_tasks)
        return self._audition_media_path

    def _show_missing_audio(self):
        self.shortcut_hint_label.setText(self.tr("找不到对应的原声，可右键字幕行选择「关联原音视频」"))

    def _prepare_audition(self):
        first = self.model._data.get("1") or {}
        self._audio_player.prepare(self._resolve_audition_media(), first.get("start_time", 0))

    def _link_audition_media(self):
        if self.is_processing or not self.subtitle_path:
            return
        extensions = " ".join("*" + ext for ext in sorted(MEDIA_SUFFIXES))
        media, _ = QFileDialog.getOpenFileName(self, self.tr("关联原音视频"),
                                              str(Path(self.subtitle_path).parent),
                                              self.tr("音视频文件") + f" ({extensions})")
        if not media or not Path(media).is_file():
            return
        self._commit_subtitle_editor()
        try:
            state, path = ProjectTranslationState.load(self.subtitle_path, media)
            snapshot = (path, state.state_revision)
            ctx, _ = ProjectTranslationContext.load(self.subtitle_path, media)
            restored_rows = None
            project_changed = snapshot != self._state_snapshot
            if project_changed and self._dirty and self._state_snapshot and path == self._state_snapshot[0]:
                raise StateConflictError(self.tr("项目状态已在其他窗口修改，请核对后再关联"))
            if project_changed and state.segments:
                data = ASRData.from_json(self.model._data)
                recovery = state.restore_into_segments(data.segments, prefer_project_frozen=True)
                recheck_ignored_cues(data.segments)
                if recovery.ambiguous_indices:
                    raise StateConflictError(self.tr("字幕行与项目记录无法唯一匹配，请核对时间轴后再关联"))
                restored_rows = data.to_json()
                if self._dirty and restored_rows != self.model._data:
                    raise StateConflictError(self.tr("关联此媒体会替换表格中的未保存修改，请先保存当前字幕"))
                records = sync_gap_records(self._gap_records, data.segments)
            remember_media(self.subtitle_path, media)
        except Exception as error:
            InfoBar.error(self.tr("关联原音视频失败"), str(error), duration=8000, parent=self)
            return

        self.stop_audition()
        self._audition_media_path = media
        if project_changed:
            was_dirty = self._dirty
            self._clear_failure_state(clear_skips=True)
            self._dirty = was_dirty
        self._state_snapshot = snapshot
        if restored_rows is not None:
            self._gap_records = records
            self.model.update_all(restored_rows)
        self._apply_project_context(ctx)
        InfoBar.success(
            self.tr("已关联原音视频"),
            self.tr("点击「试听」播放当前行原声，或点击「重听」重新识别"),
            duration=2500,
            parent=self,
        )

    def audition_row(self, row: int | None = None, *, prompt_if_missing: bool = True, toggle: bool = True) -> bool:
        """Directly audition the original audio of the selected subtitle row."""
        if self.subtitle_table.currentIndex().column() in (0, 1):
            self._commit_subtitle_editor()
        if row is None:
            row = self._current_row()
        if row < 0 and self.model.rowCount() > 0:
            row = 0
        seg = self.model._data.get(str(row + 1)) if row >= 0 else None
        if not seg:
            return False

        # Pressing Space / Alt+P again on the currently playing row toggles stop.
        if toggle and self._audio_player.state != "idle" and self._audition_row == row:
            self.stop_audition()
            return False

        start_ms = int(seg["start_time"])
        end_ms = int(seg["end_time"])
        signalBus.play_video_segment(start_ms, end_ms)

        media = self._resolve_audition_media()
        if not media:
            if prompt_if_missing:
                self.stop_audition()
                self._show_missing_audio()
            return False

        self._audition_row = row
        started = self._audio_player.play_segment(media, start_ms, end_ms, pad_ms=250)
        if started:
            self._audio_player.prepare(media, start_ms)
        return started

    def stop_audition(self):
        self._audio_player.stop()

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
        else:
            self._audition_row = -1
            hint = self.tr("点击「试听」听原声 (Space / Alt+P)  ·  Ctrl+R 补翻  ·  Ctrl+M 合并")
        self.shortcut_hint_label.setText(hint)

    def _on_audition_error(self, message: str):
        InfoBar.warning(self.tr("试听失败"), message, duration=3000, parent=self)

    def show_context_menu(self, pos):
        """显示右键菜单"""
        if self.is_processing:
            return
        menu = RoundMenu(parent=self)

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
        rejected, mismatched = self.model.reject_corrected_text(rows)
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
        rows = sorted(set(r for r in (rows or ()) if 0 <= r < self.model.rowCount()))
        if not rows:
            InfoBar.warning(self.tr("重听识别"), self.tr("请先选中需要重听的字幕行"), duration=2500, parent=self)
            return
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再使用重听功能"),
                duration=4000,
                parent=self,
            )
            return
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog

        self.stop_audition()
        source_path = self.subtitle_path
        write_guards = self.workspace.capture_write_guards(rows)
        snapshot = deepcopy(self.model._data)
        rows_payload = []
        for r in rows:
            key = str(r + 1)
            seg = snapshot.get(key)
            if not seg:
                continue
            rows_payload.append(
                (r, key, int(seg["start_time"]), int(seg["end_time"]), str(seg.get("original_subtitle") or ""))
            )
        if not rows_payload:
            return
        config = TaskFactory.create_transcribe_task(media).transcribe_config
        sub_cfg = TaskFactory.create_subtitle_task(file_path=source_path or "subtitle.srt").subtitle_config
        dialog = RowRetranscribeDialog(
            media,
            rows_payload,
            config,
            self,
            subtitle_rows=snapshot,
            subtitle_config=sub_cfg,
            custom_prompt=self.custom_prompt_text or cfg.custom_prompt_text.value,
        )
        replacements = []
        should_retranslate = False
        try:
            accepted = bool(dialog.exec_())
            if accepted:
                replacements = dialog.selected_replacements()
                should_retranslate = bool(getattr(dialog, "retranslate_after_accept", False))
        finally:
            dialog.deleteLater()

        if not replacements:
            return
        if self.is_processing or self.subtitle_path != source_path:
            InfoBar.warning(self.tr("重听识别"), self.tr("字幕已发生变化，请重新重听"), duration=3000, parent=self)
            return
        target_rows = self._apply_retranscribed_rows(replacements, write_guards=write_guards)
        if not target_rows:
            InfoBar.warning(self.tr("重听识别"), self.tr("目标字幕行已被修改或删除，已安全放弃过期写回"), duration=3000, parent=self)
            return
        if should_retranslate:
            self.retranslate_selected_rows(target_rows)
        else:
            InfoBar.success(
                self.tr("已更新重听原文"),
                self.tr(f"已替换 {len(target_rows)} 行原声识别文本，可按 Ctrl+R 重新翻译"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    def _apply_retranscribed_rows(
        self,
        replacements: list[dict],
        *,
        write_guards: dict[str, AsyncWriteGuard] | None = None,
    ) -> list[int]:
        """Apply adopted re-transcription replacements (supporting single rows or merged span).

        When `write_guards` (or `segment_id`) is supplied, validates each target segment against
        live workspace revisions and resolves live row positions by `segment_id`.
        """
        merged_items = [item for item in replacements if item.get("is_merged")]
        single_items = [item for item in replacements if not item.get("is_merged")]
        updated_rows: list[int] = []
        guards = write_guards or {}

        if merged_items:
            merged = merged_items[0]
            raw_source_rows = sorted(set(int(r) for r in (merged.get("source_rows") or ())))
            if guards:
                live_rows: list[int] = []
                for orig_r in raw_source_rows:
                    guard = guards.get(str(orig_r + 1))
                    if guard is None:
                        return []
                    live_key, _rej = self.workspace.validate_write_guard(
                        guard,
                        operation="retranscribe",
                        check_translation_revision=False,
                        allow_frozen=False,
                        candidate_text=str(merged.get("text") or "").strip(),
                    )
                    if live_key is None or not live_key.isdigit():
                        return []
                    live_rows.append(int(live_key) - 1)
                source_rows = sorted(set(live_rows))
            else:
                source_rows = sorted(set(r for r in raw_source_rows if 0 <= r < self.model.rowCount()))
            if not source_rows:
                return []
            data_list = list(self.model._data.values())
            first_row = data_list[source_rows[0]]
            new_text = str(merged.get("text") or "").strip()
            merged_item = {
                "start_time": int(merged.get("start_ms", first_row["start_time"])),
                "end_time": int(merged.get("end_ms", max(data_list[r]["end_time"] for r in source_rows))),
                "original_subtitle": new_text,
                "translated_subtitle": "",
                "segment_id": new_segment_id(),
                "edit_origin": "user_edited",
                "review_status": "pending",
                "translation_note": self.tr("原文已重听合并替换，请核对或按新原文重译"),
            }
            if first_row.get("source_gap_id"):
                merged_item["source_gap_id"] = first_row["source_gap_id"]
            selected = set(source_rows)
            new_data = {}
            inserted_index = -1
            for i, item in enumerate(data_list):
                if i == source_rows[0]:
                    inserted_index = len(new_data)
                    new_data[str(inserted_index + 1)] = merged_item
                elif i not in selected:
                    new_data[str(len(new_data) + 1)] = item
            self._clear_failure_state(clear_skips=True)
            self._dirty = True
            self.model.update_all(new_data)
            if self._gap_records:
                current = ASRData.from_json(self.model._data).segments
                self._gap_records = sync_gap_records(self._gap_records, current)
            if inserted_index >= 0:
                updated_rows.append(inserted_index)
            return updated_rows

        for item in single_items:
            row = int(item.get("row_index", -1))
            new_text = str(item.get("text") or "").strip()
            if not new_text:
                continue
            guard = item.get("write_guard") or guards.get(str(row + 1))
            if guard is not None:
                live_key, _rej = self.workspace.validate_write_guard(
                    guard,
                    operation="retranscribe",
                    check_translation_revision=False,
                    allow_frozen=False,
                    candidate_text=new_text,
                )
                if live_key is None or not live_key.isdigit():
                    continue
                row = int(live_key) - 1
            elif item.get("segment_id"):
                row = self.workspace.row_index_for_segment(str(item["segment_id"]))
            if not (0 <= row < self.model.rowCount()):
                continue
            self.model.setData(self.model.index(row, 2), new_text)
            updated_rows.append(row)
        return sorted(set(updated_rows))

    def adopt_corrected_rows(self, rows):
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        updated = self.model.adopt_corrected_text(rows)
        if updated:
            InfoBar.success(
                self.tr("已采用校正原文"),
                self.tr(f"已更新 {updated} 行字幕原文"),
                duration=1500,
                parent=self,
            )

    def adopt_all_corrected_rows(self):
        self.adopt_corrected_rows(range(self.model.rowCount()))

    def clear_review_notes_rows(self, rows):
        if self.is_processing:
            return
        updated = self.model.clear_review_notes(rows)
        if updated:
            InfoBar.success(
                self.tr("已标记复核"),
                self.tr(f"已清除 {updated} 行复核提示"),
                duration=1500,
                parent=self,
            )

    def retranslate_untranslated_rows(self):
        rows = sorted(self.model.review_groups()["untranslated"])
        if rows:
            self.retranslate_selected_rows(rows)

    def retranslate_selected_rows(self, rows):
        """使用前后句语境局部重新翻译选中行"""
        if self.is_processing or not self.model._data:
            return
        self._commit_subtitle_editor()
        rows = sorted(set(r for r in rows if 0 <= r < self.model.rowCount()))
        if not rows:
            return
        self.set_processing(True)
        self.task_progress.begin(self.tr(f"准备补翻 {len(rows)} 条字幕"))
        try:
            worker = RetranslateRowsThread.for_workspace(self.workspace, rows, self._resolve_audition_media())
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
            self.retranslate_thread.apply_result(self.workspace, key, translated)

    def _on_retranslate_finished(self, count: int):
        if not self._is_current_retranslation():
            return
        if self.retranslate_thread.cancel_token.event.is_set():
            self.on_subtitle_optimization_cancelled()
            return
        self.retranslate_thread = None
        self.set_processing(False)
        self.task_progress.finish(self.tr(f"已补翻 {count} 条字幕"))
        InfoBar.success(
            self.tr("补翻完成"),
            self.tr(f"已更新 {count} 条字幕译文，请记得保存字幕"),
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
        InfoBar.error(self.tr("补翻失败"), error, duration=12000, parent=self)

    def insert_row_below(self, row: int):
        """在指定行下方插入一条空白字幕行"""
        if self.is_processing or not 0 <= row < self.model.rowCount():
            return
        self._commit_subtitle_editor()
        data_list = list(self.model._data.values())
        current = data_list[row]
        start_time = current["end_time"]
        if row + 1 < len(data_list) and data_list[row + 1]["start_time"] > start_time + 200:
            end_time = data_list[row + 1]["start_time"]
        else:
            end_time = start_time + 1500
        new_item = {
            "start_time": start_time,
            "end_time": end_time,
            "original_subtitle": "",
            "translated_subtitle": "",
            "segment_id": new_segment_id(),
        }
        data_list.insert(row + 1, new_item)
        new_data = {str(i): item for i, item in enumerate(data_list, 1)}
        self._clear_failure_state(clear_skips=True)
        self.model.beginResetModel()
        self.model._data = new_data
        self.model.endResetModel()
        self._dirty = True
        self._refresh_confirm_banner()
        new_index = self.model.index(row + 1, 2)
        self.subtitle_table.setCurrentIndex(new_index)
        self.subtitle_table.edit(new_index)

    def delete_selected_rows(self, rows):
        """删除选中的字幕行"""
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        selected = set(r for r in rows if 0 <= r < self.model.rowCount())
        if not selected:
            return
        data_list = [item for i, item in enumerate(self.model._data.values()) if i not in selected]
        new_data = {str(i): item for i, item in enumerate(data_list, 1)}
        self._clear_failure_state(clear_skips=True)
        self.model.beginResetModel()
        self.model._data = new_data
        self.model.endResetModel()
        self._dirty = True
        self._refresh_confirm_banner()
        if self._gap_records:
            current = ASRData.from_json(self.model._data).segments
            self._gap_records = sync_gap_records(self._gap_records, current)
        InfoBar.success(
            self.tr("删除成功"),
            self.tr(f"已删除 {len(selected)} 行字幕"),
            duration=1200,
            parent=self,
        )

    def merge_selected_rows(self, rows):
        """合并选中的字幕行"""
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        rows = sorted(set(rows))
        if len(rows) < 2 or rows[0] < 0 or rows[-1] >= self.model.rowCount():
            return

        # 获取选中行的数据
        data = self.model._data
        data_list = list(data.values())

        # 获取第一行和最后一行的时间戳
        first_row = data_list[rows[0]]
        start_time = first_row["start_time"]
        end_time = max(data_list[row]["end_time"] for row in rows)

        # 合并字幕内容
        original_subtitles = []
        translated_subtitles = []
        for row in rows:
            item = data_list[row]
            original_subtitles.append(item["original_subtitle"])
            translated_subtitles.append(item["translated_subtitle"])

        merged_original = " ".join(original_subtitles)
        merged_translated = " ".join(translated_subtitles)

        # 创建新的合并后的字幕项
        merged_item = {
            "start_time": start_time,
            "end_time": end_time,
            "original_subtitle": merged_original,
            "translated_subtitle": merged_translated,
        }
        merged_item["segment_id"] = new_segment_id()
        merged_item["review_status"] = "pending"
        languages = {data_list[r].get("translation_language") for r in rows if data_list[r]["translated_subtitle"]}
        if len(languages) == 1 and None not in languages:
            merged_item["translation_language"] = languages.pop()
        if first_row.get("source_gap_id"):
            merged_item["source_gap_id"] = first_row["source_gap_id"]

        # Keep unselected rows even when the selection is not contiguous.
        new_data = {}
        selected = set(rows)
        for i, item in enumerate(data_list):
            if i == rows[0]:
                new_data[str(len(new_data) + 1)] = merged_item
            elif i not in selected:
                new_data[str(len(new_data) + 1)] = item

        # 更新模型数据
        self._clear_failure_state(clear_skips=True)
        self._dirty = True
        self.model.update_all(new_data)

        # 显示成功提示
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
        self.translate_button.setChecked(checked)
        # 控制翻译语言选择按钮的启用状态
        self.target_language_button.setEnabled(checked)
        self._update_optimize_hint()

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
