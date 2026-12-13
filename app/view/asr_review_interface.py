# -*- coding: utf-8 -*-
"""AI-assisted `3 ASR 核查` page for non-source-language speakers.

Architecture:
- Thin View layer bound to the shared `SubtitleWorkspace` and Application Services
  (`SubtitleEditService`, `ProjectService`, `ReviewService(scope="source")`).
- Uses `AuditionController` for span playback and `ReviewDialogCoordinator` for
  Gap Scan / Shadow Verifier / Row Retranscribe / Media Link dialogs.
- Supports 3 user-selectable workflow modes (`cfg.asr_review_mode`):
  - `fast`: lightweight static check -> auto-advance to `4 字幕翻译`
  - `smart` (default): deterministic timeline repair + non-destructive risk triage -> auto-advance
  - `pro`: full inspection & candidate comparison -> pause until user clicks `进入字幕翻译`
- Hard isolation invariant: ephemeral Chinese diagnostic translations & AI review notes live
  exclusively in `workspace.ephemeral_asr_diagnostics` and NEVER write to TranslationCache,
  SegmentTranslationCache, or `translated_subtitle` (preserving frozen Translation Core v2.2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QSizePolicy,
    QSplitter,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CheckBox,
    FluentIcon as FIF,
    FlowLayout,
    InfoBar,
    InfoBarPosition,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    SingleDirectionScrollArea,
    TableWidget,
    TitleLabel,
    TransparentDropDownPushButton,
    TransparentPushButton,
    setFont,
)

from app.common.config import cfg
from app.components.audition_controller import AuditionController
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    PageHeader,
    RADIUS_MD,
    RADIUS_SM,
    SurfaceCard,
    _connect_theme_listener,
    apply_page_font,
    apply_table_polish,
    mono_font,
    rgba_css,
)
from app.components.review_dialog_coordinator import ReviewDialogCoordinator
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.subtitle_processor.review_assistant import (
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    PRIORITY_HIGH,
    PRIORITY_LABELS,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    CandidateComparisonResult,
    ReviewQueueItem,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.thread.review_threads import CompareCandidatesThread, ShadowVerifierJobs

ASR_MODE_LABELS = {
    "fast": "快速模式",
    "smart": "智能核查",
    "pro": "专业核查",
}

_ISSUE_BADGE_LABELS = {
    CATEGORY_MISSING: "疑似漏句",
    CATEGORY_RECOGNITION: "识别分歧",
    CATEGORY_ALIGNMENT: "时间轴异常",
}

_PRIORITY_TONES = {
    PRIORITY_HIGH: "danger",
    PRIORITY_MEDIUM: "warning",
    PRIORITY_LOW: "neutral",
}


def _fmt_ms_precise(ms: int) -> str:
    ms = max(0, int(ms))
    total_s, rem_ms = divmod(ms, 1000)
    m, s = divmod(total_s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}.{rem_ms:03d}"
    return f"{m:02d}:{s:02d}.{rem_ms:03d}"


class _MetricTile(SurfaceCard):
    """Compact summary tile displaying a single ASR review count."""

    def __init__(self, label: str, tone: str = "neutral", parent=None):
        super().__init__(parent)
        self._tone = tone
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(68)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(2)

        self.caption_label = CaptionLabel(label, self)
        self.value_label = TitleLabel("0", self)
        setFont(self.value_label, 22, QFont.DemiBold)
        layout.addWidget(self.caption_label)
        layout.addWidget(self.value_label)

        self._apply_metric_style()
        _connect_theme_listener(self, self._apply_metric_style)

    def set_value(self, count: int) -> None:
        self.value_label.setText(str(max(0, int(count))))

    def _apply_metric_style(self) -> None:
        self.caption_label.setStyleSheet(f"color: {rgba_css(DesignTokens.text_muted())};")
        if self._tone == "neutral":
            color = DesignTokens.text_primary()
        else:
            color = DesignTokens.semantic(self._tone)["text"]
        self.value_label.setStyleSheet(f"color: {rgba_css(color)};")


class ASRReviewInterface(QWidget):
    """AI-assisted `3 ASR 核查` workbench page for pre-translation source inspection."""

    proceed_to_translation = pyqtSignal(str, str)

    def __init__(
        self,
        parent=None,
        *,
        workspace: Optional[SubtitleWorkspace] = None,
        audition_controller: Optional[AuditionController] = None,
    ):
        super().__init__(parent)
        self.setObjectName("ASRReviewInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._tab_active = True

        if workspace is None:
            workspace = SubtitleWorkspace(model=SubtitleTableModel(""), parent=self)
        elif workspace.model is None:
            workspace.model = SubtitleTableModel("")
        self.workspace = workspace
        self._shadow_jobs = ShadowVerifierJobs.for_workspace(workspace)
        self._shadow_jobs.completed.connect(self._on_shadow_result)
        self._show_shadow_when_ready = False
        self.model: SubtitleTableModel = workspace.model
        self.edit_service = workspace.edit_service
        self.project_service = workspace.project_service
        self.review_service = workspace.review_service

        self._owns_audition_controller = audition_controller is None
        self.audition_controller = audition_controller or AuditionController(
            self.workspace, self, prefix="caption-asr-review-audition-"
        )
        self.dialog_coordinator = ReviewDialogCoordinator(
            self, self.workspace, self.audition_controller
        )

        self._items: List[ReviewQueueItem] = []
        self._selected_item: Optional[ReviewQueueItem] = None
        self._auto_fixed_count: int = 0
        self._queue_refresh_pending: bool = False
        self._pending_translation: Optional[Tuple[str, str]] = None
        self._compare_worker: Optional[CompareCandidatesThread] = None
        self._compare_request_key: Optional[str] = None
        self._compare_request_generation: int = -1

        self._init_ui()
        self._setup_signals()
        self._sync_mode_label()
        self._sync_original_audio_checkbox()
        self._sync_processing_controls(self.workspace.is_processing)
        self._refresh_queue()
        apply_page_font(self)

    @property
    def is_processing(self) -> bool:
        return self.workspace.is_processing

    # ------------------------------------------------------------------ UI setup

    def _init_ui(self) -> None:
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(10)

        self.page_header = PageHeader(
            self.tr("ASR 核查"),
            self.tr("AI 辅助检测漏句、时间轴异常与识别分歧 · 不懂外语也可按中文诊断与原声试听快速核查"),
            self,
        )
        self._setup_header_actions()
        self.main_layout.addWidget(self.page_header)

        # Top 3 metric summary tiles: 自动修复 / 建议复核 / 未解决
        metrics_row = QHBoxLayout()
        metrics_row.setContentsMargins(0, 0, 0, 0)
        metrics_row.setSpacing(10)
        self.auto_fixed_tile = _MetricTile(self.tr("自动修复"), tone="success", parent=self)
        self.suggested_review_tile = _MetricTile(self.tr("建议复核"), tone="warning", parent=self)
        self.unresolved_tile = _MetricTile(self.tr("未解决"), tone="danger", parent=self)
        self.auto_fixed_value_label = self.auto_fixed_tile.value_label
        self.suggested_review_value_label = self.suggested_review_tile.value_label
        self.unresolved_value_label = self.unresolved_tile.value_label
        metrics_row.addWidget(self.auto_fixed_tile, 1)
        metrics_row.addWidget(self.suggested_review_tile, 1)
        metrics_row.addWidget(self.unresolved_tile, 1)
        self.main_layout.addLayout(metrics_row)

        self._setup_action_bar()
        self._setup_workspace_splitter()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _setup_header_actions(self) -> None:
        self.mode_button = TransparentDropDownPushButton(
            self.tr("智能核查"), self.page_header, FIF.ROBOT
        )
        self.mode_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.mode_menu = RoundMenu(parent=self)
        for mode_key, label in (
            ("fast", self.tr("快速模式（基础检查后自动翻译）")),
            ("smart", self.tr("智能核查（推荐 · 自动修复确凿项后翻译）")),
            ("pro", self.tr("专业核查（停留本页等待人工确认）")),
        ):
            act = Action(label)
            act.triggered.connect(lambda checked=False, m=mode_key: self.set_asr_review_mode(m))
            self.mode_menu.addAction(act)
        self.mode_button.setMenu(self.mode_menu)
        self.page_header.actions.addWidget(self.mode_button)

        self.skip_to_translation_btn = TransparentPushButton(
            self.tr("跳过核查直接翻译"), self.page_header
        )
        self.skip_to_translation_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.page_header.actions.addWidget(self.skip_to_translation_btn)

        # Single solid PrimaryPushButton on this page
        self.proceed_translation_btn = PrimaryPushButton(
            FIF.RIGHT_ARROW, self.tr("进入字幕翻译"), self.page_header
        )
        self.proceed_translation_btn.setFixedHeight(CONTROL_HEIGHT)
        self.page_header.actions.addWidget(self.proceed_translation_btn)

    def _setup_action_bar(self) -> None:
        self.action_bar = QWidget(self)
        flow = FlowLayout(self.action_bar, needAni=False)
        flow.setContentsMargins(0, 0, 0, 0)
        flow.setHorizontalSpacing(8)
        flow.setVerticalSpacing(6)

        self.gap_scan_button = PushButton(FIF.SEARCH, self.tr("扫描漏句"), self.action_bar)
        self.shadow_audit_button = PushButton(FIF.VIEW, self.tr("异常诊断"), self.action_bar)
        self.retranscribe_row_btn = PushButton(FIF.MICROPHONE, self.tr("重听当前行"), self.action_bar)
        self.auto_fix_btn = PushButton(FIF.BROOM, self.tr("修复时间轴重叠"), self.action_bar)
        self.link_media_btn = TransparentPushButton(FIF.LINK, self.tr("关联原音视频"), self.action_bar)

        for btn in (
            self.gap_scan_button,
            self.shadow_audit_button,
            self.retranscribe_row_btn,
            self.auto_fix_btn,
            self.link_media_btn,
        ):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            flow.addWidget(btn)

        self.main_layout.addWidget(self.action_bar)

    def _setup_workspace_splitter(self) -> None:
        self.splitter = QSplitter(Qt.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.splitter.setMinimumHeight(0)

        # Left: Source ASR issue list
        left_panel = SurfaceCard(self.splitter)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(6)

        self.queue_header_label = BodyLabel(self.tr("ASR 源文核查队列"), left_panel)
        setFont(self.queue_header_label, 13, QFont.DemiBold)
        left_layout.addWidget(self.queue_header_label)

        self.queue_table = TableWidget(left_panel)
        self.queue_table.setColumnCount(3)
        self.queue_table.setHorizontalHeaderLabels([self.tr("风险"), self.tr("时间段"), self.tr("核查项")])
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.queue_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.queue_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.queue_table.customContextMenuRequested.connect(self._show_queue_context_menu)
        self.queue_table.verticalHeader().setVisible(False)
        header = self.queue_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        apply_table_polish(self.queue_table)
        left_layout.addWidget(self.queue_table, 1)

        self.empty_queue_label = CaptionLabel(
            self.tr("当前未发现待处理的 ASR 源文异常，可直接进入字幕翻译。"),
            left_panel,
        )
        self.empty_queue_label.setWordWrap(True)
        left_layout.addWidget(self.empty_queue_label)

        # Right: Candidate comparison card (non-Japanese-friendly)
        self.detail_scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self.splitter)
        self.detail_scroll.setWidgetResizable(True)
        self.detail_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self.comparison_card = SurfaceCard(self.detail_scroll)
        card_layout = QVBoxLayout(self.comparison_card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(10)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(8)
        self.timecode_label = BodyLabel("—", self.comparison_card)
        self.timecode_label.setFont(mono_font(12, QFont.DemiBold))
        self.issue_badge_label = CaptionLabel(self.tr("等待选择核查项"), self.comparison_card)
        meta_row.addWidget(self.timecode_label)
        meta_row.addWidget(self.issue_badge_label)
        meta_row.addStretch(1)
        card_layout.addLayout(meta_row)

        # Original ASR block
        self.orig_box = QFrame(self.comparison_card)
        orig_layout = QVBoxLayout(self.orig_box)
        orig_layout.setContentsMargins(12, 10, 12, 10)
        orig_layout.setSpacing(4)
        self.orig_title_label = CaptionLabel(self.tr("原始 ASR"), self.orig_box)
        self.orig_asr_label = BodyLabel("—", self.orig_box)
        self.orig_asr_label.setWordWrap(True)
        self.orig_zh_ref_label = CaptionLabel(self.tr("中文参考（临时诊断）：尚未生成"), self.orig_box)
        self.orig_zh_ref_label.setWordWrap(True)
        orig_layout.addWidget(self.orig_title_label)
        orig_layout.addWidget(self.orig_asr_label)
        orig_layout.addWidget(self.orig_zh_ref_label)
        card_layout.addWidget(self.orig_box)

        # Secondary candidate block
        self.cand_box = QFrame(self.comparison_card)
        cand_layout = QVBoxLayout(self.cand_box)
        cand_layout.setContentsMargins(12, 10, 12, 10)
        cand_layout.setSpacing(4)
        self.cand_title_label = CaptionLabel(self.tr("二次识别候选"), self.cand_box)
        self.cand_asr_label = BodyLabel("—", self.cand_box)
        self.cand_asr_label.setWordWrap(True)
        self.cand_zh_ref_label = CaptionLabel(self.tr("中文参考（临时诊断）：尚未生成"), self.cand_box)
        self.cand_zh_ref_label.setWordWrap(True)
        cand_layout.addWidget(self.cand_title_label)
        cand_layout.addWidget(self.cand_asr_label)
        cand_layout.addWidget(self.cand_zh_ref_label)
        card_layout.addWidget(self.cand_box)

        # AI opinion block
        self.opinion_box = QFrame(self.comparison_card)
        opinion_layout = QVBoxLayout(self.opinion_box)
        opinion_layout.setContentsMargins(12, 10, 12, 10)
        opinion_layout.setSpacing(4)
        self.opinion_title_label = CaptionLabel(
            self.tr("AI 核查意见（临时诊断，不写入正式翻译缓存）"),
            self.opinion_box,
        )
        self.ai_opinion_label = BodyLabel(
            self.tr("选中左侧任意 ASR 核查项后，可查看声学证据说明、试听原声或运行 AI 中文诊断对比。"),
            self.opinion_box,
        )
        self.ai_opinion_label.setWordWrap(True)
        opinion_layout.addWidget(self.opinion_title_label)
        opinion_layout.addWidget(self.ai_opinion_label)
        card_layout.addWidget(self.opinion_box)

        # Action buttons row
        btn_row = FlowLayout(needAni=False)
        btn_row.setContentsMargins(0, 4, 0, 0)
        btn_row.setHorizontalSpacing(8)
        btn_row.setVerticalSpacing(6)
        self.compare_chinese_btn = PushButton(FIF.LANGUAGE, self.tr("AI 中文诊断对比"), self.comparison_card)
        self.audition_btn = PushButton(FIF.VOLUME, self.tr("试听对比"), self.comparison_card)
        self.keep_original_btn = PushButton(FIF.ACCEPT, self.tr("保留原文"), self.comparison_card)
        self.adopt_candidate_btn = PushButton(FIF.EDIT, self.tr("采纳候选"), self.comparison_card)
        for btn in (
            self.compare_chinese_btn,
            self.audition_btn,
            self.keep_original_btn,
            self.adopt_candidate_btn,
        ):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            btn_row.addWidget(btn)
        self.original_audio_checkbox = CheckBox(self.tr("试听原声轨"), self.comparison_card)
        self.original_audio_checkbox.setToolTip(self.tr("项目有分离人声时，勾选可改听原声"))
        self.original_audio_checkbox.setVisible(False)
        btn_row.addWidget(self.original_audio_checkbox)
        card_layout.addLayout(btn_row)
        card_layout.addStretch(1)

        self.detail_scroll.setWidget(self.comparison_card)
        self.splitter.addWidget(left_panel)
        self.splitter.addWidget(self.detail_scroll)
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 5)
        self.main_layout.addWidget(self.splitter, 1)

    def _apply_theme_style(self) -> None:
        subtle_bg = rgba_css(DesignTokens.surface_subtle())
        border = rgba_css(DesignTokens.border_subtle())
        muted = rgba_css(DesignTokens.text_muted())
        box_qss = (
            f"QFrame {{"
            f"  background-color: {subtle_bg};"
            f"  border: 1px solid {border};"
            f"  border-radius: {RADIUS_SM}px;"
            f"}}"
        )
        for box in (self.orig_box, self.cand_box, self.opinion_box):
            box.setStyleSheet(box_qss)
        for lbl in (
            self.orig_title_label,
            self.cand_title_label,
            self.opinion_title_label,
            self.orig_zh_ref_label,
            self.cand_zh_ref_label,
            self.empty_queue_label,
        ):
            lbl.setStyleSheet(f"color: {muted};")
        self._refresh_badge_style()

    def _refresh_badge_style(self) -> None:
        tone = "neutral"
        if self._selected_item is not None:
            tone = _PRIORITY_TONES.get(self._selected_item.priority, "neutral")
        colors = DesignTokens.semantic(tone)
        self.issue_badge_label.setStyleSheet(
            f"background-color: {rgba_css(colors['bg'])};"
            f"color: {rgba_css(colors['text'])};"
            f"border-radius: {RADIUS_MD}px;"
            f"padding: 2px 10px;"
        )

    # ------------------------------------------------------------------ Signals

    def _setup_signals(self) -> None:
        self.proceed_translation_btn.clicked.connect(self._on_proceed_clicked)
        self.skip_to_translation_btn.clicked.connect(self._on_skip_clicked)
        self.gap_scan_button.clicked.connect(self._on_gap_scan_clicked)
        self.shadow_audit_button.clicked.connect(self._on_shadow_audit_clicked)
        self.retranscribe_row_btn.clicked.connect(self._on_retranscribe_clicked)
        self.auto_fix_btn.clicked.connect(self._on_auto_fix_clicked)
        self.link_media_btn.clicked.connect(self._on_link_media_clicked)
        self.compare_chinese_btn.clicked.connect(self.compare_selected_in_chinese)
        self.audition_btn.clicked.connect(self._on_audition_clicked)
        self.original_audio_checkbox.toggled.connect(self.audition_controller.set_use_original_audio)
        self.keep_original_btn.clicked.connect(self.keep_selected_original)
        self.adopt_candidate_btn.clicked.connect(self.adopt_selected_candidate)
        self.queue_table.currentCellChanged.connect(self._on_queue_row_changed)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)

        self.workspace.project_loaded.connect(self._on_project_loaded)
        self.workspace.project_context_loaded.connect(self._sync_original_audio_checkbox)
        self.audition_controller.use_original_audio_changed.connect(self._sync_original_audio_checkbox)
        self.workspace.processing_changed.connect(self._on_processing_changed)
        self.workspace.shadow_report_changed.connect(self._schedule_or_refresh_queue)
        self.workspace.gap_scan_changed.connect(self._schedule_or_refresh_queue)
        self.workspace.review_state_changed.connect(self._schedule_or_refresh_queue)
        self.workspace.source_revisions_changed.connect(self._schedule_or_refresh_queue)
        self.model.modelReset.connect(self._schedule_or_refresh_queue)
        cfg.asr_review_mode.valueChanged.connect(self._sync_mode_label)

    # ------------------------------------------------------------------ Workflow & Modes

    def _sync_original_audio_checkbox(self, *_args) -> None:
        has_dialogue = self.audition_controller.has_dialogue_track()
        self.original_audio_checkbox.setVisible(has_dialogue)
        checked = self.audition_controller.use_original_audio if has_dialogue else False
        if self.original_audio_checkbox.isChecked() != checked:
            prev = self.original_audio_checkbox.blockSignals(True)
            self.original_audio_checkbox.setChecked(checked)
            self.original_audio_checkbox.blockSignals(prev)

    def _on_project_loaded(self, _file_path: str) -> None:
        self._show_shadow_when_ready = False
        self._cancel_compare_worker()
        self._pending_translation = None
        self._auto_fixed_count = 0
        self._queue_refresh_pending = False
        self.audition_controller.set_use_original_audio(False)
        if not self._is_tab_sleeping():
            self._sync_original_audio_checkbox()
        self._schedule_or_refresh_queue()

    def _on_processing_changed(self, processing: bool) -> None:
        self._sync_processing_controls(processing)
        if not processing and self._queue_refresh_pending:
            self._queue_refresh_pending = False
            self._refresh_queue()

    def _sync_processing_controls(self, processing: bool) -> None:
        enabled = not processing
        for btn in (
            self.proceed_translation_btn,
            self.skip_to_translation_btn,
            self.gap_scan_button,
            self.shadow_audit_button,
            self.retranscribe_row_btn,
            self.auto_fix_btn,
            self.link_media_btn,
        ):
            btn.setEnabled(enabled)
        if processing:
            for btn in (
                self.compare_chinese_btn,
                self.keep_original_btn,
                self.adopt_candidate_btn,
            ):
                btn.setEnabled(False)
        elif self._selected_item is not None:
            self._render_item(self._selected_item)

    def set_tab_active(self, active: bool) -> None:
        self._tab_active = bool(active)

    def _is_tab_sleeping(self) -> bool:
        if self._tab_active:
            return False
        host = self.parentWidget()
        return bool(host is not None and host.isVisible())

    def _schedule_or_refresh_queue(self) -> None:
        if self.workspace.replacing_project_rows or self.workspace.is_processing or self._is_tab_sleeping():
            self._queue_refresh_pending = True
            return
        self._refresh_queue()

    def _cancel_compare_worker(self) -> None:
        self._compare_request_key = None
        self._compare_request_generation = -1
        worker = self._compare_worker
        self._compare_worker = None
        if worker is not None:
            worker.stop()

    def _sync_mode_label(self, *_args) -> None:
        mode = str(cfg.asr_review_mode.value or "smart")
        self.mode_button.setText(self.tr(ASR_MODE_LABELS.get(mode, "智能核查")))

    def set_asr_review_mode(self, mode: str) -> None:
        if mode in ASR_MODE_LABELS:
            cfg.set(cfg.asr_review_mode, mode)
            self._sync_mode_label()

    def _paths_match(self, a: Optional[str], b: Optional[str]) -> bool:
        if not a or not b:
            return False
        try:
            return Path(a).resolve() == Path(b).resolve()
        except OSError:
            return str(a) == str(b)

    def enter_from_transcription(
        self,
        file_path: str,
        video_path: str,
        *,
        mode: Optional[str] = None,
    ) -> str:
        """Handle post-transcription entry according to `fast` / `smart` / `pro` ASR review mode."""
        active_mode = str(mode or cfg.asr_review_mode.value or "smart").strip().lower()
        if active_mode not in ASR_MODE_LABELS:
            active_mode = "smart"
        if self.is_processing:
            return active_mode

        self._pending_translation = None
        self._auto_fixed_count = 0

        err_parent = self if self.isVisible() else (self.parentWidget() or self)
        if not file_path or not Path(file_path).is_file():
            InfoBar.error(
                self.tr("加载字幕失败"),
                self.tr("找不到转录生成的字幕文件，已中止进入下一步"),
                duration=5000,
                parent=err_parent,
            )
            return active_mode

        try:
            self.project_service.load_subtitle_project(
                file_path,
                video_path=video_path or None,
                restore_reviewed=False,
            )
        except Exception as exc:
            self._pending_translation = None
            InfoBar.error(
                self.tr("加载字幕失败"),
                str(exc),
                duration=5000,
                parent=err_parent,
            )
            return active_mode

        self._pending_translation = (str(file_path), str(video_path or ""))

        if active_mode in ("smart", "pro") and self.model.rowCount() > 0:
            repaired = self.edit_service.auto_fix_timing_anomalies()
            if repaired:
                self._auto_fixed_count += repaired
                self.auto_fixed_tile.set_value(self._auto_fixed_count)
                try:
                    self.project_service.save_project_subtitle(
                        self.workspace.subtitle_path,
                        freeze_all=False,
                        is_main_output=False,
                        layout=self.workspace.source_subtitle_layout,
                        require_unchanged_source=True,
                    )
                except Exception as exc:
                    InfoBar.error(
                        self.tr("保存时间轴修复失败"),
                        str(exc),
                        duration=5000,
                        parent=err_parent,
                    )
                    return active_mode
                self.workspace.dirty = False

        self._shadow_jobs.request()
        if active_mode in ("fast", "smart"):
            self.proceed_to_translation.emit(str(file_path), str(video_path or ""))
        return active_mode

    def on_activated(self) -> None:
        self._tab_active = True
        self._sync_mode_label()
        self._sync_original_audio_checkbox()
        self._sync_processing_controls(self.workspace.is_processing)
        if not self.workspace.is_processing:
            self._queue_refresh_pending = False
            self._refresh_queue()

    def stop_audition(self) -> None:
        self.audition_controller.stop()

    def save_source_subtitle(self, *, error_parent=None) -> bool:
        """Persist raw source/timing edits back to the loaded source subtitle file."""
        sub_path = self.workspace.subtitle_path or ""
        if (self.is_processing or not self.workspace.editing_source_subtitle
                or not sub_path or not Path(sub_path).is_file()):
            return False
        try:
            self.project_service.save_project_subtitle(
                sub_path,
                freeze_all=False,
                is_main_output=False,
                layout=self.workspace.source_subtitle_layout,
                require_unchanged_source=True,
            )
            self.workspace.dirty = False
            return True
        except Exception as error:
            InfoBar.error(
                self.tr("保存原文修改失败"),
                str(error),
                duration=5000,
                parent=error_parent or self,
            )
            return False

    def save_review_dismissals(self, *, error_parent=None) -> bool:
        try:
            self.project_service.save_review_state_only()
            return True
        except Exception as error:
            InfoBar.error(self.tr("保存核查状态失败"), str(error), duration=5000, parent=error_parent or self)
            return False

    def _emit_proceed_to_translation(self) -> None:
        if self.is_processing:
            return
        self.stop_audition()
        sub_path = self.workspace.subtitle_path or ""
        pending_sub = self._pending_translation[0] if self._pending_translation else ""
        pending_vid = self._pending_translation[1] if self._pending_translation else ""
        if not sub_path:
            sub_path = pending_sub
        vid_path = self.workspace.audition_media_path or ""
        if not vid_path and pending_vid and self._paths_match(sub_path, pending_sub):
            vid_path = pending_vid

        if not sub_path:
            InfoBar.warning(
                self.tr("暂无可翻译字幕"),
                self.tr("请先完成语音转录或加载字幕文件"),
                duration=3000,
                parent=self,
            )
            return

        if self.workspace.dirty and self.workspace.editing_source_subtitle and Path(sub_path).is_file():
            if not self.save_source_subtitle():
                return
        elif self.workspace.review_metadata_dirty and Path(sub_path).is_file():
            if not self.save_review_dismissals():
                return

        self.proceed_to_translation.emit(str(sub_path), str(vid_path or ""))

    def _on_proceed_clicked(self) -> None:
        self._emit_proceed_to_translation()

    def _on_skip_clicked(self) -> None:
        self._emit_proceed_to_translation()

    # ------------------------------------------------------------------ Queue & Comparison

    def _refresh_queue(self) -> None:
        prev_id = self._selected_item.item_id if self._selected_item else None
        all_source = self.review_service.build_queue(scope="source")
        active = [it for it in all_source if not it.is_dismissed]
        self._items = active

        suggested = sum(
            1
            for it in active
            if not it.is_verification_region and (self._candidate_text_for(it) or it.priority == PRIORITY_MEDIUM)
        )
        unresolved = max(0, len(active) - suggested)
        self.auto_fixed_tile.set_value(self._auto_fixed_count)
        self.suggested_review_tile.set_value(suggested)
        self.unresolved_tile.set_value(unresolved)

        self.queue_table.blockSignals(True)
        self.queue_table.setUpdatesEnabled(False)
        try:
            self.queue_table.setRowCount(len(active))
            select_row = -1
            for idx, item in enumerate(active):
                prio_text = PRIORITY_LABELS.get(item.priority, item.priority)
                prio_item = QTableWidgetItem(prio_text)
                colors = DesignTokens.semantic(_PRIORITY_TONES.get(item.priority, "neutral"))
                prio_item.setForeground(QBrush(colors["text"]))
                prio_item.setBackground(QBrush(colors["bg"]))
                span_item = QTableWidgetItem(f"{_fmt_ms_precise(item.start_ms)[:8]}")
                title_item = QTableWidgetItem(item.title)
                self.queue_table.setItem(idx, 0, prio_item)
                self.queue_table.setItem(idx, 1, span_item)
                self.queue_table.setItem(idx, 2, title_item)
                if prev_id and item.item_id == prev_id:
                    select_row = idx
        finally:
            self.queue_table.setUpdatesEnabled(True)
            self.queue_table.blockSignals(False)

        self.empty_queue_label.setVisible(len(active) == 0)
        if active:
            target = select_row if select_row >= 0 else 0
            self.queue_table.setCurrentCell(target, 0)
            self._render_item(active[target])
        else:
            self._selected_item = None
            self._render_empty_detail()

    def _candidate_text_for(self, item: ReviewQueueItem) -> str:
        if item.source == "gap":
            for cand in (item.official_text, item.candidate_b_text, item.candidate_a_text):
                cleaned = (cand or "").strip()
                if cleaned:
                    return cleaned
            return ""
        orig = (item.official_text or "").strip()
        for cand in (item.candidate_b_text, item.candidate_a_text):
            cleaned = (cand or "").strip()
            if cleaned and cleaned != orig:
                return cleaned
        return ""

    def _comparison_readings(self, item):
        if item.is_verification_region or (item.source == "gap" and item.candidate_a_text and item.candidate_b_text):
            return item.candidate_a_label, item.candidate_a_text, item.candidate_b_label, item.candidate_b_text
        return (self.tr("原始 ASR"), "" if item.source == "gap" else (item.official_text or "").strip(),
                self.tr("二次识别候选"), self._candidate_text_for(item) or item.candidate_b_text)

    def _diagnostic_key_for(self, item: ReviewQueueItem) -> str:
        if item.is_verification_region:
            return item.dismissal_key
        key = f"{item.item_id}|{item.start_ms}|{item.end_ms}|{self._comparison_readings(item)!r}"
        if item.category == CATEGORY_MISSING:
            key += f"|{self._context_neighbors(item)!r}"
        return key

    def _render_empty_detail(self) -> None:
        self.orig_title_label.setText(self.tr("原始 ASR"))
        self.cand_title_label.setText(self.tr("二次识别候选"))
        self.retranscribe_row_btn.setText(self.tr("重听当前行"))
        self.retranscribe_row_btn.setEnabled(False)
        self.timecode_label.setText("—")
        self.issue_badge_label.setText(self.tr("全部已核查 / 无异常"))
        self.orig_asr_label.setText("—")
        self.orig_zh_ref_label.setText(self.tr("中文参考（临时诊断）：—"))
        self.cand_asr_label.setText("—")
        self.cand_zh_ref_label.setText(self.tr("中文参考（临时诊断）：—"))
        self.ai_opinion_label.setText(
            self.tr("当前没有待处理的 ASR 源文核查项。可直接点击右上角「进入字幕翻译」。")
        )
        for btn in (
            self.compare_chinese_btn,
            self.audition_btn,
            self.keep_original_btn,
            self.adopt_candidate_btn,
        ):
            btn.setEnabled(False)
        self._refresh_badge_style()

    def _render_item(self, item: ReviewQueueItem) -> None:
        self._selected_item = item
        self.timecode_label.setText(
            f"{_fmt_ms_precise(item.start_ms)} — {_fmt_ms_precise(item.end_ms)}"
        )
        badge = _ISSUE_BADGE_LABELS.get(item.category, self.tr("ASR 异常"))
        if item.source == "gap":
            badge = self.tr("疑似漏句")
        self.issue_badge_label.setText(badge)
        self._refresh_badge_style()

        label_a, orig_text, label_b, cand_text = self._comparison_readings(item)
        self.orig_title_label.setText(label_a)
        self.cand_title_label.setText(label_b)
        if item.is_verification_region:
            self.orig_asr_label.setText((orig_text or "—") + "\n\n" + self.tr("区间字幕") + "\n" +
                                        (item.official_text or self.tr("（无关联字幕行）")))
            self.cand_asr_label.setText(cand_text or self.tr("（无核验读数）"))
        elif item.source == "gap":
            gap_label = self.tr("（空档，当前无字幕）")
            self.orig_asr_label.setText(f"{gap_label}\n{orig_text}" if orig_text else gap_label)
            adoption = self._candidate_text_for(item)
            display = cand_text or self.tr("（暂无漏句候选）")
            if adoption and adoption != cand_text:
                display += "\n" + self.tr("待采纳文本：") + adoption
            self.cand_asr_label.setText(display)
        else:
            self.orig_asr_label.setText(orig_text or self.tr("（空档，当前无字幕）"))
            self.cand_asr_label.setText(cand_text or self.tr("（暂无二次识别候选，可点击「重听当前行」获取）"))

        diag_key = self._diagnostic_key_for(item)
        diag: Optional[Dict[str, str]] = self.workspace.ephemeral_asr_diagnostics.get(diag_key)
        if diag:
            self.orig_zh_ref_label.setText(
                self.tr("中文参考（临时诊断）：") + (diag.get("meaning_a") or self.tr("暂无"))
            )
            self.cand_zh_ref_label.setText(
                self.tr("中文参考（临时诊断）：") + (diag.get("meaning_b") or self.tr("暂无"))
            )
            self.ai_opinion_label.setText(diag.get("opinion") or item.plain_reason)
        else:
            self.orig_zh_ref_label.setText(
                self.tr("中文参考（临时诊断）：点击「AI 中文诊断对比」生成（不写入正式翻译缓存）")
            )
            self.cand_zh_ref_label.setText(
                self.tr("中文参考（临时诊断）：点击「AI 中文诊断对比」生成（不写入正式翻译缓存）")
            )
            opinion = item.plain_reason or self.tr("现有证据尚不足以自动改写，建议结合原声试听或点击「AI 中文诊断对比」；无法确认时保留原文。")
            if bool(orig_text) != bool(cand_text):
                opinion += "\n" + self.tr("仅有一版，无法交叉验证")
            self.ai_opinion_label.setText(opinion)
        if not orig_text:
            self.orig_zh_ref_label.setText(self.tr("中文参考（临时诊断）：—"))
        if not cand_text:
            self.cand_zh_ref_label.setText(self.tr("中文参考（临时诊断）：—"))

        can_mutate = not self.is_processing
        self.retranscribe_row_btn.setText(self.tr("逐行重听区间") if item.is_verification_region else self.tr("重听当前行"))
        can_relisten = bool(item.live_region_rows(self.model._data)) if item.region_members else self._resolve_live_row(item) >= 0
        self.retranscribe_row_btn.setEnabled(can_mutate and can_relisten)
        can_adopt = can_mutate and bool(self._candidate_text_for(item)) and (
            self._can_adopt_gap(item) if item.source == "gap" else self._resolve_live_row(item) >= 0
        )
        self.audition_btn.setEnabled(item.end_ms > item.start_ms)
        self.keep_original_btn.setEnabled(can_mutate)
        self.adopt_candidate_btn.setEnabled(can_adopt)
        self.compare_chinese_btn.setEnabled(can_mutate and bool(orig_text or cand_text))

    def _on_queue_row_changed(self, row: int, *_args) -> None:
        if 0 <= row < len(self._items):
            self._render_item(self._items[row])

    # ------------------------------------------------------------------ Actions

    def _on_auto_fix_clicked(self) -> None:
        if self.is_processing:
            return
        repaired = self.edit_service.auto_fix_timing_anomalies()
        if repaired:
            self._auto_fixed_count += repaired
            self.auto_fixed_tile.set_value(self._auto_fixed_count)
            InfoBar.success(
                self.tr("时间轴自动修复完成"),
                self.tr(f"已修复 {repaired} 处时间轴重叠或边界异常"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        else:
            InfoBar.info(
                self.tr("时间轴检查正常"),
                self.tr("未发现需要自动修复的时间轴重叠或倒置异常"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    def _on_gap_scan_clicked(self) -> None:
        if self.is_processing:
            return
        outcome = self.dialog_coordinator.open_gap_review_dialog()
        if outcome.inserted_rows:
            self._refresh_queue()

    def _on_shadow_audit_clicked(self) -> None:
        if self.is_processing:
            return
        if self.workspace.subtitle_path and self.workspace.shadow_report is None:
            self._show_shadow_when_ready = True
            self._shadow_jobs.request(force=True)
            return
        self.dialog_coordinator.open_shadow_verifier_dialog(
            on_locate=lambda start_ms, _end_ms=0: self._locate_by_time(start_ms),
            refresh_if_missing=False,
        )
        self._refresh_queue()

    def _on_shadow_result(self, result, error):
        if not self._show_shadow_when_ready:
            return
        self._show_shadow_when_ready = False
        if self._is_tab_sleeping():
            return
        if error or self.workspace.shadow_report is None:
            InfoBar.info(self.tr("异常核查"), error or self.tr("当前字幕暂无词级 ASR 证据"), parent=self)
        else:
            self._on_shadow_audit_clicked()

    def _locate_by_time(self, start_ms: int) -> None:
        for idx, item in enumerate(self._items):
            if abs(item.start_ms - int(start_ms)) <= 1000:
                self.queue_table.setCurrentCell(idx, 0)
                return

    def _on_retranscribe_clicked(self) -> None:
        if self.is_processing:
            return
        item = self._selected_item
        if item is None or (not item.region_members and item.row_index < 0):
            InfoBar.warning(
                self.tr("重听当前行"),
                self.tr("请先在左侧选中关联到字幕行的核查项"),
                duration=2500,
                parent=self,
            )
            return
        rows = item.live_region_rows(self.model._data) if item.region_members else [self._resolve_live_row(item)]
        if not rows or rows[0] < 0:
            InfoBar.warning(
                self.tr("重听当前行"),
                self.tr("该核查项对应的字幕行已变化或与时间轴失配，请重新核查"),
                duration=3000,
                parent=self,
            )
            return
        outcome = self.dialog_coordinator.open_row_retranscribe_dialog(
            rows,
            multipass_mode=True,
            auto_chinese_gloss=True,
        )
        if outcome.applied_rows:
            self._refresh_queue()

    def _on_link_media_clicked(self) -> None:
        if self.is_processing:
            return
        self.dialog_coordinator.link_media_interactive()

    def _on_audition_clicked(self) -> None:
        if self._selected_item is None:
            return
        self.audition_controller.play_span(
            self._selected_item.start_ms,
            self._selected_item.end_ms,
        )

    def _can_adopt_gap(self, item: ReviewQueueItem) -> bool:
        if item.source != "gap" or item.end_ms <= item.start_ms or item.start_ms < 0:
            return False
        if item.gap_id:
            if any(row.get("source_gap_id") == item.gap_id for row in self.model._data.values()):
                return False
            for rec in self.workspace.gap_records:
                if rec.get("gap_id") == item.gap_id and (
                    rec.get("linked_segment_id") or rec.get("resolution", "pending") != "pending"
                ):
                    return False
        if any(
            int(row.get("start_time", 0)) < int(item.end_ms)
            and int(item.start_ms) < int(row.get("end_time", 0))
            for row in self.model._data.values()
        ):
            return False
        return True

    def _resolve_live_row(self, item: ReviewQueueItem) -> int:
        """Resolve a live row ONLY when identity, timing, and source text still match."""
        if item.row_index < 0:
            return -1
        expected_text = (item.official_text or "").strip()
        if item.segment_id:
            resolved = self.workspace.row_index_for_segment(item.segment_id)
            if resolved < 0:
                return -1
            row = self.model._data.get(str(resolved + 1))
            if not isinstance(row, dict) or row.get("review_status") == "frozen":
                return -1
            start_ms = int(row.get("start_time", 0))
            end_ms = int(row.get("end_time", start_ms))
            if not (start_ms < int(item.end_ms) and int(item.start_ms) < end_ms):
                return -1
            if expected_text and str(row.get("original_subtitle") or "").strip() != expected_text:
                return -1
            return resolved
        if 0 <= item.row_index < self.model.rowCount():
            row = self.model._data.get(str(item.row_index + 1))
            if not isinstance(row, dict) or row.get("review_status") == "frozen":
                return -1
            if (
                int(row.get("start_time", -1)) == int(item.start_ms)
                and int(row.get("end_time", -1)) == int(item.end_ms)
                and str(row.get("original_subtitle") or "").strip() == expected_text
            ):
                return item.row_index
        return -1

    def _selected_queue_items(self) -> List[ReviewQueueItem]:
        rows = sorted(
            {
                idx.row()
                for idx in self.queue_table.selectedIndexes()
                if 0 <= idx.row() < len(self._items)
            }
        )
        if rows:
            return [self._items[r] for r in rows]
        if self._selected_item is not None and self._selected_item in self._items:
            return [self._selected_item]
        return []

    def _on_queue_selection_changed(self) -> None:
        selected = self._selected_queue_items()
        count = len(selected)
        if count > 1:
            adoptable = sum(
                1
                for item in selected
                if bool(self._candidate_text_for(item))
                and (self._can_adopt_gap(item) if item.source == "gap" else self._resolve_live_row(item) >= 0)
            )
            self.keep_original_btn.setText(self.tr(f"批量保留原文 ({count})"))
            self.adopt_candidate_btn.setText(self.tr(f"批量采纳候选 ({adoptable})"))
            self.keep_original_btn.setEnabled(not self.is_processing)
            self.adopt_candidate_btn.setEnabled(not self.is_processing and adoptable > 0)
        else:
            self.keep_original_btn.setText(self.tr("保留原文"))
            self.adopt_candidate_btn.setText(self.tr("采纳候选"))
            if count == 1:
                self._render_item(selected[0])

    def _show_queue_context_menu(self, pos) -> None:
        selected = self._selected_queue_items()
        if self.is_processing or not selected:
            return
        menu = RoundMenu(parent=self)
        keep_act = Action(
            FIF.ACCEPT,
            self.tr(f"保留原文 ({len(selected)})") if len(selected) > 1 else self.tr("保留原文"),
        )
        keep_act.triggered.connect(self.keep_selected_original)
        menu.addAction(keep_act)

        adoptable = sum(
            1
            for item in selected
            if bool(self._candidate_text_for(item))
            and (self._can_adopt_gap(item) if item.source == "gap" else self._resolve_live_row(item) >= 0)
        )
        adopt_act = Action(
            FIF.EDIT,
            self.tr(f"采纳候选 ({adoptable})") if len(selected) > 1 else self.tr("采纳候选"),
        )
        adopt_act.setEnabled(adoptable > 0)
        adopt_act.triggered.connect(self.adopt_selected_candidate)
        menu.addAction(adopt_act)

        menu.addSeparator()
        sel_all_act = Action(FIF.CHECKBOX, self.tr("全选队列"))
        sel_all_act.triggered.connect(self.queue_table.selectAll)
        menu.addAction(sel_all_act)
        menu.exec(self.queue_table.viewport().mapToGlobal(pos))

    def keep_selected_original(self) -> bool:
        """Keep original ASR text intact and dismiss the selected source review item(s)."""
        selected = self._selected_queue_items()
        if self.is_processing or not selected:
            return False
        self.review_service.dismiss_review_items(
            (item.dismissal_key or item.item_id for item in selected),
            gaps=((item.gap_id, item.raw_ref) for item in selected if item.source == "gap" and item.gap_id),
        )
        return True

    def adopt_selected_candidate(self) -> bool:
        """Adopt the secondary ASR candidate(s) via Application Services (updates `original_subtitle`)."""
        selected = self._selected_queue_items()
        if self.is_processing or not selected:
            return False
        adopted_any = False
        dismiss_keys: List[str] = []
        for item in selected:
            cand_text = self._candidate_text_for(item)
            if not cand_text:
                continue
            if item.source == "gap":
                if not self._can_adopt_gap(item):
                    continue
                self.review_service.accept_gap_cue(
                    cue=item.raw_ref,
                    text=cand_text,
                    start_ms=item.start_ms,
                    end_ms=item.end_ms,
                    gap_id=item.gap_id,
                )
                dismiss_keys.append(item.dismissal_key or item.item_id)
                adopted_any = True
                continue
            live_row = self._resolve_live_row(item)
            if live_row < 0:
                continue
            if self.edit_service.update_original(live_row, cand_text):
                dismiss_keys.append(item.dismissal_key or item.item_id)
                adopted_any = True
        if dismiss_keys:
            self.review_service.dismiss_review_items(dismiss_keys)
        self._refresh_queue()
        return adopted_any

    def _context_neighbors(self, item: ReviewQueueItem) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        rows = list(self.model._data.values())
        row_idx = self._resolve_live_row(item)
        members = item.live_region_rows(self.model._data, include_frozen=True) if item.region_members else []
        if members or row_idx >= 0:
            indices = members or [row_idx]
            first, last = min(indices), max(indices)
            before = rows[max(0, first - 2):first]
            after = rows[last + 1:last + 3]
        elif item.category == CATEGORY_MISSING:
            dialogue = [row for row in rows if row.get("review_status") != "ignored"
                        and (row.get("original_subtitle") or row.get("translated_subtitle"))
                        and row.get("start_time") is not None and row.get("end_time") is not None]
            before = sorted((row for row in dialogue if int(row["end_time"]) <= item.start_ms),
                            key=lambda row: int(row["end_time"]))[-2:]
            after = sorted((row for row in dialogue if int(row["start_time"]) >= item.end_ms),
                           key=lambda row: int(row["start_time"]))[:2]
        else:
            return [], []

        def readings(neighbors):
            return [(row.get("original_subtitle") or "", row.get("translated_subtitle") or "") for row in neighbors]

        return readings(before), readings(after)

    def compare_selected_in_chinese(self) -> None:
        """Run strictly read-only ephemeral Chinese diagnostic comparison (never touches formal cache)."""
        if self.is_processing:
            return
        item = self._selected_item
        if item is None:
            return
        label_a, text_a, label_b, text_b = self._comparison_readings(item)
        if not text_a and not text_b:
            return
        self._cancel_compare_worker()

        diag_key = self._diagnostic_key_for(item)
        request_gen = self.workspace.project_generation
        self._compare_request_key = diag_key
        self._compare_request_generation = request_gen
        before_ctx, after_ctx = self._context_neighbors(item)
        sub_cfg = None
        try:
            sub_cfg = TaskFactory.create_subtitle_task(
                file_path=self.workspace.subtitle_path or "subtitle.srt"
            ).subtitle_config
        except Exception:
            sub_cfg = None

        self.compare_chinese_btn.setEnabled(False)
        self.ai_opinion_label.setText(self.tr("正在生成临时中文诊断对比…"))
        worker = CompareCandidatesThread(
            {
                "label_a": label_a,
                "text_a": text_a,
                "label_b": label_b,
                "text_b": text_b,
                "before_context": before_ctx,
                "after_context": after_ctx,
                "subtitle_config": sub_cfg,
                "custom_prompt": self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            }
        )
        self._compare_worker = worker
        worker.ready.connect(
            lambda res, w=worker, g=request_gen, k=diag_key: self._on_compare_finished(w, g, k, res, (label_a, label_b))
        )
        worker.error.connect(
            lambda err, w=worker, g=request_gen, k=diag_key: self._on_compare_failed(w, g, k, err)
        )
        worker.start()

    def _on_compare_finished(
        self,
        worker: CompareCandidatesThread,
        request_gen: int,
        diag_key: str,
        res: CandidateComparisonResult,
        labels=None,
    ) -> None:
        if (
            worker is not self._compare_worker
            or self.workspace.project_generation != request_gen
            or self._compare_request_key != diag_key
        ):
            return
        self.compare_chinese_btn.setEnabled(not self.is_processing)
        opinion = res.format_display(*(labels or (self.tr("原始 ASR"), self.tr("二次识别候选"))))
        self.workspace.ephemeral_asr_diagnostics[diag_key] = {
            "meaning_a": res.meaning_a or self.tr("（未返回独立释义）"),
            "meaning_b": res.meaning_b or self.tr("（未返回独立释义）"),
            "difference_summary": res.difference_summary,
            "recommendation": res.recommendation,
            "confidence": res.confidence,
            "opinion": self.tr("只看文本，未核对音频") + "\n" + opinion,
        }
        if self._selected_item is not None and self._diagnostic_key_for(self._selected_item) == diag_key:
            self._render_item(self._selected_item)

    def _on_compare_failed(
        self,
        worker: CompareCandidatesThread,
        request_gen: int,
        diag_key: str,
        err: str,
    ) -> None:
        if (
            worker is not self._compare_worker
            or self.workspace.project_generation != request_gen
            or self._compare_request_key != diag_key
        ):
            return
        self.compare_chinese_btn.setEnabled(not self.is_processing)
        self.ai_opinion_label.setText(self.tr("临时中文诊断生成失败：") + str(err))

    def closeEvent(self, event) -> None:
        self._shadow_jobs.stop()
        self.stop_audition()
        self._cancel_compare_worker()
        if self._owns_audition_controller:
            self.audition_controller.player.cleanup()
        try:
            cfg.asr_review_mode.valueChanged.disconnect(self._sync_mode_label)
        except (TypeError, RuntimeError):
            pass
        super().closeEvent(event)
