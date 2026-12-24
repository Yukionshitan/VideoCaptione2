# -*- coding: utf-8 -*-
"""Dedicated `4 字幕核查` workbench page uniting translation review, speech gap scan,
Shadow ASR anomaly inspection, local dual-model re-listening, and read-only
Chinese-context candidate comparison for non-source-language speakers.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Optional, Sequence, Tuple

from PyQt5.QtCore import QTime, QEvent, QItemSelectionModel, QModelIndex, QSignalBlocker, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QFont, QFontMetrics, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QShortcut,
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
    LineEdit,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    SingleDirectionScrollArea,
    TableView,
    TableWidget,
    TransparentDropDownPushButton,
    TransparentPushButton,
    TransparentToolButton,
    setFont,
)

from app.application.project_service import ProjectSwitchCancelled
from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.audition_controller import AuditionController
from app.core.bk_asr.audio_clips import resolve_project_audio
from app.components.gap_review_dialog import GapReviewThread
from app.components.review_dialog_coordinator import ReviewDialogCoordinator
from app.components.review_delivery_filters import DELIVERY_FILTERS, delivery_groups
from app.components.subtitle_edit_controls import (
    bind_subtitle_edit_shortcuts, confirm_batch_subtitle_delete, confirm_subtitle_output,
    SubtitleExportMixin, prompt_shift_subtitle_rows,
)
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    HorizontalSeparator,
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
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor.subtitle_cleaner import is_untranslated_vocal_loop
from app.core.bk_asr.asr_verifier import deduplicate_against_gap_review
from app.core.bk_asr.gap_review import (
    gap_store_path,
    load_gap_store,
    replace_gap_scan_records,
    save_gap_store,
    sync_gap_records,
)
from app.core.bk_asr.relisten_groups import group_relisten_rows
from app.core.bk_asr.row_retranscriber import RELISTEN_DISPLAY_MODES, QWEN_FAST_MODE
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    RowRetranscribeResult,
    long_span_dialogue,
    relisten_span_key,
    with_verification_spans,
)
from app.core.bk_asr.gap_verifier import GapReviewCue
from app.core.entities import OutputSubtitleFormatEnum, SupportedSubtitleFormats
from app.core.subtitle_media import MEDIA_SUFFIXES, find_media, remember_media
from app.core.subtitle_processor.agent_reviewer import (
    AGENT_BACKEND_LABELS,
    AGENT_CLI_CHUNK_SIZE,
    AGENT_PACK_SCHEMA_VERSION,
    AgentDecision,
    AgentDecisionBundle,
    AgentReviewPackInfo,
    agent_alerts_match,
    agent_dismissal_key,
    agent_gap_matches,
    agent_live_row_key,
    agent_project_id,
    agent_row_keys,
    apply_agent_decisions_to_model_data,
    default_agent_pack_dir,
    is_row_protected_from_agent,
    load_agent_decisions,
    select_agent_review_items,
    validate_agent_manifest_items,
)
from app.core.subtitle_processor.agent_review.models import requires_review_audio
from app.core.subtitle_processor.agent_review.packer import managed_cli_pack_root
from app.core.subtitle_processor.review_policy import (
    deduplicate_row_alerts,
    filter_review_items,
    merge_repetition_alerts,
    review_sort_key,
)
from app.core.subtitle_processor.review_detection import audio_observation, timing_evidence
from app.core.subtitle_processor.review_policy import review_method
from app.core.subtitle_processor.semantic_review import original_dialogue, semantic_coverage
from app.core.subtitle_processor.review_assistant import (
    comparison_context,
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    is_chinese_target_language,
    PRIORITY_HIGH,
    PRIORITY_LABELS,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    PRIORITY_ORDER,
    ReviewQueueItem,
    effective_char_count,
)
from app.thread.review_threads import (
    AgentCliReviewThread,
    AgentPackExportThread,
    AutoSplitCueThread,
    CompareCandidatesThread,
    MultiPassRetranscribeThread,
    SemanticScanThread,
    ShadowVerifierJobs,
)
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.translation_context import ProjectTranslationContext, review_context_hash
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    load_review_subtitle,
    remember_translation_project,
)
from app.components.subtitle_table_model import (
    SubtitleTableDelegate,
    SubtitleTableModel,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.utils.get_subtitle_style import get_subtitle_style
from app.core.utils.video_utils import is_audio_only_media
from app.thread.retranslate_rows_thread import RetranslateRowsThread


_CURRENT_AUDIO = object()


def _semantic_agent_ids(items, incomplete):
    return tuple(dict.fromkeys(it.item_id for it in items if not it.is_dismissed
                               and (it.source == "semantic" or it.priority == PRIORITY_HIGH)))


def _fmt_ms_short(ms: int) -> str:
    ms = max(0, int(ms))
    total_s = ms // 1000
    m, s = divmod(total_s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


_PRIORITY_TONES = {
    PRIORITY_HIGH: "danger",
    PRIORITY_MEDIUM: "warning",
    PRIORITY_LOW: "neutral",
}


class SubtitleReviewInterface(QWidget, SubtitleExportMixin):
    """Dedicated `4 字幕核查` workbench uniting ASR anomaly/gap checks and translation QA."""

    finished = pyqtSignal(str, str)
    review_completed = pyqtSignal(str)
    batch_review_confirmed = pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        *,
        workspace: Optional[SubtitleWorkspace] = None,
        translation_interface=None,
        review_scope: str = "all",
        audition_controller: Optional[AuditionController] = None,
    ):
        super().__init__(parent)
        self.setObjectName("SubtitleReviewInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)

        # Deprecated: retained solely for legacy test fixtures; SubtitleReviewInterface
        # never invokes translation_interface directly and communicates via SubtitleWorkspace
        # and the shared Application Services.
        self.translation_interface = translation_interface
        self._review_scope = str(review_scope or "all")
        self._tab_active = True
        if workspace is None:
            model = SubtitleTableModel("")
            workspace = SubtitleWorkspace(model=model, parent=self)
            workspace.custom_prompt_text = cfg.custom_prompt_text.value
        elif workspace.model is None:
            workspace.model = SubtitleTableModel("")
        self.workspace = workspace
        self.model: SubtitleTableModel = workspace.model
        self.edit_service = workspace.edit_service
        self.project_service = workspace.project_service
        self.review_service = workspace.review_service

        self._queue_filter = "all"
        self._draft_time = ""
        self._compact_review = False
        self._table_visible_before_compact = True
        self._merged_repetition_dismissals = {}
        self._same_cause_repetition_dismissals: dict[str, str] = {}
        self._queue_refresh_pending = False
        self._syncing_selection = False
        self._all_items: List[ReviewQueueItem] = []
        self._auto_gap_cache = {}
        self._queue_render_keys = []
        self._visible_items: List[ReviewQueueItem] = []
        self._selected_item: Optional[ReviewQueueItem] = None
        self._compare_cache: dict[str, tuple[tuple, str]] = {}
        self._persisted_compare_cache: dict[str, str] = {}
        self._compare_request: Optional[tuple[str, tuple, str, str]] = None
        self._multipass_cache: dict[int, tuple[tuple, MultiPassRowResult]] = {}
        self._persisted_relisten_cache: dict[str, MultiPassRowResult | RowRetranscribeResult] = {}
        self._multipass_target: Optional[tuple[int, tuple]] = None
        self._audition_row = -1
        self._local_worker: Optional[
            GapReviewThread
            | RetranslateRowsThread
            | MultiPassRetranscribeThread
            | AutoSplitCueThread
            | AgentCliReviewThread
            | AgentPackExportThread
            | SemanticScanThread
        ] = None
        self._split_write_guards = None
        self._split_target_item_id: str = ""
        self._shadow_jobs = ShadowVerifierJobs.for_workspace(workspace)
        self._shadow_jobs.completed.connect(self._on_shadow_result)
        self._notify_shadow = False
        self._operation_generation = -1
        self._retranslate_applied_count = 0
        self._retranslate_rejected_count = 0
        self._compare_worker: Optional[CompareCandidatesThread] = None
        self._last_bottom_error: str = ""
        self._multipass_audio_signature = None
        self._owns_audition_controller = audition_controller is None
        self.audition_controller = audition_controller or AuditionController(
            self.workspace, self, prefix="caption-review-audition-"
        )
        self._audio_player = self.audition_controller.player
        self.dialog_coordinator = ReviewDialogCoordinator(
            self, self.workspace, self.audition_controller
        )

        self._init_ui()
        self._setup_signals()
        self._sync_processing_controls()
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        self._refresh_save_state_label()
        self._reload_persisted_relisten_cache(refresh_inspector=False)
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
            self.tr("字幕审校"),
            self.tr("复核译文校正、漏句与 ASR 异常 · 支持核查清单多选批量处理"),
            self,
        )
        self._setup_header_actions()
        self.main_layout.addWidget(self.page_header)

        self._setup_workflow_guide_bar()
        self._setup_command_bar()
        self._setup_filter_bar()
        self._setup_compact_review_actions()
        self._setup_splitter_workspace()
        self._setup_bottom_bar()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _setup_header_actions(self) -> None:
        self.save_state_label = CaptionLabel("", self.page_header)
        self.page_header.actions.addWidget(self.save_state_label)

        save_menu = RoundMenu(parent=self)
        save_menu.view.setMaxVisibleItems(10)
        save_current_action = Action(FIF.SAVE, self.tr("保存当前字幕 (Ctrl+S)"))
        save_current_action.triggered.connect(lambda: self.save_current_subtitle(notify=True))
        save_menu.addAction(save_current_action)
        save_menu.addSeparator()
        for fmt in OutputSubtitleFormatEnum:
            action = Action(text=fmt.value)
            action.triggered.connect(lambda checked, f=fmt.value: self.on_save_format_clicked(f))
            save_menu.addAction(action)
        save_menu.addSeparator()
        export_all_action = Action(FIF.LAYOUT, self.tr("导出全部排布 (.srt)"))
        export_all_action.triggered.connect(self.on_export_all_layouts_clicked)
        save_menu.addAction(export_all_action)

        self.save_button = TransparentDropDownPushButton(self.tr("导出"), self, FIF.SAVE)
        self.save_button.setMenu(save_menu)
        self.save_button.setFixedHeight(CONTROL_HEIGHT)
        self.save_button.setToolTip(self.tr("保存或导出字幕文件"))
        self.page_header.actions.addWidget(self.save_button)

        # Strictly 1 solid PrimaryPushButton on this page
        self.confirm_synthesis_btn = PrimaryPushButton(
            self.tr("确认并合成视频"), self, icon=FIF.VIDEO
        )
        self.confirm_synthesis_btn.setFixedHeight(CONTROL_HEIGHT)
        self.confirm_synthesis_btn.setToolTip(self.tr("同步保存当前字幕修改并进入视频合成"))
        self.confirm_synthesis_btn.clicked.connect(self.confirm_and_proceed_to_synthesis)
        self.page_header.actions.addWidget(self.confirm_synthesis_btn)

    def _setup_workflow_guide_bar(self) -> None:
        """Compact 3-step causal guide strip clarifying review order and active next action."""
        self.workflow_guide_bar = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        guide_layout = QHBoxLayout(self.workflow_guide_bar)
        guide_layout.setContentsMargins(10, 4, 10, 4)
        guide_layout.setSpacing(8)

        self.guide_step1_label = CaptionLabel(self.tr("① 源文清理：待加载"), self.workflow_guide_bar)
        self.guide_step2_label = CaptionLabel(self.tr("② 核查疑点：可逐条试听或批量重听"), self.workflow_guide_bar)
        self.delivery_filter = TransparentDropDownPushButton(self.tr("③ 交付概况"), self.workflow_guide_bar)
        self.delivery_filter.setFixedHeight(24)
        setFont(self.delivery_filter, 12)
        self.delivery_filter.setToolTip(self.tr("按交付问题筛选下方清单，点「全部」返回"))
        self.delivery_menu = RoundMenu(parent=self.delivery_filter)
        self.delivery_filter.setMenu(self.delivery_menu)
        self.delivery_filter.clicked.connect(self._prepare_delivery_menu)
        self.guide_step2_label.setWordWrap(True)
        self.guide_step2_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for lbl in (self.guide_step1_label, self.guide_step2_label):
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.guide_arrow_1 = CaptionLabel("→", self.workflow_guide_bar)
        self.guide_arrow_2 = CaptionLabel("→", self.workflow_guide_bar)

        self.guide_ignore_vocals_btn = TransparentPushButton(FIF.MUTE, self.tr("一键免译拟声"), self.workflow_guide_bar)
        self.guide_ignore_vocals_btn.setFixedHeight(24)
        setFont(self.guide_ignore_vocals_btn, 11)
        self.guide_ignore_vocals_btn.setToolTip(self.tr("将纯拟声/重复叹词行标为免译，跳过后续翻译与复核"))
        self.guide_ignore_vocals_btn.clicked.connect(self.ignore_vocal_loops)
        self.guide_ignore_vocals_btn.hide()

        self.guide_jump_overlong_btn = TransparentPushButton(FIF.CUT, self.tr("定位超长段"), self.workflow_guide_bar)
        self.guide_jump_overlong_btn.setFixedHeight(24)
        setFont(self.guide_jump_overlong_btn, 11)
        self.guide_jump_overlong_btn.setToolTip(self.tr("依次跳转到 ≥7 秒的超长字幕行，可在右侧直接点「智能拆句」"))
        self.guide_jump_overlong_btn.clicked.connect(self._jump_to_next_overlong_row)
        self.guide_jump_overlong_btn.hide()

        guide_layout.addWidget(self.guide_step1_label)
        guide_layout.addWidget(self.guide_ignore_vocals_btn)
        guide_layout.addWidget(self.guide_jump_overlong_btn)
        guide_layout.addWidget(self.guide_arrow_1)
        guide_layout.addWidget(self.guide_step2_label, 1)
        guide_layout.addWidget(self.guide_arrow_2)
        guide_layout.addWidget(self.delivery_filter)
        self.main_layout.addWidget(self.workflow_guide_bar)

    def _prepare_delivery_menu(self):
        self._commit_subtitle_editor()
        summary, groups = delivery_groups(self)
        menu = self.delivery_menu
        menu.clear()
        menu.view.clear()
        coverage = Action(text=self.tr(f"体检 {summary.covered}/{summary.total} 行 · 原文未核实 {len(summary.unverified)} 行"))
        coverage.setEnabled(False)
        menu.addAction(coverage)
        for mode, label in DELIVERY_FILTERS.items():
            if groups[mode]:
                action = Action(text=self.tr(f"{label} ({len(groups[mode])})"))
                action.triggered.connect(lambda checked=False, key=mode: self._set_queue_filter(key))
                menu.addAction(action)
        if not any(groups.values()):
            done = Action(text=self.tr("当前没有待核查项"))
            done.setEnabled(False)
            menu.addAction(done)
        if self.workspace.review_audit:
            counts = self.workspace.review_audit
            misses = sum(v == "missed" for v in counts.values())
            stats = Action(text=self.tr(f"累计抽查 {len(counts)} 次 · 人工发现问题 {misses} 次"))
            stats.setEnabled(False)
            menu.addAction(stats)
        if groups["delivery_translation"]:
            menu.addSeparator()
            translate = Action(FIF.LANGUAGE, self.tr("补翻缺译及过期行"))
            translate.setEnabled(not self.is_processing)
            translate.triggered.connect(self._translate_delivery_rows)
            menu.addAction(translate)

    def _translate_delivery_rows(self):
        self._commit_subtitle_editor()
        _, groups = delivery_groups(self, "delivery_translation")
        self.retranslate_selected_rows([it.row_index for it in groups["delivery_translation"]])

    def _refresh_workflow_guide(
        self, *, semantic_count: int = 0, unlockable_count: int = 0, untranslated_count: int = 0,
        incomplete: bool = False, pending_high: int = 0,
    ) -> None:
        if not hasattr(self, "workflow_guide_bar"):
            return
        if self.model.rowCount() == 0:
            self.guide_step1_label.setText(self.tr("① 源文清理：请先加载字幕"))
            self.guide_ignore_vocals_btn.hide()
            self.guide_jump_overlong_btn.hide()
            self.guide_step2_label.setText(self.tr("② 核查疑点：可逐条试听或批量重听"))
            self.delivery_filter.setText(self.tr("③ 交付概况"))
            self.delivery_filter.setEnabled(False)
            return

        vocal_rows = self._vocal_loop_rows()
        overlong_rows = self._overlong_rows()
        overlong_cnt = len(overlong_rows)
        step1_parts = []
        if vocal_rows:
            step1_parts.append(f"{len(vocal_rows)} 拟声")
        if overlong_cnt:
            step1_parts.append(f"{overlong_cnt} 超长段")
        self.guide_step1_label.setText(
            self.tr(f"① 源文清理：{' · '.join(step1_parts)}") if step1_parts else self.tr("① 源文清理：已就绪 ✓")
        )
        self.guide_ignore_vocals_btn.setVisible(bool(vocal_rows))
        if vocal_rows:
            self.guide_ignore_vocals_btn.setText(self.tr(f"免译拟声 ({len(vocal_rows)})"))
        self.guide_jump_overlong_btn.setVisible(bool(overlong_cnt))
        if overlong_cnt:
            self.guide_jump_overlong_btn.setText(self.tr(f"定位超长段 ({overlong_cnt})"))

        has_scan = self.workspace.semantic_report is not None
        if unlockable_count > 0:
            self.guide_step2_label.setText(
                self.tr(f"② 核查疑点：{unlockable_count} 条受保护行高把握建议，可逐条确认或解锁采纳")
            )
        elif self.workspace.agent_advisories:
            pending = self.workspace.agent_advisories.values()
            human = sum(adv.get("action") == "needs_human" for adv in pending)
            self.guide_step2_label.setText(
                self.tr(f"② 核查疑点 · 人工核查 {human} 项 · 待确认建议 {len(pending) - human} 项")
            )
        elif semantic_count:
            self.guide_step2_label.setText(
                self.tr(f"② 语义疑点 {semantic_count} 项 · 可逐条核查，原声存疑时用「批量重听」")
            )
        elif incomplete:
            self.guide_step2_label.setText(self.tr("② 语义体检未覆盖全片，可继续体检或手动核查"))
        elif pending_high:
            self.guide_step2_label.setText(self.tr(f"② 高优先 {pending_high} 项 · 可逐条核查或批量重听"))
        elif has_scan:
            self.guide_step2_label.setText(self.tr("② 语义疑点已处理 ✓"))
        else:
            self.guide_step2_label.setText(self.tr("② 可直接核查清单，也可用「AI 语义体检」查找疑点"))

        self.delivery_filter.setEnabled(True)
        status = DELIVERY_FILTERS.get(self._queue_filter)
        if not status:
            status = "交付概况"
            if untranslated_count:
                status = f"交付 · 未译 {untranslated_count} 行"
            elif pending_high:
                status = f"交付 · 高优先 {pending_high} 项"
        self.delivery_filter.setText(self.tr(f"③ {status}"))

    def _setup_command_bar(self) -> None:
        self.command_bar = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        bar_layout = FlowLayout(self.command_bar)
        bar_layout.setContentsMargins(8, 5, 8, 5)
        bar_layout.setHorizontalSpacing(6)
        bar_layout.setVerticalSpacing(4)

        self.open_file_button = TransparentPushButton(FIF.FOLDER_ADD, self.tr("打开"), self.command_bar)
        self.open_file_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.open_file_button, 12)
        self.open_file_button.setToolTip(self.tr("打开字幕文件直接审校 (SRT / ASS / VTT)"))
        self.open_file_button.clicked.connect(self.on_file_select)
        bar_layout.addWidget(self.open_file_button)

        self.open_folder_button = TransparentToolButton(FIF.FOLDER, self.command_bar)
        self.open_folder_button.setFixedSize(COMPACT_CONTROL_HEIGHT, COMPACT_CONTROL_HEIGHT)
        self.open_folder_button.setToolTip(self.tr("打开字幕所在文件夹"))
        self.open_folder_button.clicked.connect(self.on_open_folder_clicked)
        bar_layout.addWidget(self.open_folder_button)

        self.gap_scan_button = SoftToggleButton(
            FIF.HEADPHONE, self.tr("漏句复查"), self.command_bar, tone="success", compact=True, checkable=False
        )
        self.gap_scan_button.setToolTip(self.tr("扫描字幕空档中的人声并双模型复听补漏，结果直接汇入下方核查清单"))
        self.gap_scan_button.clicked.connect(self.start_gap_scan)
        bar_layout.addWidget(self.gap_scan_button)

        self.shadow_audit_button = SoftToggleButton(
            FIF.SEARCH, self.tr("异常核查"), self.command_bar, tone="info", compact=True, checkable=False
        )
        self.shadow_audit_button.setToolTip(self.tr("加载/刷新 ASR Shadow 异常诊断（识别错误、幻觉、超长对齐）"))
        self.shadow_audit_button.clicked.connect(self.refresh_shadow_diagnostics)
        bar_layout.addWidget(self.shadow_audit_button)
        self.semantic_scan_btn = SoftToggleButton(
            FIF.SEARCH, self.tr("AI 语义体检"), self.command_bar, tone="accent", compact=True, checkable=False
        )
        self.semantic_scan_btn.setToolTip(self.tr(
            "将未忽略的双语字幕、项目背景和术语分批发送给当前翻译 LLM，按接口计费。只标记疑点，不发送音频或修改字幕。"
        ))
        self._scan_tooltip = self.semantic_scan_btn.toolTip()
        self.semantic_scan_btn.clicked.connect(self.start_semantic_scan)
        bar_layout.addWidget(self.semantic_scan_btn)
        self.scan_listen_btn = SoftToggleButton(
            FIF.HEADPHONE, self.tr("体检并重听"), self.command_bar, tone="accent", compact=True, checkable=False
        )
        self.scan_listen_btn.setToolTip(self.tr(
            "AI 体检按当前翻译接口计费，再用本地千问重听有原声疑点的片段。复用有效缓存，只展示证据，不改字幕。"
        ))
        self.scan_listen_btn.clicked.connect(lambda: self.start_semantic_scan(auto_listen=True))
        bar_layout.addWidget(self.scan_listen_btn)

        self.unlock_protected_advisories_btn = SoftToggleButton(
            FIF.ACCEPT, self.tr("解锁采纳受保护建议"), self.command_bar, tone="warning", compact=True, checkable=False
        )
        self.unlock_protected_advisories_btn.setToolTip(
            self.tr("一键解锁并应用本批高把握且已听原声的受保护行建议（支持一键撤销）")
        )
        self.unlock_protected_advisories_btn.clicked.connect(self._confirm_unlockable_agent_advisories)
        self.unlock_protected_advisories_btn.hide()
        bar_layout.addWidget(self.unlock_protected_advisories_btn)

        self.batch_relisten_button = SoftToggleButton(
            FIF.MICROPHONE, self.tr("批量重听"), self.command_bar, tone="warning", compact=True, checkable=False
        )
        self.batch_relisten_button.setToolTip(
            self.tr("默认只用千问 Qwen3-ASR 重听有原声疑点的行。可在列表中调整范围")
        )
        self.batch_relisten_button.clicked.connect(self.open_batch_relisten_picker)
        bar_layout.addWidget(self.batch_relisten_button)

        self.adopt_all_corrected_btn = TransparentPushButton(FIF.ACCEPT, self.tr("采纳全部校正原文"), self.command_bar)
        self.adopt_all_corrected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.adopt_all_corrected_btn, 12)
        self.adopt_all_corrected_btn.setEnabled(False)
        self.adopt_all_corrected_btn.clicked.connect(self.adopt_all_corrected_rows)
        bar_layout.addWidget(self.adopt_all_corrected_btn)

        self.translate_untranslated_btn = TransparentPushButton(
            FIF.SYNC, self.tr("补翻未译行"), self.command_bar
        )
        self.translate_untranslated_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.translate_untranslated_btn, 12)
        self.translate_untranslated_btn.clicked.connect(self.retranslate_untranslated_rows)
        self.translate_untranslated_btn.hide()
        bar_layout.addWidget(self.translate_untranslated_btn)

        self.link_video_button = TransparentPushButton(FIF.LINK, self.tr("关联视频"), self.command_bar)
        self.link_video_button.clicked.connect(self._link_audition_media)
        self.link_video_button.hide()
        bar_layout.addWidget(self.link_video_button)

        self.output_layout_menu = RoundMenu(parent=self.command_bar)
        for label in ("原文在上", "译文在上", "仅原文", "仅译文"):
            choice = Action(text=self.tr(label))
            choice.triggered.connect(lambda _checked, layout=label: self._set_delivery_layout(layout))
            self.output_layout_menu.addAction(choice)
        self.output_layout_button = TransparentDropDownPushButton(
            self.project_service.delivery_layout, self.command_bar, FIF.LAYOUT
        )
        self.output_layout_button.setToolTip(self.tr("当前导出与合成使用的字幕排布"))
        self.output_layout_button.setMenu(self.output_layout_menu)
        bar_layout.addWidget(self.output_layout_button)

        bulk_menu = RoundMenu(parent=self.command_bar)
        find_action = Action(FIF.SEARCH, self.tr("查找、替换或跳转（Ctrl+F）"))
        find_action.triggered.connect(lambda: self.find_subtitle_shortcut.activated.emit())
        bulk_menu.addAction(find_action)
        self.shadow_report_action = Action(FIF.DOCUMENT, self.tr("查看完整异常报告"), self)
        self.shadow_report_action.triggered.connect(self.open_shadow_verifier_dialog)
        bulk_menu.addAction(self.shadow_report_action)
        sample = Action(FIF.SEARCH, self.tr("漏检抽查（未标记字幕）"), self)
        sample.triggered.connect(lambda: self._set_queue_filter("delivery_sample"))
        bulk_menu.addAction(sample)

        link_media_action = Action(FIF.LINK, self.tr("关联原音视频"), self)
        link_media_action.triggered.connect(self._link_audition_media)
        bulk_menu.addAction(link_media_action)

        bulk_menu.addSeparator()

        ignore_vocals = Action(FIF.MUTE, self.tr("标记重复拟声为免译"), self)
        ignore_vocals.triggered.connect(self.ignore_vocal_loops)
        bulk_menu.addAction(ignore_vocals)

        self.fold_secondary_asr_action = Action(self.tr("暂藏轻声和长跨度提示"), self)
        self.fold_secondary_asr_action.setCheckable(True)
        self.fold_secondary_asr_action.triggered.connect(lambda _checked: self._populate_queue_table())
        bulk_menu.addAction(self.fold_secondary_asr_action)
        self.fold_acoustic_gaps_action = Action(self.tr("仅在漏句候选中显示未复听空档"), self)
        self.fold_acoustic_gaps_action.setCheckable(True)
        self.fold_acoustic_gaps_action.setChecked(True)
        self.fold_acoustic_gaps_action.triggered.connect(lambda _checked: self._populate_queue_table())
        bulk_menu.addAction(self.fold_acoustic_gaps_action)

        bulk_menu.addSeparator()
        self.agent_menu = RoundMenu(self.tr("Agent 复核（可选）"), bulk_menu)
        self.agent_menu.setIcon(FIF.SHARE)
        self.semantic_export_action = Action(FIF.SHARE, self.tr("导出语义疑点与高风险复核包"), self)
        self.semantic_export_action.triggered.connect(lambda: self.export_agent_review_pack(semantic_only=True))
        self.agent_menu.addAction(self.semantic_export_action)
        export_pack = Action(FIF.SHARE, self.tr("导出当前范围复核包"), self)
        export_pack.triggered.connect(self.export_agent_review_pack)
        self.agent_menu.addAction(export_pack)
        self.agent_import_action = Action(FIF.DOWNLOAD, self.tr("导入并应用裁决"), self)
        self.agent_import_action.triggered.connect(lambda: self.import_agent_decisions())
        self.agent_menu.addAction(self.agent_import_action)
        import_review = Action(FIF.FOLDER, self.tr("选择其他裁决文件…"), self)
        import_review.triggered.connect(lambda: self.import_agent_decisions(choose_file=True))
        self.agent_menu.addAction(import_review)
        self.resume_local_action = Action(FIF.MICROPHONE, self.tr("停止等待裁决，改为本地核查"), self)
        self.resume_local_action.triggered.connect(self._resume_local_review)
        self.agent_menu.addAction(self.resume_local_action)
        self.agent_undo_action = Action(FIF.HISTORY, self.tr("撤销上次外部核查修改"), self)
        self.agent_undo_action.setEnabled(False)
        self.agent_undo_action.triggered.connect(self.undo_last_agent_review)
        self.agent_menu.addAction(self.agent_undo_action)
        self.agent_menu.addSeparator()
        run_review = Action(FIF.PLAY, self.tr("运行 CLI 核查（自动应用高置信裁决）"), self)
        run_review.triggered.connect(self.start_agent_cli_review)
        self.agent_menu.addAction(run_review)
        self.semantic_cli_action = Action(FIF.PLAY, self.tr("用已配置的 CLI 复核语义疑点"), self)
        self.semantic_cli_action.triggered.connect(lambda: self.start_agent_cli_review(semantic_only=True))
        self.semantic_cli_action.setEnabled(False)
        self.agent_menu.addAction(self.semantic_cli_action)
        configure_review = Action(FIF.SETTING, self.tr("配置外部核查工具"), self)
        configure_review.triggered.connect(self.open_agent_review_config)
        self.agent_menu.addAction(configure_review)
        bulk_menu.addMenu(self.agent_menu)

        self.glossary_btn = TransparentPushButton(FIF.DICTIONARY, self.tr("术语表"), self.command_bar)
        self.glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.glossary_btn, 12)
        self.glossary_btn.setToolTip(self.tr("打开当前项目的术语表与禁翻表管理页"))
        self.glossary_btn.clicked.connect(self._open_glossary_workbench)
        bar_layout.addWidget(self.glossary_btn)

        self.bulk_review_btn = TransparentDropDownPushButton(self.tr("更多工具"), self.command_bar, FIF.MORE)
        self.bulk_review_btn.setMenu(bulk_menu)
        self.bulk_review_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.bulk_review_btn, 12)
        bar_layout.addWidget(self.bulk_review_btn)

        self.toggle_table_btn = TransparentPushButton(FIF.UP, self.tr("收起全片表"), self.command_bar)
        self.toggle_table_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.toggle_table_btn, 12)
        self.toggle_table_btn.setToolTip(self.tr("收起上方全片字幕表，让核查清单和详情区获得更大空间"))
        self.toggle_table_btn.clicked.connect(self._toggle_subtitle_table_visible)
        bar_layout.addWidget(self.toggle_table_btn)

        self.main_layout.addWidget(self.command_bar)

    def _setup_filter_bar(self) -> None:
        self.filter_bar = QWidget(self)
        row = FlowLayout(self.filter_bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setHorizontalSpacing(6)
        row.setVerticalSpacing(4)

        self.filter_all_btn = SoftToggleButton(
            self.tr("全部"), parent=self.filter_bar, tone="accent", pill=True, show_dot=False, compact=True
        )
        self.filter_high_btn = SoftToggleButton(
            self.tr("高优先必看"), parent=self.filter_bar, tone="danger", pill=True, show_dot=True, compact=True
        )
        self.filter_translation_btn = SoftToggleButton(
            self.tr("译文与校正"), parent=self.filter_bar, tone="warning", pill=True, show_dot=True, compact=True
        )
        self.filter_missing_btn = SoftToggleButton(
            self.tr("漏句候选"), parent=self.filter_bar, tone="success", pill=True, show_dot=True, compact=True
        )
        self.filter_asr_btn = SoftToggleButton(
            self.tr("ASR 异常"), parent=self.filter_bar, tone="info", pill=True, show_dot=True, compact=True
        )
        self.filter_semantic_btn = SoftToggleButton(
            self.tr("语义疑点"), parent=self.filter_bar, tone="warning", pill=True, show_dot=True, compact=True
        )
        self.filter_semantic_btn.hide()
        self._filter_buttons = {
            "all": self.filter_all_btn,
            "high": self.filter_high_btn,
            "translation": self.filter_translation_btn,
            "semantic": self.filter_semantic_btn,
            "missing": self.filter_missing_btn,
            "asr": self.filter_asr_btn,
        }
        for key, btn in self._filter_buttons.items():
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            btn.clicked.connect(lambda checked, k=key: self._set_queue_filter(k))
            row.addWidget(btn)
        self.filter_all_btn.setChecked(True)

        self.high_priority_only_checkbox = CheckBox(self.tr("仅看高优先"), self.filter_bar)
        self.high_priority_only_checkbox.setChecked(False)
        self.high_priority_only_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.high_priority_only_checkbox.setToolTip(
            self.tr("与左侧分类标签叠加生效，例如选中「译文与校正」并勾选此项，即可只看译文与校正的高优先项")
        )
        self.high_priority_only_checkbox.stateChanged.connect(lambda _: self._populate_queue_table())
        row.addWidget(self.high_priority_only_checkbox)

        self.hide_low_risk_checkbox = CheckBox(self.tr("折叠低风险"), self.filter_bar)
        self.hide_low_risk_checkbox.setChecked(True)
        self.hide_low_risk_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.hide_low_risk_checkbox.setToolTip(
            self.tr("默认折叠读音几乎相同的写法差异、轻微对齐提醒和已抑制噪声，聚焦真正需人工判断的条目")
        )
        self.hide_low_risk_checkbox.stateChanged.connect(lambda _: self._populate_queue_table())
        row.addWidget(self.hide_low_risk_checkbox)

        self.hide_dismissed_checkbox = CheckBox(self.tr("隐藏已忽略"), self.filter_bar)
        self.hide_dismissed_checkbox.setChecked(True)
        self.hide_dismissed_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.hide_dismissed_checkbox.stateChanged.connect(lambda _: self._populate_queue_table())
        row.addWidget(self.hide_dismissed_checkbox)

        self.main_layout.addWidget(self.filter_bar)

    def _setup_compact_review_actions(self):
        self.compact_review_bar = QWidget(self)
        row = QHBoxLayout(self.compact_review_bar)
        row.setContentsMargins(0, 0, 0, 0)
        actions = (
            (FIF.VOLUME, self.tr("试听"), self._audition_selected_item),
            (FIF.SYNC, self.tr("重译"), self._retranslate_selected_item_row),
            (FIF.UP, self.tr("上一条"), lambda: self._next_review_item(-1)),
            (FIF.DOWN, self.tr("下一条待审"), lambda: self._next_review_item()),
        )
        for icon, label, callback in actions:
            button = PushButton(icon, label, self.compact_review_bar)
            button.clicked.connect(callback)
            row.addWidget(button)
        row.addStretch(1)
        undo = PushButton(FIF.HISTORY, self.tr("撤销"), self.compact_review_bar)
        undo.clicked.connect(lambda: self.undo_subtitle_shortcut.activated.emit())
        row.addWidget(undo)
        self.compact_review_bar.hide()
        self.main_layout.addWidget(self.compact_review_bar)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "subtitle_table") or not hasattr(self, "compact_review_bar"):
            return
        self.sync_compact_layout()

    def sync_compact_layout(self):
        compact = self.window().height() < 720 or self.width() < 760
        if compact != self._compact_review:
            if compact:
                self._table_visible_before_compact = not self.subtitle_table.isHidden()
            self._compact_review = compact
            self.compact_review_bar.setVisible(compact)
            if hasattr(self, "workflow_guide_bar"):
                self.workflow_guide_bar.setVisible(not compact)
            self.page_header.description_label.setVisible(not compact)
            self.queue_table.setColumnHidden(3, compact)
            self.queue_table.setColumnHidden(0, compact)
            header = self.queue_table.horizontalHeader()
            header.setSectionResizeMode(2, QHeaderView.Stretch if compact else QHeaderView.Interactive)
            if not compact:
                self.queue_table.setColumnWidth(2, 140)
            self.main_layout.setSpacing(6 if compact else 10)
            self._set_subtitle_table_visible(not compact and self._table_visible_before_compact)

    @property
    def _queue_focus_column(self):
        # Qt cannot scroll to the priority cell when compact mode hides it.
        return 1 if self._compact_review else 0

    def _next_review_item(self, step=1):
        if self.is_processing or not self._visible_items:
            return
        row = (self.queue_table.currentRow() + step) % len(self._visible_items)
        self.queue_table.setCurrentCell(row, self._queue_focus_column)
        self.queue_table.scrollToItem(self.queue_table.currentItem())

    def _setup_splitter_workspace(self) -> None:
        self.vertical_splitter = QSplitter(Qt.Vertical, self)
        self.vertical_splitter.setChildrenCollapsible(False)

        # Top pane: shared 4-column subtitle table
        self.subtitle_table = TableView(self.vertical_splitter)
        self.subtitle_table.setModel(self.model)
        self.subtitle_table.setItemDelegate(SubtitleTableDelegate(self.subtitle_table))
        apply_table_polish(self.subtitle_table, radius=RADIUS_MD)
        self.subtitle_table.setWordWrap(True)
        self.subtitle_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.subtitle_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.subtitle_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        time_width = QFontMetrics(mono_font(12)).horizontalAdvance("00:00:00.000") + 42
        self.subtitle_table.setColumnWidth(0, time_width)
        self.subtitle_table.setColumnWidth(1, time_width)
        self.subtitle_table.verticalHeader().setVisible(True)
        self.subtitle_table.verticalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.subtitle_table.verticalHeader().setDefaultSectionSize(44)
        self.subtitle_table.verticalHeader().setMinimumWidth(32)
        self.subtitle_table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.subtitle_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.subtitle_table.customContextMenuRequested.connect(self.show_context_menu)
        self.subtitle_table.installEventFilter(self)
        self.subtitle_table.setMinimumHeight(140)

        self.empty_state = QWidget(self.subtitle_table.viewport())
        self.empty_state.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setAlignment(Qt.AlignVCenter)
        empty_layout.setSpacing(6)
        empty_title = BodyLabel(self.tr("还没有待核查字幕"), self.empty_state)
        empty_title.setAlignment(Qt.AlignCenter)
        empty_hint = CaptionLabel(
            self.tr("完成「字幕翻译」后会自动进入此页，也可直接拖入 SRT / ASS 文件独立审校"),
            self.empty_state,
        )
        empty_hint.setAlignment(Qt.AlignCenter)
        empty_hint.setWordWrap(True)
        empty_layout.addWidget(empty_title)
        empty_layout.addWidget(empty_hint)
        vp_layout = QVBoxLayout(self.subtitle_table.viewport())
        vp_layout.addWidget(self.empty_state)

        self.vertical_splitter.addWidget(self.subtitle_table)

        # Bottom pane: horizontal splitter (left triage queue, right non-Japanese inspector)
        self.bottom_splitter = QSplitter(Qt.Horizontal, self.vertical_splitter)
        self.bottom_splitter.setChildrenCollapsible(False)

        # Left: unified triage queue card (supports Ctrl/Shift multi-select & batch context menu)
        self.queue_card = SurfaceCard(self.bottom_splitter, subtle=True, radius=RADIUS_MD)
        self.queue_card.setMinimumWidth(0)
        queue_layout = QVBoxLayout(self.queue_card)
        queue_layout.setContentsMargins(10, 8, 10, 8)
        queue_layout.setSpacing(6)

        q_header = QHBoxLayout()
        q_header.setContentsMargins(0, 0, 0, 0)
        q_header.setSpacing(6)
        self.queue_summary_label = CaptionLabel(self.tr("待核查清单"), self.queue_card)
        self.queue_summary_label.setWordWrap(True)
        q_header.addWidget(self.queue_summary_label, 1)

        self.select_high_queue_btn = TransparentPushButton(self.tr("选高优先"), self.queue_card)
        self.select_high_queue_btn.setFixedHeight(24)
        setFont(self.select_high_queue_btn, 11)
        self.select_high_queue_btn.setToolTip(self.tr("一键选中当前筛选清单中的所有高优先项，便于直接批量重听或批量处理"))
        self.select_high_queue_btn.clicked.connect(self._select_high_priority_queue_items)
        self.select_high_queue_btn.hide()
        q_header.addWidget(self.select_high_queue_btn)

        self.select_all_queue_btn = TransparentPushButton(self.tr("全选"), self.queue_card)
        self.select_all_queue_btn.setFixedHeight(24)
        setFont(self.select_all_queue_btn, 11)
        self.select_all_queue_btn.setToolTip(self.tr("全选当前筛选出的核查项以批量处理（也支持 Ctrl / Shift 多选）"))
        self.select_all_queue_btn.clicked.connect(self._toggle_select_all_queue)
        self.select_all_queue_btn.hide()
        q_header.addWidget(self.select_all_queue_btn)
        queue_layout.addLayout(q_header)

        self.queue_table = TableWidget(self.queue_card)
        self.queue_table.setColumnCount(4)
        self.queue_table.setRowCount(0)
        self.queue_table.setHorizontalHeaderLabels([
            self.tr("级别"),
            self.tr("时间"),
            self.tr("核查项"),
            self.tr("中文 / 校正摘要"),
        ])
        self.queue_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.setWordWrap(True)
        self.queue_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.queue_table.customContextMenuRequested.connect(self.show_queue_context_menu)
        self.queue_table.installEventFilter(self)
        self.queue_table.verticalHeader().hide()
        self.queue_table.verticalHeader().setDefaultSectionSize(44)
        qhdr = self.queue_table.horizontalHeader()
        qhdr.setSectionResizeMode(0, QHeaderView.Fixed)
        qhdr.setSectionResizeMode(1, QHeaderView.Fixed)
        qhdr.setSectionResizeMode(2, QHeaderView.Interactive)
        qhdr.setSectionResizeMode(3, QHeaderView.Stretch)
        self.queue_table.setColumnWidth(0, 86)
        self.queue_table.setColumnWidth(1, 98)
        self.queue_table.setColumnWidth(2, 140)
        apply_table_polish(self.queue_table, radius=RADIUS_MD)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)
        self.queue_table.currentCellChanged.connect(self._on_queue_current_cell_changed)
        queue_layout.addWidget(self.queue_table, 1)
        self.bottom_splitter.addWidget(self.queue_card)

        # Right: Non-Japanese-friendly context & comparison inspector (smooth vertical scroll prevents clipping)
        self.inspector_card = SurfaceCard(self.bottom_splitter, subtle=True, radius=RADIUS_MD)
        self.inspector_card.setMinimumWidth(0)
        self.inspector_card.setToolTip(
            self.tr("异常检测与中文对比仅作只读参考，不会自动改写正式字幕；模型一致不等于正确。")
        )
        card_outer = QVBoxLayout(self.inspector_card)
        card_outer.setContentsMargins(0, 0, 0, 0)
        card_outer.setSpacing(0)

        self.inspector_scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self.inspector_card)
        self.inspector_scroll.setWidgetResizable(True)
        self.inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.inspector_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self.inspector_content = QWidget(self.inspector_scroll)
        root_ins_layout = QVBoxLayout(self.inspector_content)
        root_ins_layout.setContentsMargins(12, 8, 12, 8)
        root_ins_layout.setSpacing(6)

        # Multi-select batch action panel (shown when >= 2 queue items are selected)
        self.batch_selection_panel = QFrame(self.inspector_content)
        self.batch_selection_panel.setObjectName("ReviewBatchSelectionPanel")
        self.batch_selection_panel.setAttribute(Qt.WA_StyledBackground, True)
        batch_layout = QVBoxLayout(self.batch_selection_panel)
        batch_layout.setContentsMargins(12, 10, 12, 10)
        batch_layout.setSpacing(8)

        self.batch_title_label = BodyLabel(self.tr("已选中多项核查记录"), self.batch_selection_panel)
        setFont(self.batch_title_label, 14, QFont.DemiBold)
        self.batch_title_label.setWordWrap(True)
        batch_layout.addWidget(self.batch_title_label)

        self.batch_summary_label = CaptionLabel("", self.batch_selection_panel)
        self.batch_summary_label.setWordWrap(True)
        batch_layout.addWidget(self.batch_summary_label)

        self.batch_actions_widget = QWidget(self.batch_selection_panel)
        batch_btn_layout = FlowLayout(self.batch_actions_widget)
        batch_btn_layout.setContentsMargins(0, 2, 0, 2)
        batch_btn_layout.setHorizontalSpacing(6)
        batch_btn_layout.setVerticalSpacing(6)

        self.batch_adopt_btn = PushButton(FIF.ACCEPT, self.tr("批量采用校正"), self.batch_actions_widget)
        self.batch_reject_btn = TransparentPushButton(FIF.CANCEL, self.tr("批量拒绝校正"), self.batch_actions_widget)
        self.batch_clear_note_btn = PushButton(FIF.CHECKBOX, self.tr("批量标记已复核"), self.batch_actions_widget)
        self.batch_retranslate_btn = PushButton(FIF.SYNC, self.tr("批量重译"), self.batch_actions_widget)
        self.batch_relisten_queue_btn = PushButton(FIF.MICROPHONE, self.tr("批量重听"), self.batch_actions_widget)
        self.batch_ignore_btn = TransparentPushButton(FIF.MUTE, self.tr("批量标为免译"), self.batch_actions_widget)
        self.batch_dismiss_btn = TransparentPushButton(FIF.CLOSE, self.tr("批量忽略"), self.batch_actions_widget)
        self.batch_delete_btn = TransparentPushButton(FIF.DELETE, self.tr("批量删除行"), self.batch_actions_widget)
        self.batch_clear_sel_btn = TransparentPushButton(self.tr("取消多选"), self.batch_actions_widget)

        for btn in (
            self.batch_adopt_btn,
            self.batch_reject_btn,
            self.batch_clear_note_btn,
            self.batch_retranslate_btn,
            self.batch_relisten_queue_btn,
            self.batch_ignore_btn,
            self.batch_dismiss_btn,
            self.batch_delete_btn,
            self.batch_clear_sel_btn,
        ):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            setFont(btn, 12)
            batch_btn_layout.addWidget(btn)

        self.batch_adopt_btn.clicked.connect(self.adopt_selected_queue_corrections)
        self.batch_reject_btn.clicked.connect(self.reject_selected_queue_corrections)
        self.batch_clear_note_btn.clicked.connect(self.clear_selected_queue_notes)
        self.batch_retranslate_btn.clicked.connect(self.retranslate_selected_queue_items)
        self.batch_relisten_queue_btn.clicked.connect(self.retranscribe_selected_queue_items)
        self.batch_ignore_btn.clicked.connect(self.ignore_selected_queue_items)
        self.batch_dismiss_btn.clicked.connect(self.dismiss_selected_queue_items)
        self.batch_delete_btn.clicked.connect(self.delete_selected_queue_items)
        self.batch_clear_sel_btn.clicked.connect(self._clear_queue_multi_selection)

        batch_layout.addWidget(self.batch_actions_widget)
        batch_layout.addWidget(HorizontalSeparator(self.batch_selection_panel))

        self.batch_preview_label = CaptionLabel("", self.batch_selection_panel)
        self.batch_preview_label.setWordWrap(True)
        self.batch_preview_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        batch_layout.addWidget(self.batch_preview_label)

        self.batch_selection_panel.hide()
        root_ins_layout.addWidget(self.batch_selection_panel)

        # Single-item detail panel
        self.single_inspector_widget = QWidget(self.inspector_content)
        self.single_inspector_widget.setAutoFillBackground(False)
        ins_layout = QVBoxLayout(self.single_inspector_widget)
        ins_layout.setContentsMargins(0, 0, 0, 0)
        ins_layout.setSpacing(5)

        self.detail_title_label = BodyLabel(self.tr("选择左侧核查项查看前后中文语境与建议"), self.single_inspector_widget)
        setFont(self.detail_title_label, 13, QFont.DemiBold)
        self.detail_title_label.setWordWrap(True)
        ins_layout.addWidget(self.detail_title_label)

        self.detail_reason_label = CaptionLabel("", self.single_inspector_widget)
        self.detail_reason_label.setTextFormat(Qt.PlainText)
        self.detail_reason_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.detail_reason_label.setWordWrap(True)
        ins_layout.addWidget(self.detail_reason_label)

        ins_layout.addWidget(HorizontalSeparator(self.single_inspector_widget))

        self.context_prev_label = CaptionLabel(self.tr("前一句：—"), self.single_inspector_widget)
        self.context_prev_label.setWordWrap(True)
        self.context_curr_label = BodyLabel(self.tr("当前行：—"), self.single_inspector_widget)
        self.context_curr_label.setWordWrap(True)
        setFont(self.context_curr_label, 12)
        self.context_next_label = CaptionLabel(self.tr("后一句：—"), self.single_inspector_widget)
        self.context_next_label.setWordWrap(True)
        ins_layout.addWidget(self.context_prev_label)
        ins_layout.addWidget(self.context_curr_label)
        ins_layout.addWidget(self.context_next_label)

        # Inline editable gap text bar (only shown when inspecting a gap item)
        self.gap_editor_row = QWidget(self.single_inspector_widget)
        gap_ed_layout = QHBoxLayout(self.gap_editor_row)
        gap_ed_layout.setContentsMargins(0, 2, 0, 2)
        gap_ed_layout.setSpacing(6)
        self.gap_text_edit = LineEdit(self.gap_editor_row)
        self.gap_text_edit.setPlaceholderText(self.tr("可编辑待补漏原文，或点右侧采用 Whisper / Qwen 候选"))
        self.gap_text_edit.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        gap_ed_layout.addWidget(self.gap_text_edit, 1)
        self.gap_adopt_whisper_btn = TransparentPushButton(self.tr("用 Whisper"), self.gap_editor_row)
        self.gap_adopt_whisper_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.gap_adopt_whisper_btn, 11)
        self.gap_adopt_whisper_btn.clicked.connect(lambda: self._fill_gap_candidate("whisper"))
        gap_ed_layout.addWidget(self.gap_adopt_whisper_btn)
        self.gap_adopt_qwen_btn = TransparentPushButton(self.tr("用 Qwen"), self.gap_editor_row)
        self.gap_adopt_qwen_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.gap_adopt_qwen_btn, 11)
        self.gap_adopt_qwen_btn.clicked.connect(lambda: self._fill_gap_candidate("qwen"))
        gap_ed_layout.addWidget(self.gap_adopt_qwen_btn)
        self.gap_editor_row.hide()
        ins_layout.addWidget(self.gap_editor_row)

        # Chinese context comparison advisory panel (read-only)
        self.compare_box = QFrame(self.single_inspector_widget)
        self.compare_box.setObjectName("ReviewCompareBox")
        self.compare_box.setAttribute(Qt.WA_StyledBackground, True)
        cmp_layout = QVBoxLayout(self.compare_box)
        cmp_layout.setContentsMargins(10, 6, 10, 6)
        cmp_layout.setSpacing(4)
        self.compare_result_label = CaptionLabel(
            self.tr("点下方「中文对比」可结合前后中文语境查看两版差异，或点「千问快听」复核识别。"),
            self.compare_box,
        )
        self.compare_result_label.setWordWrap(True)
        self.compare_result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cmp_layout.addWidget(self.compare_result_label)
        ins_layout.addWidget(self.compare_box)

        # Inline multi-pass local re-listen results panel (hidden until run for current row)
        self.multipass_panel = QFrame(self.single_inspector_widget)
        self.multipass_panel.setObjectName("ReviewMultiPassPanel")
        self.multipass_panel.setAttribute(Qt.WA_StyledBackground, True)
        self.multipass_layout = QVBoxLayout(self.multipass_panel)
        self.multipass_layout.setContentsMargins(10, 8, 10, 8)
        self.multipass_layout.setSpacing(6)
        self.multipass_panel.hide()
        ins_layout.addWidget(self.multipass_panel)

        # Context audio options
        audio_opt_row = QHBoxLayout()
        audio_opt_row.setContentsMargins(0, 0, 0, 0)
        audio_opt_row.setSpacing(12)
        self.context_preview_checkbox = CheckBox(self.tr("试听含前后 1.5s 语境"), self.single_inspector_widget)
        self.context_preview_checkbox.setChecked(True)
        self.boost_audio_checkbox = CheckBox(self.tr("轻声增强"), self.single_inspector_widget)
        self.boost_audio_checkbox.setChecked(False)
        audio_opt_row.addWidget(self.context_preview_checkbox)
        audio_opt_row.addWidget(self.boost_audio_checkbox)
        self.original_audio_checkbox = CheckBox(self.tr("试听原声轨"), self.single_inspector_widget)
        self.original_audio_checkbox.setToolTip(self.tr("项目有分离人声时，勾选可改听原声"))
        self.original_audio_checkbox.setVisible(False)
        self.original_audio_checkbox.toggled.connect(self.audition_controller.set_use_original_audio)
        audio_opt_row.addWidget(self.original_audio_checkbox)
        audio_opt_row.addStretch(1)
        ins_layout.addLayout(audio_opt_row)

        # Primary contextual actions + compact "更多" overflow menu for secondary row actions
        self.detail_actions_widget = QWidget(self.single_inspector_widget)
        act_layout = FlowLayout(self.detail_actions_widget)
        act_layout.setContentsMargins(0, 2, 0, 0)
        act_layout.setHorizontalSpacing(6)
        act_layout.setVerticalSpacing(4)

        self.detail_audition_btn = PushButton(FIF.VOLUME, self.tr("试听此段"), self.detail_actions_widget)
        self.detail_adopt_btn = PushButton(FIF.ACCEPT, self.tr("采用校正"), self.detail_actions_widget)
        self.detail_reject_btn = TransparentPushButton(FIF.CANCEL, self.tr("拒绝校正"), self.detail_actions_widget)
        self.detail_clear_note_btn = PushButton(FIF.CHECKBOX, self.tr("标记已复核"), self.detail_actions_widget)
        self.gap_add_translate_btn = PushButton(FIF.SYNC, self.tr("加入并补翻"), self.detail_actions_widget)
        self.gap_add_only_btn = TransparentPushButton(FIF.ADD, self.tr("仅加入原文"), self.detail_actions_widget)
        self.detail_multipass_btn = PushButton(FIF.MICROPHONE, self.tr("千问快听"), self.detail_actions_widget)
        self.detail_multipass_btn.setToolTip(
            self.tr("使用常驻 Qwen3-ASR 单模快速重听本行（不重跑 Whisper）；如需加跑 Whisper 扩窗请在「更多」中点深度补听")
        )
        self.detail_split_cue_btn = PushButton(FIF.CUT, self.tr("智能拆句"), self.detail_actions_widget)
        self.detail_split_cue_btn.setToolTip(
            self.tr("按停顿自动将超长段/多轮对白拆分为多条精准时间轴字幕并调用本地千问识别（支持 Ctrl+Z 一键撤销）")
        )
        self.detail_split_cue_btn.hide()
        self.compare_chinese_btn = PushButton(FIF.LANGUAGE, self.tr("中文对比"), self.detail_actions_widget)
        self.detail_retranslate_btn = PushButton(FIF.SYNC, self.tr("重译"), self.detail_actions_widget)
        self.detail_dismiss_btn = TransparentPushButton(FIF.CLOSE, self.tr("忽略"), self.detail_actions_widget)

        self.detail_more_btn = TransparentDropDownPushButton(self.tr("更多"), self.detail_actions_widget, FIF.MORE)
        self._detail_more_menu = RoundMenu(parent=self.detail_actions_widget)
        self.detail_more_btn.setMenu(self._detail_more_menu)

        for btn in (
            self.detail_audition_btn,
            self.gap_add_translate_btn,
            self.gap_add_only_btn,
            self.detail_adopt_btn,
            self.detail_reject_btn,
            self.detail_clear_note_btn,
            self.detail_multipass_btn,
            self.detail_split_cue_btn,
            self.compare_chinese_btn,
            self.detail_retranslate_btn,
            self.detail_dismiss_btn,
            self.detail_more_btn,
        ):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            setFont(btn, 12)
            act_layout.addWidget(btn)

        self.detail_audition_btn.clicked.connect(self._audition_selected_item)
        self.detail_multipass_btn.clicked.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=False))
        self.detail_split_cue_btn.clicked.connect(self.start_auto_split_selected_cue)
        self.compare_chinese_btn.clicked.connect(self.compare_selected_item_in_chinese)
        self.gap_add_translate_btn.clicked.connect(lambda: self._accept_selected_gap(translate_after=True))
        self.gap_add_only_btn.clicked.connect(lambda: self._accept_selected_gap(translate_after=False))
        self.detail_adopt_btn.clicked.connect(self._adopt_selected_item_correction)
        self.detail_reject_btn.clicked.connect(self._reject_selected_item_correction)
        self.detail_clear_note_btn.clicked.connect(self._clear_selected_item_note)
        self.detail_retranslate_btn.clicked.connect(self._retranslate_selected_item_row)
        self.detail_dismiss_btn.clicked.connect(self._dismiss_selected_item)

        ins_layout.addWidget(self.detail_actions_widget)
        root_ins_layout.addWidget(self.single_inspector_widget)
        root_ins_layout.addStretch(1)

        self.inspector_scroll.setWidget(self.inspector_content)
        # setWidget enables background fill on the content. Let the themed card show through.
        self.inspector_content.setAutoFillBackground(False)
        self.inspector_scroll.viewport().setAutoFillBackground(False)
        card_outer.addWidget(self.inspector_scroll)

        self.bottom_splitter.addWidget(self.inspector_card)
        self.bottom_splitter.setStretchFactor(0, 45)
        self.bottom_splitter.setStretchFactor(1, 55)
        self.bottom_splitter.setMinimumHeight(200)

        self.vertical_splitter.addWidget(self.bottom_splitter)
        self.vertical_splitter.setStretchFactor(0, 35)
        self.vertical_splitter.setStretchFactor(1, 65)
        self.vertical_splitter.setSizes([185, 365])

        self.main_layout.addWidget(self.vertical_splitter, 1)

    def _setup_bottom_bar(self) -> None:
        self.task_progress = TaskProgressWidget(self)
        self.bottom_layout = self.task_progress.layout()
        self.progress_bar = self.task_progress.progress_bar
        self.status_label = self.task_progress.status_label

        # 常驻报错 / 试听状态显示区（原快捷键提示位，可鼠标选中复制）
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

        self.cancel_button = PushButton(self.tr("取消"), self, icon=FIF.CANCEL)
        self.cancel_button.setFixedHeight(CONTROL_HEIGHT)
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self.cancel_active_operation)
        self.bottom_layout.addWidget(self.cancel_button)

        self.main_layout.addWidget(self.task_progress)

    def _style_bottom_message_label(self) -> None:
        if self._last_bottom_error:
            danger = rgba_css(DesignTokens.semantic("danger")["text"])
            self.bottom_error_label.setStyleSheet(
                f"color: {danger}; font-size: 12px; font-weight: 500;"
            )
        else:
            muted = rgba_css(DesignTokens.text_muted())
            self.bottom_error_label.setStyleSheet(f"color: {muted}; font-size: 11px;")

    def _set_persistent_error(self, title: str, message: str) -> None:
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

    def _clear_persistent_error(self) -> None:
        self._last_bottom_error = ""
        self.bottom_error_label.setText("")
        self.bottom_error_label.setToolTip("")
        self.copy_error_btn.hide()
        self._style_bottom_message_label()

    def _copy_last_bottom_error(self) -> None:
        if not self._last_bottom_error:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self._last_bottom_error)
        InfoBar.success(self.tr("已复制报错信息"), self.tr("可直接粘贴发给排查助手"), duration=2000, parent=self)

    def _apply_theme_style(self) -> None:
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        primary = rgba_css(DesignTokens.text_primary())
        info_pal = DesignTokens.semantic("info")
        accent_pal = DesignTokens.semantic("accent")
        card_bg = rgba_css(DesignTokens.surface_card())
        divider = rgba_css(DesignTokens.divider())
        self.vertical_splitter.setStyleSheet(
            f"QSplitter::handle {{ background-color: {divider}; }}"
        )
        self._style_bottom_message_label()
        self._refresh_save_state_label()
        if hasattr(self, "guide_step1_label"):
            self.guide_step1_label.setStyleSheet(f"color: {secondary}; font-size: 11px;")
            self.guide_step2_label.setStyleSheet(f"color: {primary}; font-size: 11px; font-weight: 500;")
            self.guide_arrow_1.setStyleSheet(f"color: {muted}; font-size: 11px;")
            self.guide_arrow_2.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.queue_summary_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.detail_reason_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.context_prev_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.context_curr_label.setStyleSheet(f"color: {primary}; font-size: 12px;")
        self.context_next_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.batch_selection_panel.setStyleSheet(
            f"#ReviewBatchSelectionPanel {{"
            f"  background-color: {rgba_css(accent_pal['bg'])};"
            f"  border: 1px solid {rgba_css(accent_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.batch_title_label.setStyleSheet(f"color: {primary};")
        self.batch_summary_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.batch_preview_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.compare_box.setStyleSheet(
            f"#ReviewCompareBox {{"
            f"  background-color: {rgba_css(info_pal['bg'])};"
            f"  border: 1px solid {rgba_css(info_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.compare_result_label.setStyleSheet(f"color: {primary}; font-size: 12px;")
        self.multipass_panel.setStyleSheet(
            f"#ReviewMultiPassPanel {{"
            f"  background-color: {rgba_css(accent_pal['bg'])};"
            f"  border: 1px solid {rgba_css(accent_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
            f"QFrame#ReviewMultiPassCard {{"
            f"  background-color: {card_bg};"
            f"  border: 1px solid {divider};"
            f"  border-radius: 6px;"
            f"}}"
            f"QLabel#ReviewMultiPassHeader {{ color: {primary}; font-size: 12px; font-weight: 600; }}"
            f"QLabel#ReviewMultiPassGloss {{ color: {primary}; font-size: 12px; }}"
            f"QLabel#ReviewMultiPassMuted {{ color: {muted}; font-size: 11px; }}"
        )
        for r, item in enumerate(self._visible_items):
            cell = self.queue_table.item(r, 0)
            if cell is not None:
                self._apply_priority_colors(cell, item.priority)
        self.subtitle_table.viewport().update()

    def _setup_signals(self) -> None:
        self.model.layoutChanged.connect(self._on_model_changed)
        self.model.modelReset.connect(self._on_model_changed)
        self.model.dataChanged.connect(self._on_model_data_changed)
        sel_model = self.subtitle_table.selectionModel()
        if sel_model is not None:
            sel_model.currentRowChanged.connect(self._on_subtitle_row_changed)
        self.subtitle_table.clicked.connect(lambda idx: self._on_subtitle_row_changed(idx))
        self.workspace.project_about_to_change.connect(self._commit_subtitle_editor)
        self.workspace.project_loaded.connect(self._on_workspace_project_loaded)
        self.workspace.project_context_loaded.connect(self._sync_original_audio_checkbox)
        self.workspace.shadow_report_changed.connect(self._refresh_queue)
        self.workspace.gap_scan_changed.connect(self._on_gap_review_changed)
        self.workspace.review_state_changed.connect(self._refresh_queue)
        self.workspace.relisten_cache_changed.connect(self._reload_persisted_relisten_cache)
        self.workspace.gap_scan_changed.connect(self._invalidate_agent_undo)
        self.workspace.review_state_changed.connect(self._invalidate_agent_undo)
        self.workspace.shadow_report_changed.connect(self._invalidate_agent_undo)
        self.workspace.processing_changed.connect(self._sync_processing_controls)
        self.workspace.dirty_changed.connect(lambda _: self._refresh_confirm_action_text())
        self.workspace.dirty_changed.connect(lambda _: self._refresh_save_state_label())
        self.workspace.dirty_changed.connect(self._sync_agent_undo_controls)

        cfg.soft_subtitle.valueChanged.connect(self._refresh_confirm_action_text)
        cfg.need_video.valueChanged.connect(self._refresh_confirm_action_text)
        cfg.auto_save_on_exit.valueChanged.connect(self._refresh_save_state_label)
        cfg.subtitle_layout.valueChanged.connect(self._refresh_delivery_layout_button)
        self.workspace.batch_layout_changed.connect(self._refresh_delivery_layout_button)
        bind_subtitle_edit_shortcuts(self)

        self.audition_controller.state_changed.connect(self._on_audition_state_changed)
        self.audition_controller.playback_error.connect(self._on_audition_error)
        self.audition_controller.missing_audio.connect(self._show_missing_audio)
        self.audition_controller.use_original_audio_changed.connect(self._sync_original_audio_checkbox)

        self._audition_shortcut = QShortcut(QKeySequence("Alt+P"), self)
        self._audition_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._audition_shortcut.activated.connect(self._on_shortcut_audition)

        self._stop_audition_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._stop_audition_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._stop_audition_shortcut.activated.connect(self.stop_audition)
        self._stop_audition_shortcut.setEnabled(False)

        for key, callback in (("Alt+Up", lambda: self._next_review_item(-1)),
                              ("Alt+Down", self._next_review_item),
                              ("Alt+Return", self._adopt_selected_item_correction)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
        self.queue_table.setToolTip(self.tr("Alt+↑/↓ 上一条或下一条 · 空格试听 · Alt+回车采纳校正 · Ctrl+R 重译"))
        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self._save_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self._on_shortcut_save)

    # ------------------------------------------------------------------ Lifecycle & sync

    def set_tab_active(self, active: bool) -> None:
        self._tab_active = bool(active)

    def _is_tab_sleeping(self) -> bool:
        if self._tab_active:
            return False
        host = self.parentWidget()
        return bool(host is not None and host.isVisible())

    def _sync_original_audio_checkbox(self, *_args) -> None:
        has_dialogue = self.audition_controller.has_dialogue_track()
        self.original_audio_checkbox.setVisible(has_dialogue)
        checked = self.audition_controller.use_original_audio if has_dialogue else False
        if self.original_audio_checkbox.isChecked() != checked:
            prev = self.original_audio_checkbox.blockSignals(True)
            self.original_audio_checkbox.setChecked(checked)
            self.original_audio_checkbox.blockSignals(prev)

    def on_activated(self) -> None:
        """Refresh the shared project on entry to subtitle review."""
        self._tab_active = True
        self.update_empty_state()
        self._refresh_save_state_label()
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        sub_path = self.workspace.subtitle_path
        self._reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()
        if sub_path:
            self._shadow_jobs.request()

    def _on_workspace_project_loaded(self, path: str) -> None:
        if self._queue_filter in DELIVERY_FILTERS:
            self._queue_filter = "all"
            self.filter_all_btn.setChecked(True)
        self._draft_time = ""
        self._visible_items = []
        self._selected_item = None
        self._queue_render_keys = []
        self.queue_table.clearSelection()
        self._notify_shadow = False
        self._clear_persistent_error()
        self._stop_comparison()
        self._compare_cache.clear()
        self._persisted_compare_cache = {}
        self._multipass_cache.clear()
        self._persisted_relisten_cache = {}
        self._auto_gap_cache.clear()
        self.semantic_scan_btn.setToolTip(self._scan_tooltip)
        self._multipass_target = None
        self._multipass_audio_signature = None
        self.audition_controller.set_use_original_audio(False)
        self.stop_audition()
        self.update_empty_state()
        self._refresh_save_state_label()
        self._sync_agent_undo_controls()
        if self._is_tab_sleeping():
            self._queue_refresh_pending = True
            return
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        self._reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()

    def _on_model_changed(self, *_) -> None:
        self._invalidate_agent_undo()
        self.update_empty_state()
        self.stop_audition()
        self._refresh_queue()

    def _on_model_data_changed(self, top_left, bottom_right, roles) -> None:
        is_data_edit = (not roles) or (Qt.EditRole in roles)
        if is_data_edit:
            self._invalidate_agent_undo()
        timing_changed = top_left.column() == 0 and bottom_right.column() == 1
        if timing_changed and top_left.row() <= self._audition_row <= bottom_right.row():
            self.stop_audition()
        if self.is_processing:
            self._queue_refresh_pending = True
            return
        if is_data_edit:
            self.workspace.dirty = True
        self._refresh_queue()

    def update_empty_state(self) -> None:
        self.empty_state.setVisible(self.model.rowCount() == 0)

    def _delivery_media(self):
        if self.workspace.pending_synthesis:
            return self.workspace.pending_synthesis[0]
        return (getattr(self.workspace.task, "video_path", None)
                or self.workspace.audition_media_path
                or (self._resolve_audition_media() if self.workspace.subtitle_path else None))

    def _is_subtitle_only_delivery(self, media_path=None) -> bool:
        media_path = media_path or self._delivery_media()
        return cfg.soft_subtitle.value or not media_path or is_audio_only_media(media_path)

    @pyqtSlot()
    @pyqtSlot(object)
    def _refresh_delivery_layout_button(self, *_):
        self.output_layout_button.setText(self.project_service.delivery_layout)

    def _set_delivery_layout(self, layout):
        if self.workspace.batch_review_file_path:
            self.workspace.batch_review_layout = layout
            self.workspace.batch_layout_changed.emit()
        else:
            cfg.set(cfg.subtitle_layout, layout)
            signalBus.subtitle_layout_changed.emit(layout)
        sub_config = getattr(self.workspace.task, "subtitle_config", None)
        if sub_config is not None:
            sub_config.subtitle_layout = layout

    def review_position(self) -> dict:
        row = self.subtitle_table.currentIndex().row()
        return {
            "row": row, "segment": self.workspace.segment_id_for_key(str(row + 1)) if row >= 0 else "",
            "item": self._selected_item.item_id if self._selected_item else "",
            "filter": self._queue_filter, "high_only": self.high_priority_only_checkbox.isChecked(),
            "hide_low": self.hide_low_risk_checkbox.isChecked(),
            "hide_dismissed": self.hide_dismissed_checkbox.isChecked(),
            "layout": None if self.workspace.batch_review_file_path else self.project_service.delivery_layout,
        }

    def restore_review_position(self, saved: dict) -> None:
        if not saved:
            return
        layout = saved.get("layout")
        if layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
            self._set_delivery_layout(layout)
        filters_changed = False
        for control, field in ((self.high_priority_only_checkbox, "high_only"),
                               (self.hide_low_risk_checkbox, "hide_low"),
                               (self.hide_dismissed_checkbox, "hide_dismissed")):
            if type(saved.get(field)) is bool and control.isChecked() != saved[field]:
                with QSignalBlocker(control):
                    control.setChecked(saved[field])
                filters_changed = True
        mode = str(saved.get("filter") or "all")
        if filters_changed or mode != self._queue_filter:
            self._set_queue_filter(mode)
        selected = next((i for i, item in enumerate(self._visible_items) if item.item_id == saved.get("item")), -1)
        if selected >= 0:
            self.queue_table.setCurrentCell(selected, self._queue_focus_column)
            self.queue_table.scrollToItem(self.queue_table.currentItem())
            return
        row = self.workspace.row_index_for_segment(str(saved.get("segment") or ""))
        if row < 0 and type(saved.get("row")) is int:
            row = saved["row"]
        if 0 <= row < self.model.rowCount():
            index = self.model.index(row, 2)
            self.subtitle_table.setCurrentIndex(index)
            self.subtitle_table.scrollTo(index)

    def _refresh_confirm_action_text(self, *_) -> None:
        media_path = self._delivery_media()
        self.link_video_button.setVisible(bool(self.workspace.subtitle_path and not media_path))
        self.confirm_synthesis_btn.setToolTip(self.tr("确认后冻结已有译文。Ctrl+S 可保存当前编辑，不执行定稿。"))
        if self.workspace.batch_review_file_path:
            self.confirm_synthesis_btn.setText(self.tr("保存并继续此批量任务"))
            return
        if not media_path:
            text = self.tr("确认并定稿") if any((row.get("translated_subtitle") or "").strip()
                and row.get("review_status") != "ignored" for row in self.model._data.values()) else self.tr("保存字幕")
        elif self._is_subtitle_only_delivery(media_path):
            text = self.tr("确认字幕并完成")
        elif cfg.need_video.value:
            text = self.tr("确认并合成视频")
        else:
            text = self.tr("保存并前往合成")
        self.confirm_synthesis_btn.setText(text)

    def note_draft_saved(self):
        self._draft_time = QTime.currentTime().toString("HH:mm:ss")
        self._refresh_save_state_label()

    def _refresh_save_state_label(self, *_) -> None:
        if not hasattr(self, "save_state_label"):
            return
        if not self.workspace.subtitle_path and self.model.rowCount() == 0:
            self.save_state_label.setText("")
            self.save_state_label.hide()
            return
        self.save_state_label.show()
        if not self.workspace.has_unsaved_changes:
            self._draft_time = ""
        work = self.project_service.resolve_save_target()
        target = self.project_service.resolve_save_target(publish=True) if not self.workspace.batch_review_file_path else None
        details = [self.tr("当前保存路径　") + str(work or "—")]
        if target and target != work:
            details.append(self.tr("定稿路径　") + str(target))
        if self._draft_time:
            details.append(self.tr("上次自动草稿　") + self._draft_time)
        self.save_state_label.setToolTip("\n".join(details))
        self.save_button.setToolTip("\n".join(details))
        if self.workspace.has_unsaved_changes:
            if self._draft_time:
                self.save_state_label.setText(self.tr("上次草稿 ") + self._draft_time)
                color = rgba_css(DesignTokens.text_muted())
            elif cfg.auto_save_on_exit.value:
                self.save_state_label.setText(self.tr("有修改 · 退出自动保存"))
                color = rgba_css(DesignTokens.text_muted())
            else:
                self.save_state_label.setText(self.tr("有未保存修改"))
                color = rgba_css(DesignTokens.semantic("warning")["text"])
        else:
            label = {"draft": "审校草稿", "published": "已发布"}.get(self.workspace.output_status, "已保存")
            self.save_state_label.setText(self.tr(label))
            color = rgba_css(DesignTokens.text_muted())
        self.save_state_label.setStyleSheet(f"color: {color}; font-size: 11px; padding-right: 4px;")

    def _toggle_subtitle_table_visible(self) -> None:
        self._set_subtitle_table_visible(self.subtitle_table.isHidden())
        if self._compact_review:
            self._table_visible_before_compact = not self.subtitle_table.isHidden()

    def _set_subtitle_table_visible(self, show):
        self.subtitle_table.setVisible(show)
        self.toggle_table_btn.setText(self.tr("收起全片表") if show else self.tr("展开全片表"))
        self.toggle_table_btn.setIcon(FIF.UP if show else FIF.DOWN)

    def _sync_processing_controls(self, *_) -> None:
        busy = self.is_processing
        for widget in (
            self.confirm_synthesis_btn,
            self.save_button,
            self.workflow_guide_bar,
            self.command_bar,
            self.batch_selection_panel,
            self.detail_actions_widget,
            self.compact_review_bar,
            self.multipass_panel,
        ):
            widget.setEnabled(not busy)
        self.subtitle_table.setEditTriggers(
            QAbstractItemView.NoEditTriggers
            if busy
            else (QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        )
        owns_operation = self.workspace.is_processing_for(self)
        self.cancel_button.setVisible(owns_operation)
        self.shortcut_hint_label.setVisible((not owns_operation) or bool(self._last_bottom_error))
        self.copy_error_btn.setVisible((not owns_operation) and bool(self._last_bottom_error))
        if not busy and self._queue_refresh_pending:
            self._refresh_queue()

    def _start_local_worker(self, worker) -> None:
        self._clear_persistent_error()
        self._local_worker = worker
        self._operation_generation = self.workspace.project_generation
        self.workspace.set_processing(self, True)
        try:
            worker.start()
        except Exception:
            self._local_worker = None
            self.workspace.set_processing(self, False)
            raise

    def _is_current_operation(self) -> bool:
        return (
            self._local_worker is not None
            and self.sender() is self._local_worker
            and self.workspace.is_processing_for(self)
        )

    def _finish_local_worker(self) -> bool:
        if not self._is_current_operation():
            return False
        cancelled = self._local_worker.cancel_token.event.is_set()
        same_project = self._operation_generation == self.workspace.project_generation
        self._local_worker = None
        self.workspace.set_processing(self, False)
        self.cancel_button.setEnabled(True)
        if cancelled:
            self.task_progress.cancel(self.tr("已取消操作"))
        return not cancelled and same_project

    # ------------------------------------------------------------------ Queue & Inspector

    def _set_queue_filter(self, mode: str) -> None:
        self._queue_filter = mode if mode in self._filter_buttons or mode in DELIVERY_FILTERS else "all"
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == self._queue_filter)
        if self._selected_item is not None and self._selected_item.source == "manual":
            self._selected_item = None
        self._populate_queue_table()

    def _refresh_queue(self) -> None:
        if self.workspace.replacing_project_rows or self._is_tab_sleeping():
            self._queue_refresh_pending = True
            return
        self._queue_refresh_pending = False
        self._all_items = self.review_service.build_queue(scope=self._review_scope)
        self._attach_gap_readings(self._all_items)
        self._include_agent_advisories()
        counts = self.model.review_counts()
        self.adopt_all_corrected_btn.setEnabled(counts["corrected"] > 0)
        self.adopt_all_corrected_btn.setText(
            self.tr(f"采纳全部校正原文 ({counts['corrected']})")
            if counts["corrected"] > 0
            else self.tr("采纳全部校正原文")
        )
        self.translate_untranslated_btn.setVisible(counts["untranslated"] > 0)
        self.translate_untranslated_btn.setText(
            self.tr(f"补翻未译行 ({counts['untranslated']})")
            if counts["untranslated"] > 0
            else self.tr("补翻未译行")
        )
        self._populate_queue_table(preserve_selection=True)

    def _include_agent_advisories(self) -> None:
        advisories = self.workspace.agent_advisories
        if not advisories:
            return
        # A partial semantic pack can contain source alerts even on the translation tab.
        # Check against the complete queue before discarding a shared advisory.
        present = {item.item_id: item for item in self._all_items}
        if self._review_scope != "all" and any(iid not in present for iid in advisories):
            present.update((item.item_id, item) for item in self.review_service.build_queue(scope="all"))
        current_keys = {iid: item.dismissal_key or iid for iid, item in present.items() if not item.is_dismissed}
        context_hash = review_context_hash(self.workspace.active_project_context)
        by_sid = agent_row_keys(self.model._data)
        for iid, advice in list(advisories.items()):
            entry = advice["manifest_item"]
            item = present.get(iid)
            exported_key = entry.get("alert_keys", {}).get(iid)
            if (self.workspace.shadow_report is None and any(
                    key.startswith("verifier:") and key not in present for key in entry.get("alert_ids", ()))):
                continue  # Project rows can load before the audio evidence.
            if ((item is not None and item.is_dismissed) or not agent_alerts_match(entry, current_keys)
                    or (requires_review_audio(entry) and entry.get("review_context_hash") != context_hash)):
                advisories.pop(iid)
                continue
            if entry["source"] == "gap":
                if item is None or not agent_gap_matches(entry, item.raw_ref.to_record()):
                    advisories.pop(iid)
                continue
            key = None
            if entry.get("row_start_ms") is not None:
                key = agent_live_row_key(self.model._data, by_sid, entry)
                needs_audio = entry.get("review_with_audio") or iid.startswith("semantic:")
                if key is None or (not needs_audio and is_row_protected_from_agent(self.model._data[key])):
                    advisories.pop(iid)
                    continue
            if iid not in present:
                dismiss_key = agent_dismissal_key(exported_key or iid, str(advice.get("batch_id") or ""))
                self._all_items.append(ReviewQueueItem(
                    item_id=iid, source="agent" if key else "verifier", category=entry["category"], priority=PRIORITY_MEDIUM,
                    title=self.tr(f"第 {key} 行 · Agent 建议待核对") if key else entry["title"], plain_reason=advice["reason"],
                    start_ms=entry["start_ms"], end_ms=entry["end_ms"], row_index=int(key) - 1 if key else -1,
                    segment_id=entry["segment_id"], official_text=entry["current_original"],
                    translated_text=entry["current_translation"],
                    is_dismissed=dismiss_key in self.workspace.dismissed_review_ids,
                    dismissal_key=exported_key or iid,
                ))
        self._all_items.sort(key=review_sort_key)

    def _merge_repetition_alerts(self) -> List[ReviewQueueItem]:
        if self._queue_filter in ("all", "high"):
            items, self._merged_repetition_dismissals = deduplicate_row_alerts(self._all_items, self.model._data)
        else:
            items, rep_map = merge_repetition_alerts(self._all_items, self.model._data)
            self._merged_repetition_dismissals = {k: (v,) for k, v in rep_map.items()}
        return items

    def _filtered_items(self, display_items: Sequence[ReviewQueueItem]) -> List[ReviewQueueItem]:
        return filter_review_items(
            display_items, self._queue_filter,
            high_only=self.high_priority_only_checkbox.isChecked(),
            hide_low=self.hide_low_risk_checkbox.isChecked(),
            hide_dismissed=self.hide_dismissed_checkbox.isChecked(),
            fold_secondary=self.fold_secondary_asr_action.isChecked(),
            fold_acoustic_gaps=self.fold_acoustic_gaps_action.isChecked(),
        )

    def _populate_queue_table(self, *, preserve_selection=False) -> None:
        selected = {it.item_id for it in self._selected_queue_items()} if preserve_selection else set()
        scroll = self.queue_table.verticalScrollBar().value()
        has_scan = self.workspace.semantic_report is not None
        if not has_scan and self._queue_filter == "semantic":
            self._queue_filter = "all"
            self.filter_all_btn.setChecked(True)
            self.filter_semantic_btn.setChecked(False)
        dedup_items, dedup_dismissals = deduplicate_row_alerts(self._all_items, self.model._data)
        raw_items, rep_map = merge_repetition_alerts(self._all_items, self.model._data)
        self._same_cause_repetition_dismissals = dict(rep_map)
        if self._queue_filter in ("all", "high"):
            display_items = dedup_items
            self._merged_repetition_dismissals = dedup_dismissals
        else:
            display_items = raw_items
            self._merged_repetition_dismissals = {k: (v,) for k, v in rep_map.items()}
        active_items = [it for it in dedup_items if not it.is_dismissed]
        raw_active = [it for it in raw_items if not it.is_dismissed]
        semantic_count = sum(it.source == "semantic" for it in raw_active)
        incomplete = self._semantic_incomplete()
        can_export = semantic_count > 0 or incomplete or any(it.priority == PRIORITY_HIGH for it in raw_active)
        self.semantic_export_action.setEnabled(can_export)
        self.resume_local_action.setEnabled(bool(self.workspace.pending_audio_review))
        self.semantic_cli_action.setEnabled(can_export)
        unlockable_count = len(self._unlockable_agent_advisory_ids())
        self.unlock_protected_advisories_btn.setVisible(unlockable_count > 0)
        if unlockable_count > 0:
            self.unlock_protected_advisories_btn.setText(self.tr(f"解锁采纳受保护建议 ({unlockable_count})"))
        high_cnt = sum(it.priority == PRIORITY_HIGH for it in active_items)
        self._refresh_workflow_guide(
            semantic_count=semantic_count,
            unlockable_count=unlockable_count,
            incomplete=incomplete,
            pending_high=high_cnt,
            untranslated_count=self.model.review_counts().get("untranslated", 0),
        )
        self.filter_semantic_btn.setText(self.tr(f"语义疑点 ({semantic_count})"))
        self.filter_semantic_btn.setVisible(has_scan)
        tr_cnt = sum(1 for it in self._all_items if not it.is_dismissed and it.category == CATEGORY_TRANSLATION)
        miss_cnt = sum(1 for it in raw_active if it.category == CATEGORY_MISSING)
        asr_cnt = sum(1 for it in raw_active if it.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT))
        low_folded = sum(1 for it in active_items if it.is_low_risk)

        self.filter_all_btn.setText(self.tr(f"全部 ({len(active_items)})"))
        self.filter_high_btn.setText(self.tr(f"高优先必看 ({high_cnt})"))
        self.filter_translation_btn.setText(self.tr(f"译文与校正 ({tr_cnt})"))
        self.filter_missing_btn.setText(self.tr(f"漏句候选 ({miss_cnt})"))
        acoustic_count = sum(1 for it in raw_active if it.acoustic_gap)
        self.filter_missing_btn.setToolTip(self.tr(
            f"其中 {acoustic_count} 项仅有声学信号，尚未复听。取消隐藏低风险可查看短空档和轻声。"
        ))
        self.filter_asr_btn.setText(self.tr(f"ASR 异常 ({asr_cnt})"))

        prev_item = self._selected_item
        prev_id = prev_item.item_id if prev_item else ""
        prev_visual_row = self.queue_table.currentRow()
        prev_manual_row = (
            prev_item.row_index
            if prev_item is not None and prev_item.item_id.startswith("manual-row:")
            else -1
        )
        delivery = self._queue_filter in DELIVERY_FILTERS
        if delivery:
            _, groups = delivery_groups(self, self._queue_filter)
            items = groups[self._queue_filter]
        else:
            items = self._filtered_items(self._all_items if self._queue_filter == "translation" else display_items)
        for control in (self.high_priority_only_checkbox, self.hide_low_risk_checkbox, self.hide_dismissed_checkbox):
            control.setEnabled(not delivery)
        self._visible_items = items
        vis_high_cnt = sum(1 for it in items if it.priority == PRIORITY_HIGH)
        high_only = self.high_priority_only_checkbox.isChecked()
        filter_labels = {
            "all": "全部",
            "high": "高优先必看",
            "translation": "译文与校正",
            "semantic": "语义疑点",
            "missing": "漏句候选",
            "asr": "ASR 异常",
        }

        if self.model.rowCount() == 0:
            self.queue_summary_label.setText(self.tr("待核查清单 · 请先加载字幕"))
        elif delivery:
            label = DELIVERY_FILTERS[self._queue_filter]
            self.queue_summary_label.setText(self.tr(f"{label} · {len(items)} 项，点「全部」返回"))
        elif self._queue_filter != "all" or high_only:
            fname = filter_labels.get(self._queue_filter, "当前筛选")
            if high_only and self._queue_filter != "high":
                self.queue_summary_label.setText(
                    self.tr(f"{fname} · 仅高优先：共 {len(items)} 项（支持全选或点顶部「批量重听」）")
                )
            elif self._queue_filter == "high":
                self.queue_summary_label.setText(
                    self.tr(f"高优先必看：共 {len(items)} 项（点击条目自动定位主表并展示中文语境）")
                )
            else:
                self.queue_summary_label.setText(
                    self.tr(f"{fname}：显示 {len(items)} 项（其中高优先 {vis_high_cnt} 项 · 支持多选或「仅看高优先」）")
                )
        elif high_cnt > 0:
            fold_hint = f" · 已折叠 {low_folded} 项低风险" if (low_folded and self.hide_low_risk_checkbox.isChecked()) else ""
            if acoustic_count and self.fold_acoustic_gaps_action.isChecked():
                fold_hint += " · 未复听空档见「漏句候选」"
            self.queue_summary_label.setText(
                self.tr(f"高优先待核查 {high_cnt} 项{fold_hint}")
            )
        elif active_items:
            self.queue_summary_label.setText(
                self.tr(f"无高优先异常 · 另有 {len(active_items)} 项常规/低风险提示")
            )
        else:
            self.queue_summary_label.setText(
                self.tr("当前未发现待处理异常，可点击上方「漏句复查」扫描空档或直接确认合成")
            )

        self.select_high_queue_btn.setVisible(0 < vis_high_cnt < len(items))
        self.select_high_queue_btn.setText(self.tr(f"选高优先 ({vis_high_cnt})"))
        self.select_all_queue_btn.setVisible(len(items) >= 2 and self._queue_filter != "delivery_history")
        self.select_all_queue_btn.setText(self.tr("全选"))
        m_font = mono_font(11)
        # Compare rendered values only. The live items and inspector still refresh on every change.
        previous_keys = self._queue_render_keys
        render_keys = []
        self._queue_render_keys = []
        self.queue_table.blockSignals(True)
        self.queue_table.setUpdatesEnabled(False)
        try:
            self.queue_table.clearSelection()
            self.queue_table.setRowCount(len(items))
            restore_row = -1
            for r, item in enumerate(items):
                if item.item_id == prev_id:
                    restore_row = r
                key = (item.priority, item.start_ms, item.end_ms, item.title, item.plain_reason,
                       item.source, item.official_text, item.translated_text, item.candidate_a_text,
                       item.candidate_b_text)
                render_keys.append(key)
                if r < len(previous_keys) and previous_keys[r] == key:
                    continue
                prio_cell = QTableWidgetItem("记录" if item.source == "receipt" else PRIORITY_LABELS.get(item.priority, item.priority))
                prio_cell.setTextAlignment(Qt.AlignCenter)
                self._apply_priority_colors(prio_cell, item.priority)
                self.queue_table.setItem(r, 0, prio_cell)

                ts_cell = QTableWidgetItem("—" if item.source == "receipt" and not item.segment_id else _fmt_ms_short(item.start_ms))
                ts_cell.setFont(m_font)
                ts_cell.setToolTip(_fmt_ms_short(item.start_ms) + " – " + _fmt_ms_short(item.end_ms))
                ts_cell.setTextAlignment(Qt.AlignCenter)
                self.queue_table.setItem(r, 1, ts_cell)

                title_cell = QTableWidgetItem(item.title)
                title_cell.setToolTip(f"{review_method(item)} · {item.plain_reason}")
                self.queue_table.setItem(r, 2, title_cell)

                if item.source == "translation" and item.candidate_b_text and item.candidate_b_text != item.official_text:
                    corr_diff = f"{item.official_text} → {item.candidate_b_text}"
                    preview = f"{item.translated_text}  ｜  校正：{corr_diff}" if item.translated_text else f"校正：{corr_diff}"
                else:
                    preview = item.translated_text or item.official_text or item.candidate_a_text or item.candidate_b_text or "（无文本）"
                    if item.candidate_b_text and item.candidate_b_text != item.official_text:
                        preview = f"{preview}  ⇄  {item.candidate_b_text}"
                prev_cell = QTableWidgetItem(preview)
                prev_cell.setToolTip(preview)
                self.queue_table.setItem(r, 3, prev_cell)
            self._queue_render_keys = render_keys
            if restore_row >= 0:
                target = restore_row
            elif 0 <= prev_visual_row < len(items):
                target = prev_visual_row
            elif items and prev_visual_row >= len(items):
                target = len(items) - 1
            else:
                target = 0
            if items and prev_manual_row < 0:
                self.queue_table.setCurrentCell(target, self._queue_focus_column)
        finally:
            self.queue_table.setUpdatesEnabled(True)
            self.queue_table.blockSignals(False)

        if len(selected) > 1:
            remaining = [i for i, item in enumerate(items) if item.item_id in selected]
            if remaining:
                selection = self.queue_table.selectionModel()
                with QSignalBlocker(self.queue_table):
                    selection.clearSelection()
                    for i in remaining:
                        selection.select(self.queue_table.model().index(i, 0),
                                         QItemSelectionModel.Select | QItemSelectionModel.Rows)
                    selection.setCurrentIndex(self.queue_table.model().index(
                        target if target in remaining else remaining[0], self._queue_focus_column),
                        QItemSelectionModel.NoUpdate)
                    self.queue_table.verticalScrollBar().setValue(scroll)
                self._on_queue_selection_changed()
                return
        if prev_manual_row >= 0:
            promoted_row = next(
                (r for r, it in enumerate(items) if it.row_index == prev_manual_row),
                -1,
            )
            if promoted_row >= 0:
                self.queue_table.blockSignals(True)
                try:
                    self.queue_table.setCurrentCell(promoted_row, self._queue_focus_column)
                finally:
                    self.queue_table.blockSignals(False)
                self._on_queue_row_selected(promoted_row)
            else:
                refreshed_manual = self._build_manual_row_item(prev_manual_row)
                if refreshed_manual is not None:
                    self._selected_item = refreshed_manual
                    self._update_inspector(refreshed_manual)
                elif items:
                    self._on_queue_row_selected(target)
                else:
                    self._selected_item = None
                    self._update_inspector(None)
        elif items:
            self._on_queue_row_selected(target)
        else:
            self._selected_item = None
            self._update_inspector(None)

    @staticmethod
    def _apply_priority_colors(cell: QTableWidgetItem, priority: str) -> None:
        palette = DesignTokens.semantic(_PRIORITY_TONES.get(priority, "neutral"))
        cell.setForeground(QBrush(palette["text"]))
        cell.setBackground(QBrush(palette["bg"]))

    def _selected_queue_rows(self) -> List[int]:
        return sorted(
            {
                idx.row()
                for idx in self.queue_table.selectedIndexes()
                if 0 <= idx.row() < len(self._visible_items)
            }
        )

    def _selected_queue_items(self) -> List[ReviewQueueItem]:
        if self._queue_filter == "delivery_history":
            return []
        return [self._visible_items[r] for r in self._selected_queue_rows()]

    def _editable_rows_from_items(self, items: Sequence[ReviewQueueItem]) -> List[int]:
        rows: List[int] = []
        seen: set[int] = set()
        for item in items:
            if self._editable_item_row(item) is not None and item.row_index not in seen:
                seen.add(item.row_index)
                rows.append(item.row_index)
        return sorted(rows)

    def _select_high_priority_queue_items(self) -> None:
        high_rows = [
            r for r, item in enumerate(self._visible_items)
            if item.priority == PRIORITY_HIGH
        ]
        if not high_rows:
            return
        sel_model = self.queue_table.selectionModel()
        if sel_model is None:
            return
        self.queue_table.blockSignals(True)
        try:
            sel_model.clearSelection()
            for r in high_rows:
                idx = self.queue_table.model().index(r, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            sel_model.setCurrentIndex(
                self.queue_table.model().index(high_rows[0], 0),
                QItemSelectionModel.NoUpdate,
            )
        finally:
            self.queue_table.blockSignals(False)
        self._on_queue_selection_changed()

    def _toggle_select_all_queue(self) -> None:
        if not self._visible_items:
            return
        if len(self._selected_queue_rows()) == len(self._visible_items):
            self._clear_queue_multi_selection()
        else:
            self.queue_table.selectAll()

    def _clear_queue_multi_selection(self) -> None:
        if not self._visible_items:
            return
        cur = self.queue_table.currentRow()
        target = cur if 0 <= cur < len(self._visible_items) else 0
        self.queue_table.clearSelection()
        self.queue_table.setCurrentCell(target, self._queue_focus_column)
        self._on_queue_row_selected(target)

    def _on_queue_current_cell_changed(self, row: int, *_args) -> None:
        selected_rows = self._selected_queue_rows()
        if len(selected_rows) >= 2:
            self._update_batch_inspector([self._visible_items[r] for r in selected_rows])
            return
        if 0 <= row < len(self._visible_items):
            self._on_queue_row_selected(row)

    def _on_queue_selection_changed(self) -> None:
        if self._queue_filter == "delivery_history":
            self._on_queue_row_selected(self.queue_table.currentRow())
            return
        selected_rows = self._selected_queue_rows()
        if self._visible_items:
            all_selected = len(selected_rows) == len(self._visible_items) and len(self._visible_items) >= 2
            self.select_all_queue_btn.setText(self.tr("取消全选") if all_selected else self.tr("全选"))
        if len(selected_rows) >= 2:
            items = [self._visible_items[r] for r in selected_rows]
            cur = self.queue_table.currentRow()
            self._selected_item = self._visible_items[cur] if cur in selected_rows else items[0]
            self._update_batch_inspector(items)
        elif len(selected_rows) == 1:
            self._on_queue_row_selected(selected_rows[0])
        else:
            cur = self.queue_table.currentRow()
            if 0 <= cur < len(self._visible_items):
                self._on_queue_row_selected(cur)
            elif self._selected_item is None or self._selected_item.source != "manual":
                self._selected_item = None
                self._update_inspector(None)

    def _update_batch_inspector(self, items: Sequence[ReviewQueueItem]) -> None:
        self.single_inspector_widget.hide()
        self.batch_selection_panel.show()

        editable_rows: List[int] = []
        corr_rows: List[int] = []
        note_rows: List[int] = []
        seen_rows: set[int] = set()
        seen_corr: set[int] = set()
        seen_note: set[int] = set()
        gap_cnt = 0
        dismissable_cnt = 0

        for item in items:
            if item.source != "manual":
                dismissable_cnt += 1
            if item.source == "gap":
                gap_cnt += 1
            row_seg = self._editable_item_row(item)
            if row_seg is not None:
                r = item.row_index
                if r not in seen_rows:
                    seen_rows.add(r)
                    editable_rows.append(r)
                if (row_seg.get("corrected_text") or "").strip() and r not in seen_corr:
                    seen_corr.add(r)
                    corr_rows.append(r)
                if (row_seg.get("translation_note") or "").strip() and r not in seen_note:
                    seen_note.add(r)
                    note_rows.append(r)

        self.batch_title_label.setText(self.tr(f"已选中 {len(items)} 项核查记录"))
        parts = []
        if corr_rows:
            parts.append(f"{len(corr_rows)} 条有校正原文")
        if note_rows:
            parts.append(f"{len(note_rows)} 条需复核译文")
        if editable_rows:
            parts.append(f"共涉及 {len(editable_rows)} 行字幕")
        if gap_cnt:
            parts.append(f"{gap_cnt} 条漏句候选")
        self.batch_summary_label.setText(" · ".join(parts) or self.tr("可直接对选中项执行下方批量操作"))

        self.batch_adopt_btn.setText(self.tr(f"批量采用校正 ({len(corr_rows)})"))
        self.batch_adopt_btn.setVisible(bool(corr_rows))
        self.batch_reject_btn.setText(self.tr(f"批量拒绝校正 ({len(corr_rows)})"))
        self.batch_reject_btn.setVisible(bool(corr_rows))
        self.batch_clear_note_btn.setText(self.tr(f"批量标记已复核 ({len(note_rows)})"))
        self.batch_clear_note_btn.setVisible(bool(note_rows))
        self.batch_retranslate_btn.setText(self.tr(f"批量重译 ({len(editable_rows)})"))
        self.batch_retranslate_btn.setVisible(bool(editable_rows))
        self.batch_relisten_queue_btn.setText(self.tr(f"批量重听 ({len(editable_rows)})"))
        self.batch_relisten_queue_btn.setVisible(bool(editable_rows))
        self.batch_ignore_btn.setText(self.tr(f"批量标为免译 ({len(editable_rows)})"))
        self.batch_ignore_btn.setVisible(bool(editable_rows))
        self.batch_dismiss_btn.setText(self.tr(f"批量忽略 ({dismissable_cnt})"))
        self.batch_dismiss_btn.setVisible(dismissable_cnt > 0)
        self.batch_delete_btn.setText(self.tr(f"批量删除行 ({len(editable_rows)})"))
        self.batch_delete_btn.setVisible(bool(editable_rows))

        preview_lines = []
        for item in items[:6]:
            snippet = item.translated_text or item.official_text or item.candidate_b_text or ""
            if item.source == "translation" and item.candidate_b_text and item.candidate_b_text != item.official_text:
                snippet = f"{item.official_text} → {item.candidate_b_text}"
            if len(snippet) > 48:
                snippet = snippet[:45] + "…"
            preview_lines.append(f"• [{_fmt_ms_short(item.start_ms)}] {item.title}" + (f"：{snippet}" if snippet else ""))
        if len(items) > 6:
            preview_lines.append(self.tr(f"……其余 {len(items) - 6} 项"))
        self.batch_preview_label.setText("\n".join(preview_lines))

    def _on_queue_row_selected(self, row: int) -> None:
        if not (0 <= row < len(self._visible_items)):
            self._selected_item = None
            self._update_inspector(None)
            return
        item = self._visible_items[row]
        if item.source == "receipt":
            self._selected_item = None
            self._update_inspector(None)
            self.detail_title_label.setText(item.title)
            self.detail_reason_label.setText(item.plain_reason)
            self.compare_result_label.setText(self.tr("历史记录仅供查看。点「全部」返回当前核查清单。"))
            if item.segment_id:
                self._syncing_selection = True
                try:
                    self.locate_subtitle_at(item.start_ms, item.segment_id)
                finally:
                    self._syncing_selection = False
            else:
                with QSignalBlocker(self.subtitle_table.selectionModel()):
                    self.subtitle_table.clearSelection()
                    self.subtitle_table.setCurrentIndex(QModelIndex())
            return
        previous = self._selected_item
        self._selected_item = item
        self._syncing_selection = True
        try:
            if item.is_verification_region:
                self.subtitle_table.clearSelection()
                self.subtitle_table.setCurrentIndex(QModelIndex())
            else:
                self.locate_subtitle_at(item.start_ms, item.segment_id, row_hint=item.row_index)
        finally:
            self._syncing_selection = False
        self._update_inspector(
            item, keep_gap_text=bool(previous and previous.item_id == item.item_id and previous.raw_ref is item.raw_ref),
        )

    def _build_manual_row_item(self, row: int) -> Optional[ReviewQueueItem]:
        key = str(row + 1)
        seg = self.model._data.get(key)
        if not seg:
            return None
        start_ms = int(seg.get("start_time", 0))
        end_ms = int(seg.get("end_time", start_ms))
        dur_s = max(0, end_ms - start_ms) / 1000.0
        orig = (seg.get("original_subtitle") or "").strip()
        trans = (seg.get("translated_subtitle") or "").strip()
        n_chars = effective_char_count(orig)
        sid = str(seg.get("segment_id") or "")
        status = str(seg.get("review_status") or "")
        status_hint = "（已标为免译/拟声）" if status == "ignored" else ""
        return ReviewQueueItem(
            item_id=f"manual-row:{sid or key}",
            source="manual",
            category=CATEGORY_RECOGNITION,
            priority=PRIORITY_LOW,
            title=f"第 {row + 1} 行 · 手动选中复查 ({dur_s:.1f}s / {n_chars}字){status_hint}",
            plain_reason=(
                f"时长 {dur_s:.1f} 秒，原文 {n_chars} 字。"
                "试听觉得不是字幕上的意思？直接点下方「千问快听」，或一键删行 / 标为免译 / 标为待核对。"
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            row_index=row,
            segment_id=sid,
            official_text=orig,
            translated_text=trans,
        )

    def _on_subtitle_row_changed(self, current, _previous=None) -> None:
        if self._syncing_selection or current is None or not current.isValid():
            return
        row = current.row()
        if not (0 <= row < self.model.rowCount()):
            return
        vis_idx = next((idx for idx, it in enumerate(self._visible_items) if it.row_index == row), -1)
        if vis_idx >= 0:
            self.queue_table.blockSignals(True)
            try:
                self.queue_table.clearSelection()
                self.queue_table.setCurrentCell(vis_idx, self._queue_focus_column)
            finally:
                self.queue_table.blockSignals(False)
            item = self._visible_items[vis_idx]
            previous = self._selected_item
            self._selected_item = item
            self._update_inspector(
                item,
                keep_gap_text=bool(previous and previous.item_id == item.item_id and previous.raw_ref is item.raw_ref),
            )
            return
        hidden_item = next(
            (it for it in self._all_items if it.row_index == row and not it.is_dismissed),
            None,
        )
        if hidden_item is not None:
            self._selected_item = hidden_item
            self._update_inspector(hidden_item)
            return
        manual_item = self._build_manual_row_item(row)
        if manual_item is not None:
            self._selected_item = manual_item
            self._update_inspector(manual_item)

    def _surrounding_context(self, item: ReviewQueueItem, window: int = 2):
        context = comparison_context(self.model._data, item, window)
        return context["before"], context["after"]

    @staticmethod
    def _format_context_line(prefix: str, pair: Optional[Tuple[str, str]]) -> str:
        if not pair:
            return f"{prefix}：—"
        orig, trans = pair[0].strip(), pair[1].strip()
        if trans and orig:
            return f"{prefix}：{trans}  ｜  {orig}"
        return f"{prefix}：{trans or orig or '—'}"

    def _update_inspector(self, item: Optional[ReviewQueueItem], *, keep_gap_text: bool = False) -> None:
        self.batch_selection_panel.hide()
        self.single_inspector_widget.show()
        if item is None:
            self.detail_title_label.setText(self.tr("当前筛选下没有待核查项"))
            self.detail_reason_label.setText(
                self.tr("你可以直接点击上方字幕表任意一行试听/千问快听，或点「漏句复查」扫描空档，完成后确认导出。")
            )
            self.context_prev_label.setText(self.tr("前一句：—"))
            self.context_curr_label.setText(self.tr("当前项：—"))
            self.context_next_label.setText(self.tr("后一句：—"))
            self.gap_editor_row.hide()
            self.multipass_panel.hide()
            self.compare_box.show()
            self.compare_result_label.setText(
                self.tr("选中任意字幕行或核查项后，可点「千问快听」或「中文对比」辅助判断；核查清单支持 Ctrl / Shift 多选批量处理。")
            )
            for btn in (
                self.detail_audition_btn,
                self.detail_multipass_btn,
                self.detail_split_cue_btn,
                self.compare_chinese_btn,
                self.gap_add_translate_btn,
                self.gap_add_only_btn,
                self.detail_adopt_btn,
                self.detail_reject_btn,
                self.detail_clear_note_btn,
                self.detail_retranslate_btn,
                self.detail_dismiss_btn,
                self.detail_more_btn,
            ):
                btn.hide()
            return

        badge_prefix = "手动复查" if item.source == "manual" else PRIORITY_LABELS.get(item.priority, item.priority)
        other_alerts = self._other_active_row_alerts(item) if self._queue_filter in ("all", "high") else 0
        other_badge = f"  ·  同行另有 {other_alerts} 项独立提示" if other_alerts > 0 else ""
        self.detail_title_label.setText(
            f"[{badge_prefix}] {item.title}  ({_fmt_ms_short(item.start_ms)} – {_fmt_ms_short(item.end_ms)}){other_badge}"
        )
        advisory = self.workspace.agent_advisories.get(item.item_id)
        details = [f"建议{review_method(item)} · {item.plain_reason}"]
        row_seg = self._editable_item_row(item)
        if row_seg and row_seg.get("original_asr_text") and row_seg["original_asr_text"] != item.official_text:
            details.append(f"初识原文：{row_seg['original_asr_text']}")
        if row_seg and (self._multipass_cache or self._persisted_relisten_cache):
            resolved = self._resolve_multipass_for_row(item.row_index)
            if resolved and self._cache_status_for_row(item.row_index, resolved[0][-1])[0]:
                note = audio_observation(row_seg.get("original_subtitle"), resolved[1])
                if note:
                    details.append(note)
        if advisory:
            if advisory.get("suggestion", {}).get("kind") in ("split", "retime", "insert"):
                details.append(self.tr("可在更多操作中预览时间轴建议"))
            author = advisory.get("agent_name") or "Agent"
            action = advisory.get("action_label") or advisory.get("action", "")
            confidence = advisory.get("confidence_label") or "待核对"
            audio = " · 已听原声" if advisory.get("audio_listened") else ""
            details.append(f"{author} 建议{action}（{confidence}{audio}）")
            if advisory.get("new_original"):
                details.append(f"建议原文：{advisory['new_original']}")
            if advisory.get("new_translation"):
                details.append(f"建议译文：{advisory['new_translation']}")
            if advisory.get("reason") and advisory["reason"] != item.plain_reason:
                details.append(f"依据：{advisory['reason']}")
        self.detail_reason_label.setText("\n".join(details))

        context = comparison_context(self.model._data, item)
        before, after = context["before"], context["after"]
        self.context_prev_label.setText(self._format_context_line("前一句", before[-1] if before else None))
        self.context_next_label.setText(self._format_context_line("后一句", after[0] if after else None))

        curr_parts = []
        if item.translated_text:
            curr_parts.append(f"中文：{item.translated_text}")
        if item.official_text:
            curr_parts.append(f"原文：{item.official_text}")
        if item.candidate_a_text and item.candidate_a_text != item.official_text:
            curr_parts.append(f"{item.candidate_a_label or '候选 A'}：{item.candidate_a_text}")
        if item.candidate_b_text and item.candidate_b_text != item.official_text:
            curr_parts.append(f"{item.candidate_b_label or '候选 B'}：{item.candidate_b_text}")
        self.context_curr_label.setText("当前项：" + ("  ｜  ".join(curr_parts) if curr_parts else "（该时段暂无字幕原文）"))

        is_gap = item.source == "gap"
        has_row = row_seg is not None
        has_corr = bool(row_seg and (row_seg.get("corrected_text") or "").strip())
        has_note = bool(row_seg and (row_seg.get("translation_note") or "").strip())
        is_ignored = bool(row_seg and row_seg.get("review_status") == "ignored")

        self.gap_editor_row.setVisible(is_gap)
        if is_gap:
            if not keep_gap_text:
                self.gap_text_edit.setText(item.official_text or item.candidate_a_text or item.candidate_b_text)
            self.gap_adopt_whisper_btn.setEnabled(bool(item.candidate_a_text))
            self.gap_adopt_whisper_btn.setToolTip(item.candidate_a_text or self.tr("Whisper 无候选"))
            self.gap_adopt_qwen_btn.setEnabled(bool(item.candidate_b_text))
            self.gap_adopt_qwen_btn.setToolTip(item.candidate_b_text or self.tr("Qwen3-ASR 无候选"))

        comparison_key = self._comparison_key(item, context)
        cached = self._compare_cache.get(item.item_id)
        cached_text = cached[1] if (cached is not None and cached[0] == comparison_key) else ""
        if not cached_text:
            persisted_text = self._persisted_compare_cache.get(self._persisted_compare_key(comparison_key), "")
            if persisted_text:
                cached_text = persisted_text
                self._compare_cache[item.item_id] = (comparison_key, persisted_text)
        if self._compare_request is not None and self._compare_request[:2] == (item.item_id, comparison_key):
            self.compare_result_label.setText(self.tr("正在结合前后中文语境分析两版差异，请稍候…"))
        elif cached_text:
            self.compare_result_label.setText(cached_text)
        else:
            has_two = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
            if has_two:
                self.compare_result_label.setText(
                    self.tr("检测到两版不同原文，点击「用中文对比」可结合前后中文剧情查看两版大概意思与倾向建议。")
                )
            elif item.official_text or item.candidate_a_text or item.candidate_b_text:
                self.compare_result_label.setText(
                    self.tr("一听就不对？点「千问快听」获取新候选，或点「看中文意思」。")
                )
            else:
                self.compare_result_label.setText(
                    self.tr("当前项暂无候选原文，可先点「试听此段」确认是否有人声。")
                )

        has_any_text = bool(item.candidate_a_text or item.candidate_b_text or
                            (item.official_text and not item.is_verification_region))
        has_pair = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
        self.compare_chinese_btn.setText(
            self.tr("中文对比") if has_pair else self.tr("看中文意思")
        )
        # Contextual primary buttons (3-5 focused actions) + secondary actions in "更多" dropdown
        show_multipass_primary = (has_row and not has_corr) or bool(item.live_region_rows(self.model._data))
        show_compare_primary = has_any_text and (has_pair or is_gap or not has_note)

        self.detail_audition_btn.setVisible(True)
        self.gap_add_translate_btn.setVisible(is_gap)
        self.gap_add_only_btn.setVisible(is_gap)
        self.detail_adopt_btn.setVisible(has_corr)
        self.detail_reject_btn.setVisible(has_corr)
        self.detail_clear_note_btn.setVisible(has_note)
        row_dur_ms = (
            max(0, int(row_seg.get("end_time", 0)) - int(row_seg.get("start_time", 0)))
            if row_seg is not None
            else 0
        )
        needs_split_hint = bool(
            has_row
            and (
                row_dur_ms >= 4500
                or (row_dur_ms >= 3000 and any(tok in f"{item.title} {item.plain_reason}" for tok in ("长段", "拆", "切分")))
                or (row_dur_ms >= 3500 and advisory and advisory.get("action") == "needs_human")
            )
        )
        self.detail_multipass_btn.setText(self.tr("逐行重听区间") if item.region_members else self.tr("千问快听"))
        self.detail_multipass_btn.setVisible(show_multipass_primary)
        self.detail_split_cue_btn.setVisible(needs_split_hint)
        self.compare_chinese_btn.setVisible(show_compare_primary)
        self.detail_retranslate_btn.setVisible(has_row)
        self.detail_dismiss_btn.setVisible(item.source != "manual")
        self.detail_dismiss_btn.setToolTip(
            self.tr("仅忽略当前主提示；同行其余独立提示会保留并继续显示")
            if other_alerts > 0
            else self.tr("忽略当前提示（保持现状）")
        )

        self._rebuild_detail_more_menu(
            item=item,
            has_row=has_row,
            has_any_text=has_any_text,
            is_ignored=is_ignored,
            show_multipass_primary=show_multipass_primary,
            show_compare_primary=show_compare_primary,
            can_adopt_advisory=bool(advisory and advisory["adoptable"]),
            can_unlock_advisory=bool(advisory and not advisory["adoptable"] and advisory.get("can_unlock_adopt")),
        )
        self._render_multipass_panel(item, row_seg)
        has_active_compare = (
            (self._compare_request is not None and self._compare_request[:2] == (item.item_id, comparison_key))
            or bool(cached_text)
        )
        self.compare_box.setVisible(has_active_compare or self.multipass_panel.isHidden())

    def _rebuild_detail_more_menu(
        self,
        *,
        item: ReviewQueueItem,
        has_row: bool,
        has_any_text: bool,
        is_ignored: bool,
        show_multipass_primary: bool,
        show_compare_primary: bool,
        can_adopt_advisory: bool,
        can_unlock_advisory: bool = False,
    ) -> None:
        menu = self._detail_more_menu
        menu.clear()
        # RoundMenu.clear removes actions, but addSeparator inserts plain view items.
        menu.view.clear()
        added = 0
        if item.item_id.startswith("delivery_sample:"):
            from app.core.subtitle_processor.review_detection import audit_key
            key = audit_key(self.model._data[str(item.row_index + 1)], self.workspace.effective_target_language())
            for status, label in (("missed", "抽查发现问题，加入高优先"), ("clean", "抽查未发现问题")):
                mark = Action(text=self.tr(label))
                mark.triggered.connect(lambda checked=False, s=status: self._mark_audit(item, key, s))
                menu.addAction(mark)
                added += 1
        for idx in item.related_rows[:20]:
            locate = Action(FIF.LINK, self.tr(f"查看关联第 {idx+1} 行"))
            locate.triggered.connect(lambda checked=False, row=idx: self._locate_related_row(item, row))
            menu.addAction(locate)
            added += 1
        adv = self.workspace.agent_advisories.get(item.item_id, {})
        if adv.get("suggestion", {}).get("kind") in ("split", "retime", "insert"):
            preview = Action(FIF.CUT, self.tr("预览时间轴建议"), menu)
            preview.triggered.connect(lambda: self._preview_timed_advice(item.item_id))
            menu.addAction(preview)
            added += 1
        if item.region_members:
            for idx in item.live_region_rows(self.model._data, include_frozen=True):
                locate = Action(FIF.LINK, self.tr(f"定位到第 {idx + 1} 行"))
                locate.triggered.connect(lambda checked=False, row=idx: self._locate_region_member(item, row))
                menu.addAction(locate)
                added += 1
        if can_adopt_advisory:
            adopt = Action(FIF.ACCEPT, self.tr("采纳核查建议"))
            adopt.triggered.connect(self._adopt_selected_agent_advisory)
            menu.addAction(adopt)
            added += 1
        elif can_unlock_advisory:
            adopt_prot = Action(FIF.ACCEPT, self.tr("确认覆盖受保护行并采纳建议"))
            adopt_prot.triggered.connect(lambda _checked=False: self._adopt_selected_agent_advisory(allow_protected=True))
            menu.addAction(adopt_prot)
            added += 1
        if has_row and not show_multipass_primary:
            mp_act = Action(FIF.MICROPHONE, self.tr("千问快听此行"))
            mp_act.triggered.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=False))
            menu.addAction(mp_act)
            added += 1
        if has_row:
            deep_act = Action(FIF.HEADPHONE, self.tr("深度补听（Whisper 扩窗）"))
            deep_act.triggered.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=True))
            menu.addAction(deep_act)
            added += 1
            if item.end_ms - item.start_ms >= 2500:
                split_act = Action(FIF.CUT, self.tr("智能拆句（按停顿自动拆行）"))
                split_act.triggered.connect(self.start_auto_split_selected_cue)
                menu.addAction(split_act)
                added += 1
        if has_any_text and not show_compare_primary:
            cmp_act = Action(FIF.LANGUAGE, self.compare_chinese_btn.text())
            cmp_act.triggered.connect(self.compare_selected_item_in_chinese)
            menu.addAction(cmp_act)
            added += 1
        if has_row and self.model.rowCount() > 1:
            nb_act = Action(FIF.LINK, self.tr("连邻行一起重听"))
            nb_act.triggered.connect(self._retranscribe_neighbor_rows)
            menu.addAction(nb_act)
            added += 1
        if has_row:
            if added:
                menu.addSeparator()
            self._add_reopen_action(menu, [item.row_index])
            if not is_ignored:
                ign_act = Action(FIF.MUTE, self.tr("标为免译/拟声"))
                ign_act.triggered.connect(self._ignore_selected_item_row)
                menu.addAction(ign_act)
                added += 1
            flag_act = Action(FIF.FLAG, self.tr("标为待核对"))
            flag_act.triggered.connect(self._flag_selected_item_row)
            menu.addAction(flag_act)
            added += 1
            menu.addSeparator()
            del_act = Action(FIF.DELETE, self.tr("删掉此行（幻觉/无人声）"))
            del_act.triggered.connect(self._delete_selected_item_row)
            menu.addAction(del_act)
            added += 1
        self.detail_more_btn.setVisible(added > 0)

    def _locate_related_row(self, item, row):
        if self._selected_item is not item or row not in item.related_rows:
            return
        target = self.model._data.get(str(row + 1))
        if target:
            self._set_subtitle_table_visible(True)
            self.locate_subtitle_at(target["start_time"], row_hint=row)

    def _mark_audit(self, item, expected, status):
        from app.core.subtitle_processor.review_detection import audit_key
        if self.is_processing or self._selected_item is not item:
            return
        self._commit_subtitle_editor()
        row = self.model._data.get(str(item.row_index + 1))
        if row and audit_key(row, self.workspace.effective_target_language()) == expected:
            self.workspace.review_audit[expected] = status
            self.workspace.review_metadata_dirty = True
            self._refresh_queue()

    def _locate_region_member(self, item, row):
        if self._selected_item is not item or row not in item.live_region_rows(self.model._data, include_frozen=True):
            return
        self._set_subtitle_table_visible(True)
        self.locate_subtitle_at(item.start_ms, row_hint=row)

    def _clear_multipass_panel(self) -> None:
        while self.multipass_layout.count():
            child = self.multipass_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _multipass_key(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple]:
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return None
        if audio_signature is _CURRENT_AUDIO:
            audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        context = tuple(
            (seg.get("original_subtitle"), seg.get("translated_subtitle"))
            for i in range(max(0, row_index - 2), min(self.model.rowCount(), row_index + 3))
            if (seg := self.model._data.get(str(i + 1))) is not None
        )
        return (
            self.workspace.project_generation, self.workspace.audition_media_path,
            row.get("segment_id"), row["start_time"], row["end_time"], context,
            self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            audio_signature,
        )

    def _reload_persisted_relisten_cache(self, *_args, refresh_inspector: bool = True) -> None:
        self._persisted_relisten_audio = self.project_service.relisten_audio_signature()
        self._persisted_relisten_cache = self.project_service.load_relisten_cache()
        self._persisted_compare_cache = self.project_service.load_compare_cache()
        if self._persisted_relisten_cache:
            for row_idx in list(self._multipass_cache.keys()):
                row = self.model._data.get(str(row_idx + 1))
                if row is None or self._multipass_cache[row_idx][0] != self._multipass_key(row_idx, self._persisted_relisten_audio):
                    self._multipass_cache.pop(row_idx, None)
                    continue
                span_key = relisten_span_key(
                    int(row["start_time"]),
                    int(row["end_time"]),
                    str(row.get("original_subtitle") or ""),
                    is_merged=False,
                )
                if any(
                    f"{mode}|{span_key}" in self._persisted_relisten_cache
                    for mode in RELISTEN_DISPLAY_MODES
                ):
                    self._multipass_cache.pop(row_idx, None)
        if refresh_inspector and self._selected_item is not None and len(self._selected_queue_items()) <= 1:
            self._update_inspector(self._selected_item, keep_gap_text=True)

    def _resolve_multipass_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple[tuple, MultiPassRowResult]]:
        current_key = self._multipass_key(row_index, audio_signature)
        if current_key is None:
            return None
        cached = self._multipass_cache.get(row_index)
        if cached is not None and cached[0] == current_key:
            return cached
        if not self._persisted_relisten_cache or self._persisted_relisten_audio != current_key[-1]:
            return None
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return None
        span_key = relisten_span_key(
            int(row["start_time"]),
            int(row["end_time"]),
            str(row.get("original_subtitle") or ""),
            is_merged=False,
        )
        hit = None
        for mode in RELISTEN_DISPLAY_MODES:
            entry = self._persisted_relisten_cache.get(f"{mode}|{span_key}")
            if entry is not None:
                hit = entry
                break
        if hit is None:
            return None
        # ProjectService already restored and ranked the cached readings.
        # Rebind only the row coordinates; preserve single-pass agreement notes.
        mp = hit if isinstance(hit, MultiPassRowResult) else hit.to_multipass_result()
        rebound = replace(mp, row_index=row_index, row_key=str(row_index + 1), source_rows=(row_index,))
        self._multipass_cache[row_index] = (current_key, rebound)
        return (current_key, rebound)

    def _render_multipass_panel(self, item: Optional[ReviewQueueItem], row_seg: Optional[dict]) -> None:
        self._clear_multipass_panel()
        if item is None or row_seg is None:
            self.multipass_panel.hide()
            return
        cached = self._resolve_multipass_for_row(item.row_index)
        if cached is None:
            self.multipass_panel.hide()
            return
        cache_key, mp = cached

        header_bar = QWidget(self.multipass_panel)
        header_row = QHBoxLayout(header_bar)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        header = CaptionLabel(f"重听候选：{mp.status_note}", header_bar)
        header.setObjectName("ReviewMultiPassHeader")
        header.setWordWrap(True)
        header_row.addWidget(header, 1)
        if not mp.whisper_text:
            deep_btn = TransparentPushButton(FIF.HEADPHONE, self.tr("加跑 Whisper 扩窗"), header_bar)
            deep_btn.setFixedHeight(24)
            setFont(deep_btn, 11)
            deep_btn.setToolTip(self.tr("当前为千问单模快听结果；如怀疑千问抽风或边界截断，可点此对本行补跑 Whisper 扩窗±1s"))
            deep_btn.clicked.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=True))
            header_row.addWidget(deep_btn)
        self.multipass_layout.addWidget(header_bar)

        for cand in mp.candidates[:5]:
            card = QFrame(self.multipass_panel)
            card.setObjectName("ReviewMultiPassCard")
            card.setAttribute(Qt.WA_StyledBackground, True)
            c_layout = QVBoxLayout(card)
            c_layout.setContentsMargins(8, 6, 8, 6)
            c_layout.setSpacing(4)

            if cand.chinese_gloss:
                fit_part = f"（{cand.fit_note}）" if cand.fit_note else ""
                main_text = (
                    f"【与当前旧文相同】中文：{cand.chinese_gloss}{fit_part}"
                    if cand.matches_rejected
                    else f"中文：{cand.chinese_gloss}{fit_part}"
                )
            else:
                main_text = (
                    f"【与当前旧文相同】{cand.text}"
                    if cand.matches_rejected
                    else f"新候选：{cand.text}"
                )

            gloss_lbl = BodyLabel(main_text, card)
            gloss_lbl.setObjectName("ReviewMultiPassMuted" if cand.matches_rejected else "ReviewMultiPassGloss")
            gloss_lbl.setWordWrap(True)
            gloss_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            c_layout.addWidget(gloss_lbl)

            src_lbl = CaptionLabel(f"来源：{cand.source_label}  ｜  原文：{cand.text}", card)
            src_lbl.setObjectName("ReviewMultiPassMuted")
            src_lbl.setWordWrap(True)
            src_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            c_layout.addWidget(src_lbl)

            if not cand.matches_rejected:
                btn_row = QHBoxLayout()
                btn_row.setContentsMargins(0, 2, 0, 0)
                btn_row.setSpacing(6)
                can_reuse_gloss = bool(cand.reusable_gloss) and is_chinese_target_language(
                    self.workspace.effective_target_language() or "简体中文"
                )
                if can_reuse_gloss:
                    adopt_with_gloss = PushButton(FIF.ACCEPT, self.tr("采用原文+译文"), card)
                    adopt_with_gloss.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_with_gloss, 11)
                    adopt_with_gloss.setToolTip(
                        self.tr("直接写入新原文和上方中文参考译文，无需再次调用翻译 API")
                    )
                    adopt_with_gloss.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, g=cand.chinese_gloss, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False, translated_text=g
                        )
                    )
                    adopt_retrans = TransparentPushButton(FIF.SYNC, self.tr("采用并重译"), card)
                    adopt_retrans.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_retrans, 11)
                    adopt_retrans.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=True
                        )
                    )
                    adopt_only = TransparentPushButton(FIF.EDIT, self.tr("仅换原文"), card)
                    adopt_only.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_only, 11)
                    adopt_only.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False
                        )
                    )
                    btn_row.addWidget(adopt_with_gloss)
                    btn_row.addWidget(adopt_retrans)
                    btn_row.addWidget(adopt_only)
                else:
                    adopt_retrans = PushButton(FIF.SYNC, self.tr("采用并重译"), card)
                    adopt_retrans.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_retrans, 11)
                    adopt_retrans.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=True
                        )
                    )
                    adopt_only = TransparentPushButton(FIF.ACCEPT, self.tr("仅换原文"), card)
                    adopt_only.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_only, 11)
                    adopt_only.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False
                        )
                    )
                    btn_row.addWidget(adopt_retrans)
                    btn_row.addWidget(adopt_only)
                btn_row.addStretch(1)
                c_layout.addLayout(btn_row)

            self.multipass_layout.addWidget(card)

        self.multipass_panel.show()

    # ------------------------------------------------------------------ Chinese comparison

    def _comparison_key(self, item: ReviewQueueItem, context) -> tuple:
        return (
            self.workspace.project_generation, item.start_ms, item.end_ms,
            item.official_text, context["current_translation"], item.candidate_a_label, item.candidate_a_text,
            item.candidate_b_label, item.candidate_b_text, tuple(context["before"]), tuple(context["after"]),
            self.workspace.custom_prompt_text,
        )

    @staticmethod
    def _persisted_compare_key(comparison_key: tuple) -> str:
        # Exclude volatile project_generation (index 0) so cache survives app restarts on the same content.
        raw = json.dumps(comparison_key[1:], ensure_ascii=False, default=str)
        return "compare|" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def compare_selected_item_in_chinese(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing or self._compare_worker is not None:
            return

        label_a = item.candidate_a_label or ("当前原文" if item.official_text else "候选原文")
        text_a = item.candidate_a_text if item.is_verification_region else item.candidate_a_text or item.official_text
        label_b = item.candidate_b_label or ""
        text_b = item.candidate_b_text or ""
        if not text_a and text_b:
            label_a, text_a, label_b, text_b = label_b, text_b, "", ""
        if not text_a and not text_b:
            return

        context = comparison_context(self.model._data, item)
        source_path = self.workspace.subtitle_path or "subtitle.srt"
        try:
            sub_cfg = TaskFactory.create_subtitle_task(file_path=source_path).subtitle_config
            worker = CompareCandidatesThread({
                "label_a": label_a,
                "text_a": text_a,
                "label_b": label_b,
                "text_b": text_b,
                "current_translation": context["current_translation"],
                "before_context": context["before"],
                "after_context": context["after"],
                "subtitle_config": sub_cfg,
                "custom_prompt": self.workspace.custom_prompt_text,
            })
            self._compare_worker = worker
            self._compare_request = (item.item_id, self._comparison_key(item, context), label_a, label_b)
            worker.ready.connect(self._on_compare_ready)
            worker.error.connect(self._on_compare_error)
            self.compare_chinese_btn.setEnabled(False)
            self._update_inspector(item, keep_gap_text=True)
            worker.start()
        except Exception as error:
            self._stop_comparison()
            self.compare_result_label.setText(self.tr("中文语境对比未能完成：") + str(error))

    def _stop_comparison(self) -> None:
        if self._compare_worker is not None:
            self._compare_worker.stop()
        self._compare_worker = None
        self._compare_request = None
        self.compare_chinese_btn.setEnabled(True)

    def _take_comparison_request(self) -> Optional[tuple[str, tuple, str, str]]:
        if self._compare_request is None or self.sender() is not self._compare_worker:
            return None
        request = self._compare_request
        self._compare_worker = None
        self._compare_request = None
        self.compare_chinese_btn.setEnabled(True)
        item_id, key, _, _ = request
        if self._queue_refresh_pending:
            self._refresh_queue()
        item = next((item for item in self._all_items if item.item_id == item_id), None)
        if item is None and self._selected_item is not None and self._selected_item.item_id == item_id:
            item = self._selected_item
        if item is not None and key == self._comparison_key(item, comparison_context(self.model._data, item)):
            return request
        self._update_inspector(self._selected_item, keep_gap_text=True)
        return None

    @pyqtSlot(object)
    def _on_compare_ready(self, result) -> None:
        request = self._take_comparison_request()
        if request is None:
            return
        item_id, key, label_a, label_b = request
        formatted = result.format_display(label_a=label_a or "候选 A", label_b=label_b or "候选 B")
        self._compare_cache[item_id] = (key, formatted)
        if getattr(result, "used_llm", False) and not getattr(result, "warning", ""):
            pkey = self._persisted_compare_key(key)
            self._persisted_compare_cache[pkey] = formatted
            self.project_service.save_compare_result(pkey, formatted)
        if self._selected_item and self._selected_item.item_id == item_id:
            self.compare_result_label.setText(formatted)

    @pyqtSlot(str)
    def _on_compare_error(self, message: str) -> None:
        request = self._take_comparison_request()
        if request and self._selected_item and self._selected_item.item_id == request[0]:
            self.compare_result_label.setText(self.tr("中文语境对比未能完成：") + message)

    # ------------------------------------------------------------------ Gap scan & Shadow verifier

    def start_gap_scan(self) -> None:
        if self.is_processing:
            return
        if not self.workspace.subtitle_path or self.model.rowCount() == 0:
            InfoBar.warning(self.tr("漏句复查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        self._commit_subtitle_editor()
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再扫描漏句"),
                duration=4000,
                parent=self,
            )
            return
        self.stop_audition()
        self.task_progress.begin(self.tr("正在扫描空档语音并准备双模型复听…"))
        try:
            data = ASRData.from_json(self.model._data)
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            worker = GapReviewThread(media, data.segments, config, previous_records=self.workspace.gap_records,
                                     subtitle_path=self.workspace.subtitle_path)
            worker.status.connect(self._on_gap_scan_status)
            worker.ready.connect(self._on_gap_scan_ready)
            worker.error.connect(self._on_gap_scan_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("漏句复查失败"), str(error))

    @pyqtSlot(str)
    def _on_gap_scan_status(self, message: str) -> None:
        if self._is_current_operation() and not self._local_worker.cancel_token.event.is_set():
            self.status_label.setText(message)

    @pyqtSlot(list)
    def _on_gap_scan_ready(self, rows: list) -> None:
        if not self._finish_local_worker():
            return
        records = [cue.to_record() for cue in rows if hasattr(cue, "to_record")]
        current = ASRData.from_json(self.model._data).segments
        updated_records = replace_gap_scan_records(self.workspace.gap_records, records, current)
        if self.workspace.gap_records != updated_records:
            self.workspace.dirty = True
        self.workspace.set_gap_review_state(updated_records, scan_rows=rows)
        if rows:
            self.task_progress.finish(self.tr(f"漏句复查完成，共发现 {len(rows)} 处空档候选"))
            self._set_queue_filter("missing")
            InfoBar.success(
                self.tr("漏句扫描完成"),
                self.tr(f"发现 {len(rows)} 处疑似漏句，已汇入「漏句候选」清单（可试听并用中文对比）"),
                duration=4000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        else:
            self.task_progress.finish(self.tr("漏句复查完成，未发现明显漏句"))
            InfoBar.success(
                self.tr("未发现漏句"),
                self.tr("未检测到持续人声与字幕空档重合"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    @pyqtSlot(str)
    def _on_gap_scan_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("漏句复查失败"), message)

    def _report_local_error(self, title: str, message: str, *, duration: int = 8000) -> None:
        self.task_progress.fail(title)
        self._set_persistent_error(title, message)
        InfoBar.error(title, message, duration=duration, parent=self)

    def _on_gap_review_changed(self) -> None:
        report = self.workspace.shadow_report
        if report is not None:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence, self.workspace.gap_records, audio_hash=getattr(report, "audio_hash", ""),
            )
        self._refresh_queue()

    def _fill_gap_candidate(self, which: str) -> None:
        item = self._selected_item
        if item is None or item.source != "gap":
            return
        text = item.candidate_a_text if which == "whisper" else item.candidate_b_text
        if text:
            self.gap_text_edit.setText(text)

    def _accept_selected_gap(self, *, translate_after: bool) -> None:
        item = self._selected_item
        if item is None or item.source != "gap" or self.is_processing:
            return
        text = self.gap_text_edit.text().strip()
        if not text:
            InfoBar.warning(self.tr("漏句文本为空"), self.tr("请先采用 Whisper / Qwen 候选或输入原文"), duration=3000, parent=self)
            return
        self._commit_subtitle_editor()
        cue = item.raw_ref
        gap_id = item.gap_id or getattr(cue, "gap_id", "")
        inserted_idx, seg_id = self.review_service.accept_gap_cue(
            cue=cue,
            text=text,
            start_ms=item.start_ms,
            end_ms=item.end_ms,
            gap_id=gap_id,
        )
        if inserted_idx >= 0:
            self.locate_subtitle_at(item.start_ms, seg_id, row_hint=inserted_idx)
        if translate_after and inserted_idx >= 0:
            self.retranslate_selected_rows([inserted_idx])
        else:
            self.status_label.setText(self.tr("已加入漏句原文，可按 Ctrl+R 补翻或继续核查"))
            InfoBar.success(self.tr("已加入漏句"), self.tr("已按时间轴插入字幕表"), duration=2500, parent=self)

    def refresh_shadow_diagnostics(self, *, notify_if_missing: bool = True) -> None:
        """Request a read-only refresh without blocking the editor."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            if notify_if_missing:
                InfoBar.warning(self.tr("异常核查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        self._notify_shadow |= notify_if_missing
        self._shadow_jobs.request(force=True)

    def _on_shadow_result(self, shadow, error):
        notify, self._notify_shadow = self._notify_shadow, False
        if self._is_tab_sleeping() or not notify:
            return
        if error:
            InfoBar.warning(self.tr("异常核查"), error, parent=self)
            return
        if not shadow.has_reliable_evidence or shadow.report is None:
            InfoBar.info(
                self.tr("异常核查"),
                self.tr("当前字幕暂无词级 ASR 证据（例如外部导入的 SRT），仍可使用「漏句复查」「重听」和译文复核"),
                duration=4000, parent=self,
            )
            self._refresh_queue()
            return
        InfoBar.success(
            self.tr("异常核查已刷新"),
            self.tr(f"已加载 {shadow.evidence_count} 条诊断记录（已自动按风险分级并折叠低风险项）"),
            duration=3500, position=InfoBarPosition.TOP, parent=self,
        )

    def open_shadow_verifier_dialog(self) -> None:
        if not self.is_processing:
            self.dialog_coordinator.open_shadow_verifier_dialog(on_locate=self.locate_subtitle_at)

    # ------------------------------------------------------------------ Row operations

    def _current_row(self) -> int:
        idx = self.subtitle_table.currentIndex()
        return idx.row() if idx.isValid() else -1

    def locate_subtitle_at(self, start_ms: int, segment_id: str = "", *, row_hint: int = -1) -> int:
        keys = list(self.model._data.keys())
        if not keys:
            return -1
        target_row = row_hint if 0 <= row_hint < len(keys) else -1
        if target_row < 0 and segment_id:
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
        index = self.model.index(target_row, 3 if self.model._data[keys[target_row]].get("translated_subtitle") else 2)
        self.subtitle_table.setCurrentIndex(index)
        self.subtitle_table.selectRow(target_row)
        self.subtitle_table.scrollTo(index, QAbstractItemView.PositionAtCenter)
        return target_row

    def _adopt_selected_item_correction(self) -> None:
        self._apply_selected_row_action(self.adopt_corrected_rows)

    def _reject_selected_item_correction(self) -> None:
        self._apply_selected_row_action(self.reject_corrected_rows)

    def _clear_selected_item_note(self) -> None:
        self._apply_selected_row_action(self.clear_review_notes_rows)

    def _retranscribe_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.retranscribe_selected_rows)

    def _retranscribe_neighbor_rows(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing or self._editable_item_row(item) is None:
            return
        r = item.row_index
        rows = [idx for idx in (r - 1, r, r + 1) if 0 <= idx < self.model.rowCount()]
        if rows:
            self.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=False)

    def _ignore_selected_item_row(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing or self._editable_item_row(item) is None:
            return
        keys = [item.dismissal_key or item.item_id] if item.source == "verifier" else []
        self.mark_rows_ignored([item.row_index], dismissals=keys)

    def _flag_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.flag_rows_uncertain)

    def _retranslate_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.retranslate_selected_rows)

    def _delete_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.delete_selected_rows)

    def mark_rows_ignored(self, rows, *, dismissals=()) -> int:
        """Mark rows as non-translated / onomatopoeia so they stay hidden in exported subtitles."""
        if self.is_processing:
            return 0
        self._commit_subtitle_editor()
        changed = self.edit_service.mark_ignored(rows, dismissals=dismissals)
        if changed:
            InfoBar.success(
                self.tr("已标为免译/拟声"),
                self.tr(f"导出时跳过 {changed} 行，保留原译文 · Ctrl+Z 可撤销"),
                duration=2500, parent=self,
            )
        return changed

    def _vocal_loop_rows(self) -> List[int]:
        return [
            row for seg in ASRData.from_json(self.model._data).segments
            if is_untranslated_vocal_loop(seg)
            and (row := self.workspace.row_index_for_segment(seg.segment_id)) >= 0
        ]

    def ignore_vocal_loops(self) -> None:
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        rows = self._vocal_loop_rows()
        if rows:
            self.mark_rows_ignored(rows)
        else:
            InfoBar.info(self.tr("没有待处理的重复拟声"), "", duration=2500, parent=self)

    def flag_rows_uncertain(self, rows) -> int:
        """Pin rows into the high-priority review queue for later handling or batch re-listening."""
        if self.is_processing:
            return 0
        self._commit_subtitle_editor()
        flag_note = self.tr("人工试听存疑：原声与当前字幕不符，待进一步核对")
        changed: List[int] = []
        for row in sorted(set(rows)):
            seg = self.model._data.get(str(row + 1))
            if not seg:
                continue
            seg["review_status"] = "pending"
            seg["edit_origin"] = "user_edited"
            existing = [line for line in (seg.get("translation_note") or "").splitlines() if line.strip()]
            if flag_note not in existing:
                existing.append(flag_note)
            seg["translation_note"] = "\n".join(existing)
            sid = seg.get("segment_id") or str(row + 1)
            row_key = str(row + 1)
            reopen = {
                f"tr-note:{sid}", f"tr-note:{row_key}",
                f"tr-corr:{sid}", f"tr-corr:{row_key}",
                f"tr-fail:{sid}", f"tr-fail:{row_key}",
                f"heur-halluc:{sid}", f"heur-dense:{sid}", f"heur-sparse:{sid}",
                *(it.item_id for it in self._all_items if it.row_index == row),
            }
            dismissals = self.workspace.dismissed_review_ids
            dismissals.difference_update(key for key in dismissals.copy() if key.partition("@")[0] in reopen)
            for iid in reopen:
                self.workspace.agent_advisories.pop(iid, None)
            changed.append(row)
        if changed:
            self.model.dataChanged.emit(
                self.model.index(min(changed), 0),
                self.model.index(max(changed), 3),
            )
            InfoBar.info(
                self.tr("已标为待核对"),
                self.tr(f"已将 {len(changed)} 行固定到「高优先必看」，稍后可点击「批量重听」统一处理"),
                duration=2500,
                parent=self,
            )
        return len(changed)

    def start_inline_multipass_relisten(self, *, deep_whisper: bool = False) -> None:
        """Inline local re-listen: fast warm Qwen-only by default, or deep Whisper+wide fallback."""
        item = self._selected_item
        if item is None or self.is_processing:
            return
        self._commit_subtitle_editor()
        if item.region_members:
            rows = item.live_region_rows(self.model._data)
            if rows:
                self.retranscribe_selected_rows(rows, multipass_mode=True, deep_whisper=deep_whisper)
            return
        row_seg = self._editable_item_row(item)
        if row_seg is None:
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
        self.stop_audition()
        row_idx = item.row_index
        key = str(row_idx + 1)
        orig = str(row_seg.get("original_subtitle") or "")
        rows_payload = [(row_idx, key, int(row_seg["start_time"]), int(row_seg["end_time"]), orig)]
        snapshot = deepcopy(self.model._data)
        self.workspace.audition_media_path = media
        target_key = self._multipass_key(row_idx)
        if target_key is None:
            return
        self.task_progress.begin(
            self.tr(f"正在深度补听第 {row_idx + 1} 行（Whisper + Qwen + 扩窗）…")
            if deep_whisper
            else self.tr(f"正在千问快听第 {row_idx + 1} 行（常驻单模）…")
        )
        try:
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            sub_cfg = TaskFactory.create_subtitle_task(
                file_path=self.workspace.subtitle_path or "subtitle.srt"
            ).subtitle_config
            audio = resolve_project_audio(self.workspace.subtitle_path, media)
            audio_signature = self.project_service.relisten_audio_signature(media)
            worker = MultiPassRetranscribeThread(
                audio.path if audio else media,
                rows_payload,
                config,
                subtitle_rows=snapshot,
                subtitle_config=sub_cfg,
                custom_prompt=self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
                include_merged=False,
                include_wide=deep_whisper,
                auto_chinese_gloss=False,
                target_language=self.workspace.effective_target_language() or "简体中文",
                qwen_only=not deep_whisper,
            )
            self._multipass_target = (row_idx, target_key, "multipass_dual" if deep_whisper else QWEN_FAST_MODE)
            self._multipass_audio_signature = audio_signature
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_multipass_finished)
            worker.error.connect(self._on_multipass_error)
            worker.cancelled.connect(self._on_multipass_cancelled)
            self._start_local_worker(worker)
        except Exception as error:
            self._multipass_target = None
            self._multipass_audio_signature = None
            self._report_local_error(self.tr("重听失败"), str(error))

    @pyqtSlot(int, str)
    def _on_multipass_progress(self, percent: int, message: str) -> None:
        if self._is_current_operation() and not self._local_worker.cancel_token.event.is_set():
            self.task_progress.update_progress(percent, message)

    @pyqtSlot()
    def _on_multipass_cancelled(self) -> None:
        if self._is_current_operation():
            self._multipass_target = None
            self._multipass_audio_signature = None
            self._finish_local_worker()

    @pyqtSlot(list)
    def _on_multipass_finished(self, results: list) -> None:
        if not self._is_current_operation():
            return
        target = self._multipass_target
        audio_signature = self._multipass_audio_signature
        self._multipass_target = None
        self._multipass_audio_signature = None
        if not self._finish_local_worker():
            return
        if not results:
            self.task_progress.finish(self.tr("重听完成，未返回结果"))
            return
        mp = results[0]
        if target is not None and isinstance(mp, MultiPassRowResult) and mp.decode_succeeded:
            row_idx, key = target[0], target[1]
            save_mode = target[2] if len(target) >= 3 else QWEN_FAST_MODE
            if key == self._multipass_key(row_idx):
                mp = with_verification_spans(
                    mp, self.project_service.relisten_verification_spans(self.workspace.audition_media_path),
                )
                self._multipass_cache[row_idx] = (key, mp)
                self.project_service.save_relisten_results(
                    [mp],
                    mode=save_mode,
                    media_path=self.workspace.audition_media_path,
                    audio_signature=audio_signature,
                )
        note = getattr(mp, "status_note", "完成")
        self.task_progress.finish(self.tr(f"重听完成：{note}"))
        self._update_inspector(self._selected_item, keep_gap_text=True)

    def _preview_timed_advice(self, iid):
        from app.core.subtitle_processor.review_delivery import timed_suggestion
        advice = self.workspace.agent_advisories.get(iid)
        if not advice or self.is_processing:
            return
        def validate():
            self._check_agent_scope(advice["project_id"], advice["target_language"])
            entry = deepcopy(advice["manifest_item"])
            validate_agent_manifest_items([entry], pack_dir=Path(advice["pack_dir"]))
            keys = {it.item_id: it.dismissal_key for it in self.review_service.build_queue() if not it.is_dismissed}
            if (not advice.get("audio_listened") or not entry.get("audio_clip") or not entry.get("review_with_audio")
                    or not agent_alerts_match(entry, keys)
                    or entry.get("review_context_hash") != review_context_hash(self.workspace.active_project_context)):
                raise ValueError("原声或核查依据已变化，请重新导出复核包")
            data = self.model._data
            key = agent_live_row_key(data, agent_row_keys(data), entry)
            if advice["suggestion"]["kind"] != "insert" and (
                    not key or is_row_protected_from_agent(data[key]) or data[key].get("review_status") == "ignored"):
                raise ValueError("原字幕已变化或受保护")
            return key, timed_suggestion(entry, advice["suggestion"], data.values())
        try:
            key, cues = validate()
            preview = "\n".join(f"{s/1000:.3f}–{e/1000:.3f} 秒　{text}" for s, e, text in cues)
            prompt = QMessageBox(self)
            prompt.setWindowTitle(self.tr("预览时间轴建议"))
            prompt.setTextFormat(Qt.PlainText)
            target = f"替换第 {key} 行" if key else "在空档插入字幕"
            prompt.setText(f"{target}，新字幕需补翻。可撤销。\n\n{preview}")
            prompt.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            prompt.setDefaultButton(QMessageBox.No)
            if prompt.exec_() != QMessageBox.Yes or self.is_processing or self.workspace.agent_advisories.get(iid) != advice:
                return
            if validate() != (key, cues):
                raise ValueError("字幕已变化，请重新预览")
            with self.edit_service.record_edit(structural=True, advisory_id=iid):
                if key:
                    self.edit_service.replace_row_with_split_cues(int(key) - 1, cues, allow_retime=True)
                else:
                    self.edit_service.insert_reviewed_cues(cues)
            self._refresh_queue()
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self._report_local_error(self.tr("时间轴建议未应用"), str(exc))

    def start_auto_split_selected_cue(self) -> None:
        """Auto-split the selected overlong cue along pauses and transcribe sub-cues with local ASR."""
        item = self._selected_item
        if item is None or self.is_processing:
            return
        self._commit_subtitle_editor()
        row_seg = self._editable_item_row(item)
        if row_seg is None:
            return
        start_ms = int(row_seg.get("start_time", 0))
        end_ms = int(row_seg.get("end_time", 0))
        if end_ms - start_ms < 2000:
            InfoBar.info(self.tr("智能拆句"), self.tr("当前行不足 2 秒，无需自动拆分"), duration=2500, parent=self)
            return
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再使用智能拆句"),
                duration=4000,
                parent=self,
            )
            return
        self.stop_audition()
        row_idx = item.row_index
        if row_seg.get("review_status") in ("ignored", "frozen"):
            InfoBar.info(self.tr("智能拆句"), self.tr("请先解除冻结或免译状态"), parent=self)
            return
        self._split_audio_signature = self.project_service.relisten_audio_signature(media)
        self._split_write_guards = self.workspace.capture_write_guards([row_idx])
        self._split_target_item_id = item.item_id
        self.task_progress.begin(self.tr(f"正在分析第 {row_idx + 1} 行语音停顿并智能拆句…"))
        try:
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            audio = resolve_project_audio(self.workspace.subtitle_path, media)
            worker = AutoSplitCueThread(
                audio.path if audio else media,
                row_idx,
                start_ms,
                end_ms,
                config,
            )
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_auto_split_finished)
            worker.error.connect(self._on_auto_split_error)
            worker.cancelled.connect(self._on_auto_split_cancelled)
            self._start_local_worker(worker)
        except Exception as error:
            self._split_write_guards = None
            self._split_target_item_id = ""
            self._report_local_error(self.tr("智能拆句失败"), str(error))

    @pyqtSlot()
    def _on_auto_split_cancelled(self) -> None:
        if self._is_current_operation():
            self._split_write_guards = None
            self._split_target_item_id = ""
            self._finish_local_worker()

    @pyqtSlot(int, list)
    def _on_auto_split_finished(self, row_index: int, split_cues: list) -> None:
        if not self._is_current_operation():
            return
        guards = self._split_write_guards
        old_item_id = self._split_target_item_id
        self._split_write_guards = None
        self._split_target_item_id = ""
        if not self._finish_local_worker():
            return
        if len(split_cues) < 2:
            self.task_progress.finish(self.tr("未检测到明显多句停顿，保持原单行"))
            InfoBar.info(
                self.tr("无需拆句"),
                self.tr("该时段内未检测到 ≥2 段独立语音停顿，请试听或手动调整时间轴"),
                duration=3500,
                parent=self,
            )
            return
        guard = (guards or {}).get(str(row_index + 1))
        live_key = self.workspace.validate_write_guard(guard, operation="auto_split_preview")[0] if guard else None
        if not live_key:
            self.task_progress.finish(self.tr("原字幕已变动，已放弃拆句"))
            return
        original = self.model._data[live_key]
        preview = "\n".join(f"{s / 1000:.2f}–{e / 1000:.2f} 秒  {text}" for s, e, text in split_cues)
        prompt = QMessageBox(self)
        prompt.setWindowTitle(self.tr("预览智能拆句"))
        prompt.setTextFormat(Qt.PlainText)
        prompt.setText(f"原文  {original.get('original_subtitle', '')}\n译文  {original.get('translated_subtitle', '')}\n\n"
                       f"{preview}\n\n替换为以上 {len(split_cues)} 行并清空原译文？可撤销。")
        prompt.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        prompt.setDefaultButton(QMessageBox.No)
        if prompt.exec_() != QMessageBox.Yes:
            self.task_progress.finish(self.tr("已保留原字幕"))
            return
        if self._split_audio_signature != self.project_service.relisten_audio_signature(self._resolve_audition_media()):
            self.task_progress.finish(self.tr("原音已变动，已放弃拆句"))
            return
        new_rows = self.edit_service.replace_row_with_split_cues(
            row_index, split_cues, write_guards=guards
        )
        if not new_rows:
            self.task_progress.finish(self.tr("目标字幕行已变动，已放弃拆句写回"))
            return
        if old_item_id:
            self.workspace.agent_advisories.pop(old_item_id, None)
        self._refresh_queue()
        self.task_progress.finish(self.tr(f"已拆分为 {len(new_rows)} 行，可点击「补翻未译行」生成译文（Ctrl+Z 可撤销）"))
        InfoBar.success(
            self.tr("智能拆句完成"),
            self.tr(f"已将第 {row_index + 1} 行自动拆分为 {len(new_rows)} 行，可点顶部「补翻未译行」一键补译"),
            duration=4000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    @pyqtSlot(str)
    def _on_auto_split_error(self, message: str) -> None:
        if not self._is_current_operation():
            return
        self._split_write_guards = None
        self._split_target_item_id = ""
        if self._finish_local_worker():
            self._report_local_error(self.tr("智能拆句失败"), message)

    @pyqtSlot(str)
    def _on_multipass_error(self, message: str) -> None:
        if not self._is_current_operation():
            return
        self._multipass_target = None
        self._multipass_audio_signature = None
        if self._finish_local_worker():
            self._report_local_error(self.tr("重听失败"), message)

    def _adopt_multipass_candidate(
        self,
        row_index: int,
        new_text: str,
        *,
        expected_key: tuple,
        retranslate: bool,
        translated_text: str = "",
    ) -> None:
        if self.is_processing or not (0 <= row_index < self.model.rowCount()):
            return
        cleaned = (new_text or "").strip()
        if not cleaned:
            return
        self._commit_subtitle_editor()
        if self._multipass_key(row_index) != expected_key:
            InfoBar.warning(self.tr("重听结果已过期"), self.tr("字幕或关联媒体已变化，请重新重听"), parent=self)
            return
        payload: dict = {"is_merged": False, "row_index": row_index, "text": cleaned}
        target_lang = self.workspace.effective_target_language() or "简体中文"
        reused_gloss = ""
        cached = self._resolve_multipass_for_row(row_index)
        candidate = cached[1].candidate_for(cleaned) if cached and cached[0] == expected_key else None
        if cached and cached[0] == expected_key:
            payload["relisten_choice"] = cached[1].choice_record(cleaned, explicit=True)
        if translated_text:
            retranslate = True
        if (candidate and candidate.reusable_gloss and translated_text.strip() == candidate.reusable_gloss
                and is_chinese_target_language(target_lang)):
            reused_gloss = candidate.reusable_gloss
            payload["translated_text"] = reused_gloss
            payload["translation_language"] = target_lang
        updated = self._apply_retranscribed_rows([payload])
        if not updated:
            return
        if reused_gloss:
            InfoBar.success(
                self.tr("已采用原文与参考译文"),
                self.tr(f"已直接更新第 {row_index + 1} 行原文及中文译文（免重译，省 1 次 API）"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        elif retranslate:
            self.retranslate_selected_rows(updated)
        else:
            InfoBar.success(
                self.tr("已采用新候选原文"),
                self.tr(f"已更新第 {row_index + 1} 行原文，可按 Ctrl+R 重新翻译"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    def _overlong_rows(self, min_ms: int = 7000) -> List[int]:
        rows: List[int] = []
        for idx in range(self.model.rowCount()):
            row = self.model._data.get(str(idx + 1))
            if (
                row
                and row.get("review_status") != "ignored"
                and int(row.get("end_time", 0)) - int(row.get("start_time", 0)) >= min_ms
            ):
                rows.append(idx)
        return rows

    def _jump_to_next_overlong_row(self) -> None:
        if self.is_processing:
            return
        rows = self._overlong_rows()
        if not rows:
            InfoBar.info(self.tr("定位超长段"), self.tr("当前没有 ≥7 秒的超长字幕行"), duration=2200, parent=self)
            return
        cur = self._selected_item.row_index if self._selected_item is not None else self._current_row()
        target = next((r for r in rows if r > cur), rows[0])
        seg = self.model._data.get(str(target + 1))
        if seg is None:
            return
        self._set_subtitle_table_visible(True)
        self.locate_subtitle_at(int(seg.get("start_time", 0)), seg.get("segment_id"), row_hint=target)
        self._on_subtitle_row_changed(self.model.index(target, 2))

    def _other_active_row_alerts(self, item: Optional[ReviewQueueItem]) -> int:
        if item is None or item.row_index < 0 or item.source in ("gap", "verification_region", "manual", "agent"):
            return 0
        rep_clones = set(self._same_cause_repetition_dismissals.values())
        return sum(
            1
            for other in self._all_items
            if not other.is_dismissed
            and other.row_index == item.row_index
            and other.item_id != item.item_id
            and other.source not in ("gap", "verification_region", "manual", "agent")
            and (other.dismissal_key or other.item_id) not in rep_clones
        )

    def _cache_status_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Tuple[bool, bool]:
        """Return `(has_qwen_fast_cache, has_legacy_only_cache)` for one subtitle row."""
        current_key = self._multipass_key(row_index, audio_signature)
        if current_key is None:
            return False, False
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return False, False
        has_fast = False
        has_other = False
        if self._persisted_relisten_cache and self._persisted_relisten_audio == current_key[-1]:
            span_key = relisten_span_key(
                int(row["start_time"]),
                int(row["end_time"]),
                str(row.get("original_subtitle") or ""),
                is_merged=False,
            )
            has_fast = bool(
                getattr(self._persisted_relisten_cache.get(f"{QWEN_FAST_MODE}|{span_key}"), "decode_succeeded", False)
            )
            has_other = any(
                getattr(self._persisted_relisten_cache.get(f"{mode}|{span_key}"), "decode_succeeded", False)
                for mode in RELISTEN_DISPLAY_MODES
                if mode != QWEN_FAST_MODE
            )
        cached = self._multipass_cache.get(row_index)
        if cached is not None and cached[0] == current_key and cached[1].decode_succeeded:
            if not has_fast and not has_other:
                has_fast = (not cached[1].whisper_text and
                            not any("Whisper" in c.source_label for c in cached[1].candidates))
                has_other = not has_fast
        return has_fast, (has_other and not has_fast)

    def _has_multipass_cache(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> bool:
        has_fast, has_legacy = self._cache_status_for_row(row_index, audio_signature)
        return has_fast or has_legacy

    def _build_batch_relisten_candidates(self):
        """Build deduplicated editable row candidates (with per-category priority) for the scope picker."""
        from app.components.row_retranscribe_dialog import (
            RELISTEN_BUCKET_ASR,
            RELISTEN_BUCKET_OTHER,
            RELISTEN_BUCKET_TRANSLATION,
            RelistenCandidateRow,
        )

        queue_items = self._selected_queue_items()
        table_selected = (
            []
            if self.subtitle_table.isHidden()
            else sorted(
                {
                    index.row()
                    for index in self.subtitle_table.selectedIndexes()
                    if 0 <= index.row() < self.model.rowCount()
                }
            )
        )
        if len(queue_items) >= 2:
            preselected = set(self._editable_rows_from_items(queue_items))
        elif len(table_selected) >= 2:
            preselected = set(table_selected)
        else:
            preselected = set()
        for item in queue_items:
            preselected.update(item.live_region_rows(self.model._data))

        from app.core.subtitle_processor.review_policy import has_relisten_evidence, relisten_skip_reason

        audio_rows = set()
        by_row: dict[int, RelistenCandidateRow] = {}
        audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)

        def _ensure_candidate(row_index: int) -> Optional[RelistenCandidateRow]:
            if row_index in by_row:
                return by_row[row_index]
            if not (0 <= row_index < self.model.rowCount()):
                return None
            key = str(row_index + 1)
            seg = self.model._data.get(key)
            if not seg:
                return None
            has_fast_cache, has_legacy_cache = self._cache_status_for_row(row_index, audio_signature)
            cand = RelistenCandidateRow(
                row_index=row_index,
                row_key=key,
                start_ms=int(seg.get("start_time", 0)),
                end_ms=int(seg.get("end_time", seg.get("start_time", 0))),
                original_text=str(seg.get("original_subtitle") or "").strip(),
                translated_text=str(seg.get("translated_subtitle") or "").strip(),
                is_ignored=str(seg.get("review_status") or "") == "ignored",
                is_cached=has_fast_cache,
                is_preselected=row_index in preselected,
                has_legacy_cache=has_legacy_cache,
            )
            by_row[row_index] = cand
            return cand

        for item in self._all_items:
            if item.is_dismissed:
                continue
            advice = self.workspace.agent_advisories.get(item.item_id, {})
            if advice.get("audio_listened") and (advice.get("action") != "needs_human"
                    or advice.get("suggestion", {}).get("kind") in ("insert", "retime", "split")):
                continue
            if item.region_members:
                for idx in item.live_region_rows(self.model._data):
                    if has_relisten_evidence(item):
                        audio_rows.add(idx)
                    cand = _ensure_candidate(idx)
                    if cand is not None and PRIORITY_ORDER.get(item.priority, 99) < PRIORITY_ORDER.get(
                        cand.category_priorities.get(RELISTEN_BUCKET_ASR), 100
                    ):
                        cand.category_priorities[RELISTEN_BUCKET_ASR] = item.priority
                        cand.category_details[RELISTEN_BUCKET_ASR] = (item.title, cand.original_text)
                continue
            if self._editable_item_row(item) is None:
                continue
            if has_relisten_evidence(item, self.model._data.get(str(item.row_index + 1))):
                audio_rows.add(item.row_index)
            cand = _ensure_candidate(item.row_index)
            if cand is None:
                continue
            if item.category == CATEGORY_TRANSLATION:
                bucket = RELISTEN_BUCKET_TRANSLATION
            elif item.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT):
                bucket = RELISTEN_BUCKET_ASR
            else:
                bucket = RELISTEN_BUCKET_OTHER

            prev_prio = cand.category_priorities.get(bucket)
            if prev_prio is None or PRIORITY_ORDER.get(item.priority, 99) < PRIORITY_ORDER.get(prev_prio, 99):
                cand.category_priorities[bucket] = item.priority
                if item.source == "translation" and item.candidate_b_text and item.candidate_b_text != item.official_text:
                    corr_diff = f"{item.official_text} → {item.candidate_b_text}"
                    preview = f"{item.translated_text} ｜ 校正：{corr_diff}" if item.translated_text else f"校正：{corr_diff}"
                else:
                    preview = item.translated_text or item.official_text or item.candidate_a_text or item.candidate_b_text or ""
                    if item.candidate_b_text and item.candidate_b_text != item.official_text:
                        preview = f"{preview} ⇄ {item.candidate_b_text}"
                cand.category_details[bucket] = (item.title, preview)

        for row_idx in sorted(preselected):
            cand = _ensure_candidate(row_idx)
            if cand is not None:
                cand.is_preselected = True

        if not by_row:
            fallback_rows = (
                self._editable_rows_from_items(queue_items)
                or table_selected[:1]
                or ([self._selected_item.row_index] if self._selected_item and self._editable_item_row(self._selected_item) is not None else [])
            )
            for row_idx in fallback_rows:
                cand = _ensure_candidate(row_idx)
                if cand is not None:
                    cand.is_preselected = True
                    preselected.add(row_idx)

        for idx, candidate in by_row.items():
            candidate.skip_reason = relisten_skip_reason(
                self.model._data[candidate.row_key], has_evidence=idx in audio_rows
            )
            if self.model._data[candidate.row_key].get("segment_id") in self.workspace.pending_audio_review:
                candidate.skip_reason = "等待裁决，可在更多工具的 Agent 复核中改为本地核查"
        return list(by_row.values()), bool(preselected)

    def open_batch_relisten_picker(self) -> None:
        """Open interactive scope/row picker so the user explicitly chooses which rows to batch re-listen."""
        if self.is_processing or not self.model._data:
            return
        candidates, has_preselected = self._build_batch_relisten_candidates()
        if not candidates:
            InfoBar.info(
                self.tr("批量重听"),
                self.tr("当前没有待重听的异常行；也可以展开全片字幕表按住 Ctrl/Shift 多选任意行后再批量重听"),
                duration=3500,
                parent=self,
            )
            return
        from app.components.row_retranscribe_dialog import BatchRelistenScopeDialog

        dialog = BatchRelistenScopeDialog(
            candidates,
            self,
            initial_filter=self._queue_filter,
            initial_high_only=self.high_priority_only_checkbox.isChecked(),
            has_preselected=has_preselected,
            has_gap_only_tab=(self._queue_filter == "missing"),
        )
        chosen_rows: List[int] = []
        try:
            if dialog.exec_():
                chosen_rows = dialog.selected_rows()
        finally:
            dialog.deleteLater()
        if chosen_rows:
            self.retranscribe_selected_rows(chosen_rows, multipass_mode=True, auto_chinese_gloss=False)

    def batch_retranscribe_rows(self, *, max_rows: Optional[int] = None) -> None:
        """Batch multi-pass re-listen for multi-selected queue/table rows or active anomalous queue rows."""
        if self.is_processing or not self.model._data:
            return
        queue_items = self._selected_queue_items()
        selected = (
            []
            if self.subtitle_table.isHidden()
            else sorted(
                set(
                    index.row()
                    for index in self.subtitle_table.selectedIndexes()
                    if 0 <= index.row() < self.model.rowCount()
                )
            )
        )
        if len(queue_items) >= 2:
            target_rows = self._editable_rows_from_items(queue_items)
        elif len(selected) >= 2:
            target_rows = list(selected)
        else:
            candidates, _ = self._build_batch_relisten_candidates()
            eligible = {c.row_index for c in candidates if not c.skip_reason and not c.is_cached}
            target_rows = list(dict.fromkeys(
                item.row_index for priority in (PRIORITY_HIGH, PRIORITY_MEDIUM)
                for item in self._visible_items
                if not item.is_dismissed and item.priority == priority and item.row_index in eligible
            ))
        if max_rows is not None:
            target_rows = target_rows[:max_rows]
        if not target_rows:
            InfoBar.info(
                self.tr("批量重听"),
                self.tr("当前没有待重听的异常行；也可以在核查清单或字幕表按住 Ctrl/Shift 多选任意行后再批量重听"),
                duration=3500,
                parent=self,
            )
            return
        self.retranscribe_selected_rows(target_rows, multipass_mode=True, auto_chinese_gloss=False)

    # ------------------------------------------------------------------ Queue Multi-Select Batch Actions

    def adopt_selected_queue_corrections(self) -> int:
        if self.is_processing:
            return 0
        rows = [
            r for r in self._editable_rows_from_items(self._selected_queue_items())
            if (self.model._data.get(str(r + 1), {}).get("corrected_text") or "").strip()
        ]
        if not rows:
            return 0
        self.adopt_corrected_rows(rows)
        return len(rows)

    def reject_selected_queue_corrections(self) -> int:
        if self.is_processing:
            return 0
        rows = [
            r for r in self._editable_rows_from_items(self._selected_queue_items())
            if (self.model._data.get(str(r + 1), {}).get("corrected_text") or "").strip()
        ]
        if not rows:
            return 0
        self.reject_corrected_rows(rows)
        return len(rows)

    def clear_selected_queue_notes(self) -> int:
        if self.is_processing:
            return 0
        rows = [
            r for r in self._editable_rows_from_items(self._selected_queue_items())
            if (self.model._data.get(str(r + 1), {}).get("translation_note") or "").strip()
        ]
        if not rows:
            return 0
        self.clear_review_notes_rows(rows)
        return len(rows)

    def retranslate_selected_queue_items(self) -> None:
        if self.is_processing:
            return
        rows = self._editable_rows_from_items(self._selected_queue_items())
        if rows:
            self.retranslate_selected_rows(rows)

    def retranscribe_selected_queue_items(self, *, max_rows: Optional[int] = None) -> None:
        if self.is_processing:
            return
        rows = self._editable_rows_from_items(self._selected_queue_items())
        if max_rows is not None:
            rows = rows[:max_rows]
        if rows:
            self.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=False)

    def ignore_selected_queue_items(self) -> int:
        if self.is_processing:
            return 0
        items = self._selected_queue_items()
        rows = self._editable_rows_from_items(items)
        if not rows:
            return 0
        verifier_keys = [
            item.dismissal_key or item.item_id
            for item in items
            if item.source == "verifier" and item.row_index in rows
        ]
        return self.mark_rows_ignored(rows, dismissals=verifier_keys)

    def dismiss_selected_queue_items(self) -> int:
        if self.is_processing:
            return 0
        items = [item for item in self._selected_queue_items() if item.source != "manual"]
        if not items:
            return 0
        keys: List[str] = []
        gaps = []
        for item in items:
            adv = self.review_service.dismiss_advisory(item.item_id)
            batch_id = str(adv.get("batch_id") or "") if adv else ""
            dismiss_key = agent_dismissal_key(item.dismissal_key or item.item_id, batch_id)
            keys.append(dismiss_key)
            rep_key = self._same_cause_repetition_dismissals.get(item.item_id)
            if rep_key and rep_key != dismiss_key and rep_key not in keys:
                keys.append(rep_key)
            if item.source == "gap" and item.gap_id:
                gaps.append((item.gap_id, item.raw_ref))
        added = self.review_service.dismiss_review_items(keys, gaps=gaps)
        if added:
            InfoBar.info(
                self.tr("已批量忽略"),
                self.tr(f"已忽略 {len(items)} 条核查记录"),
                duration=2000,
                parent=self,
            )
        return len(items)

    def delete_selected_queue_items(self) -> int:
        if self.is_processing:
            return 0
        rows = self._editable_rows_from_items(self._selected_queue_items())
        if not rows:
            return 0
        return self.delete_selected_rows(rows)

    def show_queue_context_menu(self, pos) -> None:
        if self.is_processing:
            return
        items = self._selected_queue_items()
        if not items:
            return
        rows = self._editable_rows_from_items(items)
        corr_rows = [
            r for r in rows
            if (self.model._data.get(str(r + 1), {}).get("corrected_text") or "").strip()
        ]
        note_rows = [
            r for r in rows
            if (self.model._data.get(str(r + 1), {}).get("translation_note") or "").strip()
        ]
        dismissable = [item for item in items if item.source != "manual"]
        multi = len(items) > 1
        suffix = f" ({len(rows)})" if multi and rows else ""

        menu = RoundMenu(parent=self)
        if len(items) == 1:
            aud_act = Action(FIF.VOLUME, self.tr("试听此段"))
            aud_act.triggered.connect(self._audition_selected_item)
            menu.addAction(aud_act)
            selected = items[0]
            payload = [(it.row_index, "", it.start_ms, it.end_ms, "") for it in self._all_items
                       if it.row_index >= 0 and not it.is_dismissed]
            for group in group_relisten_rows(set(payload)):
                if len(group) > 1 and any(row[0] == selected.row_index for row in group):
                    group_act = Action(FIF.VOLUME, self.tr("试听相邻疑点"))
                    group_act.triggered.connect(lambda _, a=group[0][2], b=max(row[3] for row in group): self.audition_span(a, b))
                    menu.addAction(group_act)
                    break
            menu.addSeparator()

        if corr_rows:
            adopt_act = Action(
                FIF.ACCEPT,
                self.tr(f"采用校正原文 ({len(corr_rows)})") if multi else self.tr("采用校正原文"),
            )
            adopt_act.triggered.connect(self.adopt_selected_queue_corrections)
            menu.addAction(adopt_act)

            reject_act = Action(
                FIF.CANCEL,
                self.tr(f"拒绝校正原文 ({len(corr_rows)})") if multi else self.tr("拒绝校正原文"),
            )
            reject_act.triggered.connect(self.reject_selected_queue_corrections)
            menu.addAction(reject_act)

        if note_rows:
            clear_act = Action(
                FIF.CHECKBOX,
                self.tr(f"标记为已复核 ({len(note_rows)})") if multi else self.tr("标记为已复核"),
            )
            clear_act.triggered.connect(self.clear_selected_queue_notes)
            menu.addAction(clear_act)

        if rows:
            rt_act = Action(FIF.SYNC, self.tr("重新翻译选中行") + suffix)
            rt_act.triggered.connect(self.retranslate_selected_queue_items)
            menu.addAction(rt_act)

            mp_act = Action(FIF.MICROPHONE, self.tr("千问快听选中项") + suffix)
            mp_act.triggered.connect(self.retranscribe_selected_queue_items)
            menu.addAction(mp_act)

            menu.addSeparator()

            ign_act = Action(FIF.MUTE, self.tr("标为免译/拟声") + suffix)
            ign_act.triggered.connect(self.ignore_selected_queue_items)
            menu.addAction(ign_act)

            del_act = Action(FIF.DELETE, self.tr("删除选中字幕行") + suffix)
            del_act.triggered.connect(self.delete_selected_queue_items)
            menu.addAction(del_act)

        if dismissable:
            menu.addSeparator()
            dis_act = Action(
                FIF.CLOSE,
                self.tr(f"忽略 / 保持现状 ({len(dismissable)})") if multi else self.tr("忽略 / 保持现状"),
            )
            dis_act.triggered.connect(self.dismiss_selected_queue_items)
            menu.addAction(dis_act)

        if len(self._visible_items) >= 2:
            menu.addSeparator()
            all_act = Action(FIF.CHECKBOX, self.tr("全选当前清单"))
            all_act.triggered.connect(self.queue_table.selectAll)
            menu.addAction(all_act)

        menu.exec(self.queue_table.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------ Agent Adjudication (FineSub-style)

    def _resume_local_review(self) -> None:
        count = self.review_service.resume_local_review()
        if not count:
            return
        self._refresh_queue()
        InfoBar.info(
            self.tr("已恢复本地核查"),
            self.tr(f"{count} 行已停止等待裁决，可按需重听或手动核查。已导出的文件和已应用的裁决保留。"),
            duration=4000,
            parent=self,
        )

    def _has_agent_undo(self) -> bool:
        return self.review_service.has_valid_agent_undo()

    def _invalidate_agent_undo(self, *_) -> None:
        if self.workspace.agent_undo_snapshot is not None:
            self.workspace.agent_undo_snapshot = None
            self._sync_agent_undo_controls()

    def _semantic_incomplete(self):
        report = self.workspace.semantic_report
        if report is None:
            return False
        covered, total = semantic_coverage(
            report, self.model._data.values(), self._agent_target_language(), self.workspace.active_project_context,
        )
        return covered < total

    def _semantic_readings(self, rows):
        signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        if not signature:
            return {}
        cache = self._persisted_relisten_cache if signature == self._persisted_relisten_audio else {}
        readings = {}
        for idx, row in enumerate(rows):
            if row.get("review_status") == "ignored" or row["end_time"] - row["start_time"] < 7000:
                continue
            resolved = self._resolve_multipass_for_row(idx, signature)
            alternatives = long_span_dialogue(resolved[1]) if resolved else []
            text = alternatives[0].text if alternatives else original_dialogue(row, cache)
            if text:
                readings[idx] = text
        return readings

    def start_semantic_scan(self, *, auto_listen=False) -> None:
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if not any(r.get("review_status") != "ignored" for r in self.model._data.values()):
            InfoBar.info(self.tr("AI 语义体检"), self.tr("请先加载有可审校行的字幕。"), parent=self)
            return
        self.task_progress.begin(self.tr("正在检查低频术语、假名残留和重听候选…"))
        try:
            for row in self.model._data.values():
                self.workspace.ensure_row_segment_id(row)
            rows = deepcopy(list(self.model._data.values()))
            stretched, boundary = timing_evidence(rows, getattr(self.workspace.shadow_report, "evidence", ()))
            worker = SemanticScanThread(
                previous=self.workspace.semantic_report, stretched_words=stretched,
                boundary_words=boundary, auto_listen=auto_listen,
                cache_scope=self.workspace.subtitle_path or self.workspace.agent_session_id,
                rows=rows, language=self._agent_target_language(),
                context=deepcopy(self.workspace.active_project_context),
                readings=self._semantic_readings(rows),
                config=TaskFactory.create_subtitle_task(
                    file_path=self.workspace.subtitle_path or "subtitle.srt"
                ).subtitle_config,
            )
            worker.progress.connect(self._on_agent_progress)
            worker.finished.connect(self._on_semantic_finished)
            worker.error.connect(self._on_semantic_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("体检启动失败"), str(error))

    @pyqtSlot(str)
    def _on_semantic_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("体检失败"), message)

    @pyqtSlot(object)
    def _on_semantic_finished(self, report) -> None:
        worker = self._local_worker
        if not self._finish_local_worker():
            return
        if (worker.rows != list(self.model._data.values()) or report.language != self._agent_target_language()
                or worker.context != self.workspace.active_project_context):
            self.task_progress.fail(self.tr("字幕、目标语言或项目语境已改变，请重新体检。"))
            return
        self.workspace.semantic_report = report
        self.workspace.review_metadata_dirty = True
        with QSignalBlocker(self.high_priority_only_checkbox):
            self.high_priority_only_checkbox.setChecked(False)
        self._refresh_queue()
        live = self.review_service.build_queue(scope="all") if self._queue_refresh_pending else self._all_items
        pending = sum(it.source == "semantic" and not it.is_dismissed for it in live)
        auto_listen = getattr(worker, "auto_listen", False)
        desired_filter = "semantic" if pending and not auto_listen else "all"
        if self._queue_filter != desired_filter:
            if self._queue_refresh_pending:
                self._queue_filter = desired_filter
                for name, button in self._filter_buttons.items():
                    button.setChecked(name == desired_filter)
            else:
                self._set_queue_filter(desired_filter)
        brief = self.tr(f"AI 覆盖 {report.scanned}/{report.total} 行 · {pending} 行疑点 · {report.usage_text()}")
        self.semantic_scan_btn.setToolTip(self._scan_tooltip + "\n" + self.tr("最近一次：") + brief)
        if report.warning:
            brief += self.tr("。可再次体检补扫，或直接在清单中核查")
            self.task_progress.fail(brief)
            InfoBar.warning(self.tr("AI 体检未完成"), brief + "。" + report.warning, duration=8000, parent=self)
        elif not auto_listen:
            self.task_progress.finish(brief)
        if auto_listen:
            self._start_detection_listen(brief, partial=report.scanned < report.total)

    def _gap_reading(self, start, end, signature):
        key = f"{QWEN_FAST_MODE}|{relisten_span_key(start, end, '')}"
        if signature == self._persisted_relisten_audio and key in self._persisted_relisten_cache:
            return self._persisted_relisten_cache[key]
        cached = self._auto_gap_cache.get(key)
        return cached[1] if cached and cached[0] == signature else None

    def _attach_gap_readings(self, items):
        if not (self._auto_gap_cache or self._persisted_relisten_cache):
            return
        gaps = [it for it in items if it.category == CATEGORY_MISSING and it.row_index < 0 and it.source == "verifier"]
        if not gaps:
            return
        signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        for it in gaps:
            result = self._gap_reading(it.start_ms, it.end_ms, signature)
            if not result or not result.decode_succeeded:
                continue
            text = next((c.text for c in getattr(result, "candidates", ()) if c.text and not c.risky), "")
            if text and not it.candidate_b_text:
                it.candidate_b_label, it.candidate_b_text = "千问空档候选（待试听）", text
                it.priority = PRIORITY_HIGH
            if text:
                it.plain_reason += f" 千问听到「{text}」，请确认是否属于邻句。"
            else:
                it.plain_reason += " 千问未提取到可靠对白，请按需试听。"

    def _finish_detection(self, note, partial):
        if partial:
            self.task_progress.fail(note + self.tr(" · AI 尚未覆盖全片，可再次体检补扫"))
        else:
            self.task_progress.finish(note)

    def _start_detection_listen(self, brief, *, partial):
        from app.core.subtitle_processor.review_detection import plan_audio_checks
        try:
            items = self.review_service.build_queue(scope="all")
            ws = self.workspace
            planned = plan_audio_checks(items, self.model._data, ws.pending_audio_review, ws.agent_advisories)
            if not planned:
                self._finish_detection(brief + " · 无需自动重听", partial)
                return
            media = self._resolve_audition_media()
            if not media:
                self.task_progress.fail(brief + " · 找不到原声，关联音视频后可重试")
                return
            ws.audition_media_path = media
            signature = self.project_service.relisten_audio_signature(media)
            if not signature:
                self.task_progress.fail(brief + " · 无法验证音频来源，已跳过重听")
                return
            if signature != self._persisted_relisten_audio:
                self._reload_persisted_relisten_cache(refresh_inspector=False)
            payload = []
            for target in planned:
                idx, _, start, end, _ = target
                if idx < 0:
                    cached = self._gap_reading(start, end, signature)
                    if cached and cached.decode_succeeded:
                        continue
                elif self._cache_status_for_row(idx, signature)[0]:
                    continue
                payload.append(target)
            if not payload:
                self._finish_detection(brief + f" · 已复用全部 {len(planned)} 段千问结果", partial)
                return
            self.stop_audition()
            audio = resolve_project_audio(ws.subtitle_path, media)
            worker = MultiPassRetranscribeThread(
                audio.path if audio else media, payload, TaskFactory.create_transcribe_task(media).transcribe_config,
                subtitle_rows=deepcopy(self.model._data), custom_prompt=ws.custom_prompt_text or cfg.custom_prompt_text.value,
                include_merged=False, include_wide=False, auto_chinese_gloss=False, qwen_only=True,
                target_language=self._agent_target_language(),
            )
            worker.incomplete_scan = partial
            worker.detection_source = (media, signature, deepcopy(ws.active_project_context))
            worker.detection_brief = brief + f" · 千问复用 {len(planned) - len(payload)} 段"
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_detection_listened)
            worker.error.connect(self._on_detection_listen_error)
            worker.cancelled.connect(self._finish_local_worker)
            self.task_progress.begin(self.tr(f"千问正在重听 {len(payload)} 段，仅收集候选…"))
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("体检结果已保留，千问重听未启动"), str(error))

    @pyqtSlot(str)
    def _on_detection_listen_error(self, message):
        if self._finish_local_worker():
            self._report_local_error(self.tr("体检结果已保留，千问重听失败"), message)

    @pyqtSlot(list)
    def _on_detection_listened(self, results):
        worker = self._local_worker
        if not self._finish_local_worker():
            return
        try:
            self._accept_detection_results(worker, results)
        except Exception as error:
            self._report_local_error(self.tr("体检已保留，重听结果加载失败"), str(error))

    def _accept_detection_results(self, worker, results):
        media, signature, context = worker.detection_source
        if (worker.subtitle_rows != self.model._data or media != self.workspace.audition_media_path
                or context != self.workspace.active_project_context or worker.target_language != self._agent_target_language()
                or signature != self.project_service.relisten_audio_signature(media)):
            self.task_progress.fail(self.tr("字幕、项目语境或音频已变化，已丢弃过期重听结果"))
            return
        expected = set(worker.rows_payload)
        spans = self.project_service.relisten_verification_spans(media)
        valid = []
        for mp in results:
            if not isinstance(mp, MultiPassRowResult) or not mp.decode_succeeded or mp.is_merged:
                continue
            key = (mp.row_index, mp.row_key, mp.start_ms, mp.end_ms, mp.current_text)
            if key not in expected:
                continue
            expected.remove(key)
            valid.append(with_verification_spans(mp, spans))
        saved = self.project_service.save_relisten_results(
            valid, mode=QWEN_FAST_MODE, media_path=media, audio_signature=signature,
        )
        if signature != self.project_service.relisten_audio_signature(media):
            self.task_progress.fail(self.tr("原声已变化，已丢弃过期重听结果"))
            return
        for mp in valid:
            if mp.row_index < 0:
                key = f"{QWEN_FAST_MODE}|{relisten_span_key(mp.start_ms, mp.end_ms, '')}"
                self._auto_gap_cache[key] = (signature, mp)
            else:
                self._multipass_cache[mp.row_index] = (self._multipass_key(mp.row_index, signature), mp)
        self._refresh_queue()
        note = worker.detection_brief + f" · 新听 {len(valid)} 段 · 未完成 {len(expected)} 段"
        if saved < len(valid):
            note += " · 部分结果仅本次可用"
        if expected:
            self.task_progress.fail(note)
        else:
            self._finish_detection(note, worker.incomplete_scan)

    def _agent_target_language(self) -> str:
        return self.workspace.effective_target_language() or "简体中文"

    def _sync_agent_undo_controls(self) -> None:
        self.agent_undo_action.setEnabled(self._has_agent_undo())

    def _agent_eligible_queue_items(self, items: Sequence[ReviewQueueItem]) -> List[ReviewQueueItem]:
        eligible = []
        for item in items:
            if item.is_dismissed:
                continue
            row = self._editable_item_row(item)
            if item.source == "semantic":
                if row is not None and row.get("review_status") != "ignored":
                    eligible.append(item)
            elif item.source == "gap" or (row is not None and not is_row_protected_from_agent(row, explicitly_selected=True)):
                eligible.append(item)
        return eligible

    def _agent_queue_selection(self, *, queue_only: bool = False, semantic_only: bool = False) -> Optional[Tuple[str, ...]]:
        if semantic_only:
            self._refresh_queue()
            incomplete = self._semantic_incomplete()
            items = self.review_service.build_queue(scope="all")
            return _semantic_agent_ids(items, incomplete)
        items = self._selected_queue_items()
        if queue_only or len(items) >= 2:
            return tuple(item.item_id for item in self._agent_eligible_queue_items(items))
        return None

    def _build_agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]] = None) -> dict:
        return self._agent_export_kwargs(
            selected_item_ids if selected_item_ids is not None else self._agent_queue_selection()
        )

    def _agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]], *, semantic_only=False) -> dict:
        # Legacy and newly inserted rows may not have received an ID through project loading yet.
        missing_ids = [row for row in self.model._data.values() if not row.get("segment_id")]
        for row in missing_ids:
            row["segment_id"] = new_segment_id()
        if missing_ids or (semantic_only and selected_item_ids is None):
            self._refresh_queue()

        # Select and package from one live queue. Do not reuse this snapshot across edits.
        incomplete = semantic_only and self._semantic_incomplete()
        all_items = self.review_service.build_queue(scope="all") if semantic_only else list(self._all_items)
        if semantic_only:
            self._attach_gap_readings(all_items)
        if semantic_only and selected_item_ids is None:
            selected_item_ids = _semantic_agent_ids(all_items, incomplete)
        if selected_item_ids is not None:
            wanted = set(selected_item_ids)
            all_items = [it for it in all_items if it.item_id in wanted and not it.is_dismissed]
            if semantic_only:
                context_hash = review_context_hash(self.workspace.active_project_context)
                for it in all_items:
                    it.review_with_audio = True
                    it.review_context_hash = context_hash
            else:
                all_items = self._agent_eligible_queue_items(all_items)
            selected = self._editable_rows_from_items(all_items)
            candidate_rows = sorted({it.row_index for it in all_items if it.row_index >= 0})
        else:
            selected = sorted({index.row() for index in self.subtitle_table.selectedIndexes()
                               if 0 <= index.row() < self.model.rowCount()})
            candidate_rows = selected if len(selected) >= 2 else range(self.model.rowCount())
        mp_by_row: dict[tuple[int, int, str], MultiPassRowResult] = {}
        audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        for row_idx in candidate_rows:
            resolved = self._resolve_multipass_for_row(row_idx, audio_signature)
            if resolved is None:
                continue
            _cached_key, mp = resolved
            seg = self.model._data.get(str(row_idx + 1))
            if seg:
                orig = (seg.get("original_subtitle") or "").strip()
                mp_by_row[(self.workspace.project_generation, row_idx, orig)] = mp
        return {
            "model_data": deepcopy(self.model._data),
            "all_items": all_items,
            "subtitle_path": self.workspace.subtitle_path,
            "media_path": self._resolve_audition_media(),
            "selected_rows": selected if len(selected) >= 2 else (),
            "selected_item_ids": selected_item_ids,
            "multipass_cache": mp_by_row,
            "project_generation": self.workspace.project_generation,
            "session_id": self.workspace.agent_session_id,
            "custom_prompt": self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            "target_language": self._agent_target_language(),
            "slice_audio": bool(cfg.agent_review_slice_audio.value),
            "boost_audio": bool(cfg.agent_review_boost_audio.value),
        }

    def open_agent_review_config(self) -> None:
        from app.components.agent_review_dialog import AgentReviewConfigDialog

        dlg = AgentReviewConfigDialog(self)
        try:
            dlg.exec_()
        finally:
            dlg.deleteLater()

    def _prepare_agent_export(self, *, queue_only=False, semantic_only=False):
        self._commit_subtitle_editor()
        selection = None if semantic_only else self._agent_queue_selection(queue_only=queue_only)
        kwargs = self._agent_export_kwargs(selection, semantic_only=semantic_only)
        if semantic_only:
            if not resolve_project_audio(kwargs["subtitle_path"], kwargs["media_path"]):
                InfoBar.warning(self.tr("缺少复核原声"), self.tr("请先在「更多工具」中关联原音视频。"), parent=self)
                return None
            kwargs["slice_audio"] = True
        return kwargs

    def start_agent_cli_review(self, *, queue_only: bool = False, semantic_only: bool = False) -> None:
        """Export unhandled high/medium review items and invoke configured local CLI Agent."""
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        export_kwargs = self._prepare_agent_export(queue_only=queue_only, semantic_only=semantic_only)
        if export_kwargs is None:
            return
        selected_item_ids = export_kwargs["selected_item_ids"]
        high_only = (cfg.agent_review_high_priority_only.value and selected_item_ids is None
                     and not export_kwargs["selected_rows"])
        if high_only:
            export_kwargs["all_items"] = [item for item in export_kwargs["all_items"] if item.priority == PRIORITY_HIGH]
        preview_items, _ = select_agent_review_items(
            export_kwargs["model_data"],
            export_kwargs["all_items"],
            selected_rows=export_kwargs["selected_rows"],
            selected_item_ids=selected_item_ids,
            multipass_cache=export_kwargs["multipass_cache"],
            project_generation=export_kwargs["project_generation"],
        )
        if not preview_items:
            InfoBar.info(
                self.tr("Agent 裁判"),
                self.tr("当前范围没有待裁判项目。可多选字幕行，或在 Agent 配置中调整优先级范围。"),
                duration=3500,
                parent=self,
            )
            return

        backend = str(cfg.agent_review_backend.value or "codex")
        custom_cmd = str(cfg.agent_review_custom_cmd.value or "")
        label = AGENT_BACKEND_LABELS.get(backend, backend)
        self.stop_audition()
        chunk_size = AGENT_CLI_CHUNK_SIZE
        total_chunks = (len(preview_items) + chunk_size - 1) // chunk_size
        start_msg = (
            self.tr(f"准备通过 {label} 分 {total_chunks} 批裁判 {len(preview_items)} 条核查项（每批 {chunk_size} 条）…")
            if total_chunks > 1
            else self.tr(f"准备通过 {label} 裁判 {len(preview_items)} 条核查项…")
        )
        self.task_progress.begin(start_msg)
        try:
            worker = AgentCliReviewThread(
                backend=backend,
                custom_template=custom_cmd,
                export_kwargs=export_kwargs,
            )
            worker.progress.connect(self._on_agent_progress)
            worker.finished.connect(self._on_agent_cli_finished)
            worker.error.connect(self._on_agent_error)
            worker.cancelled.connect(self._finish_local_worker)
            self.workspace.last_agent_pack_dir = None
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("Agent 裁判启动失败"), str(error))

    def export_agent_review_pack(self, *, semantic_only: bool = False) -> None:
        """Export self-contained pack (`PROMPT.md`, `manifest.json`, `clips/*.wav`) for chat Agent."""
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        export_kwargs = self._prepare_agent_export(semantic_only=semantic_only)
        if export_kwargs is None:
            return
        selected_item_ids = export_kwargs["selected_item_ids"]
        preview_items, _ = select_agent_review_items(
            export_kwargs["model_data"],
            export_kwargs["all_items"],
            selected_rows=export_kwargs["selected_rows"],
            selected_item_ids=selected_item_ids,
            multipass_cache=export_kwargs["multipass_cache"],
            project_generation=export_kwargs["project_generation"],
        )
        if not preview_items:
            InfoBar.info(
                self.tr("导出核查包"),
                self.tr("当前没有未处理的高/中优先核查项；也可在上方字幕表多选 ≥2 行后再导出"),
                duration=3500,
                parent=self,
            )
            return

        self.stop_audition()
        self.task_progress.begin(self.tr(f"正在导出 {len(preview_items)} 条核查素材与音频切片…"))
        try:
            worker = AgentPackExportThread(export_kwargs)
            worker.progress.connect(self._on_agent_progress)
            worker.finished.connect(self._on_agent_pack_exported)
            worker.error.connect(self._on_agent_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("导出核查包失败"), str(error))

    @pyqtSlot(int, str)
    def _on_agent_progress(self, percent: int, message: str) -> None:
        if self._is_current_operation() and not self._local_worker.cancel_token.event.is_set():
            self.task_progress.update_progress(percent, message)

    @pyqtSlot(object)
    def _on_agent_pack_exported(self, pack_info: AgentReviewPackInfo) -> None:
        if not self._finish_local_worker():
            return
        self.workspace.last_agent_pack_dir = str(pack_info.pack_dir)
        self.workspace.pending_audio_review.update({
            it.segment_id: dict(it.to_manifest_dict(), batch_id=pack_info.batch_id)
            for it in pack_info.items if it.review_with_audio and it.segment_id
        })
        self.workspace.review_metadata_dirty = True
        self._refresh_queue()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(pack_info.clipboard_prompt)
        self.task_progress.finish(
            self.tr(f"已导出核查包：{pack_info.item_count} 项 / {pack_info.audio_clip_count} 段音频（指令已复制）")
        )
        missing = any(it.review_with_audio and not it.audio_clip for it in pack_info.items)
        notify = InfoBar.warning if missing else InfoBar.success
        notify(
            self.tr("部分语义疑点缺少原声，只能人工复核") if missing else self.tr("核查包已导出并复制指令"),
            self.tr(
                f"已打包 {pack_info.item_count} 项（含 {pack_info.audio_clip_count} 段音频切片）至 {pack_info.pack_dir.name}。"
                "将指令粘贴到 Agent 对话中。完成后在「更多工具 → Agent 复核（可选）」导入裁决，也可改为本地核查。"
            ),
            duration=6000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    @pyqtSlot(object)
    def _on_agent_cli_finished(self, payload: tuple) -> None:
        if not self._finish_local_worker():
            return
        pack_info, bundle = payload
        self.workspace.last_agent_pack_dir = str(pack_info.pack_dir)
        try:
            self._check_agent_scope(pack_info.project_id, pack_info.target_language)
            if not pack_info.batch_id or bundle.batch_id != pack_info.batch_id:
                raise ValueError("裁决批次与本轮核查包不一致。")
            entries = [it.to_manifest_dict() for it in pack_info.items]
            validate_agent_manifest_items(entries, pack_dir=Path(pack_info.pack_dir))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("Agent 裁决未应用"), str(exc))
            return
        self._apply_agent_decision_bundle(
            entries, bundle, pack_dir=Path(pack_info.pack_dir),
            project_id=pack_info.project_id, target_language=pack_info.target_language,
        )
        if isinstance(bundle.raw_source, str) and "已保留前" in bundle.raw_source:
            InfoBar.warning(
                self.tr("Agent 分批裁判部分完成"),
                bundle.raw_source,
                duration=12000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    @pyqtSlot(str)
    def _on_agent_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("Agent 裁判未能完成"), message, duration=15000)

    def _current_agent_project_id(self) -> str:
        return agent_project_id(
            self.workspace.subtitle_path, self._resolve_audition_media(), self.workspace.agent_session_id,
        )

    def _check_agent_scope(self, project_id: str, target_language: str) -> None:
        if self._current_agent_project_id() != project_id:
            raise ValueError("核查包所属字幕项目或关联媒体与当前项目不同。")
        if target_language != self._agent_target_language():
            raise ValueError("核查包的目标语言与当前选择不同，请切回原语言或重新导出。")

    def import_agent_decisions(self, decisions_path: Optional[str] = None, *, choose_file: bool = False) -> bool:
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return False
        self._commit_subtitle_editor()
        if decisions_path:
            chosen = Path(decisions_path)
        else:
            root = default_agent_pack_dir(self.workspace.subtitle_path)
            folder = Path(self.workspace.last_agent_pack_dir) if self.workspace.last_agent_pack_dir else root
            if folder == root:
                cli_root = managed_cli_pack_root(
                    self.workspace.subtitle_path, self._resolve_audition_media(), self.workspace.agent_session_id,
                )
                folder = max(
                    (p.parent for pack_root in (root, cli_root) for p in pack_root.glob("batch-*/manifest.json")),
                    default=root,
                    key=lambda path: path.name,
                )
            chosen = folder / "decisions.json"
            if choose_file or not chosen.is_file():
                filename, _ = QFileDialog.getOpenFileName(
                    self, self.tr("选择 Agent 裁决文件 (decisions.json)"), str(folder), "JSON (*.json)"
                )
                if not filename:
                    return False
                chosen = Path(filename)
                choose_file = True

        try:
            manifest = json.loads((chosen.parent / "manifest.json").read_text(encoding="utf-8-sig"))
            if not isinstance(manifest, dict) or manifest.get("schema_version") != AGENT_PACK_SCHEMA_VERSION:
                raise ValueError("旧版或无效核查包。请重新导出并生成带批次号的裁决。")
            if "cli_run" not in manifest and decisions_path is None and not choose_file:
                raise ValueError("这份旧核查包缺少运行方式记录。请通过「更多工具 → Agent 复核（可选）→ 选择其他裁决文件」选择文件。")
            if type(manifest.get("cli_run", False)) is not bool:
                raise ValueError("核查包中的 CLI 运行标记无效。")
            self._check_agent_scope(manifest.get("project_id"), manifest.get("target_language"))
            items = manifest.get("items")
            validate_agent_manifest_items(items, pack_dir=chosen.parent)
            bundle = load_agent_decisions(chosen, require_cli_result=manifest.get("cli_run") is True)
            if bundle.batch_id != manifest.get("batch_id"):
                raise ValueError("decisions.json 与同目录 manifest.json 的批次号不一致。")
            self._apply_agent_decision_bundle(
                items, bundle, pack_dir=chosen.parent, project_id=manifest["project_id"],
                target_language=manifest["target_language"],
            )
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("Agent 裁决未应用"), str(exc))
            return False
        self.workspace.last_agent_pack_dir = str(chosen.parent)
        self._refresh_queue()
        return True

    def _apply_agent_decision_bundle(
        self,
        manifest_items: Sequence[dict],
        bundle: AgentDecisionBundle,
        *,
        pack_dir: Path,
        project_id: str,
        target_language: str,
        auto_apply_confidences: Sequence[str] = ("high",),
        allow_destructive_on_user_edited: bool = False,
        allow_protected_semantic: bool = False,
        protected_batch_ids: Optional[dict] = None,
    ) -> int:
        if not bundle.decisions:
            self.task_progress.finish(self.tr("Agent 未返回可执行裁决"))
            InfoBar.info(self.tr("Agent 裁判"), self.tr("裁决列表为空，未修改字幕"), duration=3000, parent=self)
            return 0

        current_items = self._all_items
        if any(requires_review_audio(it) for it in manifest_items):
            current_items = self.review_service.build_queue(scope="all")
        outcome = self.review_service.apply_agent_bundle(
            manifest_items,
            bundle,
            pack_dir=pack_dir,
            project_id=project_id,
            target_language=target_language,
            current_alert_keys={
                item.item_id: item.dismissal_key or item.item_id
                for item in current_items
                if item.source != "agent" and not item.is_dismissed
            },
            auto_apply_confidences=auto_apply_confidences,
            allow_destructive_on_user_edited=allow_destructive_on_user_edited,
            allow_protected_semantic=allow_protected_semantic,
            **({"protected_batch_ids": protected_batch_ids} if protected_batch_ids is not None else {}),
        )
        summary = outcome.summary
        if not outcome.applied_changes:
            if outcome.advisories_changed:
                self._invalidate_agent_undo()
            self._refresh_queue()

        self._sync_agent_undo_controls()
        brief = summary.format_brief()
        if summary.changed_count and any(requires_review_audio(it) for it in manifest_items):
            brief += self.tr("。变更行保留当前版本，请核对差异。")
        if summary.rows_needing_retranslate:
            brief += f"；另有 {len(summary.rows_needing_retranslate)} 行需补翻，可点上方「补翻未译行」"
        self.task_progress.finish(brief)
        skipped_only = bool(summary.changed_count and not summary.total_applied and not summary.advisories)
        notify = InfoBar.warning if summary.changed_count or summary.skipped_invalid else InfoBar.success
        title = "Agent 裁决已应用（支持一键撤销）" if summary.total_applied > 0 else "Agent 建议已加载"
        if summary.already_handled == len(bundle.decisions):
            title = "这批提示已处理，无需重复导入"
        notify(
            self.tr("核查依据已变化，未应用裁决" if skipped_only else title),
            brief,
            duration=5000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

        return summary.total_applied

    def _build_unlock_confirmation_summary(self, ids: Sequence[str]) -> Tuple[str, str]:
        rows = {row.get("segment_id"): (key, row) for key, row in self.model._data.items()}
        manual_cnt = 0
        lines: List[str] = []
        for iid in ids:
            adv = self.workspace.agent_advisories[iid]
            key, row = rows.get(adv.get("manifest_item", {}).get("segment_id"), ("?", {}))
            is_manual = row.get("edit_origin") in ("user_edited", "user_requested")
            if is_manual:
                manual_cnt += 1
            kind = "人工修改" if is_manual else "自动冻结"
            action_label = str(adv.get("action_label") or adv.get("action") or "")
            old_text = str(row.get("original_subtitle") or "").strip()
            new_text = str(adv.get("new_original") or adv.get("new_translation") or "").strip()
            diff_preview = ""
            if new_text and new_text != old_text:
                old_short = (old_text[:28] + "…") if len(old_text) > 29 else old_text
                new_short = (new_text[:28] + "…") if len(new_text) > 29 else new_text
                diff_preview = f"：{old_short} → {new_short}"
            lines.append(f"第 {key} 行（{kind}）  {action_label}{diff_preview}")
        frozen_cnt = len(ids) - manual_cnt
        if manual_cnt > 0 and frozen_cnt > 0:
            headline = f"将解锁并应用 {len(ids)} 条高把握原声建议：其中 {manual_cnt} 条为你手动修改过，{frozen_cnt} 条为自动冻结行。确认继续？"
        elif manual_cnt > 0:
            headline = f"将解锁并应用 {len(ids)} 条高把握原声建议（全部为你手动修改过的行）。确认继续？"
        else:
            headline = f"将解锁并应用 {len(ids)} 条自动冻结行的高把握原声建议（不包含人工手改行）。确认继续？"
        return headline, "\n".join(lines)

    def _confirm_unlockable_agent_advisories(self) -> None:
        ids = self._unlockable_agent_advisory_ids()
        if not ids:
            return
        headline, detail_text = self._build_unlock_confirmation_summary(ids)
        prompt = QMessageBox(self)
        prompt.setWindowTitle(self.tr("解锁采纳受保护建议"))
        prompt.setText(self.tr(headline))
        prompt.setInformativeText(self.tr("可展开详细信息逐行核对改前/改后内容；确认后支持整批一键撤销。"))
        prompt.setDetailedText(detail_text)
        prompt.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        prompt.setDefaultButton(QMessageBox.No)
        if prompt.exec_() == QMessageBox.Yes and ids == self._unlockable_agent_advisory_ids():
            self.adopt_unlockable_agent_advisories()

    def _unlockable_agent_advisory_ids(self) -> List[str]:
        return [
            iid
            for iid, adv in self.workspace.agent_advisories.items()
            if isinstance(adv, dict)
            and not adv.get("adoptable")
            and adv.get("can_unlock_adopt")
            and adv.get("audio_listened") is True
            and adv.get("confidence") == "high"
        ]

    def adopt_unlockable_agent_advisories(self) -> int:
        """Atomically unlock and apply all high-confidence audio-verified protected semantic advisories."""
        if self.is_processing:
            return 0
        ids = self._unlockable_agent_advisory_ids()
        if not ids:
            return 0
        self._commit_subtitle_editor()
        entries, decisions, batch_ids = [], [], {}
        try:
            for iid in ids:
                adv = self.workspace.agent_advisories[iid]
                self._check_agent_scope(adv["project_id"], adv["target_language"])
                entry = dict(adv["manifest_item"])
                pack_dir = Path(adv["pack_dir"])
                validate_agent_manifest_items([entry], pack_dir=pack_dir)
                if entry.get("item_id") != iid or not requires_review_audio(entry):
                    raise ValueError("受保护建议与原声复核记录不匹配")
                batch_ids[iid] = str(adv["batch_id"])
                entries.append(entry)
                decisions.append(AgentDecision(
                    item_id=iid, action=adv["action"], confidence="high",
                    new_original=str(adv.get("new_original") or ""),
                    new_translation=str(adv.get("new_translation") or ""),
                    reason=str(adv.get("reason") or ""),
                ))
            return self._apply_agent_decision_bundle(
                entries,
                AgentDecisionBundle(
                    decisions=decisions,
                    agent_name=str(adv.get("agent_name") or "agent"),
                    audio_listened=True,
                ),
                pack_dir=pack_dir, project_id=adv["project_id"], target_language=adv["target_language"],
                allow_destructive_on_user_edited=True, allow_protected_semantic=True,
                protected_batch_ids=batch_ids,
            )
        except (ValueError, OSError, TypeError, KeyError) as exc:
            InfoBar.warning(self.tr("未解锁受保护行"), str(exc), duration=4500, parent=self)
            return 0

    def _adopt_selected_agent_advisory(self, *, allow_protected: bool = False) -> None:
        item = self._selected_item
        if item is None or self.is_processing:
            return
        adv = self.workspace.agent_advisories.get(item.item_id)
        if not adv:
            return
        if not adv["adoptable"] and not (allow_protected and adv.get("can_unlock_adopt")):
            return
        self._commit_subtitle_editor()
        try:
            self._check_agent_scope(adv["project_id"], adv["target_language"])
            manifest_entry = dict(adv["manifest_item"])
            pack_dir = Path(adv["pack_dir"])
            validate_agent_manifest_items([manifest_entry], pack_dir=pack_dir)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("无法采纳建议"), str(exc))
            return
        decision = AgentDecision(
            item_id=item.item_id,
            action=str(adv.get("action") or "keep"),
            confidence=str(adv.get("confidence") or "medium"),
            new_original=str(adv.get("new_original") or ""),
            new_translation=str(adv.get("new_translation") or ""),
            reason=str(adv.get("reason") or ""),
        )
        bundle = AgentDecisionBundle(
            decisions=[decision],
            agent_name=str(adv.get("agent_name") or "agent"),
            batch_id=adv["batch_id"],
            audio_listened=bool(adv.get("audio_listened", False)),
        )
        self._apply_agent_decision_bundle(
            [manifest_entry],
            bundle,
            pack_dir=pack_dir,
            project_id=adv["project_id"],
            target_language=adv["target_language"],
            auto_apply_confidences=("high", "medium", "low"),
            allow_destructive_on_user_edited=True,
            allow_protected_semantic=allow_protected,
        )

    def undo_last_agent_review(self) -> bool:
        """Restore full subtitle table, gap rows, and queue state from pre-Agent snapshot."""
        if self.is_processing:
            return False
        self._commit_subtitle_editor()
        if not self.review_service.undo_last_agent_bundle():
            self._sync_agent_undo_controls()
            return False
        self._refresh_queue()
        self._sync_agent_undo_controls()
        self.task_progress.finish(self.tr("已撤销上次 Agent 批改"))
        InfoBar.success(
            self.tr("已撤销 Agent 批改"),
            self.tr("已完整恢复到应用 Agent 裁决前的字幕状态"),
            duration=3000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )
        return True

    def _editable_item_row(self, item: ReviewQueueItem) -> Optional[dict]:
        if item.row_index < 0:
            return None
        row = self.model._data.get(str(item.row_index + 1))
        if row is None:
            return None
        if item.segment_id:
            return row if row.get("segment_id") == item.segment_id else None
        if (
            row.get("start_time") == item.start_ms
            and row.get("end_time") == item.end_ms
            and (row.get("original_subtitle") or "").strip() == item.official_text
        ):
            return row
        return None

    def _apply_selected_row_action(self, action) -> None:
        item = self._selected_item
        if item is not None and not self.is_processing and self._editable_item_row(item) is not None:
            action([item.row_index])

    def _dismiss_selected_item(self) -> None:
        item = self._selected_item
        if item is None:
            return
        adv = self.review_service.dismiss_advisory(item.item_id)
        batch_id = str(adv.get("batch_id") or "") if adv else ""
        dismiss_key = agent_dismissal_key(item.dismissal_key or item.item_id, batch_id)
        rep_key = self._same_cause_repetition_dismissals.get(item.item_id)
        keys = (dismiss_key, rep_key) if (rep_key and rep_key != dismiss_key) else (dismiss_key,)
        self.review_service.dismiss_review_items(keys)

    def adopt_corrected_rows(self, rows, *, skip_high_risk: bool = False) -> None:
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        rows_list = list(rows)
        skipped = self.review_service.count_bulk_adopt_skipped(rows_list) if skip_high_risk else 0
        updated = self.review_service.adopt_corrected_rows(rows_list, skip_high_risk=skip_high_risk)
        if updated and skipped:
            InfoBar.warning(
                self.tr("已采用安全校正原文"),
                self.tr(f"已更新 {updated} 行，跳过 {skipped} 行需要单独确认的校正"),
                duration=3500,
                parent=self,
            )
        elif updated:
            InfoBar.success(self.tr("已采用校正原文"), self.tr(f"已更新 {updated} 行字幕原文"), duration=1500, parent=self)
        elif skipped:
            InfoBar.warning(
                self.tr("部分校正需要确认"),
                self.tr(f"已跳过 {skipped} 行需要单独确认的校正，请逐行核查"),
                duration=3500,
                parent=self,
            )

    def adopt_all_corrected_rows(self) -> None:
        self.adopt_corrected_rows(range(self.model.rowCount()), skip_high_risk=True)

    def reject_corrected_rows(self, rows) -> None:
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
            InfoBar.success(self.tr("已拒绝校正原文"), self.tr(f"已保留 {rejected} 行原始 ASR 文本"), duration=1500, parent=self)

    def clear_review_notes_rows(self, rows) -> None:
        if self.is_processing:
            return
        updated = self.review_service.clear_review_notes(rows)
        if updated:
            InfoBar.success(self.tr("已标记复核"), self.tr(f"已清除 {updated} 行复核提示"), duration=1500, parent=self)

    def retranslate_untranslated_rows(self) -> None:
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

    def retranslate_selected_rows(self, rows, *, resume_keys=()) -> None:
        if self.is_processing or not self.model._data:
            return
        self._commit_subtitle_editor()
        rows = self._retranslation_targets(rows)
        if not rows:
            return
        self._retranslate_applied_count = 0
        self._retranslate_rejected_count = 0
        self.task_progress.begin(self.tr(f"准备补翻 {len(rows)} 条字幕"))
        try:
            worker = RetranslateRowsThread.for_workspace(
                self.workspace, rows, self._resolve_audition_media(), resume_keys=resume_keys,
            )
            worker.progress.connect(self._on_retranslate_progress)
            worker.row_updated.connect(self._on_retranslate_row_updated)
            worker.finished.connect(self._on_retranslate_finished)
            worker.error.connect(self._on_retranslate_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("补翻失败"), str(error))

    @pyqtSlot(int, str)
    def _on_retranslate_progress(self, percent: int, message: str) -> None:
        if self._is_current_operation() and not self._local_worker.cancel_token.event.is_set():
            self.task_progress.update_progress(percent, message)

    @pyqtSlot(str, str)
    def _on_retranslate_row_updated(self, key: str, translated: str) -> None:
        if self._is_current_operation():
            if self.edit_service.apply_retranslate_result(self._local_worker, key, translated):
                self._retranslate_applied_count += 1
            else:
                self._retranslate_rejected_count += 1

    @pyqtSlot(int)
    def _on_retranslate_finished(self, count: int) -> None:
        if not self._finish_local_worker():
            return
        applied = self._retranslate_applied_count
        rejected = self._retranslate_rejected_count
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
            self.tr(f"已更新 {effective_count} 条字幕译文，请记得保存或确认合成"),
            duration=2500,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    @pyqtSlot(str)
    def _on_retranslate_error(self, error: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("补翻失败"), error)

    def retranscribe_selected_rows(
        self,
        rows=None,
        *,
        multipass_mode: bool = True,
        auto_chinese_gloss: bool = False,
        deep_whisper: bool = False,
    ) -> None:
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
        outcome = self.dialog_coordinator.open_row_retranscribe_dialog(
            rows or (),
            multipass_mode=multipass_mode,
            auto_chinese_gloss=auto_chinese_gloss,
            deep_whisper=deep_whisper,
        )
        retranslate_targets = outcome.rows_to_retranslate or outcome.applied_rows
        if outcome.should_retranslate and retranslate_targets:
            self.retranslate_selected_rows(retranslate_targets)

    def _apply_retranscribed_rows(self, replacements: List[dict], *, write_guards=None) -> List[int]:
        return self.edit_service.apply_retranscribed_rows(replacements, write_guards=write_guards)

    def insert_row_below(self, row: int) -> None:
        if self.is_processing or not 0 <= row < self.model.rowCount():
            return
        self._commit_subtitle_editor()
        inserted = self.edit_service.insert_row_below(row)
        if inserted is not None:
            new_index = self.model.index(inserted, 2)
            self.subtitle_table.setCurrentIndex(new_index)
            self.subtitle_table.edit(new_index)

    def delete_selected_rows(self, rows) -> int:
        if self.is_processing or not confirm_batch_subtitle_delete(self, rows):
            return 0
        self._commit_subtitle_editor()
        deleted = self.edit_service.delete_rows(rows)
        if deleted:
            InfoBar.success(
                self.tr("删除成功"),
                self.tr("已删除 {0} 行字幕 · Ctrl+Z 可撤销").format(deleted),
                duration=1200,
                parent=self,
            )
        return deleted

    def merge_selected_rows(self, rows) -> None:
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if self.edit_service.merge_rows(rows) is not None:
            InfoBar.success(
                self.tr("合并成功"),
                self.tr("已成功合并选中的字幕行"),
                duration=1000,
                parent=self,
            )

    # ------------------------------------------------------------------ Audio & Shortcuts

    def _resolve_audition_media(self) -> Optional[str]:
        return self.audition_controller.resolve_media()

    def _link_audition_media(self) -> None:
        self._commit_subtitle_editor()
        self.dialog_coordinator.link_media_interactive()
        self._refresh_confirm_action_text()

    def _show_missing_audio(self) -> None:
        self.shortcut_hint_label.setText(self.tr("找不到对应的原声，可右键字幕行选择「关联原音视频」"))

    def audition_span(self, start_ms: int, end_ms: int, *, row: int = -1) -> bool:
        pad_ms = 1500 if self.context_preview_checkbox.isChecked() else 300
        boost = self.boost_audio_checkbox.isChecked()
        started = self.audition_controller.play_span(
            start_ms,
            end_ms,
            row=row,
            pad_ms=pad_ms,
            boost_audio=boost,
            prompt_if_missing=True,
        )
        self._audition_row = self.audition_controller.active_row
        return started

    def _audition_selected_item(self) -> None:
        item = self._selected_item
        if item is not None:
            self.audition_span(item.start_ms, item.end_ms, row=item.row_index)
        else:
            self.audition_row()

    def audition_row(self, row: Optional[int] = None, *, toggle: bool = True) -> bool:
        if self.subtitle_table.currentIndex().column() in (0, 1):
            self._commit_subtitle_editor()
        if row is None:
            row = self._current_row()
        pad_ms = 1500 if self.context_preview_checkbox.isChecked() else 300
        boost = self.boost_audio_checkbox.isChecked()
        started = self.audition_controller.play_row(
            row,
            pad_ms=pad_ms,
            boost_audio=boost,
            toggle=toggle,
            prompt_if_missing=True,
        )
        self._audition_row = self.audition_controller.active_row
        return started

    def stop_audition(self) -> None:
        self.audition_controller.stop()

    def _on_audition_state_changed(self, state: str) -> None:
        active = state != "idle"
        self._stop_audition_shortcut.setEnabled(active)
        self.detail_audition_btn.setText(self.tr("停止试听") if active else self.tr("试听此段"))
        if active:
            self.shortcut_hint_label.setText(self.tr("正在试听  ·  按 Esc 停止"))
            muted = rgba_css(DesignTokens.text_muted())
            self.shortcut_hint_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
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

    def _on_audition_error(self, message: str) -> None:
        if self._tab_active:
            InfoBar.warning(self.tr("试听失败"), message, duration=3000, parent=self)

    def _on_shortcut_audition(self) -> None:
        if self.isVisible():
            self.audition_row()

    def _on_shortcut_save(self) -> None:
        if self.isVisible():
            self.save_current_subtitle(notify=True)

    def eventFilter(self, obj, event) -> bool:
        if (
            obj is getattr(self, "subtitle_table", None)
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and event.modifiers() == Qt.NoModifier
            and self.subtitle_table.state() != QAbstractItemView.EditingState
            and self.model.rowCount() > 0
        ):
            self.audition_row()
            return True
        if (
            obj is getattr(self, "queue_table", None)
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and event.modifiers() == Qt.NoModifier
            and self._selected_item is not None
        ):
            self._audition_selected_item()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        if event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_M:
            rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
            if len(rows) > 1:
                self.merge_selected_rows(rows)
            event.accept()
        elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_R:
            queue_rows = self._editable_rows_from_items(self._selected_queue_items())
            if self.queue_table.hasFocus():
                if queue_rows:
                    self.retranslate_selected_rows(queue_rows)
            else:
                rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
                if rows:
                    self.retranslate_selected_rows(rows)
            event.accept()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ File / Save / Synthesis

    def _commit_subtitle_editor(self) -> None:
        if self.subtitle_table.state() == QAbstractItemView.EditingState:
            for editor in self.subtitle_table.viewport().findChildren(QLineEdit, options=Qt.FindDirectChildrenOnly):
                if not editor.isHidden():
                    self.subtitle_table.commitData(editor)
                    self.subtitle_table.closeEditor(editor, QAbstractItemDelegate.NoHint)

    def on_file_select(self) -> None:
        if self.is_processing:
            return
        subtitle_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedSubtitleFormats)
        filter_str = f"{self.tr('字幕文件')} ({subtitle_formats})"
        file_path, _ = QFileDialog.getOpenFileName(self, self.tr("选择字幕文件"), "", filter_str)
        if file_path:
            self.load_subtitle_file(file_path)

    def _host_busy_reason(self, media_path=None):
        parent = self.parentWidget()
        while parent is not None:
            busy_fn = getattr(parent, "busy_reason", None)
            if callable(busy_fn):
                return busy_fn(media_path=media_path)
            parent = parent.parentWidget()
        return None

    def load_subtitle_file(
        self,
        file_path: str,
        layout=None,
        *,
        task=None,
        video_path: Optional[str] = None,
        target_language: Optional[str] = None,
        work_output_path: Optional[str] = None,
        publish_output_path: Optional[str] = None,
    ) -> bool:
        if self.is_processing:
            return False
        host_busy = self._host_busy_reason(media_path=video_path)
        if host_busy:
            InfoBar.warning(self.tr("任务处理中"), host_busy, duration=3000, parent=self)
            return False
        self._commit_subtitle_editor()
        self.stop_audition()
        try:
            self.project_service.load_subtitle_project(
                file_path,
                layout=layout,
                task=task,
                video_path=video_path,
                target_language=target_language,
                work_output_path=work_output_path,
                publish_output_path=publish_output_path,
            )
        except ProjectSwitchCancelled:
            return False
        except Exception as error:
            InfoBar.error(self.tr("导入失败"), str(error), duration=5000, parent=self)
            return False
        # project_loaded already refreshed an active editor. A hidden page will
        # load diagnostics when Home switches to it and calls on_activated().
        if not self._is_tab_sleeping():
            self._shadow_jobs.request()
        return True

    def save_current_subtitle(
        self, *, notify: bool = True, freeze_all: bool = False, publish: bool = False
    ) -> Optional[str]:
        self._commit_subtitle_editor()
        if self.is_processing or not (
            self.model._data
            or self.workspace.subtitle_path
            or (self.workspace.pending_synthesis and not self.workspace.dirty)
        ):
            return None
        target = self.project_service.resolve_save_target(publish=publish)
        if not target:
            return None
        try:
            result = self.project_service.save_project_subtitle(
                target,
                freeze_all=freeze_all,
                is_main_output=True,
                default_language=self._agent_target_language(),
            )
        except Exception as exc:
            self._report_local_error(self.tr("保存失败"), str(exc))
            return None
        self._sync_agent_undo_controls()
        self._refresh_save_state_label()
        if notify:
            InfoBar.success(self.tr("保存成功"), self.tr("字幕已保存至: ") + result.target_path, duration=2500, parent=self)
        return result.target_path

    def _refresh_after_export(self):
        self._sync_agent_undo_controls()
        self._refresh_save_state_label()

    def on_open_folder_clicked(self) -> None:
        output = self.project_service.resolve_save_target()
        source = self.workspace.subtitle_path or getattr(self.workspace.task, "subtitle_path", None)
        path = output if output and Path(output).exists() else source
        if not path:
            InfoBar.warning(self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self)
            return
        self._open_subtitle_folder(path)

    def _open_subtitle_folder(self, path: str) -> None:
        target_dir = str(Path(path).resolve().parent)
        if sys.platform == "win32":
            os.startfile(target_dir)
        elif sys.platform == "darwin":
            subprocess.run(["open", target_dir])
        else:
            subprocess.run(["xdg-open", target_dir])

    def _confirm_untranslated_rows(self) -> bool:
        return confirm_subtitle_output(self, main_output=True, finalizing=True)

    def confirm_and_proceed_to_synthesis(self) -> None:
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        if not self._confirm_untranslated_rows():
            return
        batch_file = self.workspace.batch_review_file_path
        if batch_file:
            output_path = self.save_current_subtitle(notify=False, freeze_all=True, publish=False)
            if not output_path:
                return
            self.task_progress.finish(self.tr("已保存字幕，正在返回批量队列"))
            self.batch_review_confirmed.emit(batch_file)
            return
        video_path = self._delivery_media()
        output_path = self.save_current_subtitle(notify=False, freeze_all=True, publish=True)
        if not output_path:
            return
        subtitle_only = self._is_subtitle_only_delivery(video_path)
        self.workspace.pending_synthesis = None
        if subtitle_only:
            self.review_completed.emit(self.workspace.subtitle_path or "")
            self.task_progress.finish(self.tr("字幕已确认并保存"))
            bar = InfoBar.success(
                self.tr("字幕已就绪"),
                output_path,
                duration=5000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            if isinstance(bar, QWidget):
                open_btn = TransparentPushButton(FIF.FOLDER, self.tr("打开目录"), bar)
                open_btn.clicked.connect(lambda: self._open_subtitle_folder(output_path))
                bar.addWidget(open_btn)
            return
        self.task_progress.finish(self.tr("已确认字幕"))
        if video_path:
            self.finished.emit(video_path, output_path)
        else:
            self.review_completed.emit(self.workspace.subtitle_path or "")
            InfoBar.success(self.tr("已保存字幕"), output_path, duration=3000, parent=self)

    def show_context_menu(self, pos) -> None:
        if self.is_processing:
            return
        indexes = self.subtitle_table.selectedIndexes()
        if not indexes:
            return
        rows = sorted(set(index.row() for index in indexes))
        if not rows:
            return
        menu = RoundMenu(parent=self)
        shift_action = Action(FIF.HISTORY, self.tr("平移选中行时间轴"))
        shift_action.triggered.connect(lambda: prompt_shift_subtitle_rows(self, rows))
        menu.addAction(shift_action)
        has_corrected = any(self.model._data.get(str(r + 1), {}).get("corrected_text") for r in rows)
        has_note = any(self.model._data.get(str(r + 1), {}).get("translation_note") for r in rows)

        aud_act = Action(FIF.VOLUME, self.tr("试听当前行"))
        aud_act.setShortcut("Alt+P")
        aud_act.triggered.connect(lambda: self.audition_row(rows[0]))
        menu.addAction(aud_act)

        mp_act = Action(FIF.MICROPHONE, self.tr("千问快听选中行"))
        mp_act.triggered.connect(lambda: self.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=False))
        menu.addAction(mp_act)

        link_act = Action(FIF.FOLDER, self.tr("关联原音视频"))
        link_act.setEnabled(bool(self.workspace.subtitle_path))
        link_act.triggered.connect(self._link_audition_media)
        menu.addAction(link_act)

        menu.addSeparator()

        rt_act = Action(FIF.SYNC, self.tr("重新翻译选中行"))
        rt_act.setShortcut("Ctrl+R")
        rt_act.triggered.connect(lambda: self.retranslate_selected_rows(rows))
        menu.addAction(rt_act)
        self._add_reopen_action(menu, rows)

        add_glossary_act = Action(FIF.DICTIONARY_ADD, self.tr("添加到术语表…"))
        add_glossary_act.setEnabled(bool(self.workspace.subtitle_path))
        add_glossary_act.triggered.connect(lambda: self._quick_add_term_from_row(rows[0], mode="glossary"))
        menu.addAction(add_glossary_act)

        add_dnt_act = Action(FIF.TAG, self.tr("添加到禁翻表…"))
        add_dnt_act.setEnabled(bool(self.workspace.subtitle_path))
        add_dnt_act.triggered.connect(lambda: self._quick_add_term_from_row(rows[0], mode="dnt"))
        menu.addAction(add_dnt_act)

        adopt_act = Action(FIF.ACCEPT, self.tr("采用校正原文"))
        adopt_act.setEnabled(has_corrected)
        adopt_act.triggered.connect(lambda: self.adopt_corrected_rows(rows))
        menu.addAction(adopt_act)

        reject_act = Action(FIF.CANCEL, self.tr("拒绝校正原文"))
        reject_act.setEnabled(has_corrected)
        reject_act.triggered.connect(lambda: self.reject_corrected_rows(rows))
        menu.addAction(reject_act)

        clear_act = Action(FIF.CHECKBOX, self.tr("标记为已复核"))
        clear_act.setEnabled(has_note)
        clear_act.triggered.connect(lambda: self.clear_review_notes_rows(rows))
        menu.addAction(clear_act)

        ign_act = Action(FIF.MUTE, self.tr("标为免译/拟声"))
        ign_act.triggered.connect(lambda: self.mark_rows_ignored(rows))
        menu.addAction(ign_act)

        flag_act = Action(FIF.FLAG, self.tr("标为待核对"))
        flag_act.triggered.connect(lambda: self.flag_rows_uncertain(rows))
        menu.addAction(flag_act)

        menu.addSeparator()

        merge_act = Action(FIF.LINK, self.tr("合并"))
        merge_act.setShortcut("Ctrl+M")
        merge_act.setEnabled(len(rows) > 1)
        merge_act.triggered.connect(lambda: self.merge_selected_rows(rows))
        menu.addAction(merge_act)

        ins_act = Action(FIF.ADD, self.tr("在下方插入空行"))
        ins_act.triggered.connect(lambda: self.insert_row_below(rows[-1]))
        menu.addAction(ins_act)

        del_act = Action(FIF.DELETE, self.tr("删除选中行"))
        del_act.triggered.connect(lambda: self.delete_selected_rows(rows))
        menu.addAction(del_act)

        menu.exec(self.subtitle_table.viewport().mapToGlobal(pos))

    def _open_glossary_workbench(self) -> None:
        win = self.window()
        if win is not None and hasattr(win, "open_glossary_page"):
            win.open_glossary_page()
            return
        from app.components.prompt_dialog import PromptDialog

        dlg = PromptDialog(
            self,
            subtitle_path=self.workspace.subtitle_path,
            video_path=self.project_service.resolve_media_path(persist_to_workspace=False),
            target_language=self.workspace.effective_target_language(),
        )
        if dlg.exec_() and dlg._project_ctx is not None:
            self.workspace.active_project_context = dlg._project_ctx
            self.workspace.base_prompt_text = dlg.get_prompt()
            self.workspace.auto_glossary_prompt = ""
            self.workspace.project_context_updated.emit(dlg._project_ctx)

    def _quick_add_term_from_row(self, row_index: int, *, mode: str = "glossary") -> None:
        from app.components.glossary_workbench import QuickAddTermDialog
        from app.core.subtitle_processor.translation_context import normalize_glossary_language

        sub_path = self.workspace.subtitle_path
        if not sub_path:
            return
        row_data = self.model._data.get(str(row_index + 1), {})
        initial_src = str(row_data.get("corrected_text") or row_data.get("original_subtitle") or "").strip()
        initial_tgt = str(row_data.get("translated_subtitle") or "").strip() if mode == "glossary" else ""
        dlg = QuickAddTermDialog(
            mode=mode,
            initial_source=initial_src,
            initial_target=initial_tgt,
            parent=self.window(),
        )
        if not dlg.exec_():
            return
        media_path = self.project_service.resolve_media_path(persist_to_workspace=False)
        try:
            ctx, ctx_path = ProjectTranslationContext.load(sub_path, media_path)
            loaded_rev = ctx.context_revision
            lang_key = normalize_glossary_language(self.workspace.effective_target_language()) or "简体中文"
            if mode == "glossary":
                entry = dlg.build_glossary_entry()
                cur = [
                    e for e in ctx.glossary_for_language(lang_key)
                    if not (e.source == entry.source and e.normalized_match_mode() == entry.normalized_match_mode())
                ]
                cur.append(entry)
                ctx.set_glossary_for_language(lang_key, cur)
            else:
                dnt = dlg.build_dnt_entry()
                replaced = False
                for i, existing in enumerate(ctx.do_not_translate):
                    if (
                        existing.pattern == dnt.pattern
                        and existing.normalized_match_mode() == dnt.normalized_match_mode()
                        and bool(existing.case_sensitive) == bool(dnt.case_sensitive)
                    ):
                        ctx.do_not_translate[i] = dnt
                        replaced = True
                        break
                if not replaced:
                    ctx.do_not_translate.append(dnt)
            ctx.save(
                ctx_path,
                expected_revision=loaded_rev,
                merge_background_for_language=lang_key,
                write_kind="manual",
            )
            self.workspace.active_project_context = deepcopy(ctx)
            self.workspace.base_prompt_text = ctx.compile_prompt_text(lang_key)
            self.workspace.auto_glossary_prompt = ""
            self.workspace.project_context_updated.emit(ctx)
            InfoBar.success(
                self.tr("已添加到术语表") if mode == "glossary" else self.tr("已添加到禁翻表"),
                self.tr("可在左侧「术语表」页面统一管理，或直接右键重译该行验证效果。"),
                duration=3500,
                parent=self,
            )
        except Exception as exc:
            InfoBar.error(self.tr("保存失败"), str(exc), duration=6000, parent=self)

    def focus_subtitle_row(self, row_index: int, *, term_label: str = "") -> None:
        if not (0 <= row_index < self.model.rowCount()):
            return
        if self.subtitle_table.isHidden():
            self._set_subtitle_table_visible(True)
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

    def cancel_active_operation(self) -> None:
        if self._local_worker is not None and self.workspace.is_processing_for(self):
            self._local_worker.stop()
            self.cancel_button.setEnabled(False)
            self.status_label.setText(self.tr("正在取消…"))

    def dragEnterEvent(self, event) -> None:
        event.accept() if event.mimeData().hasUrls() else event.ignore()

    def dropEvent(self, event) -> None:
        if self.is_processing:
            event.ignore()
            return
        supported = {fmt.value for fmt in SupportedSubtitleFormats}
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path) and os.path.splitext(path)[1][1:].lower() in supported:
                if self.load_subtitle_file(path):
                    InfoBar.success(
                        self.tr("导入成功"),
                        self.tr("已加载待核查字幕：") + os.path.basename(path),
                        duration=3000,
                        position=InfoBarPosition.BOTTOM,
                        parent=self,
                    )
                break
        event.accept()

    def closeEvent(self, event) -> None:
        for cfg_item, slot in (
            (cfg.soft_subtitle, self._refresh_confirm_action_text),
            (cfg.need_video, self._refresh_confirm_action_text),
            (cfg.auto_save_on_exit, self._refresh_save_state_label),
            (cfg.subtitle_layout, self._refresh_delivery_layout_button),
        ):
            try:
                cfg_item.valueChanged.disconnect(slot)
            except TypeError:
                pass
        self._shadow_jobs.stop()
        self._stop_comparison()
        if self._local_worker is not None:
            self._local_worker.stop()
            self._local_worker = None
        self.workspace.set_processing(self, False)
        if self._owns_audition_controller:
            self._audio_player.cleanup()
        super().closeEvent(event)
