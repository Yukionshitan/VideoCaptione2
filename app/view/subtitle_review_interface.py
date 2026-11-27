# -*- coding: utf-8 -*-
"""Dedicated `4 字幕核查` workbench page uniting translation review, speech gap scan,
Shadow ASR anomaly inspection, local dual-model re-listening, and read-only
Chinese-context candidate comparison for non-source-language speakers.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Optional, Sequence, Tuple

from PyQt5.QtCore import QEvent, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QFont, QKeySequence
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

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.audio_segment_player import AudioSegmentPlayer
from app.components.gap_review_dialog import GapReviewThread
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
from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.bk_asr.asr_verifier import (
    ASRVerifier,
    deduplicate_against_gap_review,
    load_project_shadow_verifier,
    save_project_shadow_verifier,
)
from app.core.bk_asr.gap_review import (
    gap_store_path,
    load_gap_store,
    replace_gap_scan_records,
    save_gap_store,
    sync_gap_records,
)
from app.core.bk_asr.row_retranscriber import MultiPassCandidate, MultiPassRowResult
from app.core.bk_asr.gap_verifier import GapReviewCue
from app.core.entities import OutputSubtitleFormatEnum, SupportedSubtitleFormats
from app.core.subtitle_media import MEDIA_SUFFIXES, find_media, remember_media
from app.core.subtitle_processor.agent_reviewer import (
    AGENT_BACKEND_LABELS,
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
from app.core.subtitle_processor.review_assistant import (
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    PRIORITY_HIGH,
    PRIORITY_LABELS,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    PRIORITY_ORDER,
    ReviewQueueItem,
    build_review_queue,
    effective_char_count,
)
from app.thread.review_threads import (
    AgentCliReviewThread,
    AgentPackExportThread,
    CompareCandidatesThread,
    MultiPassRetranscribeThread,
)
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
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
from app.core.task_factory import TaskFactory, clean_subtitle_stem
from app.core.utils.get_subtitle_style import get_subtitle_style
from app.thread.retranslate_rows_thread import RetranslateRowsThread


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


class SubtitleReviewInterface(QWidget):
    """Dedicated `4 字幕核查` workbench uniting ASR anomaly/gap checks and translation QA."""

    finished = pyqtSignal(str, str)

    def __init__(
        self,
        parent=None,
        *,
        workspace: Optional[SubtitleWorkspace] = None,
        translation_interface=None,
    ):
        super().__init__(parent)
        self.setObjectName("SubtitleReviewInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)

        self.translation_interface = translation_interface
        if workspace is None:
            model = SubtitleTableModel("")
            workspace = SubtitleWorkspace(model=model, parent=self)
            workspace.custom_prompt_text = cfg.custom_prompt_text.value
        elif workspace.model is None:
            workspace.model = SubtitleTableModel("")
        self.workspace = workspace
        self.model: SubtitleTableModel = workspace.model

        self._queue_filter = "all"
        self._queue_refresh_pending = False
        self._syncing_selection = False
        self._all_items: List[ReviewQueueItem] = []
        self._visible_items: List[ReviewQueueItem] = []
        self._selected_item: Optional[ReviewQueueItem] = None
        self._compare_cache: dict[str, tuple[tuple, str]] = {}
        self._compare_request: Optional[tuple[str, tuple, str, str]] = None
        self._multipass_cache: dict[int, tuple[tuple, MultiPassRowResult]] = {}
        self._multipass_target: Optional[tuple[int, tuple]] = None
        self._audition_row = -1
        self._local_worker: Optional[
            GapReviewThread
            | RetranslateRowsThread
            | MultiPassRetranscribeThread
            | AgentCliReviewThread
            | AgentPackExportThread
        ] = None
        self._operation_generation = -1
        self._compare_worker: Optional[CompareCandidatesThread] = None
        self._loaded_verifier_path: Optional[str] = None
        self._audio_player = AudioSegmentPlayer(self, prefix="caption-review-audition-")

        self._init_ui()
        self._setup_signals()
        self._sync_processing_controls()
        self._refresh_confirm_action_text()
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
            self.tr("字幕核查"),
            self.tr("结合中文译文、原声试听与双模型参考逐项核查 · 确认无误后合成视频"),
            self,
        )
        self._setup_header_actions()
        self.main_layout.addWidget(self.page_header)

        self._setup_command_bar()
        self._setup_filter_bar()
        self._setup_splitter_workspace()
        self._setup_bottom_bar()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _setup_header_actions(self) -> None:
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

    def _setup_command_bar(self) -> None:
        self.command_bar = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        bar_layout = FlowLayout(self.command_bar)
        bar_layout.setContentsMargins(8, 5, 8, 5)
        bar_layout.setHorizontalSpacing(6)
        bar_layout.setVerticalSpacing(4)

        self.open_file_button = TransparentPushButton(FIF.FOLDER_ADD, self.tr("打开"), self.command_bar)
        self.open_file_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.open_file_button, 12)
        self.open_file_button.setToolTip(self.tr("打开字幕文件直接核查 (SRT / ASS / VTT)"))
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

        self.shadow_report_button = TransparentPushButton(FIF.DOCUMENT, self.tr("完整报告"), self.command_bar)
        self.shadow_report_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.shadow_report_button, 12)
        self.shadow_report_button.setToolTip(self.tr("打开 Shadow 只读完整异常报告弹窗"))
        self.shadow_report_button.clicked.connect(self.open_shadow_verifier_dialog)
        bar_layout.addWidget(self.shadow_report_button)

        self.audition_button = SoftToggleButton(
            FIF.VOLUME, self.tr("试听"), self.command_bar, tone="accent", compact=True, checkable=False
        )
        self.audition_button.setToolTip(self.tr("试听当前选中行原声 (Space / Alt+P，Esc 停止)"))
        self.audition_button.clicked.connect(lambda: self.audition_row())
        bar_layout.addWidget(self.audition_button)

        self.retranscribe_button = TransparentPushButton(FIF.MICROPHONE, self.tr("重听"), self.command_bar)
        self.retranscribe_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.retranscribe_button, 12)
        self.retranscribe_button.setToolTip(self.tr("使用本地双模型（Whisper + Qwen3-ASR）重听选中行并对比中文"))
        self.retranscribe_button.clicked.connect(lambda: self.retranscribe_selected_rows())
        bar_layout.addWidget(self.retranscribe_button)

        self.batch_relisten_button = SoftToggleButton(
            FIF.MICROPHONE, self.tr("批量重听"), self.command_bar, tone="warning", compact=True, checkable=False
        )
        self.batch_relisten_button.setToolTip(
            self.tr("一次性多路重听多选行或当前异常队列（最多 15 行）并自动出中文参考，无需逐行重听")
        )
        self.batch_relisten_button.clicked.connect(self.batch_retranscribe_rows)
        bar_layout.addWidget(self.batch_relisten_button)

        agent_menu = RoundMenu(parent=self)
        self.agent_run_cli_action = Action(FIF.PLAY, self.tr("自动运行 Agent 裁判（高置信自动落表）"))
        self.agent_run_cli_action.triggered.connect(self.start_agent_cli_review)
        agent_menu.addAction(self.agent_run_cli_action)

        self.agent_export_pack_action = Action(FIF.SHARE, self.tr("导出核查包（给对话里的 Antigravity / Codex）"))
        self.agent_export_pack_action.triggered.connect(self.export_agent_review_pack)
        agent_menu.addAction(self.agent_export_pack_action)

        self.agent_import_decisions_action = Action(FIF.DOWNLOAD, self.tr("导入并应用裁决 (decisions.json)"))
        self.agent_import_decisions_action.triggered.connect(lambda: self.import_agent_decisions())
        agent_menu.addAction(self.agent_import_decisions_action)

        self.agent_choose_decisions_action = Action(FIF.FOLDER, self.tr("选择其他裁决文件"))
        self.agent_choose_decisions_action.triggered.connect(lambda: self.import_agent_decisions(choose_file=True))
        agent_menu.addAction(self.agent_choose_decisions_action)

        agent_menu.addSeparator()

        self.agent_undo_action = Action(FIF.HISTORY, self.tr("撤销上次 Agent 批改"))
        self.agent_undo_action.setEnabled(False)
        self.agent_undo_action.triggered.connect(self.undo_last_agent_review)
        agent_menu.addAction(self.agent_undo_action)

        self.agent_config_action = Action(FIF.SETTING, self.tr("配置 Agent 后端 (Codex / Antigravity / Claude)"))
        self.agent_config_action.triggered.connect(self.open_agent_review_config)
        agent_menu.addAction(self.agent_config_action)

        self.agent_review_button = TransparentDropDownPushButton(
            self.tr("Agent 裁判"), self.command_bar, FIF.ROBOT
        )
        self.agent_review_button.setMenu(agent_menu)
        self.agent_review_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.agent_review_button, 12)
        self.agent_review_button.setToolTip(
            self.tr("参考 FineSub：把未处理的高/中优先异常交给 Codex / Antigravity 自动裁判，高把握自动落表且支持一键撤销")
        )
        bar_layout.addWidget(self.agent_review_button)

        self.undo_agent_btn = TransparentPushButton(
            FIF.HISTORY, self.tr("撤销 Agent 批改"), self.command_bar
        )
        self.undo_agent_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.undo_agent_btn, 12)
        self.undo_agent_btn.setToolTip(self.tr("恢复到上次 Agent 自动落表前的完整字幕状态"))
        self.undo_agent_btn.clicked.connect(self.undo_last_agent_review)
        self.undo_agent_btn.hide()
        bar_layout.addWidget(self.undo_agent_btn)

        self.adopt_all_corrected_btn = TransparentPushButton(
            FIF.ACCEPT, self.tr("采纳全部校正"), self.command_bar
        )
        self.adopt_all_corrected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.adopt_all_corrected_btn, 12)
        self.adopt_all_corrected_btn.clicked.connect(self.adopt_all_corrected_rows)
        self.adopt_all_corrected_btn.hide()
        bar_layout.addWidget(self.adopt_all_corrected_btn)

        self.translate_untranslated_btn = TransparentPushButton(
            FIF.SYNC, self.tr("补翻未译行"), self.command_bar
        )
        self.translate_untranslated_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.translate_untranslated_btn, 12)
        self.translate_untranslated_btn.clicked.connect(self.retranslate_untranslated_rows)
        self.translate_untranslated_btn.hide()
        bar_layout.addWidget(self.translate_untranslated_btn)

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
        self._filter_buttons = {
            "all": self.filter_all_btn,
            "high": self.filter_high_btn,
            "translation": self.filter_translation_btn,
            "missing": self.filter_missing_btn,
            "asr": self.filter_asr_btn,
        }
        for key, btn in self._filter_buttons.items():
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            btn.clicked.connect(lambda checked, k=key: self._set_queue_filter(k))
            row.addWidget(btn)
        self.filter_all_btn.setChecked(True)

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
        self.subtitle_table.setColumnWidth(0, 124)
        self.subtitle_table.setColumnWidth(1, 114)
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
            self.tr("完成「3 字幕翻译」后会自动进入此页，也可直接拖入 SRT / ASS 文件独立核查"),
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

        # Left: unified triage queue card
        self.queue_card = SurfaceCard(self.bottom_splitter, subtle=True, radius=RADIUS_MD)
        self.queue_card.setMinimumWidth(0)
        queue_layout = QVBoxLayout(self.queue_card)
        queue_layout.setContentsMargins(10, 8, 10, 8)
        queue_layout.setSpacing(6)

        q_header = QHBoxLayout()
        q_header.setContentsMargins(0, 0, 0, 0)
        self.queue_summary_label = CaptionLabel(self.tr("待核查清单"), self.queue_card)
        self.queue_summary_label.setWordWrap(True)
        q_header.addWidget(self.queue_summary_label, 1)
        queue_layout.addLayout(q_header)

        self.queue_table = TableWidget(self.queue_card)
        self.queue_table.setColumnCount(4)
        self.queue_table.setRowCount(0)
        self.queue_table.setHorizontalHeaderLabels([
            self.tr("级别"),
            self.tr("时间"),
            self.tr("核查项"),
            self.tr("中文 / 候选摘要"),
        ])
        self.queue_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.setWordWrap(True)
        self.queue_table.verticalHeader().hide()
        qhdr = self.queue_table.horizontalHeader()
        qhdr.setSectionResizeMode(0, QHeaderView.Fixed)
        qhdr.setSectionResizeMode(1, QHeaderView.Fixed)
        qhdr.setSectionResizeMode(2, QHeaderView.Interactive)
        qhdr.setSectionResizeMode(3, QHeaderView.Stretch)
        self.queue_table.setColumnWidth(0, 86)
        self.queue_table.setColumnWidth(1, 68)
        self.queue_table.setColumnWidth(2, 140)
        apply_table_polish(self.queue_table, radius=RADIUS_MD)
        self.queue_table.currentCellChanged.connect(lambda row, *_: self._on_queue_row_selected(row))
        queue_layout.addWidget(self.queue_table, 1)
        self.bottom_splitter.addWidget(self.queue_card)

        # Right: Non-Japanese-friendly context & comparison inspector (smooth vertical scroll prevents clipping)
        self.inspector_card = SurfaceCard(self.bottom_splitter, subtle=True, radius=RADIUS_MD)
        self.inspector_card.setMinimumWidth(0)
        card_outer = QVBoxLayout(self.inspector_card)
        card_outer.setContentsMargins(0, 0, 0, 0)
        card_outer.setSpacing(0)

        self.inspector_scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self.inspector_card)
        self.inspector_scroll.setWidgetResizable(True)
        self.inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.inspector_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self.inspector_content = QWidget(self.inspector_scroll)
        ins_layout = QVBoxLayout(self.inspector_content)
        ins_layout.setContentsMargins(12, 8, 12, 8)
        ins_layout.setSpacing(4)

        self.safety_notice_label = CaptionLabel(
            self.tr("只读辅助提示：异常检测与中文对比仅作参考，不会自动改写正式字幕；模型一致不等于正确。"),
            self.inspector_content,
        )
        self.safety_notice_label.setWordWrap(True)
        ins_layout.addWidget(self.safety_notice_label)

        self.detail_title_label = BodyLabel(self.tr("选择左侧核查项查看前后中文语境与建议"), self.inspector_content)
        setFont(self.detail_title_label, 13, QFont.DemiBold)
        self.detail_title_label.setWordWrap(True)
        ins_layout.addWidget(self.detail_title_label)

        self.detail_reason_label = CaptionLabel("", self.inspector_content)
        self.detail_reason_label.setWordWrap(True)
        ins_layout.addWidget(self.detail_reason_label)

        ins_layout.addWidget(HorizontalSeparator(self.inspector_content))

        self.context_prev_label = CaptionLabel(self.tr("前一句：—"), self.inspector_content)
        self.context_prev_label.setWordWrap(True)
        self.context_curr_label = BodyLabel(self.tr("当前行：—"), self.inspector_content)
        self.context_curr_label.setWordWrap(True)
        setFont(self.context_curr_label, 12)
        self.context_next_label = CaptionLabel(self.tr("后一句：—"), self.inspector_content)
        self.context_next_label.setWordWrap(True)
        ins_layout.addWidget(self.context_prev_label)
        ins_layout.addWidget(self.context_curr_label)
        ins_layout.addWidget(self.context_next_label)

        # Inline editable gap text bar (only shown when inspecting a gap item)
        self.gap_editor_row = QWidget(self.inspector_content)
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

        # Agent medium/low-confidence advisory panel (shown only when Agent deferred this item to human)
        self.agent_advisory_panel = QFrame(self.inspector_content)
        self.agent_advisory_panel.setObjectName("ReviewAgentAdvisoryPanel")
        self.agent_advisory_panel.setAttribute(Qt.WA_StyledBackground, True)
        adv_layout = QVBoxLayout(self.agent_advisory_panel)
        adv_layout.setContentsMargins(10, 6, 10, 6)
        adv_layout.setSpacing(4)
        self.agent_advisory_title = CaptionLabel("", self.agent_advisory_panel)
        self.agent_advisory_title.setObjectName("ReviewAgentAdvisoryTitle")
        self.agent_advisory_title.setWordWrap(True)
        self.agent_advisory_body = CaptionLabel("", self.agent_advisory_panel)
        self.agent_advisory_body.setObjectName("ReviewAgentAdvisoryBody")
        self.agent_advisory_body.setWordWrap(True)
        self.agent_advisory_body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        adv_btn_row = QHBoxLayout()
        adv_btn_row.setContentsMargins(0, 2, 0, 0)
        adv_btn_row.setSpacing(6)
        self.agent_adopt_advisory_btn = PushButton(
            FIF.ACCEPT, self.tr("采纳此 Agent 建议"), self.agent_advisory_panel
        )
        self.agent_adopt_advisory_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.agent_adopt_advisory_btn, 11)
        self.agent_adopt_advisory_btn.clicked.connect(self._adopt_selected_agent_advisory)
        adv_btn_row.addWidget(self.agent_adopt_advisory_btn)
        adv_btn_row.addStretch(1)
        adv_layout.addWidget(self.agent_advisory_title)
        adv_layout.addWidget(self.agent_advisory_body)
        adv_layout.addLayout(adv_btn_row)
        self.agent_advisory_panel.hide()
        ins_layout.addWidget(self.agent_advisory_panel)

        # Chinese context comparison advisory panel (read-only)
        self.compare_box = QFrame(self.inspector_content)
        self.compare_box.setObjectName("ReviewCompareBox")
        self.compare_box.setAttribute(Qt.WA_StyledBackground, True)
        cmp_layout = QVBoxLayout(self.compare_box)
        cmp_layout.setContentsMargins(10, 6, 10, 6)
        cmp_layout.setSpacing(4)
        self.compare_result_label = CaptionLabel(
            self.tr("不懂外语？点下方「用中文对比」结合前后中文剧情查看两版大概意思。"),
            self.compare_box,
        )
        self.compare_result_label.setWordWrap(True)
        self.compare_result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cmp_layout.addWidget(self.compare_result_label)
        ins_layout.addWidget(self.compare_box)

        # Inline multi-pass local re-listen results panel (hidden until run for current row)
        self.multipass_panel = QFrame(self.inspector_content)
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
        self.context_preview_checkbox = CheckBox(self.tr("试听含前后 1.5s 语境"), self.inspector_content)
        self.context_preview_checkbox.setChecked(True)
        self.boost_audio_checkbox = CheckBox(self.tr("轻声增强"), self.inspector_content)
        self.boost_audio_checkbox.setChecked(False)
        audio_opt_row.addWidget(self.context_preview_checkbox)
        audio_opt_row.addWidget(self.boost_audio_checkbox)
        audio_opt_row.addStretch(1)
        ins_layout.addLayout(audio_opt_row)

        # Action buttons strip (FlowLayout so narrow windows wrap cleanly)
        self.detail_actions_widget = QWidget(self.inspector_content)
        act_layout = FlowLayout(self.detail_actions_widget)
        act_layout.setContentsMargins(0, 2, 0, 0)
        act_layout.setHorizontalSpacing(6)
        act_layout.setVerticalSpacing(4)

        self.detail_audition_btn = PushButton(FIF.VOLUME, self.tr("试听此段"), self.detail_actions_widget)
        self.detail_multipass_btn = PushButton(
            FIF.MICROPHONE, self.tr("不是这个意思 · 多路重听"), self.detail_actions_widget
        )
        self.detail_multipass_btn.setToolTip(
            self.tr("不弹窗：原地用标准/轻声增强/扩窗三路重听，并自动译成中文供一键采用")
        )
        self.compare_chinese_btn = PushButton(FIF.LANGUAGE, self.tr("用中文对比"), self.detail_actions_widget)
        self.gap_add_translate_btn = PushButton(FIF.SYNC, self.tr("加入并自动补翻"), self.detail_actions_widget)
        self.gap_add_only_btn = TransparentPushButton(FIF.ADD, self.tr("仅加入原文"), self.detail_actions_widget)
        self.detail_adopt_btn = PushButton(FIF.ACCEPT, self.tr("采用此校正"), self.detail_actions_widget)
        self.detail_reject_btn = TransparentPushButton(FIF.CANCEL, self.tr("拒绝此校正"), self.detail_actions_widget)
        self.detail_clear_note_btn = PushButton(FIF.CHECKBOX, self.tr("标记已复核"), self.detail_actions_widget)
        self.detail_retranslate_btn = PushButton(FIF.SYNC, self.tr("重译此行"), self.detail_actions_widget)
        self.detail_neighbor_relisten_btn = TransparentPushButton(
            FIF.LINK, self.tr("连邻行重听"), self.detail_actions_widget
        )
        self.detail_neighbor_relisten_btn.setToolTip(
            self.tr("把当前行与前后相邻行一起多路重听（适合被切碎或抢字的句子）")
        )
        self.detail_ignore_row_btn = TransparentPushButton(
            FIF.MUTE, self.tr("标为免译/拟声"), self.detail_actions_widget
        )
        self.detail_ignore_row_btn.setToolTip(
            self.tr("标为免译/拟声词，导出成品字幕时自动隐去，不再反复提示")
        )
        self.detail_flag_unsure_btn = TransparentPushButton(
            FIF.FLAG, self.tr("标为待核对"), self.detail_actions_widget
        )
        self.detail_flag_unsure_btn.setToolTip(
            self.tr("固定到「高优先必看」，稍后统一处理或批量重听")
        )
        self.detail_delete_row_btn = TransparentPushButton(
            FIF.DELETE, self.tr("删掉（幻觉/无人声）"), self.detail_actions_widget
        )
        self.detail_dismiss_btn = TransparentPushButton(FIF.CLOSE, self.tr("忽略 / 保持现状"), self.detail_actions_widget)

        for btn in (
            self.detail_audition_btn,
            self.detail_multipass_btn,
            self.compare_chinese_btn,
            self.gap_add_translate_btn,
            self.gap_add_only_btn,
            self.detail_adopt_btn,
            self.detail_reject_btn,
            self.detail_clear_note_btn,
            self.detail_retranslate_btn,
            self.detail_neighbor_relisten_btn,
            self.detail_ignore_row_btn,
            self.detail_flag_unsure_btn,
            self.detail_delete_row_btn,
            self.detail_dismiss_btn,
        ):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            setFont(btn, 12)
            act_layout.addWidget(btn)

        self.detail_audition_btn.clicked.connect(self._audition_selected_item)
        self.detail_multipass_btn.clicked.connect(self.start_inline_multipass_relisten)
        self.compare_chinese_btn.clicked.connect(self.compare_selected_item_in_chinese)
        self.gap_add_translate_btn.clicked.connect(lambda: self._accept_selected_gap(translate_after=True))
        self.gap_add_only_btn.clicked.connect(lambda: self._accept_selected_gap(translate_after=False))
        self.detail_adopt_btn.clicked.connect(self._adopt_selected_item_correction)
        self.detail_reject_btn.clicked.connect(self._reject_selected_item_correction)
        self.detail_clear_note_btn.clicked.connect(self._clear_selected_item_note)
        self.detail_retranslate_btn.clicked.connect(self._retranslate_selected_item_row)
        self.detail_neighbor_relisten_btn.clicked.connect(self._retranscribe_neighbor_rows)
        self.detail_ignore_row_btn.clicked.connect(self._ignore_selected_item_row)
        self.detail_flag_unsure_btn.clicked.connect(self._flag_selected_item_row)
        self.detail_delete_row_btn.clicked.connect(self._delete_selected_item_row)
        self.detail_dismiss_btn.clicked.connect(self._dismiss_selected_item)

        ins_layout.addWidget(self.detail_actions_widget)
        ins_layout.addStretch(1)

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

        self.shortcut_hint_label = CaptionLabel(
            self.tr("Space 试听 · Esc 停止 · Ctrl+R 补翻 · Ctrl+S 保存"),
            self.task_progress,
        )
        self.bottom_layout.addWidget(self.shortcut_hint_label)

        self.cancel_button = PushButton(self.tr("取消"), self, icon=FIF.CANCEL)
        self.cancel_button.setFixedHeight(CONTROL_HEIGHT)
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self.cancel_active_operation)
        self.bottom_layout.addWidget(self.cancel_button)

        self.main_layout.addWidget(self.task_progress)

    def _apply_theme_style(self) -> None:
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        primary = rgba_css(DesignTokens.text_primary())
        info_pal = DesignTokens.semantic("info")
        accent_pal = DesignTokens.semantic("accent")
        warn_pal = DesignTokens.semantic("warning")
        card_bg = rgba_css(DesignTokens.surface_card())
        divider = rgba_css(DesignTokens.divider())
        self.vertical_splitter.setStyleSheet(
            f"QSplitter::handle {{ background-color: {divider}; }}"
        )
        self.shortcut_hint_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.safety_notice_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.queue_summary_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.detail_reason_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.context_prev_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.context_curr_label.setStyleSheet(f"color: {primary}; font-size: 12px;")
        self.context_next_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.compare_box.setStyleSheet(
            f"#ReviewCompareBox {{"
            f"  background-color: {rgba_css(info_pal['bg'])};"
            f"  border: 1px solid {rgba_css(info_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.compare_result_label.setStyleSheet(f"color: {primary}; font-size: 12px;")
        self.agent_advisory_panel.setStyleSheet(
            f"#ReviewAgentAdvisoryPanel {{"
            f"  background-color: {rgba_css(warn_pal['bg'])};"
            f"  border: 1px solid {rgba_css(warn_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
            f"QLabel#ReviewAgentAdvisoryTitle {{ color: {rgba_css(warn_pal['text'])}; font-size: 12px; font-weight: 600; }}"
            f"QLabel#ReviewAgentAdvisoryBody {{ color: {primary}; font-size: 12px; }}"
        )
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
        self.workspace.project_loaded.connect(self._on_workspace_project_loaded)
        self.workspace.shadow_report_changed.connect(self._refresh_queue)
        self.workspace.gap_scan_changed.connect(self._on_gap_review_changed)
        self.workspace.review_state_changed.connect(self._refresh_queue)
        self.workspace.gap_scan_changed.connect(self._invalidate_agent_undo)
        self.workspace.review_state_changed.connect(self._invalidate_agent_undo)
        self.workspace.shadow_report_changed.connect(self._invalidate_agent_undo)
        self.workspace.processing_changed.connect(self._sync_processing_controls)
        self.workspace.dirty_changed.connect(lambda _: self._refresh_confirm_action_text())
        self.workspace.dirty_changed.connect(self._sync_agent_undo_controls)

        cfg.soft_subtitle.valueChanged.connect(self._refresh_confirm_action_text)
        cfg.need_video.valueChanged.connect(self._refresh_confirm_action_text)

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

    # ------------------------------------------------------------------ Lifecycle & sync

    def on_activated(self) -> None:
        """Called when the user or pipeline switches into `4 字幕核查`."""
        self.update_empty_state()
        self._refresh_confirm_action_text()
        sub_path = self.workspace.subtitle_path
        if sub_path and sub_path != self._loaded_verifier_path and self.workspace.shadow_report is None:
            self.refresh_shadow_diagnostics(notify_if_missing=False)
        else:
            self._refresh_queue()

    def _on_workspace_project_loaded(self, path: str) -> None:
        self._loaded_verifier_path = None
        self._stop_comparison()
        self._compare_cache.clear()
        self._multipass_cache.clear()
        self._multipass_target = None
        self.stop_audition()
        self.update_empty_state()
        self._refresh_confirm_action_text()
        self._sync_agent_undo_controls()
        self._refresh_queue()

    def _on_model_changed(self, *_) -> None:
        self._invalidate_agent_undo()
        self.update_empty_state()
        self.stop_audition()
        self._refresh_queue()

    def _on_model_data_changed(self, top_left, bottom_right, roles) -> None:
        self._invalidate_agent_undo()
        timing_changed = top_left.column() == 0 and bottom_right.column() == 1
        if timing_changed and top_left.row() <= self._audition_row <= bottom_right.row():
            self.stop_audition()
        if self.is_processing:
            self._queue_refresh_pending = True
            return
        self.workspace.dirty = True
        self._refresh_queue()

    def update_empty_state(self) -> None:
        self.empty_state.setVisible(self.model.rowCount() == 0)

    def _refresh_confirm_action_text(self, *_) -> None:
        soft_mode = bool(cfg.soft_subtitle.value)
        auto_video = bool(cfg.need_video.value)
        if soft_mode:
            text = self.tr("确认字幕并完成")
        elif auto_video:
            text = self.tr("确认并合成视频")
        else:
            text = self.tr("保存并前往合成")
        self.confirm_synthesis_btn.setText(text)

    def _sync_processing_controls(self, *_) -> None:
        busy = self.is_processing
        for widget in (
            self.confirm_synthesis_btn,
            self.save_button,
            self.command_bar,
            self.detail_actions_widget,
            self.multipass_panel,
            self.agent_advisory_panel,
        ):
            widget.setEnabled(not busy)
        self.subtitle_table.setEditTriggers(
            QAbstractItemView.NoEditTriggers
            if busy
            else (QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        )
        owns_operation = self.workspace.is_processing_for(self)
        self.cancel_button.setVisible(owns_operation)
        self.shortcut_hint_label.setVisible(not owns_operation)
        if not busy and self._queue_refresh_pending:
            self._refresh_queue()

    def _start_local_worker(self, worker) -> None:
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
        self._queue_filter = mode if mode in self._filter_buttons else "all"
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == self._queue_filter)
        if self._selected_item is not None and self._selected_item.source == "manual":
            self._selected_item = None
        self._populate_queue_table()

    def _refresh_queue(self) -> None:
        self._queue_refresh_pending = False
        gaps = list(self.workspace.gap_scan_rows)
        scanned_ids = {getattr(cue, "gap_id", "") for cue in gaps}
        for rec in self.workspace.gap_records:
            if (rec.get("gap_id") and rec["gap_id"] not in scanned_ids and not rec.get("linked_segment_id")
                    and rec.get("resolution", "pending") == "pending"
                    and all(type(rec.get(k)) is int for k in ("start_ms", "end_ms"))):
                gaps.append(GapReviewCue.from_record(rec))
                scanned_ids.add(rec["gap_id"])
        self._all_items = build_review_queue(
            self.model._data,
            row_errors=self.model._row_errors,
            shadow_report=self.workspace.shadow_report,
            gap_scan_rows=gaps,
            dismissed_ids=self.workspace.dismissed_review_ids,
            error_revision=self.model.row_error_revision,
        )
        self._include_agent_advisories()
        counts = self.model.review_counts()
        self.adopt_all_corrected_btn.setVisible(counts["corrected"] > 0)
        self.translate_untranslated_btn.setVisible(counts["untranslated"] > 0)
        self._populate_queue_table()

    def _include_agent_advisories(self) -> None:
        advisories = self.workspace.agent_advisories
        if not advisories:
            return
        present = {item.item_id: item for item in self._all_items}
        current_keys = {iid: item.dismissal_key or iid for iid, item in present.items()}
        by_sid = agent_row_keys(self.model._data)
        for iid, advice in list(advisories.items()):
            entry = advice["manifest_item"]
            item = present.get(iid)
            exported_key = entry.get("alert_keys", {}).get(iid)
            if (item is not None and item.is_dismissed) or not agent_alerts_match(entry, current_keys):
                advisories.pop(iid)
                continue
            if entry["source"] == "gap":
                if item is None or not agent_gap_matches(entry, item.raw_ref.to_record()):
                    advisories.pop(iid)
                continue
            key = None
            if entry.get("row_start_ms") is not None:
                key = agent_live_row_key(self.model._data, by_sid, entry)
                if key is None or is_row_protected_from_agent(self.model._data[key]):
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
        self._all_items.sort(
            key=lambda item: (
                1 if item.is_dismissed else 0,
                PRIORITY_ORDER.get(item.priority, 2),
                item.start_ms,
                item.end_ms,
                item.item_id,
            )
        )

    def _filtered_items(self) -> List[ReviewQueueItem]:
        hide_low = self.hide_low_risk_checkbox.isChecked()
        hide_dismissed = self.hide_dismissed_checkbox.isChecked()
        out: List[ReviewQueueItem] = []
        for item in self._all_items:
            if hide_dismissed and item.is_dismissed:
                continue
            if hide_low and item.is_low_risk and self._queue_filter != "high":
                continue
            if self._queue_filter == "high" and item.priority != PRIORITY_HIGH:
                continue
            elif self._queue_filter == "translation" and item.category != CATEGORY_TRANSLATION:
                continue
            elif self._queue_filter == "missing" and item.category != CATEGORY_MISSING:
                continue
            elif self._queue_filter == "asr" and item.category not in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT):
                continue
            out.append(item)
        return out

    def _populate_queue_table(self) -> None:
        active_items = [it for it in self._all_items if not it.is_dismissed]
        high_cnt = sum(1 for it in active_items if it.priority == PRIORITY_HIGH)
        tr_cnt = sum(1 for it in active_items if it.category == CATEGORY_TRANSLATION)
        miss_cnt = sum(1 for it in active_items if it.category == CATEGORY_MISSING)
        asr_cnt = sum(1 for it in active_items if it.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT))
        low_folded = sum(1 for it in active_items if it.is_low_risk)

        self.filter_all_btn.setText(self.tr(f"全部 ({len(active_items)})"))
        self.filter_high_btn.setText(self.tr(f"高优先必看 ({high_cnt})"))
        self.filter_translation_btn.setText(self.tr(f"译文与校正 ({tr_cnt})"))
        self.filter_missing_btn.setText(self.tr(f"漏句候选 ({miss_cnt})"))
        self.filter_asr_btn.setText(self.tr(f"ASR 异常 ({asr_cnt})"))

        if self.model.rowCount() == 0:
            self.queue_summary_label.setText(self.tr("待核查清单 · 请先加载字幕"))
        elif high_cnt > 0:
            fold_hint = f" · 已折叠 {low_folded} 项低风险" if (low_folded and self.hide_low_risk_checkbox.isChecked()) else ""
            self.queue_summary_label.setText(
                self.tr(f"高优先待核查 {high_cnt} 项{fold_hint}（点击条目自动定位主表并展示中文语境）")
            )
        elif active_items:
            self.queue_summary_label.setText(
                self.tr(f"无高优先异常 · 另有 {len(active_items)} 项常规/低风险提示")
            )
        else:
            self.queue_summary_label.setText(
                self.tr("当前未发现待处理异常，可点击上方「漏句复查」扫描空档或直接确认合成")
            )

        prev_item = self._selected_item
        prev_id = prev_item.item_id if prev_item else ""
        prev_manual_row = (
            prev_item.row_index
            if prev_item is not None and prev_item.source == "manual"
            else -1
        )
        items = self._filtered_items()
        self._visible_items = items
        m_font = mono_font(11)

        self.queue_table.blockSignals(True)
        try:
            self.queue_table.setRowCount(len(items))
            restore_row = -1
            for r, item in enumerate(items):
                if item.item_id == prev_id:
                    restore_row = r
                prio_cell = QTableWidgetItem(PRIORITY_LABELS.get(item.priority, item.priority))
                prio_cell.setTextAlignment(Qt.AlignCenter)
                self._apply_priority_colors(prio_cell, item.priority)
                self.queue_table.setItem(r, 0, prio_cell)

                ts_cell = QTableWidgetItem(_fmt_ms_short(item.start_ms))
                ts_cell.setFont(m_font)
                ts_cell.setTextAlignment(Qt.AlignCenter)
                self.queue_table.setItem(r, 1, ts_cell)

                title_cell = QTableWidgetItem(item.title)
                title_cell.setToolTip(item.plain_reason)
                self.queue_table.setItem(r, 2, title_cell)

                preview = item.translated_text or item.official_text or item.candidate_a_text or item.candidate_b_text or "（无文本）"
                if item.candidate_b_text and item.candidate_b_text != item.official_text:
                    preview = f"{preview}  ⇄  {item.candidate_b_text}"
                prev_cell = QTableWidgetItem(preview)
                prev_cell.setToolTip(preview)
                self.queue_table.setItem(r, 3, prev_cell)
            self.queue_table.resizeRowsToContents()
            target = restore_row if restore_row >= 0 else 0
            if items and prev_manual_row < 0:
                self.queue_table.setCurrentCell(target, 0)
        finally:
            self.queue_table.blockSignals(False)

        if prev_manual_row >= 0:
            promoted_row = next(
                (r for r, it in enumerate(items) if it.row_index == prev_manual_row),
                -1,
            )
            if promoted_row >= 0:
                self.queue_table.blockSignals(True)
                try:
                    self.queue_table.setCurrentCell(promoted_row, 0)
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

    def _on_queue_row_selected(self, row: int) -> None:
        if not (0 <= row < len(self._visible_items)):
            self._selected_item = None
            self._update_inspector(None)
            return
        item = self._visible_items[row]
        previous = self._selected_item
        self._selected_item = item
        self._syncing_selection = True
        try:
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
                "试听觉得不是字幕上的意思？直接点下方「不是这个意思 · 多路重听」，或一键删行 / 标为免译 / 标为待核对。"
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
                self.queue_table.setCurrentCell(vis_idx, 0)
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

    def _surrounding_context(self, item: ReviewQueueItem, window: int = 2) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        keys = list(self.model._data.keys())
        if not keys:
            return [], []
        if 0 <= item.row_index < len(keys):
            before_rows = range(max(0, item.row_index - window), item.row_index)
            after_rows = range(item.row_index + 1, min(len(keys), item.row_index + 1 + window))
        else:
            # Time-based neighbors (for gap items not yet in table)
            before_idxs = []
            after_idxs = []
            for idx, k in enumerate(keys):
                seg = self.model._data[k]
                if int(seg.get("start_time", 0)) <= item.start_ms:
                    before_idxs.append(idx)
                elif len(after_idxs) < window:
                    after_idxs.append(idx)
            before_rows = before_idxs[-window:]
            after_rows = after_idxs[:window]

        def _extract(indices):
            out = []
            for idx in indices:
                seg = self.model._data[keys[idx]]
                out.append((seg.get("original_subtitle") or "", seg.get("translated_subtitle") or ""))
            return out

        return _extract(before_rows), _extract(after_rows)

    @staticmethod
    def _format_context_line(prefix: str, pair: Optional[Tuple[str, str]]) -> str:
        if not pair:
            return f"{prefix}：—"
        orig, trans = pair[0].strip(), pair[1].strip()
        if trans and orig:
            return f"{prefix}：{trans}  ｜  {orig}"
        return f"{prefix}：{trans or orig or '—'}"

    def _update_inspector(self, item: Optional[ReviewQueueItem], *, keep_gap_text: bool = False) -> None:
        if item is None:
            self.detail_title_label.setText(self.tr("当前筛选下没有待核查项"))
            self.detail_reason_label.setText(
                self.tr("你可以直接点击上方字幕表任意一行试听/多路重听，或点「漏句复查」「批量重听」处理，完成后进入合成。")
            )
            self.context_prev_label.setText(self.tr("前一句：—"))
            self.context_curr_label.setText(self.tr("当前项：—"))
            self.context_next_label.setText(self.tr("后一句：—"))
            self.gap_editor_row.hide()
            self.agent_advisory_panel.hide()
            self.multipass_panel.hide()
            self.compare_box.show()
            self.compare_result_label.setText(
                self.tr("选中任意字幕行或核查项后，可点「不是这个意思 · 多路重听」或「用中文对比」辅助判断。")
            )
            for btn in (
                self.detail_audition_btn,
                self.detail_multipass_btn,
                self.compare_chinese_btn,
                self.gap_add_translate_btn,
                self.gap_add_only_btn,
                self.detail_adopt_btn,
                self.detail_reject_btn,
                self.detail_clear_note_btn,
                self.detail_retranslate_btn,
                self.detail_neighbor_relisten_btn,
                self.detail_ignore_row_btn,
                self.detail_flag_unsure_btn,
                self.detail_delete_row_btn,
                self.detail_dismiss_btn,
            ):
                btn.hide()
            return

        badge_prefix = "手动复查" if item.source == "manual" else PRIORITY_LABELS.get(item.priority, item.priority)
        self.detail_title_label.setText(
            f"[{badge_prefix}] {item.title}  ({_fmt_ms_short(item.start_ms)} – {_fmt_ms_short(item.end_ms)})"
        )
        self.detail_reason_label.setText(item.plain_reason)

        before, after = self._surrounding_context(item, window=2)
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
        row_seg = self._editable_item_row(item)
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

        comparison_key = self._comparison_key(item, before, after)
        cached = self._compare_cache.get(item.item_id)
        if self._compare_request is not None and self._compare_request[:2] == (item.item_id, comparison_key):
            self.compare_result_label.setText(self.tr("正在结合前后中文语境分析两版差异，请稍候…"))
        elif cached is not None and cached[0] == comparison_key:
            self.compare_result_label.setText(cached[1])
        else:
            has_two = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
            if has_two:
                self.compare_result_label.setText(
                    self.tr("检测到两版不同原文，点击「用中文对比」可结合前后中文剧情查看两版大概意思与倾向建议。")
                )
            elif item.official_text or item.candidate_a_text or item.candidate_b_text:
                self.compare_result_label.setText(
                    self.tr("一听就不对？点「不是这个意思 · 多路重听」直接生成带中文参考的新候选，或点「用中文看大概意思」。")
                )
            else:
                self.compare_result_label.setText(
                    self.tr("当前项暂无候选原文，可先点「试听此段」确认是否有人声。")
                )

        has_any_text = bool(item.official_text or item.candidate_a_text or item.candidate_b_text)
        has_pair = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
        self.compare_chinese_btn.setText(
            self.tr("用中文对比") if has_pair else self.tr("用中文看大概意思")
        )
        self.compare_chinese_btn.setVisible(has_any_text)
        self.detail_audition_btn.setVisible(True)
        self.detail_multipass_btn.setVisible(has_row)
        self.gap_add_translate_btn.setVisible(is_gap)
        self.gap_add_only_btn.setVisible(is_gap)
        self.detail_adopt_btn.setVisible(has_corr)
        self.detail_reject_btn.setVisible(has_corr)
        self.detail_clear_note_btn.setVisible(has_note)
        self.detail_retranslate_btn.setVisible(has_row)
        self.detail_neighbor_relisten_btn.setVisible(has_row and self.model.rowCount() > 1)
        self.detail_ignore_row_btn.setVisible(has_row and not is_ignored)
        self.detail_flag_unsure_btn.setVisible(has_row)
        self.detail_delete_row_btn.setVisible(has_row)
        self.detail_dismiss_btn.setVisible(item.source != "manual")
        self._render_agent_advisory(item)
        self._render_multipass_panel(item, row_seg)
        has_active_compare = (
            (self._compare_request is not None and self._compare_request[:2] == (item.item_id, comparison_key))
            or (cached is not None and cached[0] == comparison_key)
        )
        self.compare_box.setVisible(
            has_active_compare or (self.multipass_panel.isHidden() and self.agent_advisory_panel.isHidden())
        )

    def _render_agent_advisory(self, item: Optional[ReviewQueueItem]) -> None:
        if item is None:
            self.agent_advisory_panel.hide()
            return
        adv = self.workspace.agent_advisories.get(item.item_id)
        if not adv:
            self.agent_advisory_panel.hide()
            return
        agent_tag = adv.get("agent_name") or "Agent"
        audio_tag = " · 已听原声" if adv.get("audio_listened") else ""
        self.agent_advisory_title.setText(
            f"{agent_tag} 建议（{adv.get('confidence_label', '中/低把握')}{audio_tag} · 待你拍板）：{adv.get('action_label', adv.get('action', ''))}"
        )
        body_parts = []
        if adv.get("new_translation"):
            body_parts.append(f"建议译文：{adv['new_translation']}")
        if adv.get("new_original"):
            body_parts.append(f"建议原文：{adv['new_original']}")
        if adv.get("reason"):
            body_parts.append(f"依据：{adv['reason']}")
        self.agent_advisory_body.setText("\n".join(body_parts) or self.tr("Agent 认为此条拿不准，建议结合原声人工确认。"))
        self.agent_adopt_advisory_btn.setVisible(adv["adoptable"])
        self.agent_advisory_panel.show()

    def _clear_multipass_panel(self) -> None:
        while self.multipass_layout.count():
            child = self.multipass_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _multipass_key(self, row_index: int) -> Optional[tuple]:
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return None
        context = tuple(
            (seg.get("original_subtitle"), seg.get("translated_subtitle"))
            for i in range(max(0, row_index - 2), min(self.model.rowCount(), row_index + 3))
            if (seg := self.model._data.get(str(i + 1))) is not None
        )
        return (
            self.workspace.project_generation, self.workspace.audition_media_path,
            row.get("segment_id"), row["start_time"], row["end_time"], context,
            self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
        )

    def _render_multipass_panel(self, item: Optional[ReviewQueueItem], row_seg: Optional[dict]) -> None:
        self._clear_multipass_panel()
        if item is None or row_seg is None:
            self.multipass_panel.hide()
            return
        cached = self._multipass_cache.get(item.row_index)
        if cached is None or cached[0] != self._multipass_key(item.row_index):
            self.multipass_panel.hide()
            return
        cache_key, mp = cached

        header = CaptionLabel(f"多路重听候选：{mp.status_note}", self.multipass_panel)
        header.setObjectName("ReviewMultiPassHeader")
        header.setWordWrap(True)
        self.multipass_layout.addWidget(header)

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

    def _comparison_key(self, item: ReviewQueueItem, before, after) -> tuple:
        return (
            self.workspace.project_generation, item.start_ms, item.end_ms,
            item.official_text, item.translated_text, item.candidate_a_label, item.candidate_a_text,
            item.candidate_b_label, item.candidate_b_text, tuple(before), tuple(after),
            self.workspace.custom_prompt_text,
        )

    def compare_selected_item_in_chinese(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing or self._compare_worker is not None:
            return

        label_a = item.candidate_a_label or ("当前原文" if item.official_text else "候选原文")
        text_a = item.candidate_a_text or item.official_text
        label_b = item.candidate_b_label or ""
        text_b = item.candidate_b_text or ""
        if not text_a and text_b:
            label_a, text_a, label_b, text_b = label_b, text_b, "", ""
        if not text_a and not text_b:
            return

        before, after = self._surrounding_context(item, window=2)
        source_path = self.workspace.subtitle_path or "subtitle.srt"
        try:
            sub_cfg = TaskFactory.create_subtitle_task(file_path=source_path).subtitle_config
            worker = CompareCandidatesThread({
                "label_a": label_a,
                "text_a": text_a,
                "label_b": label_b,
                "text_b": text_b,
                "current_translation": item.translated_text,
                "before_context": before,
                "after_context": after,
                "subtitle_config": sub_cfg,
                "custom_prompt": self.workspace.custom_prompt_text,
            })
            self._compare_worker = worker
            self._compare_request = (item.item_id, self._comparison_key(item, before, after), label_a, label_b)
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
        if item is not None and key == self._comparison_key(item, *self._surrounding_context(item)):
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
            worker = GapReviewThread(media, data.segments, config, previous_records=self.workspace.gap_records)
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

    def _report_local_error(self, title: str, message: str) -> None:
        self.task_progress.fail(title)
        InfoBar.error(title, message, duration=6000, parent=self)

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
        seg_id = getattr(cue, "linked_segment_id", "") or new_segment_id()
        if cue is not None:
            if hasattr(cue, "resolution"):
                cue.resolution = "accepted"
            if hasattr(cue, "linked_segment_id"):
                cue.linked_segment_id = seg_id
        new_seg = ASRDataSeg(
            text,
            item.start_ms,
            item.end_ms,
            segment_id=seg_id,
            source_gap_id=gap_id,
        )
        added_row = list(ASRData([new_seg]).to_json().values())[0]
        inserted_idx, new_keys = self.model.insert_timed_row(added_row)
        if self.translation_interface is not None:
            self.translation_interface._remap_processing_rows(new_keys)
        self.workspace.dirty = True
        # Remove accepted cue from pending gap scan rows & sync gap records
        remaining = [c for c in self.workspace.gap_scan_rows if c is not cue]
        records = {r["gap_id"]: r for r in self.workspace.gap_records}
        if hasattr(cue, "to_record"):
            records[gap_id] = cue.to_record()
        current = ASRData.from_json(self.model._data).segments
        self.workspace.set_gap_review_state(sync_gap_records(records.values(), current), scan_rows=remaining)
        if inserted_idx >= 0:
            self.locate_subtitle_at(item.start_ms, seg_id, row_hint=inserted_idx)
        if translate_after and inserted_idx >= 0:
            self.retranslate_selected_rows([inserted_idx])
        else:
            self.status_label.setText(self.tr("已加入漏句原文，可按 Ctrl+R 补翻或继续核查"))
            InfoBar.success(self.tr("已加入漏句"), self.tr("已按时间轴插入字幕表"), duration=2500, parent=self)

    def refresh_shadow_diagnostics(self, *, notify_if_missing: bool = True) -> None:
        """Load persisted Shadow ASRVerifier report or run fast static Shadow check (read-only)."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            if notify_if_missing:
                InfoBar.warning(self.tr("异常核查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        media = self._resolve_audition_media()
        report, _ = load_project_shadow_verifier(sub_path, media)
        gap_records = list(self.workspace.gap_records or ())
        if not gap_records and Path(sub_path).is_file():
            gap_records = list(load_gap_store(sub_path).get("records") or ())

        track, _ = load_project_evidence(sub_path, media)
        if track is None or not track.is_reliable_word_timing():
            self._loaded_verifier_path = sub_path
            if notify_if_missing:
                InfoBar.info(
                    self.tr("异常核查"),
                    self.tr("当前字幕暂无词级 ASR 证据（例如外部导入的 SRT），仍可使用「漏句复查」「重听」和译文复核"),
                    duration=4000,
                    parent=self,
                )
            self._refresh_queue()
            return

        if report is None or not report.matches_track(track):
            report = ASRVerifier().run_shadow(
                track,
                gap_records=gap_records,
                run_secondary=False,
            )
            try:
                if report.telemetry.get("missing_speech_checked"):
                    save_project_shadow_verifier(report, sub_path, media)
            except OSError:
                pass
        else:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence,
                gap_records,
                audio_hash=report.audio_hash,
            )

        self._loaded_verifier_path = sub_path
        self.workspace.set_shadow_report(report)
        if notify_if_missing:
            InfoBar.success(
                self.tr("异常核查已刷新"),
                self.tr(f"已加载 {len(report.evidence)} 条 Shadow 诊断记录（已自动按风险分级并折叠低风险项）"),
                duration=3500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    def open_shadow_verifier_dialog(self) -> None:
        """Open full read-only ShadowVerifierDialog (preserves strict Phase 3A invariants)."""
        if not self.workspace.subtitle_path:
            InfoBar.warning(self.tr("异常核查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        if self.workspace.shadow_report is None:
            self.refresh_shadow_diagnostics(notify_if_missing=True)
        report = self.workspace.shadow_report
        if report is None:
            return
        from app.components.shadow_verifier_dialog import ShadowVerifierDialog

        self.stop_audition()
        dialog = ShadowVerifierDialog(report, media_path=self._resolve_audition_media(), parent=self)
        dialog.locate_requested.connect(self.locate_subtitle_at)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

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
            self.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=True)

    def _ignore_selected_item_row(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing or self._editable_item_row(item) is None:
            return
        if item.source == "verifier":
            self.workspace.dismiss_review_item(item.dismissal_key or item.item_id)
        self.mark_rows_ignored([item.row_index])

    def _flag_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.flag_rows_uncertain)

    def _retranslate_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.retranslate_selected_rows)

    def _delete_selected_item_row(self) -> None:
        self._apply_selected_row_action(self.delete_selected_rows)

    def mark_rows_ignored(self, rows) -> int:
        """Mark rows as non-translated / onomatopoeia so they stay hidden in exported subtitles."""
        if self.is_processing:
            return 0
        self._commit_subtitle_editor()
        changed: List[int] = []
        cleared_err_keys: List[str] = []
        for row in sorted(set(rows)):
            key = str(row + 1)
            seg = self.model._data.get(key)
            if not seg:
                continue
            seg["review_status"] = "ignored"
            seg["translated_subtitle"] = ""
            for stale_field in ("translation_note", "corrected_text", "translation_basis", "basis_text", "basis_text_hash", "basis_status"):
                seg.pop(stale_field, None)
            seg["edit_origin"] = "user_edited"
            if key in self.model._row_errors:
                cleared_err_keys.append(key)
            changed.append(row)
        if cleared_err_keys:
            self.model.clear_row_errors(cleared_err_keys)
        if changed:
            self.model.dataChanged.emit(
                self.model.index(min(changed), 0),
                self.model.index(max(changed), 3),
            )
            InfoBar.success(
                self.tr("已标为免译/拟声"),
                self.tr(f"已将 {len(changed)} 行标为免译（导出成品字幕时自动隐去）"),
                duration=2500,
                parent=self,
            )
        return len(changed)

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

    def start_inline_multipass_relisten(self) -> None:
        """Inline multi-pass (standard + boosted + widened window) re-listen with auto Chinese gloss."""
        item = self._selected_item
        if item is None or self.is_processing:
            return
        self._commit_subtitle_editor()
        row_seg = self._editable_item_row(item)
        if row_seg is None:
            return
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再使用多路重听"),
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
        self.task_progress.begin(self.tr(f"正在多路重听第 {row_idx + 1} 行（标准 + 轻声增强 + 扩窗）并生成中文参考…"))
        try:
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            sub_cfg = TaskFactory.create_subtitle_task(
                file_path=self.workspace.subtitle_path or "subtitle.srt"
            ).subtitle_config
            worker = MultiPassRetranscribeThread(
                media,
                rows_payload,
                config,
                subtitle_rows=snapshot,
                subtitle_config=sub_cfg,
                custom_prompt=self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
                include_merged=False,
                include_wide=True,
                auto_chinese_gloss=True,
            )
            self._multipass_target = (row_idx, target_key)
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_multipass_finished)
            worker.error.connect(self._on_multipass_error)
            worker.cancelled.connect(self._on_multipass_cancelled)
            self._start_local_worker(worker)
        except Exception as error:
            self._multipass_target = None
            self._report_local_error(self.tr("多路重听失败"), str(error))

    @pyqtSlot(int, str)
    def _on_multipass_progress(self, percent: int, message: str) -> None:
        if self._is_current_operation() and not self._local_worker.cancel_token.event.is_set():
            self.task_progress.update_progress(percent, message)

    @pyqtSlot()
    def _on_multipass_cancelled(self) -> None:
        if self._is_current_operation():
            self._multipass_target = None
            self._finish_local_worker()

    @pyqtSlot(list)
    def _on_multipass_finished(self, results: list) -> None:
        if not self._is_current_operation():
            return
        target = self._multipass_target
        self._multipass_target = None
        if not self._finish_local_worker():
            return
        if not results:
            self.task_progress.finish(self.tr("多路重听完成，未返回结果"))
            return
        mp = results[0]
        if target is not None and isinstance(mp, MultiPassRowResult):
            row_idx, key = target
            if key == self._multipass_key(row_idx):
                self._multipass_cache[row_idx] = (key, mp)
        note = getattr(mp, "status_note", "完成")
        self.task_progress.finish(self.tr(f"多路重听完成：{note}"))
        self._update_inspector(self._selected_item, keep_gap_text=True)

    @pyqtSlot(str)
    def _on_multipass_error(self, message: str) -> None:
        if not self._is_current_operation():
            return
        self._multipass_target = None
        if self._finish_local_worker():
            self._report_local_error(self.tr("多路重听失败"), message)

    def _adopt_multipass_candidate(
        self, row_index: int, new_text: str, *, expected_key: tuple, retranslate: bool,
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
        updated = self._apply_retranscribed_rows([{"is_merged": False, "row_index": row_index, "text": cleaned}])
        if not updated:
            return
        if retranslate:
            self.retranslate_selected_rows(updated)
        else:
            InfoBar.success(
                self.tr("已采用新候选原文"),
                self.tr(f"已更新第 {row_index + 1} 行原文，可按 Ctrl+R 重新翻译"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    def batch_retranscribe_rows(self, *, max_rows: int = 15) -> None:
        """Batch multi-pass re-listen for multi-selected rows or active anomalous queue rows."""
        if self.is_processing or not self.model._data:
            return
        selected = sorted(
            set(
                index.row()
                for index in self.subtitle_table.selectedIndexes()
                if 0 <= index.row() < self.model.rowCount()
            )
        )
        if len(selected) >= 2:
            target_rows = selected[:max_rows]
        else:
            seen: set[int] = set()
            target_rows: List[int] = []
            for prio_bucket in (PRIORITY_HIGH, PRIORITY_MEDIUM):
                for item in self._all_items:
                    if item.is_dismissed or item.priority != prio_bucket or item.row_index < 0:
                        continue
                    r = item.row_index
                    if r in seen or r >= self.model.rowCount():
                        continue
                    seg = self.model._data.get(str(r + 1))
                    if not seg or seg.get("review_status") == "ignored":
                        continue
                    seen.add(r)
                    target_rows.append(r)
                    if len(target_rows) >= max_rows:
                        break
                if len(target_rows) >= max_rows:
                    break
            if not target_rows and selected:
                target_rows = selected[:1]
        if not target_rows:
            InfoBar.info(
                self.tr("批量重听"),
                self.tr("当前没有待重听的异常行；也可以在上方字幕表按住 Ctrl/Shift 多选任意行后再点「批量重听」"),
                duration=3500,
                parent=self,
            )
            return
        self.retranscribe_selected_rows(target_rows, multipass_mode=True, auto_chinese_gloss=True)

    # ------------------------------------------------------------------ Agent Adjudication (FineSub-style)

    def _has_agent_undo(self) -> bool:
        snap = self.workspace.agent_undo_snapshot
        return bool(snap and snap["project_generation"] == self.workspace.project_generation
                    and snap["after_rows"] == self.model._data and snap["after_revision"] == self.workspace.state_snapshot
                    and snap["after_gap_revision"] == self.workspace.gap_review_revision)

    def _invalidate_agent_undo(self, *_) -> None:
        if self.workspace.agent_undo_snapshot is not None:
            self.workspace.agent_undo_snapshot = None
            self._sync_agent_undo_controls()

    @staticmethod
    def _agent_target_language() -> str:
        language = cfg.target_language.value
        return str(getattr(language, "value", language) or "简体中文")

    def _sync_agent_undo_controls(self) -> None:
        can_undo = self._has_agent_undo()
        self.agent_undo_action.setEnabled(can_undo)
        self.undo_agent_btn.setVisible(can_undo)

    def _build_agent_export_kwargs(self) -> dict:
        selected = sorted(
            set(
                index.row()
                for index in self.subtitle_table.selectedIndexes()
                if 0 <= index.row() < self.model.rowCount()
            )
        )
        # Legacy and newly inserted rows may not have received an ID through project loading yet.
        missing_ids = [row for row in self.model._data.values() if not row.get("segment_id")]
        if missing_ids:
            for row in missing_ids:
                row["segment_id"] = new_segment_id()
            self._refresh_queue()
        mp_by_row: dict[tuple[int, int, str], MultiPassRowResult] = {}
        for row_idx, (cached_key, mp) in self._multipass_cache.items():
            if cached_key == self._multipass_key(row_idx):
                seg = self.model._data.get(str(row_idx + 1))
                if seg:
                    orig = (seg.get("original_subtitle") or "").strip()
                    mp_by_row[(self.workspace.project_generation, row_idx, orig)] = mp
        return {
            "model_data": deepcopy(self.model._data),
            "all_items": list(self._all_items),
            "subtitle_path": self.workspace.subtitle_path,
            "media_path": self._resolve_audition_media(),
            "selected_rows": selected if len(selected) >= 2 else (),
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

    def start_agent_cli_review(self) -> None:
        """Export unhandled high/medium review items and invoke configured local CLI Agent."""
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        self._commit_subtitle_editor()
        export_kwargs = self._build_agent_export_kwargs()
        preview_items, _ = select_agent_review_items(
            export_kwargs["model_data"],
            export_kwargs["all_items"],
            selected_rows=export_kwargs["selected_rows"],
            multipass_cache=export_kwargs["multipass_cache"],
            project_generation=export_kwargs["project_generation"],
        )
        if not preview_items:
            InfoBar.info(
                self.tr("Agent 裁判"),
                self.tr("当前没有未处理的高/中优先核查项；也可在上方字幕表多选 ≥2 行后再启动 Agent 裁判"),
                duration=3500,
                parent=self,
            )
            return

        backend = str(cfg.agent_review_backend.value or "codex")
        custom_cmd = str(cfg.agent_review_custom_cmd.value or "")
        label = AGENT_BACKEND_LABELS.get(backend, backend)
        self.stop_audition()
        self.task_progress.begin(self.tr(f"准备通过 {label} 裁判 {len(preview_items)} 条核查项…"))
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

    def export_agent_review_pack(self) -> None:
        """Export self-contained pack (`PROMPT.md`, `manifest.json`, `clips/*.wav`) for chat Agent."""
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        self._commit_subtitle_editor()
        export_kwargs = self._build_agent_export_kwargs()
        preview_items, _ = select_agent_review_items(
            export_kwargs["model_data"],
            export_kwargs["all_items"],
            selected_rows=export_kwargs["selected_rows"],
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
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(pack_info.clipboard_prompt)
        self.task_progress.finish(
            self.tr(f"已导出核查包：{pack_info.item_count} 项 / {pack_info.audio_clip_count} 段音频（指令已复制）")
        )
        InfoBar.success(
            self.tr("核查包已导出并复制指令"),
            self.tr(
                f"已打包 {pack_info.item_count} 项（含 {pack_info.audio_clip_count} 段原声切片）至 {pack_info.pack_dir.name}。"
                "直接粘贴到 Antigravity / Codex 对话中，完成后点「Agent 裁判 → 导入并应用裁决」即可！"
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
        except ValueError as exc:
            self._report_local_error(self.tr("Agent 裁决未应用"), str(exc))
            return
        self._apply_agent_decision_bundle(
            [it.to_manifest_dict() for it in pack_info.items], bundle,
            project_id=pack_info.project_id, target_language=pack_info.target_language,
        )

    @pyqtSlot(str)
    def _on_agent_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("Agent 裁判未能完成"), message)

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
                folder = max((p.parent for p in root.glob("batch-*/manifest.json")), default=root)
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
                raise ValueError("这份旧核查包缺少运行方式记录。请通过「选择其他裁决文件」确认要导入的文件。")
            if type(manifest.get("cli_run", False)) is not bool:
                raise ValueError("核查包中的 CLI 运行标记无效。")
            self._check_agent_scope(manifest.get("project_id"), manifest.get("target_language"))
            items = manifest.get("items")
            validate_agent_manifest_items(items)
            bundle = load_agent_decisions(chosen, require_cli_result=manifest.get("cli_run") is True)
            if bundle.batch_id != manifest.get("batch_id"):
                raise ValueError("decisions.json 与同目录 manifest.json 的批次号不一致。")
            self._apply_agent_decision_bundle(items, bundle, project_id=manifest["project_id"], target_language=manifest["target_language"])
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("Agent 裁决未应用"), str(exc))
            return False
        self.workspace.last_agent_pack_dir = str(chosen.parent)
        return True

    def _apply_agent_decision_bundle(
        self,
        manifest_items: Sequence[dict],
        bundle: AgentDecisionBundle,
        *,
        project_id: str,
        target_language: str,
        auto_apply_confidences: Sequence[str] = ("high",),
    ) -> None:
        if not bundle.decisions:
            self.task_progress.finish(self.tr("Agent 未返回可执行裁决"))
            InfoBar.info(self.tr("Agent 裁判"), self.tr("裁决列表为空，未修改字幕"), duration=3000, parent=self)
            return

        new_data, remaining_gaps, updated_gap_records, summary = apply_agent_decisions_to_model_data(
            self.model._data,
            manifest_items,
            bundle,
            gap_scan_rows=self.workspace.gap_scan_rows,
            gap_records=self.workspace.gap_records,
            dismissed_ids=self.workspace.dismissed_review_ids,
            current_alert_keys={
                item.item_id: item.dismissal_key or item.item_id for item in self._all_items if item.source != "agent"
            },
            target_language=target_language, auto_apply_confidences=auto_apply_confidences,
        )

        translation = self.translation_interface
        for advice in summary.advisories.values():
            advice["project_id"] = project_id
        if summary.total_applied:
            pre_snapshot = {
                "project_generation": self.workspace.project_generation,
                "model_data": deepcopy(self.model._data), "row_errors": deepcopy(self.model._row_errors),
                "processing_rows": translation.snapshot_processing_rows() if translation is not None else None,
                "gap_scan_rows": deepcopy(self.workspace.gap_scan_rows), "gap_records": deepcopy(self.workspace.gap_records),
                "dismissed_review_ids": set(self.workspace.dismissed_review_ids),
                "agent_advisories": deepcopy(self.workspace.agent_advisories), "dirty": self.workspace.dirty,
                "after_rows": deepcopy(new_data), "after_revision": self.workspace.state_snapshot,
            }
        elif any(self.workspace.agent_advisories.get(iid) != adv for iid, adv in summary.advisories.items()):
            self._invalidate_agent_undo()

        # Always merge deferred advisories so user sees medium/low suggestions in inspector
        for iid, adv in summary.advisories.items():
            self.workspace.agent_advisories[iid] = adv
        for iid in summary.dismissed_item_ids:
            self.workspace.agent_advisories.pop(iid, None)

        if summary.total_applied > 0:
            self.workspace.dismissed_review_ids.update(summary.dismissal_keys)
            mapping = summary.row_key_map
            errors = {
                mapping[key]: {**error, "row_key": mapping[key]}
                for key, error in self.model._row_errors.items() if key in mapping and key not in summary.resolved_error_keys
            }
            self.model.replace_review_rows(new_data, errors)
            if translation is not None:
                translation._remap_processing_rows(mapping)
            self.workspace.dirty = True
            self.workspace.set_gap_review_state(updated_gap_records, scan_rows=remaining_gaps)
            pre_snapshot["after_gap_revision"] = self.workspace.gap_review_revision
            self.workspace.agent_undo_snapshot = pre_snapshot
        else:
            self._refresh_queue()

        self._sync_agent_undo_controls()
        brief = summary.format_brief()
        if summary.rows_needing_retranslate:
            brief += f"；另有 {len(summary.rows_needing_retranslate)} 行需补翻，可点上方「补翻未译行」"
        self.task_progress.finish(brief)
        InfoBar.success(
            self.tr("Agent 裁决已应用（支持一键撤销）" if summary.total_applied > 0 else "Agent 建议已加载"),
            brief,
            duration=5000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    def _adopt_selected_agent_advisory(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing:
            return
        adv = self.workspace.agent_advisories.get(item.item_id)
        if not adv or not adv["adoptable"]:
            return
        self._commit_subtitle_editor()
        try:
            self._check_agent_scope(adv["project_id"], adv["target_language"])
        except ValueError as exc:
            self._report_local_error(self.tr("无法采纳建议"), str(exc))
            return
        manifest_entry = adv["manifest_item"]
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
            project_id=adv["project_id"], target_language=adv["target_language"], auto_apply_confidences=("high", "medium", "low"),
        )

    def undo_last_agent_review(self) -> bool:
        """Restore full subtitle table, gap rows, and queue state from pre-Agent snapshot."""
        if self.is_processing:
            return False
        self._commit_subtitle_editor()
        if not self._has_agent_undo():
            self._invalidate_agent_undo()
            return False
        snap = self.workspace.agent_undo_snapshot
        self.workspace.agent_undo_snapshot = None
        self.workspace.dismissed_review_ids = set(snap["dismissed_review_ids"])
        self.model.replace_review_rows(snap["model_data"], snap["row_errors"])
        if self.translation_interface is not None:
            self.translation_interface.restore_processing_rows(snap["processing_rows"])
        self.workspace.set_gap_review_state(snap["gap_records"], scan_rows=snap["gap_scan_rows"])
        self.workspace.agent_advisories = snap["agent_advisories"]
        self._refresh_queue()
        self.workspace.dirty = snap["dirty"]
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
        adv = self.workspace.agent_advisories.pop(item.item_id, None)
        batch_id = str(adv.get("batch_id") or "") if adv else ""
        dismiss_key = agent_dismissal_key(item.dismissal_key or item.item_id, batch_id)
        self.workspace.dismiss_review_item(dismiss_key)

    def adopt_corrected_rows(self, rows) -> None:
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        updated = self.model.adopt_corrected_text(rows)
        if updated:
            InfoBar.success(self.tr("已采用校正原文"), self.tr(f"已更新 {updated} 行字幕原文"), duration=1500, parent=self)

    def adopt_all_corrected_rows(self) -> None:
        self.adopt_corrected_rows(range(self.model.rowCount()))

    def reject_corrected_rows(self, rows) -> None:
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
            InfoBar.success(self.tr("已拒绝校正原文"), self.tr(f"已保留 {rejected} 行原始 ASR 文本"), duration=1500, parent=self)

    def clear_review_notes_rows(self, rows) -> None:
        if self.is_processing:
            return
        updated = self.model.clear_review_notes(rows)
        if updated:
            InfoBar.success(self.tr("已标记复核"), self.tr(f"已清除 {updated} 行复核提示"), duration=1500, parent=self)

    def retranslate_untranslated_rows(self) -> None:
        rows = sorted(self.model.review_groups()["untranslated"])
        if rows:
            self.retranslate_selected_rows(rows)

    def retranslate_selected_rows(self, rows) -> None:
        if self.is_processing or not self.model._data:
            return
        self._commit_subtitle_editor()
        rows = sorted(set(r for r in rows if 0 <= r < self.model.rowCount()))
        if not rows:
            return
        self.task_progress.begin(self.tr(f"准备补翻 {len(rows)} 条字幕"))
        try:
            worker = RetranslateRowsThread.for_workspace(self.workspace, rows, self._resolve_audition_media())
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
            self._local_worker.apply_result(self.workspace, key, translated)

    @pyqtSlot(int)
    def _on_retranslate_finished(self, count: int) -> None:
        if not self._finish_local_worker():
            return
        self.task_progress.finish(self.tr(f"已补翻 {count} 条字幕"))
        InfoBar.success(
            self.tr("补翻完成"),
            self.tr(f"已更新 {count} 条字幕译文，请记得保存或确认合成"),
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
        multipass_mode: bool = False,
        auto_chinese_gloss: bool = True,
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
        source_path = self.workspace.subtitle_path
        write_guards = self.workspace.capture_write_guards(rows)
        snapshot = deepcopy(self.model._data)
        rows_payload = []
        for r in rows:
            key = str(r + 1)
            seg = snapshot.get(key)
            if seg:
                rows_payload.append((r, key, int(seg["start_time"]), int(seg["end_time"]), str(seg.get("original_subtitle") or "")))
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
            custom_prompt=self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            multipass_mode=multipass_mode,
            auto_chinese_gloss=auto_chinese_gloss,
        )
        replacements = []
        should_retranslate = False
        try:
            if dialog.exec_():
                replacements = dialog.selected_replacements()
                should_retranslate = bool(getattr(dialog, "retranslate_after_accept", False))
        finally:
            dialog.deleteLater()

        if not replacements:
            return
        if self.is_processing or self.workspace.subtitle_path != source_path:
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

    def _apply_retranscribed_rows(self, replacements: List[dict], *, write_guards=None) -> List[int]:
        if self.translation_interface is not None:
            return self.translation_interface._apply_retranscribed_rows(replacements, write_guards=write_guards)
        updated: List[int] = []
        guards = write_guards or {}
        for item in replacements:
            if item.get("is_merged"):
                continue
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
            if 0 <= row < self.model.rowCount():
                self.model.setData(self.model.index(row, 2), new_text)
                updated.append(row)
        return sorted(set(updated))

    def insert_row_below(self, row: int) -> None:
        if self.translation_interface is not None:
            self.translation_interface.insert_row_below(row)
            return
        if self.is_processing or not 0 <= row < self.model.rowCount():
            return
        self._commit_subtitle_editor()
        data_list = list(self.model._data.values())
        current = data_list[row]
        start_time = current["end_time"]
        end_time = (
            data_list[row + 1]["start_time"]
            if row + 1 < len(data_list) and data_list[row + 1]["start_time"] > start_time + 200
            else start_time + 1500
        )
        data_list.insert(
            row + 1,
            {
                "start_time": start_time,
                "end_time": end_time,
                "original_subtitle": "",
                "translated_subtitle": "",
                "segment_id": new_segment_id(),
            },
        )
        self.model.beginResetModel()
        self.model._data = {str(i): item for i, item in enumerate(data_list, 1)}
        self.model.endResetModel()
        self.workspace.dirty = True

    def delete_selected_rows(self, rows) -> None:
        if self.translation_interface is not None:
            self.translation_interface.delete_selected_rows(rows)
            return
        if self.is_processing:
            return
        self._commit_subtitle_editor()
        selected = set(r for r in rows if 0 <= r < self.model.rowCount())
        if not selected:
            return
        data_list = [item for i, item in enumerate(self.model._data.values()) if i not in selected]
        self.model.beginResetModel()
        self.model._data = {str(i): item for i, item in enumerate(data_list, 1)}
        self.model.endResetModel()
        self.workspace.dirty = True

    def merge_selected_rows(self, rows) -> None:
        if self.translation_interface is not None:
            self.translation_interface.merge_selected_rows(rows)
            return
        if self.is_processing:
            return
        rows = sorted(set(rows))
        if len(rows) < 2 or rows[0] < 0 or rows[-1] >= self.model.rowCount():
            return
        data_list = list(self.model._data.values())
        first_row = data_list[rows[0]]
        merged_item = {
            "start_time": first_row["start_time"],
            "end_time": max(data_list[r]["end_time"] for r in rows),
            "original_subtitle": " ".join(data_list[r]["original_subtitle"] for r in rows),
            "translated_subtitle": " ".join(data_list[r]["translated_subtitle"] for r in rows),
            "segment_id": new_segment_id(),
            "review_status": "pending",
        }
        selected = set(rows)
        new_data = {}
        for i, item in enumerate(data_list):
            if i == rows[0]:
                new_data[str(len(new_data) + 1)] = merged_item
            elif i not in selected:
                new_data[str(len(new_data) + 1)] = item
        self.workspace.dirty = True
        self.model.update_all(new_data)

    # ------------------------------------------------------------------ Audio & Shortcuts

    def _resolve_audition_media(self) -> Optional[str]:
        for candidate in (
            self.workspace.audition_media_path,
            getattr(self.workspace.task, "video_path", None),
        ):
            if candidate and Path(candidate).is_file():
                return str(candidate)
        from app.view.task_creation_interface import _load_recent_tasks

        media = find_media(self.workspace.subtitle_path, _load_recent_tasks)
        self.workspace.audition_media_path = media
        return media

    def _show_missing_audio(self) -> None:
        self.shortcut_hint_label.setText(self.tr("找不到对应的原声，可右键字幕行选择「关联原音视频」"))

    def audition_span(self, start_ms: int, end_ms: int, *, row: int = -1) -> bool:
        media = self._resolve_audition_media()
        if not media:
            self.stop_audition()
            self._show_missing_audio()
            return False
        pad_ms = 1500 if self.context_preview_checkbox.isChecked() else 300
        boost = self.boost_audio_checkbox.isChecked()
        self._audition_row = row
        signalBus.play_video_segment(start_ms, end_ms)
        return bool(self._audio_player.play_segment(media, start_ms, end_ms, pad_ms=pad_ms, boost_audio=boost))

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
        if row < 0 and self.model.rowCount() > 0:
            row = 0
        seg = self.model._data.get(str(row + 1)) if row >= 0 else None
        if not seg:
            return False
        if toggle and self._audio_player.state != "idle" and self._audition_row == row:
            self.stop_audition()
            return False
        return self.audition_span(int(seg["start_time"]), int(seg["end_time"]), row=row)

    def stop_audition(self) -> None:
        self._audio_player.stop()

    def _on_audition_state_changed(self, state: str) -> None:
        active = state != "idle"
        self._stop_audition_shortcut.setEnabled(active)
        label = self.tr("停止") if active else self.tr("试听")
        self.audition_button.set_active_highlight(active)
        self.audition_button.setText(label)
        if active:
            self.shortcut_hint_label.setText(self.tr("正在试听原声  ·  按 Esc 停止"))
        else:
            self._audition_row = -1
            self.shortcut_hint_label.setText(
                self.tr("Space / Alt+P 试听  ·  Esc 停止  ·  Ctrl+R 补翻  ·  Ctrl+M 合并  ·  Ctrl+S 保存")
            )

    def _on_audition_error(self, message: str) -> None:
        InfoBar.warning(self.tr("试听失败"), message, duration=3000, parent=self)

    def _on_shortcut_audition(self) -> None:
        if self.isVisible():
            self.audition_row()

    def _on_shortcut_save(self) -> None:
        if self.isVisible():
            self.save_current_subtitle(notify=True)

    def eventFilter(self, obj, event) -> bool:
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

    def keyPressEvent(self, event) -> None:
        if event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_M:
            rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
            if len(rows) > 1:
                self.merge_selected_rows(rows)
            event.accept()
        elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_R:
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

    def load_subtitle_file(self, file_path: str, layout=None, *, task=None) -> bool:
        if self.translation_interface is not None:
            ok = self.translation_interface.load_subtitle_file(file_path, layout=layout, task=task)
            if ok:
                self.on_activated()
            return ok
        if self.is_processing:
            return False
        try:
            from app.view.task_creation_interface import _load_recent_tasks

            video_path = getattr(task, "video_path", None)
            if not video_path or not Path(video_path).is_file():
                video_path = find_media(file_path, _load_recent_tasks)
            data, records, state, path = load_review_subtitle(file_path, layout=layout, video_path=video_path)
            context, _ = ProjectTranslationContext.load(str(file_path), video_path)
        except Exception as error:
            InfoBar.error(self.tr("导入失败"), str(error), duration=5000, parent=self)
            return False
        self.stop_audition()
        self.workspace.subtitle_path = file_path
        self.workspace.task = task
        self.workspace.audition_media_path = video_path
        self.workspace.custom_prompt_text = (
            context.compile_prompt_text() if context.exists_on_disk else cfg.custom_prompt_text.value
        )
        self.workspace.state_snapshot = (path, state.state_revision)
        self.workspace.dirty = False
        self.workspace.reset_review_ephemera(gap_records=records, dismissed_ids=state.agent_review_dismissals)
        self.model.update_all(data.to_json())
        self.workspace.project_loaded.emit(file_path)
        self.on_activated()
        return True

    def save_current_subtitle(self, *, notify: bool = True, freeze_all: bool = False) -> Optional[str]:
        self._commit_subtitle_editor()
        if self.translation_interface is not None:
            return self.translation_interface.save_current_subtitle(notify=notify, freeze_all=freeze_all)
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return None
        target = getattr(self.workspace.task, "output_path", None) or self.workspace.subtitle_path
        if not target:
            return None
        rows_by_id = {}
        for row in self.model._data.values():
            sid = row.get("segment_id")
            if not sid or sid in rows_by_id:
                sid = row["segment_id"] = new_segment_id()
            rows_by_id[sid] = row
        asr_data = ASRData.from_json(self.model._data)
        layout = cfg.subtitle_layout.value
        style_str = get_subtitle_style(cfg.subtitle_style_name.value)
        media = self._resolve_audition_media()
        state_source = self.workspace.subtitle_path or target
        try:
            proj_state, state_path = ProjectTranslationState.load(state_source, media)
            if self.workspace.state_snapshot is not None and self.workspace.state_snapshot != (state_path, proj_state.state_revision):
                raise StateConflictError(self.tr("项目已被修改，请重新打开字幕并核对后保存"))
            for seg in asr_data.segments:
                if freeze_all and seg.translated_text and not seg.translation_language:
                    seg.translation_language = self._agent_target_language()
            proj_state.sync_from_segments(
                asr_data.segments, freeze_all=freeze_all, action="confirm_freeze" if freeze_all else "manual_save",
            )
            proj_state.agent_review_dismissals = self.workspace.persistent_review_dismissals
            with proj_state.saving(state_path):
                if target.lower().endswith(".ass"):
                    asr_data.to_ass(style_str, layout, target)
                else:
                    asr_data.save(target, ass_style=style_str, layout=layout)
                if not asr_data.segments or self.workspace.gap_records or gap_store_path(target).exists():
                    save_gap_store(target, self.workspace.gap_records, subtitles=asr_data.segments)
                remember_media(target, media)
                remember_translation_project(target, state_source, media)
        except (OSError, StateConflictError, ValueError) as exc:
            self._report_local_error(self.tr("保存失败"), str(exc))
            return None
        self.workspace.state_snapshot = (state_path, proj_state.state_revision)
        for seg in asr_data.segments:
            row = rows_by_id[seg.segment_id]
            row["review_status"] = seg.review_status
            row["basis_text_hash"] = seg.basis_text_hash
            row["basis_status"] = seg.basis_status
            row["row_version"] = seg.row_version
            row["translation_language"] = seg.translation_language
        self.workspace.dirty = False
        self._sync_agent_undo_controls()
        if notify:
            InfoBar.success(self.tr("保存成功"), self.tr("字幕已保存至: ") + target, duration=2500, parent=self)
        return target

    def on_save_format_clicked(self, fmt: str) -> None:
        self._commit_subtitle_editor()
        if self.translation_interface is not None:
            self.translation_interface.on_save_format_clicked(fmt)

    def on_export_all_layouts_clicked(self) -> None:
        self._commit_subtitle_editor()
        if self.translation_interface is not None:
            self.translation_interface.on_export_all_layouts_clicked()

    def on_open_folder_clicked(self) -> None:
        if self.translation_interface is not None:
            self.translation_interface.on_open_folder_clicked()
            return
        path = getattr(self.workspace.task, "output_path", None) or self.workspace.subtitle_path
        if not path:
            InfoBar.warning(self.tr("警告"), self.tr("请先加载字幕文件"), duration=3000, parent=self)
            return
        target_dir = str(Path(path).resolve().parent)
        if sys.platform == "win32":
            os.startfile(target_dir)
        elif sys.platform == "darwin":
            subprocess.run(["open", target_dir])
        else:
            subprocess.run(["xdg-open", target_dir])

    def confirm_and_proceed_to_synthesis(self) -> None:
        if self.is_processing:
            return
        video_path = (
            self.workspace.pending_synthesis[0]
            if self.workspace.pending_synthesis
            else (getattr(self.workspace.task, "video_path", None) or self._resolve_audition_media())
        )
        output_path = self.save_current_subtitle(notify=False, freeze_all=True)
        if not output_path:
            return
        self.workspace.pending_synthesis = None
        self.task_progress.finish(self.tr("已确认字幕"))
        if video_path:
            self.finished.emit(video_path, output_path)
        else:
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
        has_corrected = any(self.model._data.get(str(r + 1), {}).get("corrected_text") for r in rows)
        has_note = any(self.model._data.get(str(r + 1), {}).get("translation_note") for r in rows)

        aud_act = Action(FIF.VOLUME, self.tr("试听当前行原声"))
        aud_act.setShortcut("Alt+P")
        aud_act.triggered.connect(lambda: self.audition_row(rows[0]))
        menu.addAction(aud_act)

        re_act = Action(FIF.MICROPHONE, self.tr("重听识别选中行"))
        re_act.triggered.connect(lambda: self.retranscribe_selected_rows(rows))
        menu.addAction(re_act)

        mp_act = Action(FIF.MICROPHONE, self.tr("多路重听选中行（自动中文参考）"))
        mp_act.triggered.connect(lambda: self.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=True))
        menu.addAction(mp_act)

        if self.translation_interface is not None:
            link_act = Action(FIF.FOLDER, self.tr("关联原音视频"))
            link_act.setEnabled(bool(self.workspace.subtitle_path))
            link_act.triggered.connect(self.translation_interface._link_audition_media)
            menu.addAction(link_act)

        menu.addSeparator()

        rt_act = Action(FIF.SYNC, self.tr("重新翻译选中行"))
        rt_act.setShortcut("Ctrl+R")
        rt_act.triggered.connect(lambda: self.retranslate_selected_rows(rows))
        menu.addAction(rt_act)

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
        ):
            try:
                cfg_item.valueChanged.disconnect(slot)
            except TypeError:
                pass
        self._stop_comparison()
        if self._local_worker is not None:
            self._local_worker.stop()
            self._local_worker = None
        self.workspace.set_processing(self, False)
        self._audio_player.cleanup()
        super().closeEvent(event)
