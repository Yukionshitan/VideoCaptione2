"""Dialog for targeted local re-transcription ("重听") of selected subtitle rows."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QFont, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QShortcut,
    QTableWidgetItem,
    QVBoxLayout,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    IndeterminateProgressBar,
    PrimaryPushButton,
    PushButton,
    TableWidget,
    TransparentPushButton,
    setFont,
)

from app.components.audio_segment_player import AudioSegmentPlayer
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    RADIUS_MD,
    SurfaceCard,
    _connect_theme_listener,
    apply_page_font,
    apply_table_polish,
    mono_font,
    rgba_css,
)
from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.bk_asr.row_retranscriber import (
    MultiPassRowResult,
    QWEN_FAST_MODE,
    QWEN_SINGLE_MODE,
    RowRetranscribeResult,
    apply_multipass_context_ranking,
    audition_placeholder,
    extract_glossary_source_terms,
    has_context_scores,
    missing_scored_candidates,
    relisten_scoring_signature,
    relisten_span_key,
    retranscribe_subtitle_rows,
    with_verification_spans,
)
from app.core.bk_asr.relisten_groups import group_relisten_rows, relisten_targets
from app.core.entities import SubtitleConfig, TranscribeConfig
from app.core.subtitle_processor.review_assistant import (
    PRIORITY_HIGH,
    PRIORITY_LABELS,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    PRIORITY_ORDER,
    gloss_candidates_batch_in_chinese,
    is_chinese_target_language,
    relisten_context_for_rows,
)
from app.core.utils.cancellation import check_cancelled
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from app.thread.review_threads import (
    CompareCandidatesThread,
    MultiPassRetranscribeThread,
    RelistenRescoreThread,
    relisten_scoring_request,
    score_relisten_results,
)


class RowRetranscribeThread(CancellableThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(
        self,
        media_path: str,
        rows_payload: Sequence[Tuple[int, str, int, int, str]],
        transcribe_config: Optional[TranscribeConfig],
        *,
        boost_audio: bool = False,
        include_merged: bool = True,
        targets_override=None,
        subtitle_rows: Optional[dict] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
        custom_prompt: str = "",
        auto_chinese_gloss: bool = False,
        target_language: str = "",
        qwen_only: bool = True,
        whisper_only: bool = False,
    ):
        super().__init__()
        self.media_path = media_path
        self.rows_payload = list(rows_payload)
        self.transcribe_config = transcribe_config
        self.boost_audio = bool(boost_audio)
        self.include_merged = bool(include_merged)
        self.targets_override = targets_override
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        self.auto_chinese_gloss = bool(auto_chinese_gloss)
        self.target_language = str(target_language or "")
        self.qwen_only = bool(qwen_only)
        self.whisper_only = bool(whisper_only)
        self._stop_event = threading.Event()

    def stop(self):
        super().stop()
        self._stop_event.set()

    @cancellable_run
    def run(self):
        try:
            results = retranscribe_subtitle_rows(
                self.media_path,
                self.rows_payload,
                self.transcribe_config,
                progress=lambda pct, msg: self.progress.emit(min(85, int(pct * 0.85)) if self.auto_chinese_gloss else pct, msg),
                boost_audio=self.boost_audio,
                include_merged=self.include_merged,
                qwen_only=self.qwen_only,
                **({"whisper_only": True} if self.whisper_only else {}),
                **({"targets_override": self.targets_override} if self.targets_override is not None else {}),
            )
            check_cancelled()
            if self.auto_chinese_gloss and results and self.subtitle_config is not None:
                results = score_relisten_results(
                    results,
                    self.subtitle_rows,
                    subtitle_config=self.subtitle_config,
                    custom_prompt=self.custom_prompt,
                    target_language=self.target_language,
                    stop_event=self._stop_event,
                    progress=self.progress.emit,
                    gloss_fn=gloss_candidates_batch_in_chinese,
                    skip_agreed=self.qwen_only,
                )
            check_cancelled()
            self.progress.emit(100, f"重听完成，共 {len(results)} 项结果")
            self.finished.emit([item.with_context_ranking() for item in results])
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class RowRetranscribeDialog(QDialog):
    """Local re-listening dialog for fixing misrecognized subtitle rows."""

    def __init__(
        self,
        media_path: str,
        rows_payload: Sequence[Tuple[int, str, int, int, str]],
        transcribe_config: Optional[TranscribeConfig],
        parent=None,
        *,
        subtitle_rows: Optional[dict] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
        custom_prompt: str = "",
        multipass_mode: bool = False,
        auto_chinese_gloss: bool = False,
        deep_whisper: bool = False,
        target_language: str = "",
        cached_results: Optional[dict] = None,
        verification_spans=None,
        on_results_ready: Optional[Callable[[list, str], None]] = None,
        original_media_path: Optional[str] = None,
    ):
        super().__init__(parent)
        self.media_path = media_path
        self.original_media_path = (
            str(original_media_path)
            if original_media_path and str(original_media_path) != str(media_path)
            else None
        )
        self.rows_payload = list(rows_payload)
        self.transcribe_config = transcribe_config
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        cfg_lang = getattr(subtitle_config, "target_language", None) if subtitle_config is not None else None
        self._target_language = str(target_language or getattr(cfg_lang, "value", cfg_lang) or "简体中文").strip()
        self._default_multipass = bool(multipass_mode)
        self._default_deep_whisper = bool(deep_whisper)
        self._default_auto_gloss = bool(auto_chinese_gloss and subtitle_config is not None)
        self._cached_results: dict = dict(cached_results or {})
        self._verification_spans = verification_spans
        self._on_results_ready = on_results_ready
        self._pending_cached_entries: list = []
        self._rescore_fallback: list = []
        self._rescore_attempted = False
        self._active_run_mode: str = ""
        self.restored_from_cache: bool = False
        self.results: List[RowRetranscribeResult] = []
        self._multipass_details: List[Optional[MultiPassRowResult]] = []
        self._raw_entries = []
        self._started_at = 0.0
        self.retranslate_after_accept = False
        self._populating = False
        self._explicit_choices: set[int] = set()
        self._compare_cache: dict[int, str] = {}
        self._compare_request: Optional[tuple[int, str, str]] = None
        self.worker: Optional[RowRetranscribeThread | MultiPassRetranscribeThread] = None
        self._compare_worker: Optional[CompareCandidatesThread] = None
        self.audio_player = AudioSegmentPlayer(self, prefix="caption-row-relisten-play-")

        self.setWindowTitle(self.tr("重听识别选中字幕"))
        self.resize(1160, 600)
        self.setMinimumSize(860, 460)
        self._init_ui()
        apply_page_font(self)
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)
        self._start_worker()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(10)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.title_label = BodyLabel(
            self.tr("本地双模型深度重听") if self._default_deep_whisper else self.tr("本地千问快速重听"),
            self,
        )
        setFont(self.title_label, 16, QFont.DemiBold)
        self.status_label = CaptionLabel(
            self.tr(
                f"准备重听 {len(self.rows_payload)} 行原声（Whisper + Qwen3-ASR 深度双模）…"
                if self._default_deep_whisper
                else f"准备千问快听 {len(self.rows_payload)} 行原声（常驻 Qwen3-ASR 单模，与原字幕交叉复核）…"
            ),
            self,
        )
        self.status_label.setWordWrap(True)
        title_box.addWidget(self.title_label)
        title_box.addWidget(self.status_label)
        header.addLayout(title_box, 1)
        layout.addLayout(header)

        self.busy_bar = IndeterminateProgressBar(self)
        layout.addWidget(self.busy_bar)

        self.toolbar_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        tb_outer = QVBoxLayout(self.toolbar_card)
        tb_outer.setContentsMargins(12, 6, 12, 6)
        tb_outer.setSpacing(6)

        tb = QHBoxLayout()
        tb.setContentsMargins(0, 0, 0, 0)
        tb.setSpacing(14)

        self.mode_selector = ComboBox(self.toolbar_card)
        self.mode_selector.addItems([self.tr("千问快听"), self.tr("Whisper 补听"), self.tr("深度双模")])
        self.mode_selector.setCurrentIndex(2 if self._default_deep_whisper else 0)
        self.mode_selector.setToolTip(self.tr(
            "默认只用千问，轻声自动增强。切换后点「重新识别」生效。深度双模会加跑 Whisper 和扩窗。"
        ))
        self.mode_selector.currentIndexChanged.connect(self._on_mode_selector_changed)
        tb.addWidget(self.mode_selector)

        self.boost_relisten = CheckBox(self.tr("轻声增强"), self.toolbar_card)
        self.boost_relisten.setToolTip(self.tr("试听和单路补听时提高轻声音量。千问快听会自动增强轻声。"))
        tb.addWidget(self.boost_relisten)

        self.auto_chinese_checkbox = CheckBox(self.tr("自动出中文参考"), self.toolbar_card)
        self.auto_chinese_checkbox.setChecked(self._default_auto_gloss)
        self.auto_chinese_checkbox.setToolTip(self.tr("仅在勾选时联网生成参考。也可快听后单独点击「生成中文参考」。"))
        self.auto_chinese_checkbox.stateChanged.connect(self._sync_result_columns)
        tb.addWidget(self.auto_chinese_checkbox)

        target_is_zh = is_chinese_target_language(self._target_language)
        self.reuse_gloss_checkbox = CheckBox(self.tr("复用参考译文省 API"), self.toolbar_card)
        self.reuse_gloss_checkbox.setChecked(target_is_zh)
        self.reuse_gloss_checkbox.setEnabled(target_is_zh)
        self.reuse_gloss_checkbox.setToolTip(
            self.tr("采用时，若选中原文已有中文参考译文，直接填入译文不再重复调用翻译 API；未匹配或手改过的行仍会自动补译")
            if target_is_zh
            else self.tr("当前项目目标语言不是中文，采用后将按目标语言调用翻译 API")
        )
        tb.addWidget(self.reuse_gloss_checkbox)

        self.context_preview = CheckBox(self.tr("试听含前后 1s 语境"), self.toolbar_card)
        self.context_preview.setChecked(True)
        tb.addWidget(self.context_preview)

        self.original_audio = CheckBox(self.tr("试听原声轨"), self.toolbar_card)
        self.original_audio.setToolTip(self.tr("项目有分离人声时，勾选可改听原声进行对比"))
        self.original_audio.setVisible(bool(self.original_media_path))
        self.original_audio.toggled.connect(lambda _: self.audio_player.stop())
        tb.addWidget(self.original_audio)
        tb.addStretch(1)
        tb_outer.addLayout(tb)

        sel_row = QHBoxLayout()
        sel_row.setContentsMargins(0, 0, 0, 0)
        sel_row.setSpacing(8)

        self.select_all_btn = TransparentPushButton(FIF.CHECKBOX, self.tr("选择全部"), self.toolbar_card)
        self.select_all_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.select_all_btn, 12)
        self.select_all_btn.setEnabled(False)
        self.select_all_btn.setToolTip(self.tr("勾选全部可采用的重听结果行（含「需试听」行；合并整段与拆分单行互斥时默认选单行）"))
        self.select_all_btn.clicked.connect(self._select_all_rows)

        self.clear_all_btn = TransparentPushButton(self.tr("取消全选"), self.toolbar_card)
        self.clear_all_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.clear_all_btn, 12)
        self.clear_all_btn.setEnabled(False)
        self.clear_all_btn.setToolTip(self.tr("取消勾选当前所有重听结果行"))
        self.clear_all_btn.clicked.connect(self._clear_all_rows)

        self.only_diff_checkbox = CheckBox(self.tr("仅看有差异"), self.toolbar_card)
        self.only_diff_checkbox.setChecked(False)
        self.only_diff_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.only_diff_checkbox.setToolTip(self.tr("隐藏重听结果与原字幕完全一致的行，只保留有差异或待确认的行"))
        self.only_diff_checkbox.stateChanged.connect(self._apply_row_visibility_filter)

        self.selection_count_label = CaptionLabel("", self.toolbar_card)

        self.rescore_chinese_btn = TransparentPushButton(FIF.LANGUAGE, self.tr("生成中文参考"), self.toolbar_card)
        self.rescore_chinese_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.rescore_chinese_btn, 12)
        self.rescore_chinese_btn.setEnabled(False)
        self.rescore_chinese_btn.setToolTip(self.tr("不重跑音频，仅对当前已识别出的新候选批量生成中文语境参考"))
        self.rescore_chinese_btn.clicked.connect(self._trigger_manual_rescore)

        self.rerun_btn = TransparentPushButton(FIF.SYNC, self.tr("重新识别"), self.toolbar_card)
        self.rerun_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.rerun_btn, 12)
        self.rerun_btn.setEnabled(False)
        self.rerun_btn.setToolTip(self.tr("忽略已保存缓存，重新提取原声并运行本地重听模型"))
        self.rerun_btn.clicked.connect(lambda: self._start_worker(force=True))

        sel_row.addWidget(self.select_all_btn)
        sel_row.addWidget(self.clear_all_btn)
        sel_row.addWidget(self.only_diff_checkbox)
        sel_row.addWidget(self.selection_count_label)
        sel_row.addStretch(1)
        sel_row.addWidget(self.rescore_chinese_btn)
        sel_row.addWidget(self.rerun_btn)
        tb_outer.addLayout(sel_row)
        layout.addWidget(self.toolbar_card)

        self.table = TableWidget(self)
        self.table.setRowCount(0)
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            self.tr("采用"),
            self.tr("行 / 时间"),
            self.tr("当前原文"),
            self.tr("Whisper 重听"),
            self.tr("Qwen3-ASR 重听"),
            self.tr("最终采用原文（双击可编辑）"),
            self.tr("中文参考（自动）") if self._default_auto_gloss else self.tr("中文参考（按需）"),
        ])
        apply_table_polish(self.table, radius=RADIUS_MD)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        for col in (2, 3, 4, 5, 6):
            hdr.setSectionResizeMode(col, QHeaderView.Stretch)
        label_width = self.table.fontMetrics().horizontalAdvance(self.tr("需试听"))
        self.table.setColumnWidth(0, max(92, label_width + 36))
        self.table.setColumnWidth(1, 126)
        self.table.verticalHeader().setDefaultSectionSize(52)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.currentCellChanged.connect(lambda row, *_: self._update_row_actions(row))
        layout.addWidget(self.table, 1)

        # Quick adopt & Chinese context comparison strip for selected row
        self.action_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        act_outer = QVBoxLayout(self.action_card)
        act_outer.setContentsMargins(12, 8, 12, 8)
        act_outer.setSpacing(6)

        act_layout = QHBoxLayout()
        act_layout.setContentsMargins(0, 0, 0, 0)
        act_layout.setSpacing(8)
        self.detail_label = CaptionLabel(self.tr("选择一行可试听、用中文对比两版差异或一键采用任一模型结果"), self.action_card)
        self.detail_label.setWordWrap(True)
        act_layout.addWidget(self.detail_label, 1)

        self.compare_chinese_btn = PushButton(FIF.LANGUAGE, self.tr("用中文对比"), self.action_card)
        self.adopt_whisper_btn = PushButton(FIF.ACCEPT, self.tr("采用 Whisper"), self.action_card)
        self.adopt_qwen_btn = PushButton(FIF.ACCEPT, self.tr("采用 Qwen3-ASR"), self.action_card)
        self.restore_orig_btn = TransparentPushButton(FIF.HISTORY, self.tr("恢复原文本"), self.action_card)
        for btn in (self.compare_chinese_btn, self.adopt_whisper_btn, self.adopt_qwen_btn, self.restore_orig_btn):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            btn.setEnabled(False)
            setFont(btn, 12)
            act_layout.addWidget(btn)
        self.compare_chinese_btn.clicked.connect(self._compare_selected_in_chinese)
        self.adopt_whisper_btn.clicked.connect(lambda: self._fill_selected_from("whisper_text"))
        self.adopt_qwen_btn.clicked.connect(lambda: self._fill_selected_from("qwen_text"))
        self.restore_orig_btn.clicked.connect(lambda: self._fill_selected_from("current_text"))
        act_outer.addLayout(act_layout)

        self.compare_result_label = CaptionLabel("", self.action_card)
        self.compare_result_label.setWordWrap(True)
        self.compare_result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.compare_result_label.hide()
        act_outer.addWidget(self.compare_result_label)
        layout.addWidget(self.action_card)

        # Bottom action buttons (strictly 1 solid PrimaryPushButton)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.listen_btn = PushButton(FIF.VOLUME, self.tr("试听选中行 (Alt+P)"), self)
        self.listen_group_btn = PushButton(FIF.VOLUME, self.tr("试听相邻疑点"), self)
        self.stop_listen_btn = TransparentPushButton(FIF.PAUSE, self.tr("停止试听"), self)
        self.cancel_btn = PushButton(self.tr("取消"), self)
        self.apply_only_btn = PushButton(self.tr("仅替换原文"), self)
        self.apply_and_translate_btn = PrimaryPushButton(FIF.SYNC, self.tr("替换原文并补齐译文"), self)
        self.reuse_gloss_checkbox.stateChanged.connect(lambda *_: self._update_apply_button_label())
        self._update_apply_button_label()
        for btn in (
            self.listen_btn,
            self.listen_group_btn,
            self.stop_listen_btn,
            self.cancel_btn,
            self.apply_only_btn,
            self.apply_and_translate_btn,
        ):
            btn.setFixedHeight(CONTROL_HEIGHT)
        self.listen_btn.setEnabled(False)
        self.stop_listen_btn.setEnabled(False)
        self.apply_only_btn.setEnabled(False)
        self.apply_and_translate_btn.setEnabled(False)

        self.listen_group_btn.setEnabled(False)
        self.listen_group_btn.clicked.connect(lambda: self._listen_selected(grouped=True))
        self.listen_btn.clicked.connect(self._listen_selected)
        self.stop_listen_btn.clicked.connect(self.audio_player.stop)
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_only_btn.clicked.connect(self._accept_only)
        self.apply_and_translate_btn.clicked.connect(self._accept_and_retranslate)

        btn_row.addWidget(self.listen_btn)
        btn_row.addWidget(self.listen_group_btn)
        btn_row.addWidget(self.stop_listen_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.apply_only_btn)
        btn_row.addWidget(self.apply_and_translate_btn)
        layout.addLayout(btn_row)

        self.audio_player.state_changed.connect(
            lambda st: self.stop_listen_btn.setEnabled(st != "idle")
        )
        self._listen_shortcut = QShortcut(QKeySequence("Alt+P"), self)
        self._listen_shortcut.activated.connect(self._listen_selected)
        self._sync_result_columns()

    def _on_mode_selector_changed(self, _index: int = 0) -> None:
        self._sync_result_columns()
        if (
            self.worker is None
            and self._active_run_mode
            and self._current_cache_mode() != self._active_run_mode
        ):
            self.status_label.setText(
                self.tr(f"已切换为「{self.mode_selector.currentText()}」，点击「重新识别」即可按新模式运行")
            )

    def _sync_result_columns(self, *_args) -> None:
        hdr_item = self.table.horizontalHeaderItem(6)
        if hdr_item is not None:
            hdr_item.setText(
                self.tr("中文参考（自动）")
                if self.auto_chinese_checkbox.isChecked()
                else self.tr("中文参考（按需）")
            )
        mode = self._active_run_mode or self._current_cache_mode()
        has_whisper = any(bool(r.whisper_text) for r in self.results)
        has_qwen = any(bool(r.qwen_text) for r in self.results)
        hide_whisper = mode.startswith("qwen_") and not has_whisper
        hide_qwen = mode.startswith("whisper_only") and not has_qwen
        self.table.setColumnHidden(3, hide_whisper)
        self.table.setColumnHidden(4, hide_qwen)
        self.adopt_whisper_btn.setVisible(not hide_whisper)
        self.adopt_qwen_btn.setVisible(not hide_qwen)

    def _row_has_diff(self, row: int) -> bool:
        if not (0 <= row < len(self.results)):
            return False
        item = self.results[row]
        if item.is_merged or not item.decode_succeeded:
            return True
        cur = (item.current_text or "").strip()
        seen_any = False
        for candidate in (item.recommended_text, item.qwen_text, item.whisper_text):
            cleaned = (candidate or "").strip()
            if cleaned:
                seen_any = True
                if cleaned != cur:
                    return True
        mp = self._multipass_details[row] if row < len(self._multipass_details) else None
        if mp is not None:
            for cand in mp.candidates:
                cleaned = (cand.text or "").strip()
                if cleaned:
                    seen_any = True
                    if cleaned != cur and not cand.matches_rejected:
                        return True
        return not seen_any

    def _apply_row_visibility_filter(self, *_args) -> None:
        only_diff = self.only_diff_checkbox.isChecked()
        for row in range(self.table.rowCount()):
            if not only_diff:
                self.table.setRowHidden(row, False)
                continue
            chk = self.table.item(row, 0)
            is_checked = chk is not None and chk.checkState() == Qt.Checked
            self.table.setRowHidden(row, (not is_checked) and (not self._row_has_diff(row)))
        cur = self.table.currentRow()
        if only_diff and 0 <= cur < self.table.rowCount() and self.table.isRowHidden(cur):
            first_visible = next((r for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)), -1)
            if first_visible >= 0:
                self.table.selectRow(first_visible)
                self._update_row_actions(first_visible)
        self._sync_apply_enabled()

    def _apply_theme_style(self):
        self.setStyleSheet(
            f"RowRetranscribeDialog {{ background-color: {rgba_css(DesignTokens.surface_dialog())}; }}"
        )
        muted = rgba_css(DesignTokens.text_muted())
        self.selection_count_label.setStyleSheet(f"color: {muted};")

    def _current_cache_mode(self) -> str:
        choice = self.mode_selector.currentIndex()
        if choice == 2:
            return "multipass_dual"
        if choice == 1:
            base = "whisper_only"
        elif self._default_multipass:
            return QWEN_FAST_MODE
        else:
            base = QWEN_SINGLE_MODE
        return base + ("_boost" if self.boost_relisten.isChecked() else "")

    @staticmethod
    def _rebind_cached_entry(
        entry: MultiPassRowResult | RowRetranscribeResult,
        *,
        row_index: int,
        row_key: str,
        source_rows: Tuple[int, ...],
    ) -> MultiPassRowResult | RowRetranscribeResult:
        payload = {
            **entry.to_dict(),
            "row_index": int(row_index),
            "row_key": str(row_key),
            "source_rows": [int(r) for r in source_rows],
        }
        if isinstance(entry, MultiPassRowResult):
            return MultiPassRowResult.from_dict(payload)
        return RowRetranscribeResult.from_dict(payload)

    def _expected_scoring_signature(self, entry) -> str:
        request = relisten_scoring_request(entry, self.subtitle_rows)
        return (
            relisten_scoring_signature(
                request, self._target_language, custom_prompt=self.custom_prompt, subtitle_config=self.subtitle_config,
            )
            if request
            else ""
        )

    @staticmethod
    def _without_scoring(entry):
        """Keep the cached model readings but drop fits/glosses scored under another context."""
        payload = {**entry.to_dict(), "scoring_signature": "", "stale_scoring": True}
        if isinstance(entry, MultiPassRowResult):
            return MultiPassRowResult.from_dict(payload)
        return RowRetranscribeResult.from_dict(payload)

    def _needs_rescoring(self, entry, *, manual=False) -> bool:
        """Re-score cached entries whose saved scores are stale or were never scored yet."""
        if self.subtitle_config is None or not entry.decode_succeeded or (not manual and not self.auto_chinese_checkbox.isChecked()):
            return False
        request = relisten_scoring_request(entry, self.subtitle_rows)
        if not request:
            return False
        if entry.stale_scoring:
            return True
        if not entry.scoring_signature:
            return not has_context_scores(entry)
        return bool(missing_scored_candidates(entry, request["candidates"]))

    def _match_cached_payload(self, mode):
        cached, missing = [], []
        is_mp = mode in (QWEN_FAST_MODE, "multipass", "multipass_dual")
        expected = MultiPassRowResult if is_mp else RowRetranscribeResult
        fast = mode.startswith("qwen_")
        for target in relisten_targets(self.rows_payload, not mode.startswith("whisper_only"), selective=fast):
            key = relisten_span_key(target["start_ms"], target["end_ms"], target["current_text"],
                                    is_merged=target["is_merged"])
            hit = self._cached_results.get(f"{mode}|{key}")
            if (isinstance(hit, expected) and hit.decode_succeeded
                    and (not target["is_merged"] or tuple(hit.member_spans) == tuple(target["member_spans"]))):
                entry = self._rebind_cached_entry(hit, row_index=target["row_index"],
                                                  row_key=target["row_key"], source_rows=target["source_rows"])
                # The key binds time and wording only. Scores also depend on the
                # original ASR, neighbours, translations and language, so re-check them.
                if entry.scoring_signature and entry.scoring_signature != self._expected_scoring_signature(entry):
                    entry = self._without_scoring(entry)
                cached.append(entry)
            elif target.get("audition_only"):
                cached.append(audition_placeholder(target, multipass=is_mp))
            else:
                missing.append(target)
        return cached, missing

    def _persist_results(self, raw_results: list, mode: str) -> None:
        if not raw_results or not mode:
            return
        for entry in raw_results:
            if not isinstance(entry, (MultiPassRowResult, RowRetranscribeResult)) or not entry.decode_succeeded:
                continue
            span_key = relisten_span_key(
                entry.start_ms,
                entry.end_ms,
                entry.current_text,
                is_merged=bool(entry.is_merged),
            )
            self._cached_results[f"{mode}|{span_key}"] = entry
        if self._on_results_ready is not None:
            try:
                self._on_results_ready(list(raw_results), mode)
            except Exception:
                pass

    def _render_results(
        self,
        raw_results: list,
        *,
        from_cache: bool = False,
        partial_cached_count: int = 0,
    ) -> None:
        ordered = sorted(
            (r for r in raw_results if isinstance(r, (MultiPassRowResult, RowRetranscribeResult))),
            key=lambda r: (0 if r.is_merged else 1, r.row_index, r.start_ms),
        )
        deduped: list = []
        seen_keys: set[tuple] = set()
        for entry in ordered:
            dedup_key = (bool(entry.is_merged), int(entry.row_index), tuple(entry.source_rows))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            deduped.append(entry)

        protected_terms = extract_glossary_source_terms(self.custom_prompt)
        normalized: List[RowRetranscribeResult] = []
        mp_details: List[Optional[MultiPassRowResult]] = []
        for entry in deduped:
            mp = entry if isinstance(entry, MultiPassRowResult) else entry.to_multipass_result()
            if protected_terms:
                mp = apply_multipass_context_ranking(mp, protected_terms=protected_terms)
            normalized.append(mp.to_row_result())
            mp_details.append(mp)

        self._raw_entries = deduped
        self.results = normalized
        self._multipass_details = mp_details
        self.restored_from_cache = bool(from_cache)
        self._populate_table()
        self._sync_result_columns()
        self.rescore_chinese_btn.setEnabled(bool(self._multipass_details) and self.subtitle_config is not None)
        has_any_gloss = any(
            (mp is not None and any(c.chinese_gloss for c in mp.candidates))
            for mp in self._multipass_details
        )
        gloss_hint = (
            "结合最右侧「中文参考」与试听，勾选满意的行一键替换即可。"
            if (has_any_gloss or self.auto_chinese_checkbox.isChecked())
            else "需要译文对照时可点「生成中文参考」或下方「用中文对比」；勾选满意的行一键替换即可。"
        )
        if self.results:
            first_visible = next((r for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)), 0)
            self.table.selectRow(first_visible)
            self._update_row_actions(first_visible)
            self.listen_btn.setEnabled(True)
            self.cancel_btn.setText(self.tr("关闭"))
            self.cancel_btn.setToolTip(
                self.tr("关闭弹窗；重听结果已自动保存，稍后可在核查页直接查看或再次打开批量重听")
            )
            if from_cache:
                self.status_label.setText(
                    self.tr(f"已恢复上次保存的重听结果（共 {len(self.results)} 项）。可直接勾选替换，或点击「重新识别」刷新。")
                )
            elif partial_cached_count > 0:
                self.status_label.setText(
                    self.tr(
                        f"重听完成（共 {len(self.results)} 项，其中 {partial_cached_count} 项直接复用已保存结果，新结果已自动保存）。"
                        "勾选满意的行一键替换，或直接关闭稍后处理。"
                    )
                )
            elif self._on_results_ready is not None:
                self.status_label.setText(
                    self.tr(
                        f"重听完成（共 {len(self.results)} 项，结果已自动保存，关闭弹窗或软件后下次无需重跑）。{gloss_hint}"
                    )
                )
            else:
                self.status_label.setText(
                    self.tr(f"重听完成（共 {len(self.results)} 项）。{gloss_hint}")
                )
        else:
            self.status_label.setText(self.tr("没有可重听的字幕行"))
        self._sync_apply_enabled()

    def _trigger_manual_rescore(self) -> None:
        if self.worker is not None or self.subtitle_config is None or not self._raw_entries:
            return
        # Keep the original result type, untouched rows and the user's offline preference.
        self._rescore_attempted = False
        if not self._start_rescore(self._raw_entries, force_all=True):
            self.status_label.setText(self.tr("没有需要生成中文参考的新候选"))

    def _start_rescore(self, cached: list, *, keep: Sequence = (), force_all: bool = False) -> bool:
        """Re-score cached readings whose saved context scores are stale. No audio is decoded."""
        if self._rescore_attempted and not force_all:
            return False
        stale = [
            entry for entry in cached
            if self._needs_rescoring(entry, manual=force_all)
        ]
        if not stale:
            return False
        self._rescore_attempted = True
        stale_ids = {id(entry) for entry in stale}
        entries = [*keep, *cached]
        self._pending_cached_entries = [entry for entry in entries if id(entry) not in stale_ids]
        self._rescore_fallback = stale
        self.busy_bar.show()
        self.busy_bar.start()
        self.rerun_btn.setEnabled(False)
        self.rescore_chinese_btn.setEnabled(False)
        self.status_label.setText(
            self.tr(f"已复用 {len(entries)} 项重听读数，其中 {len(stale)} 项正在按当前语境生成中文参考…")
        )
        self.worker = RelistenRescoreThread(
            stale,
            subtitle_rows=self.subtitle_rows,
            subtitle_config=self.subtitle_config,
            custom_prompt=self.custom_prompt,
            target_language=self._target_language,
        )
        self.worker.progress.connect(self._on_retranscribe_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()
        return True

    def _start_worker(self, *, force: bool = False):
        self._stop_workers()
        self._compare_cache.clear()
        self._pending_cached_entries = []
        self._rescore_fallback = []
        self._rescore_attempted = False
        self.restored_from_cache = False
        self.compare_chinese_btn.setEnabled(False)
        self.compare_result_label.hide()
        self.audio_player.stop()

        self._started_at = perf_counter()
        mode = self._current_cache_mode()
        self._active_run_mode = mode
        self._sync_result_columns()
        run_payload = list(self.rows_payload)
        targets_override = None

        if not force and self._cached_results and run_payload:
            cached_entries, missing_payload = self._match_cached_payload(mode)
            if cached_entries and not missing_payload:
                if self._start_rescore(cached_entries):
                    return
                self.busy_bar.stop()
                self.busy_bar.hide()
                self.rerun_btn.setEnabled(True)
                self._render_results(cached_entries, from_cache=True)
                return
            if cached_entries and missing_payload:
                self._pending_cached_entries = cached_entries
                targets_override = missing_payload
                required = {idx for target in missing_payload for idx in target["source_rows"]}
                run_payload = [item for item in run_payload if item[0] in required]

        self.busy_bar.show()
        self.busy_bar.start()
        self.rerun_btn.setEnabled(False)
        self.rescore_chinese_btn.setEnabled(False)
        self.select_all_btn.setEnabled(False)
        self.clear_all_btn.setEnabled(False)
        self.selection_count_label.setText("")
        self.apply_only_btn.setEnabled(False)
        self.apply_and_translate_btn.setEnabled(False)
        self.listen_btn.setEnabled(False)
        self.listen_group_btn.setEnabled(False)
        self.cancel_btn.setText(self.tr("取消"))
        self.cancel_btn.setToolTip("")
        qwen_only = mode.startswith("qwen_")
        whisper_only = mode.startswith("whisper_only")
        self.title_label.setText(
            self.tr("本地千问快速重听") if qwen_only else self.tr("Whisper 补听" if whisper_only else "本地双模型深度重听")
        )
        if targets_override is not None:
            hits = sum(entry.decode_succeeded for entry in self._pending_cached_entries)
            merges = sum(t["is_merged"] for t in targets_override)
            detail = self.tr(f"（含 {merges} 个合并整段）") if merges else ""
            self.status_label.setText(self.tr(f"已复用 {hits} 项缓存，正补充重听 {len(targets_override)} 项{detail}…"))
        elif whisper_only:
            self.status_label.setText(self.tr("正在使用 Whisper 补听…"))
        elif mode in (QWEN_FAST_MODE, "multipass_dual"):
            self.status_label.setText(
                self.tr("正在使用常驻 Qwen3-ASR 单模快速重听…")
                if qwen_only
                else self.tr("正在运行深度双模重听（Whisper + Qwen3-ASR + 扩窗）…")
            )
        else:
            self.status_label.setText(
                self.tr("正在使用 Qwen3-ASR 快速重听…")
            )
        if mode in (QWEN_FAST_MODE, "multipass_dual"):
            self.worker = MultiPassRetranscribeThread(
                self.media_path,
                run_payload,
                self.transcribe_config,
                subtitle_rows=self.subtitle_rows,
                subtitle_config=self.subtitle_config,
                custom_prompt=self.custom_prompt,
                targets_override=targets_override,
                auto_chinese_gloss=self.auto_chinese_checkbox.isChecked(),
                target_language=self._target_language,
                qwen_only=qwen_only,
            )
        else:
            self.worker = RowRetranscribeThread(
                self.media_path,
                run_payload,
                self.transcribe_config,
                boost_audio=self.boost_relisten.isChecked(),
                include_merged=not whisper_only,
                whisper_only=whisper_only,
                targets_override=targets_override,
                subtitle_rows=self.subtitle_rows,
                subtitle_config=self.subtitle_config,
                custom_prompt=self.custom_prompt,
                auto_chinese_gloss=self.auto_chinese_checkbox.isChecked(),
                target_language=self._target_language,
                qwen_only=qwen_only,
            )
        self.worker.progress.connect(self._on_retranscribe_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    @pyqtSlot(int, str)
    def _on_retranscribe_progress(self, percent: int, message: str):
        if self.sender() is self.worker:
            self.status_label.setText(message)

    @pyqtSlot(str)
    def _on_error(self, message: str):
        if self.sender() is not self.worker:
            return
        self.worker = None
        self.busy_bar.stop()
        self.busy_bar.hide()
        self.rerun_btn.setEnabled(True)
        # A failed re-score still shows the cached readings, just without context scores.
        pending = list(self._pending_cached_entries) + list(self._rescore_fallback)
        self._pending_cached_entries = []
        self._rescore_fallback = []
        if pending:
            self._render_results(pending, from_cache=True)
            hits = sum(entry.decode_succeeded for entry in pending)
            self.status_label.setText(
                self.tr(f"补充重听失败（已恢复 {hits} 项保存结果）：") + message
            )
        else:
            self.status_label.setText(self.tr("重听失败：") + message)
            self._update_row_actions(self.table.currentRow())

    @pyqtSlot(list)
    def _on_finished(self, results: List[RowRetranscribeResult]):
        if self.sender() is not None and self.sender() is not self.worker:
            return
        self.worker = None
        self.busy_bar.stop()
        self.busy_bar.hide()
        self.rerun_btn.setEnabled(True)
        fresh_results = [with_verification_spans(entry, self._verification_spans) for entry in results or ()]
        mode = self._active_run_mode or self._current_cache_mode()
        self._persist_results(fresh_results, mode)
        rescored = bool(self._rescore_fallback)
        pending = list(self._pending_cached_entries)
        self._pending_cached_entries = []
        self._rescore_fallback = []
        combined = pending + fresh_results
        # Partially cached runs decode the missing rows first; stale cached scores follow.
        if not rescored and self._start_rescore(pending, keep=fresh_results):
            return
        if rescored:
            self._render_results(combined, from_cache=True)
            self.status_label.setText(
                self.tr(f"已复用保存的重听读数，并按当前语境重新评分（共 {len(combined)} 项）。")
            )
            return
        hits = sum(r.decode_succeeded for r in pending)
        self._render_results(combined, from_cache=False, partial_cached_count=hits)
        if self._started_at and fresh_results:
            decoded = sum(r.decode_succeeded for r in fresh_results)
            seconds = perf_counter() - self._started_at
            self.status_label.setText(
                f"选中 {len(self.rows_payload)} 行 · 复用 {hits} 项 · 新识别 {decoded} 项 · "
                f"未识别 {len(fresh_results) - decoded} 项 · 用时 {seconds:.1f} 秒"
            )

    @staticmethod
    def _format_span(row_key: str, start_ms: int, end_ms: int) -> str:
        s = ASRDataSeg._ms_to_srt_time(start_ms).replace(",", ".")[:10]
        e = ASRDataSeg._ms_to_srt_time(end_ms).replace(",", ".")[:10]
        return f"#{row_key}\n{s}–{e}"

    def _populate_table(self):
        self._populating = True
        self._explicit_choices.clear()
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(self.results))
            m_font = mono_font(11)
            for row, item in enumerate(self.results):
                check_item = QTableWidgetItem()
                check_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                # A merged replacement changes row boundaries and must be selected explicitly.
                default_checked = (
                    (not item.is_merged)
                    and bool(item.recommended_text)
                    and item.recommended_text.strip() != item.current_text.strip()
                )
                mp = self._multipass_details[row] if row < len(self._multipass_details) else None
                if mp and mp.needs_audition:
                    default_checked = False
                    check_item.setText(self.tr("需试听"))
                check_item.setCheckState(Qt.Checked if default_checked else Qt.Unchecked)
                self.table.setItem(row, 0, check_item)

                span_item = QTableWidgetItem(self._format_span(item.row_key, item.start_ms, item.end_ms))
                span_item.setFont(m_font)
                span_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, 1, span_item)

                orig_item = QTableWidgetItem(item.current_text)
                orig_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, 2, orig_item)

                w_item = QTableWidgetItem(item.whisper_text or "—")
                w_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, 3, w_item)

                q_item = QTableWidgetItem(item.qwen_text or "—")
                q_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, 4, q_item)

                final_item = QTableWidgetItem(item.recommended_text or item.current_text)
                final_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
                final_item.setToolTip(item.status_note)
                self.table.setItem(row, 5, final_item)

                gloss_text = self._format_row_chinese_gloss(row, item)
                gloss_item = QTableWidgetItem(gloss_text)
                gloss_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                gloss_item.setToolTip(gloss_text)
                self.table.setItem(row, 6, gloss_item)

                est_lines = max(
                    2,
                    gloss_text.count("\n") + 1,
                    (len(item.recommended_text or item.current_text or "") // 18) + 1,
                    (len(gloss_text) // 22) + 1,
                )
                self.table.setRowHeight(row, max(54, min(140, est_lines * 20 + 18)))
        finally:
            self._populating = False
            self.table.setUpdatesEnabled(True)
        self._apply_row_visibility_filter()

    def _format_row_chinese_gloss(self, row: int, item: RowRetranscribeResult) -> str:
        mp = self._multipass_details[row] if row < len(self._multipass_details) else None
        if mp is not None and mp.candidates:
            lines = []
            for cand in mp.candidates[:2]:
                if cand.chinese_gloss:
                    prefix = "同旧文：" if cand.matches_rejected else ""
                    fit_tail = f"（{cand.fit_note}）" if cand.fit_note else ""
                    lines.append(f"{prefix}{cand.chinese_gloss}{fit_tail}")
                else:
                    prefix = "同旧文：" if cand.matches_rejected else "新候选："
                    lines.append(f"{prefix}{cand.text}")
            return "\n".join(lines)
        gmap = getattr(item, "chinese_gloss_map", None) or {}
        if gmap:
            lines = []
            for txt in dict.fromkeys((item.recommended_text, item.whisper_text, item.qwen_text)):
                if txt and txt in gmap:
                    entry = gmap[txt]
                    zh = entry.get("chinese", "")
                    note = entry.get("note", "")
                    line = f"{zh}" + (f"（{note}）" if note else "")
                    if line and line not in lines:
                        lines.append(line)
            if lines:
                return "\n".join(lines[:2])
        return "未生成（点上方「生成中文参考」或下方「用中文对比」）"

    def _on_item_changed(self, item: QTableWidgetItem):
        if self._populating or item is None:
            return
        row = item.row()
        if not (0 <= row < len(self.results)):
            return
        if item.column() in (0, 5):
            self._explicit_choices.add(row)
        if item.column() == 0 and item.checkState() == Qt.Checked:
            target = self.results[row]
            self._populating = True
            try:
                if target.is_merged:
                    for other_row, other in enumerate(self.results):
                        if not other.is_merged and other.row_index in target.source_rows:
                            chk = self.table.item(other_row, 0)
                            if chk is not None:
                                chk.setCheckState(Qt.Unchecked)
                else:
                    for other_row, other in enumerate(self.results):
                        if other.is_merged and target.row_index in other.source_rows:
                            chk = self.table.item(other_row, 0)
                            if chk is not None:
                                chk.setCheckState(Qt.Unchecked)
            finally:
                self._populating = False
        elif item.column() == 5:
            # Editing final text auto-checks that row if non-empty
            if item.text().strip():
                chk = self.table.item(row, 0)
                if chk is not None and chk.checkState() != Qt.Checked:
                    chk.setCheckState(Qt.Checked)
        self._sync_apply_enabled()

    def _selectable_rows_for_select_all(self) -> List[int]:
        """Return conflict-free adoptable table row indices for one-click Select All.

        Prefers individual rows over overlapping merged spans to honor mutual exclusion,
        while still including standalone merged spans that have no individual counterparts.
        """
        only_diff = self.only_diff_checkbox.isChecked()
        individual_rows: List[int] = []
        covered_source_rows: Set[int] = set()
        for row, item in enumerate(self.results):
            if row >= self.table.rowCount() or item.is_merged:
                continue
            if only_diff and self.table.isRowHidden(row):
                continue
            text_item = self.table.item(row, 5)
            if text_item is not None and text_item.text().strip():
                individual_rows.append(row)
                covered_source_rows.add(item.row_index)
                covered_source_rows.update(item.source_rows or ())

        selected: List[int] = list(individual_rows)
        for row, item in enumerate(self.results):
            if row >= self.table.rowCount() or not item.is_merged:
                continue
            if only_diff and self.table.isRowHidden(row):
                continue
            text_item = self.table.item(row, 5)
            if text_item is None or not text_item.text().strip():
                continue
            src_set = set(item.source_rows or ())
            if not src_set.intersection(covered_source_rows):
                selected.append(row)
                covered_source_rows.update(src_set)
        return sorted(selected)

    def _select_all_rows(self) -> None:
        selectable = set(self._selectable_rows_for_select_all())
        if not selectable:
            return
        self._populating = True
        try:
            for row in range(self.table.rowCount()):
                chk = self.table.item(row, 0)
                if chk is None:
                    continue
                if row in selectable:
                    chk.setCheckState(Qt.Checked)
                    self._explicit_choices.add(row)
                else:
                    chk.setCheckState(Qt.Unchecked)
        finally:
            self._populating = False
        self._sync_apply_enabled()

    def _clear_all_rows(self) -> None:
        self._populating = True
        try:
            for row in range(self.table.rowCount()):
                chk = self.table.item(row, 0)
                if chk is not None:
                    chk.setCheckState(Qt.Unchecked)
        finally:
            self._populating = False
        self._sync_apply_enabled()

    def _sync_apply_enabled(self):
        checked_rows = {
            r
            for r in range(self.table.rowCount())
            if self.table.item(r, 0) is not None and self.table.item(r, 0).checkState() == Qt.Checked
        }
        has_checked = bool(checked_rows)
        selectable = set(self._selectable_rows_for_select_all())
        can_select_all = self.worker is None and bool(selectable) and not selectable.issubset(checked_rows)
        self.select_all_btn.setEnabled(can_select_all)
        self.clear_all_btn.setEnabled(self.worker is None and has_checked)
        if self.results and self.worker is None:
            diff_count = sum(1 for r in range(len(self.results)) if self._row_has_diff(r))
            self.selection_count_label.setText(
                self.tr(f"已选 {len(checked_rows)} / {len(selectable)} 项 · 有差异 {diff_count} 项")
            )
        else:
            self.selection_count_label.setText("")
        self.apply_only_btn.setEnabled(has_checked)
        self.apply_and_translate_btn.setEnabled(has_checked)

    def _update_row_actions(self, row: int):
        valid = 0 <= row < len(self.results)
        self.listen_btn.setEnabled(valid)
        self.listen_group_btn.setEnabled(valid)
        if not valid:
            self.compare_chinese_btn.setEnabled(False)
            self.adopt_whisper_btn.setEnabled(False)
            self.adopt_qwen_btn.setEnabled(False)
            self.restore_orig_btn.setEnabled(False)
            self.compare_result_label.hide()
            self.detail_label.setText(self.tr("选择一行可试听、用中文对比两版差异或一键采用任一模型结果"))
            return
        item = self.results[row]
        can_compare = self.worker is None and self._compare_worker is None
        self.compare_chinese_btn.setEnabled(can_compare and bool(item.whisper_text or item.qwen_text or item.current_text))
        self.adopt_whisper_btn.setEnabled(bool(item.whisper_text))
        self.adopt_qwen_btn.setEnabled(bool(item.qwen_text))
        self.restore_orig_btn.setEnabled(bool(item.current_text))
        extra = f" · 音量 {item.audio_metrics['rms_db']:.1f} dB" if item.audio_metrics and "rms_db" in item.audio_metrics else ""
        gloss_hint = ""
        mp = self._multipass_details[row] if row < len(self._multipass_details) else None
        if mp is not None and mp.candidates and mp.candidates[0].chinese_gloss:
            top = mp.candidates[0]
            gloss_hint = f" · 中文参考：{top.chinese_gloss}"
        self.detail_label.setText(f"第 #{item.row_key} 项：{item.status_note}{gloss_hint}{extra}")
        cached = self._compare_cache.get(row)
        if self._compare_request is not None and self._compare_request[0] == row:
            self.compare_result_label.setText(self.tr("正在结合前后中文语境对比两版差异…"))
            self.compare_result_label.show()
        elif cached:
            self.compare_result_label.setText(cached)
            self.compare_result_label.show()
        else:
            self.compare_result_label.hide()

    def _surrounding_context_for_item(self, item: RowRetranscribeResult, window: int = 2):
        if not self.subtitle_rows:
            return [], [], ""
        source_rows = sorted(item.source_rows) if item.source_rows else ([item.row_index] if item.row_index >= 0 else [])
        if not source_rows:
            return [], [], ""
        ctx = relisten_context_for_rows(self.subtitle_rows, source_rows, window=window)
        return ctx["before"], ctx["after"], ctx["current_translation"]

    def _compare_selected_in_chinese(self):
        row = self.table.currentRow()
        if not (0 <= row < len(self.results)) or self.worker is not None or self._compare_worker is not None:
            return
        item = self.results[row]

        # Pick the two most informative distinct candidates to compare
        if item.whisper_text and item.qwen_text and item.whisper_text != item.qwen_text:
            label_a, text_a = "Whisper 重听", item.whisper_text
            label_b, text_b = "Qwen3-ASR 重听", item.qwen_text
        else:
            alt_label = "Whisper 重听" if item.whisper_text else "Qwen3-ASR 重听"
            alt_text = item.whisper_text or item.qwen_text
            label_a, text_a = "当前原文", item.current_text
            label_b, text_b = (alt_label, alt_text) if alt_text and alt_text != item.current_text else ("", "")
        if not text_a and text_b:
            label_a, text_a, label_b, text_b = label_b, text_b, "", ""

        before, after, cur_tr = self._surrounding_context_for_item(item)
        try:
            sub_cfg = self.subtitle_config
            if sub_cfg is None:
                from app.core.task_factory import TaskFactory

                sub_cfg = TaskFactory.create_subtitle_task(file_path="subtitle.srt").subtitle_config

            worker = CompareCandidatesThread({
                "label_a": label_a,
                "text_a": text_a,
                "label_b": label_b,
                "text_b": text_b,
                "current_translation": cur_tr,
                "before_context": before,
                "after_context": after,
                "subtitle_config": sub_cfg,
                "custom_prompt": self.custom_prompt,
            })
            self._compare_worker = worker
            self._compare_request = (row, label_a, label_b)
            worker.ready.connect(self._on_compare_ready)
            worker.error.connect(self._on_compare_error)
            self._update_row_actions(row)
            worker.start()
        except Exception as error:
            self._compare_worker = None
            self._compare_request = None
            self._update_row_actions(row)
            self.compare_result_label.setText(self.tr("中文对比失败：") + str(error))
            self.compare_result_label.show()

    def _take_comparison_request(self) -> Optional[tuple[int, str, str]]:
        if self._compare_request is None or self.sender() is not self._compare_worker:
            return None
        request = self._compare_request
        self._compare_worker = None
        self._compare_request = None
        return request

    @pyqtSlot(object)
    def _on_compare_ready(self, result):
        request = self._take_comparison_request()
        if request is None:
            return
        row, label_a, label_b = request
        formatted = result.format_display(label_a=label_a or "候选 A", label_b=label_b or "候选 B")
        self._compare_cache[row] = formatted
        self._update_row_actions(self.table.currentRow())

    @pyqtSlot(str)
    def _on_compare_error(self, message: str):
        request = self._take_comparison_request()
        if request is None:
            return
        current_row = self.table.currentRow()
        self._update_row_actions(current_row)
        if current_row == request[0]:
            self.compare_result_label.setText(self.tr("中文对比失败：") + message)
            self.compare_result_label.show()

    def _fill_selected_from(self, field_name: str):
        row = self.table.currentRow()
        if not (0 <= row < len(self.results)):
            return
        text = getattr(self.results[row], field_name, "") or ""
        if not text:
            return
        cell = self.table.item(row, 5)
        if cell is not None:
            cell.setText(text)
            chk = self.table.item(row, 0)
            if chk is not None:
                chk.setCheckState(Qt.Checked)

    def _listen_selected(self, _checked=False, *, grouped=False):
        row = self.table.currentRow()
        if not (0 <= row < len(self.results)):
            return
        item = self.results[row]
        start, end = item.start_ms, item.end_ms
        if grouped and not item.is_merged:
            for group in group_relisten_rows(self.rows_payload):
                if any(row[0] == item.row_index for row in group):
                    start, end = group[0][2], max(row[3] for row in group)
                    break
        pad = 1000 if self.context_preview.isChecked() else 250
        preview_media = (
            self.original_media_path
            if (self.original_media_path and self.original_audio.isChecked())
            else self.media_path
        )
        self.audio_player.play_segment(
            preview_media,
            start, end,
            pad_ms=pad,
            boost_audio=self.boost_relisten.isChecked(),
        )

    def _accept_only(self):
        self.retranslate_after_accept = False
        self.accept()

    def _accept_and_retranslate(self):
        self.retranslate_after_accept = True
        self.accept()

    def _update_apply_button_label(self):
        if self.reuse_gloss_checkbox.isEnabled() and self.reuse_gloss_checkbox.isChecked():
            self.apply_and_translate_btn.setText(self.tr("替换原文并补齐译文"))
            self.apply_and_translate_btn.setToolTip(
                self.tr("优先直接复用已有中文参考译文（省 API），仅对无参考译文或手动改写的行调用翻译 API")
            )
        else:
            self.apply_and_translate_btn.setText(self.tr("替换原文并重新翻译"))
            self.apply_and_translate_btn.setToolTip(
                self.tr("替换选中原文，并对所有勾选行重新调用翻译 API")
            )

    def _gloss_for_text(self, row: int, text: str) -> str:
        target = (text or "").strip()
        if not target or not (0 <= row < len(self.results)):
            return ""
        mp = self._multipass_details[row] if row < len(self._multipass_details) else None
        if mp is None:
            mp = self.results[row].to_multipass_result()
        candidate = mp.candidate_for(target)
        return candidate.reusable_gloss if candidate else ""

    def selected_replacements(self) -> List[dict]:
        """Return adopted row replacement payloads."""
        chosen: List[dict] = []
        reuse_gloss = (
            self.retranslate_after_accept
            and self.reuse_gloss_checkbox.isEnabled()
            and self.reuse_gloss_checkbox.isChecked()
            and is_chinese_target_language(self._target_language)
        )
        for row, item in enumerate(self.results):
            chk = self.table.item(row, 0)
            text_item = self.table.item(row, 5)
            if chk is None or chk.checkState() != Qt.Checked or text_item is None:
                continue
            new_text = text_item.text().strip()
            if not new_text:
                continue
            payload = {
                "is_merged": item.is_merged,
                "row_index": item.row_index,
                "source_rows": item.source_rows,
                "start_ms": item.start_ms,
                "end_ms": item.end_ms,
                "text": new_text,
            }
            mp = self._multipass_details[row] if row < len(self._multipass_details) else None
            if mp:
                payload["relisten_choice"] = mp.choice_record(new_text, explicit=row in self._explicit_choices)
            if reuse_gloss:
                gloss = self._gloss_for_text(row, new_text)
                if gloss:
                    payload["translated_text"] = gloss
                    payload["translation_language"] = self._target_language
            chosen.append(payload)
        return chosen

    def _stop_workers(self):
        worker = self.worker
        compare_worker = self._compare_worker
        self.worker = None
        self._compare_worker = None
        self._compare_request = None
        if worker is not None:
            for sig, slot in (
                (worker.progress, self._on_retranscribe_progress),
                (worker.finished, self._on_finished),
                (worker.error, self._on_error),
            ):
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            worker.stop()
        if compare_worker is not None:
            for sig, slot in (
                (compare_worker.ready, self._on_compare_ready),
                (compare_worker.error, self._on_compare_error),
            ):
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            compare_worker.stop()

    def done(self, result: int):
        self._stop_workers()
        self.audio_player.stop()
        super().done(result)

    def closeEvent(self, event):
        self._stop_workers()
        self.audio_player.cleanup()
        super().closeEvent(event)


RELISTEN_BUCKET_TRANSLATION = "translation"
RELISTEN_BUCKET_ASR = "asr"
RELISTEN_BUCKET_OTHER = "other"

RELISTEN_BUCKET_ORDER = (
    RELISTEN_BUCKET_TRANSLATION,
    RELISTEN_BUCKET_ASR,
    RELISTEN_BUCKET_OTHER,
)

RELISTEN_BUCKET_LABELS = {
    RELISTEN_BUCKET_TRANSLATION: "译文与校正",
    RELISTEN_BUCKET_ASR: "ASR 异常",
    RELISTEN_BUCKET_OTHER: "其他核查项",
}

_SCOPE_PRIORITY_TONES = {
    PRIORITY_HIGH: "danger",
    PRIORITY_MEDIUM: "warning",
    PRIORITY_LOW: "neutral",
}


def _fmt_ms_compact(ms: int) -> str:
    ms = max(0, int(ms))
    total_s = ms // 1000
    m, s = divmod(total_s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@dataclass
class RelistenCandidateRow:
    """One deduplicated subtitle row candidate available for batch re-listening."""

    row_index: int
    row_key: str
    start_ms: int
    end_ms: int
    original_text: str
    translated_text: str = ""
    is_ignored: bool = False
    is_cached: bool = False
    category_priorities: Dict[str, str] = field(default_factory=dict)
    category_details: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    is_preselected: bool = False
    skip_reason: str = ""
    has_legacy_cache: bool = False

    def effective_priority(self, buckets: Optional[Set[str]] = None) -> Optional[str]:
        if buckets is None:
            prios = list(self.category_priorities.values())
        else:
            prios = [
                self.category_priorities[b]
                for b in buckets
                if b in self.category_priorities
            ]
        if not prios:
            return None
        return min(prios, key=lambda p: PRIORITY_ORDER.get(p, 99))

    def display_category_label(self, buckets: Optional[Set[str]] = None) -> str:
        active = (
            [b for b in RELISTEN_BUCKET_ORDER if b in self.category_priorities]
            if buckets is None
            else [b for b in RELISTEN_BUCKET_ORDER if b in buckets and b in self.category_priorities]
        )
        if not active:
            return "手动选中" if self.is_preselected else "字幕行"
        return " / ".join(RELISTEN_BUCKET_LABELS.get(b, b) for b in active)

    def display_summary(self, buckets: Optional[Set[str]] = None) -> str:
        active = (
            [b for b in RELISTEN_BUCKET_ORDER if b in self.category_priorities]
            if buckets is None
            else [b for b in RELISTEN_BUCKET_ORDER if b in buckets and b in self.category_priorities]
        )
        if active:
            best_bucket = min(
                active,
                key=lambda b: PRIORITY_ORDER.get(self.category_priorities.get(b, PRIORITY_LOW), 99),
            )
            title, summary = self.category_details.get(best_bucket, ("", ""))
            if summary:
                return f"{title} ｜ {summary}" if title and title not in summary else summary
            if title:
                return title
        return self.translated_text or self.original_text or "（无文本）"


class BatchRelistenScopeDialog(QDialog):
    """Interactive scope & row picker launched before running batch local re-listening."""

    def __init__(
        self,
        candidates: Sequence[RelistenCandidateRow],
        parent=None,
        *,
        initial_filter: str = "all",
        initial_high_only: bool = False,
        has_preselected: bool = False,
        has_gap_only_tab: bool = False,
    ):
        super().__init__(parent)
        self._all_candidates: List[RelistenCandidateRow] = list(candidates)
        self._initial_filter = str(initial_filter or "all")
        self._initial_high_only = bool(initial_high_only)
        self._has_preselected = bool(
            has_preselected and any(c.is_preselected for c in self._all_candidates)
        )
        self._has_gap_only_tab = bool(has_gap_only_tab)
        self._has_other_bucket = any(
            RELISTEN_BUCKET_OTHER in c.category_priorities for c in self._all_candidates
        )
        self._visible_rows: List[RelistenCandidateRow] = []
        self._manually_unchecked: Set[int] = set()
        self._manually_checked: Set[int] = set()
        self._populating = False

        self.setWindowTitle(self.tr("选择批量重听范围"))
        self.resize(880, 560)
        self.setMinimumSize(700, 440)
        self._init_ui()
        apply_page_font(self)
        self._apply_initial_filters()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)
        self._refresh_table()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        self.title_label = BodyLabel(self.tr("选择要批量重听的字幕行"), self)
        setFont(self.title_label, 16, QFont.DemiBold)
        hint_text = (
            self.tr("漏句候选请使用顶部「漏句复查」；下方可按分类与优先级自由组合筛选已有字幕行并逐行勾选。")
            if self._has_gap_only_tab
            else self.tr("可按来源分类与优先级别自由组合（例如「译文与校正」+「高优先」），也可在下方逐行勾选或取消。")
        )
        self.subtitle_label = CaptionLabel(hint_text, self)
        self.subtitle_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        layout.addWidget(self.subtitle_label)

        # Scope filter card
        self.filter_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        fc_layout = QVBoxLayout(self.filter_card)
        fc_layout.setContentsMargins(14, 10, 14, 10)
        fc_layout.setSpacing(8)

        # Optional preselected-only row (shown when user multi-selected rows before opening)
        self.preselected_only_cb: Optional[CheckBox] = None
        if self._has_preselected:
            pre_cnt = sum(1 for c in self._all_candidates if c.is_preselected)
            pre_row = QHBoxLayout()
            pre_row.setContentsMargins(0, 0, 0, 0)
            pre_row.setSpacing(10)
            self.preselected_only_cb = CheckBox(
                self.tr(f"仅显示刚选中的 {pre_cnt} 行"), self.filter_card
            )
            self.preselected_only_cb.setChecked(True)
            self.preselected_only_cb.stateChanged.connect(self._on_scope_filter_changed)
            pre_hint = CaptionLabel(
                self.tr("（取消勾选可改按下方分类与优先级自由选择）"), self.filter_card
            )
            pre_row.addWidget(self.preselected_only_cb)
            pre_row.addWidget(pre_hint)
            pre_row.addStretch(1)
            fc_layout.addLayout(pre_row)

        # Category checkboxes row
        cat_row = QHBoxLayout()
        cat_row.setContentsMargins(0, 0, 0, 0)
        cat_row.setSpacing(14)
        cat_caption = CaptionLabel(self.tr("来源分类："), self.filter_card)
        cat_caption.setFixedWidth(68)
        cat_row.addWidget(cat_caption)

        self.cat_translation_cb = CheckBox(self.tr("译文与校正"), self.filter_card)
        self.cat_asr_cb = CheckBox(self.tr("ASR 异常"), self.filter_card)
        self.cat_other_cb = CheckBox(self.tr("其他核查项"), self.filter_card)
        self._category_checkboxes: Dict[str, CheckBox] = {
            RELISTEN_BUCKET_TRANSLATION: self.cat_translation_cb,
            RELISTEN_BUCKET_ASR: self.cat_asr_cb,
            RELISTEN_BUCKET_OTHER: self.cat_other_cb,
        }
        for bucket, cb in self._category_checkboxes.items():
            cb.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            cb.stateChanged.connect(self._on_scope_filter_changed)
            if bucket == RELISTEN_BUCKET_OTHER and not self._has_other_bucket:
                cb.hide()
            else:
                cat_row.addWidget(cb)
        cat_row.addStretch(1)
        fc_layout.addLayout(cat_row)

        # Priority checkboxes row
        prio_row = QHBoxLayout()
        prio_row.setContentsMargins(0, 0, 0, 0)
        prio_row.setSpacing(14)
        prio_caption = CaptionLabel(self.tr("优先级别："), self.filter_card)
        prio_caption.setFixedWidth(68)
        prio_row.addWidget(prio_caption)

        self.prio_high_cb = CheckBox(self.tr("高优先"), self.filter_card)
        self.prio_medium_cb = CheckBox(self.tr("中优先"), self.filter_card)
        self.prio_low_cb = CheckBox(self.tr("低风险"), self.filter_card)
        self._priority_checkboxes: Dict[str, CheckBox] = {
            PRIORITY_HIGH: self.prio_high_cb,
            PRIORITY_MEDIUM: self.prio_medium_cb,
            PRIORITY_LOW: self.prio_low_cb,
        }
        for cb in self._priority_checkboxes.values():
            cb.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            cb.stateChanged.connect(self._on_scope_filter_changed)
            prio_row.addWidget(cb)
        prio_row.addStretch(1)
        fc_layout.addLayout(prio_row)

        # Options + quick select buttons row
        opt_row = QHBoxLayout()
        opt_row.setContentsMargins(0, 0, 0, 0)
        opt_row.setSpacing(12)
        self.exclude_ignored_cb = CheckBox(self.tr("排除已标为免译/拟声"), self.filter_card)
        self.exclude_ignored_cb.setChecked(True)
        self.exclude_ignored_cb.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.exclude_ignored_cb.stateChanged.connect(self._on_scope_filter_changed)

        self.skip_cached_cb = CheckBox(self.tr("仅选未缓存行"), self.filter_card)
        self.skip_cached_cb.setChecked(not self._has_preselected)
        self.skip_cached_cb.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.skip_cached_cb.setToolTip(
            self.tr("自动取消勾选已有千问快听缓存的行，只勾选尚未千问快听的行")
        )
        self.skip_cached_cb.stateChanged.connect(self._on_skip_cached_changed)

        self.select_all_scope_btn = TransparentPushButton(FIF.CHECKBOX, self.tr("选择全部"), self.filter_card)
        self.select_all_scope_btn.setToolTip(self.tr("勾选全部分类与全部优先级，一键选中所有候选行"))
        self.select_all_btn = TransparentPushButton(self.tr("全选当前列表"), self.filter_card)
        self.clear_all_btn = TransparentPushButton(self.tr("取消全选"), self.filter_card)
        for btn in (self.select_all_scope_btn, self.select_all_btn, self.clear_all_btn):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            setFont(btn, 12)
        self.select_all_scope_btn.clicked.connect(self._select_all_scope)
        self.select_all_btn.clicked.connect(self._select_all_visible)
        self.clear_all_btn.clicked.connect(self._clear_all_visible)

        opt_row.addWidget(self.exclude_ignored_cb)
        opt_row.addWidget(self.skip_cached_cb)
        opt_row.addStretch(1)
        opt_row.addWidget(self.select_all_scope_btn)
        opt_row.addWidget(self.select_all_btn)
        opt_row.addWidget(self.clear_all_btn)
        fc_layout.addLayout(opt_row)

        layout.addWidget(self.filter_card)

        # Preview table with per-row checkboxes
        self.table = TableWidget(self)
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels([
            self.tr("选"),
            self.tr("级别"),
            self.tr("分类"),
            self.tr("行 / 时间"),
            self.tr("核查摘要 / 文本"),
            self.tr("重听状态"),
        ])
        apply_table_polish(self.table, radius=RADIUS_MD)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(42)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.Fixed)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 44)
        self.table.setColumnWidth(1, 72)
        self.table.setColumnWidth(2, 108)
        self.table.setColumnWidth(3, 132)
        self.table.setColumnWidth(5, 96)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.table.cellDoubleClicked.connect(self._toggle_visual_row)
        layout.addWidget(self.table, 1)

        # Bottom summary & action buttons (strictly 1 PrimaryPushButton)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        self.summary_label = CaptionLabel("", self)
        self.summary_label.setWordWrap(True)
        self.cancel_btn = PushButton(self.tr("取消"), self)
        self.start_btn = PrimaryPushButton(FIF.MICROPHONE, self.tr("开始批量重听"), self)
        self.cancel_btn.setFixedHeight(CONTROL_HEIGHT)
        self.start_btn.setFixedHeight(CONTROL_HEIGHT)
        self.start_btn.setDefault(True)
        self.cancel_btn.clicked.connect(self.reject)
        self.start_btn.clicked.connect(self.accept)
        bottom.addWidget(self.summary_label, 1)
        bottom.addWidget(self.cancel_btn)
        bottom.addWidget(self.start_btn)
        layout.addLayout(bottom)

        self._space_shortcut = QShortcut(QKeySequence(Qt.Key_Space), self.table)
        self._space_shortcut.setContext(Qt.WidgetShortcut)
        self._space_shortcut.activated.connect(self._toggle_current_row)

    def _apply_theme_style(self) -> None:
        self.setStyleSheet(
            f"BatchRelistenScopeDialog {{ background-color: {rgba_css(DesignTokens.surface_dialog())}; }}"
        )
        muted = rgba_css(DesignTokens.text_muted())
        self.subtitle_label.setStyleSheet(f"color: {muted};")
        self.summary_label.setStyleSheet(f"color: {muted};")
        if self._visible_rows:
            self._restyle_table_badges()

    def _active_category_buckets(self) -> Set[str]:
        return {
            bucket
            for bucket, cb in self._category_checkboxes.items()
            if cb.isChecked() and (bucket != RELISTEN_BUCKET_OTHER or self._has_other_bucket)
        }

    def _active_priorities(self) -> Set[str]:
        return {prio for prio, cb in self._priority_checkboxes.items() if cb.isChecked()}

    def _is_preselected_only(self) -> bool:
        return bool(self.preselected_only_cb is not None and self.preselected_only_cb.isChecked())

    def _base_pool(self) -> List[RelistenCandidateRow]:
        exclude_ign = self.exclude_ignored_cb.isChecked()
        return [
            c
            for c in self._all_candidates
            if not (exclude_ign and c.is_ignored)
        ]

    def _apply_initial_filters(self) -> None:
        if self._has_preselected and all(
            c.is_ignored for c in self._all_candidates if c.is_preselected
        ):
            self.exclude_ignored_cb.blockSignals(True)
            self.exclude_ignored_cb.setChecked(False)
            self.exclude_ignored_cb.blockSignals(False)
        pool = self._base_pool()
        avail_buckets = {
            b for b in RELISTEN_BUCKET_ORDER
            if any(b in c.category_priorities for c in pool)
        }
        if self._initial_filter == "translation" and RELISTEN_BUCKET_TRANSLATION in avail_buckets:
            checked_buckets = {RELISTEN_BUCKET_TRANSLATION}
        elif self._initial_filter == "asr" and RELISTEN_BUCKET_ASR in avail_buckets:
            checked_buckets = {RELISTEN_BUCKET_ASR}
        else:
            checked_buckets = set(avail_buckets) or {RELISTEN_BUCKET_TRANSLATION, RELISTEN_BUCKET_ASR}

        for bucket, cb in self._category_checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(bucket in checked_buckets)
            cb.blockSignals(False)

        # Compute priority counts within initially checked buckets
        prio_counts = {PRIORITY_HIGH: 0, PRIORITY_MEDIUM: 0, PRIORITY_LOW: 0}
        for c in pool:
            eff = c.effective_priority(checked_buckets)
            if eff in prio_counts:
                prio_counts[eff] += 1

        if self._initial_high_only or self._initial_filter == "high":
            checked_prios = {PRIORITY_HIGH}
        elif prio_counts[PRIORITY_HIGH] > 0:
            checked_prios = {PRIORITY_HIGH}
        elif prio_counts[PRIORITY_MEDIUM] > 0:
            checked_prios = {PRIORITY_MEDIUM}
        elif prio_counts[PRIORITY_LOW] > 0:
            checked_prios = {PRIORITY_LOW}
        else:
            checked_prios = {PRIORITY_HIGH, PRIORITY_MEDIUM}

        for prio, cb in self._priority_checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(prio in checked_prios)
            cb.blockSignals(False)

    def _is_row_checked(self, row: RelistenCandidateRow) -> bool:
        if row.row_index in self._manually_unchecked:
            return False
        if row.row_index in self._manually_checked:
            return True
        if self.skip_cached_cb.isChecked() and row.is_cached:
            return False
        return not row.skip_reason or (row.is_preselected and self._is_preselected_only())

    def _on_scope_filter_changed(self, *_args) -> None:
        self._refresh_table()

    def _on_skip_cached_changed(self, *_args) -> None:
        # Clear manual overrides on cached rows so toggling "仅选未缓存行" takes immediate effect
        for c in self._all_candidates:
            if c.is_cached:
                self._manually_checked.discard(c.row_index)
                self._manually_unchecked.discard(c.row_index)
        self._refresh_table()

    def _refresh_table(self) -> None:
        preselected_only = self._is_preselected_only()
        for cb in self._category_checkboxes.values():
            cb.setEnabled(not preselected_only)
        for cb in self._priority_checkboxes.values():
            cb.setEnabled(not preselected_only)

        pool = self._base_pool()
        # Update category counts
        for bucket, cb in self._category_checkboxes.items():
            cnt = sum(1 for c in pool if bucket in c.category_priorities)
            cb.setText(f"{RELISTEN_BUCKET_LABELS[bucket]} ({cnt})")

        # Update priority counts within currently checked categories
        active_buckets = self._active_category_buckets()
        prio_counts = {PRIORITY_HIGH: 0, PRIORITY_MEDIUM: 0, PRIORITY_LOW: 0}
        for c in pool:
            eff = c.effective_priority(active_buckets)
            if eff in prio_counts:
                prio_counts[eff] += 1
        for prio, cb in self._priority_checkboxes.items():
            cb.setText(f"{PRIORITY_LABELS[prio]} ({prio_counts[prio]})")

        # Filter visible rows
        active_prios = self._active_priorities()
        matched: List[Tuple[int, int, int, RelistenCandidateRow, Optional[str]]] = []
        for c in pool:
            if preselected_only:
                if not c.is_preselected:
                    continue
                eff = c.effective_priority(None)
                matched.append((PRIORITY_ORDER.get(eff, 3), c.start_ms, c.row_index, c, eff))
            else:
                eff = c.effective_priority(active_buckets)
                if eff is None or eff not in active_prios:
                    continue
                matched.append((PRIORITY_ORDER.get(eff, 3), c.start_ms, c.row_index, c, eff))

        matched.sort(key=lambda item: (item[0], item[1], item[2]))
        self._visible_rows = [item[3] for item in matched]
        display_buckets = None if preselected_only else active_buckets

        self._populating = True
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(self._visible_rows))
            m_font = mono_font(11)
            for r, (_ord, _st, _ri, cand, eff_prio) in enumerate(matched):
                chk_item = QTableWidgetItem()
                chk_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                chk_item.setCheckState(Qt.Checked if self._is_row_checked(cand) else Qt.Unchecked)
                self.table.setItem(r, 0, chk_item)

                prio_text = PRIORITY_LABELS.get(eff_prio, "手动") if eff_prio else "手动"
                prio_item = QTableWidgetItem(prio_text)
                prio_item.setTextAlignment(Qt.AlignCenter)
                self._style_priority_cell(prio_item, eff_prio)
                self.table.setItem(r, 1, prio_item)

                cat_item = QTableWidgetItem(cand.display_category_label(display_buckets))
                cat_item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, 2, cat_item)

                span_item = QTableWidgetItem(f"第 {cand.row_key} 行 · {_fmt_ms_compact(cand.start_ms)}")
                span_item.setFont(m_font)
                span_item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, 3, span_item)

                summary = cand.display_summary(display_buckets)
                if cand.skip_reason:
                    summary = f"默认跳过（{cand.skip_reason}）  {summary}"
                sum_item = QTableWidgetItem(summary)
                sum_item.setToolTip(summary)
                if cand.skip_reason:
                    sum_item.setForeground(QBrush(DesignTokens.text_muted()))
                self.table.setItem(r, 4, sum_item)

                if cand.is_cached:
                    status = "千问已缓存"
                    status_tip = "已有千问快听缓存，选中后会直接复用，无需重新识别"
                elif cand.skip_reason:
                    status = "默认跳过"
                    status_tip = f"自动跳过原因：{cand.skip_reason}（如需强行重听可手动勾选）"
                elif cand.has_legacy_cache:
                    status = "有旧记录"
                    status_tip = "存在历史双模/单路重听记录；默认千问快听不会复用旧记录，勾选后会用千问重新识别"
                else:
                    status = "待重听"
                    status_tip = "将使用默认千问快听识别此行"
                cache_item = QTableWidgetItem(self.tr(status))
                cache_item.setToolTip(self.tr(status_tip))
                cache_item.setTextAlignment(Qt.AlignCenter)
                self._style_cache_cell(cache_item, cand.is_cached, has_legacy_cache=cand.has_legacy_cache, skipped=bool(cand.skip_reason))
                self.table.setItem(r, 5, cache_item)
        finally:
            self.table.setUpdatesEnabled(True)
            self._populating = False

        self._update_summary_and_buttons()

    @staticmethod
    def _style_priority_cell(item: QTableWidgetItem, priority: Optional[str]) -> None:
        tone = _SCOPE_PRIORITY_TONES.get(priority, "neutral") if priority else "neutral"
        palette = DesignTokens.semantic(tone)
        item.setForeground(QBrush(palette["text"]))
        item.setBackground(QBrush(palette["bg"]))

    @staticmethod
    def _style_cache_cell(
        item: QTableWidgetItem,
        is_cached: bool,
        *,
        has_legacy_cache: bool = False,
        skipped: bool = False,
    ) -> None:
        if is_cached:
            palette = DesignTokens.semantic("success")
            item.setForeground(QBrush(palette["text"]))
        elif skipped:
            item.setForeground(QBrush(DesignTokens.text_muted()))
        elif has_legacy_cache:
            palette = DesignTokens.semantic("info")
            item.setForeground(QBrush(palette["text"]))
        else:
            palette = DesignTokens.semantic("accent")
            item.setForeground(QBrush(palette["text"]))

    def _restyle_table_badges(self) -> None:
        display_buckets = None if self._is_preselected_only() else self._active_category_buckets()
        for r, cand in enumerate(self._visible_rows):
            prio_item = self.table.item(r, 1)
            if prio_item is not None:
                self._style_priority_cell(prio_item, cand.effective_priority(display_buckets))
            sum_item = self.table.item(r, 4)
            if sum_item is not None:
                sum_item.setForeground(
                    QBrush(DesignTokens.text_muted() if cand.skip_reason else DesignTokens.text_primary())
                )
            cache_item = self.table.item(r, 5)
            if cache_item is not None:
                self._style_cache_cell(
                    cache_item,
                    cand.is_cached,
                    has_legacy_cache=cand.has_legacy_cache,
                    skipped=bool(cand.skip_reason),
                )

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._populating or item.column() != 0:
            return
        r = item.row()
        if not (0 <= r < len(self._visible_rows)):
            return
        row_idx = self._visible_rows[r].row_index
        if item.checkState() == Qt.Checked:
            self._manually_unchecked.discard(row_idx)
            self._manually_checked.add(row_idx)
        else:
            self._manually_checked.discard(row_idx)
            self._manually_unchecked.add(row_idx)
        self._update_summary_and_buttons()

    def _toggle_visual_row(self, row: int, column: int = 0) -> None:
        if column == 0 or not (0 <= row < len(self._visible_rows)):
            return
        chk = self.table.item(row, 0)
        if chk is not None:
            chk.setCheckState(Qt.Unchecked if chk.checkState() == Qt.Checked else Qt.Checked)

    def _toggle_current_row(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._visible_rows):
            chk = self.table.item(row, 0)
            if chk is not None:
                chk.setCheckState(Qt.Unchecked if chk.checkState() == Qt.Checked else Qt.Checked)

    def _select_all_scope(self) -> None:
        """Enable all categories & priorities and check every candidate row in scope."""
        pool = self._base_pool()
        has_categorized = any(c.category_priorities for c in pool)
        if has_categorized and self.preselected_only_cb is not None and self.preselected_only_cb.isChecked():
            self.preselected_only_cb.blockSignals(True)
            self.preselected_only_cb.setChecked(False)
            self.preselected_only_cb.blockSignals(False)
        for bucket, cb in self._category_checkboxes.items():
            if bucket == RELISTEN_BUCKET_OTHER and not self._has_other_bucket:
                continue
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.blockSignals(False)
        for cb in self._priority_checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(True)
            cb.blockSignals(False)
        if self.skip_cached_cb.isChecked():
            self.skip_cached_cb.blockSignals(True)
            self.skip_cached_cb.setChecked(False)
            self.skip_cached_cb.blockSignals(False)
        self._manually_unchecked.clear()
        for cand in pool:
            self._manually_checked.add(cand.row_index)
        self._refresh_table()

    def _select_all_visible(self) -> None:
        for cand in self._visible_rows:
            self._manually_unchecked.discard(cand.row_index)
            self._manually_checked.add(cand.row_index)
        self._sync_visible_check_states()

    def _clear_all_visible(self) -> None:
        for cand in self._visible_rows:
            self._manually_checked.discard(cand.row_index)
            self._manually_unchecked.add(cand.row_index)
        self._sync_visible_check_states()

    def _sync_visible_check_states(self) -> None:
        self._populating = True
        try:
            for r, cand in enumerate(self._visible_rows):
                chk = self.table.item(r, 0)
                if chk is not None:
                    chk.setCheckState(Qt.Checked if self._is_row_checked(cand) else Qt.Unchecked)
        finally:
            self._populating = False
        self._update_summary_and_buttons()

    def _update_summary_and_buttons(self) -> None:
        chosen = [c for c in self._visible_rows if self._is_row_checked(c)]
        total_vis = len(self._visible_rows)
        n_chosen = len(chosen)
        n_cached = sum(1 for c in chosen if c.is_cached)
        n_legacy = sum(1 for c in chosen if c.has_legacy_cache and not c.is_cached)
        n_fresh = n_chosen - n_cached
        n_skipped = sum(1 for c in self._visible_rows if c.skip_reason and not self._is_row_checked(c))
        skip_part = f" · 已默认跳过 {n_skipped} 行" if n_skipped > 0 else ""
        legacy_part = f" · 含 {n_legacy} 行旧记录将用千问重听" if n_legacy > 0 else ""

        pool = self._base_pool()
        has_categorized = any(c.category_priorities for c in pool)
        all_scope_total = (
            sum(1 for c in pool if c.category_priorities) if has_categorized else total_vis
        )

        self.select_all_scope_btn.setEnabled(
            all_scope_total > 0 and ((has_categorized and self._is_preselected_only()) or n_chosen < all_scope_total)
        )
        self.select_all_btn.setEnabled(total_vis > 0 and n_chosen < total_vis)
        self.clear_all_btn.setEnabled(n_chosen > 0)
        self.start_btn.setEnabled(n_chosen > 0)
        self.start_btn.setText(
            self.tr(f"开始批量重听 ({n_chosen} 行)") if n_chosen > 0 else self.tr("开始批量重听")
        )

        if total_vis == 0:
            self.summary_label.setText(self.tr("当前筛选条件下没有可重听的字幕行，请勾选上方分类或优先级"))
        elif n_chosen == 0:
            self.summary_label.setText(
                self.tr(f"当前 {total_vis} 行均未勾选{skip_part}，可手动勾选需要重听的行")
            )
        elif n_fresh == 0:
            self.summary_label.setText(
                self.tr(f"已选 {n_chosen} / {total_vis} 行（全部命中千问快听缓存，秒开复用{skip_part}）")
            )
        elif n_cached > 0:
            extra = " · 数量较多，结果会自动保存，随时可取消" if n_fresh > 30 else ""
            self.summary_label.setText(
                self.tr(
                    f"已选 {n_chosen} / {total_vis} 行（需千问新听 {n_fresh} 行 · 复用缓存 {n_cached} 行{legacy_part}{skip_part}{extra}）"
                )
            )
        else:
            extra = " · 数量较多，结果会自动保存，随时可取消" if n_fresh > 30 else ""
            self.summary_label.setText(
                self.tr(f"已选 {n_chosen} / {total_vis} 行（千问快听，结果自动保存{legacy_part}{skip_part}{extra}）")
            )

    def selected_rows(self) -> List[int]:
        """Return sorted subtitle row indices currently visible and checked."""
        return sorted(c.row_index for c in self._visible_rows if self._is_row_checked(c))
