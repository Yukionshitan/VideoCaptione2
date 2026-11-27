"""Dialog for targeted local re-transcription ("重听") of selected subtitle rows."""

from __future__ import annotations

import threading
from typing import List, Optional, Sequence, Tuple

from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QFont, QKeySequence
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
    RowRetranscribeResult,
    retranscribe_subtitle_rows,
)
from app.core.entities import SubtitleConfig, TranscribeConfig
from app.core.subtitle_processor.review_assistant import (
    gloss_candidates_batch_in_chinese,
)
from app.core.utils.cancellation import check_cancelled
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from app.thread.review_threads import (
    CompareCandidatesThread,
    MultiPassRetranscribeThread,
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
        subtitle_rows: Optional[dict] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
        custom_prompt: str = "",
        auto_chinese_gloss: bool = False,
    ):
        super().__init__()
        self.media_path = media_path
        self.rows_payload = list(rows_payload)
        self.transcribe_config = transcribe_config
        self.boost_audio = bool(boost_audio)
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        self.auto_chinese_gloss = bool(auto_chinese_gloss)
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
            )
            check_cancelled()
            if self.auto_chinese_gloss and results and self.subtitle_config is not None:
                keys = list(self.subtitle_rows.keys())
                reqs = []
                for idx, item in enumerate(results):
                    cands = [t for t in dict.fromkeys((item.whisper_text, item.qwen_text, item.recommended_text)) if t and t.strip()]
                    if not cands:
                        continue
                    src_rows = sorted(item.source_rows) if item.source_rows else ([item.row_index] if item.row_index >= 0 else [])
                    before = [
                        (self.subtitle_rows[keys[i]].get("original_subtitle") or "", self.subtitle_rows[keys[i]].get("translated_subtitle") or "")
                        for i in range(max(0, src_rows[0] - 2), src_rows[0])
                        if src_rows and 0 <= i < len(keys)
                    ]
                    after = [
                        (self.subtitle_rows[keys[i]].get("original_subtitle") or "", self.subtitle_rows[keys[i]].get("translated_subtitle") or "")
                        for i in range(src_rows[-1] + 1, min(len(keys), src_rows[-1] + 3))
                        if src_rows and 0 <= i < len(keys)
                    ]
                    cur_tr = " ".join(
                        (self.subtitle_rows[keys[i]].get("translated_subtitle") or "").strip()
                        for i in src_rows
                        if 0 <= i < len(keys)
                    ).strip()
                    reqs.append({
                        "id": str(idx),
                        "before": before,
                        "after": after,
                        "current_text": item.current_text,
                        "current_translation": cur_tr,
                        "candidates": cands,
                    })
                if reqs:
                    self.progress.emit(90, f"正在为 {len(reqs)} 项重听结果批量生成中文参考…")
                    glosses = gloss_candidates_batch_in_chinese(
                        reqs,
                        subtitle_config=self.subtitle_config,
                        custom_prompt=self.custom_prompt,
                        stop_event=self._stop_event,
                    )
                    for idx, item in enumerate(results):
                        setattr(item, "chinese_gloss_map", glosses.get(str(idx)) or {})
            check_cancelled()
            self.progress.emit(100, f"重听完成，共 {len(results)} 项结果")
            self.finished.emit(results)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class RowRetranscribeDialog(QDialog):
    """Dual-model local re-listening dialog for fixing misrecognized subtitle rows."""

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
        auto_chinese_gloss: bool = True,
    ):
        super().__init__(parent)
        self.media_path = media_path
        self.rows_payload = list(rows_payload)
        self.transcribe_config = transcribe_config
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        self._default_multipass = bool(multipass_mode)
        self._default_auto_gloss = bool(auto_chinese_gloss and subtitle_config is not None)
        self.results: List[RowRetranscribeResult] = []
        self._multipass_details: List[Optional[MultiPassRowResult]] = []
        self.retranslate_after_accept = False
        self._populating = False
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
        self.title_label = BodyLabel(self.tr("本地双模型重听识别"), self)
        setFont(self.title_label, 16, QFont.DemiBold)
        self.status_label = CaptionLabel(
            self.tr(f"准备重听 {len(self.rows_payload)} 行原声（Whisper 非批量模式 + Qwen3-ASR）…"),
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
        tb = QHBoxLayout(self.toolbar_card)
        tb.setContentsMargins(12, 6, 12, 6)
        tb.setSpacing(14)

        self.multipass_relisten = CheckBox(self.tr("多路重听（标准+轻声+扩窗）"), self.toolbar_card)
        self.multipass_relisten.setChecked(self._default_multipass)
        self.multipass_relisten.setToolTip(
            self.tr("同时以常规原声、轻声增强与前后扩窗±1秒三路复听，并自动降权与旧错文相同的复读")
        )
        tb.addWidget(self.multipass_relisten)

        self.boost_relisten = CheckBox(self.tr("轻声增强"), self.toolbar_card)
        self.boost_relisten.setToolTip(self.tr("单路模式下对低音量/轻声人声应用 FFmpeg speechnorm 增益"))
        tb.addWidget(self.boost_relisten)

        self.auto_chinese_checkbox = CheckBox(self.tr("自动出中文参考"), self.toolbar_card)
        self.auto_chinese_checkbox.setChecked(self._default_auto_gloss)
        self.auto_chinese_checkbox.setToolTip(self.tr("重听完成后一次批量将所有新候选译成中文，方便不懂外语直接勾选"))
        tb.addWidget(self.auto_chinese_checkbox)

        self.context_preview = CheckBox(self.tr("试听含前后 1s 语境"), self.toolbar_card)
        self.context_preview.setChecked(True)
        tb.addWidget(self.context_preview)

        tb.addStretch(1)

        self.rerun_btn = TransparentPushButton(FIF.SYNC, self.tr("重新识别"), self.toolbar_card)
        self.rerun_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.rerun_btn, 12)
        self.rerun_btn.setEnabled(False)
        self.rerun_btn.clicked.connect(self._start_worker)
        tb.addWidget(self.rerun_btn)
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
            self.tr("中文参考（自动）"),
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
        self.table.setColumnWidth(0, 48)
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
        self.stop_listen_btn = TransparentPushButton(FIF.PAUSE, self.tr("停止试听"), self)
        self.cancel_btn = PushButton(self.tr("取消"), self)
        self.apply_only_btn = PushButton(self.tr("仅替换原文"), self)
        self.apply_and_translate_btn = PrimaryPushButton(FIF.SYNC, self.tr("替换原文并重新翻译"), self)
        for btn in (
            self.listen_btn,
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

        self.listen_btn.clicked.connect(self._listen_selected)
        self.stop_listen_btn.clicked.connect(self.audio_player.stop)
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_only_btn.clicked.connect(self._accept_only)
        self.apply_and_translate_btn.clicked.connect(self._accept_and_retranslate)

        btn_row.addWidget(self.listen_btn)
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

    def _apply_theme_style(self):
        self.setStyleSheet(
            f"RowRetranscribeDialog {{ background-color: {rgba_css(DesignTokens.surface_dialog())}; }}"
        )

    def _start_worker(self):
        self._stop_workers()
        self._compare_cache.clear()
        self.compare_chinese_btn.setEnabled(False)
        self.compare_result_label.hide()
        self.audio_player.stop()
        self.busy_bar.show()
        self.busy_bar.start()
        self.rerun_btn.setEnabled(False)
        self.apply_only_btn.setEnabled(False)
        self.apply_and_translate_btn.setEnabled(False)
        self.listen_btn.setEnabled(False)
        self.status_label.setText(
            self.tr("正在运行多路重听（标准 + 轻声增强 + 扩窗）并准备中文参考…")
            if self.multipass_relisten.isChecked()
            else self.tr("正在提取原声并运行本地重听模型…")
        )
        if self.multipass_relisten.isChecked():
            self.worker = MultiPassRetranscribeThread(
                self.media_path,
                self.rows_payload,
                self.transcribe_config,
                subtitle_rows=self.subtitle_rows,
                subtitle_config=self.subtitle_config,
                custom_prompt=self.custom_prompt,
                auto_chinese_gloss=self.auto_chinese_checkbox.isChecked(),
            )
        else:
            self.worker = RowRetranscribeThread(
                self.media_path,
                self.rows_payload,
                self.transcribe_config,
                boost_audio=self.boost_relisten.isChecked(),
                subtitle_rows=self.subtitle_rows,
                subtitle_config=self.subtitle_config,
                custom_prompt=self.custom_prompt,
                auto_chinese_gloss=self.auto_chinese_checkbox.isChecked(),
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
        normalized: List[RowRetranscribeResult] = []
        mp_details: List[Optional[MultiPassRowResult]] = []
        for entry in results or ():
            if isinstance(entry, MultiPassRowResult):
                normalized.append(entry.to_row_result())
                mp_details.append(entry)
            else:
                normalized.append(entry)
                mp_details.append(None)
        self.results = normalized
        self._multipass_details = mp_details
        self._populate_table()
        if self.results:
            self.table.selectRow(0)
            self._update_row_actions(0)
            self.listen_btn.setEnabled(True)
            self.status_label.setText(
                self.tr(f"重听完成（共 {len(self.results)} 项）。结合最右侧「中文参考」与试听，勾选满意的行一键替换即可。")
            )
        else:
            self.status_label.setText(self.tr("没有可重听的字幕行"))
        self._sync_apply_enabled()

    @staticmethod
    def _format_span(row_key: str, start_ms: int, end_ms: int) -> str:
        s = ASRDataSeg._ms_to_srt_time(start_ms).replace(",", ".")[:10]
        e = ASRDataSeg._ms_to_srt_time(end_ms).replace(",", ".")[:10]
        return f"#{row_key}\n{s}–{e}"

    def _populate_table(self):
        self._populating = True
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(self.results))
            has_merged = any(r.is_merged for r in self.results)
            m_font = mono_font(11)
            for row, item in enumerate(self.results):
                check_item = QTableWidgetItem()
                check_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                # Default: if single row or non-merged rows, check rows where recommendation differs & non-empty.
                # If a merged option exists, keep merged unchecked by default unless user explicitly chooses it.
                default_checked = (
                    (not item.is_merged)
                    and bool(item.recommended_text)
                    and item.recommended_text.strip() != item.current_text.strip()
                )
                if has_merged and not any(
                    (not r.is_merged) and r.recommended_text and r.recommended_text.strip() != r.current_text.strip()
                    for r in self.results
                ):
                    default_checked = item.is_merged and bool(item.recommended_text)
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
        return "—（点下方「用中文对比」）"

    def _on_item_changed(self, item: QTableWidgetItem):
        if self._populating or item is None:
            return
        row = item.row()
        if not (0 <= row < len(self.results)):
            return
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

    def _sync_apply_enabled(self):
        has_checked = any(
            self.table.item(r, 0) is not None and self.table.item(r, 0).checkState() == Qt.Checked
            for r in range(self.table.rowCount())
        )
        self.apply_only_btn.setEnabled(has_checked)
        self.apply_and_translate_btn.setEnabled(has_checked)

    def _update_row_actions(self, row: int):
        valid = 0 <= row < len(self.results)
        self.listen_btn.setEnabled(valid)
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
        keys = list(self.subtitle_rows.keys())
        source_rows = sorted(item.source_rows) if item.source_rows else ([item.row_index] if item.row_index >= 0 else [])
        if not source_rows:
            return [], [], ""
        first_idx, last_idx = source_rows[0], source_rows[-1]
        before = [
            (self.subtitle_rows[keys[i]].get("original_subtitle") or "", self.subtitle_rows[keys[i]].get("translated_subtitle") or "")
            for i in range(max(0, first_idx - window), first_idx)
            if 0 <= i < len(keys)
        ]
        after = [
            (self.subtitle_rows[keys[i]].get("original_subtitle") or "", self.subtitle_rows[keys[i]].get("translated_subtitle") or "")
            for i in range(last_idx + 1, min(len(keys), last_idx + 1 + window))
            if 0 <= i < len(keys)
        ]
        cur_tr = " ".join(
            (self.subtitle_rows[keys[i]].get("translated_subtitle") or "").strip()
            for i in source_rows
            if 0 <= i < len(keys)
        ).strip()
        return before, after, cur_tr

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

    def _listen_selected(self):
        row = self.table.currentRow()
        if not (0 <= row < len(self.results)):
            return
        item = self.results[row]
        pad = 1000 if self.context_preview.isChecked() else 250
        self.audio_player.play_segment(
            self.media_path,
            item.start_ms,
            item.end_ms,
            pad_ms=pad,
            boost_audio=self.boost_relisten.isChecked(),
        )

    def _accept_only(self):
        self.retranslate_after_accept = False
        self.accept()

    def _accept_and_retranslate(self):
        self.retranslate_after_accept = True
        self.accept()

    def selected_replacements(self) -> List[dict]:
        """Return adopted row replacement payloads."""
        chosen: List[dict] = []
        for row, item in enumerate(self.results):
            chk = self.table.item(row, 0)
            text_item = self.table.item(row, 5)
            if chk is None or chk.checkState() != Qt.Checked or text_item is None:
                continue
            new_text = text_item.text().strip()
            if not new_text:
                continue
            chosen.append(
                {
                    "is_merged": item.is_merged,
                    "row_index": item.row_index,
                    "source_rows": item.source_rows,
                    "start_ms": item.start_ms,
                    "end_ms": item.end_ms,
                    "text": new_text,
                }
            )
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
