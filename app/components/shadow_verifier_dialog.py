"""Read-only Shadow Mode ASRVerifier review dialog (UI v1).

Strict invariants (Phase 3A Section 四):
1. Strictly read-only: NEVER inserts missing cues, deletes hallucinations, or mutates official subtitles.
2. Supports ONLY: anomaly statistics, category/dedup filtering, jump/locate to subtitle row,
   and original audio clip audition via `AudioSegmentPlayer`.
3. Clearly separates official subtitle text ("当前正式字幕") from Qwen secondary re-listening text
   ("Qwen 独立复听参考") with an explicit warning that model agreement does not guarantee correctness.
"""

from __future__ import annotations

from typing import List, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    FluentIcon as FIF,
    PushButton,
    SubtitleLabel,
    TableWidget,
    TransparentPushButton,
)

from app.components.audio_segment_player import AudioSegmentPlayer
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    FONT_STYLE,
    RADIUS_MD,
    DesignTokens,
    SoftToggleButton,
    _connect_theme_listener,
    apply_table_polish,
)
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.asr_verifier import ASRVerifierReport

_CATEGORY_LABELS = {
    "missing_speech": "漏句候选",
    "recognition_error": "识别异常",
    "alignment_anomaly": "对齐异常",
}

_DECISION_LABELS = {
    "shadow_candidate_missing": "疑似漏听语音",
    "shadow_candidate_recognition_error": "疑似识别错误",
    "shadow_candidate_alignment": "对齐异常（复核）",
    "shadow_confirmed_ok": "双模型未见显著冲突",
    "shadow_noise_suppressed": "噪声/门控已抑制",
    "shadow_logged": "仅记录（待复核）",
}


def _fmt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    total_s, rem = divmod(ms, 1000)
    m, s = divmod(total_s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}.{rem:03d}"
    return f"{m:02d}:{s:02d}.{rem:03d}"


class ShadowVerifierDialog(QDialog):
    """Read-only Shadow Mode ASR anomaly inspector (stats, filter, locate, audition only)."""

    locate_requested = pyqtSignal(int, str)

    def __init__(
        self,
        report: ASRVerifierReport,
        *,
        media_path: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.report = report
        self.media_path = media_path
        self._category_filter = "all"
        self._visible_items: List[ASRVerificationEvidence] = []
        self._audio_player = AudioSegmentPlayer(self, prefix="caption-shadow-audition-")

        self.setObjectName("ShadowVerifierDialog")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowTitle(self.tr("ASR 异常核查（Shadow 只读模式）"))
        self.resize(1040, 640)
        self._init_ui()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)
        self._refresh_table()

    def _apply_theme_style(self) -> None:
        self.setStyleSheet(
            f"#ShadowVerifierDialog {{ background-color: {DesignTokens.surface_dialog().name()}; }}\n"
            f"{FONT_STYLE}"
        )

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        # Header & Provenance
        header = SubtitleLabel(self.tr("ASR 异常核查（Shadow 只读模式）"), self)
        layout.addWidget(header)

        provenance_text = (
            f"版本: {self.report.verifier_version} · "
            f"运行ID: {self.report.asr_run_id or '—'} · "
            f"证据修订: {self.report.evidence_revision or '—'} · "
            f"音频哈希: {(self.report.audio_hash or '—')[:12]}"
        )
        self.provenance_label = CaptionLabel(provenance_text, self)
        self.provenance_label.setWordWrap(True)
        layout.addWidget(self.provenance_label)

        # Explicit non-mutating & agreement-caution banner
        self.notice_label = BodyLabel(
            self.tr(
                "只读安全提示：本面板不会自动插入漏句、删除幻觉或改写正式字幕。"
                "「当前正式字幕」与「Qwen 独立复听参考」严格分离；模型一致不等于正确，请结合原声试听人工判断。"
            ),
            self,
        )
        self.notice_label.setWordWrap(True)
        layout.addWidget(self.notice_label)

        # Statistics line
        self.stats_label = CaptionLabel(self._format_stats_summary(), self)
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)

        # Filter bar
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self._filter_buttons = {}
        for key, label, tone in (
            ("all", self.tr("全部"), "accent"),
            ("missing_speech", self.tr("漏句候选"), "warning"),
            ("recognition_error", self.tr("识别异常"), "danger"),
            ("alignment_anomaly", self.tr("对齐异常"), "info"),
        ):
            btn = SoftToggleButton(label, parent=self, tone=tone, pill=True, show_dot=(key != "all"), compact=True)
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            btn.clicked.connect(lambda checked, k=key: self._set_category_filter(k))
            self._filter_buttons[key] = btn
            filter_row.addWidget(btn)
        self._filter_buttons["all"].setChecked(True)

        filter_row.addStretch(1)

        self.hide_gap_dup_checkbox = CheckBox(self.tr("隐藏与漏句复查重合项"), self)
        self.hide_gap_dup_checkbox.setChecked(True)
        self.hide_gap_dup_checkbox.stateChanged.connect(lambda _: self._refresh_table())
        filter_row.addWidget(self.hide_gap_dup_checkbox)

        self.show_suppressed_checkbox = CheckBox(self.tr("显示已抑制噪声"), self)
        self.show_suppressed_checkbox.setChecked(False)
        self.show_suppressed_checkbox.stateChanged.connect(lambda _: self._refresh_table())
        filter_row.addWidget(self.show_suppressed_checkbox)

        layout.addLayout(filter_row)

        # Strictly read-only table
        self.table = TableWidget(self)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("时间段"),
                self.tr("类别 / 判定"),
                self.tr("当前正式字幕"),
                self.tr("Qwen 独立复听参考"),
                self.tr("证据与去重说明"),
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(100)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Interactive)
        self.table.setColumnWidth(1, 174)
        self.table.setColumnWidth(4, 220)
        self.table.horizontalHeaderItem(3).setToolTip(self.tr("Qwen 独立复听参考（非正式字幕）"))
        apply_table_polish(self.table, radius=RADIUS_MD)
        layout.addWidget(self.table, 1)

        # Read-only action bar (ONLY audition, locate, close — zero mutation actions!)
        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.audition_btn = PushButton(FIF.VOLUME, self.tr("试听选中片段"), self)
        self.audition_btn.setEnabled(bool(self.media_path))
        self.audition_btn.clicked.connect(self.audition_selected)
        action_row.addWidget(self.audition_btn)

        self.stop_audition_btn = TransparentPushButton(FIF.PAUSE, self.tr("停止试听"), self)
        self.stop_audition_btn.clicked.connect(self._audio_player.stop)
        action_row.addWidget(self.stop_audition_btn)

        self.locate_btn = PushButton(FIF.SEARCH, self.tr("定位到字幕行"), self)
        self.locate_btn.clicked.connect(self.locate_selected)
        action_row.addWidget(self.locate_btn)

        action_row.addStretch(1)

        self.close_btn = PushButton(self.tr("关闭"), self)
        self.close_btn.clicked.connect(self.accept)
        action_row.addWidget(self.close_btn)
        layout.addLayout(action_row)

    def _format_stats_summary(self) -> str:
        by_cat = self.report.summary.get("by_error_category") or {}
        by_dec = self.report.summary.get("by_decision") or {}
        dedup = self.report.gap_dedup_summary or {}
        missing = (f"漏句 {by_cat.get('missing_speech', 0)}" if self.report.telemetry.get("missing_speech_checked")
                   else "漏句未检查（可打开「漏句复查」分析音轨）")
        return (
            f"异常总计 {len(self.report.evidence)} 条 | "
            f"{missing} · "
            f"识别异常 {by_cat.get('recognition_error', 0)} · "
            f"对齐异常 {by_cat.get('alignment_anomaly', 0)} | "
            f"与漏句复查去重 {dedup.get('covered_by_gap_review', 0)} 条 · "
            f"门控/噪声抑制 {by_dec.get('shadow_noise_suppressed', 0)} 条"
        )

    def _set_category_filter(self, category: str) -> None:
        self._category_filter = category
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == category)
        self._refresh_table()

    def filtered_evidence(self) -> List[ASRVerificationEvidence]:
        hide_dup = self.hide_gap_dup_checkbox.isChecked()
        show_suppressed = self.show_suppressed_checkbox.isChecked()
        out: List[ASRVerificationEvidence] = []
        for ev in self.report.evidence:
            if self._category_filter != "all" and ev.error_category != self._category_filter:
                continue
            if hide_dup and ev.dedup_status == "covered_by_gap_review":
                continue
            if not show_suppressed and ev.decision == "shadow_noise_suppressed":
                continue
            out.append(ev)
        return out

    def _refresh_table(self) -> None:
        items = self.filtered_evidence()
        self._visible_items = items
        self.table.setRowCount(len(items))
        for row_idx, ev in enumerate(items):
            span_txt = f"{_fmt_ms(ev.start_ms)} – {_fmt_ms(ev.end_ms)}"
            cat_label = _CATEGORY_LABELS.get(ev.error_category, ev.error_category)
            dec_label = _DECISION_LABELS.get(ev.decision, ev.decision)
            status_txt = f"{cat_label} ({ev.suspect_type})\n{dec_label}"
            official_txt = ev.primary_text if ev.primary_text else "（该时段无正式字幕）"
            qwen_txt = ev.secondary_text if ev.secondary_text else "（未复听或空输出）"
            meta_parts = list(ev.reason_codes[:3])
            if ev.energy_db is not None:
                meta_parts.append(f"{ev.energy_db:.1f} dB")
            if ev.dedup_status == "covered_by_gap_review":
                meta_parts.append(f"与漏句复查重合:{ev.linked_gap_id or ''}")
            meta_txt = " · ".join(meta_parts)

            for col_idx, text in enumerate((span_txt, status_txt, official_txt, qwen_txt, meta_txt)):
                cell = QTableWidgetItem(text)
                cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                cell.setToolTip(text)
                self.table.setItem(row_idx, col_idx, cell)

    def selected_evidence(self) -> Optional[ASRVerificationEvidence]:
        row = self.table.currentRow()
        if 0 <= row < len(self._visible_items):
            return self._visible_items[row]
        return None

    def audition_selected(self) -> bool:
        ev = self.selected_evidence()
        if ev is None or not self.media_path:
            return False
        return bool(self._audio_player.play_segment(self.media_path, ev.start_ms, ev.end_ms))

    def locate_selected(self) -> Optional[ASRVerificationEvidence]:
        ev = self.selected_evidence()
        if ev is None:
            return None
        self.locate_requested.emit(int(ev.start_ms), str(ev.segment_id or ""))
        return ev

    def closeEvent(self, event) -> None:
        self._audio_player.cleanup()
        super().closeEvent(event)
