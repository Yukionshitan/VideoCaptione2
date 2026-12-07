"""Review and audition locally detected speech before adding it to the editor."""
import os
from pathlib import Path
import re
import tempfile
import time

from PyQt5.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QKeySequence, QPainter
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QHeaderView,
    QSizeGrip,
    QShortcut,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    FluentIcon as FIF,
    IconWidget,
    IndeterminateProgressBar,
    PrimaryPushButton,
    PushButton,
    SubtitleLabel,
    TableItemDelegate,
    TableWidget,
    TransparentPushButton,
    TransparentToolButton,
    setFont,
)

from app.components.audio_segment_player import AudioSegmentPlayer
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    HorizontalSeparator,
    RADIUS_LG,
    RADIUS_MD,
    SemanticBadge,
    SurfaceCard,
    _connect_theme_listener,
    apply_page_font,
    apply_table_polish,
    mono_font,
    rgba_css,
)
from app.config import BIN_PATH
from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.bk_asr.audio_clips import resolve_project_audio
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.gpu_runtime import app_temp_dir, worker_env
from app.core.bk_asr.gap_review import (
    assign_gap_ids,
    audio_sha256,
    find_speech_gaps,
    new_segment_id,
    review_speech_gaps,
)
from app.core.bk_asr.gap_verifier import (
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LABELS,
    TIER_LOW_CONFIDENCE,
    TIER_SORT_ORDER,
    infer_tier,
)
from app.core.utils.cancellation import check_cancelled, run_process
from app.thread.cancellable_thread import CancellableThread, cancellable_run


_ROLE_TIER = Qt.UserRole + 21

_TIER_TO_SEMANTIC = {
    TIER_DISPUTED: "warning",
    TIER_AGREED: "success",
    TIER_LOW_CONFIDENCE: "neutral",
}


class GapReviewThread(CancellableThread):
    status = pyqtSignal(str)
    ready = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, media, subtitles, config, previous_records=None, *, subtitle_path=None):
        super().__init__()
        self.media = media
        self.subtitle_path = subtitle_path
        self.subtitles = subtitles
        self.config = config
        self.previous_records = list(previous_records) if previous_records else []
        self.last_stats = {}

    @cancellable_run
    def run(self):
        try:
            with tempfile.TemporaryDirectory(prefix="caption-gap-", dir=app_temp_dir()) as directory:
                source = resolve_project_audio(self.subtitle_path, self.media)
                audio_track = source.audio_track if source else "original"
                if source and audio_track == "bs_roformer":
                    audio = Path(source.path)
                else:
                    audio = Path(directory) / "source.wav"
                    result = run_process(
                        [str(BIN_PATH / "ffmpeg.exe"), "-nostdin", "-v", "error", "-i",
                         str(self.media), "-map", "0:a:0", "-ac", "1", "-ar", "16000", str(audio)],
                        capture_output=True, timeout=600, env=worker_env(),
                        creationflags=0x08000000 if os.name == "nt" else 0,
                        heartbeat=lambda elapsed: self.status.emit(
                            f"正在读取原声音轨（已耗时 {int(elapsed)} 秒）…"
                        ),
                    )
                    if result.returncode:
                        raise ValueError("无法读取音轨：" + result.stderr.decode("utf-8", "replace")[-400:])
                self.status.emit("正在查找字幕空档中的语音…")
                t_vad0 = time.perf_counter()
                raw_regions = find_speech_gaps(audio, self.subtitles)
                vad_seconds = time.perf_counter() - t_vad0
                regions = assign_gap_ids(
                    raw_regions,
                    audio_hash=audio_sha256(audio),
                    audio_track=audio_track,
                    previous_records=self.previous_records,
                )
                rows = []
                if regions:
                    self.status.emit(f"发现 {len(regions)} 处疑似漏句，正在准备本地复听…")
                    cfg = self.config
                    language = cfg.transcribe_language
                    if language in ("", "auto"):
                        lines = [cue.text for cue in self.subtitles[:40] if cue.text.strip()]
                        if lines and sum(bool(re.search(r"[ぁ-ゖァ-ヺ]", s)) for s in lines) > len(lines) / 2:
                            language = "ja"
                    engine = FasterWhisperASR(
                        str(audio), cfg.faster_whisper_program, cfg.faster_whisper_model,
                        cfg.faster_whisper_model_dir, language=language,
                        device=cfg.faster_whisper_device,
                        vad_method=cfg.faster_whisper_vad_method,
                        vad_threshold=cfg.faster_whisper_vad_threshold,
                        hallucination_filter=cfg.hallucination_filter,
                    )
                    rows = review_speech_gaps(
                        engine,
                        regions,
                        lambda _, msg: self.status.emit(msg),
                        previous_records=self.previous_records,
                        audio_track=audio_track,
                        vad_seconds=vad_seconds,
                    )
                    self.last_stats = getattr(engine, "last_gap_review_stats", None) or {
                        "vad_seconds": round(vad_seconds, 4),
                        "region_count": len(regions),
                    }
                else:
                    self.last_stats = {
                        "vad_seconds": round(vad_seconds, 4),
                        "region_count": 0,
                    }
                self.last_stats["audio_track"] = audio_track
                check_cancelled()
                self.ready.emit(rows)
        except Exception as error:
            check_cancelled()
            self.error.emit(str(error))


class _GapReviewDelegate(TableItemDelegate):
    """Draw a 3px semantic left bar, ultra-light tier tint, and crisp monospace timestamps."""

    def __init__(self, parent):
        super().__init__(parent)
        self.margin = 2

    def _drawIndicator(self, painter, option, index):
        # Replace default selection indicator when a tier bar is drawn so bars never collide.
        tier = index.data(_ROLE_TIER)
        if not tier:
            super()._drawIndicator(painter, option, index)

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        if index.column() != 0:
            return
        tier = index.data(_ROLE_TIER)
        if not tier:
            return
        tone = _TIER_TO_SEMANTIC.get(tier, "neutral")
        pal = DesignTokens.semantic(tone)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(pal["bar"])
        rect = option.rect.adjusted(0, self.margin + 4, 0, -(self.margin + 4))
        if rect.height() > 6:
            painter.drawRoundedRect(QRectF(rect.left() + 4.0, rect.top(), 3.0, rect.height()), 1.5, 1.5)
        painter.restore()


class _GapReviewTable(TableWidget):
    """Fluent TableWidget that automatically checks a row after interactive keyboard editing."""

    interactive_edit_committed = pyqtSignal(int)

    def __init__(self, rows: int = 0, cols: int = 4, parent=None):
        super().__init__(parent)
        self.setRowCount(rows)
        self.setColumnCount(cols)
        self.setItemDelegate(_GapReviewDelegate(self))
        self.verticalHeader().hide()
        apply_table_polish(self, radius=RADIUS_MD)

    def closeEditor(self, editor, hint):
        row = self.currentRow()
        col = self.currentColumn()
        super().closeEditor(editor, hint)
        if col == 2 and row >= 0:
            self.interactive_edit_committed.emit(row)


class _DraggableHeader(QWidget):
    """Frameless dialog header bar supporting drag-to-move."""

    def __init__(self, dialog: QDialog, parent=None):
        super().__init__(parent)
        self._dialog = dialog
        self._drag_offset: QPoint | None = None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPos() - self._dialog.frameGeometry().topLeft()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton:
            self._dialog.move(event.globalPos() - self._drag_offset)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class GapReviewDialog(QDialog):
    def __init__(self, media, subtitles, config, parent, previous_records=None, *, subtitle_path=None):
        super().__init__(parent)
        self.setWindowTitle("漏句复查")
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)

        width = min(1100, max(820, parent.width() - 32)) if parent else 980
        height = min(680, max(520, parent.height() - 32)) if parent else 640
        self.resize(width, height)
        self.setMinimumSize(760, 480)

        self.media = media
        self.subtitle_path = subtitle_path
        self.subtitles = sorted(
            (cue for cue in (subtitles or ()) if getattr(cue, "end_time", 0) > getattr(cue, "start_time", 0)),
            key=lambda cue: cue.start_time,
        )
        self.rows = []
        self.scan_completed = False
        self.translate_after_accept = False
        self._populating = False

        self.audio_player = AudioSegmentPlayer(self, prefix="caption-listen-")
        self.preview_file = self.audio_player.preview_file
        self.audio_player.state_changed.connect(lambda state: self.stop_listen_btn.setEnabled(state != "idle"))
        self.audio_player.playback_error.connect(self.status_error)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self.container = QFrame(self)
        self.container.setObjectName("GapReviewContainer")
        self.container.setAttribute(Qt.WA_StyledBackground, True)
        outer_layout.addWidget(self.container)

        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        # Header bar (draggable)
        self.header_bar = _DraggableHeader(self, self.container)
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)

        self.header_icon = IconWidget(FIF.HEADPHONE, self.header_bar)
        self.header_icon.setFixedSize(20, 20)
        self.title_label = SubtitleLabel("漏句复查", self.header_bar)
        setFont(self.title_label, 18, QFont.DemiBold)
        header_layout.addWidget(self.header_icon)
        header_layout.addWidget(self.title_label)

        self.disputed_badge = SemanticBadge("", self.header_bar, tone="warning")
        self.agreed_badge = SemanticBadge("", self.header_bar, tone="success")
        self.low_badge = SemanticBadge("", self.header_bar, tone="neutral")
        for badge in (self.disputed_badge, self.agreed_badge, self.low_badge):
            badge.hide()
            header_layout.addWidget(badge)

        header_layout.addStretch(1)
        self.header_close_btn = TransparentToolButton(FIF.CLOSE, self.header_bar)
        self.header_close_btn.setFixedSize(32, 32)
        self.header_close_btn.setToolTip("关闭 (Esc)")
        self.header_close_btn.clicked.connect(self.reject)
        header_layout.addWidget(self.header_close_btn)
        layout.addWidget(self.header_bar)

        self.status = CaptionLabel("正在读取音轨…", self.container)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.busy_bar = IndeterminateProgressBar(self.container, start=True)
        layout.addWidget(self.busy_bar)

        # Top filter & audition toolbar card
        self.toolbar_card = SurfaceCard(self.container, subtle=True, radius=RADIUS_MD)
        toolbar = QHBoxLayout(self.toolbar_card)
        toolbar.setContentsMargins(12, 8, 12, 8)
        toolbar.setSpacing(16)
        self.show_empty = CheckBox("显示低可信/疑似幻觉与手动听写空档", self.toolbar_card)
        self.show_empty.hide()
        self.show_empty.toggled.connect(self._filter_rows)
        toolbar.addWidget(self.show_empty)
        toolbar.addStretch(1)
        self.boost_audio = CheckBox("轻声增强试听", self.toolbar_card)
        self.boost_audio.setChecked(True)
        self.boost_audio.setToolTip("使用 FFmpeg 动态音量放大（speechnorm），便于听清轻声或耳语对白")
        toolbar.addWidget(self.boost_audio)
        self.original_audio = CheckBox("试听原声轨", self.toolbar_card)
        source = resolve_project_audio(subtitle_path, media)
        self.original_audio.setVisible(bool(source and source.audio_track == "bs_roformer"))
        self.original_audio.toggled.connect(lambda _: self.audio_player.stop())
        toolbar.addWidget(self.original_audio)
        self.context_preview = CheckBox("含前后 1.5 秒上下文", self.toolbar_card)
        self.context_preview.setChecked(False)
        self.context_preview.setToolTip("试听时向前后各多播 1.5 秒，帮助结合邻句确认语境")
        toolbar.addWidget(self.context_preview)
        layout.addWidget(self.toolbar_card)

        # Fluent TableWidget
        self.table = _GapReviewTable(0, 4, self.container)
        self.table.setHorizontalHeaderLabels(["加入", "时间范围", "候选原文（可编辑）", "独立复听结果"])
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 56)
        self.table.setColumnWidth(1, 186)
        self.table.currentCellChanged.connect(lambda row, *_: self._update_context_panel(row))
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.interactive_edit_committed.connect(self._on_interactive_edit_committed)
        layout.addWidget(self.table, 1)

        # Adjacent subtitle context + one-click adopt card
        self.context_frame = SurfaceCard(self.container, subtle=True, radius=RADIUS_MD)
        ctx_layout = QVBoxLayout(self.context_frame)
        ctx_layout.setContentsMargins(14, 10, 14, 10)
        ctx_layout.setSpacing(6)

        self.context_prev_label = CaptionLabel("前一句：—", self.context_frame)
        self.context_prev_label.setWordWrap(True)
        self.context_curr_label = BodyLabel("当前空档：请选择一行以查看前后句语境", self.context_frame)
        self.context_curr_label.setWordWrap(True)
        setFont(self.context_curr_label, 13, QFont.DemiBold)
        self.context_next_label = CaptionLabel("后一句：—", self.context_frame)
        self.context_next_label.setWordWrap(True)
        ctx_layout.addWidget(self.context_prev_label)
        ctx_layout.addWidget(self.context_curr_label)
        ctx_layout.addWidget(self.context_next_label)

        ctx_layout.addWidget(HorizontalSeparator(self.context_frame))

        adopt_row = QHBoxLayout()
        adopt_row.setSpacing(8)
        self.adopt_whisper_btn = PushButton(FIF.ACCEPT, "采用 Whisper 原文", self.context_frame)
        self.adopt_qwen_btn = PushButton(FIF.ACCEPT, "采用 Qwen3-ASR 原文", self.context_frame)
        self.clear_row_btn = TransparentPushButton(FIF.DELETE, "清空此行", self.context_frame)
        self.stop_listen_btn = TransparentPushButton(FIF.PAUSE, "停止试听", self.context_frame)
        for btn in (self.adopt_whisper_btn, self.adopt_qwen_btn, self.clear_row_btn, self.stop_listen_btn):
            btn.setEnabled(False)
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            setFont(btn, 12)
            adopt_row.addWidget(btn)
        adopt_row.addStretch(1)
        self.hint_label = CaptionLabel("双击时间列或按 Alt+P 试听当前行", self.context_frame)
        adopt_row.addWidget(self.hint_label)
        ctx_layout.addLayout(adopt_row)

        self.adopt_whisper_btn.clicked.connect(lambda: self._adopt_decoder_text("whisper_text"))
        self.adopt_qwen_btn.clicked.connect(lambda: self._adopt_decoder_text("qwen_text"))
        self.clear_row_btn.clicked.connect(self._clear_current_row)
        self.stop_listen_btn.clicked.connect(self.audio_player.stop)
        layout.addWidget(self.context_frame)

        # Bottom action bar (strictly 1 solid primary button)
        button_row = QHBoxLayout()
        button_row.setSpacing(8)
        self.listen = PushButton(FIF.VOLUME, "试听选中片段 (Alt+P)", self.container)
        self.apply = PushButton("加入勾选字幕", self.container)
        self.apply_and_translate = PrimaryPushButton(FIF.SYNC, "加入并自动补翻", self.container)
        self.close_button = PushButton("关闭", self.container)
        for btn in (self.listen, self.apply, self.apply_and_translate, self.close_button):
            btn.setFixedHeight(CONTROL_HEIGHT)
        self.listen.setEnabled(False)
        self.apply.setEnabled(False)
        self.apply_and_translate.setEnabled(False)
        self.listen.clicked.connect(self._listen)
        self.apply.clicked.connect(self._accept_only)
        self.apply_and_translate.clicked.connect(self._accept_and_translate)
        self.close_button.clicked.connect(self.reject)
        button_row.addWidget(self.listen)
        button_row.addStretch(1)
        button_row.addWidget(self.close_button)
        button_row.addWidget(self.apply)
        button_row.addWidget(self.apply_and_translate)
        self._size_grip = QSizeGrip(self.container)
        self._size_grip.setFixedSize(14, 14)
        button_row.addWidget(self._size_grip, 0, Qt.AlignBottom)
        layout.addLayout(button_row)

        self._listen_shortcut = QShortcut(QKeySequence("Alt+P"), self)
        self._listen_shortcut.activated.connect(self._listen)

        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)
        apply_page_font(self)

        self.worker = GapReviewThread(media, subtitles, config, previous_records=previous_records,
                                      subtitle_path=subtitle_path)
        self.worker.ready.connect(self._show_rows)
        self.worker.status.connect(self.status.setText)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _apply_theme_style(self):
        bg = rgba_css(DesignTokens.surface_dialog())
        border = rgba_css(DesignTokens.border_strong())
        self.container.setStyleSheet(
            f"#GapReviewContainer {{"
            f"  background-color: {bg};"
            f"  border: 1px solid {border};"
            f"}}"
        )
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        primary = rgba_css(DesignTokens.text_primary())
        self.status.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.context_prev_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.context_curr_label.setStyleSheet(f"color: {primary}; font-size: 13px;")
        self.context_next_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.hint_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self._refresh_table_tints()

    def _refresh_table_tints(self):
        if not self.rows or self.table.rowCount() != len(self.rows):
            return
        self._populating = True
        try:
            ts_brush = QBrush(DesignTokens.text_muted())
            has_evidence = any(hasattr(cue, "review_reason") for cue in self.rows)
            for row, cue in enumerate(self.rows):
                tier = self._row_tier(cue)
                pal = DesignTokens.semantic(_TIER_TO_SEMANTIC.get(tier, "neutral"))
                stamp = self.table.item(row, 1)
                if stamp is not None:
                    stamp.setForeground(ts_brush)
                candidate = self.table.item(row, 2)
                if candidate is not None and has_evidence and tier == TIER_AGREED:
                    candidate.setBackground(pal["bg"])
                evidence = self.table.item(row, 3)
                if evidence is not None:
                    evidence.setBackground(pal["bg"])
        finally:
            self._populating = False
        self.table.viewport().update()

    def status_error(self, message: str):
        self.status.setText(message)

    def _on_worker_error(self, message: str):
        self.busy_bar.stop()
        self.busy_bar.hide()
        self.status.setText(message)

    def _accept_only(self):
        self.translate_after_accept = False
        self.accept()

    def _accept_and_translate(self):
        self.translate_after_accept = True
        self.accept()

    @staticmethod
    def _row_tier(cue) -> str:
        tier = getattr(cue, "tier", "")
        if tier in TIER_SORT_ORDER:
            return tier
        return infer_tier(
            suggested=cue.text,
            whisper=getattr(cue, "whisper_text", ""),
            qwen=getattr(cue, "qwen_text", ""),
            reason=getattr(cue, "review_reason", ""),
        )

    @staticmethod
    def _format_evidence(cue, tier: str) -> str:
        details = [f"[{TIER_LABELS.get(tier, tier)}] {cue.review_reason}"]
        if cue.whisper_text:
            details.append("Whisper  " + cue.whisper_text)
        if cue.qwen_text:
            details.append("Qwen3-ASR  " + cue.qwen_text)
        signals = getattr(cue, "signals", None) or {}
        meta = []
        if "rms_db" in signals and isinstance(signals["rms_db"], (int, float)):
            meta.append(f"音量 {signals['rms_db']:.1f} dB")
        track = getattr(cue, "audio_track", "")
        if track:
            track_name = {
                "original": "原声", "mdx": "分离人声", "bs_roformer": "分离人声", "both": "双轨",
            }.get(track, track)
            meta.append(f"来源 {track_name}")
        if meta:
            details.append(" · ".join(meta))
        return "\n".join(details)

    def _show_rows(self, rows):
        self.busy_bar.stop()
        self.busy_bar.hide()

        def _sort_key(cue):
            tier = self._row_tier(cue)
            signals = getattr(cue, "signals", None) or {}
            quality = float(signals.get("quality_score", 0.0)) if tier == TIER_DISPUTED else 0.0
            return (TIER_SORT_ORDER.get(tier, 2), -quality, cue.start_time, cue.end_time)

        sorted_rows = sorted(rows, key=_sort_key)
        self.rows = sorted_rows
        self.scan_completed = True
        has_review_evidence = any(hasattr(cue, "review_reason") for cue in sorted_rows)
        disputed_count = sum(self._row_tier(cue) == TIER_DISPUTED for cue in sorted_rows)
        agreed_count = sum(self._row_tier(cue) == TIER_AGREED for cue in sorted_rows)
        low_count = sum(self._row_tier(cue) == TIER_LOW_CONFIDENCE for cue in sorted_rows)
        active_count = disputed_count + agreed_count

        self.disputed_badge.setText(f"分歧 {disputed_count}")
        self.disputed_badge.setVisible(disputed_count > 0)
        self.agreed_badge.setText(f"一致 {agreed_count}")
        self.agreed_badge.setVisible(agreed_count > 0)
        self.low_badge.setText(f"低可信 {low_count}")
        self.low_badge.setVisible(low_count > 0)

        if not sorted_rows:
            self.status.setText("检查完成，未发现持续语音与字幕空档重合。")
        elif has_review_evidence:
            self.status.setText(
                f"复听完成：模型分歧 {disputed_count} 处（已置顶），"
                f"双模型一致 {agreed_count} 处（待确认），"
                f"低可信/疑似幻觉 {low_count} 处（已默认折叠）。请试听后勾选。"
            )
        else:
            suggested = sum(bool(cue.text) for cue in sorted_rows)
            self.status.setText(
                f"复听得到 {suggested} 条候选原文，另有 {len(sorted_rows) - suggested} 处空档可手动听写。请试听后勾选。"
            )

        ts_font = mono_font(12)
        ts_brush = QBrush(DesignTokens.text_muted())

        self._populating = True
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(sorted_rows))
            self.table.setColumnHidden(3, not has_review_evidence)
            for row, cue in enumerate(sorted_rows):
                tier = self._row_tier(cue)
                pal = DesignTokens.semantic(_TIER_TO_SEMANTIC.get(tier, "neutral"))
                tint = pal["bg"]

                check = QTableWidgetItem()
                check.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                check.setCheckState(Qt.Unchecked)
                check.setData(_ROLE_TIER, tier)
                self.table.setItem(row, 0, check)

                dur_s = max(0.0, (cue.end_time - cue.start_time) / 1000.0)
                stamp = QTableWidgetItem(cue.to_srt_ts())
                stamp.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                stamp.setFont(ts_font)
                stamp.setForeground(ts_brush)
                stamp.setTextAlignment(Qt.AlignCenter)
                stamp.setToolTip(f"时长 {dur_s:.1f} 秒（双击试听此片段）")
                self.table.setItem(row, 1, stamp)

                candidate = QTableWidgetItem(cue.text)
                if has_review_evidence and tier == TIER_AGREED:
                    candidate.setBackground(tint)
                self.table.setItem(row, 2, candidate)

                ev_lines = 1
                if hasattr(cue, "review_reason"):
                    evidence_text = self._format_evidence(cue, tier)
                    evidence = QTableWidgetItem(evidence_text)
                    evidence.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    evidence.setToolTip(evidence_text)
                    evidence.setBackground(tint)
                    self.table.setItem(row, 3, evidence)
                    ev_lines = evidence_text.count("\n") + 1
                cand_lines = max(1, (len(cue.text or "") // 24) + 1)
                est_lines = max(ev_lines, cand_lines)
                self.table.setRowHeight(row, max(50, min(148, est_lines * 21 + 20)))

            self.table.setColumnWidth(0, 56)
            self.table.setColumnWidth(1, 200)
        finally:
            self._populating = False
            self.table.setUpdatesEnabled(True)

        self.show_empty.setText(f"显示低可信/疑似幻觉与手动听写空档（{low_count} 处）")
        self.show_empty.setChecked(active_count == 0)
        self.show_empty.setVisible(active_count > 0 and low_count > 0)
        self._filter_rows(self.show_empty.isChecked())
        self.listen.setEnabled(bool(sorted_rows))
        self.apply.setEnabled(bool(sorted_rows))
        self.apply_and_translate.setEnabled(bool(sorted_rows))
        self._update_apply_labels()
        self._update_context_panel(self.table.currentRow())

    def _filter_rows(self, show_low):
        visible = []
        self.table.setUpdatesEnabled(False)
        try:
            for row, cue in enumerate(self.rows):
                tier = self._row_tier(cue)
                item = self.table.item(row, 2)
                text = item.text().strip() if item else ""
                is_active = tier in (TIER_DISPUTED, TIER_AGREED) or bool(text)
                hidden = not (show_low or is_active)
                self.table.setRowHidden(row, hidden)
                if not hidden:
                    visible.append(row)
        finally:
            self.table.setUpdatesEnabled(True)
        if visible and self.table.currentRow() not in visible:
            self.table.setCurrentCell(visible[0], 2)
        self._update_context_panel(self.table.currentRow())

    def _adjacent_subtitles(self, cue):
        prev_cue = None
        next_cue = None
        for existing in self.subtitles:
            if existing.start_time <= cue.start_time:
                prev_cue = existing
            elif existing.start_time >= cue.start_time and next_cue is None:
                next_cue = existing
                break
        return prev_cue, next_cue

    @staticmethod
    def _format_neighbor(prefix: str, cue) -> str:
        if cue is None:
            return f"{prefix}：—"
        text = cue.text.strip().replace("\n", " / ")
        zh = getattr(cue, "translated_text", "").strip().replace("\n", " / ")
        line = f"{prefix} ({cue.to_srt_ts()})：{text}"
        if zh:
            line += f"  |  {zh}"
        return line

    def _update_context_panel(self, row: int):
        if not 0 <= row < len(self.rows):
            self.context_prev_label.setText("前一句：—")
            self.context_curr_label.setText("当前空档：请选择一行以查看前后句语境")
            self.context_next_label.setText("后一句：—")
            for btn in (self.adopt_whisper_btn, self.adopt_qwen_btn, self.clear_row_btn):
                btn.setEnabled(False)
            return
        cue = self.rows[row]
        prev_cue, next_cue = self._adjacent_subtitles(cue)
        self.context_prev_label.setText(self._format_neighbor("前一句", prev_cue))
        self.context_next_label.setText(self._format_neighbor("后一句", next_cue))

        tier = self._row_tier(cue)
        dur_s = max(0.0, (cue.end_time - cue.start_time) / 1000.0)
        reason = getattr(cue, "review_reason", "")
        summary = f"当前空档 ({cue.to_srt_ts()}，{dur_s:.1f}s) · {TIER_LABELS.get(tier, tier)}"
        if reason:
            summary += f" · {reason}"
        self.context_curr_label.setText(summary)

        whisper = getattr(cue, "whisper_text", "").strip()
        qwen = getattr(cue, "qwen_text", "").strip()
        self.adopt_whisper_btn.setEnabled(bool(whisper))
        self.adopt_whisper_btn.setToolTip(whisper or "Whisper 无候选原文")
        self.adopt_qwen_btn.setEnabled(bool(qwen))
        self.adopt_qwen_btn.setToolTip(qwen or "Qwen3-ASR 无候选原文")
        self.clear_row_btn.setEnabled(True)

    def _adopt_decoder_text(self, attr: str):
        row = self.table.currentRow()
        if not 0 <= row < len(self.rows):
            return
        text = getattr(self.rows[row], attr, "").strip()
        if not text:
            return
        item = self.table.item(row, 2)
        if item is not None:
            item.setText(text)
        check = self.table.item(row, 0)
        if check is not None:
            check.setCheckState(Qt.Checked)
        self._update_apply_labels()

    def _clear_current_row(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.rows):
            return
        item = self.table.item(row, 2)
        if item is not None:
            item.setText("")
        check = self.table.item(row, 0)
        if check is not None:
            check.setCheckState(Qt.Unchecked)
        self._update_apply_labels()

    def _on_interactive_edit_committed(self, row: int):
        if not 0 <= row < len(self.rows):
            return
        item = self.table.item(row, 2)
        check = self.table.item(row, 0)
        if item is not None and check is not None and item.text().strip():
            check.setCheckState(Qt.Checked)
        self._update_apply_labels()

    def _on_item_changed(self, _item):
        if not self._populating:
            self._update_apply_labels()

    def _checked_valid_count(self) -> int:
        count = 0
        for row in range(len(self.rows)):
            check = self.table.item(row, 0)
            text_item = self.table.item(row, 2)
            if check and text_item and check.checkState() == Qt.Checked and text_item.text().strip():
                count += 1
        return count

    def _update_apply_labels(self):
        count = self._checked_valid_count()
        suffix = f" ({count})" if count else ""
        self.apply.setText(f"加入勾选字幕{suffix}")
        self.apply_and_translate.setText(f"加入并自动补翻{suffix}")

    def _on_cell_double_clicked(self, row: int, col: int):
        if col in (1, 3) and 0 <= row < len(self.rows):
            self._listen()

    def selected_cues(self):
        result = []
        for row, cue in enumerate(self.rows):
            text = self.table.item(row, 2).text().strip()
            if self.table.item(row, 0).checkState() == Qt.Checked and text:
                gap_id = getattr(cue, "gap_id", "") or getattr(cue, "source_gap_id", "")
                segment_id = getattr(cue, "linked_segment_id", "") or new_segment_id()
                if hasattr(cue, "resolution"):
                    cue.resolution = "accepted"
                if hasattr(cue, "linked_segment_id"):
                    cue.linked_segment_id = segment_id
                result.append(
                    ASRDataSeg(
                        text,
                        cue.start_time,
                        cue.end_time,
                        segment_id=segment_id,
                        source_gap_id=gap_id,
                    )
                )
        return result

    def gap_records(self):
        return [cue.to_record() for cue in self.rows if hasattr(cue, "to_record")]

    def _preview_media(self):
        source = resolve_project_audio(self.subtitle_path, self.media, prefer_dialogue=not self.original_audio.isChecked())
        return source.path if source else self.media

    def _build_preview_args(self, cue):
        pad_ms = 1500 if self.context_preview.isChecked() else 350
        return AudioSegmentPlayer.build_ffmpeg_args(
            self._preview_media(),
            cue.start_time,
            cue.end_time,
            self.preview_file,
            pad_ms=pad_ms,
            boost_audio=self.boost_audio.isChecked(),
        )

    def _listen(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.rows):
            return
        cue = self.rows[row]
        pad_ms = 1500 if self.context_preview.isChecked() else 350
        self.audio_player.play_segment(
            self._preview_media(),
            cue.start_time,
            cue.end_time,
            pad_ms=pad_ms,
            boost_audio=self.boost_audio.isChecked(),
        )

    def done(self, result):
        worker = getattr(self, "worker", None)
        if worker is not None:
            for sig, slot in (
                (worker.ready, self._show_rows),
                (worker.status, self.status.setText),
                (worker.error, self._on_worker_error),
            ):
                try:
                    sig.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            worker.stop()
        self.busy_bar.stop()
        self.audio_player.cleanup()
        super().done(result)
