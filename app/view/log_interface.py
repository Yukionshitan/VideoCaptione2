# -*- coding: utf-8 -*-
"""Dedicated left-sidebar Logs viewer page with level filters, traceback grouping, search, and error jumping."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import List, Optional, Sequence, Tuple

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer
from PyQt5.QtGui import QFont, QSyntaxHighlighter, QTextCharFormat, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    ComboBox,
    FluentIcon as FIF,
    InfoBar,
    PlainTextEdit,
    SearchLineEdit,
    TransparentPushButton,
    TransparentToolButton,
)

from app.config import LOG_PATH
from app.core.utils.logger import redact_log_text
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    DesignTokens,
    FONT_STYLE,
    PAGE_MARGINS,
    PageHeader,
    RADIUS_MD,
    SemanticBadge,
    SoftToggleButton,
    SurfaceCard,
    _connect_theme_listener,
    apply_page_font,
    mono_font,
    rgba_css,
)

_LOG_HEADER_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+-\s+(\S+)\s+-\s+(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+-\s+(.*)$"
)
_TRACEBACK_START_RE = re.compile(r"^Traceback \(most recent call last\):$")
_EXCEPTION_LINE_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_.]*)?(?:Error|Exception|Warning|Exit|Interrupt)\b(?::.*)?$")
_CHAIN_PREFIXES = ("During handling of the above exception", "The above exception was the direct cause")
_TRACEBACK_END_RE = re.compile(r"^[\w.]+(?::.*)?$")


@dataclass(frozen=True)
class LogEntry:
    """One logical log record (possibly spanning multiple traceback lines)."""

    level: str  # "ERROR" | "WARNING" | "INFO"
    text: str


def _normalize_level(raw_level: str) -> str:
    lvl = (raw_level or "").upper()
    if lvl in ("ERROR", "CRITICAL"):
        return "ERROR"
    if lvl == "WARNING":
        return "WARNING"
    return "INFO"


def parse_log_entries(raw_text: str) -> List[LogEntry]:
    """Parse raw log text into logical entries, keeping multi-line tracebacks attached to ERROR blocks."""
    if not raw_text:
        return []

    entries: List[Tuple[str, List[str]]] = []
    in_traceback = False

    lines = redact_log_text(raw_text).splitlines()
    for index, line in enumerate(lines):
        header_match = _LOG_HEADER_RE.match(line)
        if header_match:
            level = _normalize_level(header_match.group(3))
            # The launcher's exception hook puts the traceback on the header itself.
            in_traceback = level == "ERROR" and bool(_TRACEBACK_START_RE.match(header_match.group(4)))
            entries.append((level, [line]))
            continue

        # Python separates chained tracebacks by blank lines and a cause message.
        if entries and entries[-1][0] == "ERROR":
            if line.startswith(_CHAIN_PREFIXES):
                entries[-1][1].append(line)
                in_traceback = True
                continue
            if not line.strip() and index + 1 < len(lines) and lines[index + 1].startswith(_CHAIN_PREFIXES):
                entries[-1][1].append(line)
                continue

        if _TRACEBACK_START_RE.match(line):
            in_traceback = True
            if entries and entries[-1][0] == "ERROR":
                entries[-1][1].append(line)
            else:
                entries.append(("ERROR", [line]))
            continue

        if in_traceback:
            if line.startswith((" ", "\t", "Caused by:")) or not line.strip():
                entries[-1][1].append(line)
                continue
            in_traceback = False
            # Custom exceptions need not end with "Error". Stop before the next plain INFO line.
            if _TRACEBACK_END_RE.match(line):
                entries[-1][1].append(line)
                continue

        # Continuation lines of an indented traceback snippet even if start was truncated by tail window
        if line.startswith(("  File \"", "    ")) and entries and entries[-1][0] == "ERROR":
            entries[-1][1].append(line)
            continue

        if _EXCEPTION_LINE_RE.match(line) and entries and entries[-1][0] == "ERROR":
            entries[-1][1].append(line)
            continue

        if _EXCEPTION_LINE_RE.match(line):
            entries.append(("ERROR", [line]))
            continue

        entries.append(("INFO", [line]))

    return [LogEntry(level=lvl, text="\n".join(lines)) for lvl, lines in entries]


def filter_log_entries(
    entries: Sequence[LogEntry],
    *,
    level_filter: str = "ALL",
    query: str = "",
) -> List[LogEntry]:
    """Filter parsed log entries by severity level and optional case-insensitive substring."""
    q = (query or "").strip().lower()
    lvl = (level_filter or "ALL").upper()
    out: List[LogEntry] = []
    for entry in entries:
        if lvl != "ALL" and entry.level != lvl:
            continue
        if q and q not in entry.text.lower():
            continue
        out.append(entry)
    return out


def _format_file_size(size_bytes: int) -> str:
    size = max(0, int(size_bytes))
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


class _LogSyntaxHighlighter(QSyntaxHighlighter):
    """Theme-adaptive highlighter for timestamps, severity levels, tracebacks, and search matches."""

    def __init__(self, document):
        super().__init__(document)
        self._search_query = ""
        self._build_formats()

    def set_search_query(self, query: str):
        clean = (query or "").strip()
        if clean != self._search_query:
            self._search_query = clean
            self.rehighlight()

    def refresh_theme(self):
        self._build_formats()
        self.rehighlight()

    def _build_formats(self):
        danger = DesignTokens.semantic("danger")
        warn = DesignTokens.semantic("warning")
        accent = DesignTokens.semantic("accent")
        muted = DesignTokens.text_muted()
        secondary = DesignTokens.text_secondary()

        self._fmt_error = QTextCharFormat()
        self._fmt_error.setForeground(danger["text"])

        self._fmt_error_bold = QTextCharFormat()
        self._fmt_error_bold.setForeground(danger["text"])
        self._fmt_error_bold.setFontWeight(QFont.DemiBold)

        self._fmt_warning = QTextCharFormat()
        self._fmt_warning.setForeground(warn["text"])

        self._fmt_warning_bold = QTextCharFormat()
        self._fmt_warning_bold.setForeground(warn["text"])
        self._fmt_warning_bold.setFontWeight(QFont.DemiBold)

        self._fmt_timestamp = QTextCharFormat()
        self._fmt_timestamp.setForeground(muted)

        self._fmt_module = QTextCharFormat()
        self._fmt_module.setForeground(secondary)

        self._fmt_traceback_frame = QTextCharFormat()
        self._fmt_traceback_frame.setForeground(danger["text"])

        self._fmt_search = QTextCharFormat()
        self._fmt_search.setBackground(accent["bg_hover"])
        self._fmt_search.setForeground(accent["text"])
        self._fmt_search.setFontWeight(QFont.DemiBold)

    def highlightBlock(self, text: str):
        if not text:
            return
        m = _LOG_HEADER_RE.match(text)
        if m:
            level = _normalize_level(m.group(3))
            # Timestamp & module subtly styled so severity & message pop out
            self.setFormat(m.start(1), m.end(1) - m.start(1), self._fmt_timestamp)
            self.setFormat(m.start(2), m.end(2) - m.start(2), self._fmt_module)
            if level == "ERROR":
                self.setFormat(m.start(3), m.end(3) - m.start(3), self._fmt_error_bold)
                self.setFormat(m.start(4), len(text) - m.start(4), self._fmt_error)
            elif level == "WARNING":
                self.setFormat(m.start(3), m.end(3) - m.start(3), self._fmt_warning_bold)
                self.setFormat(m.start(4), len(text) - m.start(4), self._fmt_warning)
        elif _TRACEBACK_START_RE.match(text) or _EXCEPTION_LINE_RE.match(text):
            self.setFormat(0, len(text), self._fmt_error_bold)
        elif text.startswith(("  File \"", "    ")):
            self.setFormat(0, len(text), self._fmt_traceback_frame)

        if self._search_query:
            lower_text = text.lower()
            needle = self._search_query.lower()
            needle_len = len(needle)
            pos = 0
            while True:
                idx = lower_text.find(needle, pos)
                if idx < 0:
                    break
                self.setFormat(idx, needle_len, self._fmt_search)
                pos = idx + needle_len


class LogInterface(QWidget):
    """Top-level left-sidebar page for live log tailing, error filtering, search, and quick export."""

    TAIL_BYTES = 131_072      # 128 KB initial tail window for snappy rendering
    MAX_FULL_BYTES = 2_097_152  # 2 MB cap when user explicitly loads full history
    POLL_INTERVAL_MS = 600

    def __init__(self, parent=None, *, log_dir: Optional[Path] = None):
        super().__init__(parent)
        self.setObjectName("LogInterface")
        self.setWindowTitle(self.tr("运行日志"))
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(FONT_STYLE)

        self._explicit_log_dir = Path(log_dir) if log_dir is not None else None
        self._current_file: Optional[Path] = None
        self._file_identity = None
        self._read_error: Optional[OSError] = None
        self._last_position: int = 0
        self._file_size: int = 0
        self._truncated_prefix: bool = False
        self._load_full_requested: bool = False
        self._cleared_floor: Optional[int] = None
        self._raw_buffer = b""
        self._entries: List[LogEntry] = []
        self._filtered_entries: List[LogEntry] = []
        self._error_block_numbers: List[int] = []
        self._error_jump_cursor: int = -1
        self._level_filter: str = "ALL"
        self._compact: bool = False

        self.timer = QTimer(self)
        self.timer.setInterval(self.POLL_INTERVAL_MS)
        self.timer.timeout.connect(self.update_log)

        self._init_ui()
        _connect_theme_listener(self, self._on_theme_changed)
        self._refresh_file_list()
        self.update_log(force_reload=True)

    @property
    def log_dir(self) -> Path:
        return self._explicit_log_dir if self._explicit_log_dir is not None else Path(LOG_PATH)

    # ------------------------------------------------------------------ UI Setup

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*PAGE_MARGINS)
        layout.setSpacing(12)

        # 1. Page Header
        self.page_header = PageHeader(
            self.tr("运行日志"),
            self.tr("实时追踪转录、翻译与合成运行状态，按错误 / 警告快速筛查并一键复制报错。"),
            self,
        )
        self.copy_errors_btn = TransparentPushButton(FIF.COPY, self.tr("复制错误"), self.page_header)
        self.copy_errors_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.copy_errors_btn.setToolTip(self.tr("复制已加载范围内的所有错误与堆栈信息，不受搜索和筛选影响"))
        self.copy_errors_btn.clicked.connect(self.copy_errors)

        self.copy_view_btn = TransparentPushButton(FIF.DOCUMENT, self.tr("复制视图"), self.page_header)
        self.copy_view_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.copy_view_btn.setToolTip(self.tr("复制下方日志窗口中当前筛选显示的全部内容"))
        self.copy_view_btn.clicked.connect(self.copy_current_view)

        self.open_folder_btn = TransparentPushButton(FIF.FOLDER, self.tr("打开目录"), self.page_header)
        self.open_folder_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.open_folder_btn.setToolTip(self.tr("在资源管理器中打开日志文件所在文件夹"))
        self.open_folder_btn.clicked.connect(self.open_log_folder)

        self.page_header.actions.addWidget(self.copy_errors_btn)
        self.page_header.actions.addWidget(self.copy_view_btn)
        self.page_header.actions.addWidget(self.open_folder_btn)
        layout.addWidget(self.page_header)

        # 2. Controls & Filter Card
        self.control_card = SurfaceCard(self, radius=RADIUS_MD)
        ctrl_lay = QVBoxLayout(self.control_card)
        ctrl_lay.setContentsMargins(12, 10, 12, 10)
        ctrl_lay.setSpacing(8)

        # Row 1: File picker, Search, Live tail controls
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.file_combo = ComboBox(self.control_card)
        self.file_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.file_combo.setMinimumWidth(108)
        self.file_combo.setToolTip(self.tr("切换查看当前日志或历史轮转日志文件"))
        self.file_combo.currentIndexChanged.connect(self._on_file_changed)

        self.search_input = SearchLineEdit(self.control_card)
        self.search_input.setPlaceholderText(self.tr("搜索报错信息、模块名或关键字…"))
        self.search_input.setMinimumWidth(100)
        self.search_input.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.search_input.textChanged.connect(self._on_search_changed)

        self.auto_scroll_btn = SoftToggleButton(
            FIF.DOWN,
            self.tr("跟随最新"),
            parent=self.control_card,
            tone="accent",
            compact=True,
            checkable=True,
        )
        self.auto_scroll_btn.setChecked(True)
        self.auto_scroll_btn.toggled.connect(self._follow_latest)
        self.auto_scroll_btn.setToolTip(self.tr("开启后有新日志写入时自动滚动到底部；向上翻阅时可取消勾选暂停跟随"))

        self.refresh_btn = TransparentToolButton(FIF.SYNC, self.control_card)
        self.refresh_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.refresh_btn.setToolTip(self.tr("立即刷新日志列表与最新内容"))
        self.refresh_btn.clicked.connect(self._on_manual_refresh)

        self.clear_view_btn = TransparentPushButton(FIF.DELETE, self.tr("清屏"), self.control_card)
        self.clear_view_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.clear_view_btn.setToolTip(
            self.tr("仅清空当前显示区域并从此刻起追踪新日志，不会删除磁盘上的日志文件")
        )
        self.clear_view_btn.clicked.connect(self.clear_view)

        row1.addWidget(self.file_combo)
        row1.addWidget(self.search_input, 1)
        row1.addWidget(self.auto_scroll_btn)
        row1.addWidget(self.refresh_btn)
        row1.addWidget(self.clear_view_btn)
        ctrl_lay.addLayout(row1)

        # Row 2: Severity filter pills + Error quick jump + Status caption
        row2 = QHBoxLayout()
        row2.setSpacing(6)

        self.filter_all_btn = SoftToggleButton(
            self.tr("全部"), parent=self.control_card, tone="accent", pill=True, compact=True
        )
        self.filter_error_btn = SoftToggleButton(
            self.tr("仅错误"), parent=self.control_card, tone="danger", pill=True, show_dot=True, compact=True
        )
        self.filter_warning_btn = SoftToggleButton(
            self.tr("警告"), parent=self.control_card, tone="warning", pill=True, show_dot=True, compact=True
        )
        self.filter_info_btn = SoftToggleButton(
            self.tr("信息"), parent=self.control_card, tone="info", pill=True, show_dot=True, compact=True
        )
        self.filter_all_btn.setToolTip(self.tr("显示全部级别日志"))
        self.filter_error_btn.setToolTip(self.tr("仅显示 ERROR / CRITICAL 报错及其完整堆栈信息"))
        self.filter_warning_btn.setToolTip(self.tr("仅显示 WARNING 警告信息"))
        self.filter_info_btn.setToolTip(self.tr("仅显示普通运行进度与状态信息"))
        self.filter_all_btn.setChecked(True)

        self._level_buttons = {
            "ALL": self.filter_all_btn,
            "ERROR": self.filter_error_btn,
            "WARNING": self.filter_warning_btn,
            "INFO": self.filter_info_btn,
        }
        for lvl, btn in self._level_buttons.items():
            btn.clicked.connect(lambda _=False, k=lvl: self.set_level_filter(k))
            row2.addWidget(btn)

        row2.addStretch(1)

        self.jump_error_btn = TransparentPushButton(FIF.DOWN, self.tr("定位错误"), self.control_card)
        self.jump_error_btn.setFixedHeight(26)
        self.jump_error_btn.setToolTip(self.tr("在当前视图中依次跳转到错误行（从最新错误开始循环）"))
        self.jump_error_btn.clicked.connect(self.jump_next_error)
        self.jump_error_btn.hide()
        row2.addWidget(self.jump_error_btn)

        ctrl_lay.addLayout(row2)

        # Row 3: Compact live status strip
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.status_badge = SemanticBadge(self.tr("正常"), self.control_card, tone="success")
        self.status_label = CaptionLabel("", self.control_card)
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.load_full_btn = TransparentPushButton(FIF.HISTORY, self.tr("加载更多历史"), self.control_card)
        self.load_full_btn.setFixedHeight(24)
        self.load_full_btn.setToolTip(self.tr("当前仅展示文件末尾 128 KB；点击加载更早历史（最多 2 MB）"))
        self.load_full_btn.clicked.connect(self._on_load_more_or_restore)
        self.load_full_btn.hide()
        status_row.addWidget(self.status_badge)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.load_full_btn)
        ctrl_lay.addLayout(status_row)

        layout.addWidget(self.control_card)

        # 3. Log Viewer Surface
        self.viewer_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        viewer_lay = QVBoxLayout(self.viewer_card)
        viewer_lay.setContentsMargins(8, 8, 8, 8)
        viewer_lay.setSpacing(0)

        self.log_text = PlainTextEdit(self.viewer_card)
        self.log_text.setReadOnly(True)
        self.log_text.setFont(mono_font(12))
        self.log_text.setLineWrapMode(PlainTextEdit.WidgetWidth)
        self.log_text.setPlaceholderText(self.tr("暂无日志，开始使用后会自动更新"))
        self._highlighter = _LogSyntaxHighlighter(self.log_text.document())
        viewer_lay.addWidget(self.log_text)
        layout.addWidget(self.viewer_card, 1)

        self._apply_theme_styles()
        apply_page_font(self)

    def _apply_theme_styles(self):
        secondary = rgba_css(DesignTokens.text_secondary())
        self.status_label.setStyleSheet(f"color: {secondary};")
        self._highlighter.refresh_theme()

    def _on_theme_changed(self, *_):
        self._apply_theme_styles()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 780
        if compact != self._compact:
            self._compact = compact
            self._update_filter_badges()

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_file_list()
        self.update_log()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)

    # ------------------------------------------------------------------ File Discovery & Reading

    def _discover_log_files(self) -> List[Path]:
        log_dir = self.log_dir
        primary = log_dir / "app.log"
        files: List[Path] = []
        if log_dir.is_dir():
            for p in sorted(
                log_dir.iterdir(),
                key=lambda item: (
                    0 if item.name == "app.log" else 1,
                    item.name.lower(),
                ),
            ):
                if p.is_file() and (p.name == "app.log" or p.name.startswith("app.log.") or p.suffix.lower() == ".log"):
                    files.append(p)
        if not files:
            files.append(primary)
        return files

    def _refresh_file_list(self):
        try:
            files = self._discover_log_files()
        except OSError:
            # A directory lock must not prevent constructing the main window.
            files = [self._current_file or self.log_dir / "app.log"]
        current_path = self._current_file
        blocker = QSignalBlocker(self.file_combo)
        self.file_combo.clear()
        selected_idx = 0
        for idx, path in enumerate(files):
            self.file_combo.addItem(path.name, userData=str(path))
            if current_path is not None and path == current_path:
                selected_idx = idx
        self.file_combo.setCurrentIndex(selected_idx)
        del blocker
        self._current_file = files[selected_idx]

    def _on_file_changed(self, _index: int):
        data = self.file_combo.currentData()
        if not data:
            return
        new_path = Path(str(data))
        if new_path != self._current_file:
            self._current_file = new_path
            self._file_identity = None
            self._last_position = 0
            self._cleared_floor = None
            self._load_full_requested = False
            self._raw_buffer = b""
            self.update_log(force_reload=True)

    def _on_manual_refresh(self):
        self._refresh_file_list()
        self.update_log(force_reload=True)

    def _on_load_more_or_restore(self):
        if self._cleared_floor is not None:
            self._cleared_floor = None
        else:
            self._load_full_requested = True
        self.update_log(force_reload=True)

    def _visible_prefix_blocks(self, line_count: int) -> int:
        """Map evicted raw lines to Qt blocks in the previously filtered document."""
        if len(self._filtered_entries) == len(self._entries):
            return line_count
        visible = iter(self._filtered_entries)
        current = next(visible, None)
        blocks = 0
        for entry in self._entries:
            if current is None or line_count <= 0:
                break
            size = entry.text.count("\n") + 1
            if entry is current:
                blocks += min(size, line_count)
                current = next(visible, None)
            line_count -= size
        return blocks

    def update_log(self, *, force_reload: bool = False):
        target = self._current_file or (self.log_dir / "app.log")
        window_bytes = self.MAX_FULL_BYTES if self._load_full_requested else self.TAIL_BYTES
        dropped_blocks = 0
        cut = 0
        previous = self._raw_buffer

        try:
            with target.open("rb") as source:
                stat = os.fstat(source.fileno())
                identity = (stat.st_dev, stat.st_ino)
                self._file_size = stat.st_size
                rotated = identity != self._file_identity or stat.st_size < self._last_position
                if rotated:
                    self._cleared_floor = None
                replaced = force_reload or rotated or self._read_error is not None
                if not replaced and stat.st_size == self._last_position:
                    return

                # Work in bytes throughout. The same boundary rule applies on initial
                # load, a large burst of new lines, and eviction of older records.
                floor = self._cleared_floor or 0
                limit = window_bytes if replaced and self._cleared_floor is None else self.MAX_FULL_BYTES
                start = max(floor, stat.st_size - limit)
                if replaced or start > self._last_position:
                    replaced = True
                    # Keep one preceding byte to distinguish a clean line boundary.
                    source.seek(start - 1 if start > floor else start)
                    data = source.read(stat.st_size - source.tell())
                else:
                    source.seek(self._last_position)
                    data = self._raw_buffer + source.read(stat.st_size - self._last_position)
                if len(data) > limit:
                    newline = data.find(b"\n", len(data) - limit - 1)
                    cut = newline + 1 if newline >= 0 else len(data) - limit
                    if not replaced:
                        dropped_blocks = self._visible_prefix_blocks(data.count(b"\n", 0, cut))
                    data = data[cut:]
                self._raw_buffer = data
                self._last_position = source.tell()
                self._file_identity = identity
                self._truncated_prefix = self._last_position > len(data)
        except OSError as exc:
            if isinstance(exc, FileNotFoundError):
                self._file_identity = None
                self._last_position = self._file_size = 0
                self._truncated_prefix = False
                self._raw_buffer = b""
            self._read_error = exc.with_traceback(None)
            self._error_jump_cursor = -1
            self._entries = []
            self._render_filtered_view(preserve_scroll=False)
            return

        self._read_error = None
        if replaced:
            self._error_jump_cursor = -1
        # A complete line can start a new group unless it continues an error.
        # Rotation, eviction, partial UTF-8 and traceback continuations rebuild below.
        if (not replaced and not cut and previous.endswith(b"\n") and data.endswith(b"\n")
                and self._append_records(data[len(previous):])):
            return
        self._entries = parse_log_entries(self._raw_buffer.decode("utf-8", errors="replace"))
        self._render_filtered_view(preserve_scroll=not replaced, dropped_blocks=dropped_blocks)

    # ------------------------------------------------------------------ Filtering & Rendering

    def _append_records(self, chunk):
        text = chunk.decode("utf-8", errors="replace")
        if not self._filtered_entries or (self._entries[-1].level == "ERROR"
                                          and not _LOG_HEADER_RE.match(text.partition("\n")[0])):
            return False
        added = parse_log_entries(text)
        visible = filter_log_entries(added, level_filter=self._level_filter, query=self.search_input.text())
        if visible:
            bar = self.log_text.verticalScrollBar()
            position = bar.value()
            follow = (self.auto_scroll_btn.isChecked() and position >= bar.maximum() - 4
                      and not self.log_text.textCursor().hasSelection())
            selection = self.log_text.textCursor()
            anchor, end = selection.anchor(), selection.position()
            cursor = QTextCursor(self.log_text.document())
            cursor.movePosition(QTextCursor.End)
            line = cursor.blockNumber() + 1
            for entry in visible:
                if entry.level == "ERROR":
                    self._error_block_numbers.append(line)
                line += entry.text.count("\n") + 1
            cursor.insertText("\n" + "\n".join(entry.text for entry in visible))
            if follow:
                self.log_text.moveCursor(QTextCursor.End)
            elif anchor != end:
                selection.setPosition(anchor)
                selection.setPosition(end, QTextCursor.KeepAnchor)
                self.log_text.setTextCursor(selection)
            bar.setValue(bar.maximum() if follow else position)
        self._entries.extend(added)
        self._filtered_entries.extend(visible)
        self._update_filter_badges()
        self._update_status_strip()
        return True

    def set_level_filter(self, level: str):
        lvl = (level or "ALL").upper()
        if lvl not in self._level_buttons:
            lvl = "ALL"
        self._level_filter = lvl
        for key, btn in self._level_buttons.items():
            # clicked (not toggled) drives set_level_filter; letting toggled emit updates SoftToggleButton style
            btn.setChecked(key == lvl)
        self._error_jump_cursor = -1
        self._render_filtered_view(preserve_scroll=False)

    def _on_search_changed(self, text: str):
        self._highlighter.set_search_query(text)
        self._error_jump_cursor = -1
        self._render_filtered_view(preserve_scroll=False)

    def _render_filtered_view(self, *, preserve_scroll: bool = True, dropped_blocks: int = 0):
        query = self.search_input.text().strip()
        self._filtered_entries = filter_log_entries(
            self._entries,
            level_filter=self._level_filter,
            query=query,
        )

        scrollbar = self.log_text.verticalScrollBar()
        old_val = scrollbar.value()
        was_at_bottom = old_val >= max(0, scrollbar.maximum() - 4)
        cursor = self.log_text.textCursor()
        offset = 0
        if dropped_blocks:
            # Qt cursor positions are UTF-16 offsets, not byte or Python character counts.
            doc = self.log_text.document()
            first = doc.findBlockByNumber(dropped_blocks)
            offset = first.position() if first.isValid() else doc.characterCount()
            old_val = max(0, old_val - first.firstLineNumber()) if first.isValid() else 0
        selection = None
        if preserve_scroll and cursor.hasSelection() and cursor.selectionStart() >= offset:
            selection = (cursor.anchor() - offset, cursor.position() - offset, cursor.selectedText())

        self._error_block_numbers = []
        if isinstance(self._read_error, FileNotFoundError):
            self.log_text.setPlainText(self.tr("暂无日志，开始使用后会自动更新"))
        elif self._read_error is not None:
            self.log_text.setPlainText(self.tr("无法读取日志：") + str(self._read_error))
        elif not self._filtered_entries:
            if not self._entries:
                if self._cleared_floor is not None:
                    self.log_text.setPlainText(
                        self.tr("已清屏，正在等待新日志写入…（点击「恢复历史」可查看之前的记录）")
                    )
                else:
                    self.log_text.setPlainText(self.tr("当前日志文件为空"))
            else:
                self.log_text.setPlainText(self.tr("没有符合当前筛选或搜索条件的日志记录"))
        else:
            rendered_chunks: List[str] = []
            line_cursor = 0
            for entry in self._filtered_entries:
                if entry.level == "ERROR":
                    self._error_block_numbers.append(line_cursor)
                rendered_chunks.append(entry.text)
                line_cursor += entry.text.count("\n") + 1
            self.log_text.setPlainText("\n".join(rendered_chunks))

        if selection and max(selection[:2]) < self.log_text.document().characterCount():
            restored = self.log_text.textCursor()
            restored.setPosition(selection[0])
            restored.setPosition(selection[1], QTextCursor.KeepAnchor)
            if restored.selectedText() == selection[2]:
                self.log_text.setTextCursor(restored)
            scrollbar.setValue(min(old_val, scrollbar.maximum()))
        elif self.auto_scroll_btn.isChecked() and (not preserve_scroll or was_at_bottom):
            self.log_text.moveCursor(QTextCursor.End)
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(min(old_val, scrollbar.maximum()))

        self._update_filter_badges()
        self._update_status_strip()

    def _update_filter_badges(self):
        total = len(self._entries)
        err_cnt = sum(1 for e in self._entries if e.level == "ERROR")
        warn_cnt = sum(1 for e in self._entries if e.level == "WARNING")
        info_cnt = sum(1 for e in self._entries if e.level == "INFO")

        if self._compact:
            self.filter_all_btn.setText(self.tr(f"全部 {total}"))
            self.filter_error_btn.setText(self.tr(f"错误 {err_cnt}"))
            self.filter_warning_btn.setText(self.tr(f"警告 {warn_cnt}"))
            self.filter_info_btn.setText(self.tr(f"信息 {info_cnt}"))
        else:
            self.filter_all_btn.setText(self.tr(f"全部 ({total})"))
            self.filter_error_btn.setText(self.tr(f"仅错误 ({err_cnt})"))
            self.filter_warning_btn.setText(self.tr(f"警告 ({warn_cnt})"))
            self.filter_info_btn.setText(self.tr(f"信息 ({info_cnt})"))

        self.copy_errors_btn.setEnabled(err_cnt > 0)
        self.jump_error_btn.setVisible(bool(self._error_block_numbers))
        if self._error_block_numbers:
            self.jump_error_btn.setText(
                self.tr(f"定位错误 ({len(self._error_block_numbers)})")
                if not self._compact
                else self.tr(f"错误({len(self._error_block_numbers)})")
            )

        if self._cleared_floor is not None:
            self.load_full_btn.setText(self.tr("恢复历史"))
            self.load_full_btn.setToolTip(self.tr("恢复显示清屏前的历史日志"))
            self.load_full_btn.show()
        elif self._truncated_prefix and not self._load_full_requested:
            self.load_full_btn.setText(self.tr("加载更多历史"))
            self.load_full_btn.setToolTip(self.tr("当前仅展示文件末尾 128 KB；点击加载更早历史（最多 2 MB）"))
            self.load_full_btn.show()
        else:
            self.load_full_btn.hide()

    def _update_status_strip(self):
        file_name = self._current_file.name if self._current_file else "app.log"
        if isinstance(self._read_error, FileNotFoundError):
            self.status_badge.setText(self.tr("等待写入"))
            self.status_badge.set_tone("neutral")
            self.status_label.setText(self.tr(f"{file_name} 尚未生成，开始转录、翻译或合成后会自动记录日志。"))
            return
        if self._read_error is not None:
            self.status_badge.setText(self.tr("读取失败"))
            self.status_badge.set_tone("danger")
            self.status_label.setText(f"{file_name}：{self._read_error}")
            return

        err_cnt = sum(1 for e in self._entries if e.level == "ERROR")
        warn_cnt = sum(1 for e in self._entries if e.level == "WARNING")
        shown = len(self._filtered_entries)
        total = len(self._entries)
        size_str = _format_file_size(self._file_size)
        window_note = self.tr("（仅统计已加载的末尾记录）") if self._truncated_prefix else ""
        if self._cleared_floor is not None:
            window_note = self.tr("（已清屏，仅追踪新写入）")

        if err_cnt > 0:
            self.status_badge.setText(self.tr(f"{err_cnt} 条错误"))
            self.status_badge.set_tone("danger")
            self.status_label.setText(
                self.tr(
                    f"{file_name} · {size_str}{window_note} · 显示 {shown}/{total} 条"
                    " · 点击「仅错误」或「定位错误」可快速查看报错与堆栈"
                )
            )
        elif warn_cnt > 0:
            self.status_badge.setText(self.tr(f"{warn_cnt} 条警告"))
            self.status_badge.set_tone("warning")
            self.status_label.setText(
                self.tr(f"{file_name} · {size_str}{window_note} · 显示 {shown}/{total} 条 · 暂无错误")
            )
        else:
            self.status_badge.setText(self.tr("已加载范围无错误") if window_note else self.tr("运行正常"))
            self.status_badge.set_tone("success")
            self.status_label.setText(
                self.tr(f"{file_name} · {size_str}{window_note} · 显示 {shown}/{total} 条 · 实时自动刷新中")
            )

    # ------------------------------------------------------------------ Actions

    def _follow_latest(self, enabled: bool):
        if enabled:
            self.log_text.moveCursor(QTextCursor.End)
            bar = self.log_text.verticalScrollBar()
            bar.setValue(bar.maximum())

    def jump_next_error(self):
        """Cycle through ERROR blocks in the current view, starting from the newest error."""
        if not self._error_block_numbers:
            return
        if self._error_jump_cursor < 0:
            self._error_jump_cursor = len(self._error_block_numbers) - 1
        else:
            self._error_jump_cursor = (self._error_jump_cursor - 1) % len(self._error_block_numbers)
        block_num = self._error_block_numbers[self._error_jump_cursor]
        block = self.log_text.document().findBlockByNumber(block_num)
        if not block.isValid():
            return
        # Pause auto-scroll so user can inspect the jumped error without being snapped back
        self.auto_scroll_btn.setChecked(False)
        cursor = QTextCursor(block)
        cursor.select(QTextCursor.LineUnderCursor)
        self.log_text.setTextCursor(cursor)
        self.log_text.centerCursor()

    def clear_view(self):
        """Non-destructively clear the on-screen log viewer from the current EOF onwards."""
        target = self._current_file or (self.log_dir / "app.log")
        try:
            with target.open("rb") as source:
                stat = os.fstat(source.fileno())
            self._file_identity = (stat.st_dev, stat.st_ino)
            self._file_size = self._last_position = stat.st_size
        except FileNotFoundError:
            self._file_identity = None
            self._file_size = self._last_position = 0
        except OSError as exc:
            InfoBar.warning(self.tr("无法清屏"), str(exc), parent=self)
            return
        self._cleared_floor = self._last_position
        self._read_error = None
        self._raw_buffer = b""
        self._entries = []
        self._filtered_entries = []
        self._error_block_numbers = []
        self._error_jump_cursor = -1
        self._render_filtered_view(preserve_scroll=False)

    def copy_errors(self):
        errors = [e.text for e in self._entries if e.level == "ERROR"]
        if not errors:
            InfoBar.info(self.tr("当前无错误日志"), self.tr("已加载日志中没有检测到 ERROR 报错记录。"), duration=2500, parent=self)
            return
        QApplication.clipboard().setText("\n\n".join(errors))
        InfoBar.success(
            self.tr("已复制错误日志"),
            self.tr(f"已复制 {len(errors)} 条错误及堆栈信息到剪贴板。"),
            duration=2800,
            parent=self,
        )

    def copy_current_view(self):
        text = self.log_text.toPlainText().strip()
        if not text:
            return
        QApplication.clipboard().setText(text)
        InfoBar.success(
            self.tr("已复制到剪贴板"),
            self.tr("当前筛选视图中的日志已复制。"),
            duration=2500,
            parent=self,
        )

    def open_log_folder(self):
        target_dir = self.log_dir
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            os.startfile(str(target_dir))
        except OSError as exc:
            InfoBar.warning(self.tr("无法打开日志目录"), str(exc), parent=self)
