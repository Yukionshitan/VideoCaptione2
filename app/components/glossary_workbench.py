# -*- coding: utf-8 -*-
"""Reusable Fluent workbench & dialogs for Glossary, Do-Not-Translate, Hit Stats, and Affected-Row Retranslation."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QPushButton,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    RoundMenu,
    TransparentDropDownPushButton,
    TransparentToolButton,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBoxBase,
    PrimaryPushButton,
    PushButton,
    SearchLineEdit,
    SegmentedWidget,
    StrongBodyLabel,
    SwitchButton,
    TableWidget,
    TextEdit,
    TransparentPushButton,
    setFont,
)

from app.common.config import cfg
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    PAGE_SPACING,
    apply_page_font,
    DesignTokens,
    rgba_css,
    _connect_theme_listener,
)
from app.core.entities import TargetLanguageEnum
from app.core.subtitle_processor.auto_glossary import (
    DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT,
    build_auto_glossary,
)
from app.core.subtitle_processor.term_rules import (
    AffectedRowImpact,
    GlossaryTermStats,
    compute_glossary_stats,
    find_affected_rows_for_glossary_changes,
    find_dnt_spans,
    mask_texts_for_dnt,
    match_glossary_for_texts,
    trim_subtitle_ending_protected,
    validate_match_pattern,
)
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry,
    GlossaryEntry,
    ProjectTranslationContext,
    format_dnt_lines,
    format_glossary_lines,
    list_saved_project_contexts,
    load_default_context,
    normalize_glossary_language,
    parse_dnt_lines,
    parse_glossary_lines,
    save_default_context,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("glossary_workbench")


def _match_mode_label(mode: str) -> str:
    return "正则" if str(mode or "").strip().lower() == "regex" else "普通文本"


def _match_mode_from_label(label: str) -> str:
    return "regex" if "正则" in str(label or "") else "literal"


class AutoGlossaryExtractThread(CancellableThread):
    """Run auto glossary extraction asynchronously without freezing the UI."""

    extracted = pyqtSignal(list, str, str)  # entries, status, fingerprint
    error = pyqtSignal(str)

    def __init__(
        self,
        texts: Sequence[str],
        *,
        target_language: str,
        existing_prompt: str = "",
        extraction_prompt: str = "",
        blocked_terms: Sequence[str] = (),
        do_not_translate_rules: Sequence[Any] = (),
    ):
        super().__init__()
        self.texts = list(texts or ())
        self.target_language = target_language or "简体中文"
        self.existing_prompt = existing_prompt or ""
        self.extraction_prompt = extraction_prompt or ""
        self.blocked_terms = list(blocked_terms or ())
        self.do_not_translate_rules = list(do_not_translate_rules or ())

    @cancellable_run
    def run(self):
        try:
            task = TaskFactory.create_subtitle_task(file_path="subtitle.srt")
            sub_cfg = task.subtitle_config
            res = build_auto_glossary(
                self.texts,
                target_language=self.target_language,
                existing_prompt=self.existing_prompt,
                extraction_prompt=self.extraction_prompt,
                blocked_terms=self.blocked_terms,
                do_not_translate_rules=self.do_not_translate_rules,
                model=sub_cfg.llm_model,
                base_url=sub_cfg.base_url,
                api_key=sub_cfg.api_key,
                thread_num=max(1, min(4, int(sub_cfg.thread_num or 2))),
                use_cache=False,
                stop_event=self.cancel_token.event,
                allow_local_only=len(self.texts) < 40 and not self.extraction_prompt.strip(),
            )
            check_cancelled()
            self.extracted.emit(list(res.entries), str(res.status), str(res.fingerprint))
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class ExtractionPromptDialog(MessageBoxBase):
    """Edit the custom prompt used for automatic glossary extraction."""

    def __init__(self, current_prompt: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("自动术语提取提示词"))
        self.title_label = StrongBodyLabel(self.tr("自定义自动术语提取提示词"), self)
        self.hint_label = CaptionLabel(
            self.tr("留空或点击「恢复默认」将使用内置提示词；支持使用 ${target_language} 占位符代表当前目标语言。"),
            self,
        )
        self.hint_label.setWordWrap(True)

        header = QHBoxLayout()
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.reset_btn = TransparentPushButton(FIF.HISTORY, self.tr("恢复默认"), self)
        self.reset_btn.clicked.connect(self._reset_default)
        header.addWidget(self.reset_btn)

        self.prompt_edit = TextEdit(self)
        self.prompt_edit.setMinimumSize(560, 260)
        self.prompt_edit.setPlainText(current_prompt or DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT)

        self.viewLayout.addLayout(header)
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.prompt_edit)
        self.yesButton.setText(self.tr("应用"))
        self.cancelButton.setText(self.tr("取消"))

    def _reset_default(self):
        self.prompt_edit.setPlainText(DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT)

    def get_override_prompt(self) -> str:
        text = self.prompt_edit.toPlainText().strip()
        if not text or text == DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT.strip():
            return ""
        return text


class BatchPasteRulesDialog(MessageBoxBase):
    """Multi-line paste dialog for Glossary (`src -> tgt`) or Do-Not-Translate rules."""

    def __init__(self, *, mode: str = "glossary", parent=None):
        super().__init__(parent)
        self._mode = mode
        if mode == "glossary":
            self.setWindowTitle(self.tr("批量粘贴术语"))
            title = self.tr("批量添加术语（每行一条）")
            hint = self.tr("支持格式：原文 -> 译文、原文 = 译文，或用 Tab 分隔「原文\t译文\t备注」。")
            placeholder = "Alice -> 爱丽丝\nBlack Rose -> 黑蔷薇\n魔導具\t魔导具\t世界观术语"
        else:
            self.setWindowTitle(self.tr("批量粘贴禁翻项"))
            title = self.tr("批量添加禁翻内容（每行一条）")
            hint = self.tr("每行一条原样保留的文本（例如特殊标记、英文缩写、拟声词或口癖）。")
            placeholder = "Project SEKAI\nU.S.A.\nCo., Ltd.\n[笑]"

        self.title_label = StrongBodyLabel(title, self)
        self.hint_label = CaptionLabel(hint, self)
        self.hint_label.setWordWrap(True)
        self.text_edit = TextEdit(self)
        self.text_edit.setMinimumSize(500, 220)
        self.text_edit.setPlaceholderText(placeholder)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.text_edit)
        self.yesButton.setText(self.tr("添加"))
        self.cancelButton.setText(self.tr("取消"))

    def parsed_glossary(self) -> List[GlossaryEntry]:
        entries: List[GlossaryEntry] = []
        for raw_line in self.text_edit.toPlainText().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "\t" in line:
                cols = [c.strip() for c in line.split("\t")]
                if cols[0]:
                    src = cols[0]
                    tgt = cols[1] if len(cols) > 1 and cols[1] else src
                    note = cols[2] if len(cols) > 2 else ""
                    entries.append(
                        GlossaryEntry(
                            source=src,
                            target=tgt,
                            note=note,
                            category=note,
                            status="user_verified",
                            match_mode="literal",
                            enabled=True,
                        )
                    )
                continue
            entries.extend(parse_glossary_lines(line, default_status="user_verified"))
        return entries

    def parsed_dnt(self) -> List[DoNotTranslateEntry]:
        return parse_dnt_lines(self.text_edit.toPlainText())


class QuickAddTermDialog(MessageBoxBase):
    """Compact dialog invoked from Subtitle Review right-click menu to add a Glossary or DNT rule."""

    def __init__(
        self,
        *,
        mode: str = "glossary",
        initial_source: str = "",
        initial_target: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        is_glossary = mode == "glossary"
        self.setWindowTitle(self.tr("添加到术语表") if is_glossary else self.tr("添加到禁翻表"))
        self.title_label = StrongBodyLabel(
            self.tr("快速添加到当前项目术语表") if is_glossary else self.tr("快速添加到当前项目禁翻表"),
            self,
        )
        form = QFormLayout()
        form.setSpacing(10)

        self.source_edit = LineEdit(self)
        self.source_edit.setMinimumWidth(380)
        self.source_edit.setText(initial_source.strip())
        self.source_edit.setPlaceholderText(
            self.tr("例如：佐々木 / Alice / Black Rose") if is_glossary else self.tr("例如：Project SEKAI / U.S.A.")
        )
        form.addRow(self.tr("原文 / 规则") if not is_glossary else self.tr("原文"), self.source_edit)

        self.target_edit = LineEdit(self)
        self.target_edit.setMinimumWidth(380)
        self.target_edit.setText(initial_target.strip())
        if is_glossary:
            self.target_edit.setPlaceholderText(self.tr("例如：佐佐木 / 爱丽丝"))
            form.addRow(self.tr("译文"), self.target_edit)
        else:
            self.target_edit.hide()

        self.note_edit = LineEdit(self)
        self.note_edit.setPlaceholderText(self.tr("备注说明（可选）"))
        form.addRow(self.tr("备注"), self.note_edit)

        self.mode_combo = ComboBox(self)
        self.mode_combo.addItems(["普通文本", "正则"])
        form.addRow(self.tr("匹配方式"), self.mode_combo)

        self.case_check = CheckBox(self.tr("区分大小写"), self)
        self.case_check.setChecked(True)
        if not is_glossary:
            form.addRow("", self.case_check)
        else:
            self.case_check.hide()

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addLayout(form)
        self.yesButton.setText(self.tr("保存"))
        self.cancelButton.setText(self.tr("取消"))

    def validate(self) -> bool:
        raw = self.source_edit.text()
        src = raw.strip() if self._mode == "glossary" else raw
        mode = _match_mode_from_label(self.mode_combo.currentText())
        ok, err = validate_match_pattern(src, mode, case_sensitive=self.case_check.isChecked())
        if not ok:
            InfoBar.warning(self.tr("规则无效"), err, duration=4000, parent=self)
            return False
        if self._mode == "glossary" and not self.target_edit.text().strip():
            InfoBar.warning(self.tr("译文不能为空"), self.tr("请填写期望的固定译文"), duration=4000, parent=self)
            return False
        return True

    def build_glossary_entry(self) -> GlossaryEntry:
        note = self.note_edit.text().strip()
        return GlossaryEntry(
            source=self.source_edit.text().strip(),
            target=self.target_edit.text().strip(),
            note=note,
            category=note,
            match_mode=_match_mode_from_label(self.mode_combo.currentText()),
            status="user_verified",
            enabled=True,
        )

    def build_dnt_entry(self) -> DoNotTranslateEntry:
        return DoNotTranslateEntry(
            pattern=self.source_edit.text(),
            note=self.note_edit.text().strip(),
            match_mode=_match_mode_from_label(self.mode_combo.currentText()),
            case_sensitive=self.case_check.isChecked(),
            enabled=True,
        )


class ProjectImportPickerDialog(MessageBoxBase):
    """Pick another saved project to copy its glossary and DNT rules into the current project."""

    def __init__(self, projects: Sequence[Dict[str, Any]], *, exclude_project_id: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("从其他项目导入术语与禁翻表"))
        self._projects = [p for p in projects if p.get("project_id") != exclude_project_id]

        self.title_label = StrongBodyLabel(self.tr("选择来源项目（仅复制副本，不建立跨项目关联）"), self)
        self.table = TableWidget(self)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels([
            self.tr("项目名称"),
            self.tr("术语数"),
            self.tr("禁翻数"),
            self.tr("更新时间"),
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumSize(580, 260)
        self.table.setRowCount(len(self._projects))
        for row, info in enumerate(self._projects):
            self.table.setItem(row, 0, QTableWidgetItem(str(info.get("project_label") or "")))
            self.table.setItem(row, 1, QTableWidgetItem(str(info.get("glossary_count", 0))))
            self.table.setItem(row, 2, QTableWidgetItem(str(info.get("dnt_count", 0))))
            self.table.setItem(row, 3, QTableWidgetItem(str(info.get("updated_at") or "")))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        if self._projects:
            self.table.selectRow(0)

        self.merge_check = CheckBox(self.tr("合并到当前列表（取消勾选则覆盖当前列表）"), self)
        self.merge_check.setChecked(True)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.table)
        self.viewLayout.addWidget(self.merge_check)
        self.yesButton.setText(self.tr("导入"))
        self.cancelButton.setText(self.tr("取消"))
        self.yesButton.setEnabled(bool(self._projects))

    def selected_path(self) -> Optional[str]:
        row = self.table.currentRow()
        if 0 <= row < len(self._projects):
            return str(self._projects[row]["path"])
        return None

    def should_merge(self) -> bool:
        return self.merge_check.isChecked()


class AffectedRowsRetranslateDialog(MessageBoxBase):
    """List subtitle rows impacted by glossary/DNT edits and offer one-click retranslation."""

    def __init__(self, impacts: Sequence[AffectedRowImpact], parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("检测到受影响的字幕"))
        self._impacts = list(impacts)
        self._checks: List[CheckBox] = []

        retranslatable = sum(1 for x in self._impacts if x.default_selected)
        protected = sum(1 for x in self._impacts if x.is_frozen or x.is_user_edited)
        self.title_label = StrongBodyLabel(
            self.tr(
                f"共命中 {len(self._impacts)} 条字幕（默认勾选 {retranslatable} 条可重译，"
                f"{protected} 条已冻结或人工编辑已自动保护）"
            ),
            self,
        )
        self.hint_label = CaptionLabel(
            self.tr("已冻结定稿行不可自动覆盖；人工编辑过的行默认不勾选以防覆盖您的修改。"),
            self,
        )

        self.table = TableWidget(self)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels([
            self.tr("重译"),
            self.tr("行号"),
            self.tr("原文"),
            self.tr("当前译文"),
            self.tr("变更与保护状态"),
        ])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumSize(700, 300)
        self.table.setRowCount(len(self._impacts))

        for row, item in enumerate(self._impacts):
            cb = CheckBox(self.table)
            cb.setChecked(item.default_selected)
            if item.is_frozen:
                cb.setEnabled(False)
                cb.setToolTip(self.tr("该行已冻结定稿，受严格保护"))
            elif item.is_user_edited:
                cb.setToolTip(self.tr("该行曾被人工编辑，默认跳过保护，如需重译请手动勾选"))
            cb.stateChanged.connect(self._update_button_text)
            self._checks.append(cb)

            cell_wrap = QWidget(self.table)
            wrap_lay = QHBoxLayout(cell_wrap)
            wrap_lay.setContentsMargins(8, 0, 0, 0)
            wrap_lay.addWidget(cb)
            wrap_lay.setAlignment(Qt.AlignCenter)
            self.table.setCellWidget(row, 0, cell_wrap)

            self.table.setItem(row, 1, QTableWidgetItem(f"#{item.row_index + 1}"))
            self.table.setItem(row, 2, QTableWidgetItem(item.source_text[:60]))
            self.table.setItem(row, 3, QTableWidgetItem(item.current_translation[:60] or "（未翻译）"))
            detail = "；".join(item.changed_terms)
            if item.protect_reason:
                detail = f"[{item.protect_reason}] {detail}"
            detail_item = QTableWidgetItem(detail)
            if item.is_frozen or item.is_user_edited:
                detail_item.setForeground(QColor("#D97706"))
            self.table.setItem(row, 4, detail_item)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.table)
        self.cancelButton.setText(self.tr("暂不重译"))
        self._update_button_text()

    def _update_button_text(self):
        count = len(self.selected_row_indices())
        self.yesButton.setText(self.tr(f"一键重译选中行 ({count})"))
        self.yesButton.setEnabled(count > 0)

    def selected_row_indices(self) -> List[int]:
        return [
            self._impacts[i].row_index
            for i, cb in enumerate(self._checks)
            if cb.isEnabled() and cb.isChecked()
        ]


class _ScopeCombo(ComboBox):
    """Keep the full project name in the popup and shorten only the displayed text."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._display_name()

    def _display_name(self):
        label = self.currentText()
        self.setToolTip(label)
        QPushButton.setText(self, self.fontMetrics().elidedText(label, Qt.ElideMiddle, max(0, self.width() - 44)))


class GlossaryWorkbenchWidget(QWidget):
    """Full-featured Glossary, Do-Not-Translate, Hit Stats, and Background/Style editor widget."""

    context_saved = pyqtSignal(object)          # ProjectTranslationContext
    locate_row_requested = pyqtSignal(int, str) # 0-based row_index, term_label
    retranslate_rows_requested = pyqtSignal(list)

    def __init__(
        self,
        workspace: Optional[SubtitleWorkspace] = None,
        *,
        subtitle_path: Optional[str] = None,
        video_path: Optional[str] = None,
        show_save_button: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.workspace = workspace
        self._explicit_subtitle_path = subtitle_path
        self._explicit_video_path = video_path
        self._show_save_button = show_save_button

        self._ctx: Optional[ProjectTranslationContext] = None
        self._ctx_path: Optional[Path] = None
        self._loaded_revision: Optional[int] = None
        self._before_save_snapshot: Optional[ProjectTranslationContext] = None
        self._using_global_scope: bool = False
        self._global_selected = False
        self._extract_origin = None
        self._stats_pending = False
        self._compact = True
        self._current_language: str = "简体中文"
        self._glossary_entries: List[GlossaryEntry] = []
        self._dnt_entries: List[DoNotTranslateEntry] = []
        self._stats_by_index: Dict[int, GlossaryTermStats] = {}
        self._jump_cursor_by_term: Dict[int, int] = {}
        self._extract_thread: Optional[AutoGlossaryExtractThread] = None
        self._loading_ui = False
        self._emitting_self_update = False

        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(220)
        self._stats_timer.timeout.connect(self.refresh_stats_only)

        self._init_ui()
        self._bind_workspace()
        _connect_theme_listener(self, self._schedule_workspace_stats)
        self.reload_context()

    # ------------------------------------------------------------------ UI Setup

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # 1. Top Scope & Language Bar Card
        scope_card = CardWidget(self)
        scope_lay = QHBoxLayout(scope_card)
        scope_lay.setContentsMargins(14, 10, 14, 10)
        scope_lay.setSpacing(10)

        self.scope_combo = _ScopeCombo(scope_card)
        self.scope_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.scope_combo.setMinimumWidth(140)
        self.scope_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)

        self.lang_label = CaptionLabel(self.tr("目标语言："), scope_card)
        self.lang_combo = ComboBox(scope_card)
        self.lang_combo.setFixedWidth(128)
        self.lang_combo.setToolTip(self.tr("编辑的目标语言"))
        self.lang_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self._populate_language_combo()
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)

        self.transfer_btn = TransparentDropDownPushButton(self.tr("导入导出"), scope_card)
        self.transfer_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        menu = RoundMenu(parent=self.transfer_btn)
        for icon, title, handler in (
            (FIF.LIBRARY, self.tr("从项目导入"), self._import_from_other_project),
            (FIF.DOWNLOAD, self.tr("导入 JSON"), self._import_json_file),
            (FIF.SHARE, self.tr("导出 JSON"), self._export_json_file),
        ):
            action = Action(icon, title, menu)
            action.triggered.connect(handler)
            menu.addAction(action)
        self.transfer_btn.setMenu(menu)

        self.save_btn = PrimaryPushButton(FIF.SAVE, self.tr("保存设置"), scope_card)
        self.save_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.save_btn.clicked.connect(self.save_changes)
        self.save_btn.setVisible(self._show_save_button)

        scope_lay.addWidget(self.scope_combo, 1)
        scope_lay.addWidget(self.lang_label)
        scope_lay.addWidget(self.lang_combo)
        scope_lay.addWidget(self.transfer_btn)
        scope_lay.addWidget(self.save_btn)
        root.addWidget(scope_card)

        # 2. Sub-Tabs (Glossary | Do-Not-Translate | Background & Style)
        tab_bar_row = QHBoxLayout()
        self.pivot = SegmentedWidget(self)
        self.pivot.setFixedHeight(34)
        self.pivot.addItem("glossary", self.tr("术语表"))
        self.pivot.addItem("dnt", self.tr("禁翻表"))
        self.pivot.addItem("context", self.tr("背景与风格"))
        self.pivot.setCurrentItem("glossary")
        self.pivot.currentItemChanged.connect(self._on_tab_changed)
        tab_bar_row.addWidget(self.pivot)
        tab_bar_row.addStretch(1)
        self.summary_caption = CaptionLabel("", self)
        self.summary_caption.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        tab_bar_row.addWidget(self.summary_caption)
        root.addLayout(tab_bar_row)

        self.stack = QStackedWidget(self)
        self.glossary_page = self._build_glossary_page()
        self.dnt_page = self._build_dnt_page()
        self.context_page = self._build_context_page()
        self.stack.addWidget(self.glossary_page)
        self.stack.addWidget(self.dnt_page)
        self.stack.addWidget(self.context_page)
        root.addWidget(self.stack, 1)

        apply_page_font(self)

    @staticmethod
    def _empty_label(table):
        label = CaptionLabel("", table.viewport())
        label.setAlignment(Qt.AlignCenter)
        label.setAttribute(Qt.WA_TransparentForMouseEvents)
        label.setWordWrap(True)
        layout = QVBoxLayout(table.viewport())
        layout.addWidget(label)
        return label

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 840
        self.lang_label.setVisible(self.width() >= 680)
        if compact != self._compact:
            self._compact = compact
            self._update_summary_caption()
            self._render_glossary_table()

    def _populate_language_combo(self, extra_languages: Sequence[str] = ()):
        blocker = QSignalBlocker(self.lang_combo)
        current = self.lang_combo.currentText()
        langs: List[str] = [e.value for e in TargetLanguageEnum]
        for extra in extra_languages:
            clean = normalize_glossary_language(extra)
            if clean and clean not in langs:
                langs.insert(0, clean)
        self.lang_combo.clear()
        self.lang_combo.addItems(langs)
        if current and current in langs:
            self.lang_combo.setCurrentText(current)
        del blocker

    def _build_glossary_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # Toolbar row 1: Toggles & Extraction
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.glossary_enable_check = CheckBox(self.tr("启用术语表"), page)
        self.glossary_enable_check.setChecked(True)
        self.glossary_enable_check.stateChanged.connect(self._on_glossary_toggle_changed)

        self.auto_glossary_check = CheckBox(self.tr("翻译前自动添加"), page)
        self.auto_glossary_check.setChecked(True)

        self.edit_extract_prompt_btn = TransparentPushButton(FIF.EDIT, self.tr("提取提示词"), page)
        self.edit_extract_prompt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.edit_extract_prompt_btn.clicked.connect(self._open_extraction_prompt_dialog)

        self.extract_now_btn = PushButton(FIF.SYNC, self.tr("立即提取"), page)
        self.extract_now_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.extract_now_btn.clicked.connect(self.extract_terms_now)

        self.paste_glossary_btn = TransparentPushButton(FIF.PASTE, self.tr("批量粘贴"), page)
        self.paste_glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.paste_glossary_btn.clicked.connect(self._batch_paste_glossary)

        self.add_glossary_btn = PrimaryPushButton(FIF.ADD, self.tr("添加术语"), page)
        self.add_glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.add_glossary_btn.clicked.connect(self._add_empty_glossary_row)

        ctrl.addWidget(self.glossary_enable_check)
        ctrl.addWidget(self.auto_glossary_check)
        ctrl.addStretch(1)
        ctrl.addWidget(self.edit_extract_prompt_btn)
        ctrl.addWidget(self.extract_now_btn)
        lay.addLayout(ctrl)

        # Toolbar row 2: Search + Rejected management
        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)
        self.glossary_search = SearchLineEdit(page)
        self.glossary_search.setPlaceholderText(self.tr("搜索术语或备注"))
        self.glossary_search.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.glossary_search.textChanged.connect(self._render_glossary_table)

        self.show_rejected_check = CheckBox(self.tr("显示已忽略"), page)
        self.show_rejected_check.stateChanged.connect(self._render_glossary_table)

        self.clear_rejected_btn = TransparentToolButton(FIF.DELETE, page)
        self.clear_rejected_btn.setToolTip(self.tr("清空忽略记录，允许下次提取时重新添加"))
        self.clear_rejected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.clear_rejected_btn.clicked.connect(self._clear_rejected_entries)

        filter_row.addWidget(self.glossary_search, 1)
        filter_row.addWidget(self.show_rejected_check)
        filter_row.addWidget(self.clear_rejected_btn)
        filter_row.addWidget(self.paste_glossary_btn)
        filter_row.addWidget(self.add_glossary_btn)
        lay.addLayout(filter_row)

        # Glossary Table
        self.glossary_table = TableWidget(page)
        self.glossary_table.setColumnCount(8)
        self.glossary_table.setHorizontalHeaderLabels([
            self.tr("启用"),
            self.tr("原文"),
            self.tr("译文"),
            self.tr("备注"),
            self.tr("匹配方式"),
            self.tr("来源"),
            self.tr("命中 / 未遵守"),
            self.tr("操作"),
        ])
        self.glossary_table.verticalHeader().setVisible(False)
        self.glossary_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.glossary_table.setAlternatingRowColors(True)
        self.glossary_table.itemChanged.connect(self._on_glossary_item_edited)
        gh = self.glossary_table.horizontalHeader()
        gh.setMinimumSectionSize(42)
        gh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.glossary_table.setColumnWidth(0, 50)
        self.glossary_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        gh.setSectionResizeMode(1, QHeaderView.Stretch)
        gh.setSectionResizeMode(2, QHeaderView.Stretch)
        gh.setSectionResizeMode(3, QHeaderView.Stretch)
        for col in range(4, 8):
            gh.setSectionResizeMode(col, QHeaderView.Fixed)
        self._glossary_empty = self._empty_label(self.glossary_table)
        lay.addWidget(self.glossary_table, 1)

        # Regex validation & live match test bar
        test_card = CardWidget(page)
        test_lay = QVBoxLayout(test_card)
        test_lay.setContentsMargins(12, 8, 12, 8)
        test_lay.setSpacing(6)
        self.glossary_validation_label = CaptionLabel("", test_card)
        self.glossary_validation_label.setStyleSheet("color: #DC2626;")
        self.glossary_validation_label.setVisible(False)
        self.glossary_validation_label.setWordWrap(True)
        test_row = QHBoxLayout()
        test_row.addWidget(CaptionLabel(self.tr("命中测试："), test_card))
        self.glossary_test_input = LineEdit(test_card)
        self.glossary_test_input.setPlaceholderText(self.tr("输入一句字幕检查命中情况"))
        self.glossary_test_input.setFixedHeight(28)
        self.glossary_test_input.textChanged.connect(self._update_glossary_test_preview)
        self.glossary_test_result = CaptionLabel(self.tr("输入文本查看实时命中结果"), test_card)
        test_row.addWidget(self.glossary_test_input, 1)
        self.glossary_test_result.setWordWrap(True)
        test_lay.addWidget(self.glossary_validation_label)
        test_lay.addLayout(test_row)
        test_lay.addWidget(self.glossary_test_result)
        lay.addWidget(test_card)
        return page

    def _build_dnt_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.dnt_enable_check = CheckBox(
            self.tr("启用禁翻表"),
            page,
        )
        self.dnt_enable_check.setChecked(True)
        self.dnt_enable_check.stateChanged.connect(self._update_dnt_preview)
        self.dnt_enable_check.stateChanged.connect(lambda: self._stats_timer.start())

        self.paste_dnt_btn = TransparentPushButton(FIF.PASTE, self.tr("批量粘贴"), page)
        self.paste_dnt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.paste_dnt_btn.clicked.connect(self._batch_paste_dnt)

        self.add_dnt_btn = PrimaryPushButton(FIF.ADD, self.tr("添加禁翻项"), page)
        self.add_dnt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.add_dnt_btn.clicked.connect(self._add_empty_dnt_row)

        ctrl.addWidget(self.dnt_enable_check)
        ctrl.addStretch(1)
        ctrl.addWidget(self.paste_dnt_btn)
        ctrl.addWidget(self.add_dnt_btn)
        lay.addLayout(ctrl)

        self.dnt_table = TableWidget(page)
        self.dnt_table.setColumnCount(6)
        self.dnt_table.setHorizontalHeaderLabels([
            self.tr("启用"),
            self.tr("内容 / 规则"),
            self.tr("备注"),
            self.tr("匹配方式"),
            self.tr("区分大小写"),
            self.tr("操作"),
        ])
        self.dnt_table.verticalHeader().setVisible(False)
        self.dnt_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.dnt_table.setAlternatingRowColors(True)
        self.dnt_table.itemChanged.connect(self._on_dnt_item_edited)
        dh = self.dnt_table.horizontalHeader()
        dh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        dh.setSectionResizeMode(1, QHeaderView.Stretch)
        dh.setSectionResizeMode(2, QHeaderView.Stretch)
        dh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        dh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        dh.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.dnt_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._dnt_empty = self._empty_label(self.dnt_table)
        self._dnt_empty.setText(self.tr("暂无禁翻项\n添加需要原样保留的品牌名、标签或缩写"))
        lay.addWidget(self.dnt_table, 1)

        # Live DNT Preview Card
        preview_card = CardWidget(page)
        p_lay = QVBoxLayout(preview_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(6)
        self.dnt_validation_label = CaptionLabel("", preview_card)
        self.dnt_validation_label.setStyleSheet("color: #DC2626;")
        self.dnt_validation_label.setVisible(False)
        self.dnt_validation_label.setWordWrap(True)

        in_row = QHBoxLayout()
        in_row.addWidget(CaptionLabel(self.tr("实时保护预览："), preview_card))
        self.dnt_preview_input = LineEdit(preview_card)
        self.dnt_preview_input.setPlaceholderText(
            self.tr("示例：こちらはProject SEKAIです。来自U.S.A.")
        )
        self.dnt_preview_input.setFixedHeight(28)
        self.dnt_preview_input.textChanged.connect(self._update_dnt_preview)
        in_row.addWidget(self.dnt_preview_input, 1)

        self.dnt_preview_output = CaptionLabel(
            self.tr("提示：禁翻表优先级高于术语表；使用正则表达式时建议先在此测试，避免规则过宽锁住整句。"),
            preview_card,
        )
        self.dnt_preview_output.setWordWrap(True)

        p_lay.addWidget(self.dnt_validation_label)
        p_lay.addLayout(in_row)
        p_lay.addWidget(self.dnt_preview_output)
        lay.addWidget(preview_card)
        return page

    def _build_context_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        bg_header = QHBoxLayout()
        bg_header.addWidget(StrongBodyLabel(self.tr("作品背景与人物关系"), page))
        bg_header.addStretch(1)
        self.clear_context_btn = TransparentPushButton(FIF.DELETE, self.tr("清空背景与风格"), page)
        self.clear_context_btn.clicked.connect(self._clear_background_and_style)
        bg_header.addWidget(self.clear_context_btn)

        self.background_edit = TextEdit(page)
        self.background_edit.setPlaceholderText(
            self.tr("例如：日本漫改剧情片，男主被称作“宅男（オタク）”，女主叫“黑田（黒田）”。也可填写「角色役 = 声优」。")
        )
        self.background_edit.setMinimumHeight(130)

        style_label = StrongBodyLabel(self.tr("翻译风格与特殊要求"), page)
        self.style_edit = TextEdit(page)
        self.style_edit.setPlaceholderText(
            self.tr("示例：保持自然口语，保留问答方向与语气，不添加译注。")
        )
        self.style_edit.setMinimumHeight(110)

        lay.addLayout(bg_header)
        lay.addWidget(self.background_edit, 1)
        lay.addWidget(style_label)
        lay.addWidget(self.style_edit, 1)
        return page

    # ------------------------------------------------------------------ Workspace Binding & Reload

    def _bind_workspace(self):
        if self.workspace is None:
            return
        self.workspace.project_loaded.connect(lambda _p: self.reload_context())
        self.workspace.project_context_loaded.connect(lambda _c: self.reload_context())
        self.workspace.project_context_updated.connect(self._on_external_context_updated)
        if self.workspace.model is not None:
            self.workspace.model.dataChanged.connect(self._schedule_workspace_stats)
            self.workspace.model.layoutChanged.connect(self._schedule_workspace_stats)
            self.workspace.model.modelReset.connect(self._schedule_workspace_stats)

    def _schedule_workspace_stats(self, *_):
        if self.isVisible():
            self._stats_timer.start()
        else:
            self._stats_pending = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._stats_pending:
            self.refresh_stats_only()

    def _on_external_context_updated(self, _ctx=None):
        if self._emitting_self_update:
            return
        if (self._ctx is not None and isinstance(_ctx, ProjectTranslationContext) and not self._using_global_scope
                and _ctx.project_id == self._ctx.project_id and _ctx.last_write_kind == "auto_glossary"):
            # Don't replace in-progress edits (including background/style) on a worker
            # notification. Keep the loaded revision so save() can detect intervening manual writes.
            if _ctx.last_manual_revision <= self._loaded_revision:
                temp = deepcopy(self._ctx)
                temp.do_not_translate = deepcopy(self._dnt_entries)
                temp.do_not_translate_enabled = self.dnt_enable_check.isChecked()
                temp.set_glossary_for_language(self._current_language, self._glossary_entries)
                added = temp.merge_auto_glossary(self._current_language, [
                    (entry.source, entry.target, entry.effective_note())
                    for entry in _ctx.glossary_for_language(self._current_language)
                    if entry.normalized_status() == "model_suggested" and entry.enabled
                ])
                if added:
                    self._glossary_entries = temp.glossary_for_language(self._current_language)
                    self.refresh_stats_only()
            return
        self.reload_context()

    def _active_paths(self) -> Tuple[Optional[str], Optional[str]]:
        if self._explicit_subtitle_path or self._explicit_video_path:
            return self._explicit_subtitle_path, self._explicit_video_path
        if self.workspace is not None:
            sub = self.workspace.subtitle_path
            vid = self.workspace.audition_media_path or getattr(self.workspace.task, "video_path", None)
            return sub, vid
        return None, None

    def _default_target_language(self) -> str:
        if self.workspace is not None:
            ws_lang = normalize_glossary_language(self.workspace.effective_target_language())
            if ws_lang:
                return ws_lang
        return normalize_glossary_language(cfg.target_language.value) or "简体中文"

    def reload_context(self):
        """Reload current project (or global default) context and refresh all UI tables & stats."""
        self._loading_ui = True
        try:
            sub_path, vid_path = self._active_paths()
            has_project = bool(sub_path or vid_path)
            # No file at startup is not an explicit request to edit global defaults.
            self._using_global_scope = not has_project or self._global_selected

            blocker = QSignalBlocker(self.scope_combo)
            self.scope_combo.clear()
            if has_project:
                ctx, ctx_path = ProjectTranslationContext.load(sub_path, vid_path)
                self.scope_combo.addItem(f"当前项目：{ctx.project_label}", userData="project")
                self.scope_combo.addItem("全局默认模板", userData="global")
                if self._using_global_scope:
                    self.scope_combo.setCurrentIndex(1)
                    self._ctx = load_default_context()
                    self._ctx_path = None
                else:
                    self.scope_combo.setCurrentIndex(0)
                    self._ctx = ctx
                    self._ctx_path = ctx_path
            else:
                self._using_global_scope = True
                self.scope_combo.addItem("全局默认模板", userData="global")
                self.scope_combo.setCurrentIndex(0)
                self._ctx = load_default_context()
                self._ctx_path = None
            del blocker
            self.scope_combo._display_name()

            self._loaded_revision = self._ctx.context_revision if self._ctx is not None else 0
            self._before_save_snapshot = deepcopy(self._ctx)

            extra_langs = list((self._ctx.glossary_by_language or {}).keys()) if self._ctx else []
            preferred_lang = self._default_target_language()
            self._populate_language_combo([preferred_lang, *extra_langs])
            self._current_language = preferred_lang
            l_blocker = QSignalBlocker(self.lang_combo)
            if self.lang_combo.findText(self._current_language) >= 0:
                self.lang_combo.setCurrentText(self._current_language)
            del l_blocker

            self._load_ctx_into_widgets()
            self.stack.setEnabled(True)
            self.save_btn.setEnabled(True)
        except Exception as exc:
            # A failed load must never leave the previous project's file writable under a new label.
            self._ctx = self._ctx_path = None
            self.stack.setEnabled(False)
            self.save_btn.setEnabled(False)
            logger.warning("加载术语表上下文失败：%s", exc)
            InfoBar.error(self.tr("术语表加载失败"), str(exc), duration=6000, parent=self)
        finally:
            self._loading_ui = False

    def _load_ctx_into_widgets(self):
        ctx = self._ctx
        if ctx is None:
            return
        self._loading_ui = True
        try:
            self.extract_now_btn.setEnabled(not self._using_global_scope and not (
                self._extract_thread and self._extract_thread.isRunning()
            ))
            self.extract_now_btn.setToolTip(
                self.tr("加载字幕并选择当前项目后可提取") if self._using_global_scope
                else self.tr("从当前字幕提取术语，核对后保存")
            )
            self.glossary_enable_check.setChecked(bool(ctx.glossary_enabled))
            self.auto_glossary_check.setChecked(bool(ctx.auto_glossary_enabled))
            self.auto_glossary_check.setEnabled(bool(ctx.glossary_enabled))
            self.dnt_enable_check.setChecked(bool(ctx.do_not_translate_enabled))
            self.background_edit.setPlainText(ctx.background or "")
            self.style_edit.setPlainText(ctx.style_notes or "")

            self._glossary_entries = deepcopy(ctx.glossary_for_language(self._current_language))
            self._dnt_entries = deepcopy(ctx.do_not_translate)
            self._jump_cursor_by_term.clear()
        finally:
            self._loading_ui = False

        self.refresh_stats_only()
        self._render_dnt_table()
        self._update_dnt_preview()
        self._update_glossary_test_preview()
        self._update_summary_caption()

    def _matches_workspace_language(self):
        return self._current_language == self._default_target_language()

    def _workspace_rows(self) -> List[Dict[str, Any]]:
        if self._using_global_scope or self.workspace is None or self.workspace.model is None:
            return []
        return list((self.workspace.model._data or {}).values())

    def refresh_stats_only(self):
        if self.glossary_table.state() == QAbstractItemView.EditingState:
            self._stats_timer.start()
            return
        self._stats_pending = False
        rows = self._workspace_rows() if self._matches_workspace_language() and self.glossary_enable_check.isChecked() else []
        dnt_active = self._dnt_entries if self.dnt_enable_check.isChecked() else ()
        stats = compute_glossary_stats(rows, self._glossary_entries, dnt_rules=dnt_active)
        self._stats_by_index = {st.index: st for st in stats}
        self._render_glossary_table()
        self._update_summary_caption()

    def _update_summary_caption(self):
        active_g = sum(
            1 for e in self._glossary_entries if e.enabled and e.normalized_status() != "rejected"
        )
        verified_g = sum(
            1 for e in self._glossary_entries if e.enabled and e.normalized_status() == "user_verified"
        )
        auto_g = sum(
            1 for e in self._glossary_entries if e.enabled and e.normalized_status() == "model_suggested"
        )
        active_d = sum(1 for e in self._dnt_entries if e.enabled) if self.dnt_enable_check.isChecked() else 0
        unfollowed_total = sum(
            st.unfollowed_count
            for idx, st in self._stats_by_index.items()
            if idx < len(self._glossary_entries)
            and self._glossary_entries[idx].normalized_status() == "user_verified"
            and self._glossary_entries[idx].enabled
        )
        suffix = f" · 未遵守 {unfollowed_total} 处" if unfollowed_total else ""
        detail = f"术语 {active_g}（人工 {verified_g} / 自动 {auto_g}） · 禁翻 {active_d}{suffix}"
        brief = f"术语 {active_g} · 禁翻 {active_d}{suffix}"
        if not self.glossary_enable_check.isChecked():
            brief = detail = f"术语表已停用 · 禁翻 {active_d}"
        if not self._using_global_scope and not self._matches_workspace_language():
            brief = detail = f"当前译文为{self._default_target_language()}，仅编辑术语"
        self.summary_caption.setText(brief if self._compact else detail)
        self.summary_caption.setToolTip(detail)
        self.clear_rejected_btn.setVisible(any(e.normalized_status() == "rejected" for e in self._glossary_entries))

    # ------------------------------------------------------------------ Scope & Language Switching

    def _on_scope_changed(self, _index: int):
        if self._loading_ui:
            return
        data = self.scope_combo.currentData()
        self._global_selected = data == "global"
        self.reload_context()

    def _on_language_changed(self, _index: int):
        if self._loading_ui or self._ctx is None:
            return
        # Save in-memory edits for previous language bucket before switching
        self._ctx.set_glossary_for_language(
            self._current_language, deepcopy([e for e in self._glossary_entries if e.source.strip()]),
            claim_legacy_untagged=False,
        )
        self._current_language = normalize_glossary_language(self.lang_combo.currentText()) or "简体中文"
        self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
        self._jump_cursor_by_term.clear()
        self.glossary_search.clear()
        self.refresh_stats_only()
        self._update_glossary_test_preview()

    def _on_tab_changed(self, route_key: str):
        mapping = {"glossary": 0, "dnt": 1, "context": 2}
        self.stack.setCurrentIndex(mapping.get(route_key, 0))

    def _on_glossary_toggle_changed(self):
        enabled = self.glossary_enable_check.isChecked()
        self.auto_glossary_check.setEnabled(enabled)
        self._update_glossary_test_preview()
        self._update_summary_caption()
        if not self._loading_ui:
            self._stats_timer.start()

    # ------------------------------------------------------------------ Glossary Table Rendering & Actions

    def _render_glossary_table(self):
        self._loading_ui = True
        try:
            query = self.glossary_search.text().strip().lower()
            show_rejected = self.show_rejected_check.isChecked()
            visible_indices: List[int] = []
            for idx, entry in enumerate(self._glossary_entries):
                status = entry.normalized_status()
                if status == "rejected" and not show_rejected:
                    continue
                if query:
                    hay = f"{entry.source} {entry.target} {entry.effective_note()}".lower()
                    if query not in hay:
                        continue
                visible_indices.append(idx)

            table = self.glossary_table
            self._glossary_empty.setVisible(not visible_indices)
            self._glossary_empty.setText(
                self.tr("没有符合搜索条件的术语") if query
                else self.tr("暂无术语\n点击「添加术语」录入，或批量粘贴已有词表")
            )
            for col, width in enumerate((82, 58, 105, 50) if self._compact else (108, 86, 163, 192), 4):
                table.setColumnWidth(col, width)
            table.horizontalHeaderItem(4).setText(self.tr("匹配") if self._compact else self.tr("匹配方式"))
            table.horizontalHeaderItem(6).setText(self.tr("命中 / 未遵守"))
            self.glossary_table.setRowCount(len(visible_indices))
            for visual_row, real_idx in enumerate(visible_indices):
                entry = self._glossary_entries[real_idx]
                status = entry.normalized_status()

                # Col 0: Enabled
                cb = CheckBox(self.glossary_table)
                cb.setChecked(bool(entry.enabled) and status != "rejected")
                cb.setEnabled(status != "rejected")
                cb.stateChanged.connect(
                    lambda state, i=real_idx: self._set_glossary_enabled(i, state == Qt.Checked)
                )
                cb_wrap = QWidget(self.glossary_table)
                cb_lay = QHBoxLayout(cb_wrap)
                cb_lay.setContentsMargins(6, 0, 0, 0)
                cb_lay.setAlignment(Qt.AlignCenter)
                cb_lay.addWidget(cb)
                self.glossary_table.setCellWidget(visual_row, 0, cb_wrap)

                # Col 1-3: Source, Target, Note
                src_item = QTableWidgetItem(entry.source)
                src_item.setData(Qt.UserRole, real_idx)
                tgt_item = QTableWidgetItem(entry.target)
                tgt_item.setData(Qt.UserRole, real_idx)
                note_item = QTableWidgetItem(entry.effective_note())
                note_item.setData(Qt.UserRole, real_idx)
                if status == "rejected":
                    for it in (src_item, tgt_item, note_item):
                        it.setForeground(QColor("#9CA3AF"))
                self.glossary_table.setItem(visual_row, 1, src_item)
                self.glossary_table.setItem(visual_row, 2, tgt_item)
                self.glossary_table.setItem(visual_row, 3, note_item)

                # Col 4: Match mode
                mode_combo = ComboBox(self.glossary_table)
                mode_combo.addItems(["普通" if self._compact else "普通文本", "正则"])
                mode_combo.setCurrentIndex(int(entry.normalized_match_mode() == "regex"))
                mode_combo.setFixedHeight(26)
                mode_combo.currentTextChanged.connect(
                    lambda txt, i=real_idx: self._set_glossary_match_mode(i, txt)
                )
                self.glossary_table.setCellWidget(visual_row, 4, mode_combo)

                # Render a centred label instead of the table delegate's padded and elided text.
                label, tone = {
                    "user_verified": ("人工确认", "success"),
                    "model_suggested": ("自动添加", "info"),
                    "rejected": ("已忽略", "muted"),
                }[status]
                badge = CaptionLabel(label if not self._compact or status == "rejected" else label[:2], table)
                badge.setAlignment(Qt.AlignCenter)
                badge.setToolTip(label)
                badge.setStyleSheet(f"color: {DesignTokens.semantic(tone)['text'].name()}; background: transparent;")
                table.setCellWidget(visual_row, 5, badge)

                # Col 6: Hit / Unfollowed clickable widget
                stat = self._stats_by_index.get(real_idx)
                hit_cnt = stat.hit_count if stat else 0
                miss_cnt = stat.unfollowed_count if stat else 0
                stat_wrap = QWidget(self.glossary_table)
                stat_lay = QHBoxLayout(stat_wrap)
                stat_lay.setContentsMargins(4, 2, 4, 2)
                stat_lay.setSpacing(4)
                hit_lbl = CaptionLabel(str(hit_cnt) if self._compact else f"命中 {hit_cnt}", stat_wrap)
                hit_lbl.setAlignment(Qt.AlignCenter)
                stat_lay.addWidget(hit_lbl)
                if miss_cnt > 0:
                    caption = f"/ {miss_cnt} ↗" if self._compact else f"未遵守 {miss_cnt} ↗"
                    jump_btn = TransparentPushButton(caption, stat_wrap)
                    jump_btn.setFixedHeight(24)
                    alert = DesignTokens.semantic("danger")
                    jump_btn.setStyleSheet(
                        "QPushButton { border: none; border-radius: 5px; padding: 0 4px; font-weight: 600;"
                        f" color: {alert['text'].name()}; background: {rgba_css(alert['bg'])}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(alert['bg_hover'])}; }}"
                    )
                    jump_btn.setToolTip(self.tr("点击直接定位到未遵守该术语的字幕行（重复点击依次跳转）"))
                    jump_btn.clicked.connect(lambda _=False, i=real_idx: self._jump_next_unfollowed(i))
                    stat_lay.addWidget(jump_btn)
                else:
                    ok_lbl = CaptionLabel("/ 0", stat_wrap)
                    ok_lbl.setAlignment(Qt.AlignCenter)
                    stat_lay.addWidget(ok_lbl)
                self.glossary_table.setCellWidget(visual_row, 6, stat_wrap)

                # Col 7: Actions
                if self._compact:
                    more = TransparentToolButton(FIF.MORE, self.glossary_table)
                    more.setToolTip(self.tr("术语操作"))
                    more.clicked.connect(lambda _, i=real_idx, btn=more: self._term_actions(i, btn))
                    self.glossary_table.setCellWidget(visual_row, 7, more)
                    self.glossary_table.setRowHeight(visual_row, 36)
                    continue
                act_wrap = QWidget(self.glossary_table)
                act_lay = QHBoxLayout(act_wrap)
                act_lay.setContentsMargins(4, 2, 4, 2)
                act_lay.setSpacing(4)
                if status == "model_suggested":
                    confirm_btn = TransparentPushButton(self.tr("确认"), act_wrap)
                    confirm_btn.setFixedHeight(24)
                    confirm_btn.setToolTip(self.tr("确认为人工术语（启用译后严格遵守告警）"))
                    confirm_btn.clicked.connect(lambda _=False, i=real_idx: self._confirm_glossary_entry(i))
                    act_lay.addWidget(confirm_btn)
                elif status == "rejected":
                    restore_btn = TransparentPushButton(self.tr("恢复"), act_wrap)
                    restore_btn.setFixedHeight(24)
                    restore_btn.clicked.connect(lambda _=False, i=real_idx: self._confirm_glossary_entry(i))
                    act_lay.addWidget(restore_btn)
                if status != "rejected":
                    move_btn = TransparentPushButton(self.tr("转禁翻"), act_wrap)
                    move_btn.setFixedHeight(24)
                    move_btn.setToolTip(self.tr("移入禁翻表（原文原样保留，不再自动加入术语表）"))
                    move_btn.clicked.connect(lambda _=False, i=real_idx: self._move_glossary_to_dnt(i))
                    act_lay.addWidget(move_btn)
                del_btn = TransparentPushButton(self.tr("删除"), act_wrap)
                del_btn.setFixedHeight(24)
                del_btn.clicked.connect(lambda _=False, i=real_idx: self._delete_glossary_entry(i))
                act_lay.addWidget(del_btn)
                self.glossary_table.setCellWidget(visual_row, 7, act_wrap)
                self.glossary_table.setRowHeight(visual_row, 34)
        finally:
            self._loading_ui = False
        self._validate_all_regexes()

    def _term_actions(self, idx, button):
        entry = self._glossary_entries[idx]
        status = entry.normalized_status()
        menu = RoundMenu(parent=self)
        menu.closedSignal.connect(menu.deleteLater)

        def add(title, handler):
            action = Action(title, menu)
            def invoke():
                if idx < len(self._glossary_entries) and self._glossary_entries[idx] is entry:
                    handler(idx)
            action.triggered.connect(invoke)
            menu.addAction(action)
        if status != "user_verified":
            add(self.tr("恢复") if status == "rejected" else self.tr("确认"), self._confirm_glossary_entry)
        if status != "rejected":
            add(self.tr("转禁翻"), self._move_glossary_to_dnt)
        add(self.tr("删除"), self._delete_glossary_entry)
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def _on_glossary_item_edited(self, item: QTableWidgetItem):
        if self._loading_ui or item is None:
            return
        real_idx = item.data(Qt.UserRole)
        if not isinstance(real_idx, int) or not (0 <= real_idx < len(self._glossary_entries)):
            return
        entry = self._glossary_entries[real_idx]
        col = item.column()
        val = item.text().strip()
        if col == 1:
            if entry.source != val:
                entry.aliases = ()
            entry.source = val
        elif col == 2:
            entry.target = val
        elif col == 3:
            entry.note = val
            entry.category = val
        # Any manual edit to an auto-suggested entry promotes it to user_verified
        if entry.normalized_status() == "model_suggested":
            entry.status = "user_verified"
        self._validate_all_regexes()
        self._update_glossary_test_preview()
        self._stats_timer.start()

    def _set_glossary_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].enabled = bool(enabled)
            self._update_glossary_test_preview()
            self._stats_timer.start()

    def _set_glossary_match_mode(self, idx: int, label: str):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].match_mode = _match_mode_from_label(label)
            self._validate_all_regexes()
            self._update_glossary_test_preview()
            self._stats_timer.start()

    def _confirm_glossary_entry(self, idx: int):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].status = "user_verified"
            self._glossary_entries[idx].enabled = True
            self.refresh_stats_only()

    def _move_glossary_to_dnt(self, idx: int):
        if not (0 <= idx < len(self._glossary_entries)):
            return
        entry = self._glossary_entries[idx]
        for pattern in entry.aliases or (entry.source.strip(),):
            if pattern and not any(d.pattern == pattern and d.match_mode == entry.match_mode for d in self._dnt_entries):
                self._dnt_entries.append(DoNotTranslateEntry(
                    pattern=pattern, note=entry.effective_note() or "从术语表移入",
                    match_mode=entry.normalized_match_mode(),
                ))
        entry.status = "rejected"
        entry.enabled = False
        self.refresh_stats_only()
        self._render_dnt_table()
        self._update_dnt_preview()

    def _delete_glossary_entry(self, idx: int):
        if not (0 <= idx < len(self._glossary_entries)):
            return
        entry = self._glossary_entries[idx]
        if entry.source.strip() and entry.normalized_status() != "rejected":
            # Confirmation changes status, not the user's intent when subsequently deleting it.
            entry.status = "rejected"
            entry.enabled = False
        else:
            self._glossary_entries.pop(idx)
        self.refresh_stats_only()
        self._update_glossary_test_preview()

    def _clear_rejected_entries(self):
        before = len(self._glossary_entries)
        self._glossary_entries = [
            e for e in self._glossary_entries if e.normalized_status() != "rejected"
        ]
        if len(self._glossary_entries) != before:
            self.refresh_stats_only()

    def _add_empty_glossary_row(self):
        self.glossary_search.clear()
        self._glossary_entries.append(
            GlossaryEntry(source="", target="", note="", status="user_verified", match_mode="literal", enabled=True)
        )
        self._render_glossary_table()
        last_row = self.glossary_table.rowCount() - 1
        if last_row >= 0:
            self.glossary_table.setCurrentCell(last_row, 1)
            item = self.glossary_table.item(last_row, 1)
            if item is not None:
                self.glossary_table.editItem(item)

    def _batch_paste_glossary(self):
        dlg = BatchPasteRulesDialog(mode="glossary", parent=self.window())
        if dlg.exec_():
            added = dlg.parsed_glossary()
            if not added:
                return
            existing = {(e.source, e.normalized_match_mode()) for e in self._glossary_entries if e.normalized_status() != "rejected"}
            # Remove matching rejected tombstones since user explicitly pasted them
            added_sources = {e.source for e in added}
            self._glossary_entries = [
                e for e in self._glossary_entries
                if not (e.normalized_status() == "rejected" and e.source in added_sources)
            ]
            count = 0
            for e in added:
                if (e.source, e.normalized_match_mode()) not in existing:
                    self._glossary_entries.append(e)
                    existing.add((e.source, e.normalized_match_mode()))
                    count += 1
            self.refresh_stats_only()
            self._update_glossary_test_preview()
            InfoBar.success(self.tr("批量添加完成"), self.tr(f"已添加 {count} 条术语（记得点击保存生效）"), duration=3000, parent=self)

    def _jump_next_unfollowed(self, real_idx: int):
        stat = self._stats_by_index.get(real_idx)
        if not stat or not stat.unfollowed_rows:
            return
        cursor = self._jump_cursor_by_term.get(real_idx, 0) % len(stat.unfollowed_rows)
        row_index = stat.unfollowed_rows[cursor]
        self._jump_cursor_by_term[real_idx] = (cursor + 1) % len(stat.unfollowed_rows)
        label = f"{stat.source} -> {stat.target}"
        self.locate_row_requested.emit(row_index, label)

    # ------------------------------------------------------------------ DNT Table Rendering & Actions

    def _render_dnt_table(self):
        self._loading_ui = True
        try:
            self._dnt_empty.setVisible(not self._dnt_entries)
            self.dnt_table.setRowCount(len(self._dnt_entries))
            for idx, entry in enumerate(self._dnt_entries):
                # Col 0: Enabled
                cb = CheckBox(self.dnt_table)
                cb.setChecked(bool(entry.enabled))
                cb.stateChanged.connect(lambda state, i=idx: self._set_dnt_enabled(i, state == Qt.Checked))
                cb_wrap = QWidget(self.dnt_table)
                cb_lay = QHBoxLayout(cb_wrap)
                cb_lay.setContentsMargins(6, 0, 0, 0)
                cb_lay.setAlignment(Qt.AlignCenter)
                cb_lay.addWidget(cb)
                self.dnt_table.setCellWidget(idx, 0, cb_wrap)

                # Col 1-2: Pattern, Note
                pat_item = QTableWidgetItem(entry.pattern)
                pat_item.setData(Qt.UserRole, idx)
                note_item = QTableWidgetItem(entry.note or "")
                note_item.setData(Qt.UserRole, idx)
                self.dnt_table.setItem(idx, 1, pat_item)
                self.dnt_table.setItem(idx, 2, note_item)

                # Col 3: Match Mode
                mode_combo = ComboBox(self.dnt_table)
                mode_combo.addItems(["普通文本", "正则"])
                mode_combo.setCurrentText(_match_mode_label(entry.normalized_match_mode()))
                mode_combo.setFixedHeight(26)
                mode_combo.currentTextChanged.connect(lambda txt, i=idx: self._set_dnt_mode(i, txt))
                self.dnt_table.setCellWidget(idx, 3, mode_combo)

                # Col 4: Case Sensitive
                cs_cb = CheckBox(self.dnt_table)
                cs_cb.setFixedWidth(22)
                cs_cb.setChecked(bool(entry.case_sensitive))
                cs_cb.stateChanged.connect(lambda state, i=idx: self._set_dnt_case(i, state == Qt.Checked))
                cs_wrap = QWidget(self.dnt_table)
                cs_lay = QHBoxLayout(cs_wrap)
                cs_lay.setContentsMargins(0, 0, 0, 0)
                cs_lay.setAlignment(Qt.AlignCenter)
                cs_lay.addWidget(cs_cb)
                self.dnt_table.setCellWidget(idx, 4, cs_wrap)

                # Col 5: Delete
                del_btn = TransparentPushButton(self.tr("删除"), self.dnt_table)
                del_btn.setFixedHeight(24)
                del_btn.clicked.connect(lambda _=False, i=idx: self._delete_dnt_entry(i))
                self.dnt_table.setCellWidget(idx, 5, del_btn)
                self.dnt_table.setRowHeight(idx, 34)
        finally:
            self._loading_ui = False
        self._validate_all_regexes()
        self._update_summary_caption()

    def _on_dnt_item_edited(self, item: QTableWidgetItem):
        if self._loading_ui or item is None:
            return
        idx = item.data(Qt.UserRole)
        if not isinstance(idx, int) or not (0 <= idx < len(self._dnt_entries)):
            return
        if item.column() == 1:
            self._dnt_entries[idx].pattern = item.text()
        elif item.column() == 2:
            self._dnt_entries[idx].note = item.text().strip()
        self._validate_all_regexes()
        self._update_dnt_preview()
        self._stats_timer.start()

    def _set_dnt_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].enabled = bool(enabled)
            self._update_dnt_preview()
            self._stats_timer.start()

    def _set_dnt_mode(self, idx: int, label: str):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].match_mode = _match_mode_from_label(label)
            self._validate_all_regexes()
            self._update_dnt_preview()

    def _set_dnt_case(self, idx: int, case_sensitive: bool):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].case_sensitive = bool(case_sensitive)
            self._update_dnt_preview()

    def _delete_dnt_entry(self, idx: int):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries.pop(idx)
            self._render_dnt_table()
            self._update_dnt_preview()
            self._stats_timer.start()

    def _add_empty_dnt_row(self):
        self._dnt_entries.append(DoNotTranslateEntry(pattern="", note="", match_mode="literal", case_sensitive=True, enabled=True))
        self._render_dnt_table()
        last_row = self.dnt_table.rowCount() - 1
        if last_row >= 0:
            self.dnt_table.setCurrentCell(last_row, 1)
            item = self.dnt_table.item(last_row, 1)
            if item is not None:
                self.dnt_table.editItem(item)

    def _batch_paste_dnt(self):
        dlg = BatchPasteRulesDialog(mode="dnt", parent=self.window())
        if dlg.exec_():
            added = dlg.parsed_dnt()
            existing = {(e.pattern, e.normalized_match_mode(), e.case_sensitive) for e in self._dnt_entries}
            count = 0
            for e in added:
                k = (e.pattern, e.normalized_match_mode(), e.case_sensitive)
                if k not in existing:
                    self._dnt_entries.append(e)
                    existing.add(k)
                    count += 1
            self._render_dnt_table()
            self._update_dnt_preview()
            InfoBar.success(self.tr("批量添加完成"), self.tr(f"已添加 {count} 条禁翻项（记得点击保存生效）"), duration=3000, parent=self)

    # ------------------------------------------------------------------ Regex Validation & Live Previews

    def _validate_all_regexes(self, *, all_languages=False) -> Tuple[bool, str]:
        g_err = ""
        for idx, e in enumerate(self._glossary_entries, 1):
            if not e.enabled or e.normalized_status() == "rejected" or not e.source.strip():
                continue
            ok, msg = validate_match_pattern(e.source, e.normalized_match_mode())
            if not ok:
                g_err = f"术语第 {idx} 行「{e.source}」无效：{msg}"
                break
        if all_languages and not g_err and self._ctx:
            for lang, entries in self._ctx.glossary_by_language.items():
                if lang == self._current_language:
                    continue
                for idx, entry in enumerate(entries, 1):
                    if entry.enabled and entry.normalized_status() != "rejected" and entry.source.strip():
                        ok, msg = validate_match_pattern(entry.source, entry.normalized_match_mode())
                        if not ok:
                            g_err = f"{lang}术语第 {idx} 行无效，{msg}"
                            break
                if g_err:
                    break
        self.glossary_validation_label.setText(g_err)
        self.glossary_validation_label.setVisible(bool(g_err))

        d_err = ""
        for idx, e in enumerate(self._dnt_entries, 1):
            if not e.enabled or not e.pattern.strip():
                continue
            ok, msg = validate_match_pattern(e.pattern, e.normalized_match_mode(), case_sensitive=e.case_sensitive)
            if not ok:
                d_err = f"禁翻第 {idx} 行「{e.pattern}」无效：{msg}"
                break
        self.dnt_validation_label.setText(d_err)
        self.dnt_validation_label.setVisible(bool(d_err))

        if g_err:
            return False, g_err
        if d_err:
            return False, d_err
        return True, ""

    def _update_glossary_test_preview(self):
        sample = self.glossary_test_input.text().strip()
        if not sample:
            self.glossary_test_result.clear()
            self.glossary_test_result.hide()
            return
        self.glossary_test_result.show()
        if not self.glossary_enable_check.isChecked():
            self.glossary_test_result.setText(self.tr("术语表当前未启用"))
            return
        dnt_rules = self._dnt_entries if self.dnt_enable_check.isChecked() else ()
        matched = match_glossary_for_texts([sample], self._glossary_entries, dnt_rules=dnt_rules, include_suggested=True)
        if not matched:
            self.glossary_test_result.setText(self.tr("未命中任何启用术语"))
            return
        summary = "；".join(f"{m.source} -> {m.target}" for m in matched[:5])
        if len(matched) > 5:
            summary += f" 等共 {len(matched)} 条"
        self.glossary_test_result.setText(f"命中：{summary}")

    def _update_dnt_preview(self):
        sample = self.dnt_preview_input.text()
        if not sample.strip():
            self.dnt_preview_output.setText(
                self.tr("提示：禁翻表优先级高于术语表；使用正则表达式时建议先在此测试，避免规则过宽锁住整句。")
            )
            return
        if not self.dnt_enable_check.isChecked():
            self.dnt_preview_output.setText(self.tr("禁翻表当前未启用"))
            return
        mask = mask_texts_for_dnt({"0": sample}, self._dnt_entries)
        if not mask.has_protections:
            self.dnt_preview_output.setText(self.tr("未命中任何禁翻规则"))
            return
        bindings = mask.bindings_by_row.get("0", ())
        mapping_str = "；".join(f"{b.token} = 「{b.raw_text}」" for b in bindings[:5])
        trimmed = trim_subtitle_ending_protected(sample, self._dnt_entries)
        self.dnt_preview_output.setText(
            f"占位符预览：{mask.masked_texts['0']}\n受保护片段：{mapping_str}\n去句末标点预览：{trimmed}"
        )

    # ------------------------------------------------------------------ Auto Extraction

    def _open_extraction_prompt_dialog(self):
        if self._ctx is None:
            return
        dlg = ExtractionPromptDialog(self._ctx.auto_glossary_prompt_override, parent=self.window())
        if dlg.exec_():
            self._ctx.auto_glossary_prompt_override = dlg.get_override_prompt()
            InfoBar.info(
                self.tr("提取提示词已更新"),
                self.tr("点击「保存设置」后持久生效"),
                duration=2500,
                parent=self,
            )

    def _extraction_scope(self):
        return (
            self._ctx.project_id if self._ctx else None,
            self._using_global_scope, self._current_language,
            getattr(self.workspace, "project_generation", None), self._active_paths(),
        )

    def extract_terms_now(self):
        rows = self._workspace_rows()
        texts = [
            str(r.get("original_subtitle") or "").strip()
            for r in rows
            if r.get("review_status") != "ignored" and str(r.get("original_subtitle") or "").strip()
        ]
        if not texts:
            InfoBar.warning(
                self.tr("无法提取术语"),
                self.tr("当前未加载字幕项目，请先在主页加载或转录视频字幕。"),
                duration=3500,
                parent=self,
            )
            return
        if self._extract_thread is not None and self._extract_thread.isRunning():
            return

        rejected = [e.source for e in self._glossary_entries if e.normalized_status() == "rejected"]
        existing_ref = format_glossary_lines(self._glossary_entries, only_verified=True)
        dnt_rules = self._dnt_entries if self.dnt_enable_check.isChecked() else ()
        override = self._ctx.auto_glossary_prompt_override if self._ctx else ""

        self.extract_now_btn.setEnabled(False)
        self.extract_now_btn.setText(self.tr("提取中…"))
        self._extract_origin = self._extraction_scope()
        self._extract_thread = AutoGlossaryExtractThread(
            texts,
            target_language=self._current_language,
            existing_prompt=existing_ref,
            extraction_prompt=override,
            blocked_terms=rejected,
            do_not_translate_rules=dnt_rules,
        )
        self._extract_thread.extracted.connect(self._on_terms_extracted)
        self._extract_thread.error.connect(self._on_extract_error)
        self._extract_thread.finished.connect(self._on_extract_finished)
        self._extract_thread.start()

    def _on_terms_extracted(self, entries: list, status: str, _fp: str):
        if (self._ctx is None or self.sender() is not self._extract_thread
                or self._extract_origin != self._extraction_scope()):
            return
        if not entries:
            InfoBar.info(
                self.tr("未发现新术语"),
                self.tr("当前字幕中暂无可新增的高频人名或专有名词。"),
                duration=3000,
                parent=self,
            )
            return
        # Merge into in-memory current language list respecting user_verified & rejected
        temp_ctx = deepcopy(self._ctx)
        temp_ctx.set_glossary_for_language(self._current_language, deepcopy(self._glossary_entries), claim_legacy_untagged=False)
        temp_ctx.do_not_translate = deepcopy(self._dnt_entries)
        temp_ctx.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        added = temp_ctx.merge_auto_glossary(self._current_language, entries)
        self._glossary_entries = temp_ctx.glossary_for_language(self._current_language)
        self.refresh_stats_only()
        self._update_glossary_test_preview()
        InfoBar.success(
            self.tr("自动提取完成"),
            self.tr(f"新增 {added} 条候选术语（标为「自动添加」），请核对后点击「保存设置」。"),
            duration=4500,
            parent=self,
        )

    def _on_extract_error(self, message: str):
        if self.sender() is not self._extract_thread or self._extract_origin != self._extraction_scope():
            return
        InfoBar.error(self.tr("提取术语失败"), message, duration=6000, parent=self)

    def _on_extract_finished(self):
        if self.sender() is not self._extract_thread:
            return
        self._extract_thread = None
        self._extract_origin = None
        self.extract_now_btn.setEnabled(not self._using_global_scope)
        self.extract_now_btn.setText(self.tr("立即提取"))

    # ------------------------------------------------------------------ Import / Export

    def _import_from_other_project(self):
        projects = list_saved_project_contexts()
        cur_id = self._ctx.project_id if self._ctx else ""
        dlg = ProjectImportPickerDialog(projects, exclude_project_id=cur_id, parent=self.window())
        if not dlg.exec_():
            return
        src_path = dlg.selected_path()
        if not src_path:
            return
        try:
            payload = json.loads(Path(src_path).read_text(encoding="utf-8"))
            self._apply_imported_payload(payload, merge=dlg.should_merge())
        except Exception as exc:
            InfoBar.error(self.tr("导入失败"), str(exc), duration=5000, parent=self)

    def _import_json_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("导入术语与禁翻表 JSON"), "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_imported_payload(payload, merge=True)
        except Exception as exc:
            InfoBar.error(self.tr("导入 JSON 失败"), str(exc), duration=5000, parent=self)

    def _apply_imported_payload(self, payload: Dict[str, Any], *, merge: bool = True):
        if self._ctx is None:
            return
        self._ctx.set_glossary_for_language(
            self._current_language, deepcopy(self._glossary_entries), claim_legacy_untagged=False
        )
        self._ctx.do_not_translate = deepcopy(self._dnt_entries)
        g_cnt, d_cnt = self._ctx.import_rules_payload(payload, self._current_language, merge=merge)
        self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
        self._dnt_entries = deepcopy(self._ctx.do_not_translate)
        self.refresh_stats_only()
        self._render_dnt_table()
        self._update_dnt_preview()
        self._update_glossary_test_preview()
        InfoBar.success(
            self.tr("导入成功"),
            self.tr(f"已导入术语 {g_cnt} 条、禁翻项 {d_cnt} 条（请点击「保存设置」写入当前项目）。"),
            duration=4000,
            parent=self,
        )

    def _export_json_file(self):
        if self._ctx is None or not self._validate_all_regexes(all_languages=True)[0]:
            return
        self._sync_widgets_into_ctx()
        default_name = f"{self._ctx.project_label or 'glossary'}-术语禁翻表.json"
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("导出术语与禁翻表 JSON"), default_name, "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            payload = self._ctx.export_rules_payload(self._current_language)
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            InfoBar.success(self.tr("导出成功"), path, duration=3500, parent=self)
        except Exception as exc:
            InfoBar.error(self.tr("导出失败"), str(exc), duration=5000, parent=self)

    def _clear_background_and_style(self):
        self.background_edit.clear()
        self.style_edit.clear()

    # ------------------------------------------------------------------ Save & Affected-Row Impact

    def _sync_widgets_into_ctx(self):
        if self._ctx is None:
            return
        self._ctx.glossary_enabled = self.glossary_enable_check.isChecked()
        self._ctx.auto_glossary_enabled = self.auto_glossary_check.isChecked()
        self._ctx.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        self._ctx.background = self.background_edit.toPlainText().strip()
        self._ctx.style_notes = self.style_edit.toPlainText().strip()
        self._ctx.target_language = self._current_language

        cleaned_g = [e for e in self._glossary_entries if e.source.strip()]
        cleaned_d = [e for e in self._dnt_entries if e.pattern.strip()]
        self._ctx.set_glossary_for_language(self._current_language, cleaned_g)
        self._ctx.do_not_translate = cleaned_d

    def save_changes(self, *, prompt_retranslate: bool = True) -> bool:
        ok, err = self._validate_all_regexes(all_languages=True)
        if not ok:
            InfoBar.error(self.tr("无法保存"), err, duration=6000, parent=self)
            return False
        if self._ctx is None:
            return False

        old_snapshot = deepcopy(self._before_save_snapshot)
        self._sync_widgets_into_ctx()

        try:
            if self._using_global_scope or self._ctx_path is None:
                save_default_context(self._ctx)
                # Keep legacy cfg.custom_prompt_text synced for backward compatibility
                cfg.set(cfg.custom_prompt_text, self._ctx.compile_prompt_text(self._current_language))
            else:
                self._ctx.save(
                    self._ctx_path,
                    expected_revision=self._loaded_revision,
                    merge_background_for_language=self._current_language,
                    write_kind="manual",
                )
        except Exception as exc:
            InfoBar.error(self.tr("保存失败"), str(exc), duration=8000, parent=self)
            return False

        self._loaded_revision = self._ctx.context_revision
        self._before_save_snapshot = deepcopy(self._ctx)
        self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
        self._dnt_entries = deepcopy(self._ctx.do_not_translate)

        if self.workspace is not None and not self._using_global_scope:
            self.workspace.active_project_context = deepcopy(self._ctx)
            self.workspace.base_prompt_text = self._ctx.compile_prompt_text(self._default_target_language())
            self.workspace.auto_glossary_prompt = ""
            self._emitting_self_update = True
            try:
                self.workspace.project_context_updated.emit(self._ctx)
            finally:
                self._emitting_self_update = False
        self.context_saved.emit(self._ctx)
        self.refresh_stats_only()

        InfoBar.success(
            self.tr("已保存"),
            self.tr(f"术语与禁翻配置已保存到「{self._ctx.project_label}」（版本 r{self._ctx.context_revision}）"),
            duration=2800,
            parent=self,
        )

        # Feature ②: detect impacted rows and offer one-click retranslate (protecting frozen & user-edited rows)
        if (prompt_retranslate and not self._using_global_scope and old_snapshot is not None
                and self._matches_workspace_language()):
            rows = self._workspace_rows()
            if rows and any(str(r.get("translated_subtitle") or "").strip() for r in rows):
                row_keys = list((self.workspace.model._data or {}).keys()) if (self.workspace and self.workspace.model) else None
                impacts = find_affected_rows_for_glossary_changes(
                    old_snapshot.glossary_for_language(self._current_language),
                    self._ctx.glossary_for_language(self._current_language),
                    rows,
                    row_keys=row_keys,
                    old_dnt_rules=old_snapshot.do_not_translate,
                    new_dnt_rules=self._ctx.do_not_translate,
                    old_glossary_enabled=old_snapshot.glossary_enabled,
                    new_glossary_enabled=self._ctx.glossary_enabled,
                    old_dnt_enabled=old_snapshot.do_not_translate_enabled,
                    new_dnt_enabled=self._ctx.do_not_translate_enabled,
                )
                if impacts:
                    dlg = AffectedRowsRetranslateDialog(impacts, parent=self.window())
                    origin = self._extraction_scope()
                    if dlg.exec_() and origin == self._extraction_scope() and self._matches_workspace_language():
                        chosen = dlg.selected_row_indices()
                        if chosen:
                            self.retranslate_rows_requested.emit(chosen)
        return True

    def stop_background_tasks(self):
        if self._extract_thread is not None and self._extract_thread.isRunning():
            self._extract_thread.stop()
            self._extract_thread.wait(1500)
