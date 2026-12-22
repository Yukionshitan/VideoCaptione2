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
    QMessageBox,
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
    IndeterminateProgressBar,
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
    RADIUS_MD,
    apply_page_font,
    apply_table_polish,
    DesignTokens,
    SemanticBadge,
    SoftToggleButton,
    SurfaceCard,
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
    compile_rule_pattern,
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


class GlossaryHelpDialog(MessageBoxBase):
    """Concise, scannable mental-model guide for Glossary, DNT, statuses, and effect timing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("术语表与禁翻表使用说明"))
        title = StrongBodyLabel(self.tr("30 秒看懂术语表工作台"), self)
        self.viewLayout.addWidget(title)

        sections = (
            (
                self.tr("1. 三个标签页分别干什么？"),
                self.tr(
                    "• 术语表：固定某个词的指定译法（例如人名、专有名词），按「目标语言」独立保存。\n"
                    "• 禁翻表：原样锁死不翻译、也不删句末标点（例如品牌名、英文缩写、特殊标签），"
                    "在当前项目的所有目标语言间共享，且优先级高于术语表。\n"
                    "• 背景与风格：告诉 AI 剧情背景、人物关系与整体口吻，同样在所有目标语言间共享。"
                ),
            ),
            (
                self.tr("2. 「人工确认」「自动添加」「已忽略」有什么区别？"),
                self.tr(
                    "• 人工确认：翻译时严格遵循；如果译文未出现指定译文，会标红提示「未遵守」并支持一键跳转核对。\n"
                    "• 自动添加：AI 扫描字幕自动发现的候选词，仅作软参考，不触发「未遵守」红标；"
                    "双击修改或点「确认」即可升级为「人工确认」。\n"
                    "• 已忽略：点击「删除」后移入此状态——翻译时停用，且阻止自动提取再次把该词加回。"
                ),
            ),
            (
                self.tr("3. 修改后什么时候生效？"),
                self.tr(
                    "• 所有编辑需点击右上角「保存设置」后写入配置（有未保存改动时顶部会显示黄色提醒）。\n"
                    "• 尚未翻译的字幕：保存后在下次翻译时自动生效。\n"
                    "• 已经翻译的字幕：保存后会自动检测受影响行并弹窗提供「一键仅重译受影响行」，"
                    "已冻结定稿和人工编辑过的行会自动受保护。"
                ),
            ),
        )
        for heading, body in sections:
            card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
            card_lay = QVBoxLayout(card)
            card_lay.setContentsMargins(12, 10, 12, 10)
            card_lay.setSpacing(4)
            h_lbl = StrongBodyLabel(heading, card)
            b_lbl = CaptionLabel(body, card)
            b_lbl.setWordWrap(True)
            b_lbl.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())}; line-height: 1.45;")
            card_lay.addWidget(h_lbl)
            card_lay.addWidget(b_lbl)
            self.viewLayout.addWidget(card)

        self.widget.setMinimumWidth(560)
        self.yesButton.setText(self.tr("我知道了"))
        self.cancelButton.hide()


class CompiledPromptPreviewDialog(MessageBoxBase):
    """Read-only preview showing the actual base prompt and rule counts sent to the LLM."""

    def __init__(
        self,
        *,
        scope_label: str,
        target_language: str,
        prompt_text: str,
        verified_count: int,
        suggested_count: int,
        dnt_count: int,
        glossary_enabled: bool,
        dnt_enabled: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(self.tr("最终发给 AI 的提示词预览"))
        title = StrongBodyLabel(
            self.tr(f"当前生效配置预览 · {scope_label}（{target_language}）"),
            self,
        )

        summary_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        s_lay = QVBoxLayout(summary_card)
        s_lay.setContentsMargins(12, 9, 12, 9)
        s_lay.setSpacing(4)
        g_state = (
            self.tr(f"已启用（人工确认 {verified_count} 条 / 自动添加 {suggested_count} 条）")
            if glossary_enabled
            else self.tr("已停用")
        )
        d_state = self.tr(f"已启用（{dnt_count} 条）") if dnt_enabled else self.tr("已停用")
        meta = CaptionLabel(
            self.tr(
                f"术语表：{g_state}    |    禁翻表：{d_state}\n"
                "说明：下方为当前配置生成的完整参考提示；实际分批翻译时，术语表与禁翻保护会按每批字幕实际命中的词条动态注入，不会浪费无关 token。"
            ),
            summary_card,
        )
        meta.setWordWrap(True)
        meta.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")
        s_lay.addWidget(meta)

        self.preview_edit = TextEdit(self)
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setMinimumSize(560, 260)
        self.preview_edit.setPlainText(
            prompt_text.strip()
            or self.tr("（当前未填写作品背景、翻译风格，也暂无启用的术语条目；翻译时将使用默认系统提示词。）")
        )

        self.viewLayout.addWidget(title)
        self.viewLayout.addWidget(summary_card)
        self.viewLayout.addWidget(self.preview_edit)
        self.yesButton.setText(self.tr("关闭"))
        self.cancelButton.hide()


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
        self.hint_label = CaptionLabel(
            self.tr("保存后立即作为「人工确认」术语写入当前项目，后续翻译严格遵循并开启未遵守检查。")
            if is_glossary
            else self.tr("保存后立即写入当前项目禁翻表，所有目标语言共享并原样保留，优先级高于术语表。"),
            self,
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")

        self.trim_tip_label = CaptionLabel(
            self.tr("提示：已自动带入整句内容，建议删去多余文字，只保留需要固定处理的词组或人名。")
            if is_glossary
            else self.tr("提示：已自动带入整句内容，建议只保留需要原样锁死的品牌名、缩写或片段。"),
            self,
        )
        self.trim_tip_label.setWordWrap(True)
        warn_pal = DesignTokens.semantic("warning")
        self.trim_tip_label.setStyleSheet(f"color: {warn_pal['text'].name()};")
        self.trim_tip_label.setVisible(len(initial_source.strip()) > 8)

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
        self.note_edit.setPlaceholderText(self.tr("备注说明（可选，会提供给 AI 帮助理解语境）"))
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
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.trim_tip_label)
        self.viewLayout.addLayout(form)
        self.yesButton.setText(self.tr("立即保存"))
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
        apply_table_polish(self.table, radius=RADIUS_MD)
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
        hint_row = QHBoxLayout()
        self.hint_label = CaptionLabel(
            self.tr("已冻结定稿行不可自动覆盖；人工编辑过的行默认不勾选以防覆盖您的修改。"),
            self,
        )
        self.hint_label.setWordWrap(True)
        self.select_default_btn = TransparentPushButton(self.tr("勾选可重译"), self)
        self.select_default_btn.setFixedHeight(26)
        self.select_default_btn.clicked.connect(self._select_default)
        self.clear_select_btn = TransparentPushButton(self.tr("全不选"), self)
        self.clear_select_btn.setFixedHeight(26)
        self.clear_select_btn.clicked.connect(self._clear_selection)
        hint_row.addWidget(self.hint_label, 1)
        hint_row.addWidget(self.select_default_btn)
        hint_row.addWidget(self.clear_select_btn)

        self.table = TableWidget(self)
        apply_table_polish(self.table, radius=RADIUS_MD)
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

        warn_color = DesignTokens.semantic("warning")["text"]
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
            src_item = QTableWidgetItem(item.source_text[:60])
            src_item.setToolTip(item.source_text)
            self.table.setItem(row, 2, src_item)
            tr_text = item.current_translation or "（未翻译）"
            tr_item = QTableWidgetItem(tr_text[:60])
            tr_item.setToolTip(tr_text)
            self.table.setItem(row, 3, tr_item)
            detail = "；".join(item.changed_terms)
            if item.protect_reason:
                detail = f"[{item.protect_reason}] {detail}"
            detail_item = QTableWidgetItem(detail)
            detail_item.setToolTip(detail)
            if item.is_frozen or item.is_user_edited:
                detail_item.setForeground(warn_color)
            self.table.setItem(row, 4, detail_item)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addLayout(hint_row)
        self.viewLayout.addWidget(self.table)
        self.cancelButton.setText(self.tr("暂不重译"))
        self._update_button_text()

    def _select_default(self):
        for item, cb in zip(self._impacts, self._checks):
            if cb.isEnabled():
                cb.setChecked(item.default_selected)

    def _clear_selection(self):
        for cb in self._checks:
            if cb.isEnabled():
                cb.setChecked(False)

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
        self._loaded_paths = None
        self._loaded_revision: Optional[int] = None
        self._before_save_snapshot: Optional[ProjectTranslationContext] = None
        self._using_global_scope: bool = False
        self._global_selected = False
        self._extract_origin = None
        self._stats_pending = False
        self._reload_pending = False
        self._discard_on_switch = False
        self._compact = True
        self._current_language: str = "简体中文"
        self._glossary_filter: str = "all"
        self._status_action_kind: str = ""
        self._glossary_entries: List[GlossaryEntry] = []
        self._dnt_entries: List[DoNotTranslateEntry] = []
        self._stats_by_index: Dict[int, GlossaryTermStats] = {}
        self._glossary_translated_hits: Dict[int, int] = {}
        self._dnt_hit_rows: Dict[int, Tuple[int, ...]] = {}
        self._jump_cursor_by_term: Dict[int, int] = {}
        self._jump_hit_cursor_by_term: Dict[int, int] = {}
        self._jump_cursor_by_dnt: Dict[int, int] = {}
        self._invalid_glossary_rows: Dict[int, str] = {}
        self._invalid_dnt_rows: Dict[int, str] = {}
        self._extract_thread: Optional[AutoGlossaryExtractThread] = None
        self._loading_ui = False
        self._emitting_self_update = False

        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(220)
        self._stats_timer.timeout.connect(self.refresh_stats_only)

        self._init_ui()
        self._bind_workspace()
        _connect_theme_listener(self, self._on_theme_changed)
        self.reload_context()

    # ------------------------------------------------------------------ UI Setup

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # 1. Top Scope, Language & Live Status Card
        self.scope_card = SurfaceCard(self, radius=RADIUS_MD)
        scope_card_lay = QVBoxLayout(self.scope_card)
        scope_card_lay.setContentsMargins(12, 10, 12, 10)
        scope_card_lay.setSpacing(8)

        scope_lay = QHBoxLayout()
        scope_lay.setSpacing(8)

        self.scope_combo = _ScopeCombo(self.scope_card)
        self.scope_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.scope_combo.setMinimumWidth(140)
        self.scope_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)

        self.lang_label = CaptionLabel(self.tr("目标语言："), self.scope_card)
        self.lang_combo = ComboBox(self.scope_card)
        self.lang_combo.setFixedWidth(128)
        self.lang_combo.setToolTip(self.tr("术语表按目标语言独立保存；禁翻表与背景风格在各语言间共享"))
        self.lang_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self._populate_language_combo()
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)

        self.transfer_btn = TransparentDropDownPushButton(self.tr("导入导出"), self.scope_card)
        self.transfer_btn.setToolTip(self.tr("从其他项目复制规则，或导入/导出 JSON 预设"))
        self.transfer_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        menu = RoundMenu(parent=self.transfer_btn)
        for icon, title, handler in (
            (FIF.LIBRARY, self.tr("从其他项目导入"), self._import_from_other_project),
            (FIF.DOWNLOAD, self.tr("导入 JSON 预设"), self._import_json_file),
            (FIF.SHARE, self.tr("导出 JSON 预设"), self._export_json_file),
        ):
            action = Action(icon, title, menu)
            action.triggered.connect(handler)
            menu.addAction(action)
        self.transfer_btn.setMenu(menu)

        self.save_btn = PrimaryPushButton(FIF.SAVE, self.tr("保存设置"), self.scope_card)
        self.save_btn.setToolTip(self.tr("保存当前全部修改；若当前字幕已翻译，保存后会自动检测受影响行并提示一键重译"))
        self.save_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.save_btn.clicked.connect(self.save_changes)
        self.save_btn.setVisible(self._show_save_button)

        scope_lay.addWidget(self.scope_combo, 1)
        scope_lay.addWidget(self.lang_label)
        scope_lay.addWidget(self.lang_combo)
        scope_lay.addWidget(self.transfer_btn)
        scope_lay.addWidget(self.save_btn)
        scope_card_lay.addLayout(scope_lay)

        # Dynamic plain-language context & dirty-state strip
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.scope_status_badge = SemanticBadge(self.tr("就绪"), self.scope_card, tone="info")
        self.scope_status_label = CaptionLabel("", self.scope_card)
        self.scope_status_label.setWordWrap(True)
        self.scope_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_action_btn = TransparentPushButton("", self.scope_card)
        self.status_action_btn.setFixedHeight(24)
        self.status_action_btn.clicked.connect(self._on_status_action_clicked)
        self.status_action_btn.hide()
        status_row.addWidget(self.scope_status_badge)
        status_row.addWidget(self.scope_status_label, 1)
        status_row.addWidget(self.status_action_btn)
        scope_card_lay.addLayout(status_row)
        root.addWidget(self.scope_card)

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

        self._apply_theme_styles()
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

    @staticmethod
    def _clear_table_rows(table: TableWidget):
        """Remove and hide existing cell widgets immediately so resizes never leave ghost widgets behind."""
        for r in range(table.rowCount()):
            for c in range(table.columnCount()):
                w = table.cellWidget(r, c)
                if w is not None:
                    w.hide()
                    table.removeCellWidget(r, c)
                    w.deleteLater()
        table.setRowCount(0)

    def _apply_theme_styles(self):
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        danger = DesignTokens.semantic("danger")["text"].name()
        for lbl in (
            self.scope_status_label,
            self.glossary_guide_label,
            self.dnt_guide_label,
            self.context_guide_label,
            self.bg_hint_label,
            self.style_hint_label,
            self.bg_count_label,
            self.style_count_label,
            self.glossary_edit_hint,
            self.extract_status_label,
        ):
            lbl.setStyleSheet(f"color: {secondary};")
        self.summary_caption.setStyleSheet(f"color: {muted};")
        self.glossary_validation_label.setStyleSheet(f"color: {danger}; font-weight: 600;")
        self.dnt_validation_label.setStyleSheet(f"color: {danger}; font-weight: 600;")
        self._update_extract_prompt_indicator()

    def _on_theme_changed(self, *_):
        self._apply_theme_styles()
        self._update_glossary_test_preview()
        self._update_dnt_preview()
        self._schedule_workspace_stats()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 840
        self.lang_label.setVisible(self.width() >= 680)
        if compact != self._compact:
            self._compact = compact
            self._update_summary_caption()
            self._update_extract_prompt_indicator()
            # Keep active delegate editors alive until commit.
            if self._editing_rule():
                self._stats_timer.start()
            else:
                self._render_glossary_table()
                self._render_dnt_table()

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
        lay.setSpacing(8)

        # Contextual guide strip
        self.glossary_guide_label = CaptionLabel(
            self.tr("固定原文的指定译法（人名、专有名词等，按当前目标语言独立保存）。双击表格单元格可直接编辑；点「确认」升级为严格遵守告警。"),
            page,
        )
        self.glossary_guide_label.setWordWrap(True)
        self.glossary_guide_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.glossary_guide_label)

        # Toolbar row 1: Toggles & Extraction
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.glossary_enable_check = CheckBox(self.tr("启用术语表"), page)
        self.glossary_enable_check.setChecked(True)
        self.glossary_enable_check.setToolTip(self.tr("关闭后，翻译当前项目的该目标语言时将跳过整个术语表"))
        self.glossary_enable_check.stateChanged.connect(self._on_glossary_toggle_changed)

        self.auto_glossary_check = CheckBox(self.tr("翻译前自动添加"), page)
        self.auto_glossary_check.setChecked(True)
        self.auto_glossary_check.setToolTip(
            self.tr("开启后，翻译前会自动扫描字幕中的高频人名与专有名词并以「自动添加」加入（不会覆盖已确认或已忽略条目）")
        )
        self.auto_glossary_check.stateChanged.connect(self._on_auto_glossary_toggle_changed)

        self.edit_extract_prompt_btn = TransparentPushButton(FIF.EDIT, self.tr("提取提示词"), page)
        self.edit_extract_prompt_btn.setToolTip(self.tr("查看或自定义「立即提取 / 自动添加」使用的 AI 提取提示词"))
        self.edit_extract_prompt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.edit_extract_prompt_btn.clicked.connect(self._open_extraction_prompt_dialog)

        self.extract_now_btn = PushButton(FIF.SYNC, self.tr("立即提取"), page)
        self.extract_now_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.extract_now_btn.clicked.connect(self.extract_terms_now)

        self.paste_glossary_btn = TransparentPushButton(FIF.PASTE, self.tr("批量粘贴"), page)
        self.paste_glossary_btn.setToolTip(self.tr("支持每行「原文 -> 译文」或 Tab 分隔批量导入"))
        self.paste_glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.paste_glossary_btn.clicked.connect(self._batch_paste_glossary)

        add_btn_cls = PushButton if self._show_save_button else PrimaryPushButton
        self.add_glossary_btn = add_btn_cls(FIF.ADD, self.tr("添加术语"), page)
        self.add_glossary_btn.setToolTip(self.tr("新增一条人工确认术语（自动进入编辑状态）"))
        self.add_glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.add_glossary_btn.clicked.connect(self._add_empty_glossary_row)

        ctrl.addWidget(self.glossary_enable_check)
        ctrl.addWidget(self.auto_glossary_check)
        ctrl.addStretch(1)
        ctrl.addWidget(self.edit_extract_prompt_btn)
        ctrl.addWidget(self.extract_now_btn)
        lay.addLayout(ctrl)

        # Live extraction progress banner (hidden when idle)
        self.extract_progress_card = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
        ext_lay = QVBoxLayout(self.extract_progress_card)
        ext_lay.setContentsMargins(12, 4, 12, 4)
        ext_lay.setSpacing(6)
        ext_top = QHBoxLayout()
        ext_top.setSpacing(8)
        self.extract_status_label = CaptionLabel("", self.extract_progress_card)
        self.extract_status_label.setWordWrap(True)
        self.extract_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.cancel_extract_btn = TransparentPushButton(FIF.CANCEL, self.tr("取消提取"), self.extract_progress_card)
        self.cancel_extract_btn.setFixedHeight(24)
        self.cancel_extract_btn.clicked.connect(self._cancel_extraction)
        ext_top.addWidget(self.extract_status_label, 1)
        ext_top.addWidget(self.cancel_extract_btn)
        self.extract_busy_bar = IndeterminateProgressBar(self.extract_progress_card, start=False)
        ext_lay.addLayout(ext_top)
        ext_lay.addWidget(self.extract_busy_bar)
        self.extract_progress_card.hide()
        lay.addWidget(self.extract_progress_card)

        # Toolbar row 2: Search + Rejected management + Add actions
        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)
        self.glossary_search = SearchLineEdit(page)
        self.glossary_search.setPlaceholderText(self.tr("搜索原文、译文或备注"))
        self.glossary_search.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.glossary_search.textChanged.connect(self._render_glossary_table)

        self.show_rejected_check = CheckBox(self.tr("显示已忽略"), page)
        self.show_rejected_check.setToolTip(self.tr("显示被删除/屏蔽的术语（已忽略条目会阻止自动提取再次加回）"))
        self.show_rejected_check.stateChanged.connect(self._on_show_rejected_changed)

        self.clear_rejected_btn = TransparentToolButton(FIF.DELETE, page)
        self.clear_rejected_btn.setToolTip(self.tr("清空已忽略记录，允许下次提取时重新发现这些术语"))
        self.clear_rejected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.clear_rejected_btn.clicked.connect(self._clear_rejected_entries)

        filter_row.addWidget(self.glossary_search, 1)
        filter_row.addWidget(self.show_rejected_check)
        filter_row.addWidget(self.clear_rejected_btn)
        filter_row.addWidget(self.paste_glossary_btn)
        filter_row.addWidget(self.add_glossary_btn)
        lay.addLayout(filter_row)

        # Quick status filter pills & batch confirm bar
        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        self.filter_all_btn = SoftToggleButton(self.tr("全部"), parent=page, tone="accent", pill=True, compact=True)
        self.filter_verified_btn = SoftToggleButton(
            self.tr("人工确认"), parent=page, tone="success", pill=True, show_dot=True, compact=True
        )
        self.filter_suggested_btn = SoftToggleButton(
            self.tr("自动待核对"), parent=page, tone="info", pill=True, show_dot=True, compact=True
        )
        self.filter_unfollowed_btn = SoftToggleButton(
            self.tr("未遵守"), parent=page, tone="danger", pill=True, show_dot=True, compact=True
        )
        self.filter_all_btn.setToolTip(self.tr("显示全部有效术语"))
        self.filter_verified_btn.setToolTip(self.tr("仅看「人工确认」术语（翻译严格遵循且启用未遵守告警）"))
        self.filter_suggested_btn.setToolTip(self.tr("仅看「自动添加」候选术语（待人工核对确认）"))
        self.filter_unfollowed_btn.setToolTip(self.tr("仅看当前已译字幕中尚未遵守指定译文的术语"))
        self.filter_all_btn.setChecked(True)

        self._filter_buttons = {
            "all": self.filter_all_btn,
            "verified": self.filter_verified_btn,
            "suggested": self.filter_suggested_btn,
            "unfollowed": self.filter_unfollowed_btn,
        }
        for key, btn in self._filter_buttons.items():
            btn.clicked.connect(lambda _=False, k=key: self._set_glossary_filter(k))
            pills_row.addWidget(btn)

        pills_row.addStretch(1)
        self.confirm_all_auto_btn = TransparentPushButton(FIF.ACCEPT, self.tr("全部确认"), page)
        self.confirm_all_auto_btn.setFixedHeight(28)
        self.confirm_all_auto_btn.setToolTip(
            self.tr("将当前语言的全部「自动添加」术语一次性升级为「人工确认」（开启严格遵守检查）")
        )
        self.confirm_all_auto_btn.clicked.connect(self._confirm_all_suggested)
        self.confirm_all_auto_btn.hide()
        pills_row.addWidget(self.confirm_all_auto_btn)

        self.glossary_edit_hint = CaptionLabel(self.tr("双击编辑 · 悬停表头看说明"), page)
        pills_row.addWidget(self.glossary_edit_hint)
        lay.addLayout(pills_row)

        # Glossary Table
        self.glossary_table = TableWidget(page)
        apply_table_polish(self.glossary_table, radius=RADIUS_MD)
        self.glossary_table.setMinimumHeight(92)
        self.glossary_table.setColumnCount(8)
        headers = [
            (self.tr("启用"), self.tr("取消勾选可暂时停用该术语，但保留记录方便日后重新开启")),
            (self.tr("原文"), self.tr("字幕原文中要匹配的词（双击编辑；正则模式下填正则表达式）")),
            (self.tr("译文"), self.tr("期望模型在译文中固定使用的翻译结果（双击编辑）")),
            (self.tr("备注"), self.tr("可选说明（如角色身份/设定），会一并提供给模型帮助理解语境")),
            (self.tr("匹配方式"), self.tr("普通文本：精准匹配字面词；正则：用正则表达式匹配多种形态")),
            (
                self.tr("来源"),
                self.tr("人工确认：严格遵循并触发未遵守红标；自动添加：AI 候选建议，编辑或点「确认」后升级；已忽略：已屏蔽不再自动加回"),
            ),
            (
                self.tr("命中 / 未遵守"),
                self.tr("当前项目字幕中的命中行数与未遵守行数；点击可直接跳转到对应字幕行"),
            ),
            (
                self.tr("操作"),
                self.tr("确认：升级为人工术语；转禁翻：改为原样保留不翻译；删除：移入「已忽略」防止自动提取再次加回"),
            ),
        ]
        self.glossary_table.setHorizontalHeaderLabels([h[0] for h in headers])
        for col_idx, (_, tip) in enumerate(headers):
            item = self.glossary_table.horizontalHeaderItem(col_idx)
            if item is not None:
                item.setToolTip(tip)
        self.glossary_table.verticalHeader().setVisible(False)
        self.glossary_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.glossary_table.setAlternatingRowColors(True)
        self.glossary_table.itemChanged.connect(self._on_glossary_item_edited)
        gh = self.glossary_table.horizontalHeader()
        gh.setMinimumSectionSize(42)
        gh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.glossary_table.setColumnWidth(0, 48)
        self.glossary_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        gh.setSectionResizeMode(1, QHeaderView.Stretch)
        gh.setSectionResizeMode(2, QHeaderView.Stretch)
        gh.setSectionResizeMode(3, QHeaderView.Stretch)
        for col in range(4, 8):
            gh.setSectionResizeMode(col, QHeaderView.Fixed)
        self._glossary_empty = self._empty_label(self.glossary_table)
        lay.addWidget(self.glossary_table, 1)

        # Regex validation & live match test bar
        test_card = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
        test_lay = QVBoxLayout(test_card)
        test_lay.setContentsMargins(12, 8, 12, 8)
        test_lay.setSpacing(6)
        self.glossary_validation_label = CaptionLabel("", test_card)
        self.glossary_validation_label.setVisible(False)
        self.glossary_validation_label.setWordWrap(True)
        self.glossary_validation_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        test_row.addWidget(CaptionLabel(self.tr("命中测试："), test_card))
        self.glossary_test_input = LineEdit(test_card)
        self.glossary_test_input.setPlaceholderText(self.tr("输入一句字幕，实时验证哪些术语会命中"))
        self.glossary_test_input.setFixedHeight(28)
        self.glossary_test_input.textChanged.connect(self._update_glossary_test_preview)
        self.glossary_fill_sample_btn = TransparentPushButton(self.tr("填入字幕示例"), test_card)
        self.glossary_fill_sample_btn.setFixedHeight(26)
        self.glossary_fill_sample_btn.setToolTip(self.tr("从当前项目自动选取一句字幕填入测试框"))
        self.glossary_fill_sample_btn.clicked.connect(self._fill_glossary_test_sample)
        self.glossary_fill_sample_btn.hide()
        test_row.addWidget(self.glossary_test_input, 1)
        test_row.addWidget(self.glossary_fill_sample_btn)

        self.glossary_test_result = CaptionLabel("", test_card)
        self.glossary_test_result.setWordWrap(True)
        self.glossary_test_result.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        test_lay.addWidget(self.glossary_validation_label)
        test_lay.addLayout(test_row)
        test_lay.addWidget(self.glossary_test_result)
        lay.addWidget(test_card)
        return page

    def _build_dnt_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.dnt_guide_label = CaptionLabel(
            self.tr("原样保留品牌名、缩写、特殊标签或口癖；翻译与去除句末标点时全程锁定不被修改。禁翻表在所有目标语言间共享，且优先级高于术语表。"),
            page,
        )
        self.dnt_guide_label.setWordWrap(True)
        self.dnt_guide_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.dnt_guide_label)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.dnt_enable_check = CheckBox(self.tr("启用禁翻表"), page)
        self.dnt_enable_check.setChecked(True)
        self.dnt_enable_check.setToolTip(self.tr("关闭后，翻译和去句末标点时将不再锁定下方禁翻内容"))
        self.dnt_enable_check.stateChanged.connect(self._on_dnt_toggle_changed)

        self.paste_dnt_btn = TransparentPushButton(FIF.PASTE, self.tr("批量粘贴"), page)
        self.paste_dnt_btn.setToolTip(self.tr("每行一条文本，批量添加到禁翻表"))
        self.paste_dnt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.paste_dnt_btn.clicked.connect(self._batch_paste_dnt)

        add_btn_cls = PushButton if self._show_save_button else PrimaryPushButton
        self.add_dnt_btn = add_btn_cls(FIF.ADD, self.tr("添加禁翻项"), page)
        self.add_dnt_btn.setToolTip(self.tr("新增一条原样保留规则（自动进入编辑状态）"))
        self.add_dnt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.add_dnt_btn.clicked.connect(self._add_empty_dnt_row)

        ctrl.addWidget(self.dnt_enable_check)
        ctrl.addStretch(1)
        ctrl.addWidget(self.paste_dnt_btn)
        ctrl.addWidget(self.add_dnt_btn)
        lay.addLayout(ctrl)

        self.dnt_table = TableWidget(page)
        apply_table_polish(self.dnt_table, radius=RADIUS_MD)
        self.dnt_table.setColumnCount(7)
        dnt_headers = [
            (self.tr("启用"), self.tr("取消勾选可暂时停用该禁翻规则")),
            (self.tr("内容 / 规则"), self.tr("要原样锁死的文本或正则表达式（双击编辑）")),
            (self.tr("备注"), self.tr("可选说明，仅作记录方便管理")),
            (self.tr("匹配方式"), self.tr("普通文本：按字面精准匹配；正则：匹配一类格式（建议先在下方预览测试）")),
            (self.tr("区分大小写"), self.tr("勾选后仅匹配完全一致的大小写，例如 U.S.A. 不匹配 u.s.a.")),
            (self.tr("命中字幕"), self.tr("当前项目字幕中触发该禁翻规则的行数（点击可依次跳转核对）")),
            (self.tr("操作"), self.tr("删除该条禁翻规则")),
        ]
        self.dnt_table.setHorizontalHeaderLabels([h[0] for h in dnt_headers])
        for col_idx, (_, tip) in enumerate(dnt_headers):
            item = self.dnt_table.horizontalHeaderItem(col_idx)
            if item is not None:
                item.setToolTip(tip)
        self.dnt_table.verticalHeader().setVisible(False)
        self.dnt_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.dnt_table.setAlternatingRowColors(True)
        self.dnt_table.itemChanged.connect(self._on_dnt_item_edited)
        dh = self.dnt_table.horizontalHeader()
        dh.setMinimumSectionSize(42)
        dh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.dnt_table.setColumnWidth(0, 48)
        dh.setSectionResizeMode(1, QHeaderView.Stretch)
        dh.setSectionResizeMode(2, QHeaderView.Stretch)
        for col in range(3, 7):
            dh.setSectionResizeMode(col, QHeaderView.Fixed)
        self.dnt_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._dnt_empty = self._empty_label(self.dnt_table)
        self._dnt_empty.setText(self.tr("暂无禁翻项\n添加需要原样保留的品牌名、英文缩写、标签或特殊口癖"))
        lay.addWidget(self.dnt_table, 1)

        # Live DNT Preview Card
        preview_card = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
        p_lay = QVBoxLayout(preview_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(6)
        self.dnt_validation_label = CaptionLabel("", preview_card)
        self.dnt_validation_label.setVisible(False)
        self.dnt_validation_label.setWordWrap(True)
        self.dnt_validation_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        in_row = QHBoxLayout()
        in_row.setSpacing(8)
        in_row.addWidget(CaptionLabel(self.tr("实时保护预览："), preview_card))
        self.dnt_preview_input = LineEdit(preview_card)
        self.dnt_preview_input.setPlaceholderText(
            self.tr("示例：こちらはProject SEKAIです。来自U.S.A.")
        )
        self.dnt_preview_input.setFixedHeight(28)
        self.dnt_preview_input.textChanged.connect(self._update_dnt_preview)
        self.dnt_fill_sample_btn = TransparentPushButton(self.tr("填入字幕示例"), preview_card)
        self.dnt_fill_sample_btn.setFixedHeight(26)
        self.dnt_fill_sample_btn.setToolTip(self.tr("从当前项目自动选取一句字幕填入预览框"))
        self.dnt_fill_sample_btn.clicked.connect(self._fill_dnt_preview_sample)
        self.dnt_fill_sample_btn.hide()
        in_row.addWidget(self.dnt_preview_input, 1)
        in_row.addWidget(self.dnt_fill_sample_btn)

        self.dnt_preview_output = CaptionLabel("", preview_card)
        self.dnt_preview_output.setWordWrap(True)
        self.dnt_preview_output.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        p_lay.addWidget(self.dnt_validation_label)
        p_lay.addLayout(in_row)
        p_lay.addWidget(self.dnt_preview_output)
        lay.addWidget(preview_card)
        return page

    def _build_context_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.context_guide_label = CaptionLabel(
            self.tr("向 AI 说明作品背景、人物称呼与整体口吻，提升人称与语气一致性。此页内容在当前项目的所有目标语言间共享。"),
            page,
        )
        self.context_guide_label.setWordWrap(True)
        self.context_guide_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.context_guide_label)

        bg_header = QHBoxLayout()
        bg_header.setSpacing(8)
        bg_header.addWidget(StrongBodyLabel(self.tr("作品背景与人物关系"), page))
        self.bg_count_label = CaptionLabel(self.tr("0 字"), page)
        bg_header.addWidget(self.bg_count_label)
        bg_header.addStretch(1)
        self.context_preview_btn = TransparentPushButton(FIF.VIEW, self.tr("预览最终提示词"), page)
        self.context_preview_btn.setFixedHeight(28)
        self.context_preview_btn.setToolTip(self.tr("查看当前背景、风格与启用术语组合成的完整 AI 参考提示"))
        self.context_preview_btn.clicked.connect(self.open_prompt_preview)
        self.clear_context_btn = TransparentPushButton(FIF.DELETE, self.tr("清空背景与风格"), page)
        self.clear_context_btn.setFixedHeight(28)
        self.clear_context_btn.clicked.connect(self._clear_background_and_style)
        bg_header.addWidget(self.context_preview_btn)
        bg_header.addWidget(self.clear_context_btn)

        self.bg_hint_label = CaptionLabel(
            self.tr("建议 1–3 句话说明题材、主角称呼与人物关系；如需声优名校对，可写「角色名役 = 声优名」。"),
            page,
        )
        self.bg_hint_label.setWordWrap(True)
        self.bg_hint_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        self.background_edit = TextEdit(page)
        self.background_edit.setPlaceholderText(
            self.tr("例如：日本漫改剧情片，男主被称作“宅男（オタク）”，女主叫“黑田（黒田）”。也可填写「角色役 = 声优」。")
        )
        self.background_edit.setMinimumHeight(120)
        self.background_edit.textChanged.connect(self._on_context_text_changed)

        style_header = QHBoxLayout()
        style_header.setSpacing(8)
        style_header.addWidget(StrongBodyLabel(self.tr("翻译风格与特殊要求"), page))
        self.style_count_label = CaptionLabel(self.tr("0 字"), page)
        style_header.addWidget(self.style_count_label)
        style_header.addStretch(1)

        self.style_hint_label = CaptionLabel(
            self.tr("指定语气（口语/书面）、敬语与称谓习惯，或禁止添加译注等全局翻译规则。"),
            page,
        )
        self.style_hint_label.setWordWrap(True)
        self.style_hint_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        self.style_edit = TextEdit(page)
        self.style_edit.setPlaceholderText(
            self.tr("示例：保持自然口语，保留问答方向与语气，不添加译注。")
        )
        self.style_edit.setMinimumHeight(105)
        self.style_edit.textChanged.connect(self._on_context_text_changed)

        lay.addLayout(bg_header)
        lay.addWidget(self.bg_hint_label)
        lay.addWidget(self.background_edit, 1)
        lay.addLayout(style_header)
        lay.addWidget(self.style_hint_label)
        lay.addWidget(self.style_edit, 1)
        return page

    # ------------------------------------------------------------------ Workspace Binding & Reload

    def _bind_workspace(self):
        if self.workspace is None:
            return
        if not (self._explicit_subtitle_path or self._explicit_video_path):
            self.workspace.project_switch_requested.connect(self._confirm_project_switch)
        # Loading, re-linking media and reusing a project all emit this signal.
        self.workspace.project_context_loaded.connect(self._on_workspace_project_changed)
        self.workspace.project_context_updated.connect(self._on_external_context_updated)
        if self.workspace.model is not None:
            self.workspace.model.dataChanged.connect(self._schedule_workspace_stats)
            self.workspace.model.layoutChanged.connect(self._schedule_workspace_stats)
            self.workspace.model.modelReset.connect(self._schedule_workspace_stats)

    def commit_rule_editor(self):
        if self._editing_rule() and self.focusWidget():
            self.focusWidget().clearFocus()

    def _confirm_project_switch(self, votes):
        if self._reload_pending and self._discard_on_switch:
            return
        self._discard_on_switch = False
        self.commit_rule_editor()
        if not self.has_unsaved_changes():
            return
        # Fail closed if a save is cancelled or validation rejects the draft.
        votes.append(False)
        answer = QMessageBox.question(
            self, self.tr("术语表有未保存修改"),
            self.tr("当前术语表、禁翻表或背景风格有未保存修改，切换项目前是否先保存？"),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        if answer == QMessageBox.Save:
            votes[-1] = self.save_changes(prompt_retranslate=False)
        elif answer == QMessageBox.Discard:
            self._discard_on_switch = True
            self._discard_generation = self.workspace.project_generation
            votes[-1] = True

    def _on_workspace_project_changed(self, *_):
        # A failed load may be followed by an in-place task refresh. Consent to
        # discard applied only to the switch, not to subsequent edits here.
        if (self._discard_on_switch and self.workspace.project_generation == self._discard_generation
                and self._active_paths() == self._loaded_paths):
            self._discard_on_switch = False
        self._stats_timer.stop()
        self._reload_pending = True
        if self.isVisible():
            self._maybe_reload_for_project_switch()

    def _maybe_reload_for_project_switch(self):
        if not self._discard_on_switch and (self.has_unsaved_changes() or self._editing_rule()):
            # An in-place task/context refresh must never replace the draft.
            self._reload_pending = self._active_paths() != self._loaded_paths
            return
        self.reload_context()

    def _schedule_workspace_stats(self, *_):
        if self.isVisible():
            self._stats_timer.start()
        else:
            self._stats_pending = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._reload_pending:
            self._maybe_reload_for_project_switch()
        elif self._stats_pending:
            self.refresh_stats_only()

    def _on_external_context_updated(self, _ctx=None):
        if self._emitting_self_update:
            return
        editing = self.has_unsaved_changes() or self._editing_rule()
        if not self.isVisible() and not editing:
            self._reload_pending = True
            return
        if (self._ctx is not None and isinstance(_ctx, ProjectTranslationContext) and not self._using_global_scope
                and _ctx.project_id == self._ctx.project_id and _ctx.last_write_kind == "auto_glossary"):
            if _ctx.context_revision <= self._before_save_snapshot.context_revision:
                return
            if _ctx.last_manual_revision > self._loaded_revision:
                if not editing:
                    self.reload_context()
                return
            if editing:
                # Merge only suggestions into the draft. Keep the loaded revision
                # so save() still catches intervening manual writes.
                temp = deepcopy(self._ctx)
                temp.do_not_translate = deepcopy(self._dnt_entries)
                temp.do_not_translate_enabled = self.dnt_enable_check.isChecked()
                temp.set_glossary_for_language(self._current_language, self._glossary_entries,
                                               claim_legacy_untagged=False)
                for lang, entries in _ctx.glossary_by_language.items():
                    if lang:
                        temp.merge_auto_glossary(lang, [
                            (e.source, e.target, e.effective_note()) for e in entries
                            if e.normalized_status() == "model_suggested" and e.enabled
                        ])
                self._ctx = temp
            else:
                self._ctx = deepcopy(_ctx)
                self._loaded_revision = _ctx.context_revision
            self._before_save_snapshot = deepcopy(_ctx)
            self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
            self.refresh_stats_only()
            return
        if editing:
            return  # preserve the draft and check the disk revision at save time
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

    def refresh_on_return(self):
        if self._reload_pending or self._ctx is None or self._active_paths() != self._loaded_paths:
            self._maybe_reload_for_project_switch()
        else:
            self.refresh_stats_only()

    def reload_context(self):
        """Reload current project (or global default) context and refresh all UI tables & stats."""
        self._reload_pending = False
        self._discard_on_switch = False
        self._stats_timer.stop()
        self._loading_ui = True
        try:
            sub_path, vid_path = self._active_paths()
            self._loaded_paths = (sub_path, vid_path)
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
                self.tr("请先在主页加载字幕，并在上方切换到「当前项目」后再提取")
                if self._using_global_scope
                else self.tr("用 AI 扫描当前项目字幕，提取高频人名与专有名词（结果标为「自动添加」，核对后点击保存生效）")
            )
            self.glossary_enable_check.setChecked(bool(ctx.glossary_enabled))
            self.auto_glossary_check.setChecked(bool(ctx.auto_glossary_enabled))
            self.auto_glossary_check.setEnabled(bool(ctx.glossary_enabled))
            self.dnt_enable_check.setChecked(bool(ctx.do_not_translate_enabled))
            self.background_edit.setPlainText(ctx.background or "")
            self.style_edit.setPlainText(ctx.style_notes or "")

            self._glossary_entries = deepcopy(ctx.glossary_for_language(self._current_language))
            self._dnt_entries = deepcopy(ctx.do_not_translate)
            self._glossary_filter = "all"
            for key, btn in self._filter_buttons.items():
                btn.setChecked(key == "all")
            self._jump_cursor_by_term.clear()
            self._jump_hit_cursor_by_term.clear()
            self._jump_cursor_by_dnt.clear()
        finally:
            self._loading_ui = False

        self._update_context_counts()
        self._update_extract_prompt_indicator()
        self.refresh_stats_only()

    def _matches_workspace_language(self):
        return self._current_language == self._default_target_language()

    def _workspace_rows(self) -> List[Dict[str, Any]]:
        if self._using_global_scope or self.workspace is None or self.workspace.model is None:
            return []
        return list((self.workspace.model._data or {}).values())

    @staticmethod
    def _canonical_glossary(entries: Sequence[GlossaryEntry]) -> Tuple[tuple, ...]:
        return tuple(
            (
                e.source.strip(),
                e.target.strip(),
                e.effective_note(),
                e.normalized_match_mode(),
                e.normalized_status(),
                bool(e.enabled),
                tuple(e.aliases),
                e.reading,
            )
            for e in entries
            if e.source.strip()
        )

    @staticmethod
    def _canonical_dnt(entries: Sequence[DoNotTranslateEntry]) -> Tuple[tuple, ...]:
        return tuple(
            (
                e.pattern,
                (e.note or "").strip(),
                e.normalized_match_mode(),
                bool(e.case_sensitive),
                bool(e.enabled),
            )
            for e in entries
            if e.pattern.strip()
        )

    def has_unsaved_changes(self) -> bool:
        if self._reload_pending and self._discard_on_switch:
            return False
        if self._ctx is None or self._before_save_snapshot is None:
            return False
        snap = self._before_save_snapshot
        if bool(self.glossary_enable_check.isChecked()) != bool(snap.glossary_enabled):
            return True
        if bool(self.auto_glossary_check.isChecked()) != bool(snap.auto_glossary_enabled):
            return True
        if bool(self.dnt_enable_check.isChecked()) != bool(snap.do_not_translate_enabled):
            return True
        if self.background_edit.toPlainText().strip() != (snap.background or "").strip():
            return True
        if self.style_edit.toPlainText().strip() != (snap.style_notes or "").strip():
            return True
        if (self._ctx.auto_glossary_prompt_override or "").strip() != (
            snap.auto_glossary_prompt_override or ""
        ).strip():
            return True
        if self._canonical_dnt(self._dnt_entries) != self._canonical_dnt(snap.do_not_translate):
            return True
        langs = {
            lang
            for lang in (
                set((snap.glossary_by_language or {}).keys())
                | set((self._ctx.glossary_by_language or {}).keys())
                | {self._current_language}
            )
            if lang
        }
        for lang in langs:
            cur_entries = (
                self._glossary_entries
                if lang == self._current_language
                else self._ctx.glossary_for_language(lang)
            )
            if self._canonical_glossary(cur_entries) != self._canonical_glossary(snap.glossary_for_language(lang)):
                return True
        return False

    def open_help_dialog(self):
        dlg = GlossaryHelpDialog(parent=self.window())
        dlg.exec_()

    def open_prompt_preview(self):
        if self._ctx is None:
            return
        temp = deepcopy(self._ctx)
        temp.glossary_enabled = self.glossary_enable_check.isChecked()
        temp.auto_glossary_enabled = self.auto_glossary_check.isChecked()
        temp.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        temp.background = self.background_edit.toPlainText().strip()
        temp.style_notes = self.style_edit.toPlainText().strip()
        temp.target_language = self._current_language
        temp.set_glossary_for_language(
            self._current_language,
            [deepcopy(e) for e in self._glossary_entries if e.source.strip()],
            claim_legacy_untagged=False,
        )
        temp.do_not_translate = [deepcopy(e) for e in self._dnt_entries if e.pattern.strip()]
        active_g = temp.active_glossary_entries(self._current_language, include_suggested=True)
        verified_cnt = sum(1 for e in active_g if e.normalized_status() == "user_verified")
        suggested_cnt = sum(1 for e in active_g if e.normalized_status() == "model_suggested")
        dnt_cnt = len(temp.active_do_not_translate())
        scope_label = self.tr("全局默认模板") if self._using_global_scope else (temp.project_label or self.tr("当前项目"))
        dlg = CompiledPromptPreviewDialog(
            scope_label=scope_label,
            target_language=self._current_language,
            prompt_text=temp.compile_prompt_text(self._current_language, include_suggested=True),
            verified_count=verified_cnt,
            suggested_count=suggested_cnt,
            dnt_count=dnt_cnt,
            glossary_enabled=temp.glossary_enabled,
            dnt_enabled=temp.do_not_translate_enabled,
            parent=self.window(),
        )
        dlg.exec_()

    def _editing_rule(self):
        return any(table.state() == QAbstractItemView.EditingState
                   for table in (self.glossary_table, self.dnt_table))

    def refresh_stats_only(self):
        if self._editing_rule():
            self._stats_timer.start()
            return
        self._stats_pending = False
        ws_rows = self._workspace_rows()
        has_rows = bool(ws_rows)
        self.glossary_fill_sample_btn.setVisible(has_rows)
        self.dnt_fill_sample_btn.setVisible(has_rows)

        rows = ws_rows if self._matches_workspace_language() and self.glossary_enable_check.isChecked() else []
        dnt_active = self._dnt_entries if self.dnt_enable_check.isChecked() else ()
        stats = compute_glossary_stats(rows, self._glossary_entries, dnt_rules=dnt_active)
        self._stats_by_index = {st.index: st for st in stats}
        self._glossary_translated_hits = {
            st.index: sum(
                1
                for r_idx in st.hit_rows
                if 0 <= r_idx < len(rows) and str(rows[r_idx].get("translated_subtitle") or "").strip()
            )
            for st in stats
        }

        # Compute per-rule DNT hit rows across the active project's subtitles
        self._dnt_hit_rows.clear()
        if ws_rows and self.dnt_enable_check.isChecked():
            non_ignored_sources = [
                (r_idx, str(r.get("corrected_text") or r.get("original_subtitle") or "").strip())
                for r_idx, r in enumerate(ws_rows)
                if str(r.get("review_status") or "").strip() != "ignored"
            ]
            non_ignored_sources = [(r_idx, src) for r_idx, src in non_ignored_sources if src]
            for d_idx, entry in enumerate(self._dnt_entries):
                if not entry.enabled or not entry.pattern.strip():
                    self._dnt_hit_rows[d_idx] = ()
                    continue
                compiled = compile_rule_pattern(
                    entry.pattern, entry.normalized_match_mode(), case_sensitive=entry.case_sensitive
                )
                if compiled is None:
                    self._dnt_hit_rows[d_idx] = ()
                    continue
                hits = tuple(r_idx for r_idx, src in non_ignored_sources if compiled.search(src) is not None)
                self._dnt_hit_rows[d_idx] = hits

        self._validate_all_regexes()
        self._render_glossary_table()
        self._render_dnt_table()
        self._update_summary_caption()
        self._update_glossary_test_preview()
        self._update_dnt_preview()

    def _update_context_counts(self):
        bg_len = len(self.background_edit.toPlainText().strip())
        st_len = len(self.style_edit.toPlainText().strip())
        self.bg_count_label.setText(self.tr(f"{bg_len} 字"))
        self.style_count_label.setText(self.tr(f"{st_len} 字"))

    def _update_extract_prompt_indicator(self):
        has_override = bool(self._ctx and (self._ctx.auto_glossary_prompt_override or "").strip())
        if has_override:
            self.edit_extract_prompt_btn.setText(
                self.tr("提取提示词*") if self._compact else self.tr("提取提示词 · 已改")
            )
            self.edit_extract_prompt_btn.setToolTip(
                self.tr("当前已设置自定义自动提取提示词（点击查看或恢复默认）")
            )
        else:
            self.edit_extract_prompt_btn.setText(self.tr("提取提示词"))
            self.edit_extract_prompt_btn.setToolTip(
                self.tr("当前使用内置提取提示词（点击可查看或自定义）")
            )

    def _update_tab_labels(self, active_g: int, active_d: int):
        g_item = self.pivot.widget("glossary")
        d_item = self.pivot.widget("dnt")
        c_item = self.pivot.widget("context")
        if g_item is not None:
            if not self.glossary_enable_check.isChecked():
                g_text = self.tr("术语表(停用)") if self._compact else self.tr("术语表 · 停用")
            elif active_g > 0:
                g_text = self.tr(f"术语表 ({active_g})")
            else:
                g_text = self.tr("术语表")
            if g_item.text() != g_text:
                g_item.setText(g_text)
                g_item.adjustSize()
        if d_item is not None:
            if not self.dnt_enable_check.isChecked():
                d_text = self.tr("禁翻表(停用)") if self._compact else self.tr("禁翻表 · 停用")
            elif active_d > 0:
                d_text = self.tr(f"禁翻表 ({active_d})")
            else:
                d_text = self.tr("禁翻表")
            if d_item.text() != d_text:
                d_item.setText(d_text)
                d_item.adjustSize()
        if c_item is not None:
            has_ctx_text = bool(
                self.background_edit.toPlainText().strip() or self.style_edit.toPlainText().strip()
            )
            if has_ctx_text:
                c_text = self.tr("背景与风格*") if self._compact else self.tr("背景与风格 · 已设")
            else:
                c_text = self.tr("背景与风格")
            if c_item.text() != c_text:
                c_item.setText(c_text)
                c_item.adjustSize()
        self.pivot.hBoxLayout.activate()
        self.pivot.adjustSize()
        if hasattr(self.pivot, "_adjustIndicatorPos"):
            self.pivot._adjustIndicatorPos()
        self.pivot.update()

    def _update_filter_pills(self):
        total_non_rejected = sum(1 for e in self._glossary_entries if e.normalized_status() != "rejected")
        verified_cnt = sum(1 for e in self._glossary_entries if e.normalized_status() == "user_verified")
        suggested_cnt = sum(1 for e in self._glossary_entries if e.normalized_status() == "model_suggested")
        unfollowed_terms = sum(
            1
            for idx, e in enumerate(self._glossary_entries)
            if e.enabled
            and e.normalized_status() != "rejected"
            and (self._stats_by_index.get(idx) is not None and self._stats_by_index[idx].unfollowed_count > 0)
        )
        enabled_suggested = sum(
            1 for e in self._glossary_entries if e.enabled and e.normalized_status() == "model_suggested"
        )
        if self._compact:
            self.filter_all_btn.setText(self.tr(f"全部 {total_non_rejected}"))
            self.filter_verified_btn.setText(self.tr(f"人工 {verified_cnt}"))
            self.filter_suggested_btn.setText(self.tr(f"自动 {suggested_cnt}"))
            self.filter_unfollowed_btn.setText(self.tr(f"未遵守 {unfollowed_terms}"))
        else:
            self.filter_all_btn.setText(self.tr(f"全部 ({total_non_rejected})"))
            self.filter_verified_btn.setText(self.tr(f"人工确认 ({verified_cnt})"))
            self.filter_suggested_btn.setText(self.tr(f"自动待核对 ({suggested_cnt})"))
            self.filter_unfollowed_btn.setText(self.tr(f"未遵守 ({unfollowed_terms})"))

        self.confirm_all_auto_btn.setVisible(enabled_suggested > 0)
        if enabled_suggested > 0:
            self.confirm_all_auto_btn.setText(
                self.tr(f"全部确认 ({enabled_suggested})") if not self._compact else self.tr(f"确认全部({enabled_suggested})")
            )
        self.glossary_edit_hint.setVisible(not self._compact and enabled_suggested == 0)

    def _update_status_banner(self, *, auto_g: int, unfollowed_total: int):
        dirty = self.has_unsaved_changes()
        ws_rows = self._workspace_rows()
        has_translated = any(str(r.get("translated_subtitle") or "").strip() for r in ws_rows)
        sub_path, vid_path = self._active_paths()
        has_project = bool(sub_path or vid_path)
        current_tab = self.stack.currentIndex()

        if self._show_save_button:
            self.save_btn.setText(self.tr("保存设置 *") if dirty else self.tr("保存设置"))

        self._status_action_kind = ""
        self.status_action_btn.hide()

        if dirty:
            self.scope_status_badge.setText(self.tr("未保存"))
            self.scope_status_badge.set_tone("warning")
            if not self._using_global_scope and self._matches_workspace_language() and has_translated:
                msg = self.tr("有未保存修改，点击「保存设置」生效（保存后会自动检测受影响的已译字幕并提示一键重译）。")
            elif self._using_global_scope:
                msg = self.tr("「全局默认模板」有未保存修改，点击「保存设置」后对未来新项目生效。")
            else:
                msg = self.tr("有未保存修改，请点击右上角「保存设置」后生效。")
            self.scope_status_label.setText(msg)
            self._status_action_kind = "discard"
            self.status_action_btn.setText(self.tr("撤销修改"))
            self.status_action_btn.setToolTip(self.tr("放弃当前未保存编辑，恢复到上次保存的状态"))
            self.status_action_btn.show()
            return

        if self._using_global_scope:
            self.scope_status_badge.setText(self.tr("全局模板"))
            self.scope_status_badge.set_tone("info")
            if has_project:
                self.scope_status_label.setText(
                    self.tr("正在编辑「全局默认模板」——仅作用于新项目，不会修改当前视频；如需修改当前视频请切回项目。")
                )
                self._status_action_kind = "switch_project"
                self.status_action_btn.setText(self.tr("切回当前项目"))
                self.status_action_btn.setToolTip(self.tr("切换到当前加载视频的专属术语与禁翻配置"))
                self.status_action_btn.show()
            else:
                self.scope_status_label.setText(
                    self.tr("当前未加载字幕，正在编辑「全局默认模板」——新导入的未配置项目会自动继承这里的规则。")
                )
            return

        if not self._matches_workspace_language():
            ws_lang = self._default_target_language()
            self.scope_status_badge.setText(self.tr("非当前语言"))
            self.scope_status_badge.set_tone("warning")
            self.scope_status_label.setText(
                self.tr(f"正在编辑「{self._current_language}」术语表；当前字幕译文语言为「{ws_lang}」，命中统计暂不显示。")
            )
            self._status_action_kind = "switch_lang"
            self.status_action_btn.setText(self.tr(f"切回 {ws_lang}"))
            self.status_action_btn.setToolTip(self.tr("切回与当前字幕一致的目标语言，以查看命中统计并触发重译检测"))
            self.status_action_btn.show()
            return

        if current_tab == 0 and not self.glossary_enable_check.isChecked():
            self.scope_status_badge.setText(self.tr("术语表停用"))
            self.scope_status_badge.set_tone("neutral")
            self.scope_status_label.setText(
                self.tr("当前项目的术语表总开关已关闭，翻译时不会应用下方术语，也不会执行自动提取。")
            )
            return

        if current_tab == 1 and not self.dnt_enable_check.isChecked():
            self.scope_status_badge.setText(self.tr("禁翻表停用"))
            self.scope_status_badge.set_tone("neutral")
            self.scope_status_label.setText(
                self.tr("当前项目的禁翻表总开关已关闭，翻译与去句末标点时不会锁定下方内容。")
            )
            return

        if self._ctx is not None and not self._ctx.exists_on_disk and self._ctx.inherited_default:
            self.scope_status_badge.setText(self.tr("继承全局模板"))
            self.scope_status_badge.set_tone("info")
            self.scope_status_label.setText(
                self.tr("当前项目尚未单独保存，正沿用全局默认模板；编辑并保存后将成为本项目的独立配置。")
            )
            return

        if unfollowed_total > 0:
            self.scope_status_badge.setText(self.tr(f"未遵守 {unfollowed_total} 处"))
            self.scope_status_badge.set_tone("danger")
            if current_tab == 0:
                self.scope_status_label.setText(
                    self.tr("部分已译字幕未按「人工确认」术语翻译；可点击下方红色「未遵守 ↗」按钮逐行跳转核对。")
                )
            else:
                self.scope_status_label.setText(
                    self.tr(f"术语表中有 {unfollowed_total} 处已译字幕未按「人工确认」术语翻译，建议切回术语表核对。")
                )
                self._status_action_kind = "switch_glossary_unfollowed"
                self.status_action_btn.setText(self.tr("查看未遵守"))
                self.status_action_btn.setToolTip(self.tr("切回术语表并筛选出未遵守的术语"))
                self.status_action_btn.show()
            return

        if auto_g > 0:
            self.scope_status_badge.setText(self.tr(f"待核对 {auto_g} 条"))
            self.scope_status_badge.set_tone("info")
            if current_tab == 0:
                self.scope_status_label.setText(
                    self.tr("「自动添加」术语目前仅作软参考；核对无误后点击「确认」或「全部确认」可升级为严格遵守告警。")
                )
            else:
                self.scope_status_label.setText(
                    self.tr(f"术语表中有 {auto_g} 条「自动添加」候选词待核对，确认后可升级为严格遵守告警。")
                )
                self._status_action_kind = "switch_glossary_suggested"
                self.status_action_btn.setText(self.tr("前往核对"))
                self.status_action_btn.setToolTip(self.tr("切回术语表查看待核对的自动添加术语"))
                self.status_action_btn.show()
            return

        if ws_rows:
            self.scope_status_badge.setText(self.tr("项目专属"))
            self.scope_status_badge.set_tone("success")
            if has_translated:
                self.scope_status_label.setText(
                    self.tr(f"已关联当前项目 {len(ws_rows)} 条字幕，当前人工术语全部遵守；修改后点击「保存设置」可重译受影响行。")
                )
            else:
                self.scope_status_label.setText(
                    self.tr(f"已关联当前项目 {len(ws_rows)} 条字幕（尚未翻译）；可点「立即提取」先预筛高频专有名词。")
                )
        else:
            self.scope_status_badge.setText(self.tr("项目专属"))
            self.scope_status_badge.set_tone("success")
            self.scope_status_label.setText(
                self.tr("当前编辑的是本项目独立配置（不影响其他项目）；修改后点击「保存设置」生效。")
            )

    def _on_status_action_clicked(self):
        if self._status_action_kind == "discard":
            self._discard_unsaved_changes()
        elif self._status_action_kind == "switch_lang":
            ws_lang = self._default_target_language()
            if self.lang_combo.findText(ws_lang) >= 0:
                self.lang_combo.setCurrentText(ws_lang)
        elif self._status_action_kind == "switch_project":
            if self.scope_combo.count() > 0 and self.scope_combo.itemData(0) == "project":
                self.scope_combo.setCurrentIndex(0)
        elif self._status_action_kind == "switch_glossary_unfollowed":
            self.pivot.setCurrentItem("glossary")
            self._on_tab_changed("glossary")
            self._set_glossary_filter("unfollowed")
        elif self._status_action_kind == "switch_glossary_suggested":
            self.pivot.setCurrentItem("glossary")
            self._on_tab_changed("glossary")
            self._set_glossary_filter("suggested")

    def _discard_unsaved_changes(self):
        keep_lang = self._current_language
        self.reload_context()
        if keep_lang and self.lang_combo.findText(keep_lang) >= 0:
            self.lang_combo.setCurrentText(keep_lang)
        InfoBar.info(
            self.tr("已撤销未保存修改"),
            self.tr("已恢复到上次保存的配置状态。"),
            duration=2500,
            parent=self,
        )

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
        rejected_cnt = sum(1 for e in self._glossary_entries if e.normalized_status() == "rejected")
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
        self.clear_rejected_btn.setVisible(rejected_cnt > 0)
        if rejected_cnt > 0:
            self.clear_rejected_btn.setToolTip(
                self.tr(f"清空 {rejected_cnt} 条已忽略记录，允许下次提取时重新发现这些术语")
            )
        self._update_tab_labels(active_g, active_d)
        self._update_filter_pills()
        self._update_status_banner(auto_g=auto_g, unfollowed_total=unfollowed_total)

    # ------------------------------------------------------------------ Scope & Language Switching

    def _on_scope_changed(self, _index: int):
        if self._loading_ui:
            return
        data = self.scope_combo.currentData()
        if self.has_unsaved_changes():
            answer = QMessageBox.question(
                self, self.tr("有未保存的修改"), self.tr("切换范围会丢弃未保存的修改。要继续吗？"),
                QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel,
            )
            if answer != QMessageBox.Discard:
                with QSignalBlocker(self.scope_combo):
                    self.scope_combo.setCurrentIndex(int(self._using_global_scope))
                self.scope_combo._display_name()
                return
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
        self._glossary_filter = "all"
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == "all")
        self._jump_cursor_by_term.clear()
        self._jump_hit_cursor_by_term.clear()
        self.glossary_search.clear()
        self.refresh_stats_only()

    def _on_tab_changed(self, route_key: str):
        mapping = {"glossary": 0, "dnt": 1, "context": 2}
        self.stack.setCurrentIndex(mapping.get(route_key, 0))
        self._update_summary_caption()

    def _on_glossary_toggle_changed(self):
        enabled = self.glossary_enable_check.isChecked()
        self.auto_glossary_check.setEnabled(enabled)
        self._update_glossary_test_preview()
        self._update_summary_caption()
        if not self._loading_ui:
            self._stats_timer.start()

    def _on_auto_glossary_toggle_changed(self):
        if not self._loading_ui:
            self._update_summary_caption()

    def _on_dnt_toggle_changed(self):
        self._update_dnt_preview()
        self._update_glossary_test_preview()
        self._update_summary_caption()
        if not self._loading_ui:
            self._stats_timer.start()

    def _on_context_text_changed(self):
        self._update_context_counts()
        if not self._loading_ui:
            self._update_summary_caption()

    def _on_show_rejected_changed(self):
        if self.show_rejected_check.isChecked() and self._glossary_filter != "all":
            self._set_glossary_filter("all")
            return
        self._render_glossary_table()

    def _set_glossary_filter(self, filter_key: str):
        self._glossary_filter = filter_key if filter_key in self._filter_buttons else "all"
        for key, btn in self._filter_buttons.items():
            # clicked (not toggled) drives _set_glossary_filter; letting toggled emit updates SoftToggleButton style
            btn.setChecked(key == self._glossary_filter)
        self._render_glossary_table()

    def _confirm_all_suggested(self):
        count = 0
        for entry in self._glossary_entries:
            if entry.enabled and entry.normalized_status() == "model_suggested":
                entry.status = "user_verified"
                count += 1
        if count:
            self.refresh_stats_only()
            InfoBar.success(
                self.tr("已批量确认"),
                self.tr(f"已确认 {count} 条术语，点击「保存设置」后生效。"),
                duration=3500,
                parent=self,
            )

    # ------------------------------------------------------------------ Glossary Table Rendering & Actions

    def _render_glossary_table(self):
        self._loading_ui = True
        try:
            query = self.glossary_search.text().strip().lower()
            show_rejected = self.show_rejected_check.isChecked()
            active_filter = self._glossary_filter
            visible_indices: List[int] = []
            for idx, entry in enumerate(self._glossary_entries):
                status = entry.normalized_status()
                if active_filter == "all":
                    if status == "rejected" and not show_rejected:
                        continue
                elif active_filter == "verified":
                    if status != "user_verified":
                        continue
                elif active_filter == "suggested":
                    if status != "model_suggested":
                        continue
                elif active_filter == "unfollowed":
                    stat = self._stats_by_index.get(idx)
                    if status == "rejected" or not entry.enabled or not (stat and stat.unfollowed_count > 0):
                        continue
                if query:
                    hay = f"{entry.source} {entry.target} {entry.effective_note()}".lower()
                    if query not in hay:
                        continue
                visible_indices.append(idx)

            table = self.glossary_table
            self._glossary_empty.setVisible(not visible_indices)
            if query or active_filter != "all":
                self._glossary_empty.setText(
                    self.tr("当前筛选条件下没有匹配的术语\n可点击上方「全部」或清空搜索框查看完整列表")
                )
            elif self._using_global_scope:
                self._glossary_empty.setText(
                    self.tr("全局默认模板暂无术语\n点击「添加术语」或「批量粘贴」，新导入项目将自动继承")
                )
            else:
                self._glossary_empty.setText(
                    self.tr("暂无术语\n可点击「立即提取」自动扫描当前字幕，或点击「添加术语」/「批量粘贴」手动录入")
                )

            for col, width in enumerate((78, 56, 108, 46) if self._compact else (106, 90, 174, 192), 4):
                table.setColumnWidth(col, width)
            table.horizontalHeaderItem(4).setText(self.tr("匹配") if self._compact else self.tr("匹配方式"))
            table.horizontalHeaderItem(6).setText(self.tr("命中/未遵守") if self._compact else self.tr("命中 / 未遵守"))

            ws_rows = self._workspace_rows()
            has_ws_rows = bool(ws_rows)
            matches_lang = self._matches_workspace_language()
            glossary_on = self.glossary_enable_check.isChecked()
            muted_css = rgba_css(DesignTokens.text_muted())
            danger_pal = DesignTokens.semantic("danger")
            warn_pal = DesignTokens.semantic("warning")
            ok_pal = DesignTokens.semantic("success")
            info_pal = DesignTokens.semantic("info")

            self._clear_table_rows(self.glossary_table)
            self.glossary_table.setRowCount(len(visible_indices))
            for visual_row, real_idx in enumerate(visible_indices):
                entry = self._glossary_entries[real_idx]
                status = entry.normalized_status()
                invalid_msg = self._invalid_glossary_rows.get(real_idx, "")

                # Col 0: Enabled
                cb_wrap = QWidget()
                cb = CheckBox(cb_wrap)
                cb.setChecked(bool(entry.enabled) and status != "rejected")
                cb.setEnabled(status != "rejected")
                cb.setToolTip(
                    self.tr("已忽略条目需先点击「恢复」才能重新启用")
                    if status == "rejected"
                    else self.tr("取消勾选可暂时停用该术语而不删除")
                )
                cb.stateChanged.connect(
                    lambda state, i=real_idx: self._set_glossary_enabled(i, state == Qt.Checked)
                )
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
                if invalid_msg:
                    src_item.setForeground(danger_pal["text"])
                    src_item.setToolTip(self.tr(f"规则无效：{invalid_msg}"))
                elif status == "rejected" or not entry.enabled:
                    muted_fg = DesignTokens.text_muted()
                    for it in (src_item, tgt_item, note_item):
                        it.setForeground(muted_fg)
                    src_item.setToolTip(entry.source)
                else:
                    src_item.setToolTip(self.tr(f"{entry.source}（双击编辑）") if entry.source else self.tr("双击填写原文"))
                tgt_item.setToolTip(self.tr(f"{entry.target}（双击编辑）") if entry.target else self.tr("双击填写期望译文"))
                if entry.effective_note():
                    note_item.setToolTip(entry.effective_note())
                self.glossary_table.setItem(visual_row, 1, src_item)
                self.glossary_table.setItem(visual_row, 2, tgt_item)
                self.glossary_table.setItem(visual_row, 3, note_item)

                # Col 4: Match mode
                mode_combo = ComboBox()
                mode_combo.addItems(["普通" if self._compact else "普通文本", "正则"])
                mode_combo.setCurrentIndex(int(entry.normalized_match_mode() == "regex"))
                mode_combo.setFixedHeight(26)
                mode_combo.setToolTip(
                    self.tr("正则模式：按正则表达式匹配原文变体")
                    if entry.normalized_match_mode() == "regex"
                    else self.tr("普通文本：按字面精准匹配")
                )
                mode_combo.currentTextChanged.connect(
                    lambda txt, i=real_idx: self._set_glossary_match_mode(i, txt)
                )
                self.glossary_table.setCellWidget(visual_row, 4, mode_combo)

                # Col 5: Source status pill badge (direct QLabel so cellWidget(row, 5).text() stays exact)
                label, tone, badge_tip = {
                    "user_verified": (
                        "人工确认",
                        "success",
                        self.tr("人工确认：翻译时严格遵循，若译文未使用指定译文会在右侧标出「未遵守」红标。"),
                    ),
                    "model_suggested": (
                        "自动添加",
                        "info",
                        self.tr("自动添加：AI 扫描发现的候选词，目前仅作软参考，不触发严格告警；双击修改或点击「确认」可升级为人工确认。"),
                    ),
                    "rejected": (
                        "已忽略",
                        "muted",
                        self.tr("已忽略：翻译时停用，且阻止「自动添加」再次把该词加回；点击「恢复」可重新启用。"),
                    ),
                }[status]
                pal = DesignTokens.semantic(tone)
                badge = CaptionLabel(label if not self._compact or status == "rejected" else label[:2])
                badge.setAlignment(Qt.AlignCenter)
                badge.setToolTip(badge_tip)
                badge.setStyleSheet(
                    f"QLabel {{ color: {pal['text'].name()}; background: {rgba_css(pal['bg'])};"
                    f" border: 1px solid {rgba_css(pal['border'])}; border-radius: 9px;"
                    f" margin: 6px 4px; padding: 0px 4px; font-size: 11px; font-weight: 600; }}"
                )
                table.setCellWidget(visual_row, 5, badge)

                # Col 6: Hit / Compliance clickable widget
                stat = self._stats_by_index.get(real_idx)
                hit_cnt = stat.hit_count if stat else 0
                miss_cnt = stat.unfollowed_count if stat else 0
                translated_hits = self._glossary_translated_hits.get(real_idx, 0)
                stat_wrap = QWidget()
                stat_lay = QHBoxLayout(stat_wrap)
                stat_lay.setContentsMargins(4, 2, 4, 2)
                stat_lay.setSpacing(4)
                stat_lay.setAlignment(Qt.AlignCenter)

                inactive_reason = None
                inactive_tip = ""
                if self._using_global_scope:
                    inactive_reason = "—" if self._compact else self.tr("模板不统计")
                    inactive_tip = self.tr("全局默认模板未绑定具体字幕，切换到「当前项目」后自动统计命中情况")
                elif not matches_lang:
                    inactive_reason = "—" if self._compact else self.tr("非当前语言")
                    inactive_tip = self.tr(f"当前字幕译文语言为「{self._default_target_language()}」，切回后显示命中统计")
                elif not has_ws_rows:
                    inactive_reason = "—" if self._compact else self.tr("未加载字幕")
                    inactive_tip = self.tr("在主页加载字幕项目后自动统计各术语命中与遵守情况")
                elif not glossary_on:
                    inactive_reason = "—" if self._compact else self.tr("总开关已关")
                    inactive_tip = self.tr("已关闭「启用术语表」，翻译时不会应用术语")
                elif status == "rejected":
                    inactive_reason = "—" if self._compact else self.tr("已忽略")
                    inactive_tip = self.tr("已忽略的术语不参与匹配统计")
                elif not entry.enabled:
                    inactive_reason = "—" if self._compact else self.tr("已停用")
                    inactive_tip = self.tr("勾选左侧「启用」后立即参与命中统计")

                if inactive_reason is not None:
                    dim_lbl = CaptionLabel(inactive_reason, stat_wrap)
                    dim_lbl.setAlignment(Qt.AlignCenter)
                    dim_lbl.setToolTip(inactive_tip)
                    dim_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
                    stat_lay.addWidget(dim_lbl)
                elif hit_cnt == 0:
                    zero_lbl = CaptionLabel("0" if self._compact else self.tr("未出现"), stat_wrap)
                    zero_lbl.setAlignment(Qt.AlignCenter)
                    zero_lbl.setToolTip(self.tr("当前项目字幕原文中暂未匹配到该术语"))
                    zero_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
                    stat_lay.addWidget(zero_lbl)
                elif miss_cnt > 0:
                    hit_btn = TransparentPushButton(str(hit_cnt) if self._compact else self.tr(f"命中 {hit_cnt}"), stat_wrap)
                    hit_btn.setFixedHeight(24)
                    hit_btn.setStyleSheet(
                        f"QPushButton {{ border: none; border-radius: 5px; padding: 0 4px; color: {rgba_css(DesignTokens.text_secondary())}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(DesignTokens.surface_hover())}; }}"
                    )
                    hit_btn.setToolTip(self.tr(f"原文共命中 {hit_cnt} 行，点击可依次跳转到命中行查看"))
                    hit_btn.clicked.connect(lambda _=False, i=real_idx: self._jump_next_hit(i))
                    stat_lay.addWidget(hit_btn)

                    caption = f"/ {miss_cnt} ↗" if self._compact else self.tr(f"未遵守 {miss_cnt} ↗")
                    jump_btn = TransparentPushButton(caption, stat_wrap)
                    jump_btn.setFixedHeight(24)
                    alert = danger_pal if status == "user_verified" else warn_pal
                    jump_btn.setStyleSheet(
                        "QPushButton { border: none; border-radius: 5px; padding: 0 5px; font-weight: 600;"
                        f" color: {alert['text'].name()}; background: {rgba_css(alert['bg'])}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(alert['bg_hover'])}; }}"
                    )
                    jump_btn.setToolTip(
                        self.tr("点击直接定位到未遵守该人工术语的字幕行（重复点击依次跳转）")
                        if status == "user_verified"
                        else self.tr("有译文未使用该自动建议词（自动添加仅作软参考，点「确认」后启用严格告警；点击可跳转查看）")
                    )
                    jump_btn.clicked.connect(lambda _=False, i=real_idx: self._jump_next_unfollowed(i))
                    stat_lay.addWidget(jump_btn)
                elif translated_hits == 0:
                    pending_text = f"{hit_cnt} 待译" if self._compact else self.tr(f"命中 {hit_cnt} · 待译")
                    pending_btn = TransparentPushButton(pending_text, stat_wrap)
                    pending_btn.setFixedHeight(24)
                    pending_btn.setStyleSheet(
                        "QPushButton { border: none; border-radius: 5px; padding: 0 5px;"
                        f" color: {info_pal['text'].name()}; background: {rgba_css(info_pal['bg'])}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(info_pal['bg_hover'])}; }}"
                    )
                    pending_btn.setToolTip(
                        self.tr(f"原文命中 {hit_cnt} 行，尚未翻译；点击可跳转查看原文，翻译后将自动检查遵守情况")
                    )
                    pending_btn.clicked.connect(lambda _=False, i=real_idx: self._jump_next_hit(i))
                    stat_lay.addWidget(pending_btn)
                else:
                    ok_text = f"{hit_cnt} ✓" if self._compact else self.tr(f"命中 {hit_cnt} · 已遵守")
                    ok_btn = TransparentPushButton(ok_text, stat_wrap)
                    ok_btn.setFixedHeight(24)
                    ok_btn.setStyleSheet(
                        "QPushButton { border: none; border-radius: 5px; padding: 0 5px; font-weight: 600;"
                        f" color: {ok_pal['text'].name()}; background: {rgba_css(ok_pal['bg'])}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(ok_pal['bg_hover'])}; }}"
                    )
                    ok_btn.setToolTip(
                        self.tr(f"原文命中 {hit_cnt} 行（已译 {translated_hits} 行全部遵守指定译文）；点击可跳转查看")
                    )
                    ok_btn.clicked.connect(lambda _=False, i=real_idx: self._jump_next_hit(i))
                    stat_lay.addWidget(ok_btn)
                self.glossary_table.setCellWidget(visual_row, 6, stat_wrap)

                # Col 7: Actions
                if self._compact:
                    more = TransparentToolButton(FIF.MORE)
                    more.setToolTip(self.tr("术语操作（确认 / 转禁翻 / 删除）"))
                    more.clicked.connect(lambda _, i=real_idx, btn=more: self._term_actions(i, btn))
                    self.glossary_table.setCellWidget(visual_row, 7, more)
                    self.glossary_table.setRowHeight(visual_row, 38)
                    continue
                act_wrap = QWidget()
                act_lay = QHBoxLayout(act_wrap)
                act_lay.setContentsMargins(4, 2, 4, 2)
                act_lay.setSpacing(4)
                if status == "model_suggested":
                    confirm_btn = TransparentPushButton(self.tr("确认"), act_wrap)
                    confirm_btn.setFixedHeight(24)
                    confirm_btn.setStyleSheet(
                        "QPushButton { border: none; border-radius: 5px; padding: 0 6px; font-weight: 600;"
                        f" color: {ok_pal['text'].name()}; background: {rgba_css(ok_pal['bg'])}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(ok_pal['bg_hover'])}; }}"
                    )
                    confirm_btn.setToolTip(self.tr("升级为「人工确认」术语（启用译后严格遵守告警）"))
                    confirm_btn.clicked.connect(lambda _=False, i=real_idx: self._confirm_glossary_entry(i))
                    act_lay.addWidget(confirm_btn)
                elif status == "rejected":
                    restore_btn = TransparentPushButton(self.tr("恢复"), act_wrap)
                    restore_btn.setFixedHeight(24)
                    restore_btn.setToolTip(self.tr("恢复为已启用的「人工确认」术语"))
                    restore_btn.clicked.connect(lambda _=False, i=real_idx: self._confirm_glossary_entry(i))
                    act_lay.addWidget(restore_btn)
                if status != "rejected":
                    move_btn = TransparentPushButton(self.tr("转禁翻"), act_wrap)
                    move_btn.setFixedHeight(24)
                    move_btn.setToolTip(self.tr("移入禁翻表（原文原样保留不翻译，且不再自动加入术语表）"))
                    move_btn.clicked.connect(lambda _=False, i=real_idx: self._move_glossary_to_dnt(i))
                    act_lay.addWidget(move_btn)
                del_btn = TransparentPushButton(self.tr("彻底删除") if status == "rejected" else self.tr("删除"), act_wrap)
                del_btn.setFixedHeight(24)
                del_btn.setToolTip(
                    self.tr("彻底移除这条已忽略记录（下次自动提取可重新发现）")
                    if status == "rejected"
                    else self.tr("移入「已忽略」列表（停用并阻止自动提取再次加回）")
                )
                del_btn.clicked.connect(lambda _=False, i=real_idx: self._delete_glossary_entry(i))
                act_lay.addWidget(del_btn)
                self.glossary_table.setCellWidget(visual_row, 7, act_wrap)
                self.glossary_table.setRowHeight(visual_row, 38)
        finally:
            self._loading_ui = False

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
            add(self.tr("恢复为人工术语") if status == "rejected" else self.tr("确认为人工术语"), self._confirm_glossary_entry)
        if status != "rejected":
            add(self.tr("移入禁翻表（原样保留）"), self._move_glossary_to_dnt)
        add(self.tr("彻底删除") if status == "rejected" else self.tr("删除（移入已忽略）"), self._delete_glossary_entry)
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
        self._update_summary_caption()
        self._stats_timer.start()

    def _set_glossary_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].enabled = bool(enabled)
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _set_glossary_match_mode(self, idx: int, label: str):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].match_mode = _match_mode_from_label(label)
            self._validate_all_regexes()
            self._update_glossary_test_preview()
            self._update_summary_caption()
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
        moved_label = entry.source.strip()
        patterns = entry.aliases or (moved_label,)
        if not moved_label or not self.dnt_enable_check.isChecked():
            InfoBar.warning(self.tr("未转入禁翻表"), self.tr("请先填写原文并启用禁翻表。"),
                            duration=3500, parent=self)
            return
        if any(not d.enabled and d.pattern in patterns and d.normalized_match_mode() == entry.normalized_match_mode()
               for d in self._dnt_entries):
            InfoBar.warning(self.tr("未转入禁翻表"), self.tr("已有同名禁翻规则被停用，请先核对并启用该规则。"),
                            duration=3500, parent=self)
            return
        for pattern in patterns:
            if pattern and not any(d.pattern == pattern and d.match_mode == entry.match_mode for d in self._dnt_entries):
                self._dnt_entries.append(DoNotTranslateEntry(
                    pattern=pattern, note=entry.effective_note() or "从术语表移入",
                    match_mode=entry.normalized_match_mode(),
                ))
        entry.status = "rejected"
        entry.enabled = False
        self.refresh_stats_only()
        if moved_label:
            InfoBar.info(
                self.tr("已转入禁翻表"),
                self.tr(f"「{moved_label}」已加入「禁翻表」原样保留，原术语已移入已忽略（点击「保存设置」生效）。"),
                duration=3500,
                parent=self,
            )

    def _delete_glossary_entry(self, idx: int):
        if not (0 <= idx < len(self._glossary_entries)):
            return
        entry = self._glossary_entries[idx]
        if entry.source.strip() and entry.normalized_status() != "rejected":
            # Confirmation changes status, not the user's intent when subsequently deleting it.
            term_name = entry.source.strip()
            entry.status = "rejected"
            entry.enabled = False
            self.refresh_stats_only()
            if not self.show_rejected_check.isChecked():
                InfoBar.info(
                    self.tr("已移入「已忽略」"),
                    self.tr(f"「{term_name}」已停用且不会再被自动提取加回；勾选「显示已忽略」可随时恢复。"),
                    duration=3200,
                    parent=self,
                )
            return
        self._glossary_entries.pop(idx)
        self.refresh_stats_only()

    def _clear_rejected_entries(self):
        before = len(self._glossary_entries)
        self._glossary_entries = [
            e for e in self._glossary_entries if e.normalized_status() != "rejected"
        ]
        removed = before - len(self._glossary_entries)
        if removed:
            self.refresh_stats_only()
            InfoBar.info(
                self.tr("已清空忽略记录"),
                self.tr(f"已彻底清除 {removed} 条已忽略记录（下次自动提取可重新发现这些术语）。"),
                duration=3000,
                parent=self,
            )

    def _add_empty_glossary_row(self):
        self.glossary_search.clear()
        if self._glossary_filter != "all":
            self._set_glossary_filter("all")
        self._glossary_entries.append(
            GlossaryEntry(source="", target="", note="", status="user_verified", match_mode="literal", enabled=True)
        )
        self._render_glossary_table()
        self._update_summary_caption()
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
            InfoBar.success(self.tr("批量添加完成"), self.tr(f"已添加 {count} 条术语（记得点击「保存设置」生效）"), duration=3000, parent=self)

    def _jump_next_unfollowed(self, real_idx: int):
        stat = self._stats_by_index.get(real_idx)
        if not stat or not stat.unfollowed_rows:
            return
        cursor = self._jump_cursor_by_term.get(real_idx, 0) % len(stat.unfollowed_rows)
        row_index = stat.unfollowed_rows[cursor]
        self._jump_cursor_by_term[real_idx] = (cursor + 1) % len(stat.unfollowed_rows)
        label = f"{stat.source} -> {stat.target}"
        self.locate_row_requested.emit(row_index, label)

    def _jump_next_hit(self, real_idx: int):
        stat = self._stats_by_index.get(real_idx)
        if not stat or not stat.hit_rows:
            return
        cursor = self._jump_hit_cursor_by_term.get(real_idx, 0) % len(stat.hit_rows)
        row_index = stat.hit_rows[cursor]
        self._jump_hit_cursor_by_term[real_idx] = (cursor + 1) % len(stat.hit_rows)
        label = self.tr(f"命中术语：{stat.source} -> {stat.target}")
        self.locate_row_requested.emit(row_index, label)

    def _jump_next_dnt_hit(self, dnt_idx: int):
        rows = self._dnt_hit_rows.get(dnt_idx) or ()
        if not rows or not (0 <= dnt_idx < len(self._dnt_entries)):
            return
        cursor = self._jump_cursor_by_dnt.get(dnt_idx, 0) % len(rows)
        row_index = rows[cursor]
        self._jump_cursor_by_dnt[dnt_idx] = (cursor + 1) % len(rows)
        label = self.tr(f"命中禁翻：{self._dnt_entries[dnt_idx].pattern}")
        self.locate_row_requested.emit(row_index, label)

    # ------------------------------------------------------------------ DNT Table Rendering & Actions

    def _render_dnt_table(self):
        self._loading_ui = True
        try:
            self._dnt_empty.setVisible(not self._dnt_entries)
            table = self.dnt_table
            for col, width in enumerate((78, 56, 72, 52) if self._compact else (106, 82, 114, 68), 3):
                table.setColumnWidth(col, width)
            table.horizontalHeaderItem(3).setText(self.tr("匹配") if self._compact else self.tr("匹配方式"))
            table.horizontalHeaderItem(4).setText(self.tr("大小写") if self._compact else self.tr("区分大小写"))
            table.horizontalHeaderItem(5).setText(self.tr("命中") if self._compact else self.tr("命中字幕"))

            ws_rows = self._workspace_rows()
            total_ws = len(ws_rows)
            dnt_on = self.dnt_enable_check.isChecked()
            muted_css = rgba_css(DesignTokens.text_muted())
            danger_pal = DesignTokens.semantic("danger")
            warn_pal = DesignTokens.semantic("warning")
            info_pal = DesignTokens.semantic("info")

            self._clear_table_rows(table)
            table.setRowCount(len(self._dnt_entries))
            for idx, entry in enumerate(self._dnt_entries):
                invalid_msg = self._invalid_dnt_rows.get(idx, "")

                # Col 0: Enabled
                cb_wrap = QWidget()
                cb = CheckBox(cb_wrap)
                cb.setChecked(bool(entry.enabled))
                cb.setToolTip(self.tr("取消勾选可暂时停用该禁翻规则"))
                cb.stateChanged.connect(lambda state, i=idx: self._set_dnt_enabled(i, state == Qt.Checked))
                cb_lay = QHBoxLayout(cb_wrap)
                cb_lay.setContentsMargins(6, 0, 0, 0)
                cb_lay.setAlignment(Qt.AlignCenter)
                cb_lay.addWidget(cb)
                table.setCellWidget(idx, 0, cb_wrap)

                # Col 1-2: Pattern, Note
                pat_item = QTableWidgetItem(entry.pattern)
                pat_item.setData(Qt.UserRole, idx)
                note_item = QTableWidgetItem(entry.note or "")
                note_item.setData(Qt.UserRole, idx)
                if invalid_msg:
                    pat_item.setForeground(danger_pal["text"])
                    pat_item.setToolTip(self.tr(f"规则无效：{invalid_msg}"))
                elif not entry.enabled:
                    muted_fg = DesignTokens.text_muted()
                    pat_item.setForeground(muted_fg)
                    note_item.setForeground(muted_fg)
                else:
                    pat_item.setToolTip(self.tr(f"{entry.pattern}（双击编辑）") if entry.pattern else self.tr("双击输入原样保留内容"))
                table.setItem(idx, 1, pat_item)
                table.setItem(idx, 2, note_item)

                # Col 3: Match Mode
                mode_combo = ComboBox()
                mode_combo.addItems(["普通" if self._compact else "普通文本", "正则"])
                mode_combo.setCurrentIndex(int(entry.normalized_match_mode() == "regex"))
                mode_combo.setFixedHeight(26)
                mode_combo.currentTextChanged.connect(lambda txt, i=idx: self._set_dnt_mode(i, txt))
                table.setCellWidget(idx, 3, mode_combo)

                # Col 4: Case Sensitive
                cs_wrap = QWidget()
                cs_cb = CheckBox(cs_wrap)
                cs_cb.setFixedWidth(22)
                cs_cb.setChecked(bool(entry.case_sensitive))
                cs_cb.setToolTip(self.tr("勾选后严格区分英文大小写"))
                cs_cb.stateChanged.connect(lambda state, i=idx: self._set_dnt_case(i, state == Qt.Checked))
                cs_lay = QHBoxLayout(cs_wrap)
                cs_lay.setContentsMargins(0, 0, 0, 0)
                cs_lay.setAlignment(Qt.AlignCenter)
                cs_lay.addWidget(cs_cb)
                table.setCellWidget(idx, 4, cs_wrap)

                # Col 5: Subtitle Hit Count
                hit_rows = self._dnt_hit_rows.get(idx, ())
                hit_wrap = QWidget()
                hit_lay = QHBoxLayout(hit_wrap)
                hit_lay.setContentsMargins(4, 2, 4, 2)
                hit_lay.setAlignment(Qt.AlignCenter)
                if self._using_global_scope or not total_ws or not dnt_on or not entry.enabled:
                    dim_txt = "—" if self._compact else (
                        self.tr("模板不统计") if self._using_global_scope
                        else (self.tr("未加载") if not total_ws else self.tr("已停用"))
                    )
                    dim_lbl = CaptionLabel(dim_txt, hit_wrap)
                    dim_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
                    hit_lay.addWidget(dim_lbl)
                elif not hit_rows:
                    z_lbl = CaptionLabel("0" if self._compact else self.tr("未出现"), hit_wrap)
                    z_lbl.setToolTip(self.tr("当前项目字幕原文中暂未匹配到该禁翻规则"))
                    z_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
                    hit_lay.addWidget(z_lbl)
                else:
                    hit_cnt = len(hit_rows)
                    is_broad_regex = (
                        entry.normalized_match_mode() == "regex"
                        and hit_cnt >= 5
                        and total_ws > 0
                        and (hit_cnt / total_ws) >= 0.5
                    )
                    pal = warn_pal if is_broad_regex else info_pal
                    btn_txt = f"{hit_cnt} ↗" if self._compact else self.tr(f"命中 {hit_cnt} 行 ↗")
                    hit_btn = TransparentPushButton(btn_txt, hit_wrap)
                    hit_btn.setFixedHeight(24)
                    hit_btn.setStyleSheet(
                        "QPushButton { border: none; border-radius: 5px; padding: 0 5px; font-weight: 600;"
                        f" color: {pal['text'].name()}; background: {rgba_css(pal['bg'])}; }}"
                        f"QPushButton:hover {{ background: {rgba_css(pal['bg_hover'])}; }}"
                    )
                    hit_btn.setToolTip(
                        self.tr(f"注意：该正则命中了 {hit_cnt}/{total_ws} 行字幕，请确认规则未过于宽泛！点击可依次跳转查看")
                        if is_broad_regex
                        else self.tr(f"当前字幕中有 {hit_cnt} 行会触发此禁翻保护（点击可依次跳转到对应字幕行）")
                    )
                    hit_btn.clicked.connect(lambda _=False, i=idx: self._jump_next_dnt_hit(i))
                    hit_lay.addWidget(hit_btn)
                table.setCellWidget(idx, 5, hit_wrap)

                # Col 6: Delete
                del_btn = TransparentPushButton(self.tr("删除"))
                del_btn.setFixedHeight(24)
                del_btn.setToolTip(self.tr("移除这条禁翻规则"))
                del_btn.clicked.connect(lambda _=False, i=idx: self._delete_dnt_entry(i))
                table.setCellWidget(idx, 6, del_btn)
                table.setRowHeight(idx, 38)
        finally:
            self._loading_ui = False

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
        self._update_glossary_test_preview()
        self._update_summary_caption()
        self._stats_timer.start()

    def _set_dnt_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].enabled = bool(enabled)
            self._update_dnt_preview()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _set_dnt_mode(self, idx: int, label: str):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].match_mode = _match_mode_from_label(label)
            self._validate_all_regexes()
            self._update_dnt_preview()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _set_dnt_case(self, idx: int, case_sensitive: bool):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].case_sensitive = bool(case_sensitive)
            self._update_dnt_preview()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _delete_dnt_entry(self, idx: int):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries.pop(idx)
            self._jump_cursor_by_dnt.clear()
            self.refresh_stats_only()

    def _add_empty_dnt_row(self):
        self._dnt_entries.append(DoNotTranslateEntry(pattern="", note="", match_mode="literal", case_sensitive=True, enabled=True))
        self._render_dnt_table()
        self._update_summary_caption()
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
            self.refresh_stats_only()
            InfoBar.success(self.tr("批量添加完成"), self.tr(f"已添加 {count} 条禁翻项（记得点击「保存设置」生效）"), duration=3000, parent=self)

    # ------------------------------------------------------------------ Regex Validation & Live Previews

    def _validate_all_regexes(self, *, all_languages=False) -> Tuple[bool, str]:
        self._invalid_glossary_rows.clear()
        g_err = ""
        for idx, e in enumerate(self._glossary_entries):
            if not e.enabled or e.normalized_status() == "rejected" or not e.source.strip():
                continue
            ok, msg = validate_match_pattern(e.source, e.normalized_match_mode())
            if not ok:
                self._invalid_glossary_rows[idx] = msg
                if not g_err:
                    g_err = f"术语第 {idx + 1} 行「{e.source}」无效：{msg}"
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

        self._invalid_dnt_rows.clear()
        d_err = ""
        for idx, e in enumerate(self._dnt_entries):
            if not e.enabled or not e.pattern.strip():
                continue
            ok, msg = validate_match_pattern(e.pattern, e.normalized_match_mode(), case_sensitive=e.case_sensitive)
            if not ok:
                self._invalid_dnt_rows[idx] = msg
                if not d_err:
                    d_err = f"禁翻第 {idx + 1} 行「{e.pattern}」无效：{msg}"
        self.dnt_validation_label.setText(d_err)
        self.dnt_validation_label.setVisible(bool(d_err))

        if g_err:
            return False, g_err
        if d_err:
            return False, d_err
        return True, ""

    def _fill_glossary_test_sample(self):
        ws_rows = self._workspace_rows()
        if not ws_rows:
            return
        # Prefer a subtitle row that actually hits an enabled glossary entry
        for st in self._stats_by_index.values():
            if st.hit_rows and 0 <= st.hit_rows[0] < len(ws_rows):
                row = ws_rows[st.hit_rows[0]]
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.glossary_test_input.setText(txt)
                    return
        for row in ws_rows:
            if str(row.get("review_status") or "").strip() != "ignored":
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.glossary_test_input.setText(txt)
                    return

    def _fill_dnt_preview_sample(self):
        ws_rows = self._workspace_rows()
        if not ws_rows:
            return
        for hit_rows in self._dnt_hit_rows.values():
            if hit_rows and 0 <= hit_rows[0] < len(ws_rows):
                row = ws_rows[hit_rows[0]]
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.dnt_preview_input.setText(txt)
                    return
        for row in ws_rows:
            if str(row.get("review_status") or "").strip() != "ignored":
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.dnt_preview_input.setText(txt)
                    return

    def _update_glossary_test_preview(self):
        sample = self.glossary_test_input.text().strip()
        secondary = rgba_css(DesignTokens.text_secondary())
        ok_txt = DesignTokens.semantic("success")["text"].name()
        warn_txt = DesignTokens.semantic("warning")["text"].name()
        self.glossary_test_result.show()
        if not sample:
            self.glossary_test_result.setStyleSheet(f"color: {secondary};")
            self.glossary_test_result.setText(
                self.tr("提示：输入一句字幕即可实时验证命中的术语；若句子同时命中禁翻表，会提示禁翻优先锁定的片段。")
            )
            return
        if not self.glossary_enable_check.isChecked():
            self.glossary_test_result.setStyleSheet(f"color: {warn_txt};")
            self.glossary_test_result.setText(self.tr("术语表总开关已关闭，翻译时不会应用任何术语。"))
            return
        dnt_rules = self._dnt_entries if self.dnt_enable_check.isChecked() else ()
        dnt_spans = find_dnt_spans(sample, dnt_rules) if dnt_rules else []
        matched = match_glossary_for_texts([sample], self._glossary_entries, dnt_rules=dnt_rules, include_suggested=True)
        raw_matched = (
            match_glossary_for_texts([sample], self._glossary_entries, dnt_rules=(), include_suggested=True)
            if dnt_spans
            else matched
        )
        matched_keys = {(m.source, m.target) for m in matched}
        shadowed = [m for m in raw_matched if (m.source, m.target) not in matched_keys]

        lines: List[str] = []
        if matched:
            parts = []
            for m in matched[:5]:
                tag = self.tr("人工") if m.status == "user_verified" else self.tr("自动")
                parts.append(f"{m.source} → {m.target}（{tag}）")
            summary = "；".join(parts)
            if len(matched) > 5:
                summary += self.tr(f" 等共 {len(matched)} 条")
            lines.append(self.tr(f"命中术语：{summary}"))
        else:
            lines.append(self.tr("未命中任何启用术语"))

        if dnt_spans:
            locked = "、".join(f"「{sp.text}」" for sp in dnt_spans[:5])
            if shadowed:
                sh_str = "、".join(m.source for m in shadowed[:4])
                lines.append(self.tr(f"禁翻优先锁定：{locked}（已跳过被锁定的术语：{sh_str}）"))
            else:
                lines.append(self.tr(f"同时触发禁翻原样保留：{locked}"))

        self.glossary_test_result.setStyleSheet(f"color: {ok_txt if matched else secondary};")
        self.glossary_test_result.setText("\n".join(lines))

    def _update_dnt_preview(self):
        sample = self.dnt_preview_input.text()
        secondary = rgba_css(DesignTokens.text_secondary())
        ok_txt = DesignTokens.semantic("success")["text"].name()
        warn_txt = DesignTokens.semantic("warning")["text"].name()
        if not sample.strip():
            self.dnt_preview_output.setStyleSheet(f"color: {secondary};")
            self.dnt_preview_output.setText(
                self.tr("提示：禁翻表优先级高于术语表；使用正则表达式时建议先在此测试，确认只锁住目标片段而非整句。")
            )
            return
        if not self.dnt_enable_check.isChecked():
            self.dnt_preview_output.setStyleSheet(f"color: {warn_txt};")
            self.dnt_preview_output.setText(self.tr("禁翻表总开关已关闭，翻译时不会锁定任何片段。"))
            return
        mask = mask_texts_for_dnt({"0": sample}, self._dnt_entries)
        if not mask.has_protections:
            self.dnt_preview_output.setStyleSheet(f"color: {secondary};")
            self.dnt_preview_output.setText(self.tr("未命中任何启用中的禁翻规则"))
            return
        bindings = mask.bindings_by_row.get("0", ())
        raw_spans = "、".join(f"「{b.raw_text}」" for b in bindings[:6])
        if len(bindings) > 6:
            raw_spans += self.tr(f" 等 {len(bindings)} 处")
        trimmed = trim_subtitle_ending_protected(sample, self._dnt_entries)
        self.dnt_preview_output.setStyleSheet(f"color: {ok_txt};")
        self.dnt_preview_output.setText(
            self.tr(
                f"已锁定原样保留：{raw_spans}\n"
                f"翻译时发给 AI 的临时占位符：{mask.masked_texts['0']}（译后自动还原，不会残留占位符）\n"
                f"开启「去除句末标点」后：{trimmed}"
            )
        )

    # ------------------------------------------------------------------ Auto Extraction

    def _open_extraction_prompt_dialog(self):
        if self._ctx is None:
            return
        dlg = ExtractionPromptDialog(self._ctx.auto_glossary_prompt_override, parent=self.window())
        if dlg.exec_():
            self._ctx.auto_glossary_prompt_override = dlg.get_override_prompt()
            self._update_extract_prompt_indicator()
            self._update_summary_caption()
            InfoBar.info(
                self.tr("提取提示词已更新"),
                self.tr("点击右上角「保存设置」后持久生效"),
                duration=2500,
                parent=self,
            )

    def _extraction_scope(self):
        return (
            self._ctx.project_id if self._ctx else None,
            self._using_global_scope, self._current_language,
            getattr(self.workspace, "project_generation", None), self._active_paths(),
        )

    def _cancel_extraction(self):
        if self._extract_thread is not None and self._extract_thread.isRunning():
            self.cancel_extract_btn.setEnabled(False)
            self.extract_status_label.setText(self.tr("正在取消术语提取，请稍候…"))
            self._extract_thread.stop()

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
        self.cancel_extract_btn.setEnabled(True)
        self.extract_status_label.setText(
            self.tr(f"正在扫描 {len(texts)} 条字幕，提取人名与专有名词…")
        )
        self.glossary_guide_label.hide()
        self.extract_busy_bar.start()
        self.extract_progress_card.show()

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
        if status == "failed":
            self._on_extract_error(self.tr("提取请求失败，请检查模型配置和运行日志后重试。"))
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
        InfoBar.success(
            self.tr("自动提取完成"),
            self.tr(f"新增 {added} 条候选术语（标为「自动添加」），核对无误后点击右上角「保存设置」。"),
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
        self.glossary_guide_label.show()
        self.extract_busy_bar.stop()
        self.extract_progress_card.hide()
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
        InfoBar.success(
            self.tr("导入成功"),
            self.tr(f"已导入术语 {g_cnt} 条、禁翻项 {d_cnt} 条（请点击右上角「保存设置」写入当前配置）。"),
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
        self._update_context_counts()
        self._update_summary_caption()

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

        if (self.workspace is not None and not self._using_global_scope
                and self._active_paths() == self._loaded_paths):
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

        save_target = self.tr("全局默认模板") if self._using_global_scope else f"「{self._ctx.project_label}」"
        InfoBar.success(
            self.tr("已保存"),
            self.tr(f"术语与禁翻配置已保存到{save_target}（版本 r{self._ctx.context_revision}）"),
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
        self.glossary_guide_label.show()
        self.extract_busy_bar.stop()
        self.extract_progress_card.hide()
