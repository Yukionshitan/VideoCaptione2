# -*- coding: utf-8 -*-
"""Structured prompt, glossary, and do-not-translate editor dialog bound to ProjectTranslationContext or global defaults."""

from __future__ import annotations

from dataclasses import replace
import re

from PyQt5.QtWidgets import QHBoxLayout, QLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    FluentIcon as FIF,
    InfoBar,
    MessageBoxBase,
    ScrollArea,
    TextEdit,
    TransparentPushButton,
)

from app.common.config import cfg
from app.components.page_style import (
    DesignTokens,
    RADIUS_MD,
    SemanticBadge,
    SurfaceCard,
    rgba_css,
)
from app.core.subtitle_processor.translation_context import (
    ProjectTranslationContext,
    load_default_context,
    save_default_context,
    format_dnt_lines,
    format_glossary_lines,
    normalize_glossary_language,
    parse_dnt_lines,
    parse_glossary_lines,
)

_PROMPT_SECTIONS = (
    ("background", "【作品背景与人物】"),
    ("glossary", "【专有名词与易错词】"),
    ("style", "【翻译要求】"),
)
_GLOSSARY_LINE_RE = re.compile(r"(?:->|→|=>|=|＝)")


def parse_structured_prompt(text: str) -> tuple[str, str, str]:
    """Parse structured prompt markers back into (background, glossary, style)."""
    raw = (text or "").strip()
    if not raw:
        return "", "", ""
    headers = {marker: key for key, marker in _PROMPT_SECTIONS}
    buckets = {"background": [], "glossary": [], "style": []}
    current = None
    found_marker = False
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped in headers:
            current = headers[stripped]
            found_marker = True
            continue
        if current is not None:
            buckets[current].append(line)
        else:
            buckets["background"].append(line)
    if found_marker:
        return (
            "\n".join(buckets["background"]).strip(),
            "\n".join(buckets["glossary"]).strip(),
            "\n".join(buckets["style"]).strip(),
        )
    non_empty = [line.strip() for line in raw.splitlines() if line.strip()]
    if non_empty and all(_GLOSSARY_LINE_RE.search(line) for line in non_empty):
        return "", raw, ""
    return raw, "", ""


def format_structured_prompt(background: str, glossary: str, style: str) -> str:
    """Format non-empty sections into a clean prompt string for the LLM."""
    parts = []
    values = {
        "background": (background or "").strip(),
        "glossary": (glossary or "").strip(),
        "style": (style or "").strip(),
    }
    for key, marker in _PROMPT_SECTIONS:
        if values[key]:
            parts.append(f"{marker}\n{values[key]}")
    return "\n\n".join(parts)


class _PromptForm(QWidget):
    def heightForWidth(self, width):
        # Let edits shrink before scrolling, while keeping wrapped captions readable.
        return self.layout().minimumHeightForWidth(width)


class _PromptScrollArea(ScrollArea):
    def sizeHint(self):
        size = super().sizeHint()
        if self.widget() is not None:
            size.setHeight(self.widget().sizeHint().height())
        return size


class PromptDialog(MessageBoxBase):
    def __init__(self, parent=None, *, subtitle_path=None, video_path=None, target_language: str = ""):
        super().__init__(parent)
        self._subtitle_path = subtitle_path
        self._video_path = video_path
        self._target_language = normalize_glossary_language(target_language or cfg.target_language.value) or "简体中文"
        self._project_ctx = None
        self._project_ctx_path = None
        self._loaded_revision = None
        self.open_workbench_requested = False
        self.setup_ui()
        self.setWindowTitle(self.tr("文稿与术语提示"))

    def setup_ui(self):
        title_row = QHBoxLayout()
        self.titleLabel = BodyLabel(self.tr("文稿、术语与禁翻快速设置"), self)
        title_row.addWidget(self.titleLabel)
        title_row.addStretch(1)
        win = self.parentWidget().window() if self.parentWidget() is not None else None
        if win is not None and hasattr(win, "open_glossary_page"):
            self.open_workbench_btn = TransparentPushButton(
                FIF.DICTIONARY, self.tr("打开完整术语表工作台 →"), self
            )
            self.open_workbench_btn.setFixedHeight(26)
            self.open_workbench_btn.clicked.connect(self._jump_to_workbench)
            title_row.addWidget(self.open_workbench_btn)

        dnt_text = ""
        glossary_enabled = True
        auto_glossary_enabled = True
        dnt_enabled = True

        is_project = bool(self._subtitle_path or self._video_path)
        if is_project:
            ctx, self._project_ctx_path = ProjectTranslationContext.load(self._subtitle_path, self._video_path)
            self._project_ctx = ctx
        else:
            ctx = load_default_context()
        self._editing_context = ctx
        self._loaded_revision = ctx.context_revision
        if ctx.has_context:
            background, style = ctx.background, ctx.style_notes
            glossary = format_glossary_lines([
                e for e in ctx.glossary_for_language(self._target_language) if self._plain_term(e)
            ])
            dnt_text = format_dnt_lines([d for d in ctx.do_not_translate if self._plain_dnt(d)])
            glossary_enabled = ctx.glossary_enabled
            auto_glossary_enabled = ctx.auto_glossary_enabled
            dnt_enabled = ctx.do_not_translate_enabled
        else:
            background, glossary, style = parse_structured_prompt(cfg.custom_prompt_text.value)
        self._initial_glossary, self._initial_dnt = glossary, dnt_text
        scope = ctx.project_label if is_project else self.tr("全局默认模板")
        hidden_g = 0
        hidden_d = 0
        if ctx.has_context:
            hidden_g = sum(
                1
                for e in ctx.glossary_for_language(self._target_language)
                if not self._plain_term(e) and e.normalized_status() != "rejected"
            )
            hidden_d = sum(1 for d in ctx.do_not_translate if not self._plain_dnt(d))

        hidden_parts = []
        if hidden_g:
            hidden_parts.append(f"{hidden_g} 条自动添加/正则/停用术语")
        if hidden_d:
            hidden_parts.append(f"{hidden_d} 条高级/停用禁翻规则")
        if hidden_parts:
            scope_detail = self.tr(
                f"{scope} · {self._target_language}\n"
                f"另有 {'、'.join(hidden_parts)} 未在此展开（保存时会自动保留，可在「完整术语表工作台」查看管理）。"
            )
        else:
            scope_detail = self.tr(
                f"{scope} · {self._target_language} — 快速编辑已启用的普通文本条目；"
                "自动提取、命中统计与正则测试请在「完整术语表工作台」操作。"
            )

        scope_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        scope_lay = QHBoxLayout(scope_card)
        scope_lay.setContentsMargins(10, 8, 10, 8)
        scope_lay.setSpacing(8)
        if not is_project:
            badge_text, badge_tone = self.tr("全局模板"), "info"
        elif not ctx.exists_on_disk and ctx.inherited_default:
            badge_text, badge_tone = self.tr("继承全局"), "info"
        else:
            badge_text, badge_tone = self.tr("项目专属"), "success"
        self.scope_badge = SemanticBadge(badge_text, scope_card, tone=badge_tone)
        self.scope_caption = CaptionLabel(scope_detail, scope_card)
        self.scope_caption.setWordWrap(True)
        self.scope_caption.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")
        scope_lay.addWidget(self.scope_badge)
        scope_lay.addWidget(self.scope_caption, 1)

        toggle_row = QHBoxLayout()
        toggle_row.setSpacing(14)
        self.glossary_enable_check = CheckBox(self.tr("启用术语表"), self)
        self.glossary_enable_check.setChecked(glossary_enabled)
        self.glossary_enable_check.setToolTip(self.tr("关闭后，翻译当前目标语言时不会应用术语表"))
        self.auto_glossary_check = CheckBox(self.tr("翻译前自动添加术语"), self)
        self.auto_glossary_check.setChecked(auto_glossary_enabled)
        self.auto_glossary_check.setToolTip(
            self.tr("翻译前自动扫描字幕中的高频人名与专有名词并补充到术语表（不会覆盖人工条目）")
        )
        self.dnt_enable_check = CheckBox(self.tr("启用禁翻表"), self)
        self.dnt_enable_check.setChecked(dnt_enabled)
        self.dnt_enable_check.setToolTip(self.tr("开启后，禁翻表中的文本将原样锁死不被翻译或去标点，优先级高于术语表"))
        toggle_row.addWidget(self.glossary_enable_check)
        toggle_row.addWidget(self.auto_glossary_check)
        toggle_row.addWidget(self.dnt_enable_check)
        toggle_row.addStretch(1)

        bg_header = QHBoxLayout()
        bg_header.addWidget(CaptionLabel(self.tr("1. 作品背景与人物关系（可选，1–3 句话，各语言共享）"), self))
        bg_header.addStretch(1)
        self.clear_all_btn = TransparentPushButton(FIF.DELETE, self.tr("清空快录内容"), self)
        self.clear_all_btn.setFixedHeight(26)
        self.clear_all_btn.clicked.connect(self._clear_all)
        bg_header.addWidget(self.clear_all_btn)

        self.background_edit = TextEdit(self)
        self.background_edit.setPlaceholderText(
            self.tr("例如：日本漫改剧情片，男主被称作“宅男（オタク）”，女主叫“黑田（黒田）”，两人在房间聊漫画《破灭之刃》。")
        )
        self.background_edit.setPlainText(background)
        self.background_edit.setMinimumWidth(520)
        self.background_edit.setMinimumHeight(60)
        self.background_edit.setMaximumHeight(80)

        glossary_label = CaptionLabel(
            self.tr("2. 人工术语（按当前目标语言保存；每行一条，支持 原词 → 译文 或 角色役 = 声优）"),
            self,
        )
        self.glossary_edit = TextEdit(self)
        self.glossary_edit.setPlaceholderText(
            self.tr("示例：\n破滅の刃 -> 破灭之刃\n黒田 -> 黑田同学\n如月千早(きさらぎちはや)役 = 今井麻美(いまいあさみ)")
        )
        self.glossary_edit.setPlainText(glossary)
        self.glossary_edit.setMinimumWidth(520)
        self.glossary_edit.setMinimumHeight(90)
        self.glossary_edit.setMaximumHeight(115)

        dnt_label = CaptionLabel(
            self.tr("3. 禁翻表（各语言共享，原样保留不翻译；每行一条普通文本，优先级高于术语表）"),
            self,
        )
        self.dnt_edit = TextEdit(self)
        self.dnt_edit.setPlaceholderText(
            self.tr("示例：\nProject SEKAI\nU.S.A.\nCo., Ltd.")
        )
        self.dnt_edit.setPlainText(dnt_text)
        self.dnt_edit.setMinimumWidth(520)
        self.dnt_edit.setMinimumHeight(60)
        self.dnt_edit.setMaximumHeight(75)

        style_label = CaptionLabel(self.tr("4. 翻译风格与特殊要求（可选，各语言共享）"), self)
        self.style_edit = TextEdit(self)
        self.style_edit.setPlaceholderText(
            self.tr("示例：保持自然口语，保留问答方向与语气，不添加译注。")
        )
        self.style_edit.setPlainText(style)
        self.style_edit.setMinimumWidth(520)
        self.style_edit.setMinimumHeight(54)
        self.style_edit.setMaximumHeight(68)

        # Compatibility alias for callers expecting text_edit
        self.text_edit = self.glossary_edit

        self.viewLayout.addLayout(title_row)
        self.form_scroll = _PromptScrollArea(self)
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setFrameShape(ScrollArea.NoFrame)
        self.form_scroll.setMinimumWidth(536)
        self.form_scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        form = _PromptForm()
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(0, 0, 4, 0)
        form_layout.setSpacing(7)
        form_layout.setSizeConstraint(QLayout.SetMinimumSize)
        form_layout.addWidget(scope_card)
        form_layout.addLayout(toggle_row)
        form_layout.addLayout(bg_header)
        form_layout.addWidget(self.background_edit)
        form_layout.addWidget(glossary_label)
        form_layout.addWidget(self.glossary_edit)
        form_layout.addWidget(dnt_label)
        form_layout.addWidget(self.dnt_edit)
        form_layout.addWidget(style_label)
        form_layout.addWidget(self.style_edit)
        self.form_scroll.setWidget(form)
        self.viewLayout.addWidget(self.form_scroll, 1)
        self.widget.setMinimumWidth(584)
        self.viewLayout.setSpacing(7)

        self.yesButton.setText(self.tr("确定"))
        self.cancelButton.setText(self.tr("取消"))

    def _jump_to_workbench(self):
        self.open_workbench_requested = True
        self.reject()
        win = self.parentWidget().window() if self.parentWidget() is not None else None
        if win is not None and hasattr(win, "open_glossary_page"):
            win.open_glossary_page()

    def _clear_all(self):
        self.background_edit.clear()
        self.glossary_edit.clear()
        self.dnt_edit.clear()
        self.style_edit.clear()

    def get_prompt(self):
        if self._project_ctx is not None:
            return self._project_ctx.compile_prompt_text(self._target_language)
        return format_structured_prompt(
            self.background_edit.toPlainText(),
            self.glossary_edit.toPlainText(),
            self.style_edit.toPlainText(),
        )

    def validate(self) -> bool:
        try:
            self.save_prompt()
        except Exception as error:
            InfoBar.error(self.tr("保存文稿提示失败"), str(error), duration=8000, parent=self)
            return False
        return True

    @staticmethod
    def _plain_term(entry):
        return (entry.enabled and entry.normalized_status() == "user_verified"
                and entry.normalized_match_mode() == "literal" and not entry.aliases
                and not _GLOSSARY_LINE_RE.search(entry.source) and not entry.source.startswith(("-", "*", "•")))

    @staticmethod
    def _plain_dnt(entry):
        return entry.enabled and entry.normalized_match_mode() == "literal" and entry.pattern == entry.pattern.strip()

    def save_prompt(self):
        ctx = self._editing_context
        ctx.background = self.background_edit.toPlainText().strip()
        ctx.style_notes = self.style_edit.toPlainText().strip()
        ctx.glossary_enabled = self.glossary_enable_check.isChecked()
        ctx.auto_glossary_enabled = self.auto_glossary_check.isChecked()
        ctx.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        ctx.target_language = self._target_language
        lines = self.glossary_edit.toPlainText()
        dnt_lines = self.dnt_edit.toPlainText()

        # Keep unrepresented rules and metadata. An untouched text field never
        # round-trips through the lossy quick-entry syntax.
        if not ctx.has_context or lines != self._initial_glossary:
            old = ctx.glossary_for_language(self._target_language)
            editable = {e.source: e for e in old if self._plain_term(e)}
            parsed = parse_glossary_lines(lines)
            sources = {e.source for e in parsed}
            merged = [replace(editable[e.source], target=e.target) if e.source in editable else e for e in parsed]
            for e in old:
                if not self._plain_term(e):
                    if e.normalized_match_mode() != "literal" or e.source not in sources:
                        merged.append(e)
                elif e.source not in sources:
                    merged.append(replace(e, status="rejected", enabled=False))
            ctx.set_glossary_for_language(self._target_language, merged)
        if not ctx.has_context or dnt_lines != self._initial_dnt:
            parsed = parse_dnt_lines(dnt_lines)
            kept = {d.pattern for d in parsed}
            known = {d.pattern for d in ctx.do_not_translate if self._plain_dnt(d)}
            ctx.do_not_translate = [
                d for d in ctx.do_not_translate if not self._plain_dnt(d) or d.pattern in kept
            ] + [d for d in parsed if d.pattern not in known]

        if self._project_ctx_path is not None:
            ctx.save(self._project_ctx_path, expected_revision=self._loaded_revision)
        else:
            save_default_context(ctx)
            previous = cfg.custom_prompt_text.value
            try:
                cfg.set(cfg.custom_prompt_text, self.get_prompt())
            except OSError:
                cfg.set(cfg.custom_prompt_text, previous, save=False)
                raise
        self._loaded_revision = ctx.context_revision
        self._initial_glossary, self._initial_dnt = lines, dnt_lines
