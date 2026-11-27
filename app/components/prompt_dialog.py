# -*- coding: utf-8 -*-
"""Structured prompt editor dialog bound to ProjectTranslationContext or global defaults."""

from __future__ import annotations

import re

from PyQt5.QtWidgets import QHBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIcon as FIF,
    InfoBar,
    MessageBoxBase,
    TextEdit,
    TransparentPushButton,
)

from app.common.config import cfg
from app.core.subtitle_processor.translation_context import (
    ProjectTranslationContext,
    format_glossary_lines,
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


class PromptDialog(MessageBoxBase):
    def __init__(self, parent=None, *, subtitle_path=None, video_path=None):
        super().__init__(parent)
        self._subtitle_path = subtitle_path
        self._video_path = video_path
        self._project_ctx = None
        self._project_ctx_path = None
        self.setup_ui()
        self.setWindowTitle(self.tr("文稿提示"))

    def setup_ui(self):
        self.titleLabel = BodyLabel(self.tr("文稿与专名提示（用于校对同音词和统一译名）"), self)

        if self._subtitle_path or self._video_path:
            ctx, ctx_path = ProjectTranslationContext.load(self._subtitle_path, self._video_path)
            self._project_ctx = ctx
            self._project_ctx_path = ctx_path
            if ctx.exists_on_disk:
                background = ctx.background
                glossary = format_glossary_lines(ctx.glossary, only_verified=True)
                style = ctx.style_notes
            else:
                background, glossary, style = parse_structured_prompt(cfg.custom_prompt_text.value)
            verified_count = (
                len(ctx.verified_glossary()) if ctx.exists_on_disk else len(parse_glossary_lines(glossary))
            )
            scope_text = self.tr(
                f"当前绑定项目：{ctx.project_label}（仅对本项目生效，不串用至其他视频 · 已确认术语 {verified_count} 条）"
            )
        else:
            background, glossary, style = parse_structured_prompt(cfg.custom_prompt_text.value)
            scope_text = self.tr("当前未加载字幕，编辑内容将保存为全局默认模板")

        self.scope_caption = CaptionLabel(scope_text, self)

        bg_header = QHBoxLayout()
        bg_header.addWidget(CaptionLabel(self.tr("1. 作品背景与人物关系（可选，1–3 句话）"), self))
        bg_header.addStretch(1)
        self.clear_all_btn = TransparentPushButton(FIF.DELETE, self.tr("清空全部"), self)
        self.clear_all_btn.setFixedHeight(26)
        self.clear_all_btn.clicked.connect(self._clear_all)
        bg_header.addWidget(self.clear_all_btn)

        self.background_edit = TextEdit(self)
        self.background_edit.setPlaceholderText(
            self.tr("例如：日本漫改剧情片，男主被称作“宅男（オタク）”，女主叫“黑田（黒田）”，两人在房间聊漫画《破灭之刃》。")
        )
        self.background_edit.setPlainText(background)
        self.background_edit.setMinimumWidth(480)
        self.background_edit.setFixedHeight(95)

        glossary_label = CaptionLabel(
            self.tr("2. 专有名词 / 角色—声优对照表（每行一条，支持 原词 -> 中文 或 角色役 = 声优，保存即标记为已确认）"),
            self,
        )
        self.glossary_edit = TextEdit(self)
        self.glossary_edit.setPlaceholderText(
            self.tr("示例：\n破滅の刃 -> 破灭之刃\n黒田 -> 黑田同学\n如月千早(きさらぎちはや)役 = 今井麻美(いまいあさみ)")
        )
        self.glossary_edit.setPlainText(glossary)
        self.glossary_edit.setMinimumWidth(480)
        self.glossary_edit.setFixedHeight(135)

        style_label = CaptionLabel(self.tr("3. 翻译风格与特殊要求（可选）"), self)
        self.style_edit = TextEdit(self)
        self.style_edit.setPlaceholderText(
            self.tr("示例：保持自然口语，保留问答方向与语气，不添加译注。")
        )
        self.style_edit.setPlainText(style)
        self.style_edit.setMinimumWidth(480)
        self.style_edit.setFixedHeight(75)

        # Compatibility alias for callers expecting text_edit
        self.text_edit = self.glossary_edit

        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.scope_caption)
        self.viewLayout.addLayout(bg_header)
        self.viewLayout.addWidget(self.background_edit)
        self.viewLayout.addWidget(glossary_label)
        self.viewLayout.addWidget(self.glossary_edit)
        self.viewLayout.addWidget(style_label)
        self.viewLayout.addWidget(self.style_edit)
        self.viewLayout.setSpacing(8)

        self.yesButton.setText(self.tr("确定"))
        self.cancelButton.setText(self.tr("取消"))

    def _clear_all(self):
        self.background_edit.clear()
        self.glossary_edit.clear()
        self.style_edit.clear()

    def get_prompt(self):
        if self._project_ctx is not None:
            ctx = ProjectTranslationContext(
                project_id=self._project_ctx.project_id,
                project_label=self._project_ctx.project_label,
                media_fingerprint=self._project_ctx.media_fingerprint,
                background=self.background_edit.toPlainText().strip(),
                style_notes=self.style_edit.toPlainText().strip(),
                glossary=parse_glossary_lines(
                    self.glossary_edit.toPlainText(), default_status="user_verified"
                ),
            )
            return ctx.compile_prompt_text()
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

    def save_prompt(self):
        if self._project_ctx is not None and self._project_ctx_path is not None:
            self._project_ctx.background = self.background_edit.toPlainText().strip()
            self._project_ctx.style_notes = self.style_edit.toPlainText().strip()
            # Preserve non-verified historical suggestions/rejections while replacing user_verified entries
            non_verified = [
                e for e in self._project_ctx.glossary if e.normalized_status() != "user_verified"
            ]
            verified = parse_glossary_lines(
                self.glossary_edit.toPlainText(), default_status="user_verified"
            )
            self._project_ctx.glossary = verified + non_verified
            self._project_ctx.save(self._project_ctx_path)
            return
        prompt_text = self.get_prompt()
        previous = cfg.custom_prompt_text.value
        try:
            cfg.set(cfg.custom_prompt_text, prompt_text)
        except OSError:
            # QConfig updates the in-memory value before writing it to disk.
            cfg.set(cfg.custom_prompt_text, previous, save=False)
            raise
