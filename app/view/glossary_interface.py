# -*- coding: utf-8 -*-
"""Dedicated left-sidebar Glossary & Do-Not-Translate workbench page."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QVBoxLayout, QWidget
from qfluentwidgets import FluentIcon as FIF, TransparentPushButton

from app.components.glossary_workbench import GlossaryWorkbenchWidget
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    FONT_STYLE,
    PAGE_MARGINS,
    PAGE_SPACING,
    PageHeader,
    apply_page_font,
)
from app.core.subtitle_workspace import SubtitleWorkspace


class GlossaryInterface(QWidget):
    """Top-level sidebar page for managing project-scoped glossary, DNT rules, and hit stats."""

    locate_row_requested = pyqtSignal(int, str)   # 0-based row_index, term_label
    retranslate_rows_requested = pyqtSignal(list) # list[int]

    def __init__(self, workspace: Optional[SubtitleWorkspace] = None, parent=None):
        super().__init__(parent)
        self.setObjectName("GlossaryInterface")
        self.setWindowTitle(self.tr("术语表与禁翻表"))
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(FONT_STYLE)

        self.workspace = workspace

        layout = QVBoxLayout(self)
        layout.setContentsMargins(*PAGE_MARGINS)
        layout.setSpacing(PAGE_SPACING)

        self.page_header = PageHeader(
            self.tr("术语表与禁翻表"),
            self.tr("管理固定译法、原样保留片段与背景风格；术语按目标语言独立保存，禁翻表与背景在各语言间共享。"),
            self,
        )
        self.preview_prompt_btn = TransparentPushButton(FIF.VIEW, self.tr("预览提示词"), self.page_header)
        self.preview_prompt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.preview_prompt_btn.setToolTip(self.tr("查看当前配置最终会发给 AI 的基础提示词与生效规则概览"))
        self.help_btn = TransparentPushButton(FIF.HELP, self.tr("使用说明"), self.page_header)
        self.help_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.help_btn.setToolTip(self.tr("快速了解术语表、禁翻表、人工确认/自动添加以及生效时机"))
        self.page_header.actions.addWidget(self.preview_prompt_btn)
        self.page_header.actions.addWidget(self.help_btn)
        layout.addWidget(self.page_header)

        self.workbench = GlossaryWorkbenchWidget(
            workspace=workspace,
            show_save_button=True,
            parent=self,
        )
        self.preview_prompt_btn.clicked.connect(self.workbench.open_prompt_preview)
        self.help_btn.clicked.connect(self.workbench.open_help_dialog)
        self.workbench.locate_row_requested.connect(self.locate_row_requested.emit)
        self.workbench.retranslate_rows_requested.connect(self.retranslate_rows_requested.emit)
        layout.addWidget(self.workbench, 1)

        apply_page_font(self)

    def refresh(self):
        # Project switches reload via workspace signals. Keep drafts and jump cursors on return.
        self.workbench.refresh_on_return()

    def closeEvent(self, event):
        self.workbench.stop_background_tasks()
        super().closeEvent(event)
