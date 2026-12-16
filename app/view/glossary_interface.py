# -*- coding: utf-8 -*-
"""Dedicated left-sidebar Glossary & Do-Not-Translate workbench page."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from app.components.glossary_workbench import GlossaryWorkbenchWidget
from app.components.page_style import (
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
            self.tr("术语按目标语言保存，禁翻内容在各语言间共享。"),
            self,
        )
        layout.addWidget(self.page_header)

        self.workbench = GlossaryWorkbenchWidget(
            workspace=workspace,
            show_save_button=True,
            parent=self,
        )
        self.workbench.locate_row_requested.connect(self.locate_row_requested.emit)
        self.workbench.retranslate_rows_requested.connect(self.retranslate_rows_requested.emit)
        layout.addWidget(self.workbench, 1)

        apply_page_font(self)

    def refresh(self):
        self.workbench.reload_context()

    def closeEvent(self, event):
        self.workbench.stop_background_tasks()
        super().closeEvent(event)
