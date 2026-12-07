"""Shared find, timeline and export controls for the subtitle editors."""

import re

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QDialog, QFormLayout, QHBoxLayout, QInputDialog, QMessageBox, QShortcut
from qfluentwidgets import CaptionLabel, ComboBox, LineEdit, InfoBar, PushButton

from app.common.config import cfg
from app.core.bk_asr.gap_verifier import WHISPER_OUTRO_RE
from app.core.bk_asr.hallucination_audit import shares_verification_span
from app.core.subtitle_processor.review_assistant import _OVERLONG_GREETING_RE


class SubtitleFindDialog(QDialog):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.setWindowTitle(self.tr("查找、替换和定位字幕"))
        self.setMinimumWidth(400)
        layout = QFormLayout(self)
        self.find_text = LineEdit(self)
        self.replace_text = LineEdit(self)
        self.scope = ComboBox(self)
        self.scope.addItem(self.tr("原文和译文"), userData=(2, 3))
        self.scope.addItem(self.tr("仅原文"), userData=(2,))
        self.scope.addItem(self.tr("仅译文"), userData=(3,))
        self.jump_text = LineEdit(self)
        self.jump_text.setPlaceholderText(self.tr("行号或时间，例如 120 或 01:02:30.500"))
        self.feedback = CaptionLabel("", self)
        layout.addRow(self.tr("查找"), self.find_text)
        layout.addRow(self.tr("替换为"), self.replace_text)
        layout.addRow(self.tr("范围"), self.scope)
        actions = QHBoxLayout()
        find_button = PushButton(self.tr("找下一处"), self)
        find_button.clicked.connect(self.find_next)
        replace_button = PushButton(self.tr("全部替换"), self)
        replace_button.clicked.connect(self.replace_all)
        actions.addWidget(find_button)
        actions.addWidget(replace_button)
        layout.addRow(actions)
        locate = PushButton(self.tr("跳转"), self)
        locate.clicked.connect(self.jump_to)
        layout.addRow(locate, self.jump_text)
        layout.addRow(self.feedback)
        self.find_text.returnPressed.connect(self.find_next)
        self.jump_text.returnPressed.connect(self.jump_to)

    def _matches(self):
        text = self.find_text.text()
        if not text:
            return None, []
        pattern = re.compile(re.escape(text), re.IGNORECASE)
        keys = {2: "original_subtitle", 3: "translated_subtitle"}
        matches = [(row, column) for row, values in enumerate(self.view.model._data.values())
                   for column in self.scope.currentData() if pattern.search(values.get(keys[column]) or "")]
        return pattern, matches

    def _select(self, row, column):
        table = self.view.subtitle_table
        if table.isHidden() and hasattr(self.view, "_toggle_subtitle_table_visible"):
            self.view._toggle_subtitle_table_visible()
        index = self.view.model.index(row, column)
        table.setCurrentIndex(index)
        table.scrollTo(index)

    def find_next(self):
        _, matches = self._matches()
        if not matches:
            self.feedback.setText(self.tr("找不到匹配的字幕"))
            return
        index = self.view.subtitle_table.currentIndex()
        row, column = next((item for item in matches if item > (index.row(), index.column())), matches[0])
        self._select(row, column)
        self.feedback.setText(self.tr("第 {0} 行 · 共 {1} 处命中").format(row + 1, len(matches)))

    def replace_all(self):
        pattern, matches = self._matches()
        if not matches or self.view.workspace.is_processing:
            return
        ok = QMessageBox.question(
            self, self.tr("全部替换"), self.tr("替换 {0} 个匹配的字幕单元格？").format(len(matches)),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if ok == QMessageBox.Yes:
            count = self.view.edit_service.replace_subtitle_text(pattern, self.replace_text.text(), self.scope.currentData())
            self.feedback.setText(self.tr("已替换 {0} 处 · Ctrl+Z 可撤销").format(count))

    def jump_to(self):
        value = self.jump_text.text().strip()
        rows = list(self.view.model._data.values())
        row = -1
        if value.isdecimal():
            row = int(value) - 1
        else:
            match = re.fullmatch(r"(?:(\d+):)?([0-5]?\d):([0-5]\d)(?:[.,](\d{1,3}))?", value)
            if match and rows:
                hours, minutes, seconds, fraction = match.groups()
                time_ms = ((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000
                time_ms += int((fraction or "").ljust(3, "0"))
                ordered = sorted(enumerate(rows), key=lambda entry: entry[1]["start_time"])
                row = next(
                    (i for i, item in ordered if item["start_time"] <= time_ms < item["end_time"]),
                    -1,
                )
                if row < 0:
                    row = next((i for i, item in ordered if item["start_time"] > time_ms), ordered[-1][0])
        if 0 <= row < len(rows):
            self._select(row, 2)
            self.feedback.setText(self.tr("已跳到第 {0} 行").format(row + 1))
        else:
            self.feedback.setText(self.tr("请输入有效行号或时间"))


def bind_subtitle_edit_shortcuts(view):
    def show_find():
        view._commit_subtitle_editor()
        dialog = getattr(view, "_find_dialog", None)
        if dialog is None:
            dialog = view._find_dialog = SubtitleFindDialog(view)
            view.workspace.project_about_to_change.connect(dialog.close)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.find_text.setFocus()
        dialog.find_text.selectAll()

    def undo_edit():
        if view.workspace.is_processing:
            return
        view._commit_subtitle_editor()
        if not view.edit_service.undo_last_edit():
            InfoBar.info(view.tr("没有可撤销的字幕修改"), "", duration=1800, parent=view)

    view.find_subtitle_shortcut = QShortcut(QKeySequence.Find, view)
    view.find_subtitle_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    view.find_subtitle_shortcut.activated.connect(show_find)
    view.undo_subtitle_shortcut = QShortcut(QKeySequence.Undo, view)
    view.undo_subtitle_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    view.undo_subtitle_shortcut.activated.connect(undo_edit)


def prompt_shift_subtitle_rows(view, rows):
    if view.workspace.is_processing or not rows:
        return
    view._commit_subtitle_editor()
    seconds, accepted = QInputDialog.getDouble(
        view, view.tr("平移字幕时间轴"), view.tr("平移秒数（正数推后，负数提前）"),
        0, -86400, 86400, 3,
    )
    if accepted and seconds:
        try:
            shifted = view.edit_service.shift_rows(rows, round(seconds * 1000))
        except ValueError as error:
            InfoBar.warning(view.tr("时间未修改"), str(error), duration=3500, parent=view)
        else:
            InfoBar.success(view.tr("时间轴已平移"), view.tr("{0} 行 · Ctrl+Z 可撤销").format(shifted),
                            duration=2300, parent=view)


def confirm_batch_subtitle_delete(view, rows):
    count = len(set(rows))
    return count <= 1 or QMessageBox.question(
        view, view.tr("删除多行字幕"),
        view.tr("删除 {0} 行？删除后可按 Ctrl+Z 撤销。").format(count),
        QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
    ) == QMessageBox.Yes


def _unresolved_high_risk_rows(view) -> list[int]:
    """Return active non-frozen row indices with unresolved verification divergence or residual hallucination."""
    data = getattr(getattr(view, "model", None), "_data", None) or {}
    if not data:
        return []
    workspace = getattr(view, "workspace", None)
    regions = ()
    if workspace is not None and hasattr(workspace, "project_service"):
        try:
            regions = workspace.project_service.verification_regions() or ()
        except Exception:
            regions = ()
    dismissed = getattr(workspace, "dismissed_review_ids", set()) if workspace is not None else set()

    risky: set[int] = set()
    for region in regions:
        region_id = f"verifier:region-{region.start_ms}-{region.end_ms}"
        if region_id in dismissed or any(str(k).startswith(f"{region_id}@") for k in dismissed):
            continue
        for key, seg in data.items():
            if not key.isdigit():
                continue
            status = seg.get("review_status")
            if status in ("ignored", "frozen") or seg.get("edit_origin") == "user_edited":
                continue
            start = int(seg.get("start_time", 0))
            end = int(seg.get("end_time", start))
            if shares_verification_span(start, end, region.start_ms, region.end_ms):
                risky.add(int(key) - 1)

    for key, seg in data.items():
        if not key.isdigit():
            continue
        status = seg.get("review_status")
        if status in ("ignored", "frozen") or seg.get("edit_origin") == "user_edited":
            continue
        orig = (seg.get("original_subtitle") or "").strip()
        if not orig:
            continue
        start = int(seg.get("start_time", 0))
        end = int(seg.get("end_time", start))
        dur_ms = max(0, end - start)
        if WHISPER_OUTRO_RE.search(orig) or (dur_ms >= 7000 and _OVERLONG_GREETING_RE.match(orig)):
            risky.add(int(key) - 1)

    return sorted(risky)


def confirm_subtitle_output(view, *, all_layouts=False):
    layout = cfg.subtitle_layout.value
    if not all_layouts and layout == "仅原文":
        return True
    data = view.model._data
    task_config = getattr(view.workspace.task, "subtitle_config", None)
    has_translation = any((seg.get("translated_subtitle") or "").strip() for seg in data.values())
    needs_translation = (layout == "仅译文" or has_translation
                         or bool(getattr(task_config, "need_translate", False)))
    if not needs_translation and not all_layouts:
        return True
    rows = [int(key) - 1 for key, seg in data.items()
            if seg.get("review_status") != "ignored" and (seg.get("original_subtitle") or "").strip()
            and not (seg.get("translated_subtitle") or "").strip()]
    if rows:
        prompt = QMessageBox(view)
        prompt.setWindowTitle(view.tr("仍有字幕待翻译"))
        prompt.setText(view.tr("还有 {0} 行原文没有译文。").format(len(rows)))
        if all_layouts:
            prompt.setInformativeText(view.tr("仅译文文件会跳过这些行，双语文件会保留这些行的原文。"))
        translate = prompt.addButton(view.tr("补翻待译行"), QMessageBox.ActionRole)
        vocal_rows = view._vocal_loop_rows() if hasattr(view, "_vocal_loop_rows") else []
        ignore = (prompt.addButton(view.tr("将 {0} 行重复拟声标为免译").format(len(vocal_rows)), QMessageBox.ActionRole)
                  if vocal_rows else None)
        text = view.tr("跳过缺译行并继续") if all_layouts or layout == "仅译文" else view.tr("保留原文并继续")
        proceed = prompt.addButton(text, QMessageBox.AcceptRole)
        cancel = prompt.addButton(view.tr("取消"), QMessageBox.RejectRole)
        prompt.setDefaultButton(cancel)
        prompt.setEscapeButton(cancel)
        prompt.exec_()
        choice = prompt.clickedButton()
        if choice is translate:
            view.retranslate_selected_rows(rows)
        elif ignore is not None and choice is ignore:
            view.mark_rows_ignored(vocal_rows)
        if choice is not proceed:
            return False

    risky_rows = _unresolved_high_risk_rows(view)
    if not risky_rows:
        return True

    warn = QMessageBox(view)
    warn.setWindowTitle(view.tr("仍有未核查的高风险疑似幻觉"))
    warn.setText(
        view.tr("检测到 {0} 行尚未核查的核验分歧或疑似片尾/静音幻觉字幕。").format(len(risky_rows))
    )
    warn.setInformativeText(
        view.tr("继续确认将冻结并导出这些字幕（如长时间停留的套话/未复听分歧行），建议先跳转核查或重听。")
    )
    jump_btn = warn.addButton(view.tr("跳转到首条核查"), QMessageBox.ActionRole)
    ignore_and_export = warn.addButton(view.tr("忽略并继续导出"), QMessageBox.AcceptRole)
    cancel_btn = warn.addButton(view.tr("取消"), QMessageBox.RejectRole)
    warn.setDefaultButton(cancel_btn)
    warn.setEscapeButton(cancel_btn)
    warn.exec_()
    decision = warn.clickedButton()
    if decision is jump_btn:
        table = getattr(view, "subtitle_table", None)
        if table is not None:
            if table.isHidden() and hasattr(view, "_toggle_subtitle_table_visible"):
                view._toggle_subtitle_table_visible()
            index = view.model.index(risky_rows[0], 2)
            table.setCurrentIndex(index)
            table.scrollTo(index)
        return False
    return decision is ignore_and_export
