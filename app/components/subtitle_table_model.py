# -*- coding: utf-8 -*-
"""Shared subtitle table model and semantic item delegate."""

from __future__ import annotations

import json
from contextlib import contextmanager
import re
from uuid import uuid4

from PyQt5.QtCore import QAbstractTableModel, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter
from PyQt5.QtWidgets import QStyleOptionViewItem, QStyledItemDelegate
from qfluentwidgets import InfoBar, TableItemDelegate, isDarkTheme

from app.common.config import cfg
from app.components.page_style import DesignTokens, mono_font
from app.core.bk_asr.asr_data import (
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_MISMATCH,
    BASIS_STATUS_PROPOSED_CORRECTION,
    BASIS_STATUS_SOURCE_CHANGED,
    compute_basis_text_hash,
    is_manual_review_flag,
    is_translation_basis_mismatched,
    matches_trimmed_correction,
    trim_subtitle_ending,
)
from app.core.subtitle_processor.errors import stage_display_name
from app.core.subtitle_processor.translation_alignment import (
    _JAPANESE,
    assess_content_risks,
    is_failed_translation,
    is_high_risk_correction_note,
    make_translation_row,
)
from app.core.subtitle_workspace import SubtitleWorkspace

ROLE_ROW_SEMANTIC = Qt.UserRole + 10
ROLE_CELL_BADGE = Qt.UserRole + 11


class SubtitleTableDelegate(TableItemDelegate):
    """Custom delegate rendering 3px semantic left bars, ultra-light tints, and delicate badges."""

    def __init__(self, parent):
        super().__init__(parent)
        self.margin = 2

    def setModelData(self, editor, model, index):
        if index.column() >= 2:
            return super().setModelData(editor, model, index)
        if not model.setData(index, editor.text()):
            InfoBar.warning(
                "时间未修改",
                "请输入 时:分:秒.毫秒，结束时间须晚于开始时间。",
                duration=3500,
                parent=self.parent(),
            )

    def _draw_cell_badge(self, painter: QPainter, rect: QRectF, tone: str, label: str) -> None:
        pal = DesignTokens.semantic(tone)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        if rect.width() >= 176 or (tone == "neutral" and rect.width() >= 70):
            badge_font = QFont(painter.font())
            badge_font.setPixelSize(11)
            badge_font.setWeight(QFont.DemiBold)
            painter.setFont(badge_font)
            fm = QFontMetrics(badge_font)
            text_w = fm.horizontalAdvance(label)
            pill_h = 20.0
            pill_w = text_w + 22.0
            pill_x = rect.right() - pill_w - 8.0
            pill_y = rect.center().y() - pill_h / 2.0
            pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)

            painter.setBrush(pal["bg"])
            painter.setPen(pal["border"])
            painter.drawRoundedRect(pill_rect, pill_h / 2.0, pill_h / 2.0)

            painter.setPen(Qt.NoPen)
            painter.setBrush(pal["dot"])
            painter.drawEllipse(QRectF(pill_x + 6.5, pill_y + (pill_h - 5.0) / 2.0, 5.0, 5.0))

            painter.setPen(pal["text"])
            text_rect = QRectF(pill_x + 14.0, pill_y, text_w + 4.0, pill_h)
            painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, label)
        else:
            painter.setPen(Qt.NoPen)
            painter.setBrush(pal["dot"])
            painter.drawEllipse(QRectF(rect.right() - 13.0, rect.center().y() - 3.5, 7.0, 7.0))
        painter.restore()

    def paint(self, painter, option, index):
        painter.save()
        painter.setPen(Qt.NoPen)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setClipping(True)
        painter.setClipRect(option.rect)

        bg_opt = QStyleOptionViewItem(option)
        bg_opt.rect = option.rect.adjusted(0, self.margin, 0, -self.margin)

        is_hover = self.hoverRow == index.row()
        is_pressed = self.pressedRow == index.row()
        is_selected = index.row() in self.selectedRows
        is_alternate = index.row() % 2 == 1 and self.parent().alternatingRowColors()
        dark = isDarkTheme()
        c = 255 if dark else 0

        if not is_selected:
            if is_pressed:
                alpha = 10 if dark else 7
            elif is_hover:
                alpha = 13 if dark else 10
            elif is_alternate:
                alpha = 4 if dark else 4
            else:
                alpha = 0
        else:
            if is_pressed:
                alpha = 16 if dark else 10
            elif is_hover:
                alpha = 24 if dark else 18
            else:
                alpha = 17 if dark else 13

        cell_bg = index.data(Qt.BackgroundRole)
        if cell_bg is not None:
            painter.setBrush(cell_bg)
            self._drawBackground(painter, bg_opt, index)
            if is_selected or is_hover:
                overlay_alpha = 14 if is_selected else 8
                painter.setBrush(QColor(c, c, c, overlay_alpha))
                self._drawBackground(painter, bg_opt, index)
        elif alpha > 0:
            painter.setBrush(QColor(c, c, c, alpha))
            self._drawBackground(painter, bg_opt, index)

        # Left 3px semantic bar on column 0 (or clean selection indicator when no semantic state)
        if index.column() == 0 and self.parent().horizontalScrollBar().value() == 0:
            row_tone = index.data(ROLE_ROW_SEMANTIC)
            if row_tone:
                pal = DesignTokens.semantic(row_tone)
                inset = 4 if is_selected else 7
                bar_rect = QRectF(
                    bg_opt.rect.left() + 4.0,
                    bg_opt.rect.top() + inset,
                    3.0,
                    max(8.0, bg_opt.rect.height() - inset * 2.0),
                )
                painter.setBrush(pal["bar"])
                painter.drawRoundedRect(bar_rect, 1.5, 1.5)
            elif is_selected:
                self._drawIndicator(painter, bg_opt, index)

        painter.restore()

        # Paint cell text with trailing space reserved for any micro-badge
        badge = index.data(ROLE_CELL_BADGE)
        text_opt = QStyleOptionViewItem(option)
        text_opt.rect = option.rect.adjusted(0, self.margin, 0, -self.margin)
        if index.column() == 0:
            text_opt.rect.adjust(6, 0, -2, 0)
        elif index.column() in (2, 3):
            show_label = badge and (
                text_opt.rect.width() >= 176
                or (badge[0] == "neutral" and text_opt.rect.width() >= 70)
            )
            right_reserve = 66 if show_label else (20 if badge else 6)
            text_opt.rect.adjust(6, 0, -right_reserve, 0)

        # Suppress QStyledItemDelegate default background fill since we painted it above
        text_opt.state &= ~QStyleOptionViewItem.HasDecoration
        QStyledItemDelegate.paint(self, painter, text_opt, index)

        if badge:
            tone, label = badge
            self._draw_cell_badge(painter, QRectF(bg_opt.rect), tone, label)


class SubtitleTableModel(QAbstractTableModel):
    def __init__(self, data=""):
        super().__init__()
        self._data = {}
        self._row_errors: dict[str, dict] = {}
        self.row_error_revision = ""
        self._mono_font = mono_font(12)
        self._workspace: SubtitleWorkspace | None = None
        if isinstance(data, str):
            self.load_data(data)
        else:
            self._data = data

    def _bump_row_revision(self, segment: dict, *, kind: str, emit_signal: bool = True) -> None:
        """Increment workspace-tracked in-memory source/translation revision on live mutations."""
        if not isinstance(segment, dict) or self._workspace is None:
            return
        sid = self._workspace.ensure_row_segment_id(segment)
        if kind == "source":
            self._workspace.bump_source_revision(sid, row=segment, emit_signal=emit_signal)
        else:
            self._workspace.bump_translation_revision(sid, row=segment, emit_signal=emit_signal)

    def load_data(self, data: str):
        """加载字幕数据"""
        try:
            self._data = json.loads(data)
            self._row_errors.clear()
            self.layoutChanged.emit()
        except json.JSONDecodeError:
            pass

    def _emit_rows_changed(self, rows: set[int]) -> None:
        valid = sorted(r for r in rows if 0 <= r < len(self._data))
        if not valid:
            return
        self.dataChanged.emit(
            self.index(valid[0], 0),
            self.index(valid[-1], 3),
            [Qt.DisplayRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
        )

    def set_row_errors(self, failed_rows: list[dict]) -> list[int]:
        """Mark failing rows for visual highlighting and return sorted 0-based indices."""
        affected: set[int] = set(self.failed_row_indices())
        new_errors: dict[str, dict] = {}
        for item in failed_rows or ():
            key = str(item.get("row_key", "")).strip()
            if key and key in self._data:
                new_errors[key] = dict(item)
                if key.isdigit():
                    affected.add(int(key) - 1)
        self._row_errors = new_errors
        if new_errors:
            self.row_error_revision = uuid4().hex
        self._emit_rows_changed(affected)
        return self.failed_row_indices()

    def clear_row_errors(self, keys=None) -> int:
        """Clear all or selected row error highlights."""
        if not self._row_errors:
            return 0
        if keys is None:
            affected = set(self.failed_row_indices())
            count = len(self._row_errors)
            self._row_errors.clear()
            self._emit_rows_changed(affected)
            return count
        affected = set()
        removed = 0
        for key in keys:
            k = str(key)
            if k in self._row_errors:
                self._row_errors.pop(k, None)
                removed += 1
                if k.isdigit():
                    affected.add(int(k) - 1)
        if affected:
            self._emit_rows_changed(affected)
        return removed

    def row_error(self, row: int) -> dict | None:
        if row < 0:
            return None
        return self._row_errors.get(str(row + 1))

    def failed_row_indices(self) -> list[int]:
        indices = []
        total = len(self._data)
        for key in self._row_errors:
            if key in self._data and key.isdigit():
                idx = int(key) - 1
                if 0 <= idx < total:
                    indices.append(idx)
        return sorted(indices)

    @staticmethod
    def _row_semantic(segment: dict) -> str:
        if segment.get("review_status") == "ignored":
            return ""
        if segment.get("translation_note"):
            return "warning"
        if segment.get("corrected_text"):
            return "info"
        if segment.get("source_gap_id") and not (segment.get("translated_subtitle") or "").strip():
            return "success"
        return ""

    def translation_resume_keys(self, rows):
        """Only the bulk fill action may reopen correction for untouched failed rows."""
        keys = set()
        for index in rows:
            key = str(index + 1)
            row = self._data.get(key) or {}
            if (
                is_failed_translation(row, self._row_errors.get(key))
                and row.get("review_status") in (None, "", "pending")
                and row.get("edit_origin") in (None, "", "llm", "asr")
                and row.get("correction_decision") in (None, "", "pending")
                and not row.get("corrected_text")
                and not row.get("source_gap_id")
            ):
                keys.add(key)
        return keys

    def review_groups(self) -> dict[str, set[int]]:
        """Collect row indices once for both the counters and the active filter."""
        groups = {"failed": set(self.failed_row_indices()), "flagged": set(), "corrected": set()}
        empty = set()
        gaps = set()
        has_translation = False
        for key, seg in self._data.items():
            row = int(key) - 1
            if seg.get("review_status") == "ignored":
                continue
            if seg.get("translation_note"):
                groups["flagged"].add(row)
            if seg.get("corrected_text"):
                groups["corrected"].add(row)
            if not (seg.get("translated_subtitle") or "").strip():
                empty.add(row)
                if seg.get("source_gap_id") or is_failed_translation(seg, self._row_errors.get(key)):
                    gaps.add(row)
            else:
                has_translation = True
        groups["untranslated"] = empty if has_translation else gaps
        return groups

    def review_counts(self, groups=None) -> dict:
        if groups is None:
            groups = self.review_groups()
        return {"total": self.rowCount(), **{mode: len(rows) for mode, rows in groups.items()}}

    def _is_protected_for_bulk_adopt(self, seg: dict) -> bool:
        return (
            seg.get("review_status") in ("frozen", "ignored")
            or seg.get("edit_origin") == "user_edited"
            or seg.get("correction_decision") == "rejected"
            or is_high_risk_correction_note(seg.get("translation_note") or "")
        )

    def count_bulk_adopt_skipped(self, rows) -> int:
        skipped = 0
        for row in sorted(set(rows)):
            seg = self._data.get(str(row + 1))
            if seg and seg.get("corrected_text") and self._is_protected_for_bulk_adopt(seg):
                skipped += 1
        return skipped

    def adopt_corrected_text(self, rows, *, skip_high_risk: bool = False) -> int:
        changed = []
        for row in sorted(set(rows)):
            seg = self._data.get(str(row + 1))
            if not seg or not seg.get("corrected_text"):
                continue
            if seg.get("review_status") in ("frozen", "ignored"):
                continue
            if skip_high_risk and self._is_protected_for_bulk_adopt(seg):
                continue
            adopted = seg.pop("corrected_text")
            if not seg.get("original_asr_text"):
                seg["original_asr_text"] = seg["original_subtitle"]
            seg["original_subtitle"] = adopted
            seg["edit_origin"] = "user_edited"
            seg["correction_decision"] = "accepted"
            seg["correction_decision_text"] = adopted
            if seg.get("translation_note"):
                note = "\n".join(
                    line for line in seg["translation_note"].splitlines() if not is_manual_review_flag(line)
                )
                if note != seg["translation_note"]:
                    seg["translation_note"] = note
            basis_hash = seg.get("basis_text_hash", "")
            # Older projects may have stored the pre-trim correction as the basis.
            was_trimmed = seg.get("translation_basis") == "proposed_correction" and matches_trimmed_correction(
                adopted, seg.get("basis_text", ""), basis_hash
            )
            if is_translation_basis_mismatched(adopted, basis_hash) and not was_trimmed:
                seg["review_status"] = "pending"
                seg["basis_status"] = BASIS_STATUS_SOURCE_CHANGED
                seg["translation_note"] = self.tr("已采纳校正，但当前译文依据不同，请核对或重译")
            else:
                seg["translation_basis"] = "source"
                seg["basis_text"] = adopted
                seg["basis_text_hash"] = compute_basis_text_hash(adopted)
                seg["basis_status"] = (
                    BASIS_STATUS_ALIGNED if (seg.get("translated_subtitle") or "").strip() else ""
                )
            self._bump_row_revision(seg, kind="source")
            changed.append(row)
        if changed:
            self.dataChanged.emit(
                self.index(min(changed), 0),
                self.index(max(changed), 3),
                [Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
            )
        return len(changed)

    def reject_corrected_text(self, rows) -> tuple[int, int]:
        """Reject proposed corrected_text and immediately alert if translation basis is now mismatched."""
        changed = []
        mismatched = 0
        for row in sorted(set(rows)):
            seg = self._data.get(str(row + 1))
            if not seg or not seg.get("corrected_text"):
                continue
            rejected = seg.pop("corrected_text", None) or ""
            seg["correction_decision"] = "rejected"
            seg["correction_decision_text"] = rejected
            current_src = seg.get("original_subtitle", "")
            basis_hash = seg.get("basis_text_hash", "")
            was_proposed = seg.get("translation_basis") == "proposed_correction"
            has_tr = bool((seg.get("translated_subtitle") or "").strip())
            if not has_tr:
                # The selected wording was explicitly confirmed, even if the
                # failed translation is filled after a save and reload.
                seg["edit_origin"] = "user_requested"
            if has_tr and (was_proposed or is_translation_basis_mismatched(current_src, basis_hash)):
                mismatched += 1
                seg["review_status"] = "pending"
                seg["basis_status"] = BASIS_STATUS_MISMATCH
                alert = self.tr("已拒绝校正建议，当前译文基于旧校正稿生成，请核对或按当前原文重译")
                existing = [n for n in (seg.get("translation_note") or "").splitlines() if n.strip()]
                if alert not in existing:
                    existing.append(alert)
                seg["translation_note"] = "\n".join(existing)
            self._bump_row_revision(seg, kind="source")
            changed.append(row)
        if changed:
            self.dataChanged.emit(
                self.index(min(changed), 0),
                self.index(max(changed), 3),
                [Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
            )
        return len(changed), mismatched

    def clear_review_notes(self, rows) -> int:
        changed = []
        for row in sorted(set(rows)):
            seg = self._data.get(str(row + 1))
            if seg and seg.get("translation_note"):
                seg.pop("translation_note", None)
                changed.append(row)
        if changed:
            self.dataChanged.emit(
                self.index(min(changed), 0),
                self.index(max(changed), 3),
                [Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
            )
        return len(changed)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not self._data:
            return None

        row = index.row()
        col = index.column()
        row_key = str(row + 1)
        segment = self._data.get(row_key)

        if not segment:
            return None

        row_err = self._row_errors.get(row_key)

        if role == Qt.DisplayRole or role == Qt.EditRole:
            if col in (0, 1):
                ms = segment["start_time" if col == 0 else "end_time"]
                return ASRDataSeg._ms_to_srt_time(ms).replace(",", ".")
            elif col == 2:
                return segment["original_subtitle"]
            elif col == 3:
                return segment["translated_subtitle"]
        elif role == Qt.FontRole:
            if col in (0, 1):
                return self._mono_font
        elif role == Qt.ForegroundRole:
            if col in (0, 1):
                return QBrush(DesignTokens.text_muted())
        elif role == Qt.ToolTipRole:
            if col == 3 and segment.get("review_status") == "ignored":
                return self.tr("免译行不进入成品。右键取消免译后可按 Ctrl+R 补翻。")
            if col in (0, 1):
                if row_err:
                    return self.tr(
                        f"第 {row + 1} 行{stage_display_name(row_err.get('stage', ''))}失败：{row_err.get('reason', '')}\n"
                        "按 Space 或 Alt+P 试听当前行原声"
                    )
                return self.tr("按 Space 或 Alt+P 试听当前行原声")
            if row_err and col in (2, 3):
                tip_lines = [f"第 {row + 1} 行 · {stage_display_name(row_err.get('stage', ''))}失败"]
                if row_err.get("reason"):
                    tip_lines.append(f"原因：{row_err['reason']}")
                if row_err.get("returned_value"):
                    tip_lines.append(f"模型返回：{row_err['returned_value']}")
                if row_err.get("suggestion"):
                    tip_lines.append(f"建议：{row_err['suggestion']}")
                return "\n".join(tip_lines)
            if col == 2 and segment.get("corrected_text"):
                return self.tr("翻译采用的校正原文\n") + segment["corrected_text"]
            if col == 3 and segment.get("review_status") == "frozen":
                return self.tr("已冻结，右键解冻后可重译。") + (segment.get("translation_note") or "")
            if col == 3 and segment.get("translation_note"):
                return self.tr("请复核这行译文\n") + segment["translation_note"]
            if col == 3 and segment.get("source_gap_id") and not (segment.get("translated_subtitle") or "").strip():
                return self.tr("来自漏句复查，尚未翻译（可右键选择“重新翻译选中行”）")
        elif role == Qt.BackgroundRole:
            if segment.get("review_status") == "ignored":
                return None
            if row_err:
                return DesignTokens.semantic("danger")["bg"]
            if col == 3 and segment.get("translation_note"):
                return DesignTokens.semantic("warning")["bg"]
            if col == 2 and segment.get("corrected_text"):
                return DesignTokens.semantic("info")["bg"]
            if col in (2, 3) and segment.get("source_gap_id") and not (segment.get("translated_subtitle") or "").strip():
                return DesignTokens.semantic("success")["bg"]
        elif role == ROLE_ROW_SEMANTIC:
            if row_err:
                return "danger"
            return self._row_semantic(segment)
        elif role == ROLE_CELL_BADGE:
            if segment.get("review_status") == "ignored":
                return ("neutral", self.tr("免译")) if col == 3 else None
            if row_err:
                stage = row_err.get("stage", "optimize")
                if (stage == "translate" and col == 3) or (stage != "translate" and col == 2):
                    return ("danger", self.tr("失败"))
            if col == 2 and segment.get("corrected_text"):
                return ("info", self.tr("校正"))
            if col == 3 and segment.get("translation_note"):
                return ("warning", self.tr("复核"))
            if col == 3 and segment.get("source_gap_id") and not (segment.get("translated_subtitle") or "").strip():
                return ("success", self.tr("待译"))
        elif role == Qt.TextAlignmentRole:
            if col in [0, 1]:
                return Qt.AlignCenter
        return None

    def set_row_timing(self, row: int, start_ms: int, end_ms: int) -> bool:
        """Update both boundaries atomically; row is zero-based, times are milliseconds."""
        changed = self._apply_row_timing(row, start_ms, end_ms)
        if changed:
            self._emit_timing_changed(row, row)
        return changed is not None

    def set_row_timings(self, updates: list[tuple[int, int, int]]) -> int:
        """Update each row's revision, then notify views once for the changed range."""
        changed_rows = [
            row for row, start_ms, end_ms in updates
            if self._apply_row_timing(row, start_ms, end_ms)
        ]
        if changed_rows:
            self._emit_timing_changed(min(changed_rows), max(changed_rows))
        return len(changed_rows)

    def _apply_row_timing(self, row: int, start_ms: int, end_ms: int) -> bool | None:
        if any(type(value) is not int for value in (row, start_ms, end_ms)):
            return None
        segment = self._data.get(str(row + 1))
        if row < 0 or segment is None or not 0 <= start_ms < end_ms:
            return None
        if (start_ms, end_ms) == (segment["start_time"], segment["end_time"]):
            return False
        segment.update(start_time=start_ms, end_time=end_ms)
        self._bump_row_revision(segment, kind="source", emit_signal=False)
        return True

    def _emit_timing_changed(self, first_row: int, last_row: int) -> None:
        if self._workspace is not None:
            self._workspace.source_revisions_changed.emit()
            self._workspace.revisions_changed.emit()
        self.dataChanged.emit(self.index(first_row, 0), self.index(last_row, 1), [Qt.DisplayRole, Qt.EditRole])

    @contextmanager
    def batch_text_changes(self):
        self._text_changes = []
        try:
            yield
        finally:
            rows, self._text_changes = self._text_changes, None
            if rows:
                self.dataChanged.emit(self.index(min(rows), 0), self.index(max(rows), 3))

    def setData(self, index, value, role=Qt.EditRole):
        if self._workspace is not None and role == Qt.EditRole and index.isValid():
            with self._workspace.edit_service.record_edit():
                return self._set_cell_data(index, value, role)
        return self._set_cell_data(index, value, role)

    def _set_cell_data(self, index, value, role):
        if not index.isValid() or not self._data:
            return False

        if role == Qt.EditRole:
            row = index.row()
            col = index.column()
            row_key = str(row + 1)
            segment = self._data.get(row_key)

            if not segment:
                return False

            if col in (0, 1):
                match = re.fullmatch(r"(\d{1,9}):([0-5]\d):([0-5]\d)(?:[.,](\d{1,3}))?", str(value).strip())
                if not match:
                    return False
                hours, minutes, seconds, fraction = match.groups()
                ms = ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000
                ms += int((fraction or "").ljust(3, "0"))
                if col == 0:
                    return self.set_row_timing(row, ms, segment["end_time"])
                return self.set_row_timing(row, segment["start_time"], ms)
            if col == 2:
                if value != segment["original_subtitle"]:
                    has_tr = bool((segment.get("translated_subtitle") or "").strip())
                    if has_tr and not segment.get("basis_text_hash"):
                        # Keep the pre-edit basis when saving a legacy bilingual subtitle.
                        basis = segment.get("basis_text") or segment["original_subtitle"]
                        if not segment.get("basis_text") and segment.get("translation_basis") == "proposed_correction":
                            basis = segment.get("corrected_text") or basis
                        segment["basis_text"] = basis
                        segment["basis_text_hash"] = compute_basis_text_hash(basis)
                    segment.pop("corrected_text", None)
                    segment.pop("correction_decision", None)
                    segment.pop("correction_decision_text", None)
                    self._row_errors.pop(row_key, None)
                    segment["original_subtitle"] = value
                    if segment.get("review_status") == "ignored":
                        segment["review_status"] = "pending"
                    segment["edit_origin"] = "user_edited"
                    basis_hash = segment.get("basis_text_hash", "")
                    if has_tr and (
                        is_translation_basis_mismatched(value, basis_hash)
                        or not basis_hash
                    ):
                        segment["review_status"] = "pending"
                        segment["basis_status"] = BASIS_STATUS_SOURCE_CHANGED
                        segment["translation_note"] = self.tr(
                            "原文已修改，与生成当前译文所依据的原文不一致，请核对或按当前原文重译"
                        )
                    else:
                        segment["basis_status"] = BASIS_STATUS_ALIGNED if has_tr else ""
                        segment.pop("translation_note", None)
                    self._bump_row_revision(segment, kind="source")
                else:
                    segment["original_subtitle"] = value
            elif col == 3:
                if value != segment["translated_subtitle"]:
                    previous_text = str(segment.get("translated_subtitle") or "").strip()
                    segment.pop("translation_note", None)
                    self._row_errors.pop(row_key, None)
                    current_src = segment.get("original_subtitle", "")
                    segment["translation_basis"] = "source"
                    segment["basis_text"] = current_src
                    segment["basis_text_hash"] = compute_basis_text_hash(current_src)
                    segment["edit_origin"] = "user_edited"
                    if str(value or "").strip():
                        # Preserve the displayed row's known language when fixing an existing translation
                        # (so flipping the toolbar dropdown before Start does not mislabel Chinese as English).
                        # For newly entered translations on empty rows, use the current project's target language.
                        if not (previous_text and segment.get("translation_language")):
                            ws = getattr(self, "_workspace", None)
                            segment["translation_language"] = (
                                ws.effective_target_language()
                                if ws is not None and hasattr(ws, "effective_target_language")
                                else cfg.target_language.value.value
                            )
                        segment["review_status"] = "frozen"
                        segment["basis_status"] = BASIS_STATUS_ALIGNED
                    else:
                        segment.pop("translation_language", None)
                        segment["review_status"] = "pending"
                        segment["basis_status"] = ""
                    segment["translated_subtitle"] = value
                    self._bump_row_revision(segment, kind="translation")
                else:
                    segment["translated_subtitle"] = value
            else:
                return False

            if getattr(self, "_text_changes", None) is not None:
                self._text_changes.append(row)
                return True
            self.dataChanged.emit(
                self.index(row, 0),
                self.index(row, 3),
                [Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
            )
            return True
        return False

    def set_row_source_and_translation(
        self,
        row: int,
        source_text: str,
        translated_text: str,
        *,
        target_language: str = "",
    ) -> bool:
        """Atomically update both original and translated text (e.g. adopting relisten source + Chinese gloss)."""
        if not (0 <= row < self.rowCount()):
            return False
        row_key = str(row + 1)
        segment = self._data.get(row_key)
        if segment is None:
            return False
        src = str(source_text or "").strip()
        tr_text = str(translated_text or "").strip()
        if not src or not tr_text:
            return False
        if bool(cfg.needs_remove_punctuation.value):
            tr_text = trim_subtitle_ending(tr_text)
        segment.pop("corrected_text", None)
        segment.pop("correction_decision", None)
        segment.pop("correction_decision_text", None)
        segment.pop("translation_note", None)
        self._row_errors.pop(row_key, None)
        segment["original_subtitle"] = src
        segment["translated_subtitle"] = tr_text
        segment["translation_basis"] = "source"
        segment["basis_text"] = src
        segment["basis_text_hash"] = compute_basis_text_hash(src)
        segment["basis_status"] = BASIS_STATUS_ALIGNED
        segment["edit_origin"] = "user_edited"
        segment["review_status"] = "frozen"
        ws = getattr(self, "_workspace", None)
        resolved_lang = str(target_language or "").strip() or (
            ws.effective_target_language()
            if ws is not None and hasattr(ws, "effective_target_language")
            else cfg.target_language.value.value
        )
        segment["translation_language"] = resolved_lang
        self._bump_row_revision(segment, kind="source", emit_signal=False)
        self._bump_row_revision(segment, kind="translation", emit_signal=True)
        self.dataChanged.emit(
            self.index(row, 0),
            self.index(row, 3),
            [Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
        )
        return True

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                return [
                    self.tr("开始时间"),
                    self.tr("结束时间"),
                    self.tr("字幕内容"),
                    (
                        self.tr("翻译字幕")
                        if cfg.need_translate.value
                        else self.tr("优化字幕")
                    ),
                ][section]
            elif orientation == Qt.Vertical:
                return str(section + 1)  # 显示行号
        elif role == Qt.TextAlignmentRole:
            return Qt.AlignCenter  # 居中对齐
        return None

    def rowCount(self, parent=None):
        return len(self._data)

    def columnCount(self, parent=None):
        return 4

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        return Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable

    def update_data(
        self, new_data, *, clean_corrections=False, target_language=None, verified_glossary=(),
        do_not_translate_rules=(), retain_notes=(), resumed_rows=None, source_language: str = "",
    ):
        """更新字幕数据"""
        updated_rows = set()
        effective_source_lang = str(source_language or "").strip()
        if not effective_source_lang and any(
            _JAPANESE.search(str(row.get("original_subtitle") or "")) for row in self._data.values()
        ):
            effective_source_lang = "ja"

        # 更新内部数据
        for key, value in new_data.items():
            if key in self._data:
                self._data[key]["translated_subtitle"] = value
                resumed = (resumed_rows or {}).get(key)
                if resumed and resumed.translation_basis != "source":
                    proposal = (resumed.corrected_text or "").strip()
                    source = (self._data[key].get("original_subtitle") or "").strip()
                    if clean_corrections:
                        proposal = trim_subtitle_ending(
                            proposal, do_not_translate_rules=do_not_translate_rules, source_text=source
                        )
                        source = trim_subtitle_ending(
                            source, do_not_translate_rules=do_not_translate_rules
                        )
                    if proposal and proposal != source:
                        self._data[key]["corrected_text"] = proposal
                        self._data[key]["correction_decision"] = "pending"
                        self._data[key].pop("correction_decision_text", None)
                elif clean_corrections and self._data[key].get("corrected_text"):
                    self._data[key]["corrected_text"] = trim_subtitle_ending(
                        self._data[key]["corrected_text"],
                        source_text=self._data[key].get("original_subtitle", ""),
                        do_not_translate_rules=do_not_translate_rules,
                    )
                effective_src = (
                    self._data[key].get("corrected_text")
                    or self._data[key].get("original_subtitle")
                    or ""
                )
                self._data[key]["translation_basis"] = (
                    "proposed_correction" if self._data[key].get("corrected_text") else "source"
                )
                self._data[key]["basis_text"] = effective_src
                self._data[key]["basis_text_hash"] = compute_basis_text_hash(effective_src)
                self._data[key]["basis_status"] = (
                    BASIS_STATUS_PROPOSED_CORRECTION
                    if self._data[key].get("corrected_text")
                    else (BASIS_STATUS_ALIGNED if str(value or "").strip() else "")
                )
                if self._data[key].get("review_status") == "ignored":
                    self._data[key]["edit_origin"] = "user_requested"
                elif self._data[key].get("edit_origin") not in ("user_requested", "user_edited"):
                    self._data[key]["edit_origin"] = "llm"
                self._data[key]["review_status"] = "pending"
                previous = self._data[key].pop("translation_note", "") or ""
                notes = [line for line in previous.splitlines() if line in retain_notes or is_manual_review_flag(line)]
                if resumed and resumed.review_note:
                    notes.extend(resumed.review_note.splitlines())
                if target_language:
                    self._data[key]["translation_language"] = target_language
                    source = self._data[key].get("original_subtitle", "")
                    checked = make_translation_row(source, self._data[key].get("corrected_text"), value)
                    risks = assess_content_risks(
                        [source],
                        {0: checked},
                        target_language,
                        source_language=effective_source_lang,
                        verified_glossary=verified_glossary,
                        do_not_translate_rules=do_not_translate_rules,
                    )
                    notes.extend(flag.message for flag in risks.get(0, ()) if flag.requires_review)
                if notes:
                    self._data[key]["translation_note"] = "\n".join(dict.fromkeys(notes))
                self._row_errors.pop(key, None)
                self._bump_row_revision(self._data[key], kind="translation", emit_signal=False)
                row = int(key) - 1
                updated_rows.add(row)

        # 如果有更新，发出一次汇总信号，避免批量译文更新时逐行重建监听队列
        if updated_rows:
            if self._workspace is not None:
                self._workspace.revisions_changed.emit()
            min_row = min(updated_rows)
            max_row = max(updated_rows)
            top_left = self.index(min_row, 0)
            bottom_right = self.index(max_row, 3)
            self.dataChanged.emit(
                top_left,
                bottom_right,
                [Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole, Qt.BackgroundRole, ROLE_ROW_SEMANTIC, ROLE_CELL_BADGE],
            )

    def update_all(self, data: dict):
        """更新所有数据（以模型重置关闭任何未关闭的单元格编辑器，防止跨项目提交）"""
        self.beginResetModel()
        self._data = data
        self._row_errors.clear()
        self.endResetModel()

    def replace_review_rows(self, data: dict, row_errors: dict) -> None:
        self.beginResetModel()
        self._data = data
        self._row_errors = row_errors
        self.endResetModel()

    def insert_timed_row(self, row: dict) -> tuple[int, dict[str, str]]:
        rows = [*self._data.items(), (None, row)]
        rows.sort(key=lambda entry: int(entry[1]["start_time"]))
        new_keys = {old_key: str(i) for i, (old_key, _) in enumerate(rows, 1)}
        inserted_index = int(new_keys.pop(None)) - 1
        self.beginResetModel()
        self._data = {str(i): item for i, (_, item) in enumerate(rows, 1)}
        self._row_errors = {
            new_keys[key]: {**error, "row_key": new_keys[key]}
            for key, error in self._row_errors.items() if key in new_keys
        }
        self.endResetModel()
        return inserted_index, new_keys
