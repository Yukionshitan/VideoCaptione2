# -*- coding: utf-8 -*-
"""Single business entry point for subtitle row mutations on SubtitleWorkspace.

Responsibilities:
- Insert, delete, merge rows; update original/translated text and timing.
- Apply async retranscribe / retranslate / gap insertion results with AsyncWriteGuard validation.
- Keep segment_id index, in-memory revisions, gap links, and dirty flags consistent.

Non-responsibilities:
- File pickers, dialogs, InfoBar notifications, table scrolling, or media playback.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.common.config import cfg
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    compute_basis_text_hash,
    trim_subtitle_ending,
)
from app.core.bk_asr.gap_review import sync_gap_records
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.subtitle_cleaner import is_nonverbal
from app.core.subtitle_workspace import AsyncWriteGuard, SubtitleWorkspace


class SubtitleEditService:
    """Single mutation gateway for all subtitle rows held in `SubtitleWorkspace`."""

    def __init__(self, workspace: SubtitleWorkspace):
        self.workspace = workspace
        self._undo = deque(maxlen=25)
        self._recording = False
        self.workspace.project_loaded.connect(lambda _path: self._undo.clear())

    def _row_signature(self) -> bytes:
        rows = {
            key: {field: value for field, value in row.items()
                  if field not in ("row_version", "row_content_hash")}
            for key, row in self.model._data.items()
        }
        return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).digest()

    @contextmanager
    def record_edit(self, *, structural=False, dismissals=(), advisory_id=None):
        if self._recording or self.model is None or self.workspace.is_processing:
            yield
            return
        self._recording = True
        before = self._row_signature()
        saved = {
            "generation": self.workspace.project_generation,
            "rows": zlib.compress(json.dumps(self.model._data, ensure_ascii=False).encode(), level=1),
            "errors": deepcopy(self.model._row_errors),
        }
        if dismissals:
            saved["dismissals"] = set(dismissals) - self.workspace.dismissed_review_ids
        if advisory_id:
            advice = self.workspace.agent_advisories[advisory_id]
            receipt_id = f"{advice['batch_id']}/{advisory_id}"
            saved["advice"] = (advisory_id, advice, receipt_id, self.workspace.review_receipts.get(receipt_id))
        if structural:
            saved["processing"] = deepcopy(self.workspace.snapshot_processing_rows())
            saved["gaps"] = deepcopy(self.workspace.gap_records)
            saved["scan"] = deepcopy(self.workspace.gap_scan_rows)
        try:
            yield
        finally:
            self._recording = False
            after = self._row_signature()
            if before != after:
                saved["after"] = after
                if advisory_id:
                    self.workspace.agent_advisories.pop(advisory_id, None)
                    receipt = saved["advice"][3]
                    if receipt:
                        self.workspace.review_receipts[receipt_id] = dict(receipt, status="已采纳时间轴")
                if structural:
                    saved["gap_after"] = deepcopy(self.workspace.gap_records)
                    saved["scan_after"] = deepcopy(self.workspace.gap_scan_rows)
                self._undo.append(saved)

    def undo_last_edit(self) -> bool:
        if self.workspace.is_processing or not self._undo:
            return False
        saved = self._undo[-1]
        structural = "gaps" in saved
        if (saved["generation"] != self.workspace.project_generation or saved["after"] != self._row_signature()
                or (structural and (saved["gap_after"] != self.workspace.gap_records
                                    or saved["scan_after"] != self.workspace.gap_scan_rows))):
            self._undo.clear()
            return False
        self._undo.pop()
        if "advice" in saved:
            iid, advice, receipt_id, receipt = saved["advice"]
            self.workspace.agent_advisories.setdefault(iid, advice)
            if receipt:
                self.workspace.review_receipts[receipt_id] = receipt
        rows = json.loads(zlib.decompress(saved["rows"]))
        previous = {row.get("segment_id"): row for row in self.model._data.values()}
        if saved.get("dismissals"):
            self.workspace.dismissed_review_ids.difference_update(saved["dismissals"])
        self.model.replace_review_rows(rows, saved["errors"])
        if saved.get("dismissals"):
            self.workspace.review_state_changed.emit()
        for row in rows.values():
            sid = row.get("segment_id")
            if sid and row != previous.get(sid):
                old_version = (previous.get(sid) or {}).get("row_version", 0)
                row["row_version"] = max(int(row.get("row_version") or 0), int(old_version or 0))
                self.workspace.bump_source_revision(sid, row=row, emit_signal=False)
                self.workspace.bump_translation_revision(sid, row=row, emit_signal=False)
        if structural:
            if saved["processing"] is not None:
                self.workspace.processing_rows_restored.emit(saved["processing"])
            self.workspace.set_gap_review_state(saved["gaps"], scan_rows=saved["scan"])
        self.workspace.dirty = True
        self.workspace.source_revisions_changed.emit()
        self.workspace.revisions_changed.emit()
        return True

    def _replace_structural_rows(self, rows, mapping):
        errors = {mapping[key]: {**error, "row_key": mapping[key]}
                  for key, error in self.model._row_errors.items() if key in mapping}
        self.workspace.structural_edit_occurred.emit()
        self.model.replace_review_rows(rows, errors)
        self.workspace.processing_rows_remapped.emit(mapping)
        self.workspace.dirty = True

    def shift_rows(self, rows, offset_ms: int) -> int:
        if self.workspace.is_processing or self.model is None or not offset_ms:
            return 0
        selected = [(row, self.model._data.get(str(row + 1))) for row in sorted(set(rows))]
        updates = [(row, item["start_time"] + offset_ms, item["end_time"] + offset_ms)
                   for row, item in selected if item is not None]
        if any(start < 0 for _, start, _ in updates):
            raise ValueError("平移后存在早于视频起点的字幕，请缩小提前量")
        with self.record_edit(structural=True):
            changed = self.model.set_row_timings(updates)
            if changed:
                self.workspace.dirty = True
                self._sync_gap_records_if_present()
        return changed

    def reopen_rows(self, rows) -> int:
        """Explicitly return protected rows to pending without changing text or basis."""
        return self._change_review_status(rows, "pending")

    def mark_ignored(self, rows, *, dismissals=()) -> int:
        return self._change_review_status(rows, "ignored", dismissals=dismissals)

    def _change_review_status(self, rows, status, *, dismissals=()) -> int:
        if self.workspace.is_processing or self.model is None:
            return 0
        changed = []
        with self.record_edit(dismissals=dismissals):
            for row in sorted(set(rows)):
                key = str(row + 1)
                item = self.model._data.get(key)
                if not item or item.get("review_status") == status:
                    continue
                if status == "pending" and item.get("review_status") not in ("ignored", "frozen"):
                    continue
                item.update(review_status=status, edit_origin="user_edited")
                if status == "ignored":
                    self.model._row_errors.pop(key, None)
                self.model._bump_row_revision(item, kind="translation", emit_signal=False)
                changed.append(row)
            if changed:
                self.workspace.dismiss_review_items(dismissals)
                self.model.dataChanged.emit(self.model.index(changed[0], 0), self.model.index(changed[-1], 3))
                self.workspace.revisions_changed.emit()
                self.workspace.dirty = True
        return len(changed)

    def replace_subtitle_text(self, pattern, replacement, columns) -> int:
        if self.workspace.is_processing or self.model is None:
            return 0
        keys = {2: "original_subtitle", 3: "translated_subtitle"}
        count = 0
        with self.record_edit(), self.model.batch_text_changes():
            for row, item in enumerate(self.model._data.values()):
                for column in columns:
                    original = item.get(keys[column]) or ""
                    replaced = pattern.sub(lambda _match: replacement, original)
                    if replaced != original and self.model.setData(self.model.index(row, column), replaced):
                        count += 1
        if count:
            self.workspace.dirty = True
        return count

    @property
    def model(self):
        return self.workspace.model

    def _sync_gap_records_if_present(self) -> None:
        if self.workspace.gap_records:
            current = ASRData.from_json(self.model._data).segments
            self.workspace.gap_records = sync_gap_records(self.workspace.gap_records, current)

    def insert_row_below(self, row: int) -> Optional[int]:
        """Insert a blank subtitle row immediately below `row`; returns new 0-based index."""
        if self.workspace.is_processing or self.model is None:
            return None
        if not 0 <= row < self.model.rowCount():
            return None
        data_list = list(self.model._data.values())
        current = data_list[row]
        start_time = int(current["end_time"])
        if row + 1 < len(data_list) and int(data_list[row + 1]["start_time"]) > start_time + 200:
            end_time = int(data_list[row + 1]["start_time"])
        else:
            end_time = start_time + 1500
        new_item = {
            "start_time": start_time,
            "end_time": end_time,
            "original_subtitle": "",
            "translated_subtitle": "",
            "segment_id": new_segment_id(),
        }
        data_list.insert(row + 1, new_item)
        new_data = {str(i): item for i, item in enumerate(data_list, 1)}
        mapping = {str(i + 1): str(i + 1 if i <= row else i + 2) for i in range(len(data_list) - 1)}
        with self.record_edit(structural=True):
            self._replace_structural_rows(new_data, mapping)
        return row + 1

    def replace_row_with_split_cues(
        self,
        row: int,
        split_cues: Sequence[Tuple[int, int, str]],
        *,
        allow_retime: bool = False,
        write_guards: Optional[Dict[str, AsyncWriteGuard]] = None,
    ) -> List[int]:
        """Replace one overlong row with multiple timed split cues, with full structural undo."""
        if self.workspace.is_processing or self.model is None:
            return []
        if write_guards is not None:
            guard = write_guards.get(str(row + 1))
            if guard is None or guard.snapshot_row_key != str(row + 1):
                return []
            self.workspace.sync_segment_index()
            live_key, _ = self.workspace.validate_write_guard(guard, operation="auto_split")
            if not live_key:
                return []
            row = int(live_key) - 1
        if not 0 <= row < self.model.rowCount() or len(split_cues or ()) < (1 if allow_retime else 2):
            return []
        data_list = list(self.model._data.values())
        old_item = data_list[row]
        if old_item.get("review_status") in ("ignored", "frozen"):
            return []
        cursor = int(old_item["start_time"])
        cleaned = []
        for start, end, text in split_cues:
            start, end, text = int(start), int(end), str(text or "").strip()
            if not text or start < cursor or end <= start or end > int(old_item["end_time"]):
                return []
            cleaned.append((start, end, text))
            cursor = end
        lang = str(old_item.get("translation_language") or self.workspace.effective_target_language() or "")
        new_items: List[dict] = []
        for s_ms, e_ms, text in cleaned:
            new_items.append(
                {
                    "start_time": s_ms,
                    "end_time": e_ms,
                    "original_subtitle": text,
                    "translated_subtitle": "",
                    "original_asr_text": text,
                    "segment_id": new_segment_id(),
                    "edit_origin": "user_edited",
                    "review_status": "pending",
                    "translation_language": lang,
                    "timing_origin": "auto_split",
                }
            )

        updated_list = data_list[:row] + new_items + data_list[row + 1 :]
        new_data = {str(i): item for i, item in enumerate(updated_list, 1)}
        shift = len(new_items) - 1
        mapping: Dict[str, str] = {}
        for old_idx in range(len(data_list)):
            if old_idx < row:
                mapping[str(old_idx + 1)] = str(old_idx + 1)
            elif old_idx > row:
                mapping[str(old_idx + 1)] = str(old_idx + 1 + shift)

        with self.record_edit(structural=True):
            self._replace_structural_rows(new_data, mapping)
            self._sync_gap_records_if_present()
        return list(range(row, row + len(new_items)))

    def insert_reviewed_cues(self, cues):
        if self.workspace.is_processing or not cues:
            return
        entries = list(self.model._data.items())
        for start, end, text in cues:
            row = dict(start_time=start, end_time=end, original_subtitle=text, translated_subtitle="",
                       edit_origin="user_edited", review_status="pending")
            self.workspace.ensure_row_segment_id(row)
            entries.append((None, row))
        entries.sort(key=lambda pair: pair[1]["start_time"])
        with self.record_edit(structural=True):
            self._replace_structural_rows(
                {str(i): row for i, (_, row) in enumerate(entries, 1)},
                {key: str(i) for i, (key, _) in enumerate(entries, 1) if key is not None},
            )
            self._sync_gap_records_if_present()

    def insert_timed_row(self, row_dict: dict) -> Tuple[int, Dict[str, str]]:
        """Insert a timed subtitle row sorted by `start_time` and broadcast row-key remapping."""
        if self.workspace.is_processing or self.model is None:
            raise RuntimeError("当前有后台任务正在处理，请等待完成后再修改字幕")
        self.workspace.ensure_row_segment_id(row_dict)
        inserted_idx, new_keys = self.model.insert_timed_row(row_dict)
        self.workspace.processing_rows_remapped.emit(new_keys)
        self.workspace.dirty = True
        return inserted_idx, new_keys

    def insert_gap_cues(self, cues: Sequence[ASRDataSeg], *, base_snapshot: Optional[dict] = None) -> List[int]:
        """Insert accepted gap cues sorted by start_time; returns 0-based indices of inserted rows."""
        if self.workspace.is_processing or self.model is None or not cues:
            return []
        source_map = base_snapshot if base_snapshot is not None else self.model._data
        added_json = list(ASRData(list(cues)).to_json().values())
        for row in added_json:
            self.workspace.ensure_row_segment_id(row)
        added_tokens = {
            (row.get("segment_id"), row.get("source_gap_id"), row["start_time"], row["end_time"], row["original_subtitle"])
            for row in added_json
        }
        rows = [*source_map.values(), *added_json]
        rows.sort(key=lambda r: r["start_time"])
        self.workspace.structural_edit_occurred.emit()
        self.model.beginResetModel()
        self.model._data = {str(i): row for i, row in enumerate(rows, 1)}
        self.model.endResetModel()
        inserted_rows = [
            idx
            for idx, row in enumerate(rows)
            if (row.get("segment_id"), row.get("source_gap_id"), row["start_time"], row["end_time"], row["original_subtitle"])
            in added_tokens
        ]
        self.workspace.dirty = True
        return inserted_rows

    def delete_rows(self, rows: Sequence[int]) -> int:
        """Delete selected 0-based rows; returns number of rows deleted."""
        if self.workspace.is_processing or self.model is None:
            return 0
        selected = {int(r) for r in rows if 0 <= int(r) < self.model.rowCount()}
        if not selected:
            return 0
        remaining = [(key, item) for i, (key, item) in enumerate(self.model._data.items()) if i not in selected]
        new_data = {str(i): item for i, (_, item) in enumerate(remaining, 1)}
        mapping = {key: str(i) for i, (key, _) in enumerate(remaining, 1)}
        with self.record_edit(structural=True):
            self._replace_structural_rows(new_data, mapping)
            self._sync_gap_records_if_present()
        return len(selected)

    def merge_rows(self, rows: Sequence[int]) -> Optional[int]:
        """Merge selected 0-based rows into one segment with a new segment_id; returns merged index."""
        if self.workspace.is_processing or self.model is None:
            return None
        sorted_rows = sorted({int(r) for r in rows})
        if len(sorted_rows) < 2 or sorted_rows[0] < 0 or sorted_rows[-1] >= self.model.rowCount():
            return None

        data_list = list(self.model._data.values())
        first_row = data_list[sorted_rows[0]]
        start_time = int(first_row["start_time"])
        end_time = max(int(data_list[r]["end_time"]) for r in sorted_rows)

        merged_original = " ".join(str(data_list[r]["original_subtitle"]) for r in sorted_rows)
        merged_translated = " ".join(str(data_list[r]["translated_subtitle"]) for r in sorted_rows)

        merged_item: Dict[str, Any] = {
            "start_time": start_time,
            "end_time": end_time,
            "original_subtitle": merged_original,
            "translated_subtitle": merged_translated,
            "segment_id": new_segment_id(),
            "review_status": "pending",
        }
        languages = {
            data_list[r].get("translation_language")
            for r in sorted_rows
            if data_list[r].get("translated_subtitle")
        }
        if len(languages) == 1 and None not in languages:
            merged_item["translation_language"] = languages.pop()
        merged_gap_ids: List[str] = []
        for r in sorted_rows:
            raw_gid = str(data_list[r].get("source_gap_id") or "")
            for gid in (part.strip() for part in raw_gid.split(",") if part.strip()):
                if gid not in merged_gap_ids:
                    merged_gap_ids.append(gid)
        if merged_gap_ids:
            merged_item["source_gap_id"] = ",".join(merged_gap_ids)

        selected = set(sorted_rows)
        new_data: Dict[str, dict] = {}
        merged_idx = -1
        mapping = {}
        for i, item in enumerate(data_list):
            if i == sorted_rows[0]:
                merged_idx = len(new_data)
                new_data[str(merged_idx + 1)] = merged_item
            elif i not in selected:
                key = str(len(new_data) + 1)
                mapping[str(i + 1)] = key
                new_data[key] = item

        with self.record_edit(structural=True):
            self._replace_structural_rows(new_data, mapping)
            self._sync_gap_records_if_present()
        return merged_idx

    def update_original(self, row: int, text: str) -> bool:
        if self.workspace.is_processing or self.model is None or not (0 <= row < self.model.rowCount()):
            return False
        ok = bool(self.model.setData(self.model.index(row, 2), text))
        if ok:
            self.workspace.dirty = True
        return ok

    def update_translation(self, row: int, text: str) -> bool:
        if self.workspace.is_processing or self.model is None or not (0 <= row < self.model.rowCount()):
            return False
        ok = bool(self.model.setData(self.model.index(row, 3), text))
        if ok:
            self.workspace.dirty = True
        return ok

    def update_timing(self, row: int, start_ms: int, end_ms: int) -> bool:
        if self.workspace.is_processing or self.model is None:
            return False
        ok = bool(self.model.set_row_timing(row, start_ms, end_ms))
        if ok:
            self.workspace.dirty = True
        return ok

    def auto_fix_timing_anomalies(self) -> int:
        """Deterministically repair unambiguous negative, inverted, or overlapping cue timings.

        Strictly repairs only provable timeline geometry defects (never alters uncertain ASR text).
        Returns the number of rows repaired.
        """
        if self.workspace.is_processing or self.model is None or self.model.rowCount() == 0:
            return 0
        keys = list(self.model._data.keys())
        updates = []
        for idx, key in enumerate(keys):
            seg = self.model._data.get(key)
            if not isinstance(seg, dict):
                continue
            start_ms = int(seg.get("start_time", 0))
            end_ms = int(seg.get("end_time", start_ms))
            new_start = max(0, start_ms)
            new_end = end_ms
            next_start: Optional[int] = None
            if idx + 1 < len(keys):
                nxt = self.model._data.get(keys[idx + 1])
                if isinstance(nxt, dict):
                    next_start = max(0, int(nxt.get("start_time", 0)))
            if new_end <= new_start:
                target_end = new_start + 500
                if next_start is not None and next_start > new_start:
                    target_end = min(target_end, next_start)
                new_end = max(new_start + 1, target_end)
            if next_start is not None and new_end > next_start and next_start > new_start:
                new_end = next_start
            if new_start != start_ms or new_end != end_ms:
                updates.append((idx, new_start, new_end))
        repaired = self.model.set_row_timings(updates)
        if repaired:
            self.workspace.dirty = True
        return repaired

    def apply_retranscribed_rows(
        self,
        replacements: Sequence[dict],
        *,
        write_guards: Optional[Dict[str, AsyncWriteGuard]] = None,
    ) -> List[int]:
        """Apply single-row or merged-span retranscribe replacements via AsyncWriteGuard validation."""
        if self.workspace.is_processing or self.model is None or not replacements:
            return []
        merged_items = [item for item in replacements if item.get("is_merged")]
        single_items = [item for item in replacements if not item.get("is_merged")]
        updated_rows: List[int] = []
        guards = write_guards or {}

        # Resolve every group against the original row map before any structural edit.
        data_list = list(self.model._data.values())
        merged_by_first = {}
        merged_members = set()
        for merged in merged_items:
            raw_rows = sorted(set(merged.get("source_rows") or ()))
            source_rows = []
            for orig in raw_rows:
                row = int(orig)
                if guards:
                    guard = guards.get(str(row + 1))
                    if guard is None:
                        break
                    key, _ = self.workspace.validate_write_guard(
                        guard, operation="retranscribe", check_translation_revision=False,
                        allow_frozen=False, candidate_text=str(merged.get("text") or ""),
                    )
                    if not key or not key.isdigit():
                        break
                    row = int(key) - 1
                source_rows.append(row)
            if (len(source_rows) < 2 or len(source_rows) != len(raw_rows)
                    or source_rows != list(range(source_rows[0], source_rows[-1] + 1))
                    or source_rows[0] < 0 or source_rows[-1] >= len(data_list)
                    or merged_members.intersection(source_rows) or not str(merged.get("text") or "").strip()):
                continue
            first_row = data_list[source_rows[0]]
            new_text = str(merged.get("text") or "").strip()
            new_translation = str(merged.get("translated_text") or "").strip()
            if new_translation and bool(cfg.needs_remove_punctuation.value):
                new_translation = trim_subtitle_ending(new_translation)
            choice_meta = merged.get("relisten_choice") if isinstance(merged.get("relisten_choice"), dict) else {}
            auto_ignore_nonverbal = (
                bool(cfg.skip_nonverbal_translation.value)
                and is_nonverbal(new_text)
                and choice_meta.get("explicit") is False
            )
            if auto_ignore_nonverbal:
                new_translation = ""
            merged_item = {
                "start_time": int(merged.get("start_ms", first_row["start_time"])),
                "end_time": int(merged.get("end_ms", max(data_list[r]["end_time"] for r in source_rows))),
                "original_subtitle": new_text,
                "translated_subtitle": new_translation,
                "segment_id": new_segment_id(),
                "edit_origin": "user_edited",
                "review_status": "ignored" if auto_ignore_nonverbal else ("frozen" if new_translation else "pending"),
            }
            if merged.get("relisten_choice"):
                merged_item["relisten_choice"] = dict(merged["relisten_choice"])
            if auto_ignore_nonverbal:
                merged_item["translation_note"] = ""
            elif new_translation:
                merged_item["translation_basis"] = "source"
                merged_item["basis_text"] = new_text
                merged_item["basis_text_hash"] = compute_basis_text_hash(new_text)
                merged_item["basis_status"] = BASIS_STATUS_ALIGNED
                merged_item["translation_language"] = (
                    str(merged.get("translation_language") or "").strip()
                    or self.workspace.effective_target_language()
                    or "简体中文"
                )
            else:
                merged_item["translation_note"] = "原文已重听合并替换，请核对或按新原文重译"
            merged_gap_ids: List[str] = []
            for r in source_rows:
                raw_gid = str(data_list[r].get("source_gap_id") or "")
                for gid in (part.strip() for part in raw_gid.split(",") if part.strip()):
                    if gid not in merged_gap_ids:
                        merged_gap_ids.append(gid)
            if merged_gap_ids:
                merged_item["source_gap_id"] = ",".join(merged_gap_ids)
            merged_by_first[source_rows[0]] = merged_item
            merged_members.update(source_rows)

        for item in single_items:
            row = int(item.get("row_index", -1))
            new_text = str(item.get("text") or "").strip()
            if not new_text:
                continue
            guard = item.get("write_guard") or guards.get(str(row + 1))
            if guard is not None:
                live_key, _rej = self.workspace.validate_write_guard(
                    guard,
                    operation="retranscribe",
                    check_translation_revision=False,
                    allow_frozen=False,
                    candidate_text=new_text,
                )
                if live_key is None or not live_key.isdigit():
                    continue
                row = int(live_key) - 1
            elif item.get("segment_id"):
                row = self.workspace.row_index_for_segment(str(item["segment_id"]))
            if row in merged_members or not (0 <= row < self.model.rowCount()):
                continue
            new_translation = str(item.get("translated_text") or "").strip()
            choice_meta = item.get("relisten_choice") if isinstance(item.get("relisten_choice"), dict) else {}
            auto_ignore_nonverbal = (
                bool(cfg.skip_nonverbal_translation.value)
                and is_nonverbal(new_text)
                and choice_meta.get("explicit") is False
            )
            if auto_ignore_nonverbal:
                self.model.setData(self.model.index(row, 2), new_text)
                row_entry = self.model._data[str(row + 1)]
                row_entry["translated_subtitle"] = ""
                row_entry["translation_note"] = ""
                row_entry["review_status"] = "ignored"
            elif new_translation:
                self.model.set_row_source_and_translation(
                    row,
                    new_text,
                    new_translation,
                    target_language=str(item.get("translation_language") or "").strip()
                    or self.workspace.effective_target_language(),
                )
            else:
                self.model.setData(self.model.index(row, 2), new_text)
            if item.get("relisten_choice"):
                self.model._data[str(row + 1)]["relisten_choice"] = dict(item["relisten_choice"])
            updated_rows.append(row)
        if merged_by_first:
            rows_changed = set(updated_rows) | merged_by_first.keys()
            updated_rows = []
            new_data = {}
            for row, live_item in enumerate(self.model._data.values()):
                if row in merged_members and row not in merged_by_first:
                    continue
                if row in rows_changed:
                    updated_rows.append(len(new_data))
                new_data[str(len(new_data) + 1)] = merged_by_first.get(row, live_item)
            self.workspace.structural_edit_occurred.emit()
            self.model.update_all(new_data)
            self._sync_gap_records_if_present()
        if updated_rows:
            self.workspace.dirty = True
        return sorted(set(updated_rows))

    def apply_retranslate_result(self, worker: Any, key: str, translated: str) -> bool:
        """Apply a single async retranslation callback through the worker's AsyncWriteGuard."""
        return bool(worker.apply_result(self.workspace, key, translated))
