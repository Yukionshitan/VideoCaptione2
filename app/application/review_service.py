# -*- coding: utf-8 -*-
"""Review triage, correction decisions, gap adoption, and Agent adjudication service.

Responsibilities:
- Build unified or scoped review queues (`all` | `source` | `translation`).
- Execute adopt/reject correction, clear review notes, accept gap cue, and apply/undo Agent bundles.
- Route all row-level mutations through `SubtitleEditService` and `SubtitleWorkspace`.

Non-responsibilities:
- Dialog layout, InfoBar rendering, or keyboard shortcuts.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.application.subtitle_edit_service import SubtitleEditService
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.gap_review import sync_gap_records
from app.core.bk_asr.gap_verifier import GapReviewCue
from app.core.subtitle_processor.agent_reviewer import (
    AgentApplySummary,
    AgentDecisionBundle,
    apply_agent_decisions_to_model_data,
)
from app.core.subtitle_processor.review_policy import (
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    ReviewQueueItem,
    review_sort_key,
)
from app.core.subtitle_processor.review_queue import build_review_queue
from app.core.subtitle_processor.semantic_review import semantic_items
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_workspace import SubtitleWorkspace

SOURCE_REVIEW_CATEGORIES = frozenset({CATEGORY_MISSING, CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT})
TRANSLATION_REVIEW_CATEGORIES = frozenset({CATEGORY_TRANSLATION})


@dataclass
class AgentApplyOutcome:
    summary: AgentApplySummary
    applied_changes: bool
    advisories_changed: bool


class ReviewService:
    """Single review business rule service for ASR Review and Translation Review views."""

    def __init__(self, workspace: SubtitleWorkspace, edit_service: SubtitleEditService):
        self.workspace = workspace
        self.edit_service = edit_service

    @property
    def model(self):
        return self.workspace.model

    def build_queue(
        self,
        *,
        scope: str = "all",
    ) -> List[ReviewQueueItem]:
        """Build prioritized review queue items, optionally scoped to `source` or `translation`.

        - `all`: full combined queue (compatible with existing review view).
        - `source`: ASR/acoustic items only (`missing_speech`, `recognition_error`, `alignment_anomaly`,
          and gap cues) — used by `03 ASR 核查`.
        - `translation`: translation/correction/terminology/basis_status items — used by `05 字幕审校`.
        """
        if self.model is None:
            return []
        gaps = list(self.workspace.gap_scan_rows)
        scanned_ids = {getattr(cue, "gap_id", "") for cue in gaps}
        for rec in self.workspace.gap_records:
            if (
                rec.get("gap_id")
                and rec["gap_id"] not in scanned_ids
                and not rec.get("linked_segment_id")
                and rec.get("resolution", "pending") == "pending"
                and all(type(rec.get(k)) is int for k in ("start_ms", "end_ms"))
            ):
                gaps.append(GapReviewCue.from_record(rec))
                scanned_ids.add(rec["gap_id"])

        items = build_review_queue(
            self.model._data,
            row_errors=self.model._row_errors,
            shadow_report=self.workspace.shadow_report,
            verification_regions=(self.workspace.project_service.verification_regions() or ()) if scope != "translation" else (),
            gap_scan_rows=gaps,
            dismissed_ids=self.workspace.dismissed_review_ids,
            error_revision=self.model.row_error_revision,
        )
        if scope == "source":
            return [
                it
                for it in items
                if it.category in SOURCE_REVIEW_CATEGORIES or it.source in ("gap", "verifier")
            ]
        if self.workspace.semantic_report is not None:
            items.extend(semantic_items(
                self.workspace.semantic_report, self.model._data,
                self.workspace.effective_target_language() or "简体中文", self.workspace.dismissed_review_ids,
                context=self.workspace.active_project_context,
            ))
            items.sort(key=review_sort_key)
        if scope == "translation":
            return [
                it
                for it in items
                if it.category in TRANSLATION_REVIEW_CATEGORIES
                or it.source in ("translation", "error", "agent")
            ]
        return items

    def adopt_corrected_rows(self, rows: Sequence[int], *, skip_high_risk: bool = False) -> int:
        if self.workspace.is_processing or self.model is None:
            return 0
        updated = int(self.model.adopt_corrected_text(rows, skip_high_risk=skip_high_risk))
        if updated:
            self.workspace.dirty = True
        return updated

    def count_bulk_adopt_skipped(self, rows: Sequence[int]) -> int:
        if self.model is None:
            return 0
        return int(self.model.count_bulk_adopt_skipped(rows))

    def reject_corrected_rows(self, rows: Sequence[int]) -> Tuple[int, int]:
        if self.workspace.is_processing or self.model is None:
            return 0, 0
        rejected, mismatched = self.model.reject_corrected_text(rows)
        if rejected:
            self.workspace.dirty = True
        return int(rejected), int(mismatched)

    def clear_review_notes(self, rows: Sequence[int]) -> int:
        if self.workspace.is_processing or self.model is None:
            return 0
        updated = int(self.model.clear_review_notes(rows))
        if updated:
            self.workspace.dirty = True
        return updated

    def dismiss_item(self, item_id: str) -> None:
        self.workspace.dismiss_review_item(item_id)

    def dismiss_gap_cue(self, gap_id: str, cue: Any = None) -> None:
        self.dismiss_review_items((), gaps=((gap_id, cue),))

    def dismiss_review_items(self, keys: Iterable[str], *, gaps: Iterable[Tuple[str, Any]] = ()) -> int:
        """Dismiss alert IDs and gap records before notifying the review queues once."""
        if self.workspace.is_processing:
            return 0
        keys = tuple(keys)
        gaps = tuple((str(gap_id or getattr(cue, "gap_id", "") or "").strip(), cue) for gap_id, cue in gaps)
        added = self.workspace.dismiss_review_items(keys, notify=not gaps)
        if gaps or (added and self.workspace.persistent_review_dismissals.intersection(keys)):
            self.workspace.review_metadata_dirty = True
        if not gaps:
            return added

        records = {r["gap_id"]: dict(r) for r in self.workspace.gap_records if r.get("gap_id")}
        gap_ids = {gap_id for gap_id, _ in gaps if gap_id}
        cue_ids = {id(cue) for _, cue in gaps if cue is not None}
        for gap_id, cue in gaps:
            if hasattr(cue, "resolution"):
                cue.resolution = "dismissed"
            if gap_id and hasattr(cue, "to_record"):
                records[gap_id] = dict(cue.to_record(), resolution="dismissed")
            elif gap_id in records:
                records[gap_id]["resolution"] = "dismissed"
        remaining = [cue for cue in self.workspace.gap_scan_rows
                     if id(cue) not in cue_ids and getattr(cue, "gap_id", "") not in gap_ids]
        current = ASRData.from_json(self.model._data).segments if self.model is not None else []
        self.workspace.set_gap_review_state(
            sync_gap_records(records.values(), current),
            scan_rows=remaining,
        )
        return added

    def undismiss_item(self, item_id: str) -> None:
        self.workspace.undismiss_review_item(item_id)

    def accept_gap_cue(
        self,
        *,
        cue: Any,
        text: str,
        start_ms: int,
        end_ms: int,
        gap_id: str = "",
    ) -> Tuple[int, str]:
        """Insert an accepted gap cue via `SubtitleEditService` and update workspace gap state."""
        if self.workspace.is_processing:
            raise RuntimeError("当前有后台任务正在处理，请等待完成后再修改字幕")
        cleaned = str(text or "").strip()
        if not cleaned:
            raise ValueError("漏句文本为空")
        resolved_gap_id = gap_id or getattr(cue, "gap_id", "")
        seg_id = getattr(cue, "linked_segment_id", "") or new_segment_id()
        if cue is not None:
            if hasattr(cue, "resolution"):
                cue.resolution = "accepted"
            if hasattr(cue, "linked_segment_id"):
                cue.linked_segment_id = seg_id
        new_seg = ASRDataSeg(
            cleaned,
            int(start_ms),
            int(end_ms),
            segment_id=seg_id,
            source_gap_id=resolved_gap_id,
        )
        added_row = list(ASRData([new_seg]).to_json().values())[0]
        inserted_idx, _new_keys = self.edit_service.insert_timed_row(added_row)
        remaining = [c for c in self.workspace.gap_scan_rows if c is not cue]
        records = {r["gap_id"]: r for r in self.workspace.gap_records}
        if hasattr(cue, "to_record"):
            records[resolved_gap_id] = cue.to_record()
        current = ASRData.from_json(self.model._data).segments
        self.workspace.set_gap_review_state(
            sync_gap_records(records.values(), current), scan_rows=remaining
        )
        return inserted_idx, seg_id

    def apply_agent_bundle(
        self,
        manifest_items: Sequence[dict],
        bundle: AgentDecisionBundle,
        *,
        project_id: str,
        target_language: str,
        current_alert_keys: Dict[str, str],
        pack_dir: Optional[Path] = None,
        auto_apply_confidences: Sequence[str] = ("high",),
        allow_destructive_on_user_edited: bool = False,
        allow_protected_semantic: bool = False,
        protected_batch_ids: Optional[Dict[str, str]] = None,
    ) -> AgentApplyOutcome:
        """Apply an `AgentDecisionBundle` through `SubtitleWorkspace` with full undo snapshot."""
        new_data, remaining_gaps, updated_gap_records, summary = apply_agent_decisions_to_model_data(
            self.model._data,
            manifest_items,
            bundle,
            gap_scan_rows=self.workspace.gap_scan_rows,
            gap_records=self.workspace.gap_records,
            dismissed_ids=self.workspace.dismissed_review_ids,
            current_alert_keys=current_alert_keys,
            target_language=target_language,
            project_context=self.workspace.active_project_context,
            auto_apply_confidences=auto_apply_confidences,
            allow_destructive_on_user_edited=allow_destructive_on_user_edited,
            allow_protected_semantic=allow_protected_semantic,
            **({"batch_ids": protected_batch_ids} if protected_batch_ids is not None else {}),
        )
        # Stage all protected decisions on the same copy. No partial commit or lost undo.
        if protected_batch_ids is not None and summary.total_applied != len(protected_batch_ids):
            raise ValueError("部分建议已过期或未通过校验，整批均未修改，请重新核对")

        for advice in summary.advisories.values():
            advice["project_id"] = project_id
            if pack_dir is not None:
                advice["pack_dir"] = pack_dir

        advisories_changed = any(
            self.workspace.agent_advisories.get(iid) != adv for iid, adv in summary.advisories.items()
        )
        pre_snapshot = None
        if summary.total_applied:
            pre_snapshot = {
                "project_generation": self.workspace.project_generation,
                "model_data": deepcopy(self.model._data),
                "row_errors": deepcopy(self.model._row_errors),
                "processing_rows": self.workspace.snapshot_processing_rows(),
                "gap_scan_rows": deepcopy(self.workspace.gap_scan_rows),
                "gap_records": deepcopy(self.workspace.gap_records),
                "dismissed_review_ids": set(self.workspace.dismissed_review_ids),
                "agent_advisories": deepcopy(self.workspace.agent_advisories),
                "dirty": self.workspace.dirty,
                "after_rows": deepcopy(new_data),
                "after_revision": self.workspace.state_snapshot,
            }

        for iid, adv in summary.advisories.items():
            self.workspace.agent_advisories[iid] = adv
        for iid in summary.dismissed_item_ids:
            self.workspace.agent_advisories.pop(iid, None)

        if summary.total_applied > 0:
            self.workspace.dismissed_review_ids.update(summary.dismissal_keys)
            mapping = summary.row_key_map
            errors = {
                mapping[key]: {**error, "row_key": mapping[key]}
                for key, error in self.model._row_errors.items()
                if key in mapping and key not in summary.resolved_error_keys
            }
            self.model.replace_review_rows(new_data, errors)
            self.workspace.processing_rows_remapped.emit(mapping)
            self.workspace.dirty = True
            self.workspace.set_gap_review_state(updated_gap_records, scan_rows=remaining_gaps)
            if pre_snapshot is not None:
                pre_snapshot["after_gap_revision"] = self.workspace.gap_review_revision
                self.workspace.agent_undo_snapshot = pre_snapshot

        return AgentApplyOutcome(
            summary=summary,
            applied_changes=summary.total_applied > 0,
            advisories_changed=advisories_changed,
        )

    def has_valid_agent_undo(self) -> bool:
        snap = self.workspace.agent_undo_snapshot
        return bool(
            snap
            and snap.get("project_generation") == self.workspace.project_generation
            and snap.get("after_rows") == self.model._data
            and snap.get("after_revision") == self.workspace.state_snapshot
            and snap.get("after_gap_revision") == self.workspace.gap_review_revision
        )

    def undo_last_agent_bundle(self) -> bool:
        """Restore subtitle table, processing rows, gap state, and advisories from pre-Agent snapshot."""
        if self.workspace.is_processing or not self.has_valid_agent_undo():
            self.workspace.agent_undo_snapshot = None
            return False
        snap = self.workspace.agent_undo_snapshot
        self.workspace.agent_undo_snapshot = None
        self.workspace.dismissed_review_ids = set(snap["dismissed_review_ids"])
        self.model.replace_review_rows(snap["model_data"], snap["row_errors"])
        if snap.get("processing_rows") is not None:
            self.workspace.processing_rows_restored.emit(snap["processing_rows"])
        self.workspace.set_gap_review_state(snap["gap_records"], scan_rows=snap["gap_scan_rows"])
        self.workspace.agent_advisories = snap["agent_advisories"]
        self.workspace.dirty = snap["dirty"]
        return True
