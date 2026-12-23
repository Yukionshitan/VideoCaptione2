# -*- coding: utf-8 -*-
"""Stale-safe Agent decision application onto in-memory subtitle model data."""

from __future__ import annotations

from copy import deepcopy
from itertools import chain
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from app.core.bk_asr.asr_data import (
    ASRData,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_SOURCE_CHANGED,
    compute_basis_text_hash,
)
from app.core.bk_asr.gap_review import sync_gap_records
from app.core.subtitle_processor.agent_review.models import (
    ACTION_LABELS_ZH,
    CONFIDENCE_LABELS_ZH,
    AgentApplySummary,
    AgentDecisionBundle,
    AgentPackItem,
    agent_alerts_match,
    agent_dismissal_key,
    agent_gap_matches,
    agent_live_row_key,
    agent_row_keys,
    is_row_protected_from_agent,
    is_user_edited_uncertain_row,
    requires_review_audio,
)
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.term_rules import has_unprotected_kana
from app.core.subtitle_processor.translation_context import review_context_hash


def _align_reviewed_translation(row: dict) -> None:
    source = row["original_subtitle"]
    row.update(
        translation_basis="source",
        basis_text=source,
        basis_text_hash=compute_basis_text_hash(source),
        basis_status=BASIS_STATUS_ALIGNED,
        review_status="reviewed",
    )


def apply_agent_decisions_to_model_data(
    model_data: dict,
    manifest_items: Sequence[dict | AgentPackItem],
    decision_bundle: AgentDecisionBundle,
    *,
    gap_scan_rows: Sequence[Any] = (),
    gap_records: Sequence[dict] = (),
    dismissed_ids: Sequence[str] = (),
    current_alert_keys: Optional[Dict[str, str]] = None,
    target_language: str = "",
    project_context=None,
    auto_apply_confidences: Sequence[str] = ("high",),
    allow_destructive_on_user_edited: bool = False,
    allow_protected_semantic: bool = False,
    batch_ids: Optional[Dict[str, str]] = None,
) -> Tuple[dict, List[Any], List[dict], AgentApplySummary]:
    """Apply only decisions whose original evidence still matches the live model."""
    working_data = deepcopy(model_data)
    remaining_gaps = list(gap_scan_rows or ())
    records_by_gap_id = {r["gap_id"]: dict(r) for r in gap_records if r.get("gap_id")}
    cues_by_id = {}
    for idx, cue in enumerate(remaining_gaps):
        gid = cue.gap_id or f"scan-{idx}-{cue.start_time}-{cue.end_time}"
        cues_by_id[gid] = cue if gid not in cues_by_id else None
    occupied_gaps = {row.get("source_gap_id") for row in working_data.values() if row.get("source_gap_id")}
    summary = AgentApplySummary()
    dismissed = set(dismissed_ids)
    auto_conf_set = set(auto_apply_confidences)

    manifest_by_id: Dict[str, dict] = {}
    for entry in manifest_items or ():
        if isinstance(entry, AgentPackItem):
            manifest_by_id[entry.item_id] = entry.to_manifest_dict()
        elif isinstance(entry, dict) and entry.get("item_id"):
            manifest_by_id[str(entry["item_id"])] = entry

    key_by_sid = agent_row_keys(working_data)
    context_hash = review_context_hash(project_context) if any(
        requires_review_audio(entry) for entry in manifest_by_id.values()
    ) else None
    deleted_keys: Set[str] = set()
    inserted_rows: List[dict] = []
    retranslate_sids: Set[str] = set()
    dismissal_keys = {
        iid: agent_dismissal_key(
            entry.get("alert_keys", {}).get(iid) or (current_alert_keys or {}).get(iid) or iid,
            (batch_ids or {}).get(entry['item_id'], decision_bundle.batch_id),
        )
        for entry in manifest_by_id.values()
        for iid in {entry["item_id"], *(entry.get("alert_ids") or ())}
    }

    for dec in decision_bundle.decisions:
        m_item = manifest_by_id.get(dec.item_id)
        if m_item is None:
            summary.skipped_invalid += 1
            continue

        if (
            dismissal_keys[dec.item_id] in dismissed
            or agent_dismissal_key(dec.item_id, (batch_ids or {}).get(dec.item_id, decision_bundle.batch_id)) in dismissed
            or dec.item_id in summary.dismissed_item_ids
        ):
            summary.skipped_stale += 1
            summary.already_handled += 1
            continue
        export_index = m_item.get("row_index")
        if current_alert_keys is not None and not agent_alerts_match(m_item, current_alert_keys):
            summary.skipped_stale += 1
            if type(export_index) is int and export_index >= 0:
                summary.changed_export_rows.append(export_index + 1)
            continue

        is_gap = m_item.get("source") == "gap"
        alert_ids = set(m_item.get("alert_ids") or [dec.item_id])
        audio_review = m_item.get("review_with_audio") is True
        semantic = requires_review_audio(m_item)
        # UI imports always supply live keys. A detached in-memory review without
        # either a queue or a saved context can still use the caller's language rules.
        if (semantic and (current_alert_keys is not None or m_item.get("review_context_hash"))
                and m_item.get("review_context_hash") != context_hash):
            summary.skipped_stale += 1
            continue
        protected = False
        unbound = m_item.get("source") in ("verifier", "verification_region") and m_item.get("row_index") == -1
        live_key = None
        cue = None
        if is_gap:
            gid = m_item.get("gap_id", "")
            cue = cues_by_id.get(gid)
            stored = records_by_gap_id.get(gid, {})
            record = cue.to_record() if cue is not None else stored
            if (
                not gid
                or gid in occupied_gaps
                or (gid in cues_by_id and cue is None)
                or (stored and not agent_gap_matches(m_item, stored))
                or not agent_gap_matches(m_item, record)
            ):
                summary.skipped_stale += 1
                continue
        elif not unbound:
            live_key = agent_live_row_key(working_data, key_by_sid, m_item)
            if live_key is None or live_key in deleted_keys:
                summary.skipped_stale += 1
                if type(export_index) is int and export_index >= 0:
                    summary.changed_export_rows.append(export_index + 1)
                continue
            protected = is_row_protected_from_agent(working_data[live_key])
            if (protected and not semantic) or (semantic and working_data[live_key].get("review_status") == "ignored"):
                summary.skipped_protected += 1
                continue

        defer_user_edited_destructive = False
        if live_key is not None and not allow_destructive_on_user_edited:
            row = working_data[live_key]
            if is_user_edited_uncertain_row(row):
                # "keep" clears the pending correction and rebases its translation onto the original.
                clears_correction = dec.action == "keep" and (
                    bool(row.get("corrected_text")) or row.get("translation_basis") == "proposed_correction"
                )
                defer_user_edited_destructive = dec.action in ("delete", "replace", "mark_ignored") or clears_correction
        listened = decision_bundle.audio_listened and (not semantic or bool(m_item.get("audio_clip")))
        kana_blocked = False
        guard = ""
        if semantic:
            if dec.action in ("keep", "replace") and live_key is not None:
                row = working_data[live_key]
                src = row.get("original_subtitle") or ""
                tr = row.get("translated_subtitle") or ""
                if dec.action == "replace":
                    proposed = dec.new_original.strip() or src
                    tr = dec.new_translation.strip() or (tr if proposed == src else "")
                    src = proposed
                kana_blocked = has_unprotected_kana(src, tr, target_language, project_context)
            if not listened:
                guard = "音频缺失、校验失败或未确认听完原声"
            elif kana_blocked:
                guard = "中文译文仍有未豁免的日文假名"
            elif protected and not allow_protected_semantic:
                guard = "受保护行"
        blocked = bool(guard)
        if blocked or unbound or dec.action == "needs_human" or dec.confidence not in auto_conf_set or defer_user_edited_destructive:
            can_unlock_adopt = bool(
                semantic
                and protected
                and listened
                and not kana_blocked
                and not unbound
                and dec.action in ("keep", "replace", "mark_ignored", "delete")
            )
            summary.advisories[dec.item_id] = {
                **dec.to_dict(),
                "reason": f"{guard}，仅供参考。{dec.reason}" if guard else dec.reason,
                "action_label": ACTION_LABELS_ZH[dec.action],
                "confidence_label": CONFIDENCE_LABELS_ZH[dec.confidence],
                "agent_name": decision_bundle.agent_name,
                "audio_listened": listened,
                "manifest_item": deepcopy(m_item),
                "batch_id": decision_bundle.batch_id,
                "target_language": target_language,
                "adoptable": not blocked and not unbound and dec.action != "needs_human",
                "can_unlock_adopt": can_unlock_adopt,
            }
            summary.deferred_for_human += 1
            continue

        if is_gap:
            if dec.action in ("keep", "delete", "mark_ignored"):
                records_by_gap_id[gid] = {**record, "gap_id": gid, "resolution": "dismissed"}
                summary.applied_keep += 1
            elif dec.action in ("insert_gap", "replace") and dec.new_original:
                start, end = record["start_ms"], record["end_ms"]
                if start < 0 or end <= start or any(
                    row["start_time"] < end and start < row["end_time"]
                    for row in chain(working_data.values(), inserted_rows)
                ):
                    summary.skipped_stale += 1
                    continue
                sid = new_segment_id()
                row = dict(
                    start_time=start,
                    end_time=end,
                    original_subtitle=dec.new_original,
                    translated_subtitle=dec.new_translation,
                    segment_id=sid,
                    source_gap_id=gid,
                    edit_origin="agent_reviewed",
                    review_status="pending",
                )
                if dec.new_translation:
                    row["translation_language"] = target_language
                    _align_reviewed_translation(row)
                else:
                    retranslate_sids.add(sid)
                inserted_rows.append(row)
                records_by_gap_id[gid] = {
                    **record,
                    "gap_id": gid,
                    "resolution": "accepted",
                    "linked_segment_id": sid,
                }
                summary.applied_insert_gap += 1
            else:
                summary.skipped_invalid += 1
                continue
            occupied_gaps.add(gid)
            if cue is not None:
                remaining_gaps.remove(cue)
            summary.dismissed_item_ids.update(alert_ids)
            continue

        seg = working_data[live_key]
        if dec.action == "keep" and semantic:
            # A cleared semantic suspicion says nothing about an unrelated pending rewrite.
            note_id = f"tr-note:{seg.get('segment_id') or live_key}"
            if (audio_review and note_id in alert_ids and not seg.get("corrected_text")
                    and seg.get("translation_basis") != "proposed_correction"
                    and (current_alert_keys or {}).get(note_id) == dismissal_keys[note_id]):
                # Export also checks the row note directly, independently of the queue.
                seg.pop("translation_note", None)
            summary.dismissed_item_ids.update(
                iid for iid in alert_ids if iid.startswith("semantic:")
                or (audio_review and not iid.startswith(("tr-fail:", "tr-empty:", "tr-corr:")))
            )
            summary.applied_keep += 1
            summary.details.append(f"[#{live_key}] 已核对语义，保留原文和译文：{dec.reason}")
            continue
        if dec.action == "keep":
            seg.pop("translation_note", None)
            seg.pop("corrected_text", None)
            if str(seg.get("edit_origin") or "").strip() not in ("user_edited", "user_requested"):
                seg["edit_origin"] = "agent_reviewed"
            if seg.get("translated_subtitle"):
                _align_reviewed_translation(seg)
            elif seg.get("review_status") != "ignored":
                seg["review_status"] = "reviewed"
            summary.applied_keep += 1
            summary.dismissed_item_ids.add(dec.item_id)
            summary.details.append(f"[#{live_key}] 确认保留：{dec.reason}")
        elif dec.action == "delete":
            deleted_keys.add(live_key)
            summary.applied_delete += 1
            summary.dismissed_item_ids.add(dec.item_id)
            summary.details.append(f"[#{live_key}] 自动删除幻觉/无人声行：{dec.reason}")
        elif dec.action == "mark_ignored":
            seg["review_status"] = "ignored"
            seg["translated_subtitle"] = ""
            for stale_field in (
                "translation_note",
                "corrected_text",
                "translation_basis",
                "basis_text",
                "basis_text_hash",
                "basis_status",
            ):
                seg.pop(stale_field, None)
            seg["edit_origin"] = "agent_reviewed"
            summary.applied_ignored += 1
            summary.dismissed_item_ids.add(dec.item_id)
            summary.details.append(f"[#{live_key}] 自动标为免译/拟声：{dec.reason}")
        elif dec.action == "replace":
            new_orig = dec.new_original.strip()
            new_trans = dec.new_translation.strip()
            if not new_orig and not new_trans:
                summary.skipped_invalid += 1
                continue
            orig_changed = bool(new_orig and new_orig != str(seg.get("original_subtitle") or "").strip())
            if orig_changed:
                if not seg.get("original_asr_text"):
                    seg["original_asr_text"] = seg["original_subtitle"]
                seg["original_subtitle"] = new_orig
                seg.pop("correction_decision", None)
                seg.pop("correction_decision_text", None)
            if new_trans:
                seg["translated_subtitle"] = new_trans
                if target_language:
                    seg["translation_language"] = target_language
            seg.pop("corrected_text", None)
            seg["edit_origin"] = "agent_reviewed"
            if new_trans or (not orig_changed and str(seg.get("translated_subtitle") or "").strip()):
                _align_reviewed_translation(seg)
                seg.pop("translation_note", None)
                summary.dismissed_item_ids.add(dec.item_id)
                if semantic and listened and seg.get("segment_id"):
                    summary.audio_reviewed_segments.add(seg["segment_id"])
            else:
                seg["translated_subtitle"] = ""
                for field_name in ("translation_language", "translation_basis", "basis_text", "basis_text_hash"):
                    seg.pop(field_name, None)
                seg["basis_status"] = BASIS_STATUS_SOURCE_CHANGED
                seg["review_status"] = "pending"
                seg["translation_note"] = "Agent 已替换原文，待补翻"
                sid = str(seg.get("segment_id") or "")
                if not sid:
                    sid = new_segment_id()
                    seg["segment_id"] = sid
                retranslate_sids.add(sid)
            summary.applied_replace += 1
            summary.details.append(f"[#{live_key}] 自动替换：{new_trans or new_orig}（{dec.reason}）")
        else:
            summary.skipped_invalid += 1
            continue

        if any(iid.startswith("tr-fail:") for iid in alert_ids):
            summary.resolved_error_keys.add(live_key)
        if dec.item_id in summary.dismissed_item_ids:
            summary.dismissed_item_ids.update(alert_ids)
            if listened and m_item.get("audio_clip") and seg.get("segment_id") and dec.action in ("replace", "delete"):
                for iid in alert_ids:
                    if iid.startswith("verifier:") and (current_alert_keys or {}).get(iid) == dismissal_keys[iid]:
                        summary.reviewed_verifiers[iid] = seg["segment_id"]

    summary.dismissal_keys.update(dismissal_keys[iid] for iid in summary.dismissed_item_ids)
    ordered = [(k, row) for k, row in working_data.items() if k not in deleted_keys]
    if deleted_keys or inserted_rows:
        ordered.extend((None, row) for row in inserted_rows)
        ordered.sort(key=lambda entry: entry[1]["start_time"])
        new_model_data = {str(i): row for i, (_, row) in enumerate(ordered, 1)}
        summary.row_key_map = {old: str(i) for i, (old, _) in enumerate(ordered, 1) if old is not None}
    else:
        new_model_data = working_data
        summary.row_key_map = {key: key for key in working_data}

    if retranslate_sids:
        for idx, seg in enumerate(new_model_data.values()):
            if seg.get("segment_id") in retranslate_sids:
                summary.rows_needing_retranslate.append(idx)

    if records_by_gap_id and summary.total_applied:
        current_segs = ASRData.from_json(new_model_data).segments
        updated_gap_records = sync_gap_records(records_by_gap_id.values(), current_segs)
    else:
        updated_gap_records = list(gap_records or ())

    return new_model_data, remaining_gaps, updated_gap_records, summary
