"""Stable segment identity mapping and strict cross-session recovery."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import uuid

from app.core.bk_asr.asr_data import (
    ASRDataSeg,
    BASIS_STATUS_SOURCE_CHANGED,
    compute_basis_status,
    compute_basis_text_hash,
    normalize_basis_text,
)


def new_segment_id() -> str:
    return f"seg-{uuid.uuid4()}"


def ensure_segment_ids(segments: Sequence[ASRDataSeg], *, initial_project: str = "") -> None:
    """Assign a stable segment_id to any segment that does not already have one."""
    seen = set()
    for index, seg in enumerate(segments):
        sid = (getattr(seg, "segment_id", "") or "").strip()
        if not sid and initial_project:
            # SRT has no IDs. An unchanged file must reopen with the same IDs before its first save.
            seed = f"{initial_project}\0{index}\0{seg.start_time}\0{seg.end_time}\0{seg.text}"
            sid = seg.segment_id = f"seg-{uuid.uuid5(uuid.NAMESPACE_URL, seed)}"
        if not sid or sid in seen:
            sid = new_segment_id()
            seg.segment_id = sid
        seen.add(sid)


def build_request_id_map(
    segments: Sequence[ASRDataSeg],
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Build compact typo-resistant request IDs ('seg_0001') mapped to row keys and segment_ids.

    Returns:
        (row_key_to_req_id, req_id_to_row_key, req_id_to_segment_id)
    """
    ensure_segment_ids(segments)
    width = max(4, len(str(len(segments))))
    row_to_req: Dict[str, str] = {}
    req_to_row: Dict[str, str] = {}
    req_to_seg: Dict[str, str] = {}
    for idx, seg in enumerate(segments, 1):
        row_key = str(idx)
        req_id = f"seg_{idx:0{width}d}"
        row_to_req[row_key] = req_id
        req_to_row[req_id] = row_key
        req_to_seg[req_id] = seg.segment_id
    return row_to_req, req_to_row, req_to_seg


@dataclass
class PersistedSegmentAnchor:
    """Persisted metadata for one subtitle segment from translation_state.json."""

    segment_id: str
    start_ms: int
    end_ms: int
    original_asr_text: str = ""
    current_source_text: str = ""
    translated_text: str = ""
    translation_basis: str = ""
    basis_text: str = ""
    basis_text_hash: str = ""
    basis_status: str = ""
    edit_origin: str = ""
    review_status: str = ""
    correction_decision: str = ""
    source_gap_id: str = ""
    revision_history: List[dict] = field(default_factory=list)

    corrected_text: str = ""
    translation_note: str = ""
    translation_language: str = ""
    row_version: int = 0
    correction_decision_text: str = ""

    def restore_translation(self, seg: ASRDataSeg) -> None:
        if seg.translated_text and seg.translated_text != self.translated_text:
            # This subtitle was edited or translated outside the project.
            return
        source_changed = bool(
            self.current_source_text
            and compute_basis_text_hash(seg.text) != compute_basis_text_hash(self.current_source_text)
        )
        if source_changed:
            if not self.translated_text:
                return
            seg.corrected_text = ""
            seg.correction_decision = "pending"
            seg.correction_decision_text = ""
            seg.translation_language = self.translation_language
            if self.review_status:
                seg.review_status = self.review_status
            if self.edit_origin:
                seg.edit_origin = self.edit_origin
            if self.translation_basis:
                seg.translation_basis = self.translation_basis
            if self.basis_text:
                seg.basis_text = self.basis_text
            if self.basis_text_hash:
                seg.basis_text_hash = self.basis_text_hash
            if not seg.translated_text:
                seg.translated_text = self.translated_text
            seg.basis_status = BASIS_STATUS_SOURCE_CHANGED
            if self.row_version:
                seg.row_version = self.row_version
            alert = (
                "原文已变更，已保留历史定稿译文，请核对或手动重译"
                if seg.review_status == "frozen"
                else "原文已变更，已保留历史译文，请核对或按当前原文重译"
            )
            notes = [n for n in (self.translation_note or "").splitlines() if n.strip()]
            if alert not in notes:
                notes.append(alert)
            seg.translation_note = "\n".join(notes)
            return
        seg.corrected_text = self.corrected_text
        seg.correction_decision = self.correction_decision if self.correction_decision in ("accepted", "rejected") else "pending"
        seg.correction_decision_text = self.correction_decision_text if seg.correction_decision != "pending" else ""
        seg.translation_note = self.translation_note
        seg.translation_language = self.translation_language
        if self.review_status:
            seg.review_status = self.review_status
        if self.edit_origin:
            seg.edit_origin = self.edit_origin
        if self.translation_basis:
            seg.translation_basis = self.translation_basis
        if self.basis_text:
            seg.basis_text = self.basis_text
        if self.basis_text_hash:
            seg.basis_text_hash = self.basis_text_hash
        if self.translated_text and not seg.translated_text:
            seg.translated_text = self.translated_text
        if self.row_version:
            seg.row_version = self.row_version
        seg.basis_status = self.basis_status or compute_basis_status(
            seg.text,
            translated_text=seg.translated_text,
            translation_basis=seg.translation_basis,
            basis_text_hash=seg.basis_text_hash,
            corrected_text=seg.corrected_text,
        )

    def text_hashes(self) -> set[str]:
        hashes = set()
        for value in (self.current_source_text, self.original_asr_text):
            digest = compute_basis_text_hash(value)
            if digest:
                hashes.add(digest)
        return hashes


@dataclass
class IdentityRecoveryResult:
    """Result of cross-session segment_id recovery against persisted state."""

    matched: Dict[int, PersistedSegmentAnchor] = field(default_factory=dict)
    ambiguous_indices: List[int] = field(default_factory=list)
    unmatched_indices: List[int] = field(default_factory=list)


def _interval_iou(start_a: int, end_a: int, start_b: int, end_b: int) -> float:
    inter = max(0, min(end_a, end_b) - max(start_a, start_b))
    if inter <= 0:
        return 0.0
    union = max(end_a, end_b) - min(start_a, start_b)
    return inter / union if union > 0 else 0.0


def _resolve_unique_bipartite(
    edges: List[Tuple[int, int]],
) -> Tuple[List[Tuple[int, int]], set[int], set[int]]:
    """Return strictly 1-to-1 unique pairs and the sets of ambiguous left/right nodes."""
    left_adj: Dict[int, set[int]] = {}
    right_adj: Dict[int, set[int]] = {}
    for left, right in edges:
        left_adj.setdefault(left, set()).add(right)
        right_adj.setdefault(right, set()).add(left)

    unique_pairs: List[Tuple[int, int]] = []
    ambiguous_left: set[int] = set()
    ambiguous_right: set[int] = set()

    for left, rights in left_adj.items():
        if len(rights) == 1:
            right = next(iter(rights))
            if len(right_adj.get(right, ())) == 1:
                unique_pairs.append((left, right))
                continue
        ambiguous_left.add(left)
        ambiguous_right.update(rights)

    for right, lefts in right_adj.items():
        if len(lefts) > 1:
            ambiguous_right.add(right)
            ambiguous_left.update(lefts)

    return unique_pairs, ambiguous_left, ambiguous_right


def recover_segment_identities(
    incoming_segments: Sequence[ASRDataSeg],
    persisted_anchors: Sequence[PersistedSegmentAnchor],
    *,
    iou_threshold: float = 0.75,
    start_tolerance_ms: int = 500,
) -> IdentityRecoveryResult:
    """Recover stable segment_ids across reloads using strict 1-to-1 uniqueness rules.

    Any 1-to-N or N-to-1 ambiguity (split cues, merged cues, duplicate identical
    timestamps/text) is marked ambiguous and NEVER allowed to inherit frozen state.
    """
    result = IdentityRecoveryResult()
    if not incoming_segments:
        return result
    if not persisted_anchors:
        result.unmatched_indices = list(range(len(incoming_segments)))
        return result

    used_incoming: set[int] = set()
    used_anchors: set[int] = set()
    ambiguous_incoming: set[int] = set()

    anchor_hashes = [anchor.text_hashes() for anchor in persisted_anchors]
    incoming_hashes = [compute_basis_text_hash(seg.text) for seg in incoming_segments]

    # Pass 0: explicit segment_id already carried on incoming segments (must be unique on both sides)
    anchors_by_id = defaultdict(list)
    for j, anchor in enumerate(persisted_anchors):
        if anchor.segment_id:
            anchors_by_id[anchor.segment_id].append(j)
    pass0_edges: List[Tuple[int, int]] = []
    for i, seg in enumerate(incoming_segments):
        sid = (getattr(seg, "segment_id", "") or "").strip()
        pass0_edges.extend((i, j) for j in anchors_by_id.get(sid, ()))
    p0_unique, p0_amb_l, p0_amb_r = _resolve_unique_bipartite(pass0_edges)
    for i, j in p0_unique:
        result.matched[i] = persisted_anchors[j]
        used_incoming.add(i)
        used_anchors.add(j)
    ambiguous_incoming.update(p0_amb_l)
    used_incoming.update(p0_amb_l)
    used_anchors.update(p0_amb_r)

    # Pass 1: exact (start_ms, end_ms, normalized_text_hash) — strict 1-to-1 uniqueness
    exact_anchors = defaultdict(list)
    for j, anchor in enumerate(persisted_anchors):
        if j not in used_anchors:
            for digest in anchor_hashes[j]:
                exact_anchors[anchor.start_ms, anchor.end_ms, digest].append(j)
    pass1_edges: List[Tuple[int, int]] = []
    for i, seg in enumerate(incoming_segments):
        if i in used_incoming:
            continue
        anchor_key = (seg.start_time, seg.end_time, incoming_hashes[i])
        pass1_edges.extend((i, j) for j in exact_anchors.get(anchor_key, ()))
    p1_unique, p1_amb_l, p1_amb_r = _resolve_unique_bipartite(pass1_edges)
    for i, j in p1_unique:
        result.matched[i] = persisted_anchors[j]
        used_incoming.add(i)
        used_anchors.add(j)
    ambiguous_incoming.update(p1_amb_l)
    used_incoming.update(p1_amb_l)
    used_anchors.update(p1_amb_r)

    # Pass 2: high-confidence overlap (same normalized text + strong IoU or close start)
    # Build complete candidate graph first so 1-to-N / N-to-1 collisions are detected as ambiguous.
    timed_anchors = defaultdict(list)
    longest_duration = defaultdict(int)
    for j, anchor in enumerate(persisted_anchors):
        if j not in used_anchors:
            for digest in anchor_hashes[j]:
                timed_anchors[digest].append((anchor.start_ms, j))
                longest_duration[digest] = max(longest_duration[digest], anchor.end_ms - anchor.start_ms)
    for candidates in timed_anchors.values():
        candidates.sort()
    pass2_edges: List[Tuple[int, int]] = []
    for i, seg in enumerate(incoming_segments):
        if i in used_incoming:
            continue
        seg_hash = incoming_hashes[i]
        candidates = timed_anchors.get(seg_hash, [])
        if not candidates:
            continue
        if iou_threshold > 0:
            # A positive overlap requires start < cue end and start + duration > cue start.
            earliest = seg.start_time - longest_duration[seg_hash]
            first = bisect_right(candidates, (earliest, len(persisted_anchors)))
            last = bisect_left(candidates, (seg.end_time, -1))
            candidates = candidates[first:last]
        for _, j in candidates:
            anchor = persisted_anchors[j]
            iou = _interval_iou(seg.start_time, seg.end_time, anchor.start_ms, anchor.end_ms)
            close_start = abs(seg.start_time - anchor.start_ms) <= start_tolerance_ms
            if iou >= iou_threshold or (close_start and iou > 0.0):
                pass2_edges.append((i, j))
    p2_unique, p2_amb_l, p2_amb_r = _resolve_unique_bipartite(pass2_edges)
    for i, j in p2_unique:
        result.matched[i] = persisted_anchors[j]
        used_incoming.add(i)
        used_anchors.add(j)
    ambiguous_incoming.update(p2_amb_l)
    used_incoming.update(p2_amb_l)
    used_anchors.update(p2_amb_r)

    result.ambiguous_indices = sorted(ambiguous_incoming)
    result.unmatched_indices = [
        i for i in range(len(incoming_segments)) if i not in result.matched and i not in ambiguous_incoming
    ]
    return result


def apply_recovered_identities(
    segments: Sequence[ASRDataSeg],
    persisted_anchors: Sequence[PersistedSegmentAnchor],
    *,
    restore_frozen_fields: bool = True,
) -> IdentityRecoveryResult:
    """Attach recovered segment_ids and optionally restore frozen review metadata.

    Ambiguous or unmatched segments receive fresh segment_ids and NEVER inherit
    frozen review_status from persisted state.
    """
    recovery = recover_segment_identities(segments, persisted_anchors)
    used_ids = set()

    for idx, anchor in recovery.matched.items():
        seg = segments[idx]
        seg.segment_id = anchor.segment_id
        if anchor.original_asr_text:
            seg.original_asr_text = anchor.original_asr_text
        used_ids.add(anchor.segment_id)
        if anchor.source_gap_id and not seg.source_gap_id:
            seg.source_gap_id = anchor.source_gap_id
        if restore_frozen_fields:
            anchor.restore_translation(seg)

    for idx in recovery.ambiguous_indices:
        seg = segments[idx]
        # Force fresh identity and clear any stale frozen status on conflict.
        seg.segment_id = new_segment_id()
        used_ids.add(seg.segment_id)
        if seg.review_status == "frozen":
            seg.review_status = "pending"

    for idx in recovery.unmatched_indices:
        seg = segments[idx]
        if not seg.segment_id or seg.segment_id in used_ids:
            seg.segment_id = new_segment_id()
        used_ids.add(seg.segment_id)
        if seg.review_status == "frozen":
            seg.review_status = "pending"

    return recovery
