"""Segmentation backend router separating Layer 1 raw ASR cache from Layer 3 projection.

Enforces Phase 3A contracts:
1. Supports `segmentation_backend` in `("legacy", "dp_experimental")` (default `"legacy"`).
2. Switching backends reuses cached Layer 1/2 raw ASR evidence without triggering GPU ASR re-runs.
3. When `dp_experimental` succeeds, marks Layer 3 projection as `backend_applied="dp_experimental"`
   so downstream `japanese_segment_refiner.py` and LLM `split.py` NEVER re-split the cues.
4. Safely degrades to `legacy` with explicit `fallback_reason` on missing real word timestamps,
   evidence schema mismatch, digest tampering, DP hard-constraint failure, or unmappable
   manually-edited / frozen subtitles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DEFAULT_PROJECTION_VERSION,
    DerivedVerificationEvidence,
    EVIDENCE_SCHEMA_VERSION,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    UnreliableWordTimingError,
    _map_cues_to_raw_words,
)
from app.core.bk_asr.dp_segmenter import (
    DP_CALIBRATED_V1_CONFIG,
    DP_CALIBRATED_V1_DIGEST,
    DPSegmenterConfig,
    segment_evidence_dp,
)
from app.core.bk_asr.japanese_segment_refiner import JapaneseSegmentRefiner, REFINER_VERSION
from app.core.entities import (
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SEGMENTATION_BACKEND_LEGACY,
    SEGMENTATION_BACKENDS,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("segmentation_router")

POST_FILTER_RAW_PROJECTION_VERSION = "post-filter-raw-v1"


@dataclass
class SegmentationRoutingOutcome:
    """Structured telemetry for a single segmentation backend projection decision."""

    backend_requested: str
    backend_applied: str
    projection_version: str
    fallback_reason: str = ""
    dp_config_digest: str = ""
    protected_segment_count: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend_requested": self.backend_requested,
            "backend_applied": self.backend_applied,
            "projection_version": self.projection_version,
            "fallback_reason": self.fallback_reason,
            "dp_config_digest": self.dp_config_digest,
            "protected_segment_count": self.protected_segment_count,
            "elapsed_ms": self.elapsed_ms,
        }


def normalize_segmentation_backend(value: Optional[str]) -> str:
    raw = str(value or SEGMENTATION_BACKEND_LEGACY).strip().lower()
    if raw in SEGMENTATION_BACKENDS:
        return raw
    return SEGMENTATION_BACKEND_LEGACY


def is_dp_segmented_track(track: Optional[ASREvidenceTrack]) -> bool:
    """True if Layer 3 projection was successfully produced by the DP experimental backend."""
    if track is None:
        return False
    proj = track.subtitle_projection
    if proj.backend_applied == SEGMENTATION_BACKEND_DP_EXPERIMENTAL:
        return True
    if proj.projection_version.startswith("dp-calibrated") and not proj.fallback_reason:
        return True
    return False


def should_skip_llm_split_for_dp(
    track: Optional[ASREvidenceTrack],
    segments: Sequence[ASRDataSeg],
) -> bool:
    """Single source of truth for skipping LLM `split.py` when DP projection matches `segments`."""
    if not segments or not is_dp_segmented_track(track):
        return False
    return bool(track.subtitle_projection.matches_segments(segments))


def extract_protected_segment_ids(project_state: Any) -> List[str]:
    """Extract segment_ids that are frozen or manually edited across any language track."""
    if project_state is None:
        return []
    segments_map = getattr(project_state, "segments", None)
    if not isinstance(segments_map, dict):
        return []
    protected: List[str] = []
    for sid, record in segments_map.items():
        if not isinstance(record, dict):
            continue
        tracks = [record]
        other = record.get("other_translations")
        if isinstance(other, dict):
            tracks.extend(v for v in other.values() if isinstance(v, dict))
        if any(
            t.get("review_status") == "frozen"
            or t.get("edit_origin") in ("user_edited", "user_requested")
            for t in tracks
        ):
            protected.append(str(sid))
    return protected


def _build_metadata_from_raw_evidence(track: ASREvidenceTrack) -> List[Dict[str, Any]]:
    """Reconstruct Whisper-like segment/word dicts purely from cached Layer 1 raw_evidence."""
    word_by_id = {w.word_id: w for w in track.raw_evidence.words}
    metadata: List[Dict[str, Any]] = []
    for rseg in track.raw_evidence.raw_segments:
        words_list = []
        for wid in rseg.word_ids:
            w = word_by_id.get(wid)
            if w is None:
                continue
            words_list.append(
                {
                    "word": w.text,
                    "start": w.start_ms / 1000.0,
                    "end": w.end_ms / 1000.0,
                    "probability": w.probability if w.probability is not None else 1.0,
                }
            )
        metadata.append(
            {
                "text": rseg.text,
                "start": rseg.start_ms / 1000.0,
                "end": rseg.end_ms / 1000.0,
                "words": words_list,
                "no_speech_prob": rseg.no_speech_prob,
                "avg_logprob": rseg.avg_logprob,
                "compression_ratio": rseg.compression_ratio,
            }
        )
    return metadata


def project_legacy_from_track(
    track: ASREvidenceTrack,
    base_segments: Sequence[ASRDataSeg],
    *,
    max_chars: int = 30,
    need_word_time_stamp: bool = False,
    requested_backend: str = SEGMENTATION_BACKEND_LEGACY,
    project_legacy_words: bool = False,
    fallback_reason: str = "",
) -> Tuple[List[ASRDataSeg], ASREvidenceTrack, SegmentationRoutingOutcome]:
    """Project legacy segmentation from cached raw evidence without re-running GPU ASR."""
    segs = [
        ASRDataSeg(
            s.text,
            s.start_time,
            s.end_time,
            s.translated_text,
            segment_id=s.segment_id,
            source_gap_id=s.source_gap_id,
            timing_origin=s.timing_origin,
            source_word_ids=list(s.source_word_ids),
        )
        for s in base_segments
    ]
    refinement_events: List[Dict[str, Any]] = list(track.derived_verification.refinement_events)
    proj_version = track.subtitle_projection.projection_version or DEFAULT_PROJECTION_VERSION

    # If the cached raw track was originally saved in post-filter raw state (e.g. cold DP run),
    # run JapaneseSegmentRefiner purely over cached Layer 1 raw_evidence when legacy is requested.
    detected_lang = (track.detected_language or track.language or "").lower()
    if (
        proj_version == POST_FILTER_RAW_PROJECTION_VERSION
        and detected_lang == "ja"
        and not need_word_time_stamp
        and track.is_reliable_word_timing()
    ):
        metadata = _build_metadata_from_raw_evidence(track)
        if metadata:
            segs, refinement_events = JapaneseSegmentRefiner(max_chars=max_chars).refine(segs, metadata)
            proj_version = DEFAULT_PROJECTION_VERSION

    cues, _eff = _map_cues_to_raw_words(
        segs,
        track.raw_evidence.words,
        default_origin=track.timing_origin,
    )
    if project_legacy_words and track.is_reliable_word_timing():
        by_id = {word.word_id: word for word in track.raw_evidence.words}
        word_segments = []
        word_cues = []
        for seg, cue in zip(segs, cues):
            words = [by_id[wid] for wid in cue.source_word_ids]
            if (words and all(w.end_ms > w.start_ms for w in words)
                    and "".join(seg.text.split()) == "".join("".join(w.text.split()) for w in words)):
                for word in words:
                    word_segments.append(ASRDataSeg(
                        word.text, word.start_ms, word.end_ms, timing_origin=word.timing_origin,
                        source_word_ids=[word.word_id],
                    ))
                    word_cues.append(SubtitleCueProjection(
                        cue_index=len(word_cues) + 1, start_ms=word.start_ms, end_ms=word.end_ms,
                        text=word.text, timing_origin=word.timing_origin,
                        alignment_status="exact_word_mapped", source_word_ids=[word.word_id],
                    ))
            else:
                cue.cue_index = len(word_cues) + 1
                word_cues.append(cue)
                word_segments.append(seg)
        segs, cues = word_segments, word_cues
    derived = DerivedVerificationEvidence.from_dict(track.derived_verification.to_dict())
    derived.refinement_events = refinement_events
    if proj_version == DEFAULT_PROJECTION_VERSION and not derived.refiner_version:
        derived.refiner_version = REFINER_VERSION

    projection = SubtitleProjectionEvidence(
        projection_version=proj_version,
        timing_adjusted_by=track.subtitle_projection.timing_adjusted_by,
        backend_requested=requested_backend,
        backend_applied=SEGMENTATION_BACKEND_LEGACY,
        fallback_reason=fallback_reason,
        cues=cues,
    )
    projected_track = ASREvidenceTrack(
        asr_run_id=track.asr_run_id,
        audio_sha256=track.audio_sha256,
        audio_crc32=track.audio_crc32,
        config_hash=track.config_hash,
        cache_key=track.cache_key,
        asr_engine=track.asr_engine,
        model_name=track.model_name,
        language=track.language,
        detected_language=track.detected_language,
        audio_duration_ms=track.audio_duration_ms,
        timing_origin=track.timing_origin,
        legacy_cache_degraded=track.legacy_cache_degraded,
        evidence_schema_version=track.evidence_schema_version,
        evidence_version=track.evidence_version,
        created_at=track.created_at,
        raw_evidence=track.raw_evidence,
        derived_verification=derived,
        subtitle_projection=projection,
        recovered_from_cache=track.recovered_from_cache,
    )
    projected_track.apply_to_segments(segs)
    outcome = SegmentationRoutingOutcome(
        backend_requested=requested_backend,
        backend_applied=SEGMENTATION_BACKEND_LEGACY,
        projection_version=proj_version,
        fallback_reason=fallback_reason,
    )
    return segs, projected_track, outcome


def apply_segmentation_backend(
    track: ASREvidenceTrack,
    legacy_segments: Sequence[ASRDataSeg],
    *,
    requested_backend: str = SEGMENTATION_BACKEND_LEGACY,
    config: DPSegmenterConfig = DP_CALIBRATED_V1_CONFIG,
    max_chars: int = 30,
    need_word_time_stamp: bool = False,
    protected_segment_ids: Optional[Sequence[str]] = None,
    project_state: Any = None,
    project_legacy_words: bool = False,
) -> Tuple[List[ASRDataSeg], ASREvidenceTrack, SegmentationRoutingOutcome]:
    """Route a raw/cached ASREvidenceTrack to `legacy` or `dp_experimental` with safe fallback.

    Never mutates Layer 1 `raw_evidence`. Never overwrites manually edited or frozen subtitles.
    """
    backend = normalize_segmentation_backend(requested_backend)
    if backend != SEGMENTATION_BACKEND_DP_EXPERIMENTAL:
        return project_legacy_from_track(
            track,
            legacy_segments,
            max_chars=max_chars,
            need_word_time_stamp=need_word_time_stamp,
            requested_backend=SEGMENTATION_BACKEND_LEGACY,
            project_legacy_words=project_legacy_words,
            fallback_reason="",
        )

    def _fallback(reason: str) -> Tuple[List[ASRDataSeg], ASREvidenceTrack, SegmentationRoutingOutcome]:
        logger.warning("DP 实验断句后端安全回退至 legacy，原因：%s", reason)
        return project_legacy_from_track(
            track,
            legacy_segments,
            max_chars=max_chars,
            need_word_time_stamp=need_word_time_stamp,
            requested_backend=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
            project_legacy_words=project_legacy_words,
            fallback_reason=reason,
        )

    # Guard 1: Word-level mode (--one_word 1) is explicitly incompatible with sentence DP
    if need_word_time_stamp:
        return _fallback("word_timestamp_mode_requested")

    # Guard 2: Schema version & Layer 1 integrity & reliable word timing checks
    if track.evidence_schema_version > EVIDENCE_SCHEMA_VERSION:
        return _fallback(
            f"evidence_schema_version_mismatch:{track.evidence_schema_version}>{EVIDENCE_SCHEMA_VERSION}"
        )
    if track.legacy_cache_degraded:
        return _fallback("legacy_cache_degraded")
    if not track.raw_evidence.verify_integrity():
        return _fallback("raw_evidence_integrity_failed")
    if not track.is_reliable_word_timing():
        return _fallback(f"unreliable_word_timing:{track.timing_origin}")

    # Guard 3: Protect manually edited or frozen subtitles from background re-segmentation
    merged_protected = list(
        dict.fromkeys(
            [*(protected_segment_ids or ()), *extract_protected_segment_ids(project_state)]
        )
    )
    if merged_protected:
        # Ensure every protected segment exists as a mappable cue on this track; if any protected
        # human work cannot be safely locked as an indivisible DP island, refuse background re-split.
        cue_by_sid = {
            c.segment_id: c
            for c in track.subtitle_projection.cues
            if c.segment_id and c.source_word_ids
        }
        unmappable = [sid for sid in merged_protected if sid not in cue_by_sid]
        if unmappable:
            return _fallback("protected_manual_or_frozen_subtitles_unmappable")

    # Execute frozen dp-calibrated-v1 segmenter
    try:
        dp_result = segment_evidence_dp(
            track,
            config=config,
            protected_segment_ids=merged_protected or None,
        )
    except UnreliableWordTimingError as exc:
        return _fallback(f"unreliable_word_timing:{exc}")
    except Exception as exc:
        return _fallback(f"dp_exception:{type(exc).__name__}")

    if dp_result.used_fallback:
        return _fallback(dp_result.fallback_reason or "dp_internal_fallback")

    # Compare against the actual retained SRT, not only the subset that mapped to words.
    retained_text = "".join("".join(seg.text.split()) for seg in legacy_segments)
    projected_text = "".join("".join(seg.text.split()) for seg in dp_result.segments)
    if retained_text != projected_text:
        return _fallback("filtered_subtitle_text_mismatch")
    if not dp_result.segments and legacy_segments:
        return _fallback("dp_empty_output")
    for idx, seg in enumerate(dp_result.segments):
        if seg.start_time < 0 or seg.end_time <= seg.start_time:
            return _fallback("dp_invalid_timestamp")
        if idx > 0 and seg.start_time < dp_result.segments[idx - 1].end_time:
            return _fallback("dp_overlapping_timeline")

    projected_track = dp_result.build_projected_track(track)
    projected_track.subtitle_projection.backend_requested = SEGMENTATION_BACKEND_DP_EXPERIMENTAL
    projected_track.subtitle_projection.backend_applied = SEGMENTATION_BACKEND_DP_EXPERIMENTAL
    projected_track.subtitle_projection.fallback_reason = ""

    outcome = SegmentationRoutingOutcome(
        backend_requested=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
        backend_applied=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
        projection_version=projected_track.subtitle_projection.projection_version,
        fallback_reason="",
        dp_config_digest=config.config_digest() if hasattr(config, "config_digest") else DP_CALIBRATED_V1_DIGEST,
        protected_segment_count=dp_result.protected_island_count,
        elapsed_ms=dp_result.elapsed_ms,
    )
    logger.info(
        "DP 实验断句后端执行完成：version=%s cues=%d protected=%d elapsed=%.2fms",
        outcome.projection_version,
        len(dp_result.segments),
        outcome.protected_segment_count,
        outcome.elapsed_ms,
    )
    return dp_result.segments, projected_track, outcome
