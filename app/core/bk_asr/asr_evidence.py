"""Three-layer ASR evidence track with immutable raw word lineage and strict timing guards.

Logical layers:
1. raw_evidence (immutable): raw ASR words, raw segments, VAD spans, raw SRT digest,
   protected by an integrity digest (raw_evidence_digest).
2. derived_verification: hallucination decisions, boundary refinement events,
   heterogeneous verifier evidence (including alignment_anomaly in shadow mode),
   and adopted effective_word_ids.
3. subtitle_projection: projected subtitle cues mapped back to Layer 1 via
   source_word_ids and bound to stable segment_ids once identity is established.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

from app.config import CACHE_PATH
from app.core.bk_asr.asr_data import (
    ASRDataSeg,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_UNKNOWN,
    VALID_TIMING_ORIGINS,
)
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text
from app.core.subtitle_processor.translation_state import (
    atomic_write_json,
    compute_project_identity,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("asr_evidence")

EVIDENCE_SCHEMA_VERSION = 1
EVIDENCE_VERSION = "asr-evidence-v1"
DEFAULT_PROJECTION_VERSION = "current-production-v1"

SUSPECT_TYPES = (
    "gap",
    "hallucination",
    "repetition",
    "language",
    "disagreement",
    "weak_speech",
    "alignment_anomaly",
)
ERROR_CATEGORIES = (
    "missing_speech",
    "recognition_error",
    "alignment_anomaly",
)
VERIFIER_MODES = ("shadow", "review", "active")


class UnreliableWordTimingError(ValueError):
    """Raised when estimated or unknown timestamps are passed where real word timing is required."""


def new_asr_run_id() -> str:
    return f"asr-{uuid.uuid4()}"


def is_reliable_word_timing_origin(timing_origin: str) -> bool:
    return timing_origin == TIMING_ORIGIN_REAL_WORD


def compute_config_hash(payload: Any) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def compute_text_sha256(text: str) -> str:
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RawWordEvidence:
    word_id: str
    raw_seg_index: int
    text: str
    start_ms: int
    end_ms: int
    probability: Optional[float] = None
    timing_origin: str = TIMING_ORIGIN_REAL_WORD

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word_id": self.word_id,
            "raw_seg_index": int(self.raw_seg_index),
            "text": self.text,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "probability": self.probability,
            "timing_origin": self.timing_origin,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RawWordEvidence":
        origin = str(data.get("timing_origin") or TIMING_ORIGIN_UNKNOWN)
        if origin not in VALID_TIMING_ORIGINS:
            origin = TIMING_ORIGIN_UNKNOWN
        prob = data.get("probability")
        if prob is not None:
            try:
                prob = float(prob)
                if not math.isfinite(prob):
                    prob = None
            except (TypeError, ValueError):
                prob = None
        return cls(
            word_id=str(data.get("word_id") or ""),
            raw_seg_index=int(data.get("raw_seg_index", 0)),
            text=str(data.get("text") or ""),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            probability=prob,
            timing_origin=origin,
        )


@dataclass(frozen=True)
class RawSegmentEvidence:
    raw_seg_index: int
    text: str
    start_ms: int
    end_ms: int
    word_ids: Tuple[str, ...] = ()
    no_speech_prob: Optional[float] = None
    avg_logprob: Optional[float] = None
    compression_ratio: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_seg_index": int(self.raw_seg_index),
            "text": self.text,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "word_ids": list(self.word_ids),
            "no_speech_prob": self.no_speech_prob,
            "avg_logprob": self.avg_logprob,
            "compression_ratio": self.compression_ratio,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RawSegmentEvidence":
        def _opt_float(val: Any) -> Optional[float]:
            if val is None:
                return None
            try:
                f = float(val)
                return f if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        return cls(
            raw_seg_index=int(data.get("raw_seg_index", 0)),
            text=str(data.get("text") or ""),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            word_ids=tuple(str(w) for w in (data.get("word_ids") or ()) if w),
            no_speech_prob=_opt_float(data.get("no_speech_prob")),
            avg_logprob=_opt_float(data.get("avg_logprob")),
            compression_ratio=_opt_float(data.get("compression_ratio")),
        )


@dataclass(frozen=True)
class RawASREvidence:
    """Layer 1: Immutable raw ASR output evidence with integrity checksum."""

    words: Tuple[RawWordEvidence, ...] = ()
    raw_segments: Tuple[RawSegmentEvidence, ...] = ()
    vad_speech_spans: Tuple[Dict[str, Any], ...] = ()
    raw_srt_sha256: str = ""
    raw_evidence_digest: str = ""

    def compute_digest(self) -> str:
        canonical = {
            "words": [w.to_dict() for w in self.words],
            "raw_segments": [s.to_dict() for s in self.raw_segments],
            "vad_speech_spans": list(self.vad_speech_spans),
            "raw_srt_sha256": self.raw_srt_sha256,
        }
        return hashlib.sha256(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def verify_integrity(self) -> bool:
        if not self.raw_evidence_digest:
            return False
        return self.raw_evidence_digest == self.compute_digest()

    def to_dict(self) -> Dict[str, Any]:
        digest = self.raw_evidence_digest or self.compute_digest()
        return {
            "raw_evidence_digest": digest,
            "raw_srt_sha256": self.raw_srt_sha256,
            "words": [w.to_dict() for w in self.words],
            "raw_segments": [s.to_dict() for s in self.raw_segments],
            "vad_speech_spans": list(self.vad_speech_spans),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RawASREvidence":
        words = tuple(RawWordEvidence.from_dict(item) for item in (data.get("words") or ()))
        raw_segments = tuple(
            RawSegmentEvidence.from_dict(item) for item in (data.get("raw_segments") or ())
        )
        vad_spans = tuple(dict(span) for span in (data.get("vad_speech_spans") or ()) if isinstance(span, dict))
        raw_srt_sha256 = str(data.get("raw_srt_sha256") or "")
        digest = str(data.get("raw_evidence_digest") or "")
        obj = cls(
            words=words,
            raw_segments=raw_segments,
            vad_speech_spans=vad_spans,
            raw_srt_sha256=raw_srt_sha256,
            raw_evidence_digest=digest,
        )
        if not digest:
            obj = cls(
                words=words,
                raw_segments=raw_segments,
                vad_speech_spans=vad_spans,
                raw_srt_sha256=raw_srt_sha256,
                raw_evidence_digest=obj.compute_digest(),
            )
        return obj


@dataclass
class ASRVerificationEvidence:
    """Structured heterogeneous verifier evidence (defaults to shadow mode)."""

    evidence_id: str
    asr_run_id: str = ""
    segment_id: Optional[str] = None
    gap_id: Optional[str] = None
    start_ms: int = 0
    end_ms: int = 0
    suspect_type: str = "gap"
    error_category: str = "missing_speech"
    primary_text: str = ""
    secondary_text: str = ""
    audio_source: str = "original"
    vad_probability: Optional[float] = None
    energy_db: Optional[float] = None
    decision: str = "shadow_logged"
    reason_codes: List[str] = field(default_factory=list)
    mode: str = "shadow"
    source_word_ids: List[str] = field(default_factory=list)
    dedup_status: str = "unique"
    linked_gap_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "asr_run_id": self.asr_run_id,
            "segment_id": self.segment_id,
            "gap_id": self.gap_id,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "suspect_type": self.suspect_type,
            "error_category": self.error_category,
            "primary_text": self.primary_text,
            "secondary_text": self.secondary_text,
            "audio_source": self.audio_source,
            "vad_probability": self.vad_probability,
            "energy_db": self.energy_db,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "mode": self.mode,
            "source_word_ids": list(self.source_word_ids),
            "dedup_status": self.dedup_status,
            "linked_gap_id": self.linked_gap_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ASRVerificationEvidence":
        suspect_type = str(data.get("suspect_type") or "gap")
        if suspect_type not in SUSPECT_TYPES:
            suspect_type = "gap"
        error_category = str(data.get("error_category") or "missing_speech")
        if error_category not in ERROR_CATEGORIES:
            error_category = "missing_speech"
        mode = str(data.get("mode") or "shadow")
        if mode not in VERIFIER_MODES:
            mode = "shadow"
        return cls(
            evidence_id=str(data.get("evidence_id") or f"ev-{uuid.uuid4()}"),
            asr_run_id=str(data.get("asr_run_id") or ""),
            segment_id=data.get("segment_id"),
            gap_id=data.get("gap_id"),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            suspect_type=suspect_type,
            error_category=error_category,
            primary_text=str(data.get("primary_text") or ""),
            secondary_text=str(data.get("secondary_text") or ""),
            audio_source=str(data.get("audio_source") or "original"),
            vad_probability=data.get("vad_probability"),
            energy_db=data.get("energy_db"),
            decision=str(data.get("decision") or "shadow_logged"),
            reason_codes=[str(c) for c in (data.get("reason_codes") or ())],
            mode=mode,
            source_word_ids=[str(w) for w in (data.get("source_word_ids") or ()) if w],
            dedup_status=str(data.get("dedup_status") or "unique"),
            linked_gap_id=data.get("linked_gap_id"),
        )


@dataclass
class DerivedVerificationEvidence:
    """Layer 2: Derived filtering, verification, and effective word stream evidence."""

    hallucination_filter_version: str = ""
    refiner_version: str = ""
    filter_status: str = ""
    decisions: List[Dict[str, Any]] = field(default_factory=list)
    refinement_events: List[Dict[str, Any]] = field(default_factory=list)
    verifier_evidence: List[ASRVerificationEvidence] = field(default_factory=list)
    effective_word_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hallucination_filter_version": self.hallucination_filter_version,
            "refiner_version": self.refiner_version,
            "filter_status": self.filter_status,
            "decisions": list(self.decisions),
            "refinement_events": list(self.refinement_events),
            "verifier_evidence": [ev.to_dict() for ev in self.verifier_evidence],
            "effective_word_ids": list(self.effective_word_ids),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DerivedVerificationEvidence":
        return cls(
            hallucination_filter_version=str(data.get("hallucination_filter_version") or ""),
            refiner_version=str(data.get("refiner_version") or ""),
            filter_status=str(data.get("filter_status") or ""),
            decisions=[dict(d) for d in (data.get("decisions") or ()) if isinstance(d, dict)],
            refinement_events=[dict(e) for e in (data.get("refinement_events") or ()) if isinstance(e, dict)],
            verifier_evidence=[
                ASRVerificationEvidence.from_dict(ev)
                for ev in (data.get("verifier_evidence") or ())
                if isinstance(ev, dict)
            ],
            effective_word_ids=[str(w) for w in (data.get("effective_word_ids") or ()) if w],
        )


@dataclass
class SubtitleCueProjection:
    """Layer 3 cue record projecting raw word lineage onto a display subtitle cue."""

    cue_index: int
    start_ms: int
    end_ms: int
    text: str
    segment_id: str = ""
    timing_origin: str = TIMING_ORIGIN_UNKNOWN
    alignment_status: str = "unmapped"
    source_word_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cue_index": int(self.cue_index),
            "segment_id": self.segment_id,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "text": self.text,
            "timing_origin": self.timing_origin,
            "alignment_status": self.alignment_status,
            "source_word_ids": list(self.source_word_ids),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubtitleCueProjection":
        origin = str(data.get("timing_origin") or TIMING_ORIGIN_UNKNOWN)
        if origin not in VALID_TIMING_ORIGINS:
            origin = TIMING_ORIGIN_UNKNOWN
        return cls(
            cue_index=int(data.get("cue_index", 0)),
            segment_id=str(data.get("segment_id") or ""),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            text=str(data.get("text") or ""),
            timing_origin=origin,
            alignment_status=str(data.get("alignment_status") or "unmapped"),
            source_word_ids=[str(w) for w in (data.get("source_word_ids") or ()) if w],
        )


def unique_word_owners(cues):
    """Keep ambiguous word lineage unbound, even before segment IDs are assigned."""
    owners = {}
    for cue in cues:
        for word_id in cue.source_word_ids:
            if owners.setdefault(word_id, cue) is not cue:
                owners[word_id] = None
    return owners


def cue_for_words(owners, word_ids):
    if not word_ids:
        return None
    cue = owners.get(word_ids[0])
    return cue if cue and all(owners.get(wid) is cue for wid in word_ids) else None


@dataclass
class SubtitleProjectionEvidence:
    """Layer 3: Subtitle cue projections with source_word_ids lineage."""

    projection_version: str = DEFAULT_PROJECTION_VERSION
    timing_adjusted_by: str = ""
    backend_requested: str = "legacy"
    backend_applied: str = "legacy"
    fallback_reason: str = ""
    cues: List[SubtitleCueProjection] = field(default_factory=list)

    def matches_segments(self, segments: Sequence[ASRDataSeg]) -> bool:
        return len(self.cues) == len(segments) and all(
            (cue.text.strip(), cue.start_ms, cue.end_ms)
            == (seg.text.strip(), seg.start_time, seg.end_time)
            for cue, seg in zip(self.cues, segments)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "projection_version": self.projection_version,
            "timing_adjusted_by": self.timing_adjusted_by,
            "backend_requested": self.backend_requested,
            "backend_applied": self.backend_applied,
            "fallback_reason": self.fallback_reason,
            "cues": [c.to_dict() for c in self.cues],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubtitleProjectionEvidence":
        return cls(
            projection_version=str(data.get("projection_version") or DEFAULT_PROJECTION_VERSION),
            timing_adjusted_by=str(data.get("timing_adjusted_by") or ""),
            backend_requested=str(data.get("backend_requested") or "legacy"),
            backend_applied=str(data.get("backend_applied") or "legacy"),
            fallback_reason=str(data.get("fallback_reason") or ""),
            cues=[
                SubtitleCueProjection.from_dict(c)
                for c in (data.get("cues") or ())
                if isinstance(c, dict)
            ],
        )


@dataclass
class ASREvidenceTrack:
    """Complete three-layer ASR evidence track persisted across ASR cache & project sidecars."""

    asr_run_id: str
    audio_sha256: str = ""
    audio_crc32: str = ""
    config_hash: str = ""
    cache_key: str = ""
    asr_engine: str = ""
    model_name: str = ""
    language: str = ""
    detected_language: str = ""
    audio_duration_ms: Optional[int] = None
    timing_origin: str = TIMING_ORIGIN_UNKNOWN
    legacy_cache_degraded: bool = False
    evidence_schema_version: int = EVIDENCE_SCHEMA_VERSION
    evidence_version: str = EVIDENCE_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    raw_evidence: RawASREvidence = field(default_factory=RawASREvidence)
    derived_verification: DerivedVerificationEvidence = field(default_factory=DerivedVerificationEvidence)
    subtitle_projection: SubtitleProjectionEvidence = field(default_factory=SubtitleProjectionEvidence)
    recovered_from_cache: bool = False

    def __post_init__(self) -> None:
        if self.timing_origin not in VALID_TIMING_ORIGINS:
            self.timing_origin = TIMING_ORIGIN_UNKNOWN
        if not self.raw_evidence.raw_evidence_digest:
            self.raw_evidence = RawASREvidence(
                words=self.raw_evidence.words,
                raw_segments=self.raw_evidence.raw_segments,
                vad_speech_spans=self.raw_evidence.vad_speech_spans,
                raw_srt_sha256=self.raw_evidence.raw_srt_sha256,
                raw_evidence_digest=self.raw_evidence.compute_digest(),
            )

    def is_reliable_word_timing(self) -> bool:
        """True ONLY for intact, verified real word-level ASR timestamps.

        Explicitly rejects estimated_timestamp, unknown_timestamp, legacy degraded
        cache entries, empty word streams, or tampered raw_evidence.
        """
        if self.legacy_cache_degraded:
            return False
        if self.timing_origin != TIMING_ORIGIN_REAL_WORD:
            return False
        if not self.raw_evidence.words:
            return False
        if not self.raw_evidence.verify_integrity():
            return False
        return all(
            w.timing_origin == TIMING_ORIGIN_REAL_WORD and w.end_ms >= w.start_ms
            for w in self.raw_evidence.words
        )

    def effective_words(self) -> List[RawWordEvidence]:
        ids = self.derived_verification.effective_word_ids
        if ids:
            by_id = {w.word_id: w for w in self.raw_evidence.words}
            return [by_id[wid] for wid in ids if wid in by_id]
        if self.derived_verification.filter_status or self.subtitle_projection.cues or self.raw_evidence.raw_srt_sha256:
            return []  # No retained cue mapped to a raw word.
        return list(self.raw_evidence.words)  # Raw-only input, before projection.

    def require_reliable_word_timing(self, consumer: str = "acoustic_evidence") -> Tuple[RawWordEvidence, ...]:
        """Hard guard preventing fake/estimated timestamps from entering acoustic analysis."""
        if not self.is_reliable_word_timing():
            raise UnreliableWordTimingError(
                f"{consumer} requires real_word_timestamp evidence; "
                f"got timing_origin={self.timing_origin!r}, "
                f"legacy_cache_degraded={self.legacy_cache_degraded}, "
                f"word_count={len(self.raw_evidence.words)}"
            )
        return self.raw_evidence.words

    def validate_cache_match(
        self,
        *,
        expected_audio_sha256: str = "",
        expected_config_hash: str = "",
        expected_cache_key: str = "",
    ) -> bool:
        if self.evidence_schema_version > EVIDENCE_SCHEMA_VERSION:
            logger.warning(
                "ASREvidenceTrack schema_version=%s 高于当前版本 %s，拒绝直接复用缓存证据",
                self.evidence_schema_version,
                EVIDENCE_SCHEMA_VERSION,
            )
            return False
        if not self.raw_evidence.verify_integrity():
            return False
        if expected_audio_sha256 and self.audio_sha256 and self.audio_sha256 != expected_audio_sha256:
            return False
        if expected_config_hash and self.config_hash and self.config_hash != expected_config_hash:
            return False
        if expected_cache_key and self.cache_key and self.cache_key != expected_cache_key:
            return False
        return True

    def apply_to_segments(self, segments: Sequence[ASRDataSeg]) -> None:
        """Attach Layer 3 source_word_ids & timing_origin metadata onto ASRDataSeg objects."""
        cues = self.subtitle_projection.cues
        if not cues or len(cues) != len(segments):
            for seg in segments:
                if not seg.timing_origin:
                    seg.timing_origin = self.timing_origin
            return
        for seg, cue in zip(segments, cues):
            if normalize_asr_text(seg.text) == normalize_asr_text(cue.text):
                seg.source_word_ids = list(cue.source_word_ids)
                seg.timing_origin = cue.timing_origin
                if cue.segment_id and not seg.segment_id:
                    seg.segment_id = cue.segment_id
            elif not seg.timing_origin:
                seg.timing_origin = self.timing_origin

    def bind_segment_ids(
        self,
        segments: Sequence[ASRDataSeg],
        *,
        source_texts: Optional[Mapping[str, str]] = None,
    ) -> int:
        """Bind Layer 3 IDs for matching cue boundaries and original text, returning updates."""
        cues = self.subtitle_projection.cues
        source_texts = source_texts or {}
        cue_keys = [(cue.start_ms, cue.end_ms, cue.text.strip()) for cue in cues]
        segment_keys = [
            (seg.start_time, seg.end_time, source_texts.get(seg.segment_id, seg.text).strip())
            for seg in segments
        ]
        if cue_keys == segment_keys:
            pairs = zip(cues, segments)
        else:
            # Cleanup can remove cues and shift every following row index.
            cue_counts = Counter(cue_keys)
            segment_counts = Counter(segment_keys)
            segments_by_key = dict(zip(segment_keys, segments))
            pairs = (
                (cue, segments_by_key[key])
                for cue, key in zip(cues, cue_keys)
                if cue_counts[key] == segment_counts[key] == 1
            )

        bound_ids = {cue.segment_id for cue in cues if cue.segment_id}
        segment_ids = Counter(seg.segment_id for seg in segments if seg.segment_id)
        updated = 0
        for cue, seg in pairs:
            if segment_ids[seg.segment_id] != 1 or seg.segment_id in bound_ids:
                continue
            if segment_ids[cue.segment_id]:
                continue
            cue.segment_id = seg.segment_id
            updated += 1
        return updated

    def sync_projection_timings(
        self,
        segments: Sequence[ASRDataSeg],
        *,
        adjusted_by: str = "",
    ) -> None:
        """Update ONLY Layer 3 projected cue display timings while preserving immutable Layer 1."""
        cues = self.subtitle_projection.cues
        if len(cues) != len(segments):
            return
        for seg, cue in zip(segments, cues):
            if normalize_asr_text(seg.text) == normalize_asr_text(cue.text):
                cue.start_ms = int(seg.start_time)
                cue.end_ms = int(seg.end_time)
        if adjusted_by:
            self.subtitle_projection.timing_adjusted_by = adjusted_by

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_schema_version": self.evidence_schema_version,
            "evidence_version": self.evidence_version,
            "asr_run_id": self.asr_run_id,
            "audio_sha256": self.audio_sha256,
            "audio_crc32": self.audio_crc32,
            "config_hash": self.config_hash,
            "cache_key": self.cache_key,
            "asr_engine": self.asr_engine,
            "model_name": self.model_name,
            "language": self.language,
            "detected_language": self.detected_language,
            "audio_duration_ms": self.audio_duration_ms,
            "timing_origin": self.timing_origin,
            "legacy_cache_degraded": self.legacy_cache_degraded,
            "created_at": self.created_at,
            "raw_evidence": self.raw_evidence.to_dict(),
            "derived_verification": self.derived_verification.to_dict(),
            "subtitle_projection": self.subtitle_projection.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        recovered_from_cache: bool = False,
    ) -> "ASREvidenceTrack":
        origin = str(data.get("timing_origin") or TIMING_ORIGIN_UNKNOWN)
        if origin not in VALID_TIMING_ORIGINS:
            origin = TIMING_ORIGIN_UNKNOWN
        duration_ms = data.get("audio_duration_ms")
        if duration_ms is not None:
            try:
                duration_ms = int(duration_ms)
            except (TypeError, ValueError):
                duration_ms = None
        return cls(
            evidence_schema_version=int(data.get("evidence_schema_version", 1)),
            evidence_version=str(data.get("evidence_version") or EVIDENCE_VERSION),
            asr_run_id=str(data.get("asr_run_id") or new_asr_run_id()),
            audio_sha256=str(data.get("audio_sha256") or ""),
            audio_crc32=str(data.get("audio_crc32") or ""),
            config_hash=str(data.get("config_hash") or ""),
            cache_key=str(data.get("cache_key") or ""),
            asr_engine=str(data.get("asr_engine") or ""),
            model_name=str(data.get("model_name") or ""),
            language=str(data.get("language") or ""),
            detected_language=str(data.get("detected_language") or ""),
            audio_duration_ms=duration_ms,
            timing_origin=origin,
            legacy_cache_degraded=bool(data.get("legacy_cache_degraded", False)),
            created_at=str(data.get("created_at") or datetime.now(timezone.utc).isoformat()),
            raw_evidence=RawASREvidence.from_dict(data.get("raw_evidence") or {}),
            derived_verification=DerivedVerificationEvidence.from_dict(
                data.get("derived_verification") or {}
            ),
            subtitle_projection=SubtitleProjectionEvidence.from_dict(
                data.get("subtitle_projection") or {}
            ),
            recovered_from_cache=recovered_from_cache,
        )

    def save(self, path: Path, *, keep_backup: bool = True) -> None:
        atomic_write_json(path, self.to_dict(), keep_backup=keep_backup)

    @classmethod
    def load(cls, path: Path) -> Optional["ASREvidenceTrack"]:
        bak_path = Path(str(path) + ".bak")
        for candidate, is_bak in ((path, False), (bak_path, True)):
            if not candidate.is_file():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and payload.get("asr_run_id"):
                    track = cls.from_dict(payload)
                    if is_bak:
                        logger.warning("主 ASR 证据文件损坏，已从备份恢复：%s", candidate)
                    return track
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("读取 ASR 证据文件失败 %s: %s", candidate, exc)
        return None


def project_evidence_path(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Path, str, str, str]:
    resolved_sub = resolve_project_source(subtitle_path, video_path)
    project_id, label, media_fp = compute_project_identity(resolved_sub, video_path)
    base_dir = resolve_project_store_dir(
        resolved_sub, video_path, subdir_name="asr_evidence"
    )
    if base_dir.parent == Path(CACHE_PATH):
        path = base_dir / f"{project_id}.json"
    else:
        path = base_dir / f"asr_evidence.{project_id}.json"
    return path, project_id, label, media_fp


def load_project_evidence(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Optional[ASREvidenceTrack], Path]:
    path, _pid, _label, _fp = project_evidence_path(subtitle_path, video_path)
    return ASREvidenceTrack.load(path), path


def _map_cues_to_raw_words(
    cues: Sequence[ASRDataSeg],
    raw_words: Sequence[RawWordEvidence],
    *,
    default_origin: str,
) -> Tuple[List[SubtitleCueProjection], List[str]]:
    """Read-only sequential alignment of projected cues back to Layer 1 word_ids."""
    projections: List[SubtitleCueProjection] = []
    effective_word_ids: List[str] = []
    seen_word_ids: set[str] = set()

    if not raw_words:
        for idx, seg in enumerate(cues, 1):
            projections.append(
                SubtitleCueProjection(
                    cue_index=idx,
                    segment_id=seg.segment_id,
                    start_ms=int(seg.start_time),
                    end_ms=int(seg.end_time),
                    text=seg.text,
                    timing_origin=seg.timing_origin or default_origin,
                    alignment_status="unmapped",
                    source_word_ids=[],
                )
            )
        return projections, effective_word_ids

    word_norms = [normalize_asr_text(w.text) for w in raw_words]
    total = len(raw_words)
    cursor = 0

    def _slice_overlap_ms(slice_words: Sequence[RawWordEvidence], a: int, b: int) -> int:
        ov = 0
        for cw in slice_words:
            if cw.end_ms > cw.start_ms:
                ov += max(0, min(cw.end_ms, b) - max(cw.start_ms, a))
            elif a <= cw.start_ms <= b:
                ov += 1
        return ov

    def _next_has_own_slice(
        from_idx: int,
        next_seg: ASRDataSeg,
        next_target: str,
        after_next_seg: Optional[ASRDataSeg] = None,
    ) -> bool:
        """Whether the next cue still has a matching word run after ``from_idx`` that belongs to it."""
        for start_idx in range(from_idx, total):
            w0 = raw_words[start_idx]
            if w0.start_ms > next_seg.end_time + 800:
                return False
            if w0.end_ms < next_seg.start_time - 800:
                continue
            acc = ""
            for end_idx in range(start_idx, total):
                if raw_words[end_idx].start_ms > next_seg.end_time + 800:
                    break
                acc += word_norms[end_idx]
                if acc == next_target:
                    cand = raw_words[start_idx:end_idx + 1]
                    ov_self = _slice_overlap_ms(cand, int(next_seg.start_time), int(next_seg.end_time))
                    ov_after = (
                        _slice_overlap_ms(cand, int(after_next_seg.start_time), int(after_next_seg.end_time))
                        if after_next_seg is not None
                        else 0
                    )
                    if ov_self > 0 and ov_self >= ov_after:
                        return True
                    break
                if len(acc) > len(next_target) or not next_target.startswith(acc):
                    break
        return False

    def _next_claims_slice(
        min_start: int,
        cand_start: int,
        cand_word_end: int,
        next_seg: ASRDataSeg,
        next_target: str,
    ) -> bool:
        """Whether ``next_seg`` matches a word run covering ``[cand_start, cand_word_end)``."""
        if not next_target:
            return False
        scan_from = max(min_start, cand_start - len(next_target) - 8)
        for s in range(scan_from, cand_start + 1):
            w0 = raw_words[s]
            if w0.start_ms > next_seg.end_time + 800:
                break
            if w0.end_ms < next_seg.start_time - 1500:
                continue
            acc = ""
            for e in range(s, total):
                if raw_words[e].start_ms > next_seg.end_time + 800:
                    break
                acc += word_norms[e]
                if acc == next_target:
                    if e + 1 >= cand_word_end:
                        return True
                    break
                if len(acc) > len(next_target) or not next_target.startswith(acc):
                    break
        return False

    for idx, seg in enumerate(cues, 1):
        target = normalize_asr_text(seg.text)
        found_slice: Optional[Tuple[int, int]] = None
        next_seg = cues[idx] if idx < len(cues) else None
        next_target = normalize_asr_text(next_seg.text) if next_seg is not None else ""
        after_next_seg = cues[idx + 1] if idx + 1 < len(cues) else None

        if target:
            def _collect_matches(allow_earlier_lead: bool) -> List[Tuple[int, int, int, bool]]:
                # Returns list of (start_idx, end_excl, overlap_ms, stolen_from_next)
                matches: List[Tuple[int, int, int, bool]] = []
                limit = min(total, cursor + 60) if allow_earlier_lead else total
                for start_idx in range(cursor, limit):
                    w0 = raw_words[start_idx]
                    if w0.start_ms > seg.end_time + 800:
                        break
                    if not allow_earlier_lead and w0.end_ms < seg.start_time - 800:
                        continue
                    acc = ""
                    end_limit = min(total, start_idx + 32) if allow_earlier_lead else total
                    for end_idx in range(start_idx, end_limit):
                        w = raw_words[end_idx]
                        if w.start_ms > seg.end_time + (60_000 if allow_earlier_lead else 800):
                            break
                        acc += word_norms[end_idx]
                        if acc == target:
                            k = end_idx + 1
                            while (
                                k < total
                                and not word_norms[k]
                                and raw_words[k].end_ms <= max(seg.end_time, w.end_ms) + 250
                                and raw_words[k].text in seg.text
                            ):
                                k += 1
                            cand = raw_words[start_idx:k]
                            if not allow_earlier_lead or any(
                                cw.end_ms >= seg.start_time - 1500 and cw.start_ms <= seg.end_time + 1500
                                for cw in cand
                            ):
                                ov = _slice_overlap_ms(cand, int(seg.start_time), int(seg.end_time))
                                ov_next = (
                                    _slice_overlap_ms(cand, int(next_seg.start_time), int(next_seg.end_time))
                                    if next_seg is not None
                                    else 0
                                )
                                # A run sitting mostly inside the next cue belongs to it when
                                # the next cue uses these words and has no own run afterward.
                                # A boundary drift of a few ms must not hand it to this cue.
                                stolen = bool(
                                    next_seg is not None
                                    and ov_next > 0
                                    and (
                                        ov == 0
                                        or (
                                            ov_next > ov
                                            and target in next_target
                                            and (
                                                next_target.startswith(target)
                                                or _next_claims_slice(cursor, start_idx, end_idx + 1, next_seg, next_target)
                                            )
                                            and not _next_has_own_slice(k, next_seg, next_target, after_next_seg)
                                        )
                                    )
                                )
                                matches.append((start_idx, k, ov, stolen))
                            break
                        if len(acc) > len(target) or not target.startswith(acc):
                            break
                    if not allow_earlier_lead and matches and matches[-1][2] > 0 and not matches[-1][3]:
                        break
                return matches

            candidates = _collect_matches(allow_earlier_lead=False)
            usable = [m for m in candidates if not m[3]]
            if not usable or all(m[2] == 0 for m in usable):
                fb_candidates = _collect_matches(allow_earlier_lead=True)
                seen_pairs = {(m[0], m[1]) for m in candidates}
                for m in fb_candidates:
                    if (m[0], m[1]) not in seen_pairs:
                        candidates.append(m)
                        seen_pairs.add((m[0], m[1]))
            non_stolen = [m for m in candidates if not m[3]]
            if non_stolen:
                # Prefer actual overlap with this cue, then earliest word-stream index.
                best = min(non_stolen, key=lambda m: (0 if m[2] > 0 else 1, m[0]))
                found_slice = (best[0], best[1])
                cursor = best[1]

        if found_slice is not None:
            start_i, end_i = found_slice
            slice_words = raw_words[start_i:end_i]
            wids = [w.word_id for w in slice_words]
            for wid in wids:
                if wid not in seen_word_ids:
                    seen_word_ids.add(wid)
                    effective_word_ids.append(wid)
            cue_origin = (
                TIMING_ORIGIN_REAL_WORD
                if all(w.timing_origin == TIMING_ORIGIN_REAL_WORD for w in slice_words)
                else default_origin
            )
            if all(w.end_ms <= w.start_ms for w in slice_words):
                align_status = "zero_duration_words"
            elif (
                all(w.start_ms > seg.end_time for w in slice_words)
                or all(w.end_ms < seg.start_time for w in slice_words)
            ):
                align_status = "boundary_disjoint"
            else:
                align_status = "exact_word_mapped"
            projections.append(
                SubtitleCueProjection(
                    cue_index=idx,
                    segment_id=seg.segment_id,
                    start_ms=int(seg.start_time),
                    end_ms=int(seg.end_time),
                    text=seg.text,
                    timing_origin=cue_origin,
                    alignment_status=align_status,
                    source_word_ids=wids,
                )
            )
        else:
            projections.append(
                SubtitleCueProjection(
                    cue_index=idx,
                    segment_id=seg.segment_id,
                    start_ms=int(seg.start_time),
                    end_ms=int(seg.end_time),
                    text=seg.text,
                    timing_origin=TIMING_ORIGIN_UNKNOWN,
                    alignment_status="partial_or_retranscribed",
                    source_word_ids=[],
                )
            )
    return projections, effective_word_ids


def build_from_faster_whisper(
    *,
    metadata_segments: Optional[Sequence[Dict[str, Any]]],
    kept_segments: Sequence[ASRDataSeg],
    raw_srt: str = "",
    decisions: Optional[Sequence[Dict[str, Any]]] = None,
    refinement_events: Optional[Sequence[Dict[str, Any]]] = None,
    filter_status: str = "",
    hallucination_filter_version: str = "",
    refiner_version: str = "",
    audio_sha256: str = "",
    audio_crc32: str = "",
    config_hash: str = "",
    cache_key: str = "",
    model_name: str = "",
    language: str = "",
    detected_language: str = "",
    audio_duration_seconds: Optional[float] = None,
    asr_run_id: Optional[str] = None,
    vad_speech_spans: Optional[Sequence[Dict[str, Any]]] = None,
) -> ASREvidenceTrack:
    """Build a three-layer ASREvidenceTrack from Faster-Whisper raw JSON & production output."""
    run_id = asr_run_id or new_asr_run_id()
    raw_words: List[RawWordEvidence] = []
    raw_segments: List[RawSegmentEvidence] = []
    word_counter = 0

    for seg_idx, item in enumerate(metadata_segments or ()):
        if not isinstance(item, dict):
            continue
        seg_word_ids: List[str] = []
        for raw_w in item.get("words") or ():
            if not isinstance(raw_w, dict):
                continue
            text = str(raw_w.get("word") or "").strip()
            start = raw_w.get("start")
            end = raw_w.get("end")
            if (
                not text
                or not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                or end < start
            ):
                continue
            prob = raw_w.get("probability")
            if prob is not None:
                try:
                    prob = float(prob)
                    if not math.isfinite(prob):
                        prob = None
                except (TypeError, ValueError):
                    prob = None
            wid = f"{run_id}:w:{word_counter:06d}"
            word_counter += 1
            raw_words.append(
                RawWordEvidence(
                    word_id=wid,
                    raw_seg_index=seg_idx,
                    text=text,
                    start_ms=round(float(start) * 1000),
                    end_ms=round(float(end) * 1000),
                    probability=prob,
                    timing_origin=TIMING_ORIGIN_REAL_WORD,
                )
            )
            seg_word_ids.append(wid)

        seg_start = item.get("start", 0.0)
        seg_end = item.get("end", 0.0)
        start_ms = round(float(seg_start) * 1000) if isinstance(seg_start, (int, float)) and math.isfinite(seg_start) else 0
        end_ms = round(float(seg_end) * 1000) if isinstance(seg_end, (int, float)) and math.isfinite(seg_end) else start_ms

        def _clean_metric(val: Any) -> Optional[float]:
            if val is None:
                return None
            try:
                f = float(val)
                return f if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        raw_segments.append(
            RawSegmentEvidence(
                raw_seg_index=seg_idx,
                text=str(item.get("text") or ""),
                start_ms=start_ms,
                end_ms=end_ms,
                word_ids=tuple(seg_word_ids),
                no_speech_prob=_clean_metric(item.get("no_speech_prob")),
                avg_logprob=_clean_metric(item.get("avg_logprob")),
                compression_ratio=_clean_metric(item.get("compression_ratio")),
            )
        )

    clean_vad_spans = tuple(
        dict(span)
        for span in (vad_speech_spans or ())
        if isinstance(span, dict)
        and isinstance(span.get("start_ms"), (int, float))
        and isinstance(span.get("end_ms"), (int, float))
        and int(span["end_ms"]) > int(span["start_ms"])
    )
    track_origin = TIMING_ORIGIN_REAL_WORD if raw_words else TIMING_ORIGIN_UNKNOWN
    raw_layer = RawASREvidence(
        words=tuple(raw_words),
        raw_segments=tuple(raw_segments),
        vad_speech_spans=clean_vad_spans,
        raw_srt_sha256=compute_text_sha256(raw_srt),
    )
    raw_layer = RawASREvidence(
        words=raw_layer.words,
        raw_segments=raw_layer.raw_segments,
        vad_speech_spans=raw_layer.vad_speech_spans,
        raw_srt_sha256=raw_layer.raw_srt_sha256,
        raw_evidence_digest=raw_layer.compute_digest(),
    )

    cues, effective_word_ids = _map_cues_to_raw_words(
        kept_segments, raw_words, default_origin=track_origin
    )
    derived_layer = DerivedVerificationEvidence(
        hallucination_filter_version=hallucination_filter_version,
        refiner_version=refiner_version,
        filter_status=filter_status or "not_applicable",
        decisions=[dict(d) for d in (decisions or ()) if isinstance(d, dict)],
        refinement_events=[dict(e) for e in (refinement_events or ()) if isinstance(e, dict)],
        verifier_evidence=[],
        effective_word_ids=effective_word_ids,
    )
    projection_layer = SubtitleProjectionEvidence(
        projection_version=DEFAULT_PROJECTION_VERSION,
        cues=cues,
    )
    duration_ms = (
        round(float(audio_duration_seconds) * 1000)
        if audio_duration_seconds is not None and math.isfinite(audio_duration_seconds)
        else None
    )
    return ASREvidenceTrack(
        asr_run_id=run_id,
        audio_sha256=audio_sha256,
        audio_crc32=audio_crc32,
        config_hash=config_hash,
        cache_key=cache_key,
        asr_engine="FasterWhisperASR",
        model_name=model_name,
        language=language,
        detected_language=detected_language or language,
        audio_duration_ms=duration_ms,
        timing_origin=track_origin,
        raw_evidence=raw_layer,
        derived_verification=derived_layer,
        subtitle_projection=projection_layer,
    )


def build_from_segments(
    *,
    segments: Sequence[ASRDataSeg],
    raw_words_input: Optional[Sequence[Dict[str, Any]]] = None,
    timing_origin: str = TIMING_ORIGIN_UNKNOWN,
    legacy_cache_degraded: bool = False,
    recovered_from_cache: bool = False,
    audio_sha256: str = "",
    audio_crc32: str = "",
    config_hash: str = "",
    cache_key: str = "",
    asr_engine: str = "",
    model_name: str = "",
    language: str = "",
    asr_run_id: Optional[str] = None,
) -> ASREvidenceTrack:
    """Build a three-layer ASREvidenceTrack for generic ASR backends or degraded legacy cache hits."""
    run_id = asr_run_id or new_asr_run_id()
    normalized_origin = timing_origin if timing_origin in VALID_TIMING_ORIGINS else TIMING_ORIGIN_UNKNOWN
    raw_words: List[RawWordEvidence] = []
    if raw_words_input and normalized_origin == TIMING_ORIGIN_REAL_WORD:
        for idx, item in enumerate(raw_words_input):
            text = str(item.get("text") or item.get("word") or "").strip()
            start_ms = item.get("start_ms")
            end_ms = item.get("end_ms")
            if not text or not isinstance(start_ms, int) or not isinstance(end_ms, int) or end_ms < start_ms:
                continue
            raw_words.append(
                RawWordEvidence(
                    word_id=f"{run_id}:w:{len(raw_words):06d}",
                    raw_seg_index=int(item.get("raw_seg_index", 0)),
                    text=text,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    probability=item.get("probability"),
                    timing_origin=TIMING_ORIGIN_REAL_WORD,
                )
            )
    if normalized_origin == TIMING_ORIGIN_REAL_WORD and not raw_words:
        normalized_origin = TIMING_ORIGIN_UNKNOWN

    raw_segments = tuple(
        RawSegmentEvidence(
            raw_seg_index=idx,
            text=seg.text,
            start_ms=int(seg.start_time),
            end_ms=int(seg.end_time),
        )
        for idx, seg in enumerate(segments)
    )
    raw_layer = RawASREvidence(
        words=tuple(raw_words),
        raw_segments=raw_segments,
    )
    raw_layer = RawASREvidence(
        words=raw_layer.words,
        raw_segments=raw_layer.raw_segments,
        vad_speech_spans=(),
        raw_srt_sha256="",
        raw_evidence_digest=raw_layer.compute_digest(),
    )
    cues, effective_word_ids = _map_cues_to_raw_words(
        segments, raw_words, default_origin=normalized_origin
    )
    return ASREvidenceTrack(
        asr_run_id=run_id,
        audio_sha256=audio_sha256,
        audio_crc32=audio_crc32,
        config_hash=config_hash,
        cache_key=cache_key,
        asr_engine=asr_engine,
        model_name=model_name,
        language=language,
        detected_language=language,
        timing_origin=normalized_origin,
        legacy_cache_degraded=legacy_cache_degraded,
        recovered_from_cache=recovered_from_cache,
        raw_evidence=raw_layer,
        derived_verification=DerivedVerificationEvidence(
            filter_status="legacy_cache_degraded" if legacy_cache_degraded else "not_applicable",
            effective_word_ids=effective_word_ids,
        ),
        subtitle_projection=SubtitleProjectionEvidence(
            projection_version=DEFAULT_PROJECTION_VERSION,
            cues=cues,
        ),
    )
