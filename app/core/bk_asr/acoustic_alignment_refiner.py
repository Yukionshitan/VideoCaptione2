"""Phase 3C.1 Shadow Mode Acoustic Alignment Refiner (Layer 2 derived evidence only).

Strict architectural invariants:
1. First version generates repair CANDIDATES ONLY for `leading_stretch` and `trailing_stretch`.
2. `internal_stretch`, `collapsed_word_timing`, `potential_missing_word`, and
   `complex_overlap_or_conflict` are strictly diagnose-only (never auto-repaired).
3. Combines original mixed audio, optional MDX separated vocal audio, WebRTC VAD spans,
   adaptive local noise floor, and continuous-speech checks. Dual-track conflict,
   uncertain onset/offset, or risk of clipping real speech conservatively keeps raw bounds.
4. Persists all outputs strictly as Layer 2 derived evidence bound to `word_id`,
   `asr_run_id`, `audio_hash`, `evidence_revision`, `raw_evidence_digest`, and
   `refiner_version` in Shadow Mode (`mode="shadow"`).
5. NEVER mutates Layer 1 `raw_evidence`, official subtitles, stable `segment_id`,
   manual edits, or `frozen` rows.
"""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

from app.config import CACHE_PATH
from app.core.bk_asr.asr_data import ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_diagnostics import DiagnosticsConfig, extract_vad_speech_spans
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawWordEvidence,
    SubtitleCueProjection,
)
from app.core.bk_asr.dp_segmenter import (
    DP_CALIBRATED_V1_CONFIG,
    DPSegmentationResult,
    DPSegmenterConfig,
    segment_evidence_dp,
)
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text
from app.core.bk_asr.segmentation_router import extract_protected_segment_ids
from app.core.subtitle_processor.translation_state import (
    atomic_write_json,
    project_file_lock,
    compute_audio_sha256,
    compute_project_identity,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("acoustic_alignment_refiner")

ACOUSTIC_REFINER_SCHEMA_VERSION = 1
ACOUSTIC_REFINER_VERSION = "acoustic-refiner-v1-shadow"

ANOMALY_KINDS = (
    "leading_stretch",
    "trailing_stretch",
    "internal_stretch",
    "collapsed_word_timing",
    "potential_missing_word",
    "complex_overlap_or_conflict",
)

REFINER_STATUSES = (
    "refined_candidate",
    "diagnose_only",
    "conflict_kept_raw",
    "kept_continuous_speech",
    "skipped_ambiguous_snr",
    "skipped_protected",
)

_TERMINAL_OR_COMMA_RE = re.compile(r"[。！？?!…、，,]$")
_TERMINAL_ONLY_RE = re.compile(r"(?:[。！？?!…]|\.{2,})[」』）\)\]]*$")
_HONORIFIC_PREFIX_RE = re.compile(r"^(?:お|ご)$")
_KANJI_ONLY_RE = re.compile(r"^[一-龥]+$")
_KATA_END_RE = re.compile(r"[ァ-ヺー]$")
_KATA_START_RE = re.compile(r"^[ァ-ヺー]")
_SMALL_KANA_START_RE = re.compile(r"^[っーゃゅょぁぃぅぇぉァィゥェォッャュョ・]")
_BOUND_PARTICLE_RE = re.compile(
    r"^(?:[、。，．,.！？!?…・っーゃゅょァィゥェォッャュョ]|"
    r"を|が|に|へ|の|は|で|と|も|ね|よ|か|さ|わ|ぞ|ぜ|"
    r"ます|ません|ました|です|でした|だ|ない|った|って|て|し|る|く)$"
)


@dataclass(frozen=True)
class AcousticRefinerConfig:
    """Parameterized thresholds for Shadow Mode Acoustic Alignment Refiner v1."""

    version: str = ACOUSTIC_REFINER_VERSION

    # Candidate word selection
    stretched_min_ms: int = 950
    max_stretched_chars: int = 3
    overlong_word_min_ms: int = 2500
    collapsed_word_max_ms: int = 40
    collapsed_run_min_words: int = 2

    # Frame acoustic analysis
    frame_ms: int = 10
    context_noise_pad_ms: int = 2000
    noise_floor_percentile: float = 0.15
    min_onset_snr_db: float = 7.5
    min_silence_run_ms: int = 120
    anchor_window_ms: int = 400
    pre_roll_ms: int = 80
    post_roll_ms: int = 80
    min_keep_word_ms: int = 240
    min_trim_delta_ms: int = 150
    max_trim_ratio: float = 0.88

    # Potential missing speech inside stretched span (diagnose-only)
    potential_missing_burst_ms: int = 650

    # Dual-track arbitration (original mixed audio vs MDX vocal track)
    dual_track_conflict_ms: int = 350
    mdx_clean_silence_db: float = -48.0
    mdx_clean_onset_snr_db: float = 12.0

    # Safety guards
    verify_audio_hash: bool = True
    vad_aggressiveness: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AcousticWordCandidate:
    """Single word-level Shadow Mode acoustic alignment diagnostic or repair candidate."""

    word_id: str
    asr_run_id: str
    audio_hash: str
    evidence_revision: str
    refiner_version: str
    word_text: str
    raw_seg_index: int
    anomaly_kind: str
    status: str
    raw_start_ms: int
    raw_end_ms: int
    candidate_start_ms: int
    candidate_end_ms: int
    segment_id: Optional[str] = None
    cue_index: Optional[int] = None
    mode: str = "shadow"
    acoustic_source: str = "single_track_original"
    confidence: float = 0.0
    local_noise_floor_db: Optional[float] = None
    speech_peak_db: Optional[float] = None
    onset_snr_db: Optional[float] = None
    vad_active_ratio: Optional[float] = None
    dual_track_delta_ms: Optional[int] = None
    orig_estimate_ms: Optional[int] = None
    mdx_estimate_ms: Optional[int] = None
    reason_codes: List[str] = field(default_factory=list)

    @property
    def trim_start_ms(self) -> int:
        return max(0, int(self.candidate_start_ms) - int(self.raw_start_ms))

    @property
    def trim_end_ms(self) -> int:
        return max(0, int(self.raw_end_ms) - int(self.candidate_end_ms))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word_id": self.word_id,
            "asr_run_id": self.asr_run_id,
            "audio_hash": self.audio_hash,
            "evidence_revision": self.evidence_revision,
            "refiner_version": self.refiner_version,
            "mode": "shadow",
            "word_text": self.word_text,
            "raw_seg_index": int(self.raw_seg_index),
            "segment_id": self.segment_id,
            "cue_index": self.cue_index,
            "anomaly_kind": self.anomaly_kind,
            "status": self.status,
            "raw_start_ms": int(self.raw_start_ms),
            "raw_end_ms": int(self.raw_end_ms),
            "candidate_start_ms": int(self.candidate_start_ms),
            "candidate_end_ms": int(self.candidate_end_ms),
            "trim_start_ms": self.trim_start_ms,
            "trim_end_ms": self.trim_end_ms,
            "acoustic_source": self.acoustic_source,
            "confidence": round(float(self.confidence), 3),
            "local_noise_floor_db": self.local_noise_floor_db,
            "speech_peak_db": self.speech_peak_db,
            "onset_snr_db": self.onset_snr_db,
            "vad_active_ratio": self.vad_active_ratio,
            "dual_track_delta_ms": self.dual_track_delta_ms,
            "orig_estimate_ms": self.orig_estimate_ms,
            "mdx_estimate_ms": self.mdx_estimate_ms,
            "reason_codes": list(self.reason_codes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AcousticWordCandidate":
        return cls(
            word_id=str(data.get("word_id") or ""),
            asr_run_id=str(data.get("asr_run_id") or ""),
            audio_hash=str(data.get("audio_hash") or ""),
            evidence_revision=str(data.get("evidence_revision") or ""),
            refiner_version=str(data.get("refiner_version") or ACOUSTIC_REFINER_VERSION),
            word_text=str(data.get("word_text") or ""),
            raw_seg_index=int(data.get("raw_seg_index", 0)),
            segment_id=data.get("segment_id"),
            cue_index=data.get("cue_index"),
            anomaly_kind=str(data.get("anomaly_kind") or "internal_stretch"),
            status=str(data.get("status") or "diagnose_only"),
            raw_start_ms=int(data.get("raw_start_ms", 0)),
            raw_end_ms=int(data.get("raw_end_ms", 0)),
            candidate_start_ms=int(data.get("candidate_start_ms", 0)),
            candidate_end_ms=int(data.get("candidate_end_ms", 0)),
            mode="shadow",
            acoustic_source=str(data.get("acoustic_source") or "single_track_original"),
            confidence=float(data.get("confidence", 0.0)),
            local_noise_floor_db=data.get("local_noise_floor_db"),
            speech_peak_db=data.get("speech_peak_db"),
            onset_snr_db=data.get("onset_snr_db"),
            vad_active_ratio=data.get("vad_active_ratio"),
            dual_track_delta_ms=data.get("dual_track_delta_ms"),
            orig_estimate_ms=data.get("orig_estimate_ms"),
            mdx_estimate_ms=data.get("mdx_estimate_ms"),
            reason_codes=[str(x) for x in (data.get("reason_codes") or ())],
        )


@dataclass
class AcousticAlignmentOverlay:
    """Layer 2 derived Shadow Mode acoustic alignment overlay bound to Layer 1 provenance."""

    refiner_version: str
    mode: str
    acoustic_mode: str
    asr_run_id: str
    audio_hash: str
    raw_evidence_digest: str
    evidence_revision: str
    candidates: List[AcousticWordCandidate]
    stats: Dict[str, Any]
    elapsed_ms: float
    degraded_reason: str = ""
    schema_version: int = ACOUSTIC_REFINER_SCHEMA_VERSION
    revision_number: int = 1
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config: Dict[str, Any] = field(default_factory=dict)

    def refined_word_map(self) -> Dict[str, AcousticWordCandidate]:
        """Return ONLY `leading_stretch` / `trailing_stretch` candidates that passed all gates."""
        return {
            c.word_id: c
            for c in self.candidates
            if c.status == "refined_candidate"
            and c.anomaly_kind in ("leading_stretch", "trailing_stretch")
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "refiner_version": self.refiner_version,
            "mode": "shadow",
            "acoustic_mode": self.acoustic_mode,
            "asr_run_id": self.asr_run_id,
            "audio_hash": self.audio_hash,
            "raw_evidence_digest": self.raw_evidence_digest,
            "evidence_revision": self.evidence_revision,
            "revision_number": int(self.revision_number),
            "created_at": self.created_at,
            "degraded_reason": self.degraded_reason,
            "elapsed_ms": self.elapsed_ms,
            "config": dict(self.config),
            "stats": dict(self.stats),
            "candidates": [c.to_dict() for c in self.candidates],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AcousticAlignmentOverlay":
        overlay = cls(
            schema_version=int(data.get("schema_version", ACOUSTIC_REFINER_SCHEMA_VERSION)),
            refiner_version=str(data.get("refiner_version") or ACOUSTIC_REFINER_VERSION),
            mode="shadow",
            acoustic_mode=str(data.get("acoustic_mode") or "single_track_vad"),
            asr_run_id=str(data.get("asr_run_id") or ""),
            audio_hash=str(data.get("audio_hash") or ""),
            raw_evidence_digest=str(data.get("raw_evidence_digest") or ""),
            evidence_revision=str(data.get("evidence_revision") or ""),
            revision_number=int(data.get("revision_number", 1)),
            created_at=str(data.get("created_at") or datetime.now(timezone.utc).isoformat()),
            degraded_reason=str(data.get("degraded_reason") or ""),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            config=dict(data.get("config") or {}),
            stats=dict(data.get("stats") or {}),
            candidates=[
                AcousticWordCandidate.from_dict(item)
                for item in (data.get("candidates") or ())
                if isinstance(item, dict)
            ],
        )
        # Older saves advanced the envelope revision without updating its word records.
        if overlay.evidence_revision:
            for candidate in overlay.candidates:
                candidate.evidence_revision = overlay.evidence_revision
        return overlay

    def save(self, path: Path, *, keep_backup: bool = True) -> None:
        atomic_write_json(path, self.to_dict(), keep_backup=keep_backup)

    @classmethod
    def load(cls, path: Path) -> Optional["AcousticAlignmentOverlay"]:
        bak = Path(str(path) + ".bak")
        for cand in (path, bak):
            if not cand.is_file():
                continue
            try:
                payload = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and "candidates" in payload:
                    return cls.from_dict(payload)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("读取声学对齐精修覆盖层失败 %s: %s", cand, exc)
        return None

    def attach_to_layer2(self, source_track: ASREvidenceTrack) -> ASREvidenceTrack:
        """Return a NEW track with Shadow acoustic candidates appended to Layer 2 (Layer 1 & 3 immutable)."""
        derived = DerivedVerificationEvidence.from_dict(source_track.derived_verification.to_dict())
        # Replace any previous acoustic_refiner shadow event while preserving other refiner events
        kept_events = [
            ev
            for ev in derived.refinement_events
            if ev.get("event_type") != "acoustic_alignment_refiner_shadow"
        ]
        kept_events.append(
            {
                "event_type": "acoustic_alignment_refiner_shadow",
                "mode": "shadow",
                "refiner_version": self.refiner_version,
                "acoustic_mode": self.acoustic_mode,
                "evidence_revision": self.evidence_revision,
                "degraded_reason": self.degraded_reason,
                "stats": dict(self.stats),
                "candidates": [c.to_dict() for c in self.candidates],
            }
        )
        derived.refinement_events = kept_events
        return ASREvidenceTrack(
            asr_run_id=source_track.asr_run_id,
            audio_sha256=source_track.audio_sha256,
            audio_crc32=source_track.audio_crc32,
            config_hash=source_track.config_hash,
            cache_key=source_track.cache_key,
            asr_engine=source_track.asr_engine,
            model_name=source_track.model_name,
            language=source_track.language,
            detected_language=source_track.detected_language,
            audio_duration_ms=source_track.audio_duration_ms,
            timing_origin=source_track.timing_origin,
            legacy_cache_degraded=source_track.legacy_cache_degraded,
            evidence_schema_version=source_track.evidence_schema_version,
            evidence_version=source_track.evidence_version,
            created_at=source_track.created_at,
            raw_evidence=source_track.raw_evidence,
            derived_verification=derived,
            subtitle_projection=source_track.subtitle_projection,
            recovered_from_cache=source_track.recovered_from_cache,
        )


def compute_acoustic_evidence_revision(
    raw_evidence_digest: str,
    refiner_version: str,
    acoustic_mode: str,
    revision_number: int = 1,
) -> str:
    seed = f"{raw_evidence_digest}|{refiner_version}|{acoustic_mode}|r{int(revision_number)}"
    short = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"acrev-{int(revision_number)}-{short}"


def project_acoustic_refiner_path(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Path, str, str, str]:
    resolved_sub = resolve_project_source(subtitle_path, video_path)
    project_id, label, media_fp = compute_project_identity(resolved_sub, video_path)
    base_dir = resolve_project_store_dir(
        resolved_sub, video_path, subdir_name="asr_evidence"
    )
    path = base_dir / f"acoustic_refiner.{project_id}.json"
    return path, project_id, label, media_fp


def save_project_acoustic_refiner(
    overlay: AcousticAlignmentOverlay,
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Path:
    path, _pid, _label, _fp = project_acoustic_refiner_path(subtitle_path, video_path)
    with project_file_lock(path):
        existing = AcousticAlignmentOverlay.load(path)
        if existing is not None:
            overlay.revision_number = max(overlay.revision_number, existing.revision_number + 1)
            overlay.evidence_revision = compute_acoustic_evidence_revision(
                overlay.raw_evidence_digest or overlay.asr_run_id,
                overlay.refiner_version,
                overlay.acoustic_mode,
                overlay.revision_number,
            )
        for candidate in overlay.candidates:
            candidate.evidence_revision = overlay.evidence_revision
        overlay.save(path)
    return path


def load_project_acoustic_refiner(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Optional[AcousticAlignmentOverlay], Path]:
    path, _pid, _label, _fp = project_acoustic_refiner_path(subtitle_path, video_path)
    return AcousticAlignmentOverlay.load(path), path


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return -99.0
    idx = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _extract_frame_envelope(
    audio: wave.Wave_read,
    start_ms: int,
    end_ms: int,
    *,
    frame_ms: int = 10,
) -> Tuple[List[float], List[float], int]:
    """Return (rms_db_frames, highband_db_frames, actual_start_ms) at `frame_ms` resolution."""
    sr = audio.getframerate()
    ch = audio.getnchannels()
    total_frames = audio.getnframes()
    if audio.getsampwidth() != 2 or sr <= 0:
        return [], [], start_ms

    s_ms = max(0, int(start_ms))
    e_ms = max(s_ms, int(end_ms))
    s_idx = max(0, min(total_frames, int(s_ms * sr / 1000)))
    e_idx = max(s_idx, min(total_frames, int(e_ms * sr / 1000)))
    if e_idx <= s_idx:
        return [], [], s_ms

    audio.setpos(s_idx)
    pcm = array("h")
    pcm.frombytes(audio.readframes(e_idx - s_idx))
    if sys.byteorder != "little":
        pcm.byteswap()
    if not pcm:
        return [], [], s_ms
    if ch > 1:
        pcm = array("h", (int(sum(pcm[i : i + ch]) / ch) for i in range(0, len(pcm) - ch + 1, ch)))

    step = max(1, int(sr * frame_ms / 1000))
    n_bins = len(pcm) // step
    rms_dbs: List[float] = []
    hp_dbs: List[float] = []
    inv_norm = 1.0 / (32768.0 * 32768.0)

    for b in range(n_bins):
        off = b * step
        chunk = pcm[off : off + step]
        msq = sum(x * x for x in chunk) / step
        rms_db = round(10.0 * math.log10(msq * inv_norm), 2) if msq > 0 else -99.0
        rms_dbs.append(rms_db)
        # First-order difference (pre-emphasis) highlights speech consonants / transients vs bass BGM
        if step > 1:
            diff_sq = sum((chunk[k] - chunk[k - 1]) ** 2 for k in range(1, step)) / (step - 1)
            hp_db = round(10.0 * math.log10(diff_sq * inv_norm), 2) if diff_sq > 0 else -99.0
        else:
            hp_db = rms_db
        hp_dbs.append(hp_db)

    return rms_dbs, hp_dbs, s_ms


def _vad_flags_for_grid(
    vad_intervals: Sequence[Tuple[int, int]],
    grid_start_ms: int,
    n_frames: int,
    frame_ms: int,
) -> List[bool]:
    flags = [False] * n_frames
    if not vad_intervals or n_frames <= 0:
        return flags
    grid_end_ms = grid_start_ms + n_frames * frame_ms
    for a, b in vad_intervals:
        if b <= grid_start_ms or a >= grid_end_ms:
            continue
        i0 = max(0, (a - grid_start_ms) // frame_ms)
        i1 = min(n_frames, (b - grid_start_ms + frame_ms - 1) // frame_ms)
        for idx in range(i0, i1):
            flags[idx] = True
    return flags


@dataclass
class _TrackBoundaryAnalysis:
    status: str  # "refined_candidate" | "kept_continuous_speech" | "skipped_ambiguous_snr" | "potential_missing_word"
    estimate_ms: int
    noise_floor_db: float
    speech_peak_db: float
    snr_db: float
    vad_active_ratio: float
    lead_rms_db: float
    reason: str


def _analyze_single_track_boundary(
    audio: wave.Wave_read,
    vad_intervals: Sequence[Tuple[int, int]],
    raw_start_ms: int,
    raw_end_ms: int,
    *,
    direction: str,  # "leading" | "trailing"
    config: AcousticRefinerConfig,
) -> _TrackBoundaryAnalysis:
    """Inspect 10ms RMS + pre-emphasis + VAD envelope to locate onset (leading) or offset (trailing)."""
    frame_ms = config.frame_ms
    dur_ms = max(1, raw_end_ms - raw_start_ms)
    ctx_start = max(0, raw_start_ms - config.context_noise_pad_ms)
    ctx_end = raw_end_ms + config.context_noise_pad_ms

    rms_all, hp_all, actual_ctx_start = _extract_frame_envelope(
        audio, ctx_start, ctx_end, frame_ms=frame_ms
    )
    if not rms_all:
        return _TrackBoundaryAnalysis(
            status="skipped_ambiguous_snr",
            estimate_ms=raw_start_ms if direction == "leading" else raw_end_ms,
            noise_floor_db=-99.0,
            speech_peak_db=-99.0,
            snr_db=0.0,
            vad_active_ratio=0.0,
            lead_rms_db=-99.0,
            reason="empty_audio_frames",
        )

    # Local adaptive noise floor over surrounding context
    sorted_ctx = sorted(rms_all)
    noise_floor_db = round(_percentile(sorted_ctx, config.noise_floor_percentile), 2)

    # Slice word frames within the extracted context envelope
    w_i0 = max(0, (raw_start_ms - actual_ctx_start) // frame_ms)
    w_i1 = min(len(rms_all), max(w_i0 + 1, (raw_end_ms - actual_ctx_start + frame_ms - 1) // frame_ms))
    word_rms = rms_all[w_i0:w_i1]
    word_hp = hp_all[w_i0:w_i1]
    n_w = len(word_rms)
    if n_w < 8:
        return _TrackBoundaryAnalysis(
            status="skipped_ambiguous_snr",
            estimate_ms=raw_start_ms if direction == "leading" else raw_end_ms,
            noise_floor_db=noise_floor_db,
            speech_peak_db=max(word_rms) if word_rms else -99.0,
            snr_db=0.0,
            vad_active_ratio=0.0,
            lead_rms_db=-99.0,
            reason="span_too_short_for_envelope",
        )

    vad_flags = _vad_flags_for_grid(vad_intervals, raw_start_ms, n_w, frame_ms)
    vad_ratio = round(sum(1 for f in vad_flags if f) / float(n_w), 3)

    # Anchor region: trailing ~400ms for leading_stretch, leading ~400ms for trailing_stretch
    anchor_frames = max(6, min(n_w // 2, config.anchor_window_ms // frame_ms))
    if direction == "leading":
        anchor_rms = sorted(word_rms[-anchor_frames:])
        anchor_hp = sorted(word_hp[-anchor_frames:])
    else:
        anchor_rms = sorted(word_rms[:anchor_frames])
        anchor_hp = sorted(word_hp[:anchor_frames])

    speech_peak_db = round(_percentile(anchor_rms, 0.85), 2)
    snr_db = round(speech_peak_db - noise_floor_db, 2)

    if snr_db < config.min_onset_snr_db or speech_peak_db < -48.0:
        return _TrackBoundaryAnalysis(
            status="skipped_ambiguous_snr",
            estimate_ms=raw_start_ms if direction == "leading" else raw_end_ms,
            noise_floor_db=noise_floor_db,
            speech_peak_db=speech_peak_db,
            snr_db=snr_db,
            vad_active_ratio=vad_ratio,
            lead_rms_db=round(_percentile(sorted(word_rms), 0.50), 2),
            reason="anchor_snr_below_threshold",
        )

    # Active speech threshold combines adaptive noise floor + SNR step
    speech_thr_db = max(noise_floor_db + max(5.0, 0.42 * snr_db), -50.0)
    hp_floor = _percentile(sorted(hp_all), config.noise_floor_percentile)
    hp_peak = _percentile(anchor_hp, 0.85)
    hp_thr_db = hp_floor + max(5.0, 0.40 * max(0.0, hp_peak - hp_floor))

    active = [
        (word_rms[k] >= speech_thr_db)
        or (vad_flags[k] and word_rms[k] >= noise_floor_db + 3.5)
        or (word_hp[k] >= hp_thr_db and word_rms[k] >= noise_floor_db + 4.0)
        for k in range(n_w)
    ]

    min_sil_frames = max(3, config.min_silence_run_ms // frame_ms)
    burst_min_frames = max(10, config.potential_missing_burst_ms // frame_ms)

    if direction == "leading":
        # Walk backward from anchor start until we see sustained quiet run >= min_sil_frames
        anchor_start = max(0, n_w - anchor_frames)
        # First locate the rightmost active frame inside/near the anchor
        cursor = n_w - 1
        while cursor > 0 and not active[cursor]:
            cursor -= 1
        onset_idx = cursor
        quiet_run = 0
        for idx in range(cursor, -1, -1):
            if active[idx]:
                onset_idx = idx
                quiet_run = 0
            else:
                quiet_run += 1
                if quiet_run >= min_sil_frames and idx <= anchor_start:
                    break

        # If speech stayed continuously active all the way to the start -> DO NOT trim!
        if onset_idx * frame_ms < config.min_trim_delta_ms:
            return _TrackBoundaryAnalysis(
                status="kept_continuous_speech",
                estimate_ms=raw_start_ms,
                noise_floor_db=noise_floor_db,
                speech_peak_db=speech_peak_db,
                snr_db=snr_db,
                vad_active_ratio=vad_ratio,
                lead_rms_db=round(_percentile(sorted(word_rms[: max(1, onset_idx)]), 0.50), 2),
                reason="continuous_speech_to_raw_start",
            )

        # Check earlier portion [0, onset_idx - min_sil_frames) for a separate sustained speech burst
        # which could indicate a missed earlier spoken phrase inside the stretched span!
        pre_limit = max(0, onset_idx - min_sil_frames)
        lead_slice = word_rms[: max(1, onset_idx)]
        lead_rms_db = round(_percentile(sorted(lead_slice), 0.70), 2)
        if pre_limit >= burst_min_frames:
            max_burst = 0
            cur_burst = 0
            for idx in range(pre_limit):
                if active[idx]:
                    cur_burst += 1
                    if cur_burst > max_burst:
                        max_burst = cur_burst
                else:
                    cur_burst = 0
            if max_burst >= burst_min_frames:
                return _TrackBoundaryAnalysis(
                    status="potential_missing_word",
                    estimate_ms=raw_start_ms,
                    noise_floor_db=noise_floor_db,
                    speech_peak_db=speech_peak_db,
                    snr_db=snr_db,
                    vad_active_ratio=vad_ratio,
                    lead_rms_db=lead_rms_db,
                    reason=f"earlier_speech_burst_{max_burst * frame_ms}ms",
                )

        est_ms = raw_start_ms + onset_idx * frame_ms - config.pre_roll_ms
        est_ms = max(raw_start_ms, min(raw_end_ms - config.min_keep_word_ms, est_ms))
        return _TrackBoundaryAnalysis(
            status="refined_candidate",
            estimate_ms=int(est_ms),
            noise_floor_db=noise_floor_db,
            speech_peak_db=speech_peak_db,
            snr_db=snr_db,
            vad_active_ratio=vad_ratio,
            lead_rms_db=lead_rms_db,
            reason="clean_leading_silence_to_onset",
        )

    # Trailing stretch: walk forward from anchor until sustained trailing silence
    cursor = 0
    while cursor < n_w - 1 and not active[cursor]:
        cursor += 1
    offset_idx = cursor
    quiet_run = 0
    for idx in range(cursor, n_w):
        if active[idx]:
            offset_idx = idx + 1
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= min_sil_frames and idx >= anchor_frames:
                break

    trail_frames = n_w - offset_idx
    if trail_frames * frame_ms < config.min_trim_delta_ms:
        return _TrackBoundaryAnalysis(
            status="kept_continuous_speech",
            estimate_ms=raw_end_ms,
            noise_floor_db=noise_floor_db,
            speech_peak_db=speech_peak_db,
            snr_db=snr_db,
            vad_active_ratio=vad_ratio,
            lead_rms_db=round(_percentile(sorted(word_rms[offset_idx:] or word_rms), 0.50), 2),
            reason="continuous_speech_to_raw_end",
        )

    # Check trailing region after offset_idx + min_sil_frames for a separate later speech burst
    post_start = min(n_w, offset_idx + min_sil_frames)
    trail_slice = word_rms[offset_idx:] or word_rms
    trail_rms_db = round(_percentile(sorted(trail_slice), 0.70), 2)
    if (n_w - post_start) >= burst_min_frames:
        max_burst = 0
        cur_burst = 0
        for idx in range(post_start, n_w):
            if active[idx]:
                cur_burst += 1
                if cur_burst > max_burst:
                    max_burst = cur_burst
            else:
                cur_burst = 0
        if max_burst >= burst_min_frames:
            return _TrackBoundaryAnalysis(
                status="potential_missing_word",
                estimate_ms=raw_end_ms,
                noise_floor_db=noise_floor_db,
                speech_peak_db=speech_peak_db,
                snr_db=snr_db,
                vad_active_ratio=vad_ratio,
                lead_rms_db=trail_rms_db,
                reason=f"later_speech_burst_{max_burst * frame_ms}ms",
            )

    est_ms = raw_start_ms + offset_idx * frame_ms + config.post_roll_ms
    est_ms = min(raw_end_ms, max(raw_start_ms + config.min_keep_word_ms, est_ms))
    return _TrackBoundaryAnalysis(
        status="refined_candidate",
        estimate_ms=int(est_ms),
        noise_floor_db=noise_floor_db,
        speech_peak_db=speech_peak_db,
        snr_db=snr_db,
        vad_active_ratio=vad_ratio,
        lead_rms_db=trail_rms_db,
        reason="clean_offset_to_trailing_silence",
    )


def _classify_stretched_position(
    active_words: Sequence[RawWordEvidence],
    idx: int,
    cue_first_ids: set[str],
    cue_last_ids: set[str],
) -> str:
    """Classify a stretched word into `leading_stretch`, `trailing_stretch`, or `internal_stretch`."""
    w = active_words[idx]
    n = len(active_words)
    prev_w = active_words[idx - 1] if idx > 0 else None
    next_w = active_words[idx + 1] if idx + 1 < n else None

    norm_w = normalize_asr_text(w.text)
    prev_norm = normalize_asr_text(prev_w.text) if prev_w is not None else ""

    # Never treat bound particles, small-kana starts (っぱ/っと), katakana continuations (パ|ンツ),
    # honorific-prefix followers, or mid-kanji-compound followers as leading_stretch.
    is_bound = (
        bool(_BOUND_PARTICLE_RE.match(w.text))
        or bool(_BOUND_PARTICLE_RE.match(norm_w))
        or bool(_SMALL_KANA_START_RE.match(w.text))
    )
    contiguous_prev = prev_w is not None and (w.start_ms - prev_w.end_ms) < 250
    after_honorific = contiguous_prev and bool(_HONORIFIC_PREFIX_RE.match(prev_norm))
    mid_katakana_word = (
        contiguous_prev
        and bool(_KATA_END_RE.search(prev_w.text))
        and bool(_KATA_START_RE.match(w.text))
    )
    mid_kanji_compound = (
        contiguous_prev
        and bool(_KANJI_ONLY_RE.match(prev_norm))
        and bool(_KANJI_ONLY_RE.match(norm_w))
        and len(prev_norm) == 1
        and (idx < 2 or not _KANJI_ONLY_RE.match(normalize_asr_text(active_words[idx - 2].text)))
    )

    is_leading = False
    if not is_bound and not after_honorific and not mid_katakana_word and not mid_kanji_compound:
        if (
            prev_w is None
            or w.raw_seg_index != prev_w.raw_seg_index
            or (w.start_ms - prev_w.end_ms) >= 250
            or bool(_TERMINAL_OR_COMMA_RE.search(prev_w.text))
            or w.word_id in cue_first_ids
        ):
            is_leading = True
        elif (
            # Clause-opening word inside long unpunctuated segment (e.g. コマンド | 脳, 生成 | 流, 調整し | 全)
            len(norm_w) <= 2
            and not _KANJI_ONLY_RE.match(prev_norm)
        ):
            is_leading = True

    is_trailing = (
        next_w is None
        or next_w.raw_seg_index != w.raw_seg_index
        or (next_w.start_ms - w.end_ms) >= 250
        or bool(_TERMINAL_ONLY_RE.search(w.text))
        or w.word_id in cue_last_ids
    )

    if is_leading and is_trailing:
        return "standalone_stretch"
    if is_leading:
        return "leading_stretch"
    if is_trailing:
        return "trailing_stretch"
    return "internal_stretch"


def _degraded_overlay(
    track: ASREvidenceTrack,
    *,
    reason: str,
    config: AcousticRefinerConfig,
    elapsed_ms: float,
) -> AcousticAlignmentOverlay:
    ev_rev = compute_acoustic_evidence_revision(
        track.raw_evidence.raw_evidence_digest or track.asr_run_id,
        config.version,
        "degraded",
    )
    return AcousticAlignmentOverlay(
        refiner_version=config.version,
        mode="shadow",
        acoustic_mode="degraded",
        asr_run_id=track.asr_run_id,
        audio_hash=track.audio_sha256,
        raw_evidence_digest=track.raw_evidence.raw_evidence_digest,
        evidence_revision=ev_rev,
        candidates=[],
        stats={"total_candidates": 0, "degraded": True},
        elapsed_ms=round(elapsed_ms, 2),
        degraded_reason=reason,
        config=config.to_dict(),
    )


def refine_acoustic_alignment_shadow(
    track: ASREvidenceTrack,
    wav_path: Optional[str | Path],
    *,
    vocal_wav_path: Optional[str | Path] = None,
    vad_speech_spans: Optional[Sequence[Dict[str, Any]]] = None,
    protected_segment_ids: Optional[Sequence[str]] = None,
    project_state: Any = None,
    config: AcousticRefinerConfig = AcousticRefinerConfig(),
    revision_number: int = 1,
) -> AcousticAlignmentOverlay:
    """Run Phase 3C.1 Shadow Mode acoustic alignment refinement over Layer 1/2 evidence.

    Produces Layer 2 derived `AcousticAlignmentOverlay` without mutating `track` or subtitles.
    """
    t0 = time.perf_counter()

    # Safety Guard 1: Reliable real word timestamps + intact Layer 1 digest
    if track.legacy_cache_degraded:
        return _degraded_overlay(
            track, reason="legacy_cache_degraded", config=config, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )
    if not track.raw_evidence.verify_integrity():
        return _degraded_overlay(
            track, reason="raw_evidence_integrity_failed", config=config, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )
    if not track.is_reliable_word_timing():
        return _degraded_overlay(
            track,
            reason=f"unreliable_word_timing:{track.timing_origin}",
            config=config,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Safety Guard 2: Audio file presence, valid WAV header, and audio_hash integrity
    wav_file = Path(wav_path) if wav_path else None
    if wav_file is None or not wav_file.is_file():
        return _degraded_overlay(
            track, reason="audio_file_missing", config=config, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )

    actual_audio_hash = compute_audio_sha256(str(wav_file))
    if config.verify_audio_hash and track.audio_sha256 and actual_audio_hash and track.audio_sha256 != actual_audio_hash:
        return _degraded_overlay(
            track,
            reason="audio_hash_mismatch",
            config=config,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    vocal_file = Path(vocal_wav_path) if vocal_wav_path and Path(vocal_wav_path).is_file() else None
    acoustic_mode = "dual_track_orig_mdx" if vocal_file is not None else "single_track_vad"
    ev_rev = compute_acoustic_evidence_revision(
        track.raw_evidence.raw_evidence_digest or track.asr_run_id,
        config.version,
        acoustic_mode,
        revision_number=revision_number,
    )

    try:
        orig_audio = wave.open(str(wav_file), "rb")
    except (OSError, wave.Error):
        return _degraded_overlay(
            track, reason="invalid_original_wav", config=config, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )

    vocal_audio: Optional[wave.Wave_read] = None
    if vocal_file is not None:
        try:
            vocal_audio = wave.open(str(vocal_file), "rb")
        except (OSError, wave.Error):
            vocal_audio = None
            acoustic_mode = "single_track_vad"

    try:
        if orig_audio.getsampwidth() != 2 or orig_audio.getframerate() <= 0:
            return _degraded_overlay(
                track, reason="unsupported_wav_format", config=config, elapsed_ms=(time.perf_counter() - t0) * 1000.0
            )

        # Extract WebRTC VAD intervals if original is 16kHz mono PCM16 (otherwise reuse passed spans)
        resolved_vad_spans = vad_speech_spans
        if resolved_vad_spans is None and track.raw_evidence.vad_speech_spans:
            resolved_vad_spans = track.raw_evidence.vad_speech_spans
        if resolved_vad_spans is None and (orig_audio.getframerate(), orig_audio.getsampwidth(), orig_audio.getnchannels()) == (16000, 2, 1):
            try:
                resolved_vad_spans, _dur = extract_vad_speech_spans(
                    wav_file,
                    config=DiagnosticsConfig(vad_aggressiveness=config.vad_aggressiveness),
                )
            except Exception:
                resolved_vad_spans = ()
        vad_intervals = [
            (int(s["start_ms"]), int(s["end_ms"]))
            for s in (resolved_vad_spans or ())
            if isinstance(s, dict) and int(s.get("end_ms", 0)) > int(s.get("start_ms", 0))
        ]

        active_words = track.effective_words()

        word_to_cue: Dict[str, SubtitleCueProjection] = {}
        cue_first_ids: set[str] = set()
        cue_last_ids: set[str] = set()
        for cue in track.subtitle_projection.cues:
            if cue.source_word_ids:
                cue_first_ids.add(cue.source_word_ids[0])
                cue_last_ids.add(cue.source_word_ids[-1])
            for wid in cue.source_word_ids:
                word_to_cue[wid] = cue

        protected_id_set = set(protected_segment_ids or ())
        protected_id_set.update(extract_protected_segment_ids(project_state))

        candidates: List[AcousticWordCandidate] = []
        n = len(active_words)

        # Pass 1: Diagnose collapsed word timing runs (strictly diagnose_only in v1)
        i = 0
        while i < n:
            w = active_words[i]
            dur = w.end_ms - w.start_ms
            if dur <= config.collapsed_word_max_ms and normalize_asr_text(w.text):
                j = i + 1
                while j < n and (active_words[j].end_ms - active_words[j].start_ms) <= config.collapsed_word_max_ms:
                    if active_words[j].start_ms - active_words[j - 1].end_ms > 200:
                        break
                    j += 1
                run = active_words[i:j]
                if len(run) >= config.collapsed_run_min_words or (dur == 0 and len(normalize_asr_text(w.text)) >= 2):
                    cue = word_to_cue.get(run[0].word_id)
                    candidates.append(
                        AcousticWordCandidate(
                            word_id=run[0].word_id,
                            asr_run_id=track.asr_run_id,
                            audio_hash=actual_audio_hash or track.audio_sha256,
                            evidence_revision=ev_rev,
                            refiner_version=config.version,
                            word_text="".join(x.text for x in run),
                            raw_seg_index=run[0].raw_seg_index,
                            segment_id=(cue.segment_id or None) if cue else None,
                            cue_index=cue.cue_index if cue else None,
                            anomaly_kind="collapsed_word_timing",
                            status="diagnose_only",
                            raw_start_ms=run[0].start_ms,
                            raw_end_ms=run[-1].end_ms,
                            candidate_start_ms=run[0].start_ms,
                            candidate_end_ms=run[-1].end_ms,
                            acoustic_source=acoustic_mode,
                            reason_codes=["collapsed_timing_diagnose_only", f"run_len_{len(run)}"],
                        )
                    )
                i = j
            else:
                i += 1

        # Pass 2: Stretched words (leading_stretch / trailing_stretch -> candidates; internal_stretch -> diagnose_only)
        for idx, w in enumerate(active_words):
            norm_w = normalize_asr_text(w.text)
            if not norm_w:
                continue
            dur = w.end_ms - w.start_ms
            is_stretched = (
                (len(norm_w) <= config.max_stretched_chars and dur >= config.stretched_min_ms)
                or dur >= config.overlong_word_min_ms
            )
            if not is_stretched:
                continue

            cue = word_to_cue.get(w.word_id)
            seg_id = (cue.segment_id or None) if cue else None
            cue_idx = cue.cue_index if cue else None
            kind = _classify_stretched_position(active_words, idx, cue_first_ids, cue_last_ids)

            # Hard protection for frozen / manually edited rows
            if seg_id and seg_id in protected_id_set:
                candidates.append(
                    AcousticWordCandidate(
                        word_id=w.word_id,
                        asr_run_id=track.asr_run_id,
                        audio_hash=actual_audio_hash or track.audio_sha256,
                        evidence_revision=ev_rev,
                        refiner_version=config.version,
                        word_text=w.text,
                        raw_seg_index=w.raw_seg_index,
                        segment_id=seg_id,
                        cue_index=cue_idx,
                        anomaly_kind=kind,
                        status="skipped_protected",
                        raw_start_ms=w.start_ms,
                        raw_end_ms=w.end_ms,
                        candidate_start_ms=w.start_ms,
                        candidate_end_ms=w.end_ms,
                        acoustic_source=acoustic_mode,
                        reason_codes=["protected_manual_or_frozen_segment"],
                    )
                )
                continue

            # v1 scope: internal_stretch is strictly diagnose_only
            if kind == "internal_stretch":
                candidates.append(
                    AcousticWordCandidate(
                        word_id=w.word_id,
                        asr_run_id=track.asr_run_id,
                        audio_hash=actual_audio_hash or track.audio_sha256,
                        evidence_revision=ev_rev,
                        refiner_version=config.version,
                        word_text=w.text,
                        raw_seg_index=w.raw_seg_index,
                        segment_id=seg_id,
                        cue_index=cue_idx,
                        anomaly_kind="internal_stretch",
                        status="diagnose_only",
                        raw_start_ms=w.start_ms,
                        raw_end_ms=w.end_ms,
                        candidate_start_ms=w.start_ms,
                        candidate_end_ms=w.end_ms,
                        acoustic_source=acoustic_mode,
                        reason_codes=["internal_stretch_diagnose_only_v1"],
                    )
                )
                continue

            if kind == "standalone_stretch":
                # Standalone 1-word stretched segment: probe leading first; if speech starts at head
                # (kept_continuous_speech) or tail anchor is silent (skipped_ambiguous_snr), probe trailing.
                probe_lead = _analyze_single_track_boundary(
                    orig_audio, vad_intervals, w.start_ms, w.end_ms, direction="leading", config=config
                )
                if probe_lead.status in ("kept_continuous_speech", "skipped_ambiguous_snr"):
                    probe_trail = _analyze_single_track_boundary(
                        orig_audio, vad_intervals, w.start_ms, w.end_ms, direction="trailing", config=config
                    )
                    if probe_trail.status == "refined_candidate":
                        kind = "trailing_stretch"
                    else:
                        kind = "leading_stretch"
                else:
                    kind = "leading_stretch"

            direction = "leading" if kind == "leading_stretch" else "trailing"
            orig_res = _analyze_single_track_boundary(
                orig_audio, vad_intervals, w.start_ms, w.end_ms, direction=direction, config=config
            )
            mdx_res = (
                _analyze_single_track_boundary(
                    vocal_audio, (), w.start_ms, w.end_ms, direction=direction, config=config
                )
                if vocal_audio is not None
                else None
            )

            # Arbitrate single-track vs dual-track conservatively
            final_kind = kind
            final_status = orig_res.status
            cand_start = w.start_ms
            cand_end = w.end_ms
            reasons: List[str] = [f"orig:{orig_res.reason}"]
            confidence = 0.0
            delta_ms: Optional[int] = None
            used_noise = orig_res.noise_floor_db
            used_peak = orig_res.speech_peak_db
            used_snr = orig_res.snr_db

            if mdx_res is None:
                # Single-track original WAV + VAD mode
                if orig_res.status == "potential_missing_word":
                    final_kind = "potential_missing_word"
                    final_status = "diagnose_only"
                elif orig_res.status == "refined_candidate":
                    if direction == "leading":
                        cand_start = orig_res.estimate_ms
                    else:
                        cand_end = orig_res.estimate_ms
                    confidence = min(0.85, 0.45 + max(0.0, (orig_res.snr_db - config.min_onset_snr_db) / 25.0))
            else:
                # Dual-track (Original mixed + MDX vocal) conservative arbitration
                reasons.append(f"mdx:{mdx_res.reason}")
                used_noise = mdx_res.noise_floor_db
                used_peak = mdx_res.speech_peak_db
                used_snr = mdx_res.snr_db

                if orig_res.status == "potential_missing_word" or mdx_res.status == "potential_missing_word":
                    final_kind = "potential_missing_word"
                    final_status = "diagnose_only"
                    reasons.append("dual_track_potential_missing_speech_diagnose_only")
                elif mdx_res.status == "kept_continuous_speech":
                    # Vocal track says speech is continuous -> NEVER clip real voice!
                    final_status = "kept_continuous_speech"
                    if orig_res.status == "refined_candidate":
                        final_kind = "complex_overlap_or_conflict"
                        final_status = "conflict_kept_raw"
                        reasons.append("mdx_continuous_speech_vetoed_orig_trim")
                elif orig_res.status == "refined_candidate" and mdx_res.status == "refined_candidate":
                    delta_ms = abs(orig_res.estimate_ms - mdx_res.estimate_ms)
                    if delta_ms > config.dual_track_conflict_ms:
                        final_kind = "complex_overlap_or_conflict"
                        final_status = "conflict_kept_raw"
                        reasons.append(f"dual_track_delta_{delta_ms}ms_exceeds_limit")
                    else:
                        # Conservative merge: pick bound that preserves MORE audio (never clips earlier/later voice)
                        final_status = "refined_candidate"
                        if direction == "leading":
                            cand_start = min(orig_res.estimate_ms, mdx_res.estimate_ms)
                        else:
                            cand_end = max(orig_res.estimate_ms, mdx_res.estimate_ms)
                        confidence = min(0.95, 0.65 + max(0.0, (mdx_res.snr_db - config.min_onset_snr_db) / 25.0))
                        reasons.append(f"dual_track_agreed_delta_{delta_ms}ms")
                elif mdx_res.status == "refined_candidate" and orig_res.status in ("skipped_ambiguous_snr", "kept_continuous_speech"):
                    # Original was masked by BGM; allow MDX isolated vocal onset ONLY when MDX lead is truly silent & SNR crisp
                    if mdx_res.lead_rms_db <= config.mdx_clean_silence_db and mdx_res.snr_db >= config.mdx_clean_onset_snr_db:
                        final_status = "refined_candidate"
                        if direction == "leading":
                            cand_start = mdx_res.estimate_ms
                        else:
                            cand_end = mdx_res.estimate_ms
                        confidence = min(0.88, 0.58 + max(0.0, (mdx_res.snr_db - config.mdx_clean_onset_snr_db) / 25.0))
                        reasons.append("mdx_clean_vocal_onset_over_bgm")
                    else:
                        final_kind = "complex_overlap_or_conflict"
                        final_status = "conflict_kept_raw"
                        reasons.append("orig_ambiguous_and_mdx_not_strictly_silent")
                elif orig_res.status == "refined_candidate" and mdx_res.status == "skipped_ambiguous_snr":
                    # MDX couldn't confirm vocal energy (whispered/robotic vocal might be suppressed by MDX!) -> keep raw conservatively
                    final_kind = "complex_overlap_or_conflict"
                    final_status = "conflict_kept_raw"
                    reasons.append("mdx_weak_or_suppressed_vocal_conflict")
                else:
                    final_status = "skipped_ambiguous_snr"

            # Enforce strict local neighbor bounds & max_trim_ratio on refined candidates
            if final_status == "refined_candidate":
                prev_end = active_words[idx - 1].end_ms if idx > 0 else 0
                next_start = active_words[idx + 1].start_ms if idx + 1 < n else w.end_ms
                if direction == "leading":
                    min_allowed = max(w.start_ms, prev_end)
                    max_allowed = min(
                        w.end_ms - config.min_keep_word_ms,
                        w.start_ms + int(dur * config.max_trim_ratio),
                    )
                    estimate = cand_start
                else:
                    max_allowed = min(w.end_ms, next_start)
                    min_allowed = max(
                        w.start_ms + config.min_keep_word_ms,
                        w.end_ms - int(dur * config.max_trim_ratio),
                    )
                    estimate = cand_end
                if min_allowed > max_allowed:
                    final_kind = "complex_overlap_or_conflict"
                    final_status = "conflict_kept_raw"
                    reasons.append("neighbor_bounds_conflict")
                    cand_start, cand_end = w.start_ms, w.end_ms
                    confidence = 0.0
                else:
                    estimate = min(max_allowed, max(min_allowed, estimate))
                    if direction == "leading":
                        cand_start = estimate
                    else:
                        cand_end = estimate
                    if max(cand_start - w.start_ms, w.end_ms - cand_end) < config.min_trim_delta_ms:
                        cand_start, cand_end = w.start_ms, w.end_ms
                        final_status = "kept_continuous_speech"
                        reasons.append("trim_below_min_delta")

            candidates.append(
                AcousticWordCandidate(
                    word_id=w.word_id,
                    asr_run_id=track.asr_run_id,
                    audio_hash=actual_audio_hash or track.audio_sha256,
                    evidence_revision=ev_rev,
                    refiner_version=config.version,
                    word_text=w.text,
                    raw_seg_index=w.raw_seg_index,
                    segment_id=seg_id,
                    cue_index=cue_idx,
                    anomaly_kind=final_kind,
                    status=final_status,
                    raw_start_ms=w.start_ms,
                    raw_end_ms=w.end_ms,
                    candidate_start_ms=cand_start,
                    candidate_end_ms=cand_end,
                    acoustic_source=acoustic_mode,
                    confidence=confidence,
                    local_noise_floor_db=used_noise,
                    speech_peak_db=used_peak,
                    onset_snr_db=used_snr,
                    vad_active_ratio=orig_res.vad_active_ratio,
                    dual_track_delta_ms=delta_ms,
                    orig_estimate_ms=orig_res.estimate_ms,
                    mdx_estimate_ms=mdx_res.estimate_ms if mdx_res is not None else None,
                    reason_codes=reasons,
                )
            )
    finally:
        orig_audio.close()
        if vocal_audio is not None:
            vocal_audio.close()

    by_kind = Counter(c.anomaly_kind for c in candidates)
    by_status = Counter(c.status for c in candidates)
    total_trimmed_ms = sum(c.trim_start_ms + c.trim_end_ms for c in candidates if c.status == "refined_candidate")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return AcousticAlignmentOverlay(
        refiner_version=config.version,
        mode="shadow",
        acoustic_mode=acoustic_mode,
        asr_run_id=track.asr_run_id,
        audio_hash=actual_audio_hash or track.audio_sha256,
        raw_evidence_digest=track.raw_evidence.raw_evidence_digest,
        evidence_revision=ev_rev,
        revision_number=revision_number,
        candidates=candidates,
        stats={
            "total_candidates": len(candidates),
            "refined_candidate_count": by_status.get("refined_candidate", 0),
            "diagnose_only_count": by_status.get("diagnose_only", 0),
            "conflict_kept_raw_count": by_status.get("conflict_kept_raw", 0),
            "kept_continuous_speech_count": by_status.get("kept_continuous_speech", 0),
            "skipped_ambiguous_snr_count": by_status.get("skipped_ambiguous_snr", 0),
            "skipped_protected_count": by_status.get("skipped_protected", 0),
            "total_trimmed_ms": total_trimmed_ms,
            "by_anomaly_kind": dict(sorted(by_kind.items())),
            "by_status": dict(sorted(by_status.items())),
        },
        elapsed_ms=elapsed_ms,
        degraded_reason="",
        config=config.to_dict(),
    )


def project_dp_with_shadow_overlay(
    source_track: ASREvidenceTrack,
    overlay: AcousticAlignmentOverlay,
    *,
    dp_config: DPSegmenterConfig = DP_CALIBRATED_V1_CONFIG,
    protected_segment_ids: Optional[Sequence[str]] = None,
) -> Tuple[DPSegmentationResult, ASREvidenceTrack]:
    """Offline experiment helper: run frozen `dp-calibrated-v1` over Layer 2 refined word bounds.

    Strictly preserves `source_track.raw_evidence` & `raw_evidence_digest` verbatim on the returned
    track — refined word timings are used ONLY transiently to build the experimental Layer 3 projection.
    """
    source_track.require_reliable_word_timing("project_dp_with_shadow_overlay")
    refined_map = overlay.refined_word_map()
    if not refined_map or overlay.degraded_reason:
        res = segment_evidence_dp(
            source_track, config=dp_config, protected_segment_ids=protected_segment_ids
        )
        return res, res.build_projected_track(source_track)

    # Build a transient working track with refined leading/trailing bounds strictly for DP evaluation
    temp_words: List[RawWordEvidence] = []
    for w in source_track.raw_evidence.words:
        cand = refined_map.get(w.word_id)
        if cand is not None:
            s_ms = max(0, int(cand.candidate_start_ms))
            e_ms = max(s_ms + 1, int(cand.candidate_end_ms))
            temp_words.append(
                RawWordEvidence(
                    word_id=w.word_id,
                    raw_seg_index=w.raw_seg_index,
                    text=w.text,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    probability=w.probability,
                    timing_origin=TIMING_ORIGIN_REAL_WORD,
                )
            )
        else:
            temp_words.append(w)

    transient_raw = RawASREvidence(
        words=tuple(temp_words),
        raw_segments=source_track.raw_evidence.raw_segments,
        vad_speech_spans=source_track.raw_evidence.vad_speech_spans,
        raw_srt_sha256=source_track.raw_evidence.raw_srt_sha256,
    )
    transient_track = ASREvidenceTrack(
        asr_run_id=source_track.asr_run_id,
        audio_sha256=source_track.audio_sha256,
        audio_crc32=source_track.audio_crc32,
        config_hash=source_track.config_hash,
        cache_key=source_track.cache_key,
        asr_engine=source_track.asr_engine,
        model_name=source_track.model_name,
        language=source_track.language,
        detected_language=source_track.detected_language,
        audio_duration_ms=source_track.audio_duration_ms,
        timing_origin=TIMING_ORIGIN_REAL_WORD,
        raw_evidence=transient_raw,
        derived_verification=source_track.derived_verification,
        subtitle_projection=source_track.subtitle_projection,
    )

    dp_res = segment_evidence_dp(
        transient_track,
        config=dp_config,
        protected_segment_ids=protected_segment_ids,
    )
    dp_res.projection.timing_adjusted_by = f"{overlay.refiner_version}:{overlay.acoustic_mode}"

    # Re-anchor Layer 3 onto the IMMUTABLE source_track (preserving original raw_evidence_digest!)
    projected = dp_res.build_projected_track(source_track)
    projected = overlay.attach_to_layer2(projected)
    return dp_res, projected
