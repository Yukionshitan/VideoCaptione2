"""Shadow Mode universal ASRVerifier with decoupled 3-stage verification architecture.

Architecture (ASR Core v2 Constraint #6):
1. `AnomalyDetector`:
   Scans reliable `ASREvidenceTrack` (+ optional original WAV and MDX vocal WAV) to detect
   candidates across all 7 suspect types mapped to 3 orthogonal error categories:
   - `missing_speech`: `gap` (VAD uncovered gaps with multi-feature acoustic / MDX gating)
   - `recognition_error`: `repetition`, `hallucination`, `weak_speech`, `language`, `disagreement`
   - `alignment_anomaly`: `alignment_anomaly` (collapsed timing, stretched words, boundary drift)
2. `DualModelVerifier`:
   Pluggable secondary verifier (built-in local Qwen3-ASR batch runner reusing
   `app/core/bk_asr/qwen_gap_worker.py`) that independently re-listens to gated suspect spans.
3. `VerificationDecisionEngine`:
   Deterministic multi-evidence classifier emitting structured `ASRVerificationEvidence`
   strictly in Shadow Mode (`mode="shadow"`). NEVER mutates Layer 1 `raw_evidence`,
   Layer 3 `subtitle_projection`, or official subtitle segments.
"""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid
import wave

from app.config import APPDATA_PATH, CACHE_PATH, MODEL_PATH, ROOT_PATH
from app.core.bk_asr.asr_diagnostics import (
    DiagnosticsConfig,
    compute_word_coverage_gaps,
    detect_alignment_anomalies,
    extract_vad_speech_spans,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    ASRVerificationEvidence,
    DerivedVerificationEvidence,
    SubtitleCueProjection,
    compute_config_hash,
)
from app.core.bk_asr.hallucination_phrases import (
    load_phrase_catalog,
    normalize as normalize_asr_text,
)
from app.core.subtitle_processor.translation_state import (
    atomic_write_json,
    compute_project_identity,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("asr_verifier")

SHADOW_VERIFIER_SCHEMA_VERSION = 1
ASR_VERIFIER_VERSION = "asr-verifier-v1-shadow"
QWEN_MODEL_FOLDER = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

_SINGLE_KANA_LOOP_RE = re.compile(r"([ぁ-ゖァ-ヺ])\1{7,}")
_PHRASE_REPEAT_RE = re.compile(r"(.{1,4})\1{3,}")
_PURE_FILLER_RE = re.compile(r"^[はいうんあおおえっふうーぁぃぅぇぉん]+$")
_NON_JA_ALPHA_RE = re.compile(r"[A-Za-zА-Яа-яЁё가-힣]")
_JA_SCRIPT_RE = re.compile(r"[ぁ-ゖァ-ヺ一-龥]")
_KATA_TO_HIRA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})

_QWEN_SILENCE_STEMS = {
    normalize_asr_text(item)
    for item in (
        "システム",
        "音楽",
        "エックス",
        "はい",
        "うん",
        "ああ",
        "えっと",
        "ありがとう",
        "ありがとうございました",
        "ご視聴ありがとうございました",
    )
}

_KAKASI_CONVERTER = None
_KAKASI_CHECKED = False


def _to_hiragana(text: str) -> str:
    global _KAKASI_CONVERTER, _KAKASI_CHECKED
    if not text:
        return ""
    if not _KAKASI_CHECKED:
        _KAKASI_CHECKED = True
        runtime_dir = Path(APPDATA_PATH) / "gap-review-runtime"
        if runtime_dir.is_dir() and str(runtime_dir) not in sys.path:
            sys.path.insert(0, str(runtime_dir))
        try:
            from pykakasi import kakasi

            _KAKASI_CONVERTER = kakasi()
        except Exception:
            _KAKASI_CONVERTER = None
    if _KAKASI_CONVERTER is not None:
        try:
            hira = "".join(part["hira"] for part in _KAKASI_CONVERTER.convert(text))
            return re.sub(r"[^ぁ-ゖー0-9a-z]", "", hira.translate(_KATA_TO_HIRA).lower())
        except Exception:
            pass
    return re.sub(r"[^ぁ-ゖー0-9a-z]", "", text.translate(_KATA_TO_HIRA).lower())


def compute_kana_similarity(text_a: str, text_b: str, *, kana_a: str = "", kana_b: str = "") -> Optional[float]:
    """Normalized LCS similarity over hiragana readings in [0.0, 1.0]."""
    ka = re.sub(r"[^ぁ-ゖー]", "", (kana_a or _to_hiragana(text_a)).translate(_KATA_TO_HIRA))
    kb = re.sub(r"[^ぁ-ゖー]", "", (kana_b or _to_hiragana(text_b)).translate(_KATA_TO_HIRA))
    if not ka or not kb:
        return None
    short, long = (ka, kb) if len(ka) <= len(kb) else (kb, ka)
    prev = [0] * (len(short) + 1)
    for ch in long:
        cur = [0]
        for idx, other in enumerate(short, 1):
            cur.append(prev[idx - 1] + 1 if ch == other else max(prev[idx], cur[-1]))
        prev = cur
    lcs = prev[-1]
    # Symmetric harmonic/average ratio penalizes large length discrepancies
    return round((2.0 * lcs) / (len(short) + len(long)), 4)


def measure_wav_acoustics(wav_path: str | Path, start_ms: int, end_ms: int) -> Dict[str, float]:
    """Measure multi-feature acoustics on any PCM16 WAV (16kHz, 44.1kHz, 48kHz, mono/stereo)."""
    with wave.open(str(wav_path), "rb") as audio:
        return _measure_open_wav_acoustics(audio, start_ms, end_ms)


def _measure_open_wav_acoustics(audio: wave.Wave_read, start_ms: int, end_ms: int) -> Dict[str, float]:
    empty = {"rms_db": -99.0, "peak_db": -99.0, "voiced_frame_ratio": 0.0, "dynamic_range_db": 0.0}
    if end_ms <= start_ms or audio.getsampwidth() != 2:
        return empty
    sr = audio.getframerate()
    ch = audio.getnchannels()
    total = audio.getnframes()
    s = max(0, min(total, int(start_ms * sr / 1000)))
    e = max(s, min(total, int(end_ms * sr / 1000)))
    if e <= s:
        return empty

    audio.setpos(s)
    pcm = array("h")
    pcm.frombytes(audio.readframes(e - s))
    if sys.byteorder != "little":
        pcm.byteswap()
    if not pcm:
        return empty
    if ch > 1:
        # Downmix interleaved channels to mono samples
        mono = array("h", (int(sum(pcm[i : i + ch]) / ch) for i in range(0, len(pcm) - ch + 1, ch)))
        pcm = mono

    n = len(pcm)
    if n == 0:
        return empty

    peak = max((abs(x) for x in pcm), default=0)
    mean_sq = sum(x * x for x in pcm) / n
    rms = math.sqrt(mean_sq) if mean_sq > 0 else 0.0
    rms_db = round(20.0 * math.log10(rms / 32768.0), 1) if rms > 0 else -99.0
    peak_db = round(20.0 * math.log10(peak / 32768.0), 1) if peak > 0 else -99.0

    frame_samples = max(1, int(sr * 0.03))
    n_frames = n // frame_samples
    if n_frames > 0:
        threshold_sq = 33956.0  # -45 dBFS
        voiced = 0
        frame_dbs: List[float] = []
        for off in range(0, n_frames * frame_samples, frame_samples):
            chunk = pcm[off : off + frame_samples]
            msq = sum(x * x for x in chunk) / frame_samples
            if msq >= threshold_sq:
                voiced += 1
            frame_dbs.append(10.0 * math.log10(msq / (32768.0**2)) if msq > 0 else -99.0)
        voiced_ratio = round(voiced / n_frames, 3)
        frame_dbs.sort()
        if len(frame_dbs) >= 4:
            p90 = frame_dbs[int(0.9 * (len(frame_dbs) - 1))]
            p10 = frame_dbs[int(0.1 * (len(frame_dbs) - 1))]
            dyn_db = round(p90 - p10, 1)
        else:
            dyn_db = 0.0
    else:
        voiced_ratio = 0.0
        dyn_db = 0.0

    return {
        "rms_db": rms_db,
        "peak_db": peak_db,
        "voiced_frame_ratio": voiced_ratio,
        "dynamic_range_db": dyn_db,
    }


@dataclass(frozen=True)
class ASRVerifierConfig:
    """Parameterized thresholds for Shadow Mode ASRVerifier (calibrated in Phase 2)."""

    version: str = ASR_VERIFIER_VERSION
    mode: str = "shadow"

    # Stage 1: Gap acoustic gating
    min_gap_duration_ms: int = 500
    min_orig_rms_db: float = -42.0
    min_orig_voiced_ratio: float = 0.25
    min_orig_dynamic_range_db: float = 6.0

    # MDX vocal corroboration gating (when vocal_wav_path is provided)
    min_vocal_rms_db: float = -45.0
    min_vocal_voiced_ratio: float = 0.18
    min_vocal_peak_db: float = -26.0
    min_vocal_retention_db: float = -12.0  # vocal_rms_db - orig_rms_db

    # Stage 1: Recognition anomaly detectors
    single_kana_loop_min_chars: int = 8
    identical_token_run_min_count: int = 4
    weak_speech_mean_prob_threshold: float = 0.45
    hallucination_no_speech_prob: float = 0.72
    hallucination_avg_logprob: float = -1.15
    hallucination_compression_ratio: float = 2.4
    language_non_ja_min_ratio: float = 0.65

    # Stage 1: Stretched-word cross-check threshold for secondary verification
    stretched_decode_min_ms: int = 1600

    # Stage 2: Secondary decode clip settings
    clip_pad_ms: int = 160
    min_decode_duration_ms: int = 500
    max_decode_clips: int = 80
    decode_alignment_anomalies: bool = True

    # Stage 3: Decision thresholds
    qwen_confirm_min_chars: int = 2
    qwen_agree_similarity: float = 0.72
    qwen_disagree_similarity: float = 0.50

    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnomalyCandidate:
    """Stage 1 output representing one suspect interval or cue prior to dual-model verification."""

    candidate_id: str
    suspect_type: str
    error_category: str
    start_ms: int
    end_ms: int
    primary_text: str = ""
    segment_id: Optional[str] = None
    cue_index: Optional[int] = None
    gap_id: Optional[str] = None
    source_word_ids: List[str] = field(default_factory=list)
    reason_codes: List[str] = field(default_factory=list)
    audio_source: str = "original"
    acoustic_metrics: Dict[str, Any] = field(default_factory=dict)
    vocal_metrics: Dict[str, Any] = field(default_factory=dict)
    gate_passed: bool = True
    gate_reasons: List[str] = field(default_factory=list)
    needs_secondary_decode: bool = False


@dataclass
class SecondaryVerificationResult:
    """Stage 2 output from an independent secondary ASR decoder (e.g. Qwen3-ASR)."""

    candidate_id: str
    secondary_text: str = ""
    secondary_kana: str = ""
    primary_kana: str = ""
    secondary_language: str = ""
    reading_similarity: Optional[float] = None
    backend: str = "qwen3-asr-local"
    error: str = ""


SecondaryVerifierFn = Callable[
    [Sequence[AnomalyCandidate], Optional[Path], ASRVerifierConfig],
    Dict[str, SecondaryVerificationResult],
]


class AnomalyDetector:
    """Stage 1: Read-only anomaly scanner across missing_speech, recognition_error, alignment_anomaly."""

    def __init__(self, config: ASRVerifierConfig = ASRVerifierConfig()):
        self.config = config

    def detect(
        self,
        track: ASREvidenceTrack,
        *,
        wav_path: Optional[str | Path] = None,
        vocal_wav_path: Optional[str | Path] = None,
        vad_speech_spans: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[List[AnomalyCandidate], Dict[str, Any]]:
        """Scan track + optional audio and return structured AnomalyCandidates and detector telemetry."""
        raw_words = track.require_reliable_word_timing("asr_verifier.anomaly_detector")
        word_by_id = {w.word_id: w for w in raw_words}
        cfg = self.config
        candidates: List[AnomalyCandidate] = []
        telemetry: Dict[str, Any] = {
            "raw_gap_count": 0,
            "gated_gap_passed": 0,
            "gated_gap_rejected": 0,
            "used_vocal_corroboration": False,
        }

        wav_file = Path(wav_path) if wav_path and Path(wav_path).is_file() else None
        vocal_file = Path(vocal_wav_path) if vocal_wav_path and Path(vocal_wav_path).is_file() else None

        orig_audio: Optional[wave.Wave_read] = None
        vocal_audio: Optional[wave.Wave_read] = None
        try:
            if wav_file is not None:
                orig_audio = wave.open(str(wav_file), "rb")
            if vocal_file is not None:
                vocal_audio = wave.open(str(vocal_file), "rb")
                telemetry["used_vocal_corroboration"] = True

            # 1. missing_speech: VAD uncovered gaps (V_speech \ U W_i)
            resolved_vad = vad_speech_spans
            if resolved_vad is None and track.raw_evidence.vad_speech_spans:
                resolved_vad = track.raw_evidence.vad_speech_spans
            if resolved_vad is None and wav_file is not None:
                resolved_vad, _dur = extract_vad_speech_spans(wav_file, config=cfg.diagnostics)

            telemetry["missing_speech_checked"] = resolved_vad is not None
            if resolved_vad is not None:
                cov = compute_word_coverage_gaps(
                    track,
                    resolved_vad,
                    wav_path=wav_file,
                    config=cfg.diagnostics,
                )
                telemetry["word_coverage_ratio"] = cov.get("word_coverage_ratio")
                suspect_gaps = cov.get("suspect_gaps") or []
                telemetry["raw_gap_count"] = len(suspect_gaps)

                for idx, gap in enumerate(suspect_gaps, 1):
                    start_ms = int(gap["start_ms"])
                    end_ms = int(gap["end_ms"])
                    dur_ms = end_ms - start_ms
                    orig_m = (
                        _measure_open_wav_acoustics(orig_audio, start_ms, end_ms)
                        if orig_audio is not None
                        else {
                            "rms_db": gap.get("rms_db", -99.0),
                            "peak_db": gap.get("peak_db", -99.0),
                            "voiced_frame_ratio": gap.get("voiced_frame_ratio", 0.0),
                            "dynamic_range_db": 0.0,
                        }
                    )
                    vocal_m = (
                        _measure_open_wav_acoustics(vocal_audio, start_ms, end_ms)
                        if vocal_audio is not None
                        else {}
                    )

                    gate_passed = True
                    gate_reasons: List[str] = []
                    if dur_ms < cfg.min_gap_duration_ms:
                        gate_passed = False
                        gate_reasons.append("gap_too_short")

                    if orig_m["rms_db"] < cfg.min_orig_rms_db:
                        gate_passed = False
                        gate_reasons.append("orig_rms_below_floor")
                    if orig_m["voiced_frame_ratio"] < cfg.min_orig_voiced_ratio:
                        gate_passed = False
                        gate_reasons.append("orig_voiced_ratio_low")

                    if vocal_m:
                        retention_db = round(vocal_m["rms_db"] - orig_m["rms_db"], 1)
                        vocal_m["vocal_retention_db"] = retention_db
                        if vocal_m["rms_db"] < cfg.min_vocal_rms_db:
                            gate_passed = False
                            gate_reasons.append("mdx_vocal_rms_below_floor")
                        if (
                            vocal_m["voiced_frame_ratio"] < cfg.min_vocal_voiced_ratio
                            and vocal_m["peak_db"] < cfg.min_vocal_peak_db
                        ):
                            gate_passed = False
                            gate_reasons.append("mdx_vocal_activity_low")
                        if retention_db < cfg.min_vocal_retention_db:
                            gate_passed = False
                            gate_reasons.append("mdx_bgm_dominated")
                    elif orig_audio is not None:
                        if (
                            orig_m["dynamic_range_db"] < cfg.min_orig_dynamic_range_db
                            and orig_m["peak_db"] < -20.0
                        ):
                            gate_passed = False
                            gate_reasons.append("orig_flat_energy_bgm_like")

                    if gate_passed:
                        telemetry["gated_gap_passed"] += 1
                    else:
                        telemetry["gated_gap_rejected"] += 1

                    candidates.append(
                        AnomalyCandidate(
                            candidate_id=f"cand-gap-{idx:04d}",
                            suspect_type="gap",
                            error_category="missing_speech",
                            start_ms=start_ms,
                            end_ms=end_ms,
                            primary_text="",
                            gap_id=f"shadow-gap-{start_ms}-{end_ms}",
                            reason_codes=[str(gap.get("kind") or "gap_inter_cue")],
                            audio_source="vocal_corroborated" if vocal_m else "original",
                            acoustic_metrics=orig_m,
                            vocal_metrics=vocal_m,
                            gate_passed=gate_passed,
                            gate_reasons=gate_reasons,
                            needs_secondary_decode=gate_passed and dur_ms >= cfg.min_decode_duration_ms,
                        )
                    )

            # 2. recognition_error: repetition, hallucination, weak_speech, language
            phrase_catalog = load_phrase_catalog(track.language or track.detected_language or "")
            raw_seg_by_idx = {s.raw_seg_index: s for s in track.raw_evidence.raw_segments}
            is_ja = (track.language or track.detected_language or "ja").lower().startswith("ja")

            for cue in track.subtitle_projection.cues:
                mapped_words = [word_by_id[wid] for wid in cue.source_word_ids if wid in word_by_id]
                norm_text = normalize_asr_text(cue.text)
                if not norm_text:
                    continue

                orig_m = (
                    _measure_open_wav_acoustics(orig_audio, cue.start_ms, cue.end_ms)
                    if orig_audio is not None
                    else {}
                )
                vocal_m = (
                    _measure_open_wav_acoustics(vocal_audio, cue.start_ms, cue.end_ms)
                    if vocal_audio is not None
                    else {}
                )

                # 2a. Repetition detection (catches single-kana loops >= 8 chars like おおおおおおおおおお)
                rep_reasons: List[str] = []
                if _SINGLE_KANA_LOOP_RE.search(norm_text):
                    rep_reasons.append("single_kana_loop")
                elif _PHRASE_REPEAT_RE.search(norm_text) and len(norm_text) >= 8:
                    rep_reasons.append("phrase_repetition_loop")
                if len(mapped_words) >= cfg.identical_token_run_min_count:
                    run_len = 1
                    for wi in range(1, len(mapped_words)):
                        if normalize_asr_text(mapped_words[wi].text) == normalize_asr_text(mapped_words[wi - 1].text):
                            run_len += 1
                            if run_len >= cfg.identical_token_run_min_count:
                                rep_reasons.append("identical_consecutive_tokens")
                                break
                        else:
                            run_len = 1

                if rep_reasons:
                    candidates.append(
                        AnomalyCandidate(
                            candidate_id=f"cand-rep-{cue.cue_index:04d}",
                            suspect_type="repetition",
                            error_category="recognition_error",
                            start_ms=cue.start_ms,
                            end_ms=cue.end_ms,
                            primary_text=cue.text,
                            segment_id=cue.segment_id or None,
                            cue_index=cue.cue_index,
                            source_word_ids=list(cue.source_word_ids),
                            reason_codes=rep_reasons,
                            audio_source="vocal_corroborated" if vocal_m else "original",
                            acoustic_metrics=orig_m,
                            vocal_metrics=vocal_m,
                            gate_passed=True,
                            needs_secondary_decode=True,
                        )
                    )
                    continue

                # 2b. Hallucination detection (known silence phrases + Whisper segment decoder signals)
                hal_reasons: List[str] = []
                if phrase_catalog.matches(cue.text) or norm_text in phrase_catalog.isolated_phrases:
                    hal_reasons.append("known_hallucination_phrase")
                seg_indices = {w.raw_seg_index for w in mapped_words}
                for si in seg_indices:
                    rs = raw_seg_by_idx.get(si)
                    if rs is None:
                        continue
                    if rs.no_speech_prob is not None and rs.no_speech_prob >= cfg.hallucination_no_speech_prob:
                        hal_reasons.append("high_no_speech_prob")
                    if rs.avg_logprob is not None and rs.avg_logprob <= cfg.hallucination_avg_logprob:
                        hal_reasons.append("very_low_avg_logprob")
                    if rs.compression_ratio is not None and rs.compression_ratio >= cfg.hallucination_compression_ratio:
                        hal_reasons.append("high_compression_ratio")
                if vocal_m and vocal_m.get("rms_db", -99.0) < -52.0:
                    hal_reasons.append("near_silent_vocal_track")

                if len(set(hal_reasons)) >= 2 or "known_hallucination_phrase" in hal_reasons:
                    candidates.append(
                        AnomalyCandidate(
                            candidate_id=f"cand-hal-{cue.cue_index:04d}",
                            suspect_type="hallucination",
                            error_category="recognition_error",
                            start_ms=cue.start_ms,
                            end_ms=cue.end_ms,
                            primary_text=cue.text,
                            segment_id=cue.segment_id or None,
                            cue_index=cue.cue_index,
                            source_word_ids=list(cue.source_word_ids),
                            reason_codes=sorted(set(hal_reasons)),
                            audio_source="vocal_corroborated" if vocal_m else "original",
                            acoustic_metrics=orig_m,
                            vocal_metrics=vocal_m,
                            gate_passed=True,
                            needs_secondary_decode=True,
                        )
                    )
                    continue

                # 2c. Language anomaly (unexpected non-Japanese script drift on Japanese track)
                if is_ja and len(norm_text) >= 4:
                    non_ja_cnt = len(_NON_JA_ALPHA_RE.findall(norm_text))
                    ja_cnt = len(_JA_SCRIPT_RE.findall(norm_text))
                    if non_ja_cnt >= 4 and (non_ja_cnt / max(1, non_ja_cnt + ja_cnt)) >= cfg.language_non_ja_min_ratio:
                        candidates.append(
                            AnomalyCandidate(
                                candidate_id=f"cand-lang-{cue.cue_index:04d}",
                                suspect_type="language",
                                error_category="recognition_error",
                                start_ms=cue.start_ms,
                                end_ms=cue.end_ms,
                                primary_text=cue.text,
                                segment_id=cue.segment_id or None,
                                cue_index=cue.cue_index,
                                source_word_ids=list(cue.source_word_ids),
                                reason_codes=["unexpected_non_japanese_script"],
                                audio_source="vocal_corroborated" if vocal_m else "original",
                                acoustic_metrics=orig_m,
                                vocal_metrics=vocal_m,
                                gate_passed=True,
                                needs_secondary_decode=True,
                            )
                        )
                        continue

                # 2d. Weak speech (low mean word probability)
                probs = [w.probability for w in mapped_words if w.probability is not None]
                if probs and (sum(probs) / len(probs)) < cfg.weak_speech_mean_prob_threshold:
                    candidates.append(
                        AnomalyCandidate(
                            candidate_id=f"cand-weak-{cue.cue_index:04d}",
                            suspect_type="weak_speech",
                            error_category="recognition_error",
                            start_ms=cue.start_ms,
                            end_ms=cue.end_ms,
                            primary_text=cue.text,
                            segment_id=cue.segment_id or None,
                            cue_index=cue.cue_index,
                            source_word_ids=list(cue.source_word_ids),
                            reason_codes=["low_mean_word_probability"],
                            audio_source="vocal_corroborated" if vocal_m else "original",
                            acoustic_metrics=orig_m,
                            vocal_metrics=vocal_m,
                            gate_passed=True,
                            needs_secondary_decode=True,
                        )
                    )

            # 3. alignment_anomaly: reuse Phase 1 word-level alignment anomaly detector
            align_report = detect_alignment_anomalies(track, config=cfg.diagnostics)
            for idx, ev in enumerate(align_report.get("shadow_evidence") or (), 1):
                start_ms = int(ev["start_ms"])
                end_ms = int(ev["end_ms"])
                dur_ms = end_ms - start_ms
                reasons = list(ev.get("reason_codes") or ())
                orig_m = (
                    _measure_open_wav_acoustics(orig_audio, start_ms, end_ms)
                    if orig_audio is not None
                    else {}
                )
                vocal_m = (
                    _measure_open_wav_acoustics(vocal_audio, start_ms, end_ms)
                    if vocal_audio is not None
                    else {}
                )
                should_decode = (
                    cfg.decode_alignment_anomalies
                    and dur_ms >= cfg.stretched_decode_min_ms
                    and any(r in ("stretched_short_word", "overlong_word_duration", "projection_boundary_drift") for r in reasons)
                )
                candidates.append(
                    AnomalyCandidate(
                        candidate_id=f"cand-align-{idx:04d}",
                        suspect_type="alignment_anomaly",
                        error_category="alignment_anomaly",
                        start_ms=start_ms,
                        end_ms=end_ms,
                        primary_text=str(ev.get("primary_text") or ""),
                        segment_id=ev.get("segment_id"),
                        source_word_ids=list(ev.get("source_word_ids") or ()),
                        reason_codes=reasons,
                        audio_source="vocal_corroborated" if vocal_m else "original",
                        acoustic_metrics=orig_m,
                        vocal_metrics=vocal_m,
                        gate_passed=True,
                        needs_secondary_decode=should_decode,
                    )
                )
        finally:
            if orig_audio is not None:
                orig_audio.close()
            if vocal_audio is not None:
                vocal_audio.close()

        return candidates, telemetry


class Qwen3ASRLocalVerifier:
    """Stage 2 built-in local Qwen3-ASR batch verifier reusing `qwen_gap_worker.py`."""

    def __init__(self, model_dir: Optional[str | Path] = None):
        self.model_dir = self._resolve_model_dir(model_dir)

    @staticmethod
    def _resolve_model_dir(model_dir: Optional[str | Path]) -> Optional[Path]:
        candidates = []
        if model_dir is not None:
            p = Path(model_dir)
            candidates.extend([p, p / QWEN_MODEL_FOLDER])
        candidates.append(Path(MODEL_PATH) / QWEN_MODEL_FOLDER)
        candidates.append(Path(APPDATA_PATH) / "models" / QWEN_MODEL_FOLDER)
        for cand in candidates:
            if (cand / "decoder.int8.onnx").is_file():
                return cand
        return None

    @property
    def available(self) -> bool:
        return self.model_dir is not None

    def verify_batch(
        self,
        candidates: Sequence[AnomalyCandidate],
        wav_path: Optional[Path],
        config: ASRVerifierConfig,
    ) -> Dict[str, SecondaryVerificationResult]:
        if not self.available or wav_path is None or not wav_path.is_file():
            return {}

        targets = [c for c in candidates if c.needs_secondary_decode][: config.max_decode_clips]
        if not targets:
            return {}

        results: Dict[str, SecondaryVerificationResult] = {}
        with tempfile.TemporaryDirectory(prefix="asr-verifier-qwen-") as tmpdir:
            folder = Path(tmpdir)
            manifest_rows: List[Dict[str, Any]] = []
            idx_to_cand: Dict[int, AnomalyCandidate] = {}

            with wave.open(str(wav_path), "rb") as audio:
                if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1):
                    logger.warning("Qwen3ASRLocalVerifier 需要 16kHz 单声道 16-bit PCM WAV：%s", wav_path)
                    return {}
                total_frames = audio.getnframes()

                for idx, cand in enumerate(targets):
                    pad = config.clip_pad_ms
                    s_ms = max(0, cand.start_ms - pad)
                    e_ms = max(s_ms + 300, cand.end_ms + pad)
                    s_frame = max(0, min(total_frames, s_ms * 16))
                    e_frame = max(s_frame, min(total_frames, e_ms * 16))
                    if e_frame - s_frame < 1600:  # < 100ms
                        continue
                    audio.setpos(s_frame)
                    pcm = array("h")
                    pcm.frombytes(audio.readframes(e_frame - s_frame))
                    if sys.byteorder != "little":
                        pcm.byteswap()
                    if not pcm:
                        continue
                    # Bounded gain normalization matching gap_verifier practice (<= 6x gain)
                    peak = max((abs(x) for x in pcm), default=0)
                    if 0 < peak < 26000:
                        gain = min(6.0, 26000.0 / peak)
                        if gain > 1.05:
                            pcm = array("h", (max(-32768, min(32767, int(round(x * gain)))) for x in pcm))
                    clip_path = folder / f"clip_{idx:04d}.wav"
                    with wave.open(str(clip_path), "wb") as out:
                        out.setnchannels(1)
                        out.setsampwidth(2)
                        out.setframerate(16000)
                        if sys.byteorder != "little":
                            pcm.byteswap()
                        out.writeframes(pcm.tobytes())
                    manifest_rows.append(
                        {"index": idx, "path": str(clip_path), "whisper": cand.primary_text}
                    )
                    idx_to_cand[idx] = cand

            if not manifest_rows:
                return {}

            manifest_path = folder / "clips.json"
            output_path = folder / "results.jsonl"
            manifest_path.write_text(json.dumps(manifest_rows, ensure_ascii=False), encoding="utf-8")

            runtime_py = ROOT_PATH / "runtime" / "python.exe"
            if not runtime_py.is_file():
                runtime_py = ROOT_PATH.parent / "runtime" / "python.exe"
            python_exe = str(runtime_py if runtime_py.is_file() else sys.executable)
            worker_script = str(Path(__file__).with_name("qwen_gap_worker.py"))

            cmd = [python_exe, worker_script, str(self.model_dir), str(manifest_path), str(output_path)]
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=120 + len(manifest_rows) * 35,
                    creationflags=_HIDDEN,
                    check=True,
                )
                _ = proc
            except (OSError, subprocess.SubprocessError) as exc:
                err_tail = (getattr(exc, "stderr", b"") or b"")[-300:].decode("utf-8", errors="ignore")
                logger.warning("Qwen3ASRLocalVerifier 批处理执行失败: %s %s", exc, err_tail)
                return {}

            if output_path.is_file():
                for line in output_path.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                        idx = int(row["index"])
                    except (ValueError, KeyError, TypeError):
                        continue
                    cand = idx_to_cand.get(idx)
                    if cand is None:
                        continue
                    sec_text = str(row.get("text") or "").strip()
                    sec_kana = str(row.get("qwen_kana") or "")
                    pri_kana = str(row.get("whisper_kana") or "")
                    sim = (
                        compute_kana_similarity(cand.primary_text, sec_text, kana_a=pri_kana, kana_b=sec_kana)
                        if cand.primary_text and sec_text
                        else None
                    )
                    results[cand.candidate_id] = SecondaryVerificationResult(
                        candidate_id=cand.candidate_id,
                        secondary_text=sec_text,
                        secondary_kana=sec_kana,
                        primary_kana=pri_kana,
                        secondary_language=str(row.get("language") or ""),
                        reading_similarity=sim,
                        backend="qwen3-asr-local",
                    )
        return results


class DualModelVerifier:
    """Stage 2 coordinator invoking a pluggable secondary verifier (default: Qwen3ASRLocalVerifier)."""

    def __init__(self, secondary_fn: Optional[SecondaryVerifierFn] = None, model_dir: Optional[str | Path] = None):
        self._custom_fn = secondary_fn
        self._qwen = None if secondary_fn is not None else Qwen3ASRLocalVerifier(model_dir=model_dir)

    @property
    def available(self) -> bool:
        return self._custom_fn is not None or (self._qwen is not None and self._qwen.available)

    def verify(
        self,
        candidates: Sequence[AnomalyCandidate],
        *,
        wav_path: Optional[str | Path],
        config: ASRVerifierConfig,
    ) -> Dict[str, SecondaryVerificationResult]:
        wav = Path(wav_path) if wav_path else None
        if self._custom_fn is not None:
            return self._custom_fn(candidates, wav, config)
        if self._qwen is not None and self._qwen.available:
            return self._qwen.verify_batch(candidates, wav, config)
        return {}


def _is_non_substantive_qwen(text: str, *, vocal_rms_db: Optional[float] = None) -> Tuple[bool, str]:
    norm = normalize_asr_text(text)
    if not norm:
        return True, "qwen_empty"
    if _PURE_FILLER_RE.fullmatch(norm) and len(norm) <= 4:
        return True, "qwen_pure_filler"
    if _SINGLE_KANA_LOOP_RE.search(norm) or _PHRASE_REPEAT_RE.search(norm):
        return True, "qwen_repetition_artifact"
    if norm in _QWEN_SILENCE_STEMS and (vocal_rms_db is None or vocal_rms_db < -34.0):
        return True, "qwen_silence_stem"
    return False, ""


class VerificationDecisionEngine:
    """Stage 3: Deterministic Shadow Mode decision engine separating all 3 error categories."""

    def __init__(self, config: ASRVerifierConfig = ASRVerifierConfig()):
        self.config = config

    def decide(
        self,
        track: ASREvidenceTrack,
        candidates: Sequence[AnomalyCandidate],
        secondary_results: Dict[str, SecondaryVerificationResult],
    ) -> List[ASRVerificationEvidence]:
        cfg = self.config
        evidence_out: List[ASRVerificationEvidence] = []

        for cand in candidates:
            sec = secondary_results.get(cand.candidate_id)
            sec_text = sec.secondary_text if sec is not None else ""
            reasons = list(cand.reason_codes)
            suspect_type = cand.suspect_type
            error_category = cand.error_category
            decision = "shadow_logged"

            energy_db = (
                cand.vocal_metrics.get("rms_db")
                if cand.vocal_metrics
                else cand.acoustic_metrics.get("rms_db")
            )
            vad_prob = (
                cand.vocal_metrics.get("voiced_frame_ratio")
                if cand.vocal_metrics
                else cand.acoustic_metrics.get("voiced_frame_ratio")
            )

            # --- Category 1: missing_speech ---
            if error_category == "missing_speech":
                if not cand.gate_passed:
                    decision = "shadow_noise_suppressed"
                    reasons.extend(["acoustic_gate_rejected", *cand.gate_reasons])
                elif sec is None:
                    decision = "shadow_logged"
                    reasons.append("secondary_not_run")
                else:
                    non_sub, sub_reason = _is_non_substantive_qwen(
                        sec_text, vocal_rms_db=cand.vocal_metrics.get("rms_db")
                    )
                    if non_sub or len(normalize_asr_text(sec_text)) < cfg.qwen_confirm_min_chars:
                        decision = "shadow_noise_suppressed"
                        reasons.append(sub_reason or "qwen_too_short")
                    else:
                        decision = "shadow_candidate_missing"
                        reasons.append("qwen_speech_confirmed")

            # --- Category 2: recognition_error ---
            elif error_category == "recognition_error":
                if sec is None:
                    decision = "shadow_candidate_recognition_error"
                    reasons.append("secondary_not_run")
                else:
                    non_sub, sub_reason = _is_non_substantive_qwen(
                        sec_text, vocal_rms_db=cand.vocal_metrics.get("rms_db")
                    )
                    sim = sec.reading_similarity
                    if non_sub:
                        # Short 1-2 char valid interjections (e.g. え? vs ええ。) with high reading match are ok
                        if (
                            suspect_type == "weak_speech"
                            and len(normalize_asr_text(cand.primary_text)) <= 2
                            and sim is not None
                            and sim >= 0.65
                        ):
                            decision = "shadow_confirmed_ok"
                            reasons.append(f"short_interjection_match_sim_{sim:.2f}")
                        else:
                            decision = "shadow_candidate_recognition_error"
                            reasons.append(sub_reason or "qwen_empty_on_suspect_cue")
                    elif sim is not None and sim >= cfg.qwen_agree_similarity:
                        decision = "shadow_confirmed_ok"
                        reasons.append(f"qwen_agrees_sim_{sim:.2f}")
                    elif sim is not None and sim < cfg.qwen_disagree_similarity:
                        decision = "shadow_candidate_recognition_error"
                        if suspect_type in ("weak_speech", "language"):
                            suspect_type = "disagreement"
                        reasons.append(f"dual_model_disagreement_sim_{sim:.2f}")
                    else:
                        decision = "shadow_candidate_recognition_error"
                        reasons.append("qwen_partial_match_review")

            # --- Category 3: alignment_anomaly ---
            elif error_category == "alignment_anomaly":
                if sec is not None:
                    sec_norm = normalize_asr_text(sec_text)
                    pri_norm = normalize_asr_text(cand.primary_text)
                    if sec_norm and len(sec_norm) >= len(pri_norm) + 3:
                        decision = "shadow_candidate_alignment"
                        reasons.append("stretched_span_contains_additional_speech")
                    else:
                        decision = "shadow_candidate_alignment"
                        reasons.append("alignment_anomaly_verified_shadow")
                else:
                    decision = "shadow_logged"

            evidence_out.append(
                ASRVerificationEvidence(
                    evidence_id=f"shadow-{error_category[:5]}-{uuid.uuid4().hex[:10]}",
                    asr_run_id=track.asr_run_id,
                    segment_id=cand.segment_id,
                    gap_id=cand.gap_id,
                    start_ms=cand.start_ms,
                    end_ms=cand.end_ms,
                    suspect_type=suspect_type,
                    error_category=error_category,
                    primary_text=cand.primary_text,
                    secondary_text=sec_text,
                    audio_source=cand.audio_source,
                    vad_probability=vad_prob,
                    energy_db=energy_db,
                    decision=decision,
                    reason_codes=reasons,
                    mode="shadow",  # Constraint #6: strictly shadow mode
                    source_word_ids=list(cand.source_word_ids),
                )
            )
        return evidence_out


def deduplicate_against_gap_review(
    evidence_list: Sequence[ASRVerificationEvidence],
    gap_records: Optional[Sequence[Dict[str, Any]]],
    *,
    audio_hash: str = "",
    min_overlap_ratio: float = 0.35,
    min_iou: float = 0.25,
    max_center_delta_ms: int = 400,
) -> Dict[str, Any]:
    """Deduplicate Shadow `missing_speech` entries against Gap Review records by lineage & time range.

    Marks overlapping Shadow candidates in place with `dedup_status="covered_by_gap_review"` and
    `linked_gap_id` so read-only UI can hide duplicates without discarding audit evidence.
    """
    records = [dict(r) for r in (gap_records or ()) if isinstance(r, dict)]
    total_missing = 0
    covered_count = 0
    linked_ids: List[str] = []

    for ev in evidence_list:
        if ev.error_category != "missing_speech":
            continue
        total_missing += 1
        ev.dedup_status = "unique"
        ev.linked_gap_id = None
        ev.reason_codes[:] = [
            code for code in ev.reason_codes if code not in {"dedup_covered_by_gap_review", "gap_review_accepted"}
        ]
        if not records:
            continue

        ev_start = int(ev.start_ms)
        ev_end = max(ev_start + 1, int(ev.end_ms))
        ev_dur = ev_end - ev_start
        ev_mid = (ev_start + ev_end) / 2.0

        best_match: Optional[Tuple[int, float, Dict[str, Any]]] = None
        for rec in records:
            rec_hash = str(rec.get("audio_hash") or "")
            if audio_hash and rec_hash and rec_hash != audio_hash:
                continue
            rec_gap_id = str(rec.get("gap_id") or "")
            ancestors = {
                x
                for x in (
                    rec_gap_id,
                    str(rec.get("parent_gap_id") or ""),
                    *(str(m) for m in (rec.get("merged_from_gap_ids") or ())),
                )
                if x
            }
            # 1. Exact evidence lineage match (gap_id / parent / merged ancestor)
            if ev.gap_id and ev.gap_id in ancestors:
                best_match = (2, 1.0, rec)
                break

            # 2. Time-range overlap match
            r_start = int(rec.get("start_ms", rec.get("start", 0)))
            r_end = max(r_start + 1, int(rec.get("end_ms", rec.get("end", r_start))))
            r_dur = r_end - r_start
            ov = max(0, min(ev_end, r_end) - max(ev_start, r_start))
            union = max(1, max(ev_end, r_end) - min(ev_start, r_start))
            min_len = max(1, min(ev_dur, r_dur))
            ov_ratio = ov / float(min_len)
            iou = ov / float(union)
            mid_delta = abs(ev_mid - ((r_start + r_end) / 2.0))
            if ov > 0 and (ov_ratio >= min_overlap_ratio or iou >= min_iou or mid_delta <= max_center_delta_ms):
                cand = (1, max(ov_ratio, iou), rec)
                if best_match is None or cand[:2] > best_match[:2]:
                    best_match = cand

        if best_match is not None:
            rec = best_match[2]
            gid = str(rec.get("gap_id") or f"gap-span-{rec.get('start_ms', 0)}-{rec.get('end_ms', 0)}")
            ev.dedup_status = "covered_by_gap_review"
            ev.linked_gap_id = gid
            ev.reason_codes.append("dedup_covered_by_gap_review")
            if rec.get("resolution") == "accepted":
                ev.reason_codes.append("gap_review_accepted")
            covered_count += 1
            linked_ids.append(gid)

    return {
        "total_missing_evidence": total_missing,
        "covered_by_gap_review": covered_count,
        "unique_missing_evidence": total_missing - covered_count,
        "linked_gap_ids": sorted(set(linked_ids)),
    }


def compute_shadow_evidence_revision(
    raw_evidence_digest: str,
    verifier_version: str,
    revision_number: int = 1,
) -> str:
    seed = f"{raw_evidence_digest}|{verifier_version}|r{int(revision_number)}"
    short = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"evrev-{int(revision_number)}-{short}"


@dataclass
class ASRVerifierReport:
    """Complete Shadow Mode verification output with project-level persistence & non-mutating attach."""

    verifier_version: str
    mode: str
    evidence: List[ASRVerificationEvidence]
    telemetry: Dict[str, Any]
    summary: Dict[str, Any]
    elapsed_ms: float
    secondary_decode_count: int
    secondary_elapsed_ms: float
    schema_version: int = SHADOW_VERIFIER_SCHEMA_VERSION
    asr_run_id: str = ""
    audio_hash: str = ""
    evidence_revision: str = ""
    revision_number: int = 1
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    gap_dedup_summary: Dict[str, Any] = field(default_factory=dict)
    projection_digest: str = ""

    def matches_track(self, track: ASREvidenceTrack) -> bool:
        return (self.asr_run_id == track.asr_run_id and self.audio_hash == track.audio_sha256
                and self.verifier_version == ASR_VERIFIER_VERSION
                and self.projection_digest == compute_config_hash(track.subtitle_projection.to_dict()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "verifier_version": self.verifier_version,
            "mode": "shadow",  # Strictly read-only shadow persistence
            "asr_run_id": self.asr_run_id,
            "audio_hash": self.audio_hash,
            "evidence_revision": self.evidence_revision,
            "revision_number": int(self.revision_number),
            "created_at": self.created_at,
            "elapsed_ms": self.elapsed_ms,
            "secondary_decode_count": self.secondary_decode_count,
            "secondary_elapsed_ms": self.secondary_elapsed_ms,
            "telemetry": dict(self.telemetry),
            "gap_dedup_summary": dict(self.gap_dedup_summary),
            "projection_digest": self.projection_digest,
            "summary": dict(self.summary),
            "evidence": [ev.to_dict() for ev in self.evidence],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ASRVerifierReport":
        ev_list = [
            ASRVerificationEvidence.from_dict(item)
            for item in (data.get("evidence") or ())
            if isinstance(item, dict)
        ]
        for ev in ev_list:
            ev.mode = "shadow"
        return cls(
            schema_version=int(data.get("schema_version", SHADOW_VERIFIER_SCHEMA_VERSION)),
            verifier_version=str(data.get("verifier_version") or ASR_VERIFIER_VERSION),
            mode="shadow",
            asr_run_id=str(data.get("asr_run_id") or ""),
            audio_hash=str(data.get("audio_hash") or ""),
            evidence_revision=str(data.get("evidence_revision") or ""),
            revision_number=int(data.get("revision_number", 1)),
            created_at=str(data.get("created_at") or datetime.now(timezone.utc).isoformat()),
            evidence=ev_list,
            telemetry=dict(data.get("telemetry") or {}),
            gap_dedup_summary=dict(data.get("gap_dedup_summary") or {}),
            projection_digest=str(data.get("projection_digest") or ""),
            summary=dict(data.get("summary") or {}),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            secondary_decode_count=int(data.get("secondary_decode_count", 0)),
            secondary_elapsed_ms=float(data.get("secondary_elapsed_ms", 0.0)),
        )

    def save(self, path: Path, *, keep_backup: bool = True) -> None:
        atomic_write_json(path, self.to_dict(), keep_backup=keep_backup)

    @classmethod
    def load(cls, path: Path) -> Optional["ASRVerifierReport"]:
        bak = Path(str(path) + ".bak")
        for candidate in (path, bak):
            if not candidate.is_file():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and "evidence" in payload:
                    return cls.from_dict(payload)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("读取 Shadow ASRVerifier 持久化文件失败 %s: %s", candidate, exc)
        return None

    def attach_shadow_evidence(self, source_track: ASREvidenceTrack) -> ASREvidenceTrack:
        """Return a NEW track with Shadow Mode evidence attached to Layer 2 (Layer 1 & 3 untouched)."""
        derived = DerivedVerificationEvidence.from_dict(source_track.derived_verification.to_dict())
        derived.verifier_evidence = [ASRVerificationEvidence.from_dict(ev.to_dict()) for ev in self.evidence]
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


def project_shadow_verifier_path(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Path, str, str, str]:
    """Resolve project-level persistence path for Shadow ASRVerifier results."""
    resolved_sub = resolve_project_source(subtitle_path, video_path)
    project_id, label, media_fp = compute_project_identity(resolved_sub, video_path)
    base_dir = resolve_project_store_dir(
        resolved_sub, video_path, subdir_name="asr_evidence"
    )
    if base_dir.parent == Path(CACHE_PATH):
        path = base_dir / f"shadow_verifier.{project_id}.json"
    else:
        path = base_dir / f"shadow_verifier.{project_id}.json"
    return path, project_id, label, media_fp


def save_project_shadow_verifier(
    report: ASRVerifierReport,
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Path:
    path, _pid, _label, _fp = project_shadow_verifier_path(subtitle_path, video_path)
    existing = ASRVerifierReport.load(path)
    if existing is not None:
        report.revision_number = max(report.revision_number, existing.revision_number + 1)
        if report.asr_run_id or report.audio_hash:
            report.evidence_revision = compute_shadow_evidence_revision(
                f"{report.asr_run_id}|{report.audio_hash}",
                report.verifier_version,
                report.revision_number,
            )
    report.save(path)
    return path


def load_project_shadow_verifier(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Optional[ASRVerifierReport], Path]:
    path, _pid, _label, _fp = project_shadow_verifier_path(subtitle_path, video_path)
    return ASRVerifierReport.load(path), path


class ASRVerifier:
    """Facade composing AnomalyDetector -> DualModelVerifier -> VerificationDecisionEngine."""

    def __init__(
        self,
        *,
        config: ASRVerifierConfig = ASRVerifierConfig(),
        detector: Optional[AnomalyDetector] = None,
        dual_verifier: Optional[DualModelVerifier] = None,
        decision_engine: Optional[VerificationDecisionEngine] = None,
        secondary_fn: Optional[SecondaryVerifierFn] = None,
        model_dir: Optional[str | Path] = None,
    ):
        self.config = config
        self.detector = detector or AnomalyDetector(config)
        self.dual_verifier = dual_verifier or DualModelVerifier(secondary_fn=secondary_fn, model_dir=model_dir)
        self.decision_engine = decision_engine or VerificationDecisionEngine(config)

    def run_shadow(
        self,
        track: ASREvidenceTrack,
        *,
        wav_path: Optional[str | Path] = None,
        vocal_wav_path: Optional[str | Path] = None,
        vad_speech_spans: Optional[Sequence[Dict[str, Any]]] = None,
        gap_records: Optional[Sequence[Dict[str, Any]]] = None,
        run_secondary: bool = True,
        revision_number: int = 1,
    ) -> ASRVerifierReport:
        """Execute 3-stage Shadow Mode verification without mutating `track` or official subtitles."""
        t0 = time.perf_counter()
        candidates, telemetry = self.detector.detect(
            track,
            wav_path=wav_path,
            vocal_wav_path=vocal_wav_path,
            vad_speech_spans=vad_speech_spans,
        )

        sec_results: Dict[str, SecondaryVerificationResult] = {}
        sec_elapsed_ms = 0.0
        if run_secondary and self.dual_verifier.available:
            ts0 = time.perf_counter()
            sec_results = self.dual_verifier.verify(
                candidates,
                wav_path=wav_path,
                config=self.config,
            )
            sec_elapsed_ms = round((time.perf_counter() - ts0) * 1000.0, 2)

        evidence = self.decision_engine.decide(track, candidates, sec_results)
        gap_dedup_summary = deduplicate_against_gap_review(
            evidence,
            gap_records,
            audio_hash=track.audio_sha256,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        by_category = Counter(ev.error_category for ev in evidence)
        by_suspect = Counter(ev.suspect_type for ev in evidence)
        by_decision = Counter(ev.decision for ev in evidence)
        by_dedup = Counter(ev.dedup_status for ev in evidence)

        summary = {
            "total_evidence": len(evidence),
            "by_error_category": dict(sorted(by_category.items())),
            "by_suspect_type": dict(sorted(by_suspect.items())),
            "by_decision": dict(sorted(by_decision.items())),
            "by_dedup_status": dict(sorted(by_dedup.items())),
        }

        ev_rev = compute_shadow_evidence_revision(
            track.raw_evidence.raw_evidence_digest or track.asr_run_id,
            self.config.version,
            revision_number=revision_number,
        )

        return ASRVerifierReport(
            verifier_version=self.config.version,
            mode="shadow",
            asr_run_id=track.asr_run_id,
            audio_hash=track.audio_sha256,
            evidence_revision=ev_rev,
            revision_number=revision_number,
            evidence=evidence,
            telemetry=telemetry,
            gap_dedup_summary=gap_dedup_summary,
            projection_digest=compute_config_hash(track.subtitle_projection.to_dict()),
            summary=summary,
            elapsed_ms=elapsed_ms,
            secondary_decode_count=len(sec_results),
            secondary_elapsed_ms=sec_elapsed_ms,
        )
