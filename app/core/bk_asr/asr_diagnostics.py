"""Phase 1 read-only ASR evidence diagnostics: VAD word coverage and shadow alignment_anomaly analysis.

Strict invariants:
1. NEVER mutates Layer 1 raw_evidence or production subtitle cues.
2. Enforces ASREvidenceTrack.require_reliable_word_timing() so estimated_timestamp
   and unknown_timestamp are strictly rejected as acoustic evidence.
3. All anomaly outputs are emitted in Shadow Mode (mode="shadow", decision="shadow_logged")
   with parameterized thresholds clearly marked as initial uncalibrated defaults
   for Phase 1 baseline measurement.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid
import wave

from app.config import APPDATA_PATH
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    ASRVerificationEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    UnreliableWordTimingError,
    cue_for_words,
    unique_word_owners,
)
from app.core.bk_asr.audio_clips import pcm16_metrics, pcm16_metrics_with_frames, read_pcm16, voiced_frame_ratio
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger

logger = setup_logger("asr_diagnostics")

DIAGNOSTICS_VERSION = "asr-diagnostics-v1-uncalibrated"


@dataclass(frozen=True)
class DiagnosticsConfig:
    """Parameterized Phase 1 diagnostic thresholds (initial baseline defaults, pending Phase 2 calibration)."""

    # VAD extraction (webrtcvad over 16kHz mono PCM16)
    vad_aggressiveness: int = 3
    vad_min_speech_ms: int = 360
    vad_hangover_ms: int = 420
    vad_min_rms_db: float = -45.0

    # Word-level coverage set difference: G_suspect = V_speech \ U [w.start - pad, w.end + pad]
    word_pad_ms: int = 180
    min_uncovered_gap_ms: int = 400
    merge_uncovered_gap_ms: int = 250
    min_gap_rms_db: float = -42.0
    relative_vad: bool = True
    relative_margin_db: float = 9.0
    max_relative_gaps: int = 32

    # Shadow Mode alignment_anomaly thresholds (uncalibrated initial defaults)
    collapsed_word_max_ms: int = 40
    collapsed_run_min_words: int = 2
    stretched_short_word_max_chars: int = 2
    stretched_short_word_min_ms: int = 1200
    overlong_word_min_ms: int = 2500
    low_conf_word_prob_threshold: float = 0.35
    low_conf_cluster_min_words: int = 3
    projection_drift_min_ms: int = 500
    intra_cue_word_gap_min_ms: int = 3000
    optimize_timing_end_slack_ms: int = 750
    optimize_timing_start_slack_ms: int = 250


def _ensure_webrtcvad():
    try:
        import webrtcvad

        return webrtcvad
    except ImportError:
        runtime_dir = Path(APPDATA_PATH) / "gap-review-runtime"
        if runtime_dir.is_dir() and str(runtime_dir) not in sys.path:
            sys.path.insert(0, str(runtime_dir))
        import webrtcvad

        return webrtcvad


def _measure_wav_span_metrics(audio: wave.Wave_read, start_ms: int, end_ms: int) -> Dict[str, float]:
    """Both callers validate 16 kHz mono PCM16 before reading any spans."""
    metrics = pcm16_metrics(read_pcm16(audio, start_ms, end_ms))
    return {key: metrics[key] for key in ("rms_db", "peak_db", "voiced_frame_ratio", "dynamic_range_db")}


def extract_vad_speech_spans(
    wav_path: str | Path,
    *,
    config: DiagnosticsConfig = DiagnosticsConfig(),
) -> Tuple[List[Dict[str, Any]], int]:
    """Scan a 16kHz mono PCM16 WAV for sustained VAD speech spans with acoustic energy metrics.

    Returns:
        (vad_speech_spans, audio_duration_ms)
    """
    webrtcvad = _ensure_webrtcvad()
    detector = webrtcvad.Vad(config.vad_aggressiveness)
    spans: List[Dict[str, Any]] = []

    with wave.open(str(wav_path), "rb") as audio:
        if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1):
            raise ValueError("VAD 词级覆盖分析需要 16 kHz 单声道 16-bit PCM WAV 音频")
        duration_ms = audio.getnframes() // 16
        first = last = None
        voiced_ms = 0
        raw_spans: List[Tuple[int, int]] = []

        for position in range(0, max(0, duration_ms - 29), 30):
            frame = audio.readframes(480)
            if len(frame) != 960:
                break
            if detector.is_speech(frame, 16000):
                if first is None:
                    first = position
                last = position + 30
                voiced_ms += 30
            if first is None:
                continue
            if position - last >= config.vad_hangover_ms or position + 60 > duration_ms:
                if voiced_ms >= config.vad_min_speech_ms and last > first:
                    raw_spans.append((first, last))
                first = last = None
                voiced_ms = 0

        if first is not None and last is not None and voiced_ms >= config.vad_min_speech_ms and last > first:
            raw_spans.append((first, last))

        for start_ms, end_ms in raw_spans:
            metrics = _measure_wav_span_metrics(audio, start_ms, end_ms)
            if metrics["rms_db"] < config.vad_min_rms_db:
                continue
            spans.append(
                {
                    "start_ms": int(start_ms),
                    "end_ms": int(end_ms),
                    "duration_ms": int(end_ms - start_ms),
                    "detector": f"webrtcvad-a{config.vad_aggressiveness}",
                    **metrics,
                }
            )
    return spans, duration_ms


def _merge_intervals(intervals: Sequence[Tuple[int, int]], *, merge_gap_ms: int = 0) -> List[Tuple[int, int]]:
    clean = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not clean:
        return []
    merged: List[List[int]] = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        if a <= merged[-1][1] + merge_gap_ms:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _subtract_intervals(
    base_intervals: Sequence[Tuple[int, int]],
    subtract_intervals: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Compute set difference: base_intervals \\ subtract_intervals."""
    base = _merge_intervals(base_intervals)
    subs = _merge_intervals(subtract_intervals)
    if not base or not subs:
        return base
    result: List[Tuple[int, int]] = []
    j = 0
    for a, b in base:
        cur = a
        while j < len(subs) and subs[j][1] <= cur:
            j += 1
        k = j
        while k < len(subs) and subs[k][0] < b:
            sa, sb = subs[k]
            if sa > cur:
                result.append((cur, min(sa, b)))
            cur = max(cur, sb)
            if cur >= b:
                break
            k += 1
        if cur < b:
            result.append((cur, b))
    return result


def compute_word_coverage_gaps(
    track: ASREvidenceTrack,
    vad_speech_spans: Sequence[Dict[str, Any]],
    *,
    wav_path: Optional[str | Path] = None,
    config: DiagnosticsConfig = DiagnosticsConfig(),
    measure_span: Callable[[wave.Wave_read, int, int], Dict[str, float]] = _measure_wav_span_metrics,
) -> Dict[str, Any]:
    """Compute word-level VAD coverage and set-difference G_suspect = V_speech \\ U W_i.

    Strictly enforces real_word_timestamp via track.require_reliable_word_timing().
    """
    track.require_reliable_word_timing("word_coverage_gap_analysis")
    active_words = track.effective_words()

    vad_intervals = _merge_intervals(
        [(int(s["start_ms"]), int(s["end_ms"])) for s in vad_speech_spans]
    )
    total_vad_ms = sum(b - a for a, b in vad_intervals)

    padded_words = _merge_intervals(
        [
            (max(0, w.start_ms - config.word_pad_ms), w.end_ms + config.word_pad_ms)
            for w in active_words
            if w.end_ms >= w.start_ms
        ]
    )
    raw_uncovered = _subtract_intervals(vad_intervals, padded_words)
    uncovered_raw_ms = sum(b - a for a, b in raw_uncovered)
    covered_vad_ms = max(0, total_vad_ms - uncovered_raw_ms)
    coverage_ratio = round(covered_vad_ms / total_vad_ms, 4) if total_vad_ms > 0 else None

    # Merge tiny adjacent uncovered slivers and filter below minimum duration / acoustic floor
    merged_candidates = _merge_intervals(raw_uncovered, merge_gap_ms=config.merge_uncovered_gap_ms)
    # Candidate windows are disjoint and sorted. Visit each actual overlap
    # once, retaining projection order even if the cues themselves overlap.
    gap_ends = [end for _, end in merged_candidates]
    overlaps = [[] for _ in merged_candidates]
    for cue in track.subtitle_projection.cues:
        if cue.end_ms <= cue.start_ms:
            continue
        pos = bisect_right(gap_ends, cue.start_ms)
        while pos < len(merged_candidates) and merged_candidates[pos][0] < cue.end_ms:
            overlaps[pos].append(cue.cue_index)
            pos += 1

    # Estimate the quiet background from sparse samples within +/-30s. Cache by
    # second to avoid rereading a minute of audio for every overlapping window.
    samples = {}

    def measure_window(start, end):
        if measure_span is not _measure_wav_span_metrics:
            return measure_span(wav_handle, start, end), None
        metrics, energies = pcm16_metrics_with_frames(read_pcm16(wav_handle, start, end))
        metrics.pop("raw_rms")
        return metrics, energies

    def activity_score(start, end, metrics, energies):
        rms = metrics.get("rms_db", -99.0)
        ratio = metrics.get("voiced_frame_ratio", 0.0)
        if (not config.relative_vad or not wav_handle or rms < -62
                or (metrics.get("peak_db", -99.0) - rms < 7 and metrics.get("dynamic_range_db", 0) < 6)):
            return None
        center = (start + end) // 2000
        levels = []
        for second in range(max(0, center - 30), center + 31, 2):
            ms = second * 1000
            if ms + 250 > wav_handle.getnframes() // 16 or start < ms + 250 and ms < end:
                continue
            if second not in samples:
                samples[second] = measure_span(wav_handle, ms, ms + 250).get("rms_db", -99.0)
            levels.append(samples[second])
        if not levels:
            return None
        noise = max(-75., sorted(levels)[len(levels) // 5])
        floor = noise + config.relative_margin_db
        if rms < floor:
            return None
        # The ordinary frame gate is fixed at -45 dB. Quiet speech can remain
        # entirely below that level even with a clear local signal-to-noise ratio.
        if ratio < .03 and floor < -45:
            if energies is None:  # A custom measurement may not supply per-frame energies.
                ratio = pcm16_metrics(read_pcm16(wav_handle, start, end), voiced_floor_db=floor)["voiced_frame_ratio"]
            else:
                ratio = voiced_frame_ratio(energies, floor_db=floor)
        if ratio < .03:
            return None
        return round(min(35., rms - noise) + 12 * ratio, 2)

    wav_handle: Optional[wave.Wave_read] = None
    try:
        if wav_path is not None:
            wav_handle = wave.open(str(wav_path), "rb")
            if (wav_handle.getframerate(), wav_handle.getsampwidth(), wav_handle.getnchannels()) != (16000, 2, 1):
                wav_handle.close()
                wav_handle = None

        suspect_gaps: List[Dict[str, Any]] = []
        for (a, b), overlapping_cues in zip(merged_candidates, overlaps):
            check_cancelled()
            dur_ms = b - a
            if dur_ms < config.min_uncovered_gap_ms:
                continue
            metrics, energies = measure_window(a, b) if wav_handle is not None else ({}, None)
            if metrics and metrics.get("rms_db", -99.0) < config.min_gap_rms_db:
                score = activity_score(a, b, metrics, energies)
                if score is None:
                    continue
                metrics = dict(metrics, relative_score=score)

            if overlapping_cues:
                kind = "gap_intra_cue"
            else:
                kind = "gap_inter_cue"

            suspect_gaps.append(
                {
                    "start_ms": a,
                    "end_ms": b,
                    "duration_ms": dur_ms,
                    "kind": kind,
                    "overlapping_cue_indices": overlapping_cues,
                    **metrics,
                }
            )

        # Supplement: scan long subtitle silences & reanchored vacuums outside VAD spans
        # (Silero VAD can miss speech inside long gaps; surface acoustic cues for review without auto-inserting).
        vad_blind_gap_count = 0
        if wav_handle is not None and track.subtitle_projection.cues:
            long_silences: List[Tuple[int, int]] = []
            ordered_cues = sorted(
                (
                    (int(c.start_ms), int(c.end_ms))
                    for c in track.subtitle_projection.cues
                    if c.end_ms > c.start_ms
                ),
                key=lambda pair: (pair[0], pair[1]),
            )
            if ordered_cues:
                if ordered_cues[0][0] >= 8000:
                    long_silences.append((0, ordered_cues[0][0]))
                prev_end = ordered_cues[0][1]
                for cs, ce in ordered_cues[1:]:
                    if cs - prev_end >= 6000:
                        long_silences.append((prev_end, cs))
                    if ce > prev_end:
                        prev_end = ce
                audio_dur = track.audio_duration_ms
                if audio_dur and audio_dur - prev_end >= 8000:
                    long_silences.append((prev_end, int(audio_dur)))
            for ev in track.derived_verification.refinement_events or ():
                if not isinstance(ev, dict) or ev.get("action") != "reanchor_overlong":
                    continue
                before_list = ev.get("before") or ()
                after_list = ev.get("after") or ()
                if len(before_list) == 1 and len(after_list) == 1:
                    bs, be = int(before_list[0].get("start_ms", 0)), int(before_list[0].get("end_ms", 0))
                    as_, ae = int(after_list[0].get("start_ms", 0)), int(after_list[0].get("end_ms", 0))
                    if as_ - bs >= 4000:
                        long_silences.append((bs, as_))
                    if be - ae >= 4000:
                        long_silences.append((ae, be))

            if long_silences:
                covered_any = _merge_intervals(list(vad_intervals) + list(padded_words))
                blind_spans = _subtract_intervals(_merge_intervals(long_silences), covered_any)
                strong_floor = max(config.min_gap_rms_db, -34.0)
                min_blind_ms = max(config.min_uncovered_gap_ms, 1200)
                for ga, gb in blind_spans:
                    check_cancelled()
                    if gb - ga < 3000:
                        continue
                    active_windows: List[Tuple[int, int]] = []
                    pos = ga
                    while pos < gb:
                        win_end = min(gb, pos + 2000)
                        if win_end - pos < 500:
                            break
                        wm, energies = measure_window(pos, win_end)
                        strong = (wm.get("rms_db", -99.0) >= strong_floor
                                  and (wm.get("voiced_frame_ratio", 0.0) >= .25
                                       or wm.get("peak_db", -99.0) >= -18.0))
                        if strong or activity_score(pos, win_end, wm, energies) is not None:
                            active_windows.append((pos, win_end))
                        if win_end >= gb:
                            break
                        pos += 1000
                    for sa, sb in _merge_intervals(active_windows, merge_gap_ms=1500):
                        dur_s_ms = sb - sa
                        if dur_s_ms < min_blind_ms:
                            continue
                        sm, energies = measure_window(sa, sb)
                        if sm.get("rms_db", -99.0) < strong_floor:
                            score = activity_score(sa, sb, sm, energies)
                            if score is None:
                                continue
                            sm = dict(sm, relative_score=score)
                        suspect_gaps.append(
                            {
                                "start_ms": sa,
                                "end_ms": sb,
                                "duration_ms": dur_s_ms,
                                "kind": "gap_vad_blind_acoustic",
                                "vad_blind": True,
                                "overlapping_cue_indices": [],
                                **sm,
                            }
                        )
                        vad_blind_gap_count += 1
                if vad_blind_gap_count:
                    suspect_gaps.sort(key=lambda item: (item["start_ms"], item["end_ms"]))
    finally:
        if wav_handle is not None:
            wav_handle.close()

    relative = sorted((g for g in suspect_gaps if "relative_score" in g),
                      key=lambda g: -g["relative_score"])
    selected = {id(g) for g in relative[:max(0, config.max_relative_gaps)]}
    suspect_gaps = [g for g in suspect_gaps if "relative_score" not in g or id(g) in selected]
    counts = Counter(g["kind"] for g in suspect_gaps)
    return {
        "vad_span_count": len(vad_intervals),
        "active_word_count": len(active_words),
        "total_vad_speech_ms": total_vad_ms,
        "covered_vad_speech_ms": covered_vad_ms,
        "word_coverage_ratio": coverage_ratio,
        "suspect_gap_count": len(suspect_gaps),
        "inter_cue_gap_count": counts["gap_inter_cue"],
        "intra_cue_gap_count": counts["gap_intra_cue"],
        "vad_blind_gap_count": counts["gap_vad_blind_acoustic"],
        "suspect_gap_total_ms": sum(g["duration_ms"] for g in suspect_gaps),
        "suspect_gaps": suspect_gaps,
    }


def detect_alignment_anomalies(
    track: ASREvidenceTrack,
    *,
    config: DiagnosticsConfig = DiagnosticsConfig(),
) -> Dict[str, Any]:
    """Detect Shadow Mode alignment_anomaly candidates over reliable word timestamps.

    Strictly enforces track.require_reliable_word_timing(). Never mutates track or cues.
    """
    track.require_reliable_word_timing("alignment_anomaly_detector")
    active_words = track.effective_words()
    word_by_id = {w.word_id: w for w in active_words}

    word_to_cue = unique_word_owners(track.subtitle_projection.cues)

    evidence_list: List[ASRVerificationEvidence] = []
    reason_counts: Counter[str] = Counter()
    affected_cues: set[int] = set()

    def _emit(
        *,
        start_ms: int,
        end_ms: int,
        text: str,
        reason_code: str,
        words: Sequence[RawWordEvidence],
        cue: Optional[SubtitleCueProjection] = None,
    ) -> None:
        if cue is None and words:
            cue = cue_for_words(word_to_cue, [word.word_id for word in words])
        if cue is not None:
            affected_cues.add(cue.cue_index)
        reason_counts[reason_code] += 1
        evidence_list.append(
            ASRVerificationEvidence(
                evidence_id=f"shadow-align-{uuid.uuid4().hex[:12]}",
                asr_run_id=track.asr_run_id,
                segment_id=(cue.segment_id or None) if cue is not None else None,
                gap_id=None,
                start_ms=int(start_ms),
                end_ms=int(max(start_ms, end_ms)),
                suspect_type="alignment_anomaly",
                error_category="alignment_anomaly",
                primary_text=text,
                secondary_text="",
                audio_source="original",
                decision="shadow_logged",
                reason_codes=[reason_code],
                mode="shadow",
                source_word_ids=[w.word_id for w in words],
            )
        )

    # 1. Contiguous collapsed word timing runs (<= 40ms per word)
    i = 0
    n = len(active_words)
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
            if len(run) >= config.collapsed_run_min_words or (
                dur == 0 and len(normalize_asr_text(w.text)) >= 2
            ):
                _emit(
                    start_ms=run[0].start_ms,
                    end_ms=run[-1].end_ms,
                    text="".join(x.text for x in run),
                    reason_code="collapsed_word_timing",
                    words=run,
                )
            i = j
        else:
            i += 1

    # 2. Stretched short words (1-2 chars >= 1200ms) & overlong single words (>= 2500ms)
    for w in active_words:
        norm_w = normalize_asr_text(w.text)
        if not norm_w:
            continue
        dur = w.end_ms - w.start_ms
        if len(norm_w) <= config.stretched_short_word_max_chars and dur >= config.stretched_short_word_min_ms:
            _emit(
                start_ms=w.start_ms,
                end_ms=w.end_ms,
                text=w.text,
                reason_code="stretched_short_word",
                words=[w],
            )
        elif dur >= config.overlong_word_min_ms:
            _emit(
                start_ms=w.start_ms,
                end_ms=w.end_ms,
                text=w.text,
                reason_code="overlong_word_duration",
                words=[w],
            )

    # 3. Low-confidence word clusters (>= 3 consecutive words with prob < 0.35)
    i = 0
    while i < n:
        w = active_words[i]
        if w.probability is not None and w.probability < config.low_conf_word_prob_threshold:
            j = i + 1
            while (
                j < n
                and active_words[j].probability is not None
                and active_words[j].probability < config.low_conf_word_prob_threshold
                and active_words[j].start_ms - active_words[j - 1].end_ms <= 500
            ):
                j += 1
            run = active_words[i:j]
            if len(run) >= config.low_conf_cluster_min_words:
                _emit(
                    start_ms=run[0].start_ms,
                    end_ms=run[-1].end_ms,
                    text="".join(x.text for x in run),
                    reason_code="low_confidence_word_cluster",
                    words=run,
                )
            i = j
        else:
            i += 1

    # 4. Projection boundary drift vs Layer 1 raw source_word_ids span
    # IMPORTANT: This measures display boundary drift RELATIVE TO LAYER 1 RAW ASR WORD TIMESTAMPS,
    # NOT true acoustic alignment error against human-annotated audio onset/offset.
    adjusted_by = str(track.subtitle_projection.timing_adjusted_by or "")
    reanchored_cues: set[Tuple[int, int, str]] = set()
    for ev in track.derived_verification.refinement_events or ():
        if not isinstance(ev, dict):
            continue
        action = str(ev.get("action") or "")
        reasons = ev.get("reasons") or ()
        if action == "reanchor_overlong" or any(
            isinstance(r, str) and r.startswith("reanchor_") for r in reasons
        ):
            for after in ev.get("after") or ():
                if isinstance(after, dict):
                    reanchored_cues.add(
                        (
                            int(after.get("start_ms", -1)),
                            int(after.get("end_ms", -1)),
                            normalize_asr_text(str(after.get("text") or "")),
                        )
                    )

    for cue in track.subtitle_projection.cues:
        mapped = [word_by_id[wid] for wid in cue.source_word_ids if wid in word_by_id]
        if not mapped:
            continue
        mapped_sorted = sorted(mapped, key=lambda w: (w.start_ms, w.end_ms))

        # 4a. Intra-cue inter-word silence gap (Whisper DTW pinning tokens across dead silence)
        if len(mapped_sorted) >= 2:
            max_internal_gap = 0
            for idx_w in range(1, len(mapped_sorted)):
                prev_w = mapped_sorted[idx_w - 1]
                cur_w = mapped_sorted[idx_w]
                gap_ms = cur_w.start_ms - prev_w.end_ms
                if (
                    gap_ms >= config.intra_cue_word_gap_min_ms
                    and cue.start_ms <= prev_w.end_ms + 500
                    and cue.end_ms >= cur_w.start_ms - 500
                ):
                    max_internal_gap = max(max_internal_gap, gap_ms)
            if max_internal_gap >= config.intra_cue_word_gap_min_ms:
                _emit(
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    text=cue.text,
                    reason_code="intra_cue_word_gap",
                    words=mapped_sorted,
                    cue=cue,
                )

        # 4b. Projection boundary drift (exempting legitimate optimize_timing & intentional reanchor_overlong)
        if (cue.start_ms, cue.end_ms, normalize_asr_text(cue.text)) in reanchored_cues:
            continue
        raw_start = min(w.start_ms for w in mapped)
        raw_end = max(w.end_ms for w in mapped)
        start_delta = cue.start_ms - raw_start
        end_delta = cue.end_ms - raw_end
        start_drift = abs(start_delta)
        end_drift = abs(end_delta)
        if adjusted_by == "optimize_timing":
            # optimize_timing(threshold_ms=1000) legitimately extends end forward by <=750ms
            # and pulls start backward by <=250ms (3/4 and 1/4 of a <1000ms inter-cue gap).
            if start_delta <= 0 and start_drift <= config.optimize_timing_start_slack_ms:
                start_drift = 0
            if end_delta >= 0 and end_drift <= config.optimize_timing_end_slack_ms:
                end_drift = 0
        if max(start_drift, end_drift) >= config.projection_drift_min_ms:
            _emit(
                start_ms=min(cue.start_ms, raw_start),
                end_ms=max(cue.end_ms, raw_end),
                text=cue.text,
                reason_code="projection_boundary_drift",
                words=mapped,
                cue=cue,
            )

    return {
        "mode": "shadow",
        "metric_scope": {
            "projection_boundary_drift": (
                "relative_to_layer1_raw_word_evidence "
                "(not ground-truth acoustic onset/offset alignment error)"
            )
        },
        "total_anomalies": len(evidence_list),
        "affected_cue_count": len(affected_cues),
        "by_reason_code": dict(sorted(reason_counts.items())),
        "shadow_evidence": [ev.to_dict() for ev in evidence_list],
    }


def _percentile(sorted_values: Sequence[float], pct: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(float(sorted_values[0]), 4)
    k = (len(sorted_values) - 1) * pct
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(float(sorted_values[int(k)]), 4)
    val = sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)
    return round(float(val), 4)


def summarize_evidence_track(track: ASREvidenceTrack) -> Dict[str, Any]:
    """Summarize lineage, mapping coverage, and raw word statistics of an ASREvidenceTrack."""
    cues = track.subtitle_projection.cues
    exact_mapped = sum(1 for c in cues if c.alignment_status == "exact_word_mapped")
    partial_or_retrans = sum(1 for c in cues if c.alignment_status == "partial_or_retranscribed")
    unmapped = sum(1 for c in cues if c.alignment_status == "unmapped")

    words = track.raw_evidence.words
    probs = sorted(w.probability for w in words if w.probability is not None)
    durs = sorted(max(0, w.end_ms - w.start_ms) for w in words)

    return {
        "asr_run_id": track.asr_run_id,
        "evidence_schema_version": track.evidence_schema_version,
        "evidence_version": track.evidence_version,
        "asr_engine": track.asr_engine,
        "model_name": track.model_name,
        "timing_origin": track.timing_origin,
        "word_timing_reliable": track.is_reliable_word_timing(),
        "raw_evidence_integrity_ok": track.raw_evidence.verify_integrity(),
        "recovered_from_cache": track.recovered_from_cache,
        "legacy_cache_degraded": track.legacy_cache_degraded,
        "audio_sha256": track.audio_sha256,
        "config_hash": track.config_hash,
        "raw_segment_count": len(track.raw_evidence.raw_segments),
        "raw_word_count": len(words),
        "effective_word_count": len(track.derived_verification.effective_word_ids),
        "projected_cue_count": len(cues),
        "exact_word_mapped_count": exact_mapped,
        "exact_word_mapped_ratio": round(exact_mapped / len(cues), 4) if cues else 0.0,
        "partial_or_retranscribed_count": partial_or_retrans,
        "unmapped_count": unmapped,
        "filter_status": track.derived_verification.filter_status,
        "decision_count": len(track.derived_verification.decisions),
        "refinement_event_count": len(track.derived_verification.refinement_events),
        "timing_adjusted_by": track.subtitle_projection.timing_adjusted_by,
        "word_probability_stats": {
            "count": len(probs),
            "mean": round(sum(probs) / len(probs), 4) if probs else None,
            "p10": _percentile(probs, 0.10),
            "p50": _percentile(probs, 0.50),
        },
        "word_duration_ms_stats": {
            "count": len(durs),
            "p10": _percentile(durs, 0.10),
            "p50": _percentile(durs, 0.50),
            "p95": _percentile(durs, 0.95),
            "max": int(durs[-1]) if durs else None,
        },
    }


def analyze_evidence_diagnostics(
    track: ASREvidenceTrack,
    *,
    wav_path: Optional[str | Path] = None,
    vad_speech_spans: Optional[Sequence[Dict[str, Any]]] = None,
    config: DiagnosticsConfig = DiagnosticsConfig(),
) -> Dict[str, Any]:
    """Run complete Phase 1 read-only evidence diagnostics (lineage + VAD word coverage + shadow alignment_anomaly)."""
    summary = summarize_evidence_track(track)
    result: Dict[str, Any] = {
        "diagnostics_version": DIAGNOSTICS_VERSION,
        "thresholds_calibrated": False,
        "summary": summary,
        "word_coverage": None,
        "alignment_anomalies": None,
        "skipped_reason": None,
    }

    if not track.is_reliable_word_timing():
        result["skipped_reason"] = (
            f"unreliable_word_timing:{track.timing_origin}"
            + (":legacy_cache_degraded" if track.legacy_cache_degraded else "")
        )
        return result

    result["alignment_anomalies"] = detect_alignment_anomalies(track, config=config)

    resolved_vad_spans: Optional[Sequence[Dict[str, Any]]] = vad_speech_spans
    if resolved_vad_spans is None and track.raw_evidence.vad_speech_spans:
        resolved_vad_spans = track.raw_evidence.vad_speech_spans
    if resolved_vad_spans is None and wav_path is not None:
        resolved_vad_spans, _dur = extract_vad_speech_spans(wav_path, config=config)

    if resolved_vad_spans is not None:
        result["word_coverage"] = compute_word_coverage_gaps(
            track,
            resolved_vad_spans,
            wav_path=wav_path,
            config=config,
        )
    return result
