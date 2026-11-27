"""Global Dynamic Programming (DP) subtitle segmenter over reliable Layer 1/2 ASR word evidence.

Design invariants (ASR Core v2 Constraint #3 & #5):
1. Strictly requires real word-level timestamps via `ASREvidenceTrack.require_reliable_word_timing()`.
   Estimated or unknown timestamps are rejected with `UnreliableWordTimingError`.
2. Hard constraints (never violated):
   - Character-level text preservation over the effective word stream (fail-safe fallback on violation).
   - Frozen / protected subtitle boundary preservation (protected islands are never split internally
     and never merged with adjacent editable words).
   - Monotonic, non-overlapping, positive-duration timeline (`0 <= start_ms < end_ms`).
3. Soft penalties (parameterized & calibrated experimentally):
   `C = C_base + C_duration + C_length + C_semantic + C_pause + C_alignment`
   Linguistic rules are expressed as soft penalties/rewards rather than brittle hard failures.
4. Layer 1 `raw_evidence` is strictly immutable; DP produces a new Layer 3 `SubtitleProjectionEvidence`
   with exact `source_word_ids` lineage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.bk_asr.asr_data import ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DerivedVerificationEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
)
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text

DP_SEGMENTER_VERSION = "dp-calibrated-v1"
DP_CALIBRATED_V1_VERSION = "dp-calibrated-v1"

_TERMINAL_PUNCT_RE = re.compile(r"(?:[。！？?!…]|\.{2,})[」』）\)\]]*$")
_COMMA_PUNCT_RE = re.compile(r"[、，,]$")
_PURE_PUNCT_RE = re.compile(r"^[\s、。，．,.！？!?…・ー「」『』（）()\[\]【】]+$")
_SMALL_KANA_OR_PROLONG_RE = re.compile(r"^[っーゃゅょぁぃぅぇぉァィゥェォッャュョ・]")

_KATAKANA_END_RE = re.compile(r"[ァ-ヺー]$")
_KATAKANA_START_RE = re.compile(r"^[ァ-ヺー]")
_ASCII_END_RE = re.compile(r"[A-Za-z0-9]$")
_ASCII_START_RE = re.compile(r"^[A-Za-z0-9]")
_KANJI_END_RE = re.compile(r"[一-龥]$")
_KANJI_START_RE = re.compile(r"^[一-龥]")
_KANJI_ONLY_RE = re.compile(r"^[一-龥]+$")
_HIRA_START_RE = re.compile(r"^[ぁ-ゖ]")
_HIRA_ONLY_RE = re.compile(r"^[ぁ-ゖ]+$")
_HONORIFIC_PREFIX_END_RE = re.compile(r"(?:^|[、。，,！？!?\s])(?:お|ご)$")

# Bound grammatical starts that should strongly discourage starting a new cue immediately.
_BOUND_RIGHT_START_RE = re.compile(
    r"^(?:"
    r"[、。，．,.！？!?…・っーゃゅょぁぃぅぇぉァィゥェォッャュョ]"
    r"|(?:を|が|に|へ|の)(?=$|[ぁ-ゖァ-ヺ一-龥\s、。！？?!])"
    r"|は(?!い(?:[、。！？?!\s]|$)|は|あ)(?=$|[ぁ-ゖァ-ヺ一-龥\s、。])"
    r"|で(?!も|は|き|す)(?=$|[ぁ-ゖァ-ヺ一-龥\s、。])"
    r"|と(?!にかく|りあえず)(?=$|思|[ぁ-ゖ\s、。])"
    r"|も(?!っと|う)(?=$|\s|[、。])"
    r"|(?:ね|よ|よね|か|さ|わ|ぞ|ぜ|ます|ません|ました|です|でした|だ|だろ|だろう"
    r"|ない|った|って|て|し|けど|けれど|から|のに|ので|ながら|たり|よう|にな|ってる)(?:[。！？?!…]?$)"
    r")"
)

_PREDICATE_END_RE = re.compile(
    r"(?:ます|ません|ました|です|でした|ください|くださいませ|しろ|せよ|込め|落とせ|ない|だろ|だろう|だ)$"
)
_STRONG_CONJUNCTIVE_END_RE = re.compile(
    r"(?:けど|けれど|から|ので|のに|して|って|ながら|たり|て|で|し)$"
)
_WEAK_PARTICLE_END_RE = re.compile(r"(?:の|が|は|も|を|に|へ|と)$")


@dataclass(frozen=True)
class DPSegmenterConfig:
    """Parameterized cost weights and thresholds for Global DP segmentation.

    All numerical defaults are explicitly exposed for empirical calibration in Phase 2.
    """

    version: str = DP_SEGMENTER_VERSION

    # Search window limits (soft search beam over effective word stream)
    max_window_words: int = 64
    max_window_span_ms: int = 20000

    # Base cue cost (calibrated > non-terminal rewards so healthy sentences stay intact)
    cue_base_cost: float = 4.2

    # C_duration parameters
    min_cue_duration_ms: int = 120
    ideal_min_duration_ms: int = 1000
    ideal_max_duration_ms: int = 6200
    soft_max_duration_ms: int = 8000
    max_cps: float = 10.0
    w_short_duration: float = 4.5
    w_over_ideal_duration: float = 1.6
    w_over_soft_max_duration: float = 7.5
    w_cps: float = 1.0

    # C_length parameters (normalized character count)
    ideal_min_chars: int = 5
    target_max_chars: int = 26
    soft_max_chars: int = 30
    w_short_chars: float = 1.6
    w_over_target_chars: float = 0.75
    w_over_soft_max_chars: float = 3.0

    # C_semantic soft penalties (positive = discourage split) & rewards (negative = encourage split)
    pen_split_punct_or_small_kana: float = 18.0
    pen_split_katakana_run: float = 16.0
    pen_split_ascii_run: float = 14.0
    pen_split_honorific_prefix: float = 12.0
    pen_split_kanji_okurigana: float = 12.0
    pen_split_kanji_compound: float = 10.5
    pen_split_bound_right_start: float = 20.0
    pen_split_mid_clause_no_pause: float = 3.2

    reward_terminal_punct: float = -5.2
    reward_comma_punct: float = -2.2
    reward_predicate_end: float = -2.0
    reward_strong_conjunctive_end: float = -1.6
    reward_weak_particle_end: float = -0.6

    # C_pause parameters
    stretched_word_max_chars: int = 2
    stretched_pause_min_ms: int = 950
    stretched_clamp_keep_ms: int = 350
    clamp_stretched_onset: bool = False  # Calibrated: blind clamping causes boundary drift & coverage loss
    pause_reward_scale: float = 1.65
    absorbed_pause_discount: float = 0.65
    reward_raw_segment_boundary: float = -2.4
    internal_true_gap_threshold_ms: int = 800
    w_internal_true_gap: float = 6.5
    w_internal_terminal_punct: float = 6.0
    internal_stretched_threshold_ms: int = 1800
    w_internal_stretched_word: float = 0.0

    # C_alignment parameters
    collapsed_word_max_ms: int = 40
    low_conf_prob_threshold: float = 0.35
    pen_split_collapsed_run: float = 3.5
    pen_split_low_conf_cluster: float = 2.0
    reward_clampable_stretched_onset: float = -0.6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_digest(self) -> str:
        canonical = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Frozen Phase 2 calibrated default preset — DO NOT modify weights in place; create v2 if recalibrating.
DP_CALIBRATED_V1_CONFIG = DPSegmenterConfig(version=DP_CALIBRATED_V1_VERSION)
DP_CALIBRATED_V1_DIGEST = DP_CALIBRATED_V1_CONFIG.config_digest()


def get_dp_calibrated_v1_config() -> DPSegmenterConfig:
    """Return the immutable frozen dp-calibrated-v1 parameter configuration."""
    return DP_CALIBRATED_V1_CONFIG


@dataclass
class ProtectedIsland:
    """Hard indivisible word-index range [start_idx, end_idx) representing a frozen/protected cue."""

    start_idx: int
    end_idx: int
    segment_id: str = ""
    preserved_text: Optional[str] = None
    preserved_start_ms: Optional[int] = None
    preserved_end_ms: Optional[int] = None


@dataclass
class DPSegmentationResult:
    """Result returned by Global DP segmentation (Layer 3 projection + diagnostics)."""

    segments: List[ASRDataSeg]
    projection: SubtitleProjectionEvidence
    total_cost: float
    used_fallback: bool
    fallback_reason: str = ""
    effective_word_count: int = 0
    protected_island_count: int = 0
    clamped_onset_count: int = 0
    elapsed_ms: float = 0.0
    config: Dict[str, Any] = field(default_factory=dict)
    cost_breakdown: Dict[str, float] = field(default_factory=dict)

    def build_projected_track(self, source_track: ASREvidenceTrack) -> ASREvidenceTrack:
        """Return a new ASREvidenceTrack with DP Layer 3 projection, leaving Layer 1 untouched."""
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
            derived_verification=DerivedVerificationEvidence.from_dict(
                source_track.derived_verification.to_dict()
            ),
            subtitle_projection=SubtitleProjectionEvidence.from_dict(self.projection.to_dict()),
            recovered_from_cache=source_track.recovered_from_cache,
        )


@dataclass(frozen=True)
class _BoundaryInfo:
    true_gap_ms: int
    effective_pause_ms: int
    absorbed_into_next: bool
    semantic_cost: float
    pause_cost: float
    alignment_cost: float
    has_terminal_punct: bool


def _join_word_texts(
    words: Sequence[RawWordEvidence], *, cjk_mode: bool = True, separators: Optional[Dict[str, str]] = None,
) -> str:
    if not words:
        return ""
    if cjk_mode:
        return "".join(w.text for w in words)
    parts: List[str] = []
    for idx, w in enumerate(words):
        if idx and separators and w.word_id in separators:
            parts.append(separators[w.word_id])
        elif idx and w.text[:1].isalnum() and (
            words[idx - 1].text[-1:].isalnum() or words[idx - 1].text.endswith((".", "!", "?", ",", ";", ":", "…", "”", ")"))
        ):
            parts.append(" ")
        parts.append(w.text)
    return "".join(parts)


def _is_cjk_language(language: str) -> bool:
    low = (language or "").strip().lower()
    if not low:
        return True
    return low in ("ja", "jp", "jpn", "japanese", "zh", "zh-cn", "zh-tw", "yue", "ko", "kor")


def _compute_absorbed_pause_ms(
    prev_w: RawWordEvidence,
    next_w: RawWordEvidence,
    next_norm: str,
    cfg: DPSegmenterConfig,
) -> Tuple[int, int, bool]:
    """Return (true_gap_ms, effective_pause_ms, absorbed_into_next)."""
    true_gap = max(0, next_w.start_ms - prev_w.end_ms)
    next_dur = max(0, next_w.end_ms - next_w.start_ms)
    absorbed = 0
    if (
        1 <= len(next_norm) <= cfg.stretched_word_max_chars
        and next_dur >= cfg.stretched_pause_min_ms
        and not _PURE_PUNCT_RE.match(next_w.text)
        and not _BOUND_RIGHT_START_RE.match(next_w.text)
    ):
        absorbed = max(0, next_dur - cfg.stretched_clamp_keep_ms)
    if absorbed > true_gap:
        return true_gap, absorbed, True
    return true_gap, true_gap, False


def _precompute_boundaries(
    words: Sequence[RawWordEvidence],
    norms: Sequence[str],
    cfg: DPSegmenterConfig,
) -> List[_BoundaryInfo]:
    """Precompute O(N) boundary costs at index k (split between words[k-1] and words[k])."""
    n = len(words)
    # Index 0 and n are dummy outer boundaries.
    dummy = _BoundaryInfo(0, 0, False, 0.0, 0.0, 0.0, False)
    infos: List[_BoundaryInfo] = [dummy] * (n + 1)

    for k in range(1, n):
        prev_w = words[k - 1]
        next_w = words[k]
        prev_text = prev_w.text
        next_text = next_w.text
        prev_norm = norms[k - 1]
        next_norm = norms[k]
        prev2_text = (words[k - 2].text + prev_text) if k >= 2 else prev_text
        prev2_norm = (norms[k - 2] + prev_norm) if k >= 2 else prev_norm
        next2_text = (next_text + words[k + 1].text) if (k + 1) < n else next_text

        true_gap, eff_pause, absorbed = _compute_absorbed_pause_ms(prev_w, next_w, next_norm, cfg)
        has_terminal = bool(_TERMINAL_PUNCT_RE.search(prev_text))
        has_comma = bool(_COMMA_PUNCT_RE.search(prev_text))

        # --- C_semantic (soft penalties & rewards) ---
        sem = 0.0
        strong_linguistic_veto = False

        if _PURE_PUNCT_RE.match(next_text) or _SMALL_KANA_OR_PROLONG_RE.match(next_text):
            sem += cfg.pen_split_punct_or_small_kana
            strong_linguistic_veto = True

        # Katakana word continuity (e.g., テ | スト, タ | ブ | レ | ット)
        if (
            _KATAKANA_END_RE.search(prev_text)
            and _KATAKANA_START_RE.match(next_text)
            and true_gap < 600
        ):
            sem += cfg.pen_split_katakana_run
            strong_linguistic_veto = True

        # ASCII word continuity
        if (
            _ASCII_END_RE.search(prev_text)
            and _ASCII_START_RE.match(next_text)
            and true_gap < 600
        ):
            sem += cfg.pen_split_ascii_run
            strong_linguistic_veto = True

        # Honorific prefix お/ご + Kanji
        if _HONORIFIC_PREFIX_END_RE.search(prev2_text) and _KANJI_START_RE.match(next_text):
            sem += cfg.pen_split_honorific_prefix
            strong_linguistic_veto = True

        # Kanji + okurigana (e.g., 浸 | る, 思 | って, 流 | し)
        if (
            _KANJI_END_RE.search(prev_text)
            and _HIRA_START_RE.match(next_text)
            and not has_terminal
            and not has_comma
            and true_gap < 600
        ):
            # Allow cutting before independent clause-opening hiragana only if it's NOT a bound tail
            if _HIRA_ONLY_RE.match(next_norm) and len(next_norm) <= 3:
                sem += cfg.pen_split_kanji_okurigana
                strong_linguistic_veto = True

        # Short Kanji-Kanji compound continuity (e.g., 全 | 脳, 失 | 礼, 脳 | 内)
        # Note: applies even when `next` is a stretched word (e.g. 失 | 礼 4680ms) unless preceded by a multi-kanji clause end.
        if (
            _KANJI_ONLY_RE.match(prev_norm)
            and _KANJI_ONLY_RE.match(next_norm)
            and len(prev_norm) <= 2
            and len(next_norm) <= 2
            and true_gap < 400
        ):
            # If prev is a single-kanji char AND prev-1 is NOT kanji (e.g. `失` at word start or `全` after `し`),
            # splitting right after it almost always chops a 2-kanji compound (`失|礼`, `全|脳`).
            prev_is_single_start = len(prev_norm) == 1 and (
                k < 2 or not _KANJI_ONLY_RE.match(norms[k - 2])
            )
            if prev_is_single_start or not absorbed:
                sem += cfg.pen_split_kanji_compound
                strong_linguistic_veto = True

        # Bound particle / auxiliary / inflection start (e.g., 僕 | は, テスト | し よう)
        if _BOUND_RIGHT_START_RE.match(next2_text) or _BOUND_RIGHT_START_RE.match(next_text):
            if true_gap < 650:
                sem += cfg.pen_split_bound_right_start
                strong_linguistic_veto = True

        # Compound verb / ren'youkei stem + kanji (e.g., 入 | り | 浸 | る -> cut between り and 浸)
        if (
            not strong_linguistic_veto
            and k >= 2
            and _KANJI_END_RE.search(words[k - 2].text)
            and _HIRA_ONLY_RE.match(prev_norm)
            and len(prev_norm) == 1
            and prev_norm not in ("て", "で", "し", "に", "を", "が", "は", "の", "も", "と")
            and _KANJI_START_RE.match(next_text)
            and eff_pause < 350
        ):
            sem += 6.5
            strong_linguistic_veto = True

        # Positive boundary rewards (only if not directly violating a strong intra-word boundary)
        clause_boundary_bonus = False
        if has_terminal:
            sem += cfg.reward_terminal_punct
            clause_boundary_bonus = True
        elif has_comma:
            sem += cfg.reward_comma_punct
            clause_boundary_bonus = True
        elif not strong_linguistic_veto:
            if _PREDICATE_END_RE.search(prev2_norm):
                sem += cfg.reward_predicate_end
                clause_boundary_bonus = True
            elif _STRONG_CONJUNCTIVE_END_RE.search(prev2_norm):
                sem += cfg.reward_strong_conjunctive_end
                clause_boundary_bonus = True
            elif _WEAK_PARTICLE_END_RE.search(prev_norm):
                sem += cfg.reward_weak_particle_end
                clause_boundary_bonus = True

        # Discourage arbitrary unpunctuated, pause-free mid-clause cuts
        if not clause_boundary_bonus and eff_pause < 250 and prev_w.raw_seg_index == next_w.raw_seg_index:
            sem += cfg.pen_split_mid_clause_no_pause

        # --- C_pause ---
        pause_cost = 0.0
        if eff_pause >= 200:
            # Smooth log curve: 400ms -> ~0.7x, 1000ms -> ~1.6x, 2000ms -> ~2.3x
            mag = math.log1p((eff_pause - 150) / 250.0)
            discount = cfg.absorbed_pause_discount if absorbed else 1.0
            # Discount absorbed pause reward if it clashes with a strong intra-word veto (e.g. 失|礼)
            if absorbed and strong_linguistic_veto:
                discount *= 0.25
            pause_cost -= cfg.pause_reward_scale * mag * discount

        if prev_w.raw_seg_index != next_w.raw_seg_index:
            pause_cost += cfg.reward_raw_segment_boundary

        # --- C_alignment ---
        align_cost = 0.0
        prev_dur = max(0, prev_w.end_ms - prev_w.start_ms)
        next_dur = max(0, next_w.end_ms - next_w.start_ms)
        if (
            prev_dur <= cfg.collapsed_word_max_ms
            and next_dur <= cfg.collapsed_word_max_ms
            and true_gap <= 50
        ):
            align_cost += cfg.pen_split_collapsed_run

        if (
            prev_w.probability is not None
            and next_w.probability is not None
            and prev_w.probability < cfg.low_conf_prob_threshold
            and next_w.probability < cfg.low_conf_prob_threshold
            and true_gap < 300
        ):
            align_cost += cfg.pen_split_low_conf_cluster

        if absorbed and not strong_linguistic_veto:
            align_cost += cfg.reward_clampable_stretched_onset

        infos[k] = _BoundaryInfo(
            true_gap_ms=true_gap,
            effective_pause_ms=eff_pause,
            absorbed_into_next=absorbed,
            semantic_cost=sem,
            pause_cost=pause_cost,
            alignment_cost=align_cost,
            has_terminal_punct=has_terminal,
        )
    return infos


def _resolve_protected_islands(
    track: ASREvidenceTrack,
    effective_words: Sequence[RawWordEvidence],
    protected_word_ranges: Optional[Sequence[Tuple[int, int]]],
    protected_segment_ids: Optional[Sequence[str]],
) -> List[ProtectedIsland]:
    """Resolve frozen/protected cues into non-overlapping valid word-index islands [L, R)."""
    n = len(effective_words)
    if n == 0:
        return []
    word_index = {w.word_id: idx for idx, w in enumerate(effective_words)}
    raw_islands: List[ProtectedIsland] = []

    for rng in protected_word_ranges or ():
        if len(rng) != 2:
            continue
        start_i, end_i = int(rng[0]), int(rng[1])
        if 0 <= start_i < end_i <= n:
            raw_islands.append(ProtectedIsland(start_idx=start_i, end_idx=end_i))

    protected_id_set = {str(sid) for sid in (protected_segment_ids or ()) if sid}
    if protected_id_set:
        for cue in track.subtitle_projection.cues:
            if cue.segment_id not in protected_id_set or not cue.source_word_ids:
                continue
            indices = [word_index[wid] for wid in cue.source_word_ids if wid in word_index]
            if not indices:
                continue
            lo, hi = min(indices), max(indices) + 1
            # Only lock contiguous ranges whose word count matches cue's mapped words
            if hi - lo == len(indices):
                raw_islands.append(
                    ProtectedIsland(
                        start_idx=lo,
                        end_idx=hi,
                        segment_id=cue.segment_id,
                        preserved_text=cue.text,
                        preserved_start_ms=cue.start_ms,
                        preserved_end_ms=cue.end_ms,
                    )
                )

    if not raw_islands:
        return []

    raw_islands.sort(key=lambda isl: (isl.start_idx, isl.end_idx))
    merged: List[ProtectedIsland] = []
    for isl in raw_islands:
        if not merged or isl.start_idx >= merged[-1].end_idx:
            merged.append(isl)
        else:
            prev = merged[-1]
            # Overlapping protected islands merge into one indivisible span
            merged[-1] = ProtectedIsland(
                start_idx=prev.start_idx,
                end_idx=max(prev.end_idx, isl.end_idx),
                segment_id=prev.segment_id if isl.end_idx <= prev.end_idx else "",
            )
    return merged


def _build_monotonic_cues(
    slices: Sequence[Tuple[int, int, bool, Optional[ProtectedIsland]]],
    words: Sequence[RawWordEvidence],
    norms: Sequence[str],
    cfg: DPSegmenterConfig,
    *,
    cjk_mode: bool,
    separators: Dict[str, str],
) -> Tuple[List[ASRDataSeg], List[SubtitleCueProjection], int]:
    """Render DP word slices into monotonic Layer 3 cues with source_word_ids lineage."""
    segments: List[ASRDataSeg] = []
    projections: List[SubtitleCueProjection] = []
    clamped_count = 0

    for cue_idx, (i, j, clamp_leading, island) in enumerate(slices, 1):
        slice_words = words[i:j]
        if island is not None and island.preserved_text is not None:
            text = island.preserved_text
        else:
            text = _join_word_texts(slice_words, cjk_mode=cjk_mode, separators=separators)

        if island is not None and island.preserved_start_ms is not None and island.preserved_end_ms is not None:
            start_ms = max(0, int(island.preserved_start_ms))
            end_ms = max(start_ms + 1, int(island.preserved_end_ms))
        else:
            start_ms = max(0, int(slice_words[0].start_ms))
            end_ms = max(start_ms, int(slice_words[-1].end_ms))
            if clamp_leading and len(norms[i]) <= cfg.stretched_word_max_chars:
                w0_dur = slice_words[0].end_ms - slice_words[0].start_ms
                if w0_dur >= cfg.stretched_pause_min_ms:
                    clamped_start = max(start_ms, slice_words[0].end_ms - cfg.stretched_clamp_keep_ms)
                    if clamped_start > start_ms and clamped_start < end_ms:
                        start_ms = clamped_start
                        clamped_count += 1
            if end_ms <= start_ms:
                end_ms = start_ms + cfg.min_cue_duration_ms

        # Hard constraint: monotonic non-overlapping timestamps
        if segments:
            prev_seg = segments[-1]
            if start_ms < prev_seg.end_time:
                if island is not None and island.preserved_start_ms is not None:
                    # Protected island keeps its boundary; trim previous editable cue back safely
                    if prev_seg.start_time < start_ms:
                        prev_seg.end_time = start_ms
                        projections[-1].end_ms = start_ms
                    else:
                        start_ms = prev_seg.end_time
                else:
                    start_ms = prev_seg.end_time
            if end_ms <= start_ms:
                end_ms = start_ms + cfg.min_cue_duration_ms

        seg_id = island.segment_id if island is not None else ""
        wids = [w.word_id for w in slice_words]
        seg = ASRDataSeg(
            text=text,
            start_time=start_ms,
            end_time=end_ms,
            segment_id=seg_id,
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            source_word_ids=wids,
        )
        proj = SubtitleCueProjection(
            cue_index=cue_idx,
            segment_id=seg_id,
            start_ms=start_ms,
            end_ms=end_ms,
            text=text,
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            alignment_status="exact_word_mapped",
            source_word_ids=wids,
        )
        segments.append(seg)
        projections.append(proj)

    return segments, projections, clamped_count


def _fallback_from_track(
    track: ASREvidenceTrack,
    effective_words: Sequence[RawWordEvidence],
    cfg: DPSegmenterConfig,
    *,
    cjk_mode: bool,
    reason: str,
    elapsed_ms: float,
) -> DPSegmentationResult:
    """Fail-safe fallback preserving every effective word and valid monotonic timing."""
    cues = track.subtitle_projection.cues
    segments: List[ASRDataSeg] = []
    projections: List[SubtitleCueProjection] = []

    # The filtered projection owns the surviving text, including repairs with no raw word IDs.
    for cue in cues:
        projections.append(SubtitleCueProjection.from_dict(cue.to_dict()))
        segments.append(ASRDataSeg(
            cue.text, cue.start_ms, cue.end_ms, segment_id=cue.segment_id,
            timing_origin=cue.timing_origin, source_word_ids=list(cue.source_word_ids),
        ))

    if not cues and effective_words:
        # Pure word-stream single-segment safe fallback by raw_seg_index
        groups: List[List[RawWordEvidence]] = []
        for w in effective_words:
            if not groups or w.raw_seg_index != groups[-1][-1].raw_seg_index:
                groups.append([w])
            else:
                groups[-1].append(w)
        for idx, grp in enumerate(groups, 1):
            start_ms = max(0, grp[0].start_ms)
            end_ms = max(start_ms + 1, grp[-1].end_ms)
            if segments and start_ms < segments[-1].end_time:
                start_ms = segments[-1].end_time
                if end_ms <= start_ms:
                    end_ms = start_ms + cfg.min_cue_duration_ms
            text = _join_word_texts(grp, cjk_mode=cjk_mode)
            wids = [w.word_id for w in grp]
            segments.append(
                ASRDataSeg(
                    text=text,
                    start_time=start_ms,
                    end_time=end_ms,
                    timing_origin=TIMING_ORIGIN_REAL_WORD,
                    source_word_ids=wids,
                )
            )
            projections.append(
                SubtitleCueProjection(
                    cue_index=idx,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    timing_origin=TIMING_ORIGIN_REAL_WORD,
                    alignment_status="exact_word_mapped",
                    source_word_ids=wids,
                )
            )

    return DPSegmentationResult(
        segments=segments,
        projection=SubtitleProjectionEvidence(
            projection_version=f"{cfg.version}-fallback",
            fallback_reason=reason,
            timing_adjusted_by="",
            cues=projections,
        ),
        total_cost=0.0,
        used_fallback=True,
        fallback_reason=reason,
        effective_word_count=len(effective_words),
        elapsed_ms=round(elapsed_ms, 3),
        config=cfg.to_dict(),
    )


def segment_evidence_dp(
    track: ASREvidenceTrack,
    *,
    config: DPSegmenterConfig = DPSegmenterConfig(),
    protected_word_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    protected_segment_ids: Optional[Sequence[str]] = None,
) -> DPSegmentationResult:
    """Run Global DP segmentation over a reliable ASREvidenceTrack.

    Strictly enforces real word timestamps, text preservation, protected island
    boundaries, and monotonic legal timestamps. Never mutates `track`.
    """
    t0 = time.perf_counter()

    # Constraint #3: hard guard against estimated/unknown/tampered word timestamps
    track.require_reliable_word_timing("dp_segmenter")
    words = track.effective_words()
    word_by_id = {w.word_id: w for w in words}
    cues = track.subtitle_projection.cues
    cjk_mode = _is_cjk_language(track.detected_language or track.language)
    protected = set(protected_segment_ids or ())
    separators = {}
    if cues:
        mapped_ids = [wid for cue in cues for wid in cue.source_word_ids]
        complete = mapped_ids == [w.word_id for w in words]
        for cue in cues:
            if not complete or not cue.source_word_ids:
                complete = False
                break
            if cue.segment_id in protected:
                continue
            # Match the entire retained text, including punctuation. Save the original
            # spaces inside each cue so punctuation and contractions survive new cuts.
            remaining = cue.text.strip()
            for idx, wid in enumerate(cue.source_word_ids):
                token = word_by_id[wid].text.strip()
                stripped = remaining.lstrip()
                if not stripped.startswith(token):
                    complete = False
                    break
                if idx and not cjk_mode:
                    separators[wid] = remaining[:len(remaining) - len(stripped)]
                remaining = stripped[len(token):]
            if not complete or remaining.strip():
                complete = False
                break
        if not complete:
            return _fallback_from_track(
                track, words, config, cjk_mode=cjk_mode, reason="filtered_cue_mapping_mismatch",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    n = len(words)
    if n == 0:
        return DPSegmentationResult(
            segments=[],
            projection=SubtitleProjectionEvidence(projection_version=config.version, cues=[]),
            total_cost=0.0,
            used_fallback=False,
            effective_word_count=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            config=config.to_dict(),
        )

    norms = [normalize_asr_text(w.text) for w in words]
    norm_lens = [len(s) for s in norms]
    prefix_chars = [0] * (n + 1)
    for idx in range(n):
        prefix_chars[idx + 1] = prefix_chars[idx] + norm_lens[idx]

    boundaries = _precompute_boundaries(words, norms, config)

    # Prefix sums for O(1) internal gap, internal terminal-punct, and internal stretched-word costs
    prefix_internal_gap = [0.0] * (n + 1)
    prefix_internal_term = [0.0] * (n + 1)
    prefix_internal_stretched = [0.0] * (n + 1)

    for k in range(1, n):
        b = boundaries[k]
        ig = 0.0
        if b.true_gap_ms >= config.internal_true_gap_threshold_ms:
            ig = config.w_internal_true_gap * math.log1p(
                (b.true_gap_ms - config.internal_true_gap_threshold_ms + 250) / 500.0
            )
        prefix_internal_gap[k + 1] = prefix_internal_gap[k] + ig

        it = 0.0
        if b.has_terminal_punct and (
            b.effective_pause_ms >= 350 or words[k - 1].raw_seg_index != words[k].raw_seg_index
        ):
            it = config.w_internal_terminal_punct
        elif b.has_terminal_punct:
            it = config.w_internal_terminal_punct * 0.45
        prefix_internal_term[k + 1] = prefix_internal_term[k] + it

        # Discourage hiding a long stretched clause-opening word deep inside a cue
        st = 0.0
        w_dur = max(0, words[k].end_ms - words[k].start_ms)
        if (
            b.absorbed_into_next
            and w_dur >= config.internal_stretched_threshold_ms
            and b.semantic_cost <= 0.0
        ):
            st = config.w_internal_stretched_word * (w_dur / float(config.internal_stretched_threshold_ms))
        prefix_internal_stretched[k + 1] = prefix_internal_stretched[k] + st

    # Resolve protected / frozen islands (hard boundary constraints)
    islands = _resolve_protected_islands(track, words, protected_word_ranges, protected_segment_ids)
    island_by_end: Dict[int, ProtectedIsland] = {isl.end_idx: isl for isl in islands}
    forbidden_boundary = [False] * (n + 1)
    must_be_boundary = [False] * (n + 1)
    must_be_boundary[0] = True
    must_be_boundary[n] = True
    for isl in islands:
        must_be_boundary[isl.start_idx] = True
        must_be_boundary[isl.end_idx] = True
        for k in range(isl.start_idx + 1, isl.end_idx):
            forbidden_boundary[k] = True

    # Track the most recent mandatory boundary <= j so editable spans never cross a protected island
    last_mandatory = [0] * (n + 1)
    cur_mand = 0
    for idx in range(n + 1):
        if must_be_boundary[idx]:
            cur_mand = idx
        last_mandatory[idx] = cur_mand

    inf = float("inf")
    dp = [inf] * (n + 1)
    back = [-1] * (n + 1)
    dp[0] = 0.0

    def _span_cost_terms(i: int, j: int) -> Tuple[float, float, float, float, float, float]:
        """Return (base, dur, length, semantic, pause, align) for editable cue words[i:j]."""
        char_len = prefix_chars[j] - prefix_chars[i]

        # Compute effective speech duration for C_duration cost:
        # Discount leading silence absorbed into a stretched 1-2 char opening word (even when
        # clamp_stretched_onset=False preserves exact Layer 1 display boundaries), so Whisper's
        # backward stretch on an utterance-initial token (e.g. 僕 5.7s) does not force a cut
        # right before its bound particle (僕 | は).
        start_ms = words[i].start_ms
        end_ms = words[j - 1].end_ms
        w0_dur = words[i].end_ms - words[i].start_ms
        if len(norms[i]) <= config.stretched_word_max_chars and w0_dur >= config.stretched_pause_min_ms:
            clamped = max(start_ms, words[i].end_ms - config.stretched_clamp_keep_ms)
            if clamped < end_ms:
                start_ms = clamped
        dur_ms = max(config.min_cue_duration_ms, end_ms - start_ms)

        # Is this cue acoustically isolated (e.g. standalone "はい。" or "ピッ!")?
        left_isolated = (i == 0) or (boundaries[i].true_gap_ms >= 650) or boundaries[i].has_terminal_punct
        right_isolated = (j == n) or (boundaries[j].true_gap_ms >= 650) or boundaries[j].has_terminal_punct
        standalone = left_isolated and right_isolated

        # 1. C_duration
        c_dur = 0.0
        if dur_ms < config.ideal_min_duration_ms:
            ratio = (config.ideal_min_duration_ms - dur_ms) / float(config.ideal_min_duration_ms)
            scale = 0.25 if standalone else 1.0
            c_dur += config.w_short_duration * scale * (ratio * ratio)
        elif dur_ms > config.ideal_max_duration_ms:
            over_s = (dur_ms - config.ideal_max_duration_ms) / 1000.0
            c_dur += config.w_over_ideal_duration * over_s
            if dur_ms > config.soft_max_duration_ms:
                over_hard_s = (dur_ms - config.soft_max_duration_ms) / 1000.0
                c_dur += config.w_over_soft_max_duration * (over_hard_s * over_hard_s + over_hard_s)

        cps = char_len / max(0.25, dur_ms / 1000.0)
        if cps > config.max_cps and char_len >= 6:
            c_dur += config.w_cps * (cps - config.max_cps)

        # 2. C_length
        c_len = 0.0
        if char_len < config.ideal_min_chars:
            deficit = config.ideal_min_chars - char_len
            scale = 0.2 if standalone else 1.0
            c_len += config.w_short_chars * scale * deficit
        elif char_len > config.target_max_chars:
            over_t = char_len - config.target_max_chars
            c_len += config.w_over_target_chars * over_t
            if char_len > config.soft_max_chars:
                over_s = char_len - config.soft_max_chars
                c_len += config.w_over_soft_max_chars * (over_s * over_s * 0.25 + over_s)

        # 3. C_semantic (end boundary j, plus internal terminal-punctuation breaks)
        b_end = boundaries[j] if j < n else None
        c_sem = b_end.semantic_cost if b_end is not None else 0.0
        if j - i >= 2:
            c_sem += prefix_internal_term[j] - prefix_internal_term[i + 1]

        # 4. C_pause (end boundary j, plus internal large silence gaps)
        c_pause = b_end.pause_cost if b_end is not None else 0.0
        if j - i >= 2:
            c_pause += prefix_internal_gap[j] - prefix_internal_gap[i + 1]

        # 5. C_alignment (end boundary j, plus hidden stretched internal clause-openers)
        c_align = b_end.alignment_cost if b_end is not None else 0.0
        if j - i >= 2:
            c_align += prefix_internal_stretched[j] - prefix_internal_stretched[i + 1]

        return config.cue_base_cost, c_dur, c_len, c_sem, c_pause, c_align

    # Dynamic programming forward pass
    for j in range(1, n + 1):
        if forbidden_boundary[j]:
            continue

        # Hard constraint: if j closes a protected island, the ONLY legal predecessor is island.start_idx
        if j in island_by_end:
            isl = island_by_end[j]
            if dp[isl.start_idx] < inf:
                dp[j] = dp[isl.start_idx]
                back[j] = isl.start_idx
            continue

        # Lower bound i cannot cross any mandatory boundary strictly before j
        min_i_mand = last_mandatory[j - 1]
        min_i = max(min_i_mand, j - config.max_window_words)

        best_cost = inf
        best_i = -1
        for i in range(j - 1, min_i - 1, -1):
            if dp[i] >= inf:
                continue
            # Respect max span ms unless this is the immediate single-word step (j - 1)
            if i < j - 1 and (words[j - 1].end_ms - words[i].start_ms) > config.max_window_span_ms:
                break
            terms = _span_cost_terms(i, j)
            cand = dp[i] + sum(terms)
            if cand < best_cost:
                best_cost = cand
                best_i = i

        if best_i >= 0:
            dp[j] = best_cost
            back[j] = best_i

    if back[n] < 0 or not math.isfinite(dp[n]):
        return _fallback_from_track(
            track,
            words,
            config,
            cjk_mode=cjk_mode,
            reason="dp_no_feasible_path",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Backtrack optimal partition
    raw_spans: List[Tuple[int, int]] = []
    cur = n
    while cur > 0:
        prev = back[cur]
        if prev < 0 or prev >= cur:
            return _fallback_from_track(
                track,
                words,
                config,
                cjk_mode=cjk_mode,
                reason="dp_backtrack_corrupted",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        raw_spans.append((prev, cur))
        cur = prev
    raw_spans.reverse()

    # Collect breakdown and render Layer 3 cues
    totals = {"base": 0.0, "duration": 0.0, "length": 0.0, "semantic": 0.0, "pause": 0.0, "alignment": 0.0}
    render_slices: List[Tuple[int, int, bool, Optional[ProtectedIsland]]] = []
    for i, j in raw_spans:
        isl = island_by_end.get(j)
        if isl is not None and isl.start_idx == i:
            render_slices.append((i, j, False, isl))
        else:
            clamp = config.clamp_stretched_onset and i > 0 and boundaries[i].absorbed_into_next
            render_slices.append((i, j, clamp, None))
            b_c, d_c, l_c, s_c, p_c, a_c = _span_cost_terms(i, j)
            totals["base"] += b_c
            totals["duration"] += d_c
            totals["length"] += l_c
            totals["semantic"] += s_c
            totals["pause"] += p_c
            totals["alignment"] += a_c

    segments, projections, clamped_count = _build_monotonic_cues(
        render_slices, words, norms, config, cjk_mode=cjk_mode, separators=separators
    )

    # Hard Constraint Verification:
    # 1. Exact source_word_ids partition
    emitted_wids = [wid for p in projections for wid in p.source_word_ids]
    expected_wids = [w.word_id for w in words]
    if emitted_wids != expected_wids:
        return _fallback_from_track(
            track,
            words,
            config,
            cjk_mode=cjk_mode,
            reason="hard_constraint_word_partition_mismatch",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 2. Exact character preservation (on editable regions and full stream when no custom protected text overrides)
    has_custom_protected_text = any(
        isl.preserved_text is not None for isl in islands
    )
    if not has_custom_protected_text:
        expected_text = _join_word_texts(words, cjk_mode=cjk_mode, separators=separators)
        emitted_text = "".join(seg.text for seg in segments)
        if normalize_asr_text(emitted_text) != normalize_asr_text(expected_text):
            return _fallback_from_track(
                track,
                words,
                config,
                cjk_mode=cjk_mode,
                reason="hard_constraint_text_preservation_failed",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # 3. Monotonic timeline legality
    for idx, seg in enumerate(segments):
        if seg.start_time < 0 or seg.end_time <= seg.start_time:
            return _fallback_from_track(
                track,
                words,
                config,
                cjk_mode=cjk_mode,
                reason="hard_constraint_invalid_timestamp",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if idx > 0 and seg.start_time < segments[idx - 1].end_time:
            return _fallback_from_track(
                track,
                words,
                config,
                cjk_mode=cjk_mode,
                reason="hard_constraint_overlap_detected",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return DPSegmentationResult(
        segments=segments,
        projection=SubtitleProjectionEvidence(
            projection_version=config.version,
            timing_adjusted_by="dp_onset_clamp" if clamped_count > 0 else "",
            cues=projections,
        ),
        total_cost=round(dp[n], 4),
        used_fallback=False,
        effective_word_count=n,
        protected_island_count=len(islands),
        clamped_onset_count=clamped_count,
        elapsed_ms=elapsed_ms,
        config=config.to_dict(),
        cost_breakdown={k: round(v, 4) for k, v in totals.items()},
    )
