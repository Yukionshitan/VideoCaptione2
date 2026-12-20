"""Build review queues from live subtitle rows, cached evidence and gap scans."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
import hashlib
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.asr_verifier import (
    ASRVerifierReport,
    _COMMON_BACKCHANNEL_NORMS,
    _MIXED_LATIN_GIBBERISH_RE,
    _STRICT_FOREIGN_SCRIPT_RE,
)
from app.core.bk_asr.hallucination_audit import VerificationRegion, shares_verification_span
from app.core.bk_asr.hallucination_phrases import has_garbled_unicode, looks_looping, normalize
from app.core.bk_asr.gap_verifier import (
    SHORT_BACKCHANNEL_READINGS,
    TIER_AGREED,
    TIER_DISPUTED,
    WHISPER_OUTRO_RE,
    infer_tier,
)
from app.core.subtitle_processor.errors import stage_display_name
from app.core.subtitle_processor.subtitle_cleaner import is_nonverbal
from app.core.subtitle_processor.review_policy import (
    CATEGORY_ALIGNMENT, CATEGORY_MISSING, CATEGORY_RECOGNITION, CATEGORY_TRANSLATION,
    PRIORITY_HIGH, PRIORITY_LOW, PRIORITY_MEDIUM, PRIORITY_ORDER,
    ReviewQueueItem, effective_char_count, humanize_reason_codes, humanize_verifier_evidence,
    _same_subtitle_text,
    review_sort_key, OVERLONG_ALIGNMENT_MS,
)
from app.core.subtitle_processor.translation_alignment import is_failed_translation

# Overlong single cues (>= 7s) are noticeable even without understanding Japanese.
LONG_REVIEW_GAP_MS = 30_000
_EVIDENCE_TOLERANCE_MS = 300
OVERLONG_DISPLAY_MS = 10_000
EXTREME_OVERLONG_DISPLAY_MS = 20_000
# Heuristic acoustic-vs-text mismatch bounds (zero-cost cues where a listener hears an instant mismatch)
SHORT_CUE_MAX_MS = 1100
SHORT_CUE_MIN_CHARS = 18
LONG_CUE_MIN_MS = 6500
LONG_CUE_MAX_CHARS = 3
_INLINE_REPEAT_RE = re.compile(r"([^\s、。,.!?！？]{2,20})(?:[\s、。,.!?！？]*\1){2,}")
_JA_SCRIPT_CHECK_RE = re.compile(r"[ぁ-ゖァ-ヺ]")
_OVERLONG_GREETING_RE = re.compile(
    r"^(?:おやすみなさい|おやすみ|お疲れ様でした|お疲れ様です|ごちそうさまでした|ごちそうさま|"
    r"おはようございます|さようなら|ありがとうございました)[。！？?!…\s]*$"
)
_REPETITION_NOTE_HINT_RE = re.compile(r"连续重复|单句内出现连续重复|符号/长音循环")
_CONSECUTIVE_REP_ONLY_RE = re.compile(r"^连续重复\s+\d+\s+次，疑似语音识别幻觉/循环")
_SHORT_PANTING_RE = re.compile(r"^[あぁいぃうぅえぇおぉはふっんー]+$")


# Only immutable text checks are shared between refreshes. Timing, dismissals,
# confidence, translation, and row ownership are always evaluated on the live data.
@lru_cache(maxsize=4096)
def _has_language_anomaly(text: str) -> bool:
    return bool(
        has_garbled_unicode(text)
        or _STRICT_FOREIGN_SCRIPT_RE.search(text)
        or (_JA_SCRIPT_CHECK_RE.search(text) and _MIXED_LATIN_GIBBERISH_RE.search(text))
        or re.fullmatch(r"\d+[a-z]{2,}", text)
    )


@lru_cache(maxsize=4096)
def _has_inline_loop(text: str) -> bool:
    return bool(_INLINE_REPEAT_RE.search(text)) or looks_looping(text)


def _is_low_value_backchannel_repetition(orig: str, note: str, corr: str, dur_ms: int) -> bool:
    """True when a short (<5s) backchannel/panting cue is flagged solely for consecutive repetition."""
    if corr or dur_ms >= 5000:
        return False
    note_lines = [line.strip() for line in (note or "").splitlines() if line.strip()]
    if not note_lines or not all(_CONSECUTIVE_REP_ONLY_RE.search(line) for line in note_lines):
        return False
    norm = normalize(orig or "")
    if not norm or len(norm) > 4:
        return False
    return (
        norm in SHORT_BACKCHANNEL_READINGS
        or norm in _COMMON_BACKCHANNEL_NORMS
        or is_nonverbal(orig)
        or bool(_SHORT_PANTING_RE.fullmatch(norm))
    )
_AXIS_LABELS = {
    "acoustic": "声学",
    "timing": "时序",
    "semantic": "文本",
    "repetition": "重复",
}


def _review_dismissal_key(item: ReviewQueueItem, row: dict, error_revision: str, audio_hash: str) -> str:
    evidence = [item.start_ms, item.end_ms, row.get("start_time"), row.get("end_time"), item.official_text]
    if item.source == "translation":
        evidence.extend([item.translated_text, row.get("translation_note") or "", row.get("corrected_text") or ""])
        if item.item_id.startswith("tr-fail:"):
            error = {key: value for key, value in item.raw_ref.items() if key != "row_key"}
            evidence.extend([error_revision, error])
    elif item.source == "verification_region":
        region = item.raw_ref
        # Row numbers can change after editing unrelated earlier subtitles.
        evidence = [region.run_id, region.start_ms, region.end_ms, region.original, region.reason, region.issue,
                    region.retry, region.engine, region.verification, [m[1:] for m in item.region_members]]
    elif item.source == "verifier":
        ev = item.raw_ref
        evidence.extend([
            audio_hash, ev.asr_run_id, ev.primary_text, ev.secondary_text, ev.suspect_type,
            ev.error_category, ev.audio_source, ev.decision, sorted(ev.reason_codes),
        ])
    elif item.source == "gap":
        evidence.extend([
            item.candidate_a_text, item.candidate_b_text, getattr(item.raw_ref, "audio_hash", ""),
            getattr(item.raw_ref, "audio_track", ""), getattr(item.raw_ref, "tier", ""),
        ])
    encoded = json.dumps(evidence, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return f"{item.item_id}@{hashlib.sha256(encoded).hexdigest()}"


def _review_timing_signals(model_data, evidence):
    """Locate long gaps and one corroborating stretched word per overlong display cue."""
    if not evidence:
        return {}, {}
    timeline = sorted(
        (int(row["start_time"]), int(row["end_time"]), int(key) - 1)
        for key, row in model_data.items()
        if key.isdigit() and row.get("review_status") != "ignored"
        and row.get("start_time") is not None and row.get("end_time") is not None
    )
    starts = [start for start, _, _ in timeline]
    previous_ends = []
    covered_until = None
    gaps = {}
    for start, end, row_idx in timeline:
        previous_ends.append(covered_until)
        if covered_until is not None and start - covered_until >= LONG_REVIEW_GAP_MS:
            gaps[row_idx] = start - covered_until
        covered_until = end if covered_until is None else max(covered_until, end)

    longest_by_row = {}
    for index, ev in enumerate(evidence):
        if (ev.error_category != CATEGORY_ALIGNMENT or ev.secondary_text
                or not {"stretched_short_word", "overlong_word_duration"}.intersection(ev.reason_codes)
                or ev.decision in ("shadow_noise_suppressed", "shadow_confirmed_ok")):
            continue
        pos = bisect_right(starts, ev.start_ms) - 1
        if pos < 0:
            continue
        start, end, row_idx = timeline[pos]
        # Require unique containment. An unbound word on a shared boundary must
        # not turn a neighbouring subtitle into an actionable editing target.
        if (end - start < OVERLONG_DISPLAY_MS or not ev.start_ms < ev.end_ms <= end
                or (previous_ends[pos] is not None and previous_ends[pos] > ev.start_ms)
                or (pos + 1 < len(starts) and starts[pos + 1] < ev.end_ms)):
            continue
        row = model_data[str(row_idx + 1)]
        if ev.segment_id and row.get("segment_id") != ev.segment_id:
            continue
        if not _matches_evidence_row(ev, row, bound=bool(ev.segment_id)):
            continue
        word = normalize(ev.primary_text or "")
        if not word or word not in normalize(row.get("original_subtitle") or ""):
            continue
        duration = ev.end_ms - ev.start_ms
        if row_idx not in longest_by_row or duration > longest_by_row[row_idx][0]:
            longest_by_row[row_idx] = duration, index
    return gaps, {index: row_idx for row_idx, (_, index) in longest_by_row.items()}


def _repetition_regions(model_data, collapsed, stretched, run_id):
    """Require independent timing anomalies on multiple rows, never a text match alone."""
    if len(collapsed) < 2 and len(stretched) < 2:
        return

    def make_region(group):
        if len(group) < 4:
            return
        members = tuple(row for row, _ in group)
        indices = {row[0] for row in members}
        start, end = members[0][2], max(row[3] for row in members)
        prefix = group[0][1][:3]
        counts = Counter(text for _, text in group)
        repeated, count = counts.most_common(1)[0]
        if len(counts) >= 3 and len(indices & collapsed) >= 2:
            hits = len(indices & collapsed)
            label, reading = "句首重复", prefix
            reason, issue = "repeated_prefix_with_timing_collapse", "collapsed_word_timing"
            why = f"多种不同句子都以「{prefix}」开头，其中 {hits} 行的词时间戳挤在一起。"
        elif (count >= 4 and len(indices & stretched) >= 2 and end - start >= 12000
              and repeated not in _COMMON_BACKCHANNEL_NORMS):
            # Include a variant only when the whole run shares the same translation.
            if count != len(group):
                translations = {normalize(model_data[str(i + 1)].get("translated_subtitle") or "") for i in indices}
                if len(translations) != 1 or len(next(iter(translations))) < 2:
                    return
            label, reading = "疑似复读", repeated
            reason, issue = "repetition_with_stretched_words", "stretched_short_word"
            why = f"「{repeated}」反复出现 {count} 次，其中 {len(indices & stretched)} 行存在词时长异常。"
        else:
            return
        region = VerificationRegion(
            start_ms=start, end_ms=end, original=reading, retry=None, verification="", engine="",
            reason=reason, issue=issue,
            shared=(), run_id=run_id,
        )
        yield ReviewQueueItem(
            item_id=f"verifier:prefix-{start}-{end}", source="verification_region",
            category=CATEGORY_RECOGNITION, priority=PRIORITY_HIGH,
            title=f"连续 {len(group)} 行{label} · 整段试听",
            plain_reason=why + "请连听整段，确认有无多识别的句子或错误断句。",
            start_ms=start, end_ms=end, region_members=members, raw_ref=region,
            official_text="\n".join(f"#{m[0] + 1} {m[4]}" for m in members),
            candidate_a_label=label, candidate_a_text=reading, candidate_b_label="独立复听",
            meta_badges=["跨行重复", "词时间戳异常"],
        )

    timeline = sorted(
        (int(row["start_time"]), int(row["end_time"]), int(key) - 1, row)
        for key, row in model_data.items() if key.isdigit() and row.get("review_status") != "ignored"
        and row.get("start_time") is not None and row.get("end_time") is not None
    )
    group = []
    for start, end, idx, row in timeline:
        original = (row.get("original_subtitle") or "").strip()
        text = normalize(original)
        # Repeated short words can be separated by long pauses. Keep ordinary
        # prefix matching tighter so a change of scene breaks a run.
        gap_limit = 12000 if group and text == group[-1][1] else 8000
        if group and (text[:3] != group[-1][1][:3] or start - group[-1][0][3] > gap_limit):
            yield from make_region(group)
            group = []
        if len(text) >= 3:
            group.append(((idx, row.get("segment_id") or "", start, end, original), text))
    yield from make_region(group)


class _RowTimeIndex:
    """Narrow a time query to possible matches, including nested and unsorted cues."""

    def __init__(self, data):
        self.rows = [(key, row) for key, row in data.items() if key.isdigit()
                     and row.get("start_time") is not None and row.get("end_time") is not None]
        self.order = sorted(range(len(self.rows)), key=lambda i: int(self.rows[i][1]["start_time"]))
        self.starts = [int(self.rows[i][1]["start_time"]) for i in self.order]
        self.max_ends = list(accumulate((int(self.rows[i][1]["end_time"]) for i in self.order), max))

    def candidates(self, start, end):
        # A long earlier cue may end after a later one. Prefix maxima keep it in range.
        left = bisect_left(self.max_ends, start)
        right = bisect_right(self.starts, end)
        for pos in sorted(self.order[left:right]):  # Preserve table order in region fingerprints.
            if int(self.rows[pos][1]["end_time"]) >= start:
                yield self.rows[pos]


def verification_region_items(regions, model_data, dismissed_ids, *, index=None, matched_rows=None):
    if not regions or not model_data:
        return
    index = index or _RowTimeIndex(model_data)
    for region in regions:
        members = tuple(
            (int(key) - 1, row.get("segment_id") or "", int(row["start_time"]), int(row["end_time"]),
             (row.get("original_subtitle") or "").strip())
            for key, row in index.candidates(region.start_ms, region.end_ms)
            if row.get("review_status") != "ignored"
            and shares_verification_span(int(row["start_time"]), int(row["end_time"]), region.start_ms, region.end_ms)
        )
        if matched_rows is not None:
            # Fusion uses the acoustic evidence even if the region card itself is suppressed.
            matched_rows.update(m[0] for m in members)
        reason = ("请连听整段，再逐行核对下列字幕。" if members else
                  "当前没有对应的有效字幕行，可试听原声并标记已核查。")
        if region.shared:
            reason = "两份识别读数有相同字句：" + "、".join(region.shared) + "。 " + reason
        if region.reason == "weak_repeated_short":
            if len(members) < 3 or any(normalize(m[4]) != normalize(region.original.split(" / ")[0]) for m in members):
                continue
            reason += " 短句连续重复，词置信度与声学信号偏弱，且独立复听为空或与原文不符。"
        elif region.reason == "cue_mapping_mismatch":
            reason += " 本段复读与字幕边界未能对齐。"
        elif region.issue == "looping_reading":
            reason += " 核验读数出现循环，无法确认原文。"
        elif region.reason == "repetition_retry_not_corroborated":
            reason += " 两份读数未能确认整段复读的替换文本。"
        elif region.reason == "anomalous_with_word_support_kept_for_review":
            reason += " 该句词置信度较高，已保守保留未自动删除，请试听确认。"
        elif region.reason == "qwen_retry_diverged":
            reason += " 独立重听读数与初识明显不一致，建议优先试听确认是否为幻觉或错听。"
        engine = {"qwen": "Qwen", "whisper": "Whisper"}.get(region.engine, region.engine)
        item = ReviewQueueItem(
            item_id=f"verifier:region-{region.start_ms}-{region.end_ms}", source="verification_region",
            category=CATEGORY_RECOGNITION, priority=PRIORITY_HIGH,
            title=f"核验未决 · 整段试听（{len(members)} 行）", plain_reason=reason,
            start_ms=region.start_ms, end_ms=region.end_ms, region_members=members, raw_ref=region,
            official_text="\n".join(f"#{m[0] + 1} {m[4]}" for m in members),
            candidate_a_label=("Whisper 初识" if region.retry is None else
                               "Whisper 局部重听" if region.retry else "Whisper 局部重听（空读数）"),
            candidate_a_text=region.original if region.retry is None else region.retry,
            candidate_b_label=f"{engine} 核验".strip(), candidate_b_text=region.verification,
        )
        item.dismissal_key = _review_dismissal_key(item, {}, "", "")
        item.is_dismissed = item.dismissal_key in dismissed_ids or item.item_id in dismissed_ids
        yield item


def _fuse_row_review_items(
    items: List[ReviewQueueItem],
    model_data: Dict[str, dict],
    region_rows: set[int],
) -> List[ReviewQueueItem]:
    """Apply 4-axis orthogonal signal fusion and per-row ASR deduplication.

    Axes:
      1. acoustic: cross-model divergence / low logprob / high no_speech / non-backchannel weak_speech
      2. timing: stretched short word on overlong row / collapsed word timing / unreadable flash / sparse cue
      3. semantic: foreign-script leak / known hallucination phrase / substantive correction
      4. repetition: single-kana loop / phrase repetition / consecutive repetition

    Preserves all `CATEGORY_TRANSLATION` items (for the translation tab) while collapsing
    correlated same-row ASR alerts into one primary card and escalating only on true cross-axis
    corroboration (never on same-axis echoes like weak_speech + low_confidence_word_cluster or
    projection_boundary_drift).
    """
    rowless: List[ReviewQueueItem] = []
    by_row: Dict[int, List[ReviewQueueItem]] = {}
    for item in items:
        if item.row_index < 0:
            rowless.append(item)
        else:
            by_row.setdefault(item.row_index, []).append(item)

    fused: List[ReviewQueueItem] = list(rowless)
    for row_idx, row_items in by_row.items():
        tr_items = [it for it in row_items if it.category == CATEGORY_TRANSLATION]
        asr_items = [it for it in row_items if it.category != CATEGORY_TRANSLATION]
        if not asr_items:
            fused.extend(tr_items)
            continue

        row = (model_data or {}).get(str(row_idx + 1), {})
        orig = (row.get("original_subtitle") or "").strip()
        orig_norm = normalize(orig)
        row_start = int(row.get("start_time", asr_items[0].start_ms))
        row_end = int(row.get("end_time", asr_items[0].end_ms))
        dur_ms = max(0, row_end - row_start)
        note_text = (row.get("translation_note") or "").strip()
        is_backchannel = (
            orig_norm in _COMMON_BACKCHANNEL_NORMS
            or (0 < len(orig_norm) <= 2 and dur_ms < 3000)
        )

        axes = {"acoustic": 0, "timing": 0, "semantic": 0, "repetition": 0}
        if row_idx in region_rows:
            axes["acoustic"] = 3

        for it in row_items:
            ev = it.raw_ref if it.source == "verifier" else None
            codes = set(getattr(ev, "reason_codes", ()) or ())
            suspect = str(getattr(ev, "suspect_type", "") or "")
            has_divergent_secondary = bool(
                ev is not None
                and ev.secondary_text
                and not _same_subtitle_text(ev.primary_text or orig, ev.secondary_text)
            )
            if has_divergent_secondary or (
                codes & {"high_no_speech_prob", "very_low_avg_logprob", "low_avg_logprob", "near_silent_vocal_track"}
            ) or (it.priority == PRIORITY_HIGH and "长空档后的字幕识别置信度偏低" in it.title):
                axes["acoustic"] = max(axes["acoustic"], 3)
            elif suspect == "weak_speech" or (
                codes & {"weak_speech", "low_word_prob", "low_mean_word_probability", "low_confidence_word_cluster"}
            ):
                if getattr(ev, "decision", "") == "shadow_confirmed_ok":
                    axes["acoustic"] = max(axes["acoustic"], 1)
                elif is_backchannel and not has_divergent_secondary:
                    axes["acoustic"] = max(axes["acoustic"], 1)
                else:
                    axes["acoustic"] = max(axes["acoustic"], 2)

            if (
                (it.item_id.startswith(("heur-dense:", "heur-sparse:")) and it.priority == PRIORITY_HIGH)
                or ("stretched_short_word" in codes and dur_ms >= OVERLONG_DISPLAY_MS)
                or ("collapsed_word_timing" in codes)
                or ("intra_cue_word_gap" in codes)
            ):
                axes["timing"] = max(axes["timing"], 3)
            elif (
                "overlong_word_duration" in codes
                or (it.category == CATEGORY_ALIGNMENT and dur_ms >= OVERLONG_ALIGNMENT_MS and "projection_boundary_drift" not in codes)
                or it.item_id.startswith(("heur-dense:", "heur-sparse:"))
            ):
                axes["timing"] = max(axes["timing"], 2)
            elif "stretched_short_word" in codes:
                axes["timing"] = max(axes["timing"], 1)

            if (
                suspect == "language"
                or bool(codes & {"non_target_language", "unexpected_non_japanese_script"})
                or it.item_id.startswith("heur-lang:")
                or suspect == "hallucination"
                or "known_hallucination_phrase" in codes
                or (it.item_id.startswith("heur-halluc:") and (
                    bool(WHISPER_OUTRO_RE.search(orig)) or bool(_OVERLONG_GREETING_RE.match(orig))
                ))
            ):
                axes["semantic"] = max(axes["semantic"], 3)
            elif (
                (it.item_id.startswith("tr-note:") and it.translated_text and not _REPETITION_NOTE_HINT_RE.search(note_text))
                or (it.item_id.startswith("tr-corr:") and it.priority != PRIORITY_LOW)
            ):
                axes["semantic"] = max(axes["semantic"], 2)

            if "single_kana_loop" in codes:
                axes["repetition"] = max(axes["repetition"], 3)
            elif (
                suspect == "repetition"
                or bool(codes & {"phrase_repetition_loop", "identical_consecutive_tokens"})
                or (it.item_id.startswith("heur-halluc:") and not (
                    bool(WHISPER_OUTRO_RE.search(orig)) or bool(_OVERLONG_GREETING_RE.match(orig))
                ))
                or (it.item_id.startswith(("tr-note:", "tr-fail:")) and bool(_REPETITION_NOTE_HINT_RE.search(note_text)))
            ):
                if dur_ms >= 8000 or looks_looping(orig):
                    axes["repetition"] = max(axes["repetition"], 3)
                else:
                    axes["repetition"] = max(axes["repetition"], 2)

        active_axes = [name for name in ("acoustic", "timing", "semantic", "repetition") if axes[name] >= 2]

        # Demote isolated low-value ASR noise (routine backchannel weak_speech, natural emphatic short repeat)
        for it in asr_items:
            ev = it.raw_ref if it.source == "verifier" else None
            codes = set(getattr(ev, "reason_codes", ()) or ())
            suspect = str(getattr(ev, "suspect_type", "") or "")
            if (
                not active_axes
                and it.priority == PRIORITY_MEDIUM
                and (suspect == "weak_speech" or bool(codes & {"weak_speech", "low_word_prob", "low_mean_word_probability"}))
                and is_backchannel
                and not it.candidate_b_text
            ):
                it.priority = PRIORITY_LOW
                it.title = f"第 {row_idx + 1} 行 · 短应答轻声（低风险）"
            elif (
                active_axes == ["repetition"]
                and axes["repetition"] < 3
                and it.priority == PRIORITY_HIGH
                and (suspect == "repetition" or it.item_id.startswith("heur-halluc:"))
                and not it.candidate_b_text
                and "single_kana_loop" not in codes
                and dur_ms < 5000
                and len(orig_norm) <= 18
                and not looks_looping(orig)
                and not has_garbled_unicode(orig)
            ):
                it.priority = PRIORITY_LOW
                it.title = f"第 {row_idx + 1} 行 · 短语自然重复（低风险）"

        # Collapse multiple ASR items for the same row into one primary fused card.
        asr_items.sort(
            key=lambda it: (
                PRIORITY_ORDER.get(it.priority, 2),
                0 if it.candidate_b_text else 1,
                0 if it.category == CATEGORY_RECOGNITION else 1,
                it.item_id,
            )
        )
        primary = asr_items[0]
        if len(asr_items) > 1:
            merged_badges = list(primary.meta_badges)
            for secondary in asr_items[1:]:
                for badge in secondary.meta_badges:
                    if badge == "字幕边界与原始词时间戳略有偏移":
                        continue
                    if badge not in merged_badges:
                        merged_badges.append(badge)
                if not primary.candidate_b_text and secondary.candidate_b_text:
                    primary.candidate_a_label = secondary.candidate_a_label
                    primary.candidate_a_text = secondary.candidate_a_text
                    primary.candidate_b_label = secondary.candidate_b_label
                    primary.candidate_b_text = secondary.candidate_b_text
            primary.meta_badges = merged_badges[:4]

        if len(active_axes) >= 2:
            axis_tag = "多维确认(" + "+".join(_AXIS_LABELS[a] for a in active_axes[:3]) + ")"
            if primary.is_low_risk and primary.category == CATEGORY_ALIGNMENT:
                primary.title = f"第 {row_idx + 1} 行 · 多项证据提示需核对声音和时间轴"
                primary.plain_reason = "这行同时命中多项提示。请试听整行，并结合相邻字幕核对原文和显示时间。"
                if row_start < row_end:
                    primary.start_ms, primary.end_ms = row_start, row_end
            primary.priority = PRIORITY_HIGH
            if axis_tag not in primary.meta_badges:
                primary.meta_badges = [axis_tag, *primary.meta_badges][:4]

        fused.append(primary)
        if primary.priority in (PRIORITY_HIGH, PRIORITY_MEDIUM):
            for tr_it in tr_items:
                if "ASR交叉提示" not in tr_it.meta_badges:
                    tr_it.meta_badges = [*tr_it.meta_badges, "ASR交叉提示"][:4]
        fused.extend(tr_items)

    return fused


def _matches_evidence_row(ev, row, *, bound):
    """Resolve a point or slightly retimed cue without transferring evidence to a neighbour."""
    start, end = int(row["start_time"]), int(row["end_time"])
    if ev.end_ms < ev.start_ms or end <= start:
        return False
    if ev.end_ms < start - _EVIDENCE_TOLERANCE_MS or ev.start_ms > end + _EVIDENCE_TOLERANCE_MS:
        return False
    ids = set(getattr(ev, "source_word_ids", ()) or ())
    words = set(row.get("source_word_ids") or ())
    if ids and words and not ids.issubset(words):
        return False
    if bound and ev.start_ms < ev.end_ms and start < ev.end_ms and ev.start_ms < end:
        return True
    if ev.start_ms < start - _EVIDENCE_TOLERANCE_MS or ev.end_ms > end + _EVIDENCE_TOLERANCE_MS:
        return False
    text = normalize(ev.primary_text or "")
    current = normalize(row.get("original_subtitle") or "")
    if text and text not in current:
        return False
    if ids and words:
        return True
    if not text:
        return bound and start <= ev.start_ms <= ev.end_ms <= end
    return bound or text == current or ev.error_category == CATEGORY_ALIGNMENT


def build_review_queue(
    model_data: Dict[str, dict],
    *,
    row_errors: Optional[Dict[str, dict]] = None,
    shadow_report: Optional[ASRVerifierReport] = None,
    verification_regions: Sequence[VerificationRegion] = (),
    gap_scan_rows: Optional[Sequence[Any]] = None,
    dismissed_ids: Optional[set] = None,
    error_revision: str = "",
) -> List[ReviewQueueItem]:
    """Assemble and prioritize all review items across translation, Shadow verifier, and gap scan."""
    items: List[ReviewQueueItem] = []
    dismissed = set(dismissed_ids or ())
    errors_map = dict(row_errors or {})
    rows_by_id: Dict[str, int] = {}
    rows_by_span_text: Dict[Tuple[int, int, str], int] = {}
    ignored_segment_ids: set[str] = set()
    ignored_span_texts: set[Tuple[int, int, str]] = set()
    ignored_intervals: List[Tuple[int, int]] = []
    rep_noted_rows: set[int] = set()
    accepted_gap_ids = set()
    # An ignored row is not proof that translation has begun.
    has_translations = any(
        seg.get("review_status") != "ignored" and (seg.get("translated_subtitle") or "").strip()
        for seg in (model_data or {}).values()
    )

    # 1. Translation & editing signals from SubtitleTableModel
    for key, seg in (model_data or {}).items():
        if not key.isdigit():
            continue
        row_idx = int(key) - 1
        ignored = seg.get("review_status") == "ignored"
        start_ms = int(seg.get("start_time", 0))
        end_ms = int(seg.get("end_time", start_ms))
        orig = (seg.get("original_subtitle") or "").strip()
        sid = str(seg.get("segment_id") or "")
        if ignored:
            if sid:
                ignored_segment_ids.add(sid)
            if orig:
                ignored_span_texts.add((start_ms, end_ms, orig))
            if end_ms > start_ms:
                ignored_intervals.append((start_ms, end_ms))
        if shadow_report is not None:
            # Duplicate keys do not identify a unique row for editing.
            editable_idx = -1 if ignored else row_idx
            if sid:
                rows_by_id[sid] = -1 if sid in rows_by_id else editable_idx
            if orig:
                basis = (start_ms, end_ms, orig)
                rows_by_span_text[basis] = -1 if basis in rows_by_span_text else editable_idx
            if seg.get("source_gap_id"):
                accepted_gap_ids.add(seg["source_gap_id"])
        if ignored:
            continue
        trans = (seg.get("translated_subtitle") or "").strip()
        corr = (seg.get("corrected_text") or "").strip()
        note = (seg.get("translation_note") or "").strip()
        if note and _REPETITION_NOTE_HINT_RE.search(note):
            rep_noted_rows.add(row_idx)
        row_err = errors_map.get(key)
        # Restoring a partial project can recover the note without transient row errors.
        if not row_err and not trans and (is_failed_translation(seg) or note.startswith("已跳过翻译，请手动补翻")):
            row_err = {"stage": "translate", "reason": note}

        if row_err:
            stage_name = stage_display_name(row_err.get("stage", ""))
            reason = row_err.get("reason") or "处理异常"
            iid = f"tr-fail:{sid or key}"
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="translation",
                    category=CATEGORY_TRANSLATION,
                    priority=PRIORITY_HIGH,
                    title=f"第 {row_idx + 1} 行 · {stage_name}失败",
                    plain_reason=f"{reason}。可直接点「重新翻译此行」或双击手动修改。",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    raw_ref=row_err,
                    is_dismissed=iid in dismissed,
                    meta_badges=["处理失败"],
                )
            )
            continue

        if note:
            iid = f"tr-note:{sid or key}"
            cand_a_label = "原始 ASR 原文" if corr else ""
            cand_b_label = "AI 校正建议原文" if corr else ""
            low_value_rep = _is_low_value_backchannel_repetition(orig, note, corr, max(0, end_ms - start_ms))
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="translation",
                    category=CATEGORY_TRANSLATION,
                    priority=PRIORITY_LOW if low_value_rep else PRIORITY_HIGH,
                    title=(
                        f"第 {row_idx + 1} 行 · 短应答/语气词重复（低风险）"
                        if low_value_rep
                        else f"第 {row_idx + 1} 行 · 需复核译文"
                    ),
                    plain_reason=(
                        f"复核提示：{note}。短促应答或喘息声通常无需优先重听，如需精修可展开低优先项处理。"
                        if low_value_rep
                        else f"复核提示：{note}。对照前后中文语境读一遍，顺畅可点「标记已复核」，别扭可点「重听」或「重新翻译」。"
                    ),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    candidate_a_label=cand_a_label,
                    candidate_a_text=orig if corr else "",
                    candidate_b_label=cand_b_label,
                    candidate_b_text=corr,
                    is_dismissed=iid in dismissed,
                    meta_badges=(["语气词重复"] if low_value_rep else (["需复核"] + (["有校正原文"] if corr else []))),
                )
            )
        elif corr:
            iid = f"tr-corr:{sid or key}"
            is_minor = _same_subtitle_text(orig, corr)
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="translation",
                    category=CATEGORY_TRANSLATION,
                    priority=PRIORITY_LOW if is_minor else PRIORITY_MEDIUM,
                    title=f"第 {row_idx + 1} 行 · 有校正原文建议",
                    plain_reason=(
                        "两版原文经假名和空白规范化后相同。可结合中文语境决定是否采纳。"
                        if is_minor
                        else "AI 怀疑原文有同音听错并按校正稿翻译。可点「用中文对比两版差异」确认，或直接采纳/拒绝。"
                    ),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    candidate_a_label="原始 ASR 原文",
                    candidate_a_text=orig,
                    candidate_b_label="AI 校正建议原文",
                    candidate_b_text=corr,
                    is_dismissed=iid in dismissed,
                    meta_badges=["校正建议"],
                )
            )

        if not trans and (has_translations or seg.get("source_gap_id")):
            iid = f"tr-empty:{sid or key}"
            from_gap = bool(seg.get("source_gap_id"))
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="translation",
                    category=CATEGORY_TRANSLATION,
                    priority=PRIORITY_HIGH,
                    title=f"第 {row_idx + 1} 行 · {'补漏行待翻译' if from_gap else '待补翻'}",
                    plain_reason="这行已有原文但还没有中文译文，点击「重新翻译此行」或顶部「补翻未译行」即可补齐。",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    gap_id=str(seg.get("source_gap_id") or ""),
                    official_text=orig,
                    translated_text="",
                    is_dismissed=iid in dismissed,
                    meta_badges=["待补翻"],
                )
            )

    # 2. Scanned gap candidates (from embedded GapReviewThread)
    scanned_gap_spans: List[Tuple[int, int]] = []
    for idx, cue in enumerate(gap_scan_rows or ()):
        start_ms = int(getattr(cue, "start_time", 0))
        end_ms = int(getattr(cue, "end_time", start_ms))
        scanned_gap_spans.append((start_ms, end_ms))
        whisper = (getattr(cue, "whisper_text", "") or "").strip()
        qwen = (getattr(cue, "qwen_text", "") or "").strip()
        suggested = (getattr(cue, "text", "") or "").strip()
        reason = (getattr(cue, "review_reason", "") or "").strip()
        tier = getattr(cue, "tier", "") or infer_tier(
            suggested=suggested, whisper=whisper, qwen=qwen, reason=reason
        )
        gid = str(getattr(cue, "gap_id", "") or f"scan-{idx}-{start_ms}-{end_ms}")
        iid = f"gap:{gid}"
        dur_s = max(0.0, (end_ms - start_ms) / 1000.0)

        if tier == TIER_DISPUTED:
            priority = PRIORITY_HIGH
            title = f"疑似漏句 · 双模型分歧 ({dur_s:.1f}s)"
            plain = (
                "这段空档有人声，两个模型听出的日文不同。先试听确认是不是真有人说话，再点「用中文对比」直接看哪版贴合前后剧情。"
            )
            badges = ["漏句", "模型分歧"]
        elif tier == TIER_AGREED:
            priority = PRIORITY_HIGH
            title = f"疑似漏句 · 双模型一致 ({dur_s:.1f}s)"
            plain = (
                "两个语音模型都在这段空档听出了相符人声。点试听确认不是背景杂音，再点「用中文看大概意思」或直接「加入并自动补翻」。"
            )
            badges = ["漏句", "双模型一致"]
        else:
            priority = PRIORITY_LOW
            title = f"低可信空档 / 疑似幻觉 ({dur_s:.1f}s)"
            plain = (
                f"{reason or '语音特征较弱或疑似静音幻觉'}。除非试听后非常确定漏了重要对白，否则建议忽略（宁缺毋滥）。"
            )
            badges = ["低可信"]

        items.append(
            ReviewQueueItem(
                item_id=iid,
                source="gap",
                category=CATEGORY_MISSING,
                priority=priority,
                title=title,
                plain_reason=plain,
                start_ms=start_ms,
                end_ms=end_ms,
                row_index=-1,
                gap_id=gid,
                official_text=suggested,
                translated_text="",
                candidate_a_label="Whisper 复听" if whisper else "",
                candidate_a_text=whisper,
                candidate_b_label="Qwen3-ASR 复听" if qwen else "",
                candidate_b_text=qwen,
                raw_ref=cue,
                is_dismissed=iid in dismissed or getattr(cue, "resolution", "pending") != "pending",
                meta_badges=badges,
            )
        )

    # 3. Shadow ASRVerifier evidence (strictly read-only diagnostic records)
    time_index = None
    if shadow_report is not None:
        evidence = getattr(shadow_report, "evidence", ()) or ()
        long_gaps, stretched_rows = _review_timing_signals(model_data or {}, evidence)
        collapsed_rows, stretched_words = set(), set()
        for idx, ev in enumerate(evidence):
            row_idx = -1
            row_dict = None
            if idx in stretched_rows:
                row_idx = stretched_rows[idx]
                row_dict = model_data[str(row_idx + 1)]
            elif ev.error_category == CATEGORY_MISSING:
                if ev.gap_id in accepted_gap_ids or ev.linked_gap_id in accepted_gap_ids or any(
                    min(ev.end_ms, ge) - max(ev.start_ms, gs) >= 300
                    for gs, ge in scanned_gap_spans
                ):
                    continue
                if (
                    not ev.secondary_text
                    and "secondary_not_run" in (ev.reason_codes or ())
                    and any(
                        min(ev.end_ms, ig_e + 400) > max(ev.start_ms, ig_s - 400)
                        for ig_s, ig_e in ignored_intervals
                    )
                ):
                    continue
            elif ev.segment_id:
                row_idx = rows_by_id.get(ev.segment_id, -1)
                if row_idx >= 0:
                    row = model_data[str(row_idx + 1)]
                    if _matches_evidence_row(ev, row, bound=True):
                        row_dict = row
                    else:
                        row_idx = -1
            else:
                basis = (ev.start_ms, ev.end_ms, (ev.primary_text or "").strip())
                row_idx = rows_by_span_text.get(basis, -1)
                if row_idx >= 0 and not _matches_evidence_row(ev, model_data[str(row_idx + 1)], bound=False):
                    row_idx = -1
                if basis not in rows_by_span_text:
                    # Count ignored rows too, so adjacent identical cues remain ambiguous.
                    if time_index is None:
                        time_index = _RowTimeIndex(model_data)
                    for key, candidate in time_index.candidates(
                        ev.start_ms - _EVIDENCE_TOLERANCE_MS, ev.end_ms + _EVIDENCE_TOLERANCE_MS,
                    ):
                        if _matches_evidence_row(ev, candidate, bound=False):
                            if row_idx >= 0:
                                row_idx = -1  # Two matches already prove ambiguity.
                                break
                            row_idx = int(key) - 1
                if row_idx >= 0:
                    row_dict = model_data[str(row_idx + 1)]
                    if row_dict.get("review_status") == "ignored":
                        continue
            if (
                row_dict is not None
                and ev.error_category == CATEGORY_RECOGNITION
                and ev.primary_text
                and not _same_subtitle_text(row_dict.get("original_subtitle", ""), ev.primary_text)
            ):
                continue
            if row_idx < 0 and ev.error_category != CATEGORY_MISSING:
                if ev.segment_id and ev.segment_id in ignored_segment_ids:
                    continue
                if ev.primary_text and (int(ev.start_ms), int(ev.end_ms), ev.primary_text.strip()) in ignored_span_texts:
                    continue
                # A deleted greeting can survive both in the verifier and in the unresolved
                # region. Keep the richer region, including any independent retry readings.
                if (ev.error_category == CATEGORY_RECOGNITION and not ev.secondary_text and ev.primary_text
                        and any(r.start_ms <= ev.start_ms and ev.end_ms <= r.end_ms
                                and _same_subtitle_text(ev.primary_text, r.original)
                                for r in (verification_regions or ()))):
                    continue
            official_txt = (row_dict.get("original_subtitle") if row_dict else ev.primary_text) or ""
            if (row_dict and ev.error_category == CATEGORY_ALIGNMENT
                    and {"collapsed_word_timing", "stretched_short_word"}.intersection(ev.reason_codes)
                    and ev.decision not in ("shadow_noise_suppressed", "shadow_confirmed_ok")
                    and (not normalize(ev.primary_text or "") or normalize(ev.primary_text) in normalize(official_txt))):
                if "collapsed_word_timing" in ev.reason_codes:
                    collapsed_rows.add(row_idx)
                if "stretched_short_word" in ev.reason_codes:
                    stretched_words.add(row_idx)
            translated_txt = (row_dict.get("translated_subtitle") if row_dict else "") or ""

            priority, title, plain = humanize_verifier_evidence(ev, translated_text=translated_txt)
            if row_idx < 0 and ev.error_category == CATEGORY_ALIGNMENT and priority == PRIORITY_LOW:
                continue
            start_ms, end_ms = int(ev.start_ms), int(ev.end_ms)
            if row_dict and end_ms <= start_ms:
                start_ms, end_ms = int(row_dict["start_time"]), int(row_dict["end_time"])
            if idx in stretched_rows and "stretched_span_contains_additional_speech" not in ev.reason_codes:
                start_ms, end_ms = int(row_dict["start_time"]), int(row_dict["end_time"])
                priority, title = PRIORITY_HIGH, "字幕停留过长，短词时间戳异常"
                plain = (f"整行停留 {(end_ms - start_ms) / 1000:.1f} 秒，其中「{ev.primary_text}」"
                         f"占 {(ev.end_ms - ev.start_ms) / 1000:.1f} 秒。请试听整行，核对最后一个词的结束位置。")
            elif (row_idx in long_gaps and ev.error_category == CATEGORY_RECOGNITION
                  and priority == PRIORITY_MEDIUM
                  and {"low_mean_word_probability", "low_word_prob"}.intersection(ev.reason_codes)):
                priority, title = PRIORITY_HIGH, "长空档后的字幕识别置信度偏低"
                plain = (f"上一条字幕结束后相隔 {long_gaps[row_idx] / 1000:.1f} 秒，"
                         "这一行的词置信度也偏低。请试听原声，对照前后对白确认原文。")
            if row_idx < 0 and ev.error_category != CATEGORY_MISSING:
                plain = "可试听这个时段并对照当前字幕，确认原始识别问题是否仍存在。"
            row_prefix = f"第 {row_idx + 1} 行 · " if row_idx >= 0 else ""
            ev_id = ev.evidence_id or f"ev-{idx}-{ev.start_ms}"
            iid = f"verifier:{ev_id}"

            cand_a_label = "当前正式原文" if official_txt and ev.secondary_text else ""
            cand_b_label = "Qwen 独立复听参考" if ev.secondary_text else ""
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="verifier",
                    category=ev.error_category or CATEGORY_RECOGNITION,
                    priority=priority,
                    title=f"{row_prefix}{title}",
                    plain_reason=plain,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=str(ev.segment_id or (row_dict.get("segment_id") if row_dict else "") or ""),
                    gap_id=str(ev.gap_id or ev.linked_gap_id or ""),
                    evidence_id=ev_id,
                    official_text=official_txt,
                    translated_text=translated_txt,
                    candidate_a_label=cand_a_label,
                    candidate_a_text=official_txt if cand_a_label else "",
                    candidate_b_label=cand_b_label,
                    candidate_b_text=(ev.secondary_text or "").strip(),
                    raw_ref=ev,
                    is_dismissed=iid in dismissed,
                    meta_badges=humanize_reason_codes(ev.reason_codes[:2]),
                )
            )

    # 4. Zero-cost acoustic-vs-text mismatch & residual hallucination heuristics
    # (Catches obvious "一听就不是字幕意思" lines even without ASREvidenceTrack)
    flagged_recog_rows = {
        it.row_index
        for it in items
        if it.row_index >= 0 and it.category == CATEGORY_RECOGNITION
    }
    flagged_alignment_rows = {
        it.row_index
        for it in items
        if it.row_index >= 0
        and it.category == CATEGORY_ALIGNMENT
        and (
            it.priority != PRIORITY_LOW
            or bool(
                set(getattr(it.raw_ref, "reason_codes", ()) or ())
                & {"stretched_short_word", "intra_cue_word_gap", "collapsed_word_timing"}
            )
        )
    }
    flagged_lang_rows = {
        it.row_index
        for it in items
        if it.row_index >= 0
        and it.source == "verifier"
        and getattr(it.raw_ref, "suspect_type", "") == "language"
    }
    for key, seg in (model_data or {}).items():
        if not key.isdigit():
            continue
        row_idx = int(key) - 1
        if seg.get("review_status") == "ignored":
            continue
        orig = (seg.get("original_subtitle") or "").strip()
        if not orig:
            continue
        trans = (seg.get("translated_subtitle") or "").strip()
        start_ms = int(seg.get("start_time", 0))
        end_ms = int(seg.get("end_time", start_ms))
        dur_ms = max(0, end_ms - start_ms)
        dur_s = dur_ms / 1000.0
        n_chars = effective_char_count(orig) if dur_ms <= SHORT_CUE_MAX_MS or dur_ms >= LONG_CUE_MIN_MS else 0
        translated_chars = effective_char_count(trans) if 0 < dur_ms < 300 else 0
        unreadable_flash = (0 < dur_ms < 300 and translated_chars >= 5 and translated_chars > 20 * dur_s)
        sid = str(seg.get("segment_id") or "")

        # Hard red-line: any non-Japanese foreign script, garbled Unicode, or mixed Latin gibberish
        if row_idx not in flagged_lang_rows and _has_language_anomaly(orig):
            iid = f"heur-lang:{sid or key}"
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="heuristic",
                    category=CATEGORY_RECOGNITION,
                    priority=PRIORITY_HIGH,
                    title=f"第 {row_idx + 1} 行 · 疑似混入异语种 / 乱码字符",
                    plain_reason="原文混入韩文/希伯来文/西里尔文或异常拉丁乱码字符，极可能是识别误识。请试听或点击「重听选中行」。",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    is_dismissed=iid in dismissed,
                    meta_badges=["异语种/乱码"],
                )
            )
            flagged_recog_rows.add(row_idx)
            if not unreadable_flash:
                continue

        is_known_outro = bool(WHISPER_OUTRO_RE.search(orig)) or (
            dur_ms >= 7000 and bool(_OVERLONG_GREETING_RE.match(orig))
        )
        is_inline_loop = row_idx not in rep_noted_rows and _has_inline_loop(orig)
        if row_idx not in flagged_recog_rows and (is_known_outro or is_inline_loop):
            iid = f"heur-halluc:{sid or key}"
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="heuristic",
                    category=CATEGORY_RECOGNITION,
                    priority=PRIORITY_HIGH,
                    title=f"第 {row_idx + 1} 行 · 疑似残漏幻觉 / 复读",
                    plain_reason="命中片尾套话或连续重复循环特征。点试听确认无人说话或意思不符，可直接删行或点「不是这个意思 · 多路重听」。",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    is_dismissed=iid in dismissed,
                    meta_badges=["疑似幻觉"],
                )
            )
            flagged_recog_rows.add(row_idx)
            if not unreadable_flash:
                continue
        if (row_idx not in flagged_alignment_rows or unreadable_flash) and (
            0 < dur_ms < 300 or (0 < dur_ms <= SHORT_CUE_MAX_MS and n_chars >= SHORT_CUE_MIN_CHARS)
        ):
            iid = f"heur-dense:{sid or key}"
            flash = dur_ms < 300
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="heuristic",
                    category=CATEGORY_ALIGNMENT if flash else CATEGORY_RECOGNITION,
                    priority=PRIORITY_HIGH if unreadable_flash or n_chars >= SHORT_CUE_MIN_CHARS else PRIORITY_MEDIUM,
                    title=(f"第 {row_idx + 1} 行 · 字幕仅显示 {dur_ms} 毫秒" if flash else
                           f"第 {row_idx + 1} 行 · 时长极短字数过多 ({dur_s:.1f}s/{n_chars}字)"),
                    plain_reason=(f"译文 {translated_chars} 字仅显示 {dur_ms} 毫秒，请结合相邻对白核对时间。" if unreadable_flash else
                                  "请预览字幕是否一闪而过，并结合相邻对白核对起止时间。" if flash else
                                  f"仅 {dur_s:.1f} 秒却出现 {n_chars} 个字，请试听核对文字和时间轴。"),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    is_dismissed=iid in dismissed,
                    meta_badges=["音文反差"],
                )
            )
        elif row_idx not in flagged_alignment_rows and (
            dur_ms >= OVERLONG_DISPLAY_MS or (dur_ms >= LONG_CUE_MIN_MS and 0 < n_chars <= LONG_CUE_MAX_CHARS)
        ):
            iid = f"heur-sparse:{sid or key}"
            sparse = 0 < n_chars <= LONG_CUE_MAX_CHARS
            extreme_overlong = dur_ms >= EXTREME_OVERLONG_DISPLAY_MS
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="heuristic",
                    category=CATEGORY_ALIGNMENT,
                    priority=PRIORITY_HIGH if (sparse or extreme_overlong) else PRIORITY_MEDIUM,
                    title=f"第 {row_idx + 1} 行 · 单条字幕持续 {dur_s:.1f} 秒（{n_chars} 字）",
                    plain_reason="请试听对白何时结束，核对是否需要缩短显示时间或拆句。",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    row_index=row_idx,
                    segment_id=sid,
                    official_text=orig,
                    translated_text=trans,
                    is_dismissed=iid in dismissed,
                    meta_badges=["音文反差"],
                )
            )

    region_rows = set()
    region_items = list(verification_region_items(
        verification_regions, model_data, dismissed, index=time_index, matched_rows=region_rows,
    ))
    items = _fuse_row_review_items(items, model_data or {}, region_rows)

    if shadow_report is not None:
        items.extend(_repetition_regions(
            model_data or {}, collapsed_rows, stretched_words, getattr(shadow_report, "asr_run_id", ""),
        ))
    audio_hash = getattr(shadow_report, "audio_hash", "")
    for item in items:
        row = (model_data or {}).get(str(item.row_index + 1), {})
        item.dismissal_key = _review_dismissal_key(item, row, error_revision, audio_hash)
        item.is_dismissed |= item.dismissal_key in dismissed

    items.extend(region_items)
    items.sort(key=review_sort_key)
    return items
