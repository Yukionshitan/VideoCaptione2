"""Non-Japanese-friendly subtitle review triage, plain-Chinese diagnostics,
and strictly read-only LLM Chinese context comparison assistant.

Safety invariants:
1. Strictly read-only: NEVER mutates official subtitles, Layer 1 raw_evidence,
   Layer 3 subtitle_projection, or project glossary/knowledge base.
2. All LLM outputs are presented purely as advisory Chinese explanations so users
   who do not speak the source language (e.g., Japanese) can judge fit against
   surrounding Chinese dialogue; final adoption always requires explicit user action.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import hashlib
import json
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from openai import OpenAI

from app.config import CACHE_PATH
from app.core.bk_asr.asr_data import normalize_basis_text
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.asr_verifier import (
    ASRVerifierReport,
    _COMMON_BACKCHANNEL_NORMS,
    _MIXED_LATIN_GIBBERISH_RE,
    _STRICT_FOREIGN_SCRIPT_RE,
    compute_kana_similarity,
)
from app.core.bk_asr.hallucination_audit import VerificationRegion, shares_verification_span
from app.core.bk_asr.hallucination_phrases import looks_looping, normalize
from app.core.bk_asr.gap_verifier import (
    TIER_AGREED,
    TIER_DISPUTED,
    WHISPER_OUTRO_RE,
    infer_tier,
)
from app.core.entities import SubtitleConfig, TranslatorServiceEnum
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.errors import stage_display_name
from app.core.subtitle_processor.rate_limit import (
    LLMRequestRunner,
    RateLimitRegistry,
    close_llm_client,
    extract_cached_prompt_tokens,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.segment_cache import normalize_provider_id
from app.core.utils.cancellation import check_cancelled
from app.core.utils.json_repair import loads as repair_json_loads
from app.core.utils.logger import setup_logger

logger = setup_logger("review_assistant")

PRIORITY_HIGH = "high"
PRIORITY_MEDIUM = "medium"
PRIORITY_LOW = "low"

PRIORITY_LABELS = {
    PRIORITY_HIGH: "高优先",
    PRIORITY_MEDIUM: "中优先",
    PRIORITY_LOW: "低风险",
}

PRIORITY_ORDER = {
    PRIORITY_HIGH: 0,
    PRIORITY_MEDIUM: 1,
    PRIORITY_LOW: 2,
}

CATEGORY_TRANSLATION = "translation_review"
CATEGORY_MISSING = "missing_speech"
CATEGORY_RECOGNITION = "recognition_error"
CATEGORY_ALIGNMENT = "alignment_anomaly"

# Overlong single cues (>= 7s) are noticeable even without understanding Japanese.
OVERLONG_ALIGNMENT_MS = 7000
LONG_REVIEW_GAP_MS = 30_000
OVERLONG_DISPLAY_MS = 10_000
_KATAKANA_TO_HIRAGANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
# Heuristic acoustic-vs-text mismatch bounds (zero-cost cues where a listener hears an instant mismatch)
SHORT_CUE_MAX_MS = 1100
SHORT_CUE_MIN_CHARS = 18
LONG_CUE_MIN_MS = 6500
LONG_CUE_MAX_CHARS = 3
_INLINE_REPEAT_RE = re.compile(r"([^\s、。,.!?！？]{2,20})(?:[\s、。,.!?！？]*\1){2,}")
_EFFECTIVE_CHAR_RE = re.compile(r"[^\s、。,.!?！？「」『』（）()・…~～\-—]")
_JA_SCRIPT_CHECK_RE = re.compile(r"[ぁ-ゖァ-ヺ]")
_OVERLONG_GREETING_RE = re.compile(
    r"^(?:おやすみなさい|おやすみ|お疲れ様でした|お疲れ様です|ごちそうさまでした|ごちそうさま|"
    r"おはようございます|さようなら|ありがとうございました)[。！？?!…\s]*$"
)
_REPETITION_NOTE_HINT_RE = re.compile(r"连续重复|单句内出现连续重复|符号/长音循环")
_UNVERIFIED_GAP_MEDIUM_MS = 2500
_AXIS_LABELS = {
    "acoustic": "声学",
    "timing": "时序",
    "semantic": "文本",
    "repetition": "重复",
}


def effective_char_count(text: str) -> int:
    return len(_EFFECTIVE_CHAR_RE.findall(text or ""))

_REASON_CODE_LABELS = {
    "gap_inter_cue": "句间空档有持续人声",
    "gap_intra_cue": "句内停顿检测到未覆盖人声",
    "qwen_speech_confirmed": "第二模型独立复听出人声",
    "single_kana_loop": "出现连续单假名复读",
    "phrase_repetition_loop": "出现短语循环复读",
    "identical_consecutive_tokens": "连续词重复异常",
    "known_hallucination_phrase": "命中常见片尾/静音幻觉套话",
    "high_no_speech_prob": "无人声概率偏高",
    "low_avg_logprob": "识别置信度偏低",
    "very_low_avg_logprob": "整句识别置信度极低",
    "near_silent_vocal_track": "人声轨几乎无声",
    "high_compression_ratio": "文本重复压缩率异常",
    "weak_speech": "该段人声音量偏轻",
    "low_word_prob": "逐词识别置信度偏低",
    "low_mean_word_probability": "平均词置信度偏低",
    "non_target_language": "混入非目标语种字符",
    "unexpected_non_japanese_script": "混入异语种或乱码字符",
    "stretched_short_word": "短词时间被异常拉长",
    "overlong_word_duration": "单词时长跨度异常偏长",
    "collapsed_word_timing": "词级时间戳疑似挤压坍塌",
    "low_confidence_word_cluster": "连续低置信词簇",
    "projection_boundary_drift": "字幕边界与原始词时间戳略有偏移",
    "secondary_not_run": "尚未运行第二模型复听",
    "dedup_covered_by_gap_review": "已与漏句复查重合",
    "gap_review_accepted": "已在漏句复查采纳",
    "acoustic_gate_suppressed": "声学能量偏弱，疑似背景噪/非人声",
    "mdx_vocal_suppressed": "人声分离后能量极弱，疑似纯背景音",
}


def humanize_reason_codes(reason_codes: Sequence[str]) -> List[str]:
    """Convert internal verifier reason codes to concise plain-Chinese descriptions."""
    out: List[str] = []
    seen = set()
    for code in reason_codes or ():
        text = _REASON_CODE_LABELS.get(str(code), str(code))
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _same_subtitle_text(a: str, b: str) -> bool:
    original = normalize_basis_text(a).translate(_KATAKANA_TO_HIRAGANA)
    return bool(original) and original == normalize_basis_text(b).translate(_KATAKANA_TO_HIRAGANA)


def humanize_verifier_evidence(
    ev: ASRVerificationEvidence,
    *,
    translated_text: str = "",
) -> Tuple[str, str, str]:
    """Return `(priority, short_title, plain_chinese_advice)` for one Shadow verifier evidence item."""
    dur_ms = max(0, int(ev.end_ms) - int(ev.start_ms))
    dur_s = dur_ms / 1000.0
    cat = ev.error_category
    suspect = ev.suspect_type
    decision = ev.decision
    codes = set(ev.reason_codes or ())

    if decision == "shadow_noise_suppressed":
        return (
            PRIORITY_LOW,
            "疑似背景噪声（已抑制）",
            "系统判断这段更可能是环境噪声或纯音乐而非人声；如无明显漏听可直接忽略。",
        )

    if cat == CATEGORY_MISSING:
        if ev.dedup_status == "covered_by_gap_review":
            return (
                PRIORITY_LOW,
                "疑似漏句（已与漏句复查重合）",
                "这段空档已由「漏句复查」覆盖，无需重复处理。",
            )
        if ev.secondary_text:
            return (
                PRIORITY_HIGH,
                "疑似漏听人声（有复听候选）",
                f"空档持续 {dur_s:.1f} 秒且检测到语音。不用懂日语：点试听听一下是不是真有人在说话，或点「用中文对比」看候选意思是否贴合前后剧情。",
            )
        if "secondary_not_run" in codes:
            if dur_ms < _UNVERIFIED_GAP_MEDIUM_MS:
                return (
                    PRIORITY_LOW,
                    f"疑似短空档（未复听 · {dur_s:.1f}s）",
                    f"空档仅 {dur_s:.1f} 秒且未经第二模型复听，多为换气或背景音；如需集中排查漏句请点顶部「扫描漏句」。",
                )
            return (
                PRIORITY_MEDIUM,
                f"疑似漏听人声（未复听 · {dur_s:.1f}s）",
                f"空档持续 {dur_s:.1f} 秒但尚未经第二模型复听。点试听听出“有人在说话（不是纯BGM/呼吸声）”即可扫描漏句补录。",
            )
        return (
            PRIORITY_HIGH,
            "疑似漏听人声",
            f"空档持续 {dur_s:.1f} 秒但没有字幕。点试听听出“有人在说话（不是纯BGM/呼吸声）”即可扫描漏句补录。",
        )

    if cat == CATEGORY_RECOGNITION:
        if suspect == "repetition" or codes & {"single_kana_loop", "phrase_repetition_loop", "identical_consecutive_tokens"}:
            return (
                PRIORITY_HIGH,
                "疑似复读 / 卡顿幻觉",
                "原文出现连续重复字词，多为识别卡顿或幻觉。看中文译文是否莫名重复，确认异常可直接删除或点「重听选中行」。",
            )
        if suspect == "hallucination" or codes & {"known_hallucination_phrase", "high_no_speech_prob"}:
            return (
                PRIORITY_HIGH,
                "疑似静音 / 片尾幻觉",
                "该时段疑似没人说话却冒出字幕（如片尾套话）。点试听确认无人说话即可直接删除该行。",
            )
        if suspect == "language" or codes & {"non_target_language", "unexpected_non_japanese_script"}:
            return (
                PRIORITY_HIGH,
                "疑似识别错语种 / 混入乱码",
                "原文混入其他语种或异常拉丁乱码字符，极可能是识别误识。结合中文译文和试听决定重听或删除。",
            )
        if ev.primary_text and ev.secondary_text:
            if _same_subtitle_text(ev.primary_text, ev.secondary_text):
                return (
                    PRIORITY_LOW,
                    "两模型文本一致（支持假名表记差异）",
                    "两版文本经假名和空白规范化后相同。如果中文译文通顺，通常无需修改。",
                )
            return (
                PRIORITY_HIGH,
                "双模型识别分歧",
                "当前原文与 Qwen 独立复听不一致。不懂日语可直接点「用中文对比两版差异」，看哪版意思更贴合前后中文剧情。",
            )
        if suspect == "weak_speech" or codes & {"weak_speech", "low_word_prob", "low_mean_word_probability"}:
            if decision == "shadow_confirmed_ok":
                return (
                    PRIORITY_LOW,
                    "轻声片段（双模型无明显冲突）",
                    "原声偏轻但双模型未见明显分歧；中文译文通顺的话可以忽略。",
                )
            advice = (
                "这段原声较轻，识别把握偏低。先读一遍当前中文译文结合前后句是否通顺；如果读着别扭，点「重听选中行」并做中文对比。"
                if translated_text
                else "这段原声较轻，识别把握偏低。可点试听并点击「重听选中行」确认。"
            )
            return PRIORITY_MEDIUM, "轻声 / 识别把握偏低", advice

        return (
            PRIORITY_MEDIUM,
            "识别待复核",
            "系统检测到潜在识别异常。先看当前中文是否符合前后剧情；若不通顺可点「重听选中行」。",
        )

    if cat == CATEGORY_ALIGNMENT:
        if dur_ms >= OVERLONG_ALIGNMENT_MS:
            return (
                PRIORITY_MEDIUM,
                f"字幕跨度偏长（{dur_s:.1f}秒）",
                "这条字幕停留时间异常偏长，可能提前出现、拖尾或吞入了静音。点试听核对声音起止位置，必要时微调时间。",
            )
        return (
            PRIORITY_LOW,
            "词级时间微调提醒（低风险）",
            "属于底层词级对齐告警。如果当前中文通顺且看片时字幕出现时机正常，通常无需修改。",
        )

    human_reasons = "；".join(humanize_reason_codes(ev.reason_codes[:3]))
    return (
        PRIORITY_LOW,
        "常规核查记录",
        human_reasons or "请结合中文上下文与原声试听确认。",
    )


@dataclass
class ReviewQueueItem:
    """Unified actionable review item surfaced in `4 字幕核查`."""

    item_id: str
    source: str
    category: str  # CATEGORY_*
    priority: str  # PRIORITY_HIGH | PRIORITY_MEDIUM | PRIORITY_LOW
    title: str
    plain_reason: str
    start_ms: int
    end_ms: int
    row_index: int = -1
    segment_id: str = ""
    gap_id: str = ""
    evidence_id: str = ""
    official_text: str = ""
    translated_text: str = ""
    candidate_a_label: str = ""
    candidate_a_text: str = ""
    candidate_b_label: str = ""
    candidate_b_text: str = ""
    raw_ref: Any = None
    is_dismissed: bool = False
    meta_badges: List[str] = field(default_factory=list)
    dismissal_key: str = ""
    # Region evidence belongs to the whole interval, never to a single editable row.
    region_members: tuple = ()

    @property
    def is_verification_region(self) -> bool:
        return self.source == "verification_region"

    def live_region_rows(self, model_data, *, include_frozen=False):
        indices = []
        for idx, sid, start, end, text in self.region_members:
            row = model_data.get(str(idx + 1), {})
            if (row.get("review_status") == "ignored" or
                    (not include_frozen and row.get("review_status") == "frozen")):
                continue
            if ((row.get("segment_id") or "", row.get("start_time"), row.get("end_time"),
                 (row.get("original_subtitle") or "").strip()) == (sid, start, end, text)):
                indices.append(idx)
        return indices

    @property
    def is_low_risk(self) -> bool:
        return self.priority == PRIORITY_LOW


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
                or "stretched_short_word" not in ev.reason_codes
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
        word = normalize(ev.primary_text or "")
        if not word or word not in normalize(row.get("original_subtitle") or ""):
            continue
        duration = ev.end_ms - ev.start_ms
        if row_idx not in longest_by_row or duration > longest_by_row[row_idx][0]:
            longest_by_row[row_idx] = duration, index
    return gaps, {index: row_idx for row_idx, (_, index) in longest_by_row.items()}


def verification_region_items(regions, model_data, dismissed_ids):
    if not regions or not model_data:
        return
    rows = [(int(key) - 1, row.get("segment_id") or "", int(row["start_time"]), int(row["end_time"]),
             (row.get("original_subtitle") or "").strip())
            for key, row in model_data.items() if key.isdigit() and row.get("review_status") != "ignored"
            and row.get("start_time") is not None and row.get("end_time") is not None]
    for region in regions:
        members = tuple(m for m in rows if shares_verification_span(m[2], m[3], region.start_ms, region.end_ms))
        reason = ("请连听整段，再逐行核对下列字幕。" if members else
                  "当前没有对应的有效字幕行，可试听原声并标记已核查。")
        if region.shared:
            reason = "两份识别读数有相同字句：" + "、".join(region.shared) + "。 " + reason
        if region.reason == "cue_mapping_mismatch":
            reason += " 本段复读与字幕边界未能对齐。"
        elif region.issue == "looping_reading":
            reason += " 核验读数出现循环，无法确认原文。"
        elif region.reason == "repetition_retry_not_corroborated":
            reason += " 两份读数未能确认整段复读的替换文本。"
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
        item.is_dismissed = item.dismissal_key in dismissed_ids
        yield item


def _fuse_row_review_items(
    items: List[ReviewQueueItem],
    model_data: Dict[str, dict],
    verification_regions: Sequence[VerificationRegion] = (),
) -> List[ReviewQueueItem]:
    """Apply 4-axis orthogonal signal fusion and per-row ASR deduplication.

    Axes:
      1. acoustic: cross-model divergence / low logprob / high no_speech / non-backchannel weak_speech
      2. timing: stretched short word on overlong row / collapsed word timing / unreadable flash / sparse cue
      3. semantic: foreign-script leak / known hallucination phrase / substantive correction / translation failure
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

    vr_spans = [
        (int(r.start_ms), int(r.end_ms))
        for r in (verification_regions or ())
        if getattr(r, "end_ms", 0) > getattr(r, "start_ms", 0)
    ]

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
        if any(shares_verification_span(row_start, row_end, vs, ve) for vs, ve in vr_spans):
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
                or it.item_id.startswith(("heur-lang:", "tr-fail:", "tr-empty:"))
                or suspect == "hallucination"
                or "known_hallucination_phrase" in codes
                or (it.item_id.startswith("heur-halluc:") and (
                    bool(WHISPER_OUTRO_RE.search(orig)) or bool(_OVERLONG_GREETING_RE.match(orig))
                ))
            ):
                axes["semantic"] = max(axes["semantic"], 3)
            elif (
                (it.item_id.startswith("tr-note:") and not _REPETITION_NOTE_HINT_RE.search(note_text))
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
                or (it.item_id.startswith("tr-note:") and bool(_REPETITION_NOTE_HINT_RE.search(note_text)))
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
            if primary.priority != PRIORITY_HIGH:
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
    total_rows = len(model_data or {})
    empty_count = sum(
        1
        for seg in (model_data or {}).values()
        if seg.get("review_status") != "ignored" and not (seg.get("translated_subtitle") or "").strip()
    )
    has_partial_translations = 0 < empty_count < total_rows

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
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="translation",
                    category=CATEGORY_TRANSLATION,
                    priority=PRIORITY_HIGH,
                    title=f"第 {row_idx + 1} 行 · 需复核译文",
                    plain_reason=f"复核提示：{note}。对照前后中文语境读一遍，顺畅可点「标记已复核」，别扭可点「重听」或「重新翻译」。",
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
                    meta_badges=["需复核"] + (["有校正原文"] if corr else []),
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

        if not trans and (has_partial_translations or seg.get("source_gap_id")):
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
    if shadow_report is not None:
        evidence = getattr(shadow_report, "evidence", ()) or ()
        long_gaps, stretched_rows = _review_timing_signals(model_data or {}, evidence)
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
                    if int(row["start_time"]) < ev.end_ms and ev.start_ms < int(row["end_time"]):
                        row_dict = row
                    else:
                        row_idx = -1
            else:
                basis = (ev.start_ms, ev.end_ms, (ev.primary_text or "").strip())
                row_idx = rows_by_span_text.get(basis, -1)
                if row_idx >= 0:
                    row_dict = model_data[str(row_idx + 1)]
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
            official_txt = (row_dict.get("original_subtitle") if row_dict else ev.primary_text) or ""
            translated_txt = (row_dict.get("translated_subtitle") if row_dict else "") or ""

            priority, title, plain = humanize_verifier_evidence(ev, translated_text=translated_txt)
            if row_idx < 0 and ev.error_category == CATEGORY_ALIGNMENT and priority == PRIORITY_LOW:
                continue
            start_ms, end_ms = int(ev.start_ms), int(ev.end_ms)
            if idx in stretched_rows:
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
    flagged_row_indices = {
        it.row_index
        for it in items
        if it.row_index >= 0 and it.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT)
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
        n_chars = effective_char_count(orig)
        translated_chars = effective_char_count(trans)
        unreadable_flash = (0 < dur_ms < 300 and translated_chars >= 5 and translated_chars > 20 * dur_s)
        sid = str(seg.get("segment_id") or "")

        # Hard red-line: any non-Japanese foreign script or mixed Latin gibberish on a Japanese row
        if row_idx not in flagged_lang_rows and (
            _STRICT_FOREIGN_SCRIPT_RE.search(orig)
            or (_JA_SCRIPT_CHECK_RE.search(orig) and _MIXED_LATIN_GIBBERISH_RE.search(orig))
            or re.fullmatch(r"\d+[a-z]{2,}", orig)
        ):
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
            flagged_row_indices.add(row_idx)
            if not unreadable_flash:
                continue

        if row_idx in flagged_row_indices and not unreadable_flash:
            continue

        is_known_outro = bool(WHISPER_OUTRO_RE.search(orig)) or (
            dur_ms >= 7000 and bool(_OVERLONG_GREETING_RE.match(orig))
        )
        is_inline_loop = row_idx not in rep_noted_rows and (
            bool(_INLINE_REPEAT_RE.search(orig)) or looks_looping(orig)
        )
        if row_idx not in flagged_row_indices and (is_known_outro or is_inline_loop):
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
            if not unreadable_flash:
                continue
        if 0 < dur_ms < 300 or (0 < dur_ms <= SHORT_CUE_MAX_MS and n_chars >= SHORT_CUE_MIN_CHARS):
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
        elif dur_ms >= OVERLONG_DISPLAY_MS or (dur_ms >= LONG_CUE_MIN_MS and 0 < n_chars <= LONG_CUE_MAX_CHARS):
            iid = f"heur-sparse:{sid or key}"
            sparse = 0 < n_chars <= LONG_CUE_MAX_CHARS
            items.append(
                ReviewQueueItem(
                    item_id=iid,
                    source="heuristic",
                    category=CATEGORY_ALIGNMENT,
                    priority=PRIORITY_HIGH if sparse else PRIORITY_MEDIUM,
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

    items = _fuse_row_review_items(items, model_data or {}, verification_regions)

    audio_hash = getattr(shadow_report, "audio_hash", "")
    for item in items:
        row = (model_data or {}).get(str(item.row_index + 1), {})
        item.dismissal_key = _review_dismissal_key(item, row, error_revision, audio_hash)
        item.is_dismissed |= item.dismissal_key in dismissed

    items.extend(verification_region_items(verification_regions, model_data, dismissed))
    items.sort(
        key=lambda item: (
            1 if item.is_dismissed else 0,
            PRIORITY_ORDER.get(item.priority, 2),
            item.start_ms,
            item.end_ms,
            item.item_id,
        )
    )
    return items


@dataclass
class CandidateComparisonResult:
    """Strictly read-only Chinese gloss & contextual comparison for non-Japanese speakers."""

    meaning_a: str = ""
    meaning_b: str = ""
    difference_summary: str = ""
    recommendation: str = "uncertain"  # "A" | "B" | "same" | "uncertain" | "single"
    reason: str = ""
    confidence: str = "medium"  # "high" | "medium" | "low"
    used_llm: bool = False
    kana_similarity: Optional[float] = None
    warning: str = ""

    @classmethod
    def single_reading(cls, *, meaning_a="", meaning_b="", used_llm=False, warning=""):
        return cls(
            meaning_a=meaning_a, meaning_b=meaning_b, used_llm=used_llm, warning=warning,
            difference_summary="仅有一版，无法交叉验证", recommendation="single", confidence="low",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meaning_a": str(self.meaning_a or ""),
            "meaning_b": str(self.meaning_b or ""),
            "difference_summary": str(self.difference_summary or ""),
            "recommendation": str(self.recommendation or "uncertain"),
            "reason": str(self.reason or ""),
            "confidence": str(self.confidence or "medium"),
            "used_llm": bool(self.used_llm),
            "kana_similarity": self.kana_similarity,
            "warning": str(self.warning or ""),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateComparisonResult":
        rec = str(data.get("recommendation") or "uncertain").strip()
        if rec not in ("A", "B", "same", "uncertain", "single"):
            rec = "uncertain"
        conf = str(data.get("confidence") or "medium").strip().lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        sim = data.get("kana_similarity")
        if sim is not None:
            try:
                sim = float(sim)
            except (TypeError, ValueError):
                sim = None
        return cls(
            meaning_a=str(data.get("meaning_a") or "").strip(),
            meaning_b=str(data.get("meaning_b") or "").strip(),
            difference_summary=str(data.get("difference_summary") or "").strip(),
            recommendation=rec,
            reason=str(data.get("reason") or "").strip(),
            confidence=conf,
            used_llm=bool(data.get("used_llm", True)),
            kana_similarity=sim,
            warning=str(data.get("warning") or "").strip(),
        )

    def format_display(self, label_a: str = "候选 A", label_b: str = "候选 B") -> str:
        lines: List[str] = []
        if self.meaning_a:
            lines.append(f"• {label_a} 中文参考：{self.meaning_a}")
        if self.meaning_b:
            lines.append(f"• {label_b} 中文参考：{self.meaning_b}")
        if self.recommendation == "single":
            lines.append(self.difference_summary)
            if self.warning:
                lines.append(f"• 提示：{self.warning}")
            return "\n".join(lines)
        if self.difference_summary:
            lines.append(f"• 差异说明：{self.difference_summary}")
        rec_map = {
            "A": f"倾向「{label_a}」",
            "B": f"倾向「{label_b}」",
            "same": "两版意思基本一致（通常无需修改）",
            "uncertain": "仅凭文本较难定夺（建议试听或保守保留）",
        }
        conf_map = {"high": "把握较高", "medium": "供参考", "low": "把握偏低"}
        rec_text = rec_map.get(self.recommendation, rec_map["uncertain"])
        conf_text = conf_map.get(self.confidence, "供参考")
        reason_tail = f"：{self.reason}" if self.reason else ""
        lines.append(f"• 语境建议（{conf_text}）：{rec_text}{reason_tail}")
        if self.warning:
            lines.append(f"• 提示：{self.warning}")
        return "\n".join(lines)


_COMPARE_SYSTEM_PROMPT = """你是一位专门协助不懂外语（如不懂日语）的用户审核字幕的中文顾问。
你的输出**仅供人工只读参考**，帮助用户凭中文前后剧情判断哪一版识别原文更合理，或单条候选原文在中文语境下是否通顺。

严格要求：
1. 只输出一个合法 JSON 对象，不要 markdown 代码块或额外解释。
2. JSON 字段固定为：
   - "meaning_a": 字符串，候选 A 的简明直白中文意思（无候选 A 则空字符串）
   - "meaning_b": 字符串，候选 B 的简明直白中文意思（无候选 B 则空字符串）
   - "difference_summary": 字符串，用 1 句大白话指出两版在中文意思上的区别；若只有一版，说明它和前后剧情衔接得顺不顺
   - "recommendation": 只能是 "A"、"B"、"same"、"uncertain" 之一
   - "reason": 字符串，结合前后中文剧情给出 1-2 句判断依据；若证据不足诚实回答 "uncertain"，不要编造
   - "confidence": 只能是 "high"、"medium"、"low" 之一
3. 严禁盲信任一语音模型；如果是明显片尾套话/静音幻觉/复读，请在 reason 中直接提醒用户可能是幻觉。"""


def _format_context_lines(lines: Sequence[Tuple[str, str]], heading: str) -> str:
    if not lines:
        return f"{heading}：（无）"
    rendered = []
    for orig, trans in lines:
        o = (orig or "").strip()
        t = (trans or "").strip()
        if o and t:
            rendered.append(f"  - 原文：{o} ｜ 译文：{t}")
        elif t:
            rendered.append(f"  - 译文：{t}")
        elif o:
            rendered.append(f"  - 原文：{o}")
    return f"{heading}：\n" + ("\n".join(rendered) if rendered else "（无）")


def _local_kana_fallback(
    text_a: str,
    text_b: str,
    warning: str = "",
) -> CandidateComparisonResult:
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a or not b:
        return CandidateComparisonResult.single_reading(warning=warning)
    if _same_subtitle_text(a, b):
        return CandidateComparisonResult(
            difference_summary="两版原文经假名和空白规范化后相同。",
            recommendation="same",
            reason="两版保留了相同的用词和标点。",
            confidence="high",
            used_llm=False,
            kana_similarity=1.0,
            warning=warning,
        )
    sim = compute_kana_similarity(a, b)
    diff = (
        f"两版读音相似度 {sim:.0%}。请结合语境核对用词、肯定或否定等差异。"
        if sim is not None
        else "无法比对日语读音。"
    )
    return CandidateComparisonResult(
        difference_summary=diff,
        recommendation="uncertain",
        reason="未能调用大模型生成中文直译，请先试听原声或配置 OpenAI 兼容大模型后再试。",
        confidence="low",
        used_llm=False,
        kana_similarity=sim,
        warning=warning,
    )


COMPARE_CACHE_VERSION = "compare-zh-v1"


def _is_unconfigured_or_public_aux_llm(subtitle_config: Optional[SubtitleConfig]) -> bool:
    if subtitle_config is None:
        return True
    service = subtitle_config.translator_service or TranslatorServiceEnum.OPENAI
    base_url_raw = str(subtitle_config.base_url or "").strip()
    api_key_raw = str(subtitle_config.api_key or "").strip()
    is_public_endpoint = (
        "ddg.bkfeng.top" in base_url_raw.lower()
        or api_key_raw == "please-do-not-use-for-personal-purposes"
    )
    return service != TranslatorServiceEnum.OPENAI and (
        not (base_url_raw and subtitle_config.llm_model) or is_public_endpoint
    )


def compare_candidates_in_chinese(
    *,
    label_a: str,
    text_a: str,
    label_b: str = "",
    text_b: str = "",
    current_translation: str = "",
    before_context: Sequence[Tuple[str, str]] = (),
    after_context: Sequence[Tuple[str, str]] = (),
    subtitle_config: Optional[SubtitleConfig] = None,
    custom_prompt: str = "",
    client: Any = None,
    timeout: float = 25.0,
    stop_event: Optional[threading.Event] = None,
    use_cache: Optional[bool] = None,
    cache_manager: Any = None,
) -> CandidateComparisonResult:
    """Compare one or two source-language candidates in plain Chinese using surrounding dialogue."""
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a and not b:
        return CandidateComparisonResult(
            difference_summary="当前没有可供对比的候选原文。",
            recommendation="uncertain",
            reason="可先点「试听」或「重听选中行」。",
            confidence="low",
        )

    if a and b and a == b and current_translation:
        return CandidateComparisonResult(
            meaning_a=current_translation.strip(),
            meaning_b=current_translation.strip(),
            difference_summary="两版原文完全相同。",
            recommendation="same",
            reason="两版原文无差异，中文译文不变。",
            confidence="high",
            used_llm=False,
            kana_similarity=1.0,
        )

    if subtitle_config is None and client is None:
        return _local_kana_fallback(a, b, warning="未提供 LLM 配置，无法生成中文释义。")

    own_client = False
    model = "gpt-4o-mini"
    base_url = ""
    api_key = ""
    if client is None:
        if _is_unconfigured_or_public_aux_llm(subtitle_config):
            return _local_kana_fallback(
                a, b, warning="当前翻译服务不是大模型接口，请在设置中配置个人 LLM 后使用中文语境对比。"
            )
        try:
            base_url, api_key = normalize_llm_credentials(
                subtitle_config.base_url, subtitle_config.api_key
            )
        except ValueError as exc:
            return _local_kana_fallback(a, b, warning=f"LLM 配置未就绪（{exc}），无法生成中文释义。")
        model = (subtitle_config.llm_model or "").strip() or "gpt-4o-mini"
        own_client = True
    elif subtitle_config is not None:
        model = (subtitle_config.llm_model or "").strip() or model
        base_url = str(subtitle_config.base_url or "")

    user_parts = [
        _format_context_lines(before_context, "前文语境"),
        "\n待核对内容：",
        f"  - {label_a or '候选 A'}：{a or '（无读数）'}",
    ]
    if b or label_b:
        user_parts.append(f"  - {label_b or '候选 B'}：{b or '（无读数）'}")
    if not a or not b:
        field = "meaning_a" if a else "meaning_b"
        user_parts.append(f"只看文本，未核对音频。结合前后文将这条读数的中文释义填入 {field}，另一版释义留空。")
    if current_translation:
        user_parts.append(f"  - 当前表格中文译文：{current_translation.strip()}")
    user_parts.append("")
    user_parts.append(_format_context_lines(after_context, "后文语境"))
    if custom_prompt and custom_prompt.strip():
        user_parts.append(f"\n作品背景与专名参考：\n{custom_prompt.strip()[:1200]}")

    user_prompt = "\n".join(user_parts)
    if use_cache is not None:
        should_cache = bool(use_cache)
    elif not own_client and cache_manager is None:
        should_cache = False
    else:
        should_cache = bool(getattr(subtitle_config, "use_cache", True))

    cache_params = {
        "op": "review_compare_zh",
        "version": COMPARE_CACHE_VERSION,
        "provider": normalize_provider_id(base_url),
        "prompt_hash": hashlib.sha256(_COMPARE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
    }
    resolved_cache = cache_manager
    own_cache = False
    if should_cache:
        try:
            if resolved_cache is None:
                resolved_cache = CacheManager(CACHE_PATH)
                own_cache = True
            cached_raw = resolved_cache.get_llm_result(user_prompt, model, **cache_params)
            if cached_raw:
                cached_parsed = json.loads(cached_raw)
                if isinstance(cached_parsed, dict):
                    if own_cache and resolved_cache is not None:
                        try:
                            resolved_cache.db_manager.close()
                        except Exception:
                            pass
                    return CandidateComparisonResult.from_dict(cached_parsed)
        except Exception as exc:
            logger.debug("读取中文对比缓存失败，改为实时请求：%s", exc)

    if own_client:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    try:
        check_cancelled()

        def send():
            return client.chat.completions.create(
                model=model, temperature=0.1,
                messages=[
                    {"role": "system", "content": _COMPARE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )

        if own_client:
            bucket = RateLimitRegistry.get_bucket(base_url, api_key, max_concurrency=subtitle_config.thread_num)
            runner = LLMRequestRunner(
                bucket, stop_event or threading.Event(), logger, stage="review", cancel_message="对比已取消",
            )
            resp = runner.invoke(send, metric_field="compare_requests", max_rate_limit_retries=1, max_transient_retries=1)
        else:
            resp = send()
        check_cancelled()
        cached_pt = extract_cached_prompt_tokens(getattr(resp, "usage", None))
        if cached_pt > 0:
            logger.debug("中文语境对比命中服务端 Prompt Cache: cached_prompt_tokens=%d", cached_pt)
        raw_content = ""
        if getattr(resp, "choices", None):
            msg = getattr(resp.choices[0], "message", None)
            raw_content = (getattr(msg, "content", None) or "").strip()
        parsed = repair_json_loads(raw_content) if raw_content else None
        if not isinstance(parsed, dict):
            return _local_kana_fallback(a, b, warning="模型未返回标准 JSON，无法取得中文释义。")

        rec = str(parsed.get("recommendation") or "uncertain").strip()
        if rec not in ("A", "B", "same", "uncertain"):
            rec = "uncertain"
        conf = str(parsed.get("confidence") or "medium").strip().lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        meaning_a = str(parsed.get("meaning_a") or "").strip() if a else ""
        meaning_b = str(parsed.get("meaning_b") or "").strip() if b else ""
        if a and b:
            result = CandidateComparisonResult(
                meaning_a=meaning_a, meaning_b=meaning_b,
                difference_summary=str(parsed.get("difference_summary") or "").strip(),
                recommendation=rec, reason=str(parsed.get("reason") or "").strip(),
                confidence=conf, used_llm=True, kana_similarity=compute_kana_similarity(a, b),
            )
        else:
            result = CandidateComparisonResult.single_reading(meaning_a=meaning_a, meaning_b=meaning_b, used_llm=True)
        if should_cache and resolved_cache is not None and result.used_llm and not result.warning:
            try:
                resolved_cache.set_llm_result(
                    user_prompt,
                    json.dumps(result.to_dict(), ensure_ascii=False),
                    model,
                    **cache_params,
                )
            except Exception as exc:
                logger.debug("写入中文对比缓存失败：%s", exc)
        return result
    except Exception as exc:
        check_cancelled()
        logger.warning("中文语境对比调用失败：%s", exc)
        return _local_kana_fallback(a, b, warning=f"大模型请求失败（{str(exc)[:100]}），已回退本地比对。")
    finally:
        if own_client and client is not None:
            close_llm_client(client, logger)
        if own_cache and resolved_cache is not None:
            try:
                resolved_cache.db_manager.close()
            except Exception:
                pass


_CHINESE_TARGET_LANGUAGES = frozenset({"简体中文", "繁体中文"})


def is_chinese_target_language(target_language: Any) -> bool:
    """Return True when the project's target translation language is Simplified or Traditional Chinese."""
    if target_language is None:
        return False
    value = getattr(target_language, "value", target_language)
    return str(value or "").strip() in _CHINESE_TARGET_LANGUAGES


_BATCH_GLOSS_SYSTEM_PROMPT = """你是一位专门协助不懂外语（如不懂日语）用户的字幕复听中文译者与审校顾问。
用户怀疑原字幕有误并重听出了若干候选原文，请结合每条的前后语境与作品背景，为每个候选原文提供**可直接作为中文字幕上屏的自然译文**，并标注它与前后剧情的契合度。

严格要求：
1. 只输出一个合法 JSON 对象，不要 markdown 代码块或多余文字。
2. 输出格式固定为：
   {
     "items": [
       {
         "id": "输入中的 id",
         "glosses": [
           {
             "text": "原样抄录对应候选原文",
             "chinese": "自然、口语化、可直接上屏的中文字幕译文（不要加括号解释、出处说明或点评）",
             "fit": "good | possible | unlikely",
             "note": "不超过 18 字的契合度或幻觉提醒（如：契合前文漫画话题 / 疑似片尾套话）"
           }
         ]
       }
     ]
   }
3. "chinese" 字段必须干净自然、贴合上下文语气，可直接作为成片字幕使用；所有解释、提醒、语气说明只写在 "note" 字段里。
4. 严禁虚构不存在的 id；如果是明显套话、复读或与上下文毫无关联的胡言乱语，fit 标为 "unlikely"。"""


def gloss_candidates_batch_in_chinese(
    requests: Sequence[Dict[str, Any]],
    *,
    subtitle_config: Optional[SubtitleConfig] = None,
    custom_prompt: str = "",
    target_language: Any = None,
    client: Any = None,
    timeout: float = 30.0,
    stop_event: Optional[threading.Event] = None,
    chunk_size: int = 15,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Batch-translate multi-pass ASR candidates into read-only Chinese glosses in one LLM call.

    Each request dict:
        {"id": str, "before": [(orig, zh), ...], "after": [(orig, zh), ...],
         "current_text": str, "current_translation": str, "candidates": [str, ...]}

    Returns:
        {request_id: {candidate_text: {"chinese": str, "fit": str, "note": str}}}
    """
    valid_reqs = [
        req for req in (requests or ())
        if req.get("id") and any((c or "").strip() for c in (req.get("candidates") or ()))
    ]
    if not valid_reqs or (subtitle_config is None and client is None):
        return {}

    own_client = client is None
    model = "gpt-4o-mini"
    base_url = ""
    api_key = ""
    if own_client:
        if _is_unconfigured_or_public_aux_llm(subtitle_config):
            return {}
        try:
            base_url, api_key = normalize_llm_credentials(subtitle_config.base_url, subtitle_config.api_key)
        except ValueError:
            return {}
        model = (subtitle_config.llm_model or "").strip() or "gpt-4o-mini"
    elif subtitle_config is not None:
        model = (subtitle_config.llm_model or "").strip() or model

    payload_items = []
    for req in valid_reqs:
        cands = []
        seen = set()
        for c in req.get("candidates") or ():
            s = (c or "").strip()
            if s and s not in seen:
                seen.add(s)
                cands.append(s)
        if not cands:
            continue
        payload_items.append(
            {
                "id": str(req["id"]),
                "before": [f"{t or o}" for o, t in (req.get("before") or ())[-2:] if (t or o).strip()],
                "after": [f"{t or o}" for o, t in (req.get("after") or ())[:2] if (t or o).strip()],
                "rejected_current": (req.get("current_text") or "").strip(),
                "rejected_chinese": (req.get("current_translation") or "").strip(),
                "candidates": cands,
            }
        )
    if not payload_items:
        return {}

    resolved_lang = target_language
    if not resolved_lang and subtitle_config is not None:
        resolved_lang = getattr(subtitle_config, "target_language", None)
    resolved_lang_str = str(getattr(resolved_lang, "value", resolved_lang) or "").strip()
    system_prompt = _BATCH_GLOSS_SYSTEM_PROMPT
    if resolved_lang_str == "繁体中文":
        system_prompt += '\n5. 所有 "chinese" 译文必须输出自然流畅的繁体中文。'

    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    step = max(1, int(chunk_size or 15))
    prompt_suffix = (
        f"\n\n作品背景与专名参考：\n{custom_prompt.strip()[:1200]}"
        if custom_prompt and custom_prompt.strip()
        else ""
    )
    try:
        check_cancelled()
        if own_client:
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
            bucket = RateLimitRegistry.get_bucket(base_url, api_key, max_concurrency=subtitle_config.thread_num)
            runner = LLMRequestRunner(
                bucket, stop_event or threading.Event(), logger, stage="review", cancel_message="中文参考已取消",
            )
        else:
            runner = None

        total_items = len(payload_items)
        for offset in range(0, total_items, step):
            check_cancelled()
            chunk = payload_items[offset:offset + step]
            user_content = json.dumps({"items": chunk}, ensure_ascii=False) + prompt_suffix

            def send(content=user_content):
                return client.chat.completions.create(
                    model=model,
                    temperature=0.1,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                )

            try:
                if runner is not None:
                    resp = runner.invoke(
                        send,
                        metric_field="batch_gloss_requests",
                        max_rate_limit_retries=1,
                        max_transient_retries=1,
                    )
                else:
                    resp = send()
                check_cancelled()
                raw = ""
                if getattr(resp, "choices", None):
                    msg = getattr(resp.choices[0], "message", None)
                    raw = (getattr(msg, "content", None) or "").strip()
                parsed = repair_json_loads(raw) if raw else None
                if isinstance(parsed, dict):
                    for entry in parsed.get("items") or ():
                        if not isinstance(entry, dict):
                            continue
                        rid = str(entry.get("id") or "")
                        if not rid:
                            continue
                        gloss_map: Dict[str, Dict[str, str]] = {}
                        raw_glosses = entry.get("glosses")
                        if isinstance(raw_glosses, list):
                            for g in raw_glosses:
                                if not isinstance(g, dict):
                                    continue
                                txt = str(g.get("text") or "").strip()
                                zh = str(g.get("chinese") or "").strip()
                                fit = str(g.get("fit") or "possible").strip().lower()
                                if fit not in ("good", "possible", "unlikely"):
                                    fit = "possible"
                                note = str(g.get("note") or "").strip()
                                if txt and zh:
                                    gloss_map[txt] = {"chinese": zh, "fit": fit, "note": note}
                        elif isinstance(raw_glosses, dict):
                            for txt, val in raw_glosses.items():
                                if isinstance(val, dict):
                                    zh = str(val.get("chinese") or "").strip()
                                    fit = str(val.get("fit") or "possible").strip().lower()
                                    note = str(val.get("note") or "").strip()
                                else:
                                    zh, fit, note = str(val or "").strip(), "possible", ""
                                if txt and zh:
                                    gloss_map[str(txt).strip()] = {"chinese": zh, "fit": fit, "note": note}
                        if gloss_map:
                            out[rid] = gloss_map
            except Exception as chunk_exc:
                check_cancelled()
                logger.warning(
                    "批量生成重听候选中文参考分批失败 (%d–%d/%d)：%s",
                    offset + 1,
                    min(offset + len(chunk), total_items),
                    total_items,
                    chunk_exc,
                )
            if progress is not None:
                try:
                    progress(min(offset + len(chunk), total_items), total_items)
                except Exception:
                    pass
        return out
    except Exception as exc:
        check_cancelled()
        logger.warning("批量生成重听候选中文参考失败：%s", exc)
        return out
    finally:
        if own_client and client is not None:
            close_llm_client(client, logger)

