"""Read-only review cards, plain-language diagnostics and display rules."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Any, List, Sequence, Tuple

from app.core.bk_asr.asr_data import normalize_basis_text
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence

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

OVERLONG_ALIGNMENT_MS = 7000
_KATAKANA_TO_HIRAGANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_EFFECTIVE_CHAR_RE = re.compile(r"[^\s、。,.!?！？「」『』（）()・…~～\-—]")
_UNVERIFIED_GAP_MEDIUM_MS = 2500


def effective_char_count(text: str) -> int:
    return len(_EFFECTIVE_CHAR_RE.findall(text or ""))


_REASON_CODE_LABELS = {
    "quiet_vocal_gap": "轻声空档",
    "gap_inter_cue": "句间空档有声音",
    "gap_intra_cue": "句内停顿检测到声音",
    "gap_vad_blind_acoustic": "长空档人声补检（VAD 盲区）",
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
    "intra_cue_word_gap": "句内词间存在异常超长静音断层",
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
            if "quiet_vocal_gap" in codes:
                return (
                    PRIORITY_LOW, f"轻声空档（未复听 · {dur_s:.1f}s）",
                    "分离人声轨中有较弱的声音，可能是短回应或环境声。请结合上下文试听，确认后再补录。",
                )
            if "gap_vad_blind_acoustic" in codes:
                return (
                    PRIORITY_MEDIUM,
                    f"长空档人声补检待试听（{dur_s:.1f}s）",
                    f"该长空档未被语音活动检测覆盖，但分离/原始音轨检测到 {dur_s:.1f} 秒明显人声能量。请试听确认是否存在漏句，勿盲目补录。",
                )
            if dur_ms < _UNVERIFIED_GAP_MEDIUM_MS:
                return (
                    PRIORITY_LOW,
                    f"疑似短空档（未复听 · {dur_s:.1f}s）",
                    f"空档仅 {dur_s:.1f} 秒且未经第二模型复听，多为换气或背景音；如需集中排查漏句请点顶部「扫描漏句」。",
                )
            return (
                PRIORITY_MEDIUM,
                f"人声空档待复听（{dur_s:.1f}s）",
                f"这段空档持续 {dur_s:.1f} 秒，只有声学信号。可试听或扫描漏句，核实是否有独立对白。",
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
        if "stretched_span_contains_additional_speech" in codes:
            return (PRIORITY_HIGH, "行内疑似漏句", "单词时间戳异常拉长，复听出现额外对白。请逐句核对并重新切分。")
        if "intra_cue_word_gap" in codes:
            return (
                PRIORITY_HIGH if ev.secondary_text else PRIORITY_MEDIUM,
                f"句内存在超长静音断层（总跨度 {dur_s:.1f} 秒）",
                "词时间戳之间有长间隔，可能是正常停顿。请核对间隔内有无其他对白，以及人声起止时间。",
            )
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
    review_with_audio: bool = False
    review_context_hash: str | None = None
    text_only_issue: bool = False
    related_rows: tuple[int, ...] = ()

    @property
    def acoustic_gap(self) -> bool:
        return (
            self.source == "verifier" and self.category == CATEGORY_MISSING
            and not self.candidate_b_text and "secondary_not_run" in (getattr(self.raw_ref, "reason_codes", ()) or ())
        )

    @property
    def secondary_asr(self) -> bool:
        if self.source != "verifier" or self.priority != PRIORITY_MEDIUM:
            return False
        ev = self.raw_ref
        if self.category == CATEGORY_ALIGNMENT:
            return self.end_ms - self.start_ms >= OVERLONG_ALIGNMENT_MS
        return self.category == CATEGORY_RECOGNITION and (
            getattr(ev, "suspect_type", "") == "weak_speech"
            or bool({"weak_speech", "low_word_prob", "low_mean_word_probability"}.intersection(
                getattr(ev, "reason_codes", ()) or ()
            ))
        )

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


def review_sort_key(item):
    """Keep audio-only gaps after corroborated issues of the same priority."""
    # An internal break within a cue has a subtitle boundary to check.
    # A long inter-cue gap alone does not establish that dialogue is missing.
    rank = 0
    if item.acoustic_gap:
        rank = 1 if "gap_intra_cue" in item.raw_ref.reason_codes else 2
        if rank == 2 and item.end_ms - item.start_ms >= OVERLONG_ALIGNMENT_MS:
            rank = 3
    return (item.is_dismissed, PRIORITY_ORDER.get(item.priority, 2), rank,
            item.start_ms, item.end_ms, item.item_id)


def has_relisten_evidence(item: ReviewQueueItem, row=None) -> bool:
    """Only unresolved source or audio doubts justify automatic decoding."""
    if item.is_dismissed or item.priority == PRIORITY_LOW:
        return False
    if item.source in ("manual", "agent", "gap"):
        return False
    if item.source == "semantic":
        return not item.text_only_issue and (
            item.priority == PRIORITY_HIGH or any(label in item.title for label in (
                "长段短句", "问答衔接存疑", "词跨字幕边界",
            ))
        )
    if item.category == CATEGORY_TRANSLATION:
        from app.core.subtitle_processor.translation_alignment import is_high_risk_correction_note
        # A source-locked correction may have only a note, without a surviving candidate.
        return bool(item.priority == PRIORITY_HIGH and (
            (item.candidate_b_text.strip() and not _same_subtitle_text(item.official_text, item.candidate_b_text))
            or is_high_risk_correction_note((row or {}).get("translation_note"))
        ))
    if item.category == CATEGORY_ALIGNMENT:
        return item.priority == PRIORITY_HIGH
    if item.category != CATEGORY_RECOGNITION:
        return False
    if getattr(item.raw_ref, "suspect_type", "") == "repetition" and item.priority != PRIORITY_HIGH:
        return False
    return True


def relisten_skip_reason(row: dict, *, has_evidence: bool) -> str:
    from app.core.subtitle_processor.subtitle_cleaner import is_nonverbal

    if row.get("review_status") in ("ignored", "reviewed", "frozen"):
        return "已复核、冻结或免译"
    if row.get("edit_origin") == "agent_reviewed":
        return "已由 Agent 复核"
    duration = int(row.get("end_time", 0)) - int(row.get("start_time", 0))
    if duration < 300:
        return "极短行，建议试听"
    if duration >= 10000:
        return "超长行，优先拆句"
    if is_nonverbal(row.get("original_subtitle") or "") and duration < 1500:
        return "短促拟声"
    if not has_evidence:
        return "无明确原声疑点"
    return ""


def review_method(item):
    if item.source == "receipt":
        return "历史记录"
    if any(word in item.title for word in ("姓名线索", "称呼不一", "人名称呼", "主客体")):
        return "结合画面"
    if item.text_only_issue:
        return "核对文本"
    if (item.category in (CATEGORY_MISSING, CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT)
            or has_relisten_evidence(item) or item.source == "semantic" and not item.text_only_issue):
        return "核对原声"
    return "核对文本"


def merge_repetition_alerts(items, model_data):
    repetitions = {}
    for item in items:
        if item.source != "verifier" or item.is_dismissed or item.row_index < 0:
            continue
        ev = item.raw_ref
        if getattr(ev, "suspect_type", "") == "repetition" or set(getattr(ev, "reason_codes", ()) or ()) & {
            "single_kana_loop", "phrase_repetition_loop", "identical_consecutive_tokens",
        }:
            repetitions.setdefault(item.row_index, item)
    merged = {}
    duplicates = set()
    dismissals = {}
    for item in items:
        primary = repetitions.get(item.row_index)
        if primary is None or item.is_dismissed or not item.item_id.startswith("tr-note:"):
            continue
        row = model_data.get(str(item.row_index + 1), {})
        note = str(row.get("translation_note") or "").strip()
        if row.get("corrected_text") or not note or not all(
            line.startswith(("连续重复 ", "单句内出现连续重复片段", "疑似识别为无意义符号/长音循环"))
            for line in note.splitlines()
        ):
            continue
        duplicates.add(item.item_id)
        dismissals[primary.item_id] = item.dismissal_key or item.item_id
        merged[primary.item_id] = replace(primary, plain_reason=f"{primary.plain_reason}\n译文扫描：{note}")
    return [merged.get(item.item_id, item) for item in items if item.item_id not in duplicates], dismissals


_SOURCE_DEDUP_RANK = {
    "semantic": 0,
    "translation": 1,
    "verifier": 2,
    "agent": 3,
}


def deduplicate_row_alerts(
    items: Sequence[ReviewQueueItem],
    model_data: dict,
) -> Tuple[List[ReviewQueueItem], dict[str, Tuple[str, ...]]]:
    """Fold multiple active alerts pointing to the same subtitle row into one unified card.

    Preserves gaps and verification regions separately, retains highest priority and candidate
    readings, combines non-duplicate plain reasons, and returns all absorbed dismissal keys
    per primary `item_id` for inspection only. Dismissing one issue leaves the others active.
    """
    base_items, rep_dismissals = merge_repetition_alerts(items, model_data)
    extra_dismissals: dict[str, List[str]] = {
        iid: [dkey] for iid, dkey in rep_dismissals.items() if dkey
    }

    by_row: dict[int, List[ReviewQueueItem]] = {}
    for item in base_items:
        if item.is_dismissed or item.row_index < 0 or item.source in ("gap", "verification_region", "manual", "agent"):
            continue
        by_row.setdefault(item.row_index, []).append(item)

    merged_by_id: dict[str, ReviewQueueItem] = {}
    absorbed_ids: set[str] = set()
    for _row_idx, group in by_row.items():
        if len(group) <= 1:
            continue
        ordered = sorted(
            group,
            key=lambda it: (
                PRIORITY_ORDER.get(it.priority, 2),
                _SOURCE_DEDUP_RANK.get(it.source, 9),
                it.item_id,
            ),
        )
        primary = ordered[0]
        best_priority = min(group, key=lambda it: PRIORITY_ORDER.get(it.priority, 2)).priority
        reasons: List[str] = [primary.plain_reason] if primary.plain_reason else []
        cand_a_label, cand_a_text = primary.candidate_a_label, primary.candidate_a_text
        cand_b_label, cand_b_text = primary.candidate_b_label, primary.candidate_b_text
        badges = list(primary.meta_badges)
        bucket = extra_dismissals.setdefault(primary.item_id, [])

        for other in ordered[1:]:
            absorbed_ids.add(other.item_id)
            dkey = other.dismissal_key or other.item_id
            if dkey and dkey not in bucket:
                bucket.append(dkey)
            if other.item_id in extra_dismissals:
                for sub_key in extra_dismissals.pop(other.item_id):
                    if sub_key and sub_key not in bucket:
                        bucket.append(sub_key)
            if other.plain_reason and other.plain_reason not in reasons:
                reasons.append(f"另含提示：{other.plain_reason}")
            if not cand_a_text and other.candidate_a_text:
                cand_a_label, cand_a_text = other.candidate_a_label, other.candidate_a_text
            if not cand_b_text and other.candidate_b_text:
                cand_b_label, cand_b_text = other.candidate_b_label, other.candidate_b_text
            for badge in other.meta_badges:
                if badge not in badges:
                    badges.append(badge)

        merged_by_id[primary.item_id] = replace(
            primary,
            priority=best_priority,
            text_only_issue=all(it.text_only_issue for it in group),
            related_rows=tuple(sorted({idx for it in group for idx in it.related_rows})),
            plain_reason="\n".join(reasons),
            candidate_a_label=cand_a_label,
            candidate_a_text=cand_a_text,
            candidate_b_label=cand_b_label,
            candidate_b_text=cand_b_text,
            meta_badges=badges,
        )

    result = [merged_by_id.get(item.item_id, item) for item in base_items if item.item_id not in absorbed_ids]
    result.sort(key=review_sort_key)
    return result, {iid: tuple(keys) for iid, keys in extra_dismissals.items() if keys}


def filter_review_items(
    items, mode, *, high_only, hide_low, hide_dismissed, fold_secondary, fold_acoustic_gaps=False,
):
    categories = {
        "translation": (CATEGORY_TRANSLATION,),
        "missing": (CATEGORY_MISSING,),
        "asr": (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT),
    }.get(mode)
    result = []
    for item in items:
        if mode == "semantic" and not item.item_id.startswith("semantic:"):
            continue
        if hide_dismissed and item.is_dismissed:
            continue
        if (high_only or mode == "high") and item.priority != PRIORITY_HIGH:
            continue
        if hide_low and item.is_low_risk:
            continue
        if fold_acoustic_gaps and mode == "all" and item.acoustic_gap and item.priority != PRIORITY_HIGH:
            continue
        if fold_secondary and item.secondary_asr:
            continue
        if categories and item.category not in categories:
            continue
        result.append(item)
    return result
