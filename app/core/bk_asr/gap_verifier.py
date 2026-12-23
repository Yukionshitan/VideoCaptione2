"""Compare two independent Japanese decoders on identical, uncovered audio."""
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import wave

from app.core.utils.cancellation import check_cancelled, run_process
from .asr_data import ASRData, ASRDataSeg
from .audio_clips import is_pcm16_mono, normalize_pcm16_bounded, pcm16_metrics, read_pcm16, write_pcm16
from .gpu_runtime import app_temp_dir, gpu_worker_slot, worker_env
from .gap_review import (
    DETECTOR_VERSION,
    GapRegion,
    assign_gap_ids,
    audio_sha256,
    new_gap_id,
)
from .hallucination_phrases import load_phrase_catalog, looks_looping, normalize
from .qwen_runner import QwenLocalRunner, custom_model_root

logger = logging.getLogger(__name__)
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
STOCK_READING = re.compile(r"おやすみなさい|ごちそうさま|ごしちょうありがと|いちにさん|ひとつふたつみっつ")
COUNTING = re.compile(r"(?:123|１２３|一二三|壱弐参)")
READINGS_AGREE = "两模型读音相符"
SHORT_READINGS_AGREE = "双模型一致短句（建议试听确认）"
SHORT_WEAK_AUDIO_REASON = "双模型一致短句（声学偏弱，优先试听）"
HALLUCINATION_REASON = "疑似静音幻觉（可展开复核）"
WEAK_AGREED_REASON = "双模型一致但声学证据偏弱（可展开复核）"
RISKY_AGREED_REASON = "双模型一致但命中高风险套话/复现特征（可展开复核）"
MIN_DECODE_MS = 1000

SHORT_BACKCHANNEL_READINGS = frozenset({
    "はい", "うん", "ああ", "えっ", "ええ", "おお", "んん", "ふう", "ふっ", "はあ", "はっ",
    "あっ", "うっ", "おっ", "んっ", "ねえ", "ねぇ", "まあ", "まぁ", "あの", "その", "えー",
    "あー", "うー", "おー", "ふー", "はー", "んー", "へえ", "へぇ", "ほお", "ほぉ", "いや",
    "そう", "よし", "よい", "ほら", "おい", "もし",
    "はは", "ふふ", "へへ", "ほほ", "あは", "うふ", "くす", "きゃ", "ひゃ", "わあ", "わっ",
    "やあ", "やっ", "ちっ", "ぐっ", "うわ", "ぎゃ", "ぴっ", "びっ", "ぽん", "ぴん",
})
_JA_SCRIPT_ONLY_RE = re.compile(r"^[ぁ-ゖァ-ヺ一-龥々ー]+$")
_TWO_HIRA_RE = re.compile(r"^[ぁ-ゖ]{2}$")

TIER_DISPUTED = "disputed"
TIER_AGREED = "agreed"
TIER_LOW_CONFIDENCE = "low_confidence"
TIER_LABELS = {
    TIER_DISPUTED: "模型分歧（优先试听）",
    TIER_AGREED: "双模型一致（待确认）",
    TIER_LOW_CONFIDENCE: "低可信/疑似幻觉",
}
TIER_SORT_ORDER = {
    TIER_DISPUTED: 0,
    TIER_AGREED: 1,
    TIER_LOW_CONFIDENCE: 2,
}
LOW_CONFIDENCE_REASONS = {
    "不足 1 秒，需试听",
    "需试听",
    "疑似计数、套话或复读",
    HALLUCINATION_REASON,
    WEAK_AGREED_REASON,
    RISKY_AGREED_REASON,
}

# High-risk silence artifact stems observed on Qwen3-ASR / Whisper (evidence hints, NOT a blind blacklist).
QWEN_SILENCE_STEMS = {
    normalize(item)
    for item in (
        "システム",
        "音楽",
        "エックス",
        "はい",
        "うん",
        "ああ",
        "えっと",
        "ありがとう",
    )
}
WHISPER_SILENCE_TEMPLATES = {
    normalize(item)
    for item in (
        "はい、どうぞ",
        "はいどうぞ",
        "はい、では、始めましょう",
        "はいでは始めましょう",
        "はい、でははじめましょう",
        "はい、終わりです",
        "はい終わりです",
        "はいおわりです",
        "はい、では、終わりにします",
        "はいでは終わりにします",
        "はいではおわりにします",
        "終わりにします",
        "おわりにします",
        "おはようございます",
        "おはよう",
        "お疲れ様でした",
        "おつかれさまでした",
        "お疲れ様です",
        "おつかれさまです",
        "ありがとうございました",
        "ありがとうございます",
        "ありがとう",
        "おやすみなさい",
        "おやすみ",
        "ごちそうさまでした",
        "ごちそうさま",
        "ご視聴ありがとうございました",
        "ご視聴ありがとうございます",
        "チャンネル登録",
        "高評価",
        "では、また",
        "ではまた",
        "はい、では、また",
        "はいではまた",
        "さようなら",
        "お願いします",
        "よろしくお願いします",
    )
}
PURE_FILLER_RE = re.compile(r"^[はいうんあおおえっふうーぁぃぅぇぉ]+$")
REPEAT_STEM_RE = re.compile(r"(.{1,4})\1{5,}")
SOUND_EFFECT_RE = re.compile(r"^(?:ピ+|ビ+|ぴ+|び+|は+|ふ+|へ+|ほ+|あ+|う+|笑い声|笑声)+$")
NON_DIALOGUE_STAGE_TAGS = frozenset(
    normalize(item)
    for item in (
        "笑い声", "笑声", "笑", "拍手", "音楽", "ため息", "咳払い", "息遣い",
        "喘ぎ声", "歓声", "効果音", "bgm", "laughter", "applause", "music",
    )
)
WHISPER_OUTRO_RE = re.compile(
    r"次の動画でお会いしましょう|どうもありがとう(?:ございました|ございます)?|"
    r"ご視聴(?:いただき|頂き|くださり)?ありがとう|チャンネル登録(?:を)?(?:よろしく)?お願い|"
    r"(?:この動画|ビデオ)を?(?:見て(?:くれて|くださって|いただいて)?|ご覧(?:いただき|くださり|くださって)?)"
    r"(?:どうも|本当に|誠に)?ありがとう"
)


def is_non_dialogue_stage_tag(text: str) -> bool:
    """Detect ASR non-dialogue stage-direction labels (e.g. 笑い声, 拍手, 音楽, [笑])."""
    norm = normalize(text or "")
    return bool(norm and norm in NON_DIALOGUE_STAGE_TAGS)


@lru_cache(maxsize=1)
def japanese_relisten_catalog():
    return load_phrase_catalog("ja")


def whisper_stock_phrase(text):
    normalized = normalize(text)
    return (normalized in WHISPER_SILENCE_TEMPLATES
            or normalized in NON_DIALOGUE_STAGE_TAGS
            or bool(WHISPER_OUTRO_RE.search(normalized))
            or any(japanese_relisten_catalog().classify(text)))


def infer_tier(suggested: str = "", whisper: str = "", qwen: str = "", reason: str = "") -> str:
    """Classify a gap review candidate into disputed / agreed / low_confidence."""
    if suggested and suggested.strip():
        if not reason or reason in (READINGS_AGREE, SHORT_READINGS_AGREE):
            return TIER_AGREED
    if reason in LOW_CONFIDENCE_REASONS:
        return TIER_LOW_CONFIDENCE
    if (whisper and whisper.strip()) or (qwen and qwen.strip()):
        return TIER_DISPUTED
    return TIER_LOW_CONFIDENCE


class GapReviewCue(ASRDataSeg):
    def __init__(
        self,
        start,
        end,
        whisper="",
        qwen="",
        *,
        reason,
        agreement=None,
        suggested="",
        gap_id="",
        tier="",
        audio_hash="",
        audio_track="original",
        detector_version=DETECTOR_VERSION,
        signals=None,
        resolution="pending",
        linked_segment_id="",
        match_status="new",
        parent_gap_id="",
        merged_from_gap_ids=None,
    ):
        super().__init__(suggested, start, end, source_gap_id=gap_id)
        self.whisper_text = whisper
        self.qwen_text = qwen
        self.review_reason = reason
        self.agreement = agreement
        self.gap_id = gap_id
        self.tier = tier or infer_tier(
            suggested=suggested, whisper=whisper, qwen=qwen, reason=reason
        )
        self.audio_hash = audio_hash
        self.audio_track = audio_track
        self.detector_version = detector_version
        self.signals = dict(signals) if signals else {}
        self.resolution = resolution
        self.accepted_text = ""
        self.linked_segment_id = linked_segment_id
        self.match_status = match_status
        self.parent_gap_id = parent_gap_id
        self.merged_from_gap_ids = list(merged_from_gap_ids) if merged_from_gap_ids else []

    @classmethod
    def from_record(cls, record: dict):
        """Restore the scan evidence saved next to a subtitle file."""
        fields = ("gap_id", "tier", "agreement", "audio_hash", "audio_track", "detector_version",
                  "signals", "resolution", "linked_segment_id", "match_status", "parent_gap_id", "merged_from_gap_ids")
        cue = cls(record["start_ms"], record["end_ms"], record.get("whisper_text", ""), record.get("qwen_text", ""),
                  reason=record.get("review_reason", ""), suggested=record.get("suggested_text", ""),
                  **{key: record[key] for key in fields if key in record})
        cue.accepted_text = record.get("accepted_text", "")
        return cue

    def to_record(self) -> dict:
        return {
            "gap_id": self.gap_id,
            "start_ms": self.start_time,
            "end_ms": self.end_time,
            "start_ts": self._ms_to_srt_time(self.start_time),
            "end_ts": self._ms_to_srt_time(self.end_time),
            "tier": self.tier,
            "review_reason": self.review_reason,
            "suggested_text": self.text,
            "whisper_text": self.whisper_text,
            "qwen_text": self.qwen_text,
            "agreement": self.agreement,
            "audio_hash": self.audio_hash,
            "audio_track": self.audio_track,
            "detector_version": self.detector_version,
            "resolution": self.resolution,
            "accepted_text": self.accepted_text if self.resolution == "accepted" else "",
            "linked_segment_id": self.linked_segment_id,
            "match_status": self.match_status,
            "parent_gap_id": self.parent_gap_id,
            "merged_from_gap_ids": list(self.merged_from_gap_ids),
            "signals": dict(self.signals),
        }


def compare_readings(whisper, result):
    """LCS on hiragana readings. Keep short, ambiguous or stock replies for review."""
    qwen = result.get("text", "")
    if not whisper or not qwen:
        return None, "缺少一方听写"
    language = result.get("language", "").lower()
    if language and language not in ("ja", "jpn", "japanese", "日本語"):
        return None, "第二模型判为其他语言"
    if not language and not re.search(r"[ぁ-ゖァ-ヺ]", qwen) and normalize(qwen) != normalize(whisper):
        return None, "第二模型语言未确认"
    readings = [normalize(result[key]) for key in ("whisper_kana", "qwen_kana")]
    for raw, reading in zip((whisper, qwen), readings):
        if (COUNTING.search(normalize(raw)) or STOCK_READING.search(reading)
                or REPEAT_STEM_RE.search(reading)):
            return None, "疑似计数、套话或复读"
    # Dedicated exact 2-kana short-cue branch (e.g. くそ): requires both raw texts to be pure
    # Japanese script (never stripping unknown chars to manufacture 2 kana), exact 2-hiragana
    # reading agreement with 2 distinct kana, and zero backchannel/filler/stock/sound-effect risk.
    raw_w = normalize(whisper)
    raw_q = normalize(qwen)
    if (
        readings[0] == readings[1]
        and _TWO_HIRA_RE.fullmatch(readings[0])
        and len(set(readings[0])) == 2
        and raw_w
        and raw_q
        and _JA_SCRIPT_ONLY_RE.fullmatch(raw_w)
        and _JA_SCRIPT_ONLY_RE.fullmatch(raw_q)
        and readings[0] not in SHORT_BACKCHANNEL_READINGS
        and not PURE_FILLER_RE.fullmatch(readings[0])
        and not SOUND_EFFECT_RE.fullmatch(readings[0])
        and not SOUND_EFFECT_RE.fullmatch(raw_w)
        and not SOUND_EFFECT_RE.fullmatch(raw_q)
        and not whisper_stock_phrase(whisper)
        and not whisper_stock_phrase(qwen)
        and raw_q not in QWEN_SILENCE_STEMS
        and raw_w not in WHISPER_SILENCE_TEMPLATES
    ):
        return 1.0, SHORT_READINGS_AGREE
    short, long = sorted((re.sub(r"[^ぁ-ゖー]", "", s) for s in readings), key=len)
    if len(short) < 3 or len(long) > 2 * len(short):
        return None, "有效读音过短或长度悬殊"
    previous = [0] * (len(short) + 1)
    for char in long:
        current = [0]
        for i, other in enumerate(short, 1):
            current.append(previous[i - 1] + 1 if char == other else max(previous[i], current[-1]))
        previous = current
    matched = previous[-1]
    score = matched / len(short)
    if matched < 3 or score < .5 or matched / len(long) < .5:
        return score, "两模型读音有分歧"
    contiguous = SequenceMatcher(None, short, long, autojunk=False).find_longest_match().size
    folded_short = re.sub(r"[っー]", "", short)
    folded_long = re.sub(r"[っー]", "", long)
    if len(folded_short) >= 3 and len(folded_long) >= 3:
        folded_contiguous = SequenceMatcher(
            None, folded_short, folded_long, autojunk=False
        ).find_longest_match().size
        contiguous = max(contiguous, folded_contiguous)
    if score < .75 or matched / len(long) < .65 or contiguous < 3:
        return score, "部分读音相符，需试听"
    if readings[0] == readings[1]:
        return score, READINGS_AGREE
    # Matching the polite ending must not approve different nouns or names.
    for terms, other in ((result.get("whisper_terms", []), readings[1]),
                         (result.get("qwen_terms", []), readings[0])):
        if any(normalize(term) not in other for term in terms):
            return score, "实词读音有分歧"
    return score, READINGS_AGREE


def _is_stock_or_repeat_text(raw_text: str, kana_text: str, templates: set) -> bool:
    norm = normalize(raw_text)
    if not norm:
        return False
    if norm in templates:
        return True
    if COUNTING.search(norm):
        return True
    if kana_text:
        norm_kana = normalize(kana_text)
        if STOCK_READING.search(norm_kana) or REPEAT_STEM_RE.search(norm_kana):
            return True
    if STOCK_READING.search(norm) or REPEAT_STEM_RE.search(norm):
        return True
    if templates is WHISPER_SILENCE_TEMPLATES and WHISPER_OUTRO_RE.search(norm):
        return True
    if len(norm) <= 4 and PURE_FILLER_RE.fullmatch(norm):
        return True
    return False


def _assess_hallucination_risk(
    whisper: str,
    qwen: str,
    result: dict,
    *,
    compare_reason: str,
    compare_score=None,
    qwen_batch_counts: Counter,
    whisper_batch_counts: Counter,
    audio_metrics: dict,
    audio_track: str = "original",
):
    """Multi-evidence silence hallucination & candidate quality scoring.

    Agreement raises priority when supported by acoustic speech evidence, but
    never blindly overrides weak audio energy, shared stock/repeat risk, or
    non-speech sound effects. Raw outputs and signals are always preserved.
    """
    whisper_norm = normalize(whisper)
    qwen_norm = normalize(qwen)
    whisper_kana = (result or {}).get("whisper_kana", "")
    qwen_kana = (result or {}).get("qwen_kana", "")

    qwen_batch_count = qwen_batch_counts.get(qwen_norm, 0) if qwen_norm else 0
    whisper_batch_count = whisper_batch_counts.get(whisper_norm, 0) if whisper_norm else 0
    qwen_batch_repeat = bool(qwen_norm and len(qwen_norm) <= 8 and qwen_batch_count >= 3)
    whisper_batch_repeat = bool(whisper_norm and len(whisper_norm) <= 10 and whisper_batch_count >= 3)

    qwen_stock_hint = _is_stock_or_repeat_text(qwen, qwen_kana, QWEN_SILENCE_STEMS)
    whisper_stock_hint = _is_stock_or_repeat_text(whisper, whisper_kana, WHISPER_SILENCE_TEMPLATES)
    qwen_non_japanese = compare_reason in ("第二模型判为其他语言", "第二模型语言未确认")
    whisper_empty = not whisper_norm
    qwen_empty = not qwen_norm
    is_sound_effect = bool(
        (whisper_norm and SOUND_EFFECT_RE.fullmatch(whisper_norm))
        or (qwen_norm and SOUND_EFFECT_RE.fullmatch(qwen_norm))
    )

    raw_rms = float(audio_metrics.get("raw_rms", 0.0) or 0.0)
    rms_db = float(audio_metrics.get("rms_db", -99.0))
    voiced_ratio = float(audio_metrics.get("voiced_frame_ratio", 0.0) or 0.0)
    measured = "raw_rms" in audio_metrics
    low_audio_energy = measured and (rms_db < -38.0 or voiced_ratio < 0.25)
    very_low_audio_energy = measured and (rms_db < -42.0 or voiced_ratio < 0.15)

    whisper_substantive = bool(
        whisper_norm
        and len(whisper_norm) >= 3
        and not whisper_stock_hint
        and not whisper_batch_repeat
    )
    qwen_substantive = bool(
        qwen_norm
        and len(qwen_norm) >= 3
        and not qwen_stock_hint
        and not qwen_batch_repeat
        and not qwen_non_japanese
    )

    qwen_risk = 0
    if qwen_batch_repeat:
        qwen_risk += 2
    if qwen_stock_hint:
        qwen_risk += 1
    if qwen_non_japanese:
        qwen_risk += 1
    if qwen_empty:
        qwen_risk += 1

    whisper_risk = 0
    if whisper_stock_hint:
        whisper_risk += 2
    if whisper_batch_repeat:
        whisper_risk += 2
    if whisper_empty:
        whisper_risk += 1
    elif len(whisper_norm) <= 2:
        whisper_risk += 1

    audio_risk = 1 if low_audio_energy else 0
    risk_score = qwen_risk + whisper_risk + audio_risk

    quality_score = 0.0
    if raw_rms > 0.0:
        quality_score += 2.0 if not low_audio_energy else -1.5
    if audio_track == "both":
        quality_score += 1.5
    if whisper_substantive and qwen_substantive:
        quality_score += 2.0
    elif whisper_substantive or qwen_substantive:
        quality_score += 0.5
    if compare_score is not None:
        quality_score += float(compare_score) * 1.5
    if is_sound_effect:
        quality_score -= 1.0
    quality_score = round(quality_score - 0.8 * risk_score, 2)

    signals = {
        "base_reason": compare_reason,
        "risk_score": risk_score,
        "quality_score": quality_score,
        "qwen_batch_count": qwen_batch_count,
        "qwen_batch_repeat": qwen_batch_repeat,
        "qwen_stock_hint": qwen_stock_hint,
        "qwen_non_japanese": qwen_non_japanese,
        "whisper_batch_count": whisper_batch_count,
        "whisper_batch_repeat": whisper_batch_repeat,
        "whisper_stock_hint": whisper_stock_hint,
        "whisper_substantive": whisper_substantive,
        "qwen_substantive": qwen_substantive,
        "sound_effect_hint": is_sound_effect,
        "rms_db": rms_db,
        "peak_db": float(audio_metrics.get("peak_db", -99.0)),
        "voiced_frame_ratio": voiced_ratio,
        "low_audio_energy": low_audio_energy,
        "very_low_audio_energy": very_low_audio_energy,
    }

    if measured and raw_rms == 0.0:
        return TIER_LOW_CONFIDENCE, HALLUCINATION_REASON, signals
    if compare_reason == SHORT_READINGS_AGREE:
        any_short_risk = (
            whisper_stock_hint
            or qwen_stock_hint
            or whisper_batch_repeat
            or qwen_batch_repeat
            or is_sound_effect
            or qwen_non_japanese
            or whisper_empty
            or qwen_empty
        )
        if any_short_risk:
            signals["short_agreed_rejected"] = "risk_hint"
            return TIER_LOW_CONFIDENCE, RISKY_AGREED_REASON, signals
        if not measured or raw_rms <= 0.0:
            signals["short_agreed_rejected"] = "unmeasured"
            return TIER_LOW_CONFIDENCE, WEAK_AGREED_REASON, signals
        if rms_db >= -38.0 and voiced_ratio >= 0.50:
            signals["short_agreed"] = True
            signals["short_agreed_tier"] = "prefill"
            signals["short_agreed_reason"] = "exact_2kana_strong_audio"
            return TIER_AGREED, SHORT_READINGS_AGREE, signals
        if -40.0 <= rms_db < -38.0 and voiced_ratio >= 0.50:
            signals["short_agreed"] = True
            signals["short_agreed_tier"] = "audition_only"
            signals["short_agreed_reason"] = "exact_2kana_borderline_audio"
            return TIER_DISPUTED, SHORT_WEAK_AUDIO_REASON, signals
        signals["short_agreed_rejected"] = "weak_audio"
        return TIER_LOW_CONFIDENCE, WEAK_AGREED_REASON, signals
    if compare_reason == READINGS_AGREE:
        shared_risk = (
            (whisper_stock_hint and qwen_stock_hint)
            or (whisper_batch_repeat and qwen_batch_repeat)
            or (
                low_audio_energy
                and (whisper_stock_hint or qwen_stock_hint or whisper_batch_repeat or qwen_batch_repeat)
            )
        )
        if shared_risk:
            return TIER_LOW_CONFIDENCE, RISKY_AGREED_REASON, signals
        if low_audio_energy and (is_sound_effect or len(qwen_norm) <= 4):
            return TIER_LOW_CONFIDENCE, WEAK_AGREED_REASON, signals
        if very_low_audio_energy:
            return TIER_DISPUTED, "双模型一致但音频能量极弱，需试听", signals
        if raw_rms > 0.0 and is_sound_effect:
            return TIER_DISPUTED, "双模型一致但疑似音效/笑声，需试听", signals
        if raw_rms > 0.0 and whisper_stock_hint:
            return TIER_DISPUTED, "双模型一致但命中常见套话，需试听确认", signals
        return TIER_AGREED, compare_reason, signals

    if whisper_empty and qwen_empty:
        return TIER_LOW_CONFIDENCE, compare_reason, signals

    if compare_reason == "疑似计数、套话或复读":
        if whisper_substantive or qwen_substantive:
            return TIER_DISPUTED, "单侧疑似套话，另一侧有对白需试听", signals
        return TIER_LOW_CONFIDENCE, compare_reason, signals

    if not whisper_substantive and not qwen_substantive and risk_score >= 3:
        return TIER_LOW_CONFIDENCE, HALLUCINATION_REASON, signals

    # Single-sided short/noisy output paired with weak audio AND batch-repeated silence hallucination.
    # Never fold away a clean substantive sentence (e.g. quiet whisper) whose own side has zero risk.
    substantive_len = len(whisper_norm) if whisper_substantive else (len(qwen_norm) if qwen_substantive else 0)
    if (
        not (whisper_substantive and qwen_substantive)
        and substantive_len <= 4
        and low_audio_energy
        and risk_score >= 4
        and (qwen_batch_repeat or whisper_batch_repeat)
    ):
        return TIER_LOW_CONFIDENCE, HALLUCINATION_REASON, signals

    return TIER_DISPUTED, compare_reason, signals


def _write_clips(audio_path, folder, regions, *, min_decode_ms: int = MIN_DECODE_MS):
    clips = []
    with wave.open(str(audio_path), "rb") as audio:
        if not is_pcm16_mono(audio):
            raise ValueError("漏句复听需要 16 kHz 单声道 PCM")
        for index, item in enumerate(regions):
            check_cancelled()
            start, end = item.span if isinstance(item, GapRegion) else item
            if end - start < min_decode_ms:
                continue
            pcm = read_pcm16(audio, start, end)
            file = folder / f"gap-{index:05d}.wav"
            metrics = pcm16_metrics(pcm)
            write_pcm16(file, normalize_pcm16_bounded(pcm, target_peak=8192, max_gain=4, min_gain_to_apply=1))
            clips.append(dict(index=index, path=str(file), whisper="", metrics=metrics))
    return clips


def _read_whisper_json_cues(path: Path, bounds) -> list[ASRDataSeg] | None:
    def interval(item):
        if not isinstance(item, dict):
            return None
        start, end = item.get("start"), item.get("end")
        if not all(type(value) in (int, float) and math.isfinite(value) for value in (start, end)):
            return None
        return round(start * 1000), round(end * 1000)

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    segments = payload.get("segments") if isinstance(payload, dict) else None
    if not isinstance(segments, list):
        return None
    cues = []
    valid_output = not segments
    for item in segments:
        times = interval(item)
        if times is None or not 0 <= times[0] < times[1] or not isinstance(item.get("text"), str):
            continue
        valid_output = True
        start, end = times
        text = item.get("text")
        if bounds is not None and not (bounds[0] <= start < end <= bounds[1]):
            if whisper_stock_phrase(text) or looks_looping(text):
                continue
            words = item.get("words")
            inside = []
            for word in words if isinstance(words, list) else ():
                span = interval(word)
                if span is not None and bounds[0] <= span[0] < bounds[1] and span[0] <= span[1] <= bounds[1]:
                    inside.append((span, word.get("word", "")))
            timed = [(a, b) for (a, b), _ in inside if a < b]
            if not timed:
                continue
            start, end = min(a for a, _ in timed), max(b for _, b in timed)
            text = "".join(word for _, word in inside if isinstance(word, str))
        text = text.strip() if isinstance(text, str) else ""
        if text and not text.startswith(("【", "[", "(", "（")):
            cues.append(ASRDataSeg(text, start, end))
    return sorted(cues, key=lambda cue: cue.start_time) if valid_output else None


def _whisper_clips(engine, clips, progress):
    if not engine.repair_model:
        return
    batch = 256 if "audio [audio ...]" in engine.program_info.help_text else 1
    for offset in range(0, len(clips), batch):
        check_cancelled()
        group = clips[offset:offset + batch]
        paths = [entry["path"] for entry in group]
        cmd = engine._build_command(paths[0], repair_model=engine.repair_model, gap_review=True)
        at = cmd.index(paths[0])
        cmd[at:at + 1] = paths
        try:
            engine.last_gap_whisper_command = list(cmd)
        except Exception:
            pass
        if progress:
            progress(99, f"Whisper 原声复听 {offset + 1}–{offset + len(group)} / {len(clips)}")
        completed = True
        span_label = f"Whisper 原声复听 {offset + 1}–{offset + len(group)} / {len(clips)}"
        batch_timeout = min(1800, max(120, 60 * len(group)))
        try:
            with gpu_worker_slot(getattr(engine, "device", None) == "cuda"):
                run_process(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=worker_env(),
                    timeout=batch_timeout,
                    creationflags=HIDDEN,
                    check=True,
                    heartbeat=(
                        (lambda elapsed, lbl=span_label: progress(99, f"{lbl}（已耗时 {int(elapsed)} 秒）"))
                        if progress
                        else None
                    ),
                )
        except (OSError, subprocess.SubprocessError) as error:
            completed = False
            logger.warning("部分 Whisper 空档未能复听：%s", error)
        for entry in group:
            path = Path(entry["path"])
            bounds = entry.get("target_bounds")
            try:
                srt = path.with_suffix(".srt").read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError):
                srt = None
            parsed = ASRData.from_srt(srt, layout="仅原文").segments if srt else []
            bad_timing = any(cue.end_time <= cue.start_time for cue in parsed)
            json_cues = None
            if bounds is not None or not parsed or bad_timing:
                json_cues = _read_whisper_json_cues(path.with_suffix(".json"), bounds)
            words = json_cues or []
            if json_cues is None and srt is not None:
                words = engine._make_segments(srt)
            empty_srt = srt is not None and not srt.strip() and not getattr(engine, "_has_word_metadata", False)
            entry["whisper_decoded"] = bool(words) or (completed and (json_cues is not None or empty_srt))
            if bounds is not None:
                start, end = bounds
                words = [cue for cue in words if start <= cue.start_time < cue.end_time <= end]
            entry["whisper"] = "".join(cue.text.strip() for cue in words)
            if words:
                entry["bounds"] = (min(cue.start_time for cue in words), max(cue.end_time for cue in words))


def _qwen_clips(engine, clips, folder, progress):
    runner = QwenLocalRunner(model_dir=custom_model_root(engine.model_dir))
    if not runner.available or not clips:
        return {}

    def status(elapsed):
        if progress:
            progress(99, f"Qwen3-ASR 正在独立复听 {len(clips)} 段音频（{int(elapsed)} 秒）")

    return runner.run_manifest(
        clips,
        folder,
        timeout_base=90,
        timeout_per_clip=45,
        heartbeat=status,
    )


def review_japanese_gaps(
    engine,
    regions,
    progress,
    *,
    previous_records=None,
    audio_track: str = "original",
    detector_version: str = DETECTOR_VERSION,
    vad_seconds=None,
    min_decode_ms: int = MIN_DECODE_MS,
):
    total_start = time.perf_counter()
    previous_records = list(previous_records or ())
    audio_hash = ""
    audio_path = getattr(engine, "audio_path", None)
    if audio_path and Path(audio_path).is_file():
        audio_hash = audio_sha256(audio_path)

    prev_ids = set()
    for raw in previous_records or ():
        gid = raw.get("gap_id", "") if isinstance(raw, dict) else getattr(raw, "gap_id", "")
        if gid:
            prev_ids.add(gid)

    gap_regions = assign_gap_ids(
        regions,
        audio_hash=audio_hash,
        audio_track=audio_track,
        detector_version=detector_version,
        previous_records=previous_records,
    )
    reused_gap_id_count = sum(1 for r in gap_regions if r.gap_id in prev_ids)
    region_ids = {r.gap_id for r in gap_regions}
    old_stubs = {}
    for old in previous_records:
        if isinstance(old, dict):
            record = old
        elif isinstance(old, GapReviewCue):
            record = old.to_record()
        else:
            continue
        role = record.get("signals", {}).get("stub")
        if role and record.get("gap_id") not in region_ids and record.get("audio_hash") in ("", None, audio_hash):
            old_stubs[(record.get("parent_gap_id"), role)] = record

    rows = []
    tier_counts = {TIER_DISPUTED: 0, TIER_AGREED: 0, TIER_LOW_CONFIDENCE: 0}
    hallucination_demoted_count = 0

    with tempfile.TemporaryDirectory(prefix="caption-verify-", dir=app_temp_dir()) as temporary:
        folder = Path(temporary)
        t_clip0 = time.perf_counter()
        clips = _write_clips(engine.audio_path, folder, gap_regions, min_decode_ms=min_decode_ms)
        clip_write_seconds = time.perf_counter() - t_clip0

        t_w0 = time.perf_counter()
        _whisper_clips(engine, clips, progress)
        whisper_seconds = time.perf_counter() - t_w0

        t_q0 = time.perf_counter()
        second = _qwen_clips(engine, clips, folder, progress)
        qwen_seconds = time.perf_counter() - t_q0

        t_post0 = time.perf_counter()
        first = {clip["index"]: clip for clip in clips}
        qwen_batch_counts = Counter(
            normalize(res.get("text", ""))
            for res in second.values()
            if normalize(res.get("text", ""))
        )
        whisper_batch_counts = Counter(
            normalize(clip.get("whisper", ""))
            for clip in clips
            if normalize(clip.get("whisper", ""))
        )

        for i, region in enumerate(gap_regions):
            check_cancelled()
            start, end = region.start_ms, region.end_ms
            clip = first.get(i, {})
            whisper = clip.get("whisper", "")
            result = second.get(i)
            qwen_text = (result or {}).get("text", "")
            audio_metrics = clip.get("metrics") or {}
            base_signals = {
                "track_bounds": region.track_bounds,
                "detector_span": [start, end],
            }

            if i not in first:
                score, reason = None, "不足 1 秒，需试听"
                tier = TIER_LOW_CONFIDENCE
                signals = {**base_signals, "base_reason": reason, "duration_ms": end - start, "quality_score": -10.0}
            else:
                score, compare_reason = (None, "第二模型不可用")
                if result is not None:
                    score, compare_reason = compare_readings(whisper, result)
                tier, reason, risk_signals = _assess_hallucination_risk(
                    whisper,
                    qwen_text,
                    result,
                    compare_reason=compare_reason,
                    compare_score=score,
                    qwen_batch_counts=qwen_batch_counts,
                    whisper_batch_counts=whisper_batch_counts,
                    audio_metrics=audio_metrics,
                    audio_track=region.audio_track,
                )
                signals = {**base_signals, **risk_signals}
                if reason in (HALLUCINATION_REASON, WEAK_AGREED_REASON, RISKY_AGREED_REASON):
                    hallucination_demoted_count += 1

            begin, finish = start, end
            suggested = ""
            if tier == TIER_AGREED and reason in (READINGS_AGREE, SHORT_READINGS_AGREE):
                left, right = clip.get("bounds", (0, 0))
                begin, finish = start + max(0, left), min(end, start + right)
                if finish > begin:
                    suggested = whisper
                else:
                    begin, finish, reason = start, end, "复听时间未确认"
                    tier = TIER_DISPUTED

            cue = GapReviewCue(
                begin,
                finish,
                whisper,
                qwen_text,
                reason=reason,
                agreement=score,
                suggested=suggested,
                gap_id=region.gap_id,
                tier=tier,
                audio_hash=region.audio_hash,
                audio_track=region.audio_track,
                detector_version=region.detector_version,
                signals=signals,
                resolution=region.resolution,
                linked_segment_id=region.linked_segment_id,
                match_status=region.match_status,
                parent_gap_id=region.parent_gap_id,
                merged_from_gap_ids=region.merged_from_gap_ids,
            )
            region_rows = [cue]
            for role, left, right in (("prefix", start, begin), ("suffix", finish, end)):
                if right - left < 360:
                    continue
                old = old_stubs.get((region.gap_id, role), {})
                if old and min(right, old["end_ms"]) <= max(left, old["start_ms"]):
                    old = {}
                stub = GapReviewCue(
                    left,
                    right,
                    reason="需试听",
                    gap_id=old.get("gap_id") or new_gap_id(),
                    linked_segment_id=old.get("linked_segment_id", ""),
                    resolution=old.get("resolution", "pending"),
                    tier=TIER_LOW_CONFIDENCE,
                    audio_hash=region.audio_hash,
                    audio_track=region.audio_track,
                    detector_version=region.detector_version,
                    parent_gap_id=region.gap_id,
                    signals={"parent_gap_id": region.gap_id, "stub": role, "quality_score": -10.0},
                )
                region_rows.append(stub)
            rows.extend(sorted(region_rows, key=lambda row: row.start_time))
            for row in region_rows:
                tier_counts[row.tier] += 1
        postprocess_seconds = time.perf_counter() - t_post0

    total_seconds = time.perf_counter() - total_start
    stats = {
        "detector_version": detector_version,
        "audio_hash": audio_hash,
        "audio_track": audio_track,
        "repair_model": getattr(engine, "repair_model", None),
        "whisper_command": getattr(engine, "last_gap_whisper_command", None),
        "region_count": len(gap_regions),
        "decoded_count": len(clips),
        "row_count": len(rows),
        "tier_counts": tier_counts,
        "hallucination_demoted_count": hallucination_demoted_count,
        "reused_gap_id_count": reused_gap_id_count,
        "vad_seconds": round(float(vad_seconds), 4) if vad_seconds is not None else None,
        "clip_write_seconds": round(clip_write_seconds, 4),
        "whisper_seconds": round(whisper_seconds, 4),
        "qwen_seconds": round(qwen_seconds, 4),
        "postprocess_seconds": round(postprocess_seconds, 4),
        "total_seconds": round(total_seconds, 4),
        "total_with_vad_seconds": round(total_seconds + float(vad_seconds or 0.0), 4),
    }
    try:
        engine.last_gap_review_stats = stats
    except Exception:
        pass
    logger.info(
        "双模型漏句复听完成：regions=%d decoded=%d tiers=%s demoted=%d "
        "whisper=%.2fs qwen=%.2fs total=%.2fs",
        stats["region_count"],
        stats["decoded_count"],
        tier_counts,
        hallucination_demoted_count,
        whisper_seconds,
        qwen_seconds,
        total_seconds,
    )
    return rows
