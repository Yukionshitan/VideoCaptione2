"""Local Qwen re-listening with explicit Whisper and dual-model modes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import tempfile
from time import perf_counter
from typing import Callable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit
import wave

from app.config import MODEL_PATH
from app.core.bk_asr.audio_clips import (
    boost_pcm16_in_memory,
    extract_pcm16_clip,
    normalize_pcm16_bounded,
    pcm16_metrics,
    read_mono16_clip,
    read_pcm16,
    write_pcm16,
)
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.faster_whisper import FasterWhisperASR, clean_cjk_inline_spaces
from app.core.bk_asr.gap_verifier import (
    READINGS_AGREE,
    QWEN_SILENCE_STEMS,
    WHISPER_SILENCE_TEMPLATES,
    is_non_dialogue_stage_tag,
    whisper_stock_phrase,
    japanese_relisten_catalog,
    _qwen_clips,
    _whisper_clips,
    compare_readings,
)
from app.core.bk_asr.qwen_runner import preferred_qwen_dir as resolve_qwen_model_dir
from app.core.bk_asr.hallucination_audit import shares_verification_span
from app.core.bk_asr.hallucination_phrases import has_garbled_unicode, looks_looping, normalize
from app.core.bk_asr.relisten_groups import relisten_targets
from app.core.entities import TranscribeConfig
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("row_retranscriber")
# Cached relisten entries keep two layers. Model readings are acoustic evidence and
# stay valid. Context scores (fit / Chinese gloss) depend on the scoring prompt and
# on what context was sent, so they are reused only under the same signature.
RELISTEN_SCORING_VERSION = "relisten-scoring-v6"
# Read legacy results for inspection only. Never satisfy a fast request with a dual-model result.
QWEN_FAST_MODE = "qwen_fast_v1"
QWEN_SINGLE_MODE = "qwen_single_v1"
RELISTEN_DISPLAY_MODES = (
    QWEN_FAST_MODE, QWEN_SINGLE_MODE, QWEN_SINGLE_MODE + "_boost", "multipass_dual",
    "whisper_only", "whisper_only_boost", "multipass", "single_boost", "single",
)


def relisten_scoring_signature(
    request: dict, target_language: str = "", custom_prompt: str = "", *, subtitle_config=None,
) -> str:
    """Bind scores to the review context and scoring backend, not to API credentials."""
    prompt_slice = str(custom_prompt or "").strip()[:1200]
    model = str(getattr(subtitle_config, "llm_model", "") or "").strip() or "gpt-4o-mini"
    raw_endpoint = str(getattr(subtitle_config, "base_url", "") or "").strip()
    try:
        parsed = urlsplit(raw_endpoint)
        endpoint = (parsed.scheme.lower(), parsed.netloc.rsplit("@", 1)[-1].lower(), parsed.path.rstrip("/"))
    except ValueError:
        endpoint = ()
    basis = {
        "v": RELISTEN_SCORING_VERSION,
        "scorer": [model, endpoint],
        "lang": str(target_language or ""),
        "prompt": hashlib.sha256(prompt_slice.encode("utf-8")).hexdigest()[:16] if prompt_slice else "",
        "original_asr_text": str(request.get("original_asr_text") or ""),
        "current_text": str(request.get("current_text") or ""),
        "current_translation": str(request.get("current_translation") or ""),
        "before": [list(pair) for pair in request.get("before") or ()],
        "after": [list(pair) for pair in request.get("after") or ()],
        "source_unverified": bool(request.get("source_unverified")),
        "source_confirmed": bool(request.get("source_confirmed")),
    }
    digest = hashlib.sha256(json.dumps(basis, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return f"{RELISTEN_SCORING_VERSION}:{digest[:20]}"


def has_current_scoring(signature: str) -> bool:
    return str(signature or "").startswith(f"{RELISTEN_SCORING_VERSION}:")


def has_context_scores(entry) -> bool:
    """Return True when a relisten result carries any LLM-produced fit or Chinese gloss."""
    if isinstance(entry, MultiPassRowResult):
        return any(c.chinese_gloss or c.fit_note or c.context_fit for c in entry.candidates)
    return bool(getattr(entry, "chinese_gloss_map", None))


def missing_scored_candidates(entry, candidates: Sequence[str]) -> list[str]:
    """Find candidates that received no usable contextual result."""
    if isinstance(entry, MultiPassRowResult):
        covered = {
            c.text for c in entry.candidates
            if c.chinese_gloss.strip()
        }
    else:
        covered = {
            text for text, result in (entry.chinese_gloss_map or {}).items()
            if isinstance(result, dict) and str(result.get("chinese") or "").strip()
        }
    return [candidate for candidate in candidates if candidate not in covered]


def _saved_scoring_state(data: dict) -> Tuple[str, bool]:
    """Return ``(signature_to_keep, scores_still_valid)`` for a persisted relisten entry.

    Records written before scoring signatures existed (no ``scoring_signature`` key),
    records signed by an older scoring version, and records explicitly marked stale lose
    their scores. Readings are always kept.
    """
    signature = str(data.get("scoring_signature") or "")
    if data.get("stale_scoring") is True or "scoring_signature" not in data:
        return "", False
    if signature and not has_current_scoring(signature):
        return "", False
    return signature, True


_TRAILING_KANA_LOOP_RE = re.compile(r"([ぁ-ゖァ-ヺ])\1{7,}[、。,.!?！？…ー〜~\s]*$")
_JAPANESE_CHAR_RE = re.compile(r"[ぁ-ゖァ-ヺ一-龥]")
_KANJI_CHAR_RE = re.compile(r"[一-龥]")
_NEAR_SILENT_RMS_DB = -48.0
_NEAR_SILENT_VOICED_RATIO = 0.15
_QUIET_AUTO_BOOST_RMS_DB = -34.0
_QWEN_JA_LANGUAGES = frozenset({"", "auto", "自动", "ja", "jp", "jpn", "japanese", "日语", "日本語"})
_KATA_TO_HIRA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_GLOSSARY_MAPPING_LINE_RE = re.compile(r"^[\s\-*•・]*(.+?)\s*(?:->|→)\s*\S+")


def extract_glossary_source_terms(custom_prompt: str) -> Tuple[str, ...]:
    """Extract source-language glossary/proper-noun terms from `src -> tgt` prompt lines."""
    if not custom_prompt or not isinstance(custom_prompt, str):
        return ()
    seen: set[str] = set()
    terms: List[str] = []
    for raw_line in custom_prompt.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("【", "#")):
            continue
        match = _GLOSSARY_MAPPING_LINE_RE.match(line)
        if not match:
            continue
        left = match.group(1).strip()
        for part in re.split(r"[/／、,，|]+", left):
            token = part.strip(" 「」『』()（）\"'")
            norm = normalize(token)
            if len(norm) < 2 or len(norm) > 24:
                continue
            key = norm.translate(_KATA_TO_HIRA)
            if key not in seen:
                seen.add(key)
                terms.append(token)
    return tuple(terms)


def _dropped_protected_term(current_text: str, candidate_text: str, protected_terms: Sequence[str]) -> str:
    """Return the first project glossary term present in `current_text` but missing from `candidate_text`."""
    if not protected_terms:
        return ""
    cur_norm = normalize(current_text).translate(_KATA_TO_HIRA)
    cand_norm = normalize(candidate_text).translate(_KATA_TO_HIRA)
    if not cur_norm:
        return ""
    for term in protected_terms:
        term_norm = normalize(term).translate(_KATA_TO_HIRA)
        if len(term_norm) >= 2 and term_norm in cur_norm and term_norm not in cand_norm:
            return str(term).strip()
    return ""


def _is_near_silent_metrics(metrics: Optional[dict]) -> bool:
    if not isinstance(metrics, dict) or not metrics:
        return False
    return (
        float(metrics.get("rms_db", -99.0)) < _NEAR_SILENT_RMS_DB
        and float(metrics.get("voiced_frame_ratio", 0.0)) < _NEAR_SILENT_VOICED_RATIO
    )


def _is_spelling_variant_same_reading(current_text: str, candidate_text: str) -> bool:
    """True when candidate is only a kana/kanji/punctuation variant with identical reading.

    Protects semantic homophones with conflicting kanji (e.g. 呼んで vs 読んで, 前回 vs 全巻)
    and negations (はいれます vs はいれません).
    """
    cur_norm = normalize(current_text)
    cand_norm = normalize(candidate_text)
    if not cur_norm or not cand_norm:
        return False
    if cur_norm == cand_norm:
        return True
    if not (_JAPANESE_CHAR_RE.search(current_text or "") and _JAPANESE_CHAR_RE.search(candidate_text or "")):
        return False
    cur_kanji = set(_KANJI_CHAR_RE.findall(cur_norm))
    cand_kanji = set(_KANJI_CHAR_RE.findall(cand_norm))
    if not (cur_kanji <= cand_kanji or cand_kanji <= cur_kanji):
        return False
    from app.core.bk_asr.asr_verifier import _to_hiragana

    cur_hira = _to_hiragana(current_text)
    cand_hira = _to_hiragana(candidate_text)
    return bool(cur_hira) and cur_hira == cand_hira


def _is_hallucination_phrase(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    catalog = japanese_relisten_catalog()
    return any(catalog.classify(cleaned))


def _model_families(sources: Sequence[str]) -> set[str]:
    families: set[str] = set()
    for src in sources:
        low = str(src or "").lower()
        if "whisper" in low:
            families.add("whisper")
        elif "qwen" in low:
            families.add("qwen")
        elif low:
            families.add("other")
    return families


def _sanitize_trailing_kana_loop(text: str) -> str:
    """Collapse runaway trailing identical kana (>=8 repeats) after genuine speech prefix."""
    cleaned = clean_cjk_inline_spaces(text.strip()) if isinstance(text, str) else ""
    if not cleaned:
        return ""
    match = _TRAILING_KANA_LOOP_RE.search(cleaned)
    if not match:
        return cleaned
    prefix = cleaned[: match.start()]
    prefix_norm = normalize(prefix)
    kana = match.group(1)
    # Only collapse when there is genuine non-loop speech before the runaway kana tail.
    if len(prefix_norm) >= 4 and len(set(prefix_norm) - {kana}) >= 2:
        return f"{prefix}{kana * 3}…"
    return cleaned


@dataclass
class RowRetranscribeResult:
    row_index: int
    row_key: str
    start_ms: int
    end_ms: int
    current_text: str
    whisper_text: str = ""
    qwen_text: str = ""
    recommended_text: str = ""
    status_note: str = ""
    agreement: Optional[float] = None
    is_merged: bool = False
    source_rows: Tuple[int, ...] = ()
    audio_metrics: Optional[dict] = None
    chinese_gloss_map: Optional[dict] = None
    decode_succeeded: bool = True
    member_spans: tuple = ()
    baseline_text: str = ""
    unresolved_verification: bool = False
    scoring_signature: str = ""
    stale_scoring: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": "row",
            "scoring_signature": self.scoring_signature,
            "stale_scoring": self.stale_scoring,
            "unresolved_verification": self.unresolved_verification,
            "baseline_text": self.baseline_text,
            "decode_succeeded": self.decode_succeeded,
            "member_spans": list(self.member_spans),
            "row_index": int(self.row_index),
            "row_key": str(self.row_key),
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "current_text": str(self.current_text or ""),
            "whisper_text": str(self.whisper_text or ""),
            "qwen_text": str(self.qwen_text or ""),
            "recommended_text": str(self.recommended_text or ""),
            "status_note": str(self.status_note or ""),
            "agreement": self.agreement,
            "is_merged": bool(self.is_merged),
            "source_rows": [int(r) for r in self.source_rows],
            "audio_metrics": dict(self.audio_metrics) if isinstance(self.audio_metrics, dict) else None,
            "chinese_gloss_map": dict(self.chinese_gloss_map) if isinstance(self.chinese_gloss_map, dict) else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RowRetranscribeResult":
        current = str(data.get("current_text") or "")
        whisper = _sanitize_trailing_kana_loop(data.get("whisper_text"))
        qwen = _sanitize_trailing_kana_loop(data.get("qwen_text"))
        previous_note = str(data.get("status_note") or "")
        agreed = previous_note == "双模型读音相符" or (whisper and qwen and normalize(whisper) == normalize(qwen))
        agreement = READINGS_AGREE if agreed else "双模型重听结果不同"
        recommended, note = _choose_recommended(whisper, qwen, agreement, current)
        if recommended == (data.get("recommended_text") or "") and previous_note:
            note = previous_note
        signature, keep_scores = _saved_scoring_state(data)
        scored = keep_scores
        stale = not keep_scores and (bool(data.get("chinese_gloss_map")) or data.get("stale_scoring") is True)
        result = cls(
            scoring_signature=signature,
            stale_scoring=stale,
            unresolved_verification=data.get("unresolved_verification") is True,
            baseline_text=_sanitize_trailing_kana_loop(data.get("baseline_text") or data.get("recommended_text") or recommended),
            row_index=int(data.get("row_index", -1)),
            member_spans=tuple(tuple(v) for v in data.get("member_spans") or ()),
            row_key=str(data.get("row_key") or ""),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            current_text=current,
            whisper_text=whisper,
            qwen_text=qwen,
            recommended_text=recommended,
            status_note=note,
            decode_succeeded=data.get("decode_succeeded", bool(whisper or qwen)) is True,
            agreement=data.get("agreement"),
            is_merged=bool(data.get("is_merged", False)),
            source_rows=tuple(int(r) for r in (data.get("source_rows") or ())),
            audio_metrics=dict(data["audio_metrics"]) if isinstance(data.get("audio_metrics"), dict) else None,
            # Context scores from an older scoring prompt or another context are dropped.
            chinese_gloss_map=(
                dict(data["chinese_gloss_map"])
                if scored and isinstance(data.get("chinese_gloss_map"), dict)
                else None
            ),
        )

        return result.with_context_ranking()

    def with_context_ranking(self):
        mp = self.to_multipass_result()
        return replace(self, baseline_text=mp.baseline_text, recommended_text=mp.recommended_text,
                       status_note=mp.status_note)

    def to_multipass_result(self) -> "MultiPassRowResult":
        """Wrap a single-pass dual-model result as MultiPassRowResult for unified inspector display."""
        entries: List[Tuple[str, str]] = []
        if self.whisper_text:
            entries.append(("Whisper重听", self.whisper_text))
        if self.qwen_text:
            entries.append(("Qwen3-ASR重听", self.qwen_text))
        cands, best_text, note = _rank_multipass_candidates(entries, self.current_text)
        gmap = self.chinese_gloss_map if isinstance(self.chinese_gloss_map, dict) else {}
        gmap_by_norm = {}
        for k, v in gmap.items():
            if not isinstance(v, dict):
                continue
            norm_k = normalize(k)
            if norm_k:
                gmap_by_norm.setdefault(norm_k, v)
        for cand in cands:
            g = gmap.get(cand.text) or gmap_by_norm.get(normalize(cand.text))
            if isinstance(g, dict):
                cand.chinese_gloss = str(g.get("chinese") or "")
                cand.fit_note = str(g.get("note") or "")
                cand.fit = str(g.get("fit") or "")
        ranked = apply_multipass_context_ranking(MultiPassRowResult(
            scoring_signature=self.scoring_signature,
            stale_scoring=self.stale_scoring,
            unresolved_verification=self.unresolved_verification,
            baseline_text=self.baseline_text or self.recommended_text,
            row_index=self.row_index,
            row_key=self.row_key,
            start_ms=self.start_ms,
            end_ms=self.end_ms,
            current_text=self.current_text,
            candidates=cands,
            whisper_text=self.whisper_text,
            qwen_text=self.qwen_text,
            recommended_text=best_text,
            status_note=note if self.decode_succeeded else self.status_note,
            decode_succeeded=self.decode_succeeded,
            is_merged=self.is_merged,
            source_rows=self.source_rows,
            member_spans=self.member_spans,
            audio_metrics=self.audio_metrics,
        ))
        if (self.status_note and not self.status_note.startswith("需试听") and not ranked.needs_audition
                and ranked.recommended_text == self.recommended_text
                and not any(c.context_fit for c in cands)):
            return replace(ranked, status_note=self.status_note)
        return ranked


def relisten_span_key(
    start_ms: int,
    end_ms: int,
    current_text: str,
    *,
    is_merged: bool = False,
) -> str:
    """Stable content-bound key for caching re-listen results across dialog/app restarts."""
    tag = "merged" if is_merged else "row"
    return f"{tag}|{int(start_ms)}|{int(end_ms)}|{str(current_text or '').strip()}"


def _row_clip_bounds(start_ms: int, end_ms: int, pad_ms: int) -> Tuple[int, int]:
    clip_start = max(0, int(start_ms) - int(pad_ms))
    clip_end = max(clip_start + 400, int(end_ms) + int(pad_ms))
    dur_ms = clip_end - clip_start
    # Ensure clips are at least 1000 ms so ASR encoders don't underflow on very short cues.
    if dur_ms < 1000:
        extra = (1000 - dur_ms) // 2
        clip_start = max(0, clip_start - extra)
        clip_end = clip_start + 1000
    return clip_start, clip_end


def _extract_row_clip(
    media_path: str,
    start_ms: int,
    end_ms: int,
    output_wav: Path,
    *,
    pad_ms: int = 300,
    boost_audio: bool = False,
) -> dict:
    """Slice a standard mono clip, preserving the existing preview gain policy."""
    clip_start, clip_end = _row_clip_bounds(start_ms, end_ms, pad_ms)
    extract_pcm16_clip(media_path, clip_start, clip_end, output_wav, boost_audio=boost_audio,
                       fine_seek=True, runner=run_process)
    return _finish_row_clip(output_wav, boost_audio=boost_audio)


def _finish_row_clip(output_wav: Path, *, boost_audio: bool) -> dict:
    """Measure before applying the existing preview gain, including batched FFmpeg outputs."""
    if not output_wav.is_file():
        return {}
    with wave.open(str(output_wav), "rb") as clip:
        pcm = read_pcm16(clip)
        sample_rate = clip.getframerate()
    metrics = pcm16_metrics(pcm, sample_rate=sample_rate)
    metrics["clip_duration_ms"] = len(pcm) * 1000 // sample_rate
    if not boost_audio and not _is_near_silent_metrics(metrics):
        normalized = normalize_pcm16_bounded(pcm, target_peak=8192, max_gain=4, min_gain_to_apply=1)
        if normalized is not pcm:
            write_pcm16(output_wav, normalized, sample_rate=sample_rate)
    return metrics


def _build_whisper_engine(clip_path: str, config: Optional[TranscribeConfig]) -> Optional[FasterWhisperASR]:
    """Instantiate a local FasterWhisperASR handle for clip-only re-transcription."""
    if config is None:
        return None
    try:
        lang = config.transcribe_language or "ja"
        if lang.lower() in ("auto", "自动", ""):
            lang = "ja"
        raw_model = getattr(config, "faster_whisper_model", None)
        whisper_model = getattr(raw_model, "value", raw_model) or "large-v3"
        engine = FasterWhisperASR(
            audio_path=clip_path,
            faster_whisper_program=config.faster_whisper_program,
            whisper_model=str(whisper_model),
            model_dir=config.faster_whisper_model_dir or str(MODEL_PATH),
            language=lang,
            device=config.faster_whisper_device or "cuda",
            vad_filter=False,
            ff_mdx_kim2=False,
            need_word_time_stamp=False,
            use_cache=False,
        )
        if not engine.repair_model and engine.model_path:
            engine.repair_model = Path(engine.model_path).name.removeprefix("faster-whisper-")
        return engine
    except Exception as exc:
        check_cancelled()
        logger.warning("初始化 Whisper 重听引擎失败（将尝试使用第二模型）：%s", exc)
        return None


def _is_qwen_language_supported(config: Optional[TranscribeConfig]) -> bool:
    if config is None:
        return True
    lang = str(getattr(config, "transcribe_language", "") or "").strip().lower()
    return lang in _QWEN_JA_LANGUAGES


def _extract_fast_qwen_clip(
    media_path: str,
    start_ms: int,
    end_ms: int,
    output_wav: Path,
    *,
    pad_ms: int = 300,
    force_boost: bool = False,
) -> Tuple[dict, bool]:
    """Slice one mono16 clip directly from WAV when possible, applying in-memory loudness boost if quiet."""
    clip_start, clip_end = _row_clip_bounds(start_ms, end_ms, pad_ms)
    pcm = read_mono16_clip(media_path, clip_start, clip_end)
    if pcm is not None:
        sample_rate = 16000
        metrics = pcm16_metrics(pcm, sample_rate=sample_rate)
        metrics["clip_duration_ms"] = len(pcm) * 1000 // sample_rate
        near_silent = _is_near_silent_metrics(metrics)
        should_boost = (not near_silent) and (
            force_boost or float(metrics.get("rms_db", -99.0)) < _QUIET_AUTO_BOOST_RMS_DB
        )
        if should_boost:
            out_pcm = boost_pcm16_in_memory(pcm)
        elif not near_silent:
            out_pcm = normalize_pcm16_bounded(pcm, target_peak=8192, max_gain=4, min_gain_to_apply=1)
        else:
            out_pcm = pcm
        write_pcm16(output_wav, out_pcm, sample_rate=sample_rate)
        return metrics, should_boost

    metrics = _extract_row_clip(media_path, start_ms, end_ms, output_wav, pad_ms=pad_ms, boost_audio=False)
    near_silent = _is_near_silent_metrics(metrics)
    should_boost = (not near_silent) and (
        force_boost or float(metrics.get("rms_db", -99.0)) < _QUIET_AUTO_BOOST_RMS_DB
    )
    if should_boost and output_wav.is_file():
        with wave.open(str(output_wav), "rb") as clip:
            raw_pcm = read_pcm16(clip)
            sr = clip.getframerate()
        boosted = boost_pcm16_in_memory(raw_pcm)
        if boosted is not raw_pcm:
            write_pcm16(output_wav, boosted, sample_rate=sr)
    return metrics, should_boost


def require_fast_qwen(config: Optional[TranscribeConfig]):
    if not _is_qwen_language_supported(config):
        raise RuntimeError("千问快听仅支持日语。请检查源语言，或手动选择 Whisper 补听")
    model = resolve_qwen_model_dir(getattr(config, "faster_whisper_model_dir", None) or MODEL_PATH)
    if model is None:
        raise RuntimeError("未找到本地 Qwen3-ASR 模型。请安装千问，或手动选择 Whisper 补听")
    return model


def _resolve_clip_engines(
    clip_path: str,
    config: Optional[TranscribeConfig],
    *,
    whisper_only: bool = False,
):
    engine = _build_whisper_engine(clip_path, config)
    if whisper_only or not _is_qwen_language_supported(config):
        if engine is None or not engine.repair_model:
            raise RuntimeError("未找到可用的本地 Faster-Whisper 模型")
        return engine, None
    model_dir = getattr(engine, "model_dir", None) or getattr(config, "faster_whisper_model_dir", None) or MODEL_PATH
    qwen_model = resolve_qwen_model_dir(model_dir)
    if engine is None and qwen_model is None:
        raise RuntimeError("未检测到可用的本地重听模型（Faster-Whisper 或 Qwen3-ASR），请先在转录设置中配置本地模型")
    return engine, qwen_model


def _choose_recommended(
    whisper_text: str,
    qwen_text: str,
    compare_reason: str,
    current_text: str,
) -> Tuple[str, str]:
    w = _sanitize_trailing_kana_loop(whisper_text)
    q = _sanitize_trailing_kana_loop(qwen_text)
    if not w and not q:
        return "", "未识别到清晰人声，请点击「试听」人工确认"
    w_loop = looks_looping(w)
    q_loop = looks_looping(q)
    if w_loop or q_loop:
        for label, text, looping in (("Whisper", w, w_loop), ("Qwen3-ASR", q, q_loop)):
            if text and not looping and not _is_hallucination_phrase(text):
                return text, f"另一模型疑似复读循环，建议优先参考 {label}"
        return "", "重听候选存在复读风险，请试听原声确认"
    if w and not q:
        if _is_hallucination_phrase(w):
            return "", "仅 Whisper 识别出疑似套话/幻觉，请试听原声确认"
        return w, "仅 Whisper 有重听结果"
    if q and not w:
        if _is_hallucination_phrase(q):
            return "", "仅 Qwen3-ASR 识别出疑似套话/幻觉，请试听原声确认"
        return q, "仅 Qwen3-ASR 有重听结果"

    if compare_reason == READINGS_AGREE:
        return w, "双模型读音相符"

    if _is_hallucination_phrase(w) and _is_hallucination_phrase(q) and normalize(w) != normalize(q):
        return "", "两个模型给出了不同的疑似套话，请试听原声确认"
    if _is_hallucination_phrase(w) and not _is_hallucination_phrase(q):
        return q, "Whisper 疑似套话/幻觉，建议优先参考 Qwen3-ASR"
    if _is_hallucination_phrase(q) and not _is_hallucination_phrase(w):
        return w, "Qwen3-ASR 疑似套话/幻觉，建议优先参考 Whisper"

    # If Whisper repeated the exact same broken current text while Qwen heard something new, surface Qwen
    cur_norm = normalize(current_text)
    if cur_norm and normalize(w) == cur_norm and normalize(q) != cur_norm:
        return q, f"{compare_reason}（Whisper 与旧原文相同，可对比 Qwen3-ASR）"
    return w, f"{compare_reason}（建议试听对比）"


def retranscribe_subtitle_rows(
    media_path: str,
    rows_payload: Sequence[Tuple[int, str, int, int, str]],
    transcribe_config: Optional[TranscribeConfig] = None,
    progress: Optional[Callable[[int, str], None]] = None,
    *,
    pad_ms: int = 300,
    boost_audio: bool = False,
    include_merged: bool = True,
    targets_override=None,
    qwen_only: bool = True,
    whisper_only: bool = False,
) -> List[RowRetranscribeResult]:
    """Re-transcribe selected subtitle rows locally using Qwen3-ASR (fast default) or dual models.

    rows_payload items: (row_index, row_key, start_ms, end_ms, current_text)
    """
    if not media_path or not Path(media_path).is_file():
        raise FileNotFoundError("找不到原音视频文件，请先右键「关联原音视频」")
    if not rows_payload:
        return []

    check_cancelled()
    planned = targets_override if targets_override is not None else relisten_targets(rows_payload, include_merged, selective=qwen_only)
    targets = [t for t in planned if not t.get("audition_only")]
    deferred = [audition_placeholder(t, multipass=False)
                for t in planned if t.get("audition_only")]
    if not targets:
        return deferred

    results: List[RowRetranscribeResult] = []
    with tempfile.TemporaryDirectory(prefix="caption-row-relisten-", dir=app_temp_dir()) as tmp_dir:
        folder = Path(tmp_dir)
        extraction_start = perf_counter()
        clips: List[dict] = []
        total = len(targets)
        engine = None
        if whisper_only and qwen_only:
            raise ValueError("请只选择一种重听模式")
        qwen_model = require_fast_qwen(transcribe_config) if qwen_only else None
        for idx, target in enumerate(targets):
            check_cancelled()
            if progress:
                progress(10 + int(25 * idx / max(1, total)), f"正在提取第 {idx + 1}/{total} 段原声音频")
            wav_path = folder / f"row-{idx:04d}.wav"
            if qwen_only:
                metrics, _boosted = _extract_fast_qwen_clip(
                    media_path,
                    target["start_ms"],
                    target["end_ms"],
                    wav_path,
                    pad_ms=pad_ms,
                    force_boost=boost_audio,
                )
            else:
                metrics = _extract_row_clip(
                    media_path,
                    target["start_ms"],
                    target["end_ms"],
                    wav_path,
                    pad_ms=pad_ms,
                    boost_audio=boost_audio,
                )
            clips.append(
                {
                    "index": idx,
                    "path": str(wav_path),
                    "whisper": "",
                    "metrics": metrics,
                }
            )
            if idx == 0 and not qwen_only:
                engine, qwen_model = _resolve_clip_engines(
                    clips[0]["path"], transcribe_config, whisper_only=whisper_only
                )

        decode_start = perf_counter()
        if engine is not None and engine.repair_model:
            if progress:
                progress(40, f"Faster-Whisper ({engine.repair_model}) 正在重听 {total} 段原声…")
            _whisper_clips(engine, clips, progress)

        qwen_start = perf_counter()
        qwen_map = {}
        if qwen_model is not None:
            if progress:
                progress(70 if engine is not None else 45, f"Qwen3-ASR 正在独立复听 {total} 段原声…")
            qwen_map = _qwen_clips(SimpleNamespace(model_dir=qwen_model), clips, folder, progress)
        logger.info(
            "重听统计 targets=%d clips=%d extract=%.2fs whisper_inputs=%d whisper=%.2fs qwen_inputs=%d qwen=%.2fs",
            len(targets), len(clips), decode_start - extraction_start,
            len(clips) if engine is not None and engine.repair_model else 0, qwen_start - decode_start,
            len(clips) if qwen_model is not None else 0, perf_counter() - qwen_start,
        )

        for idx, target in enumerate(targets):
            check_cancelled()
            clip = clips[idx]
            w_text = (clip.get("whisper") or "").strip()
            q_entry = qwen_map.get(idx)
            q_decoded = isinstance(q_entry, dict) and isinstance(q_entry.get("text"), str)
            q_text = q_entry["text"].strip() if q_decoded else ""
            decoded = bool(clip.get("whisper_decoded") or w_text or q_decoded)

            score = None
            compare_reason = "第二模型未启用"
            if q_decoded and engine is not None:
                score, compare_reason = compare_readings(w_text, q_entry)
            elif q_decoded and engine is None:
                compare_reason = "千问快听（对照当前字幕）"

            if q_decoded and engine is None and q_text:
                q_clean = _sanitize_trailing_kana_loop(q_text)
                if _is_spelling_variant_same_reading(target["current_text"], q_clean):
                    recommended, status_note = "", "千问复听与当前字幕一致，建议保留原文"
                elif looks_looping(q_clean) or _is_hallucination_phrase(q_clean):
                    recommended, status_note = "", "千问重听疑似复读或套话，请试听原声确认"
                else:
                    recommended, status_note = q_clean, "千问快听发现新候选（可对比原字幕或试听）"
            else:
                recommended, status_note = _choose_recommended(
                    w_text, q_text, compare_reason, target["current_text"]
                )
            results.append(
                RowRetranscribeResult(
                    row_index=target["row_index"],
                    row_key=target["row_key"],
                    start_ms=target["start_ms"],
                    end_ms=target["end_ms"],
                    current_text=target["current_text"],
                    whisper_text=_sanitize_trailing_kana_loop(w_text),
                    qwen_text=_sanitize_trailing_kana_loop(q_text),
                    recommended_text=recommended,
                    status_note=status_note if decoded else "该行重听失败，请检查本地模型后重试",
                    decode_succeeded=decoded,
                    agreement=score,
                    is_merged=target["is_merged"],
                    source_rows=target["source_rows"],
                    member_spans=tuple(target.get("member_spans", ())),
                    audio_metrics=clip.get("metrics"),
                )
            )

    if results and not any(item.decode_succeeded for item in results):
        raise RuntimeError("本地模型未完成重听，请检查日志和模型配置后重试")
    if progress:
        progress(100, f"重听完成，共 {len(results)} 项结果")
    return results + deferred


@dataclass
class MultiPassCandidate:
    """One deduplicated recognition candidate produced by multi-pass local re-listening."""

    text: str
    sources: List[str] = field(default_factory=list)
    matches_rejected: bool = False
    is_looping: bool = False
    chinese_gloss: str = ""
    fit_note: str = ""
    fit: str = ""

    @property
    def context_fit(self):
        if self.fit in ("good", "possible", "unlikely"):
            return self.fit
        prefix = self.fit_note.split(" · ", 1)[0]
        return {"契合剧情": "good", "可能": "possible", "不太通顺/疑幻觉": "unlikely"}.get(prefix, "")

    @property
    def risky(self):
        return (
            self.context_fit == "unlikely"
            or self.is_looping
            or is_non_dialogue_stage_tag(self.text)
            or _single_model_stock(self)
        )

    @property
    def reusable_gloss(self):
        if self.risky:
            return ""
        if re.search(r"[ぁ-ゖァ-ヺーヽヾゝゞｦ-ﾝ]", self.chinese_gloss):
            return ""
        return self.chinese_gloss.strip()

    @property
    def source_label(self) -> str:
        return " + ".join(self.sources) if self.sources else "本地重听"

    @property
    def both_models(self) -> bool:
        return {"whisper", "qwen"} <= _model_families(self.sources)

    def to_dict(self) -> dict:
        return {
            "text": str(self.text or ""),
            "sources": [str(s) for s in self.sources],
            "matches_rejected": bool(self.matches_rejected),
            "is_looping": bool(self.is_looping),
            "chinese_gloss": str(self.chinese_gloss or ""),
            "fit_note": str(self.fit_note or ""),
            "fit": self.context_fit,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultiPassCandidate":
        return cls(
            text=str(data.get("text") or ""),
            sources=[str(s) for s in (data.get("sources") or ())],
            matches_rejected=bool(data.get("matches_rejected", False)),
            is_looping=bool(data.get("is_looping", False)),
            chinese_gloss=str(data.get("chinese_gloss") or ""),
            fit_note=str(data.get("fit_note") or ""),
            fit=str(data.get("fit") or ""),
        )


@dataclass
class MultiPassRowResult:
    """Aggregated multi-pass (standard + boosted + widened window) re-listen results for one row/span."""

    row_index: int
    row_key: str
    start_ms: int
    end_ms: int
    current_text: str
    candidates: List[MultiPassCandidate] = field(default_factory=list)
    whisper_text: str = ""
    qwen_text: str = ""
    recommended_text: str = ""
    status_note: str = ""
    is_merged: bool = False
    source_rows: Tuple[int, ...] = ()
    audio_metrics: Optional[dict] = None
    decode_succeeded: bool = True
    member_spans: tuple = ()
    baseline_text: str = ""
    needs_audition: bool = False
    unresolved_verification: bool = False
    scoring_signature: str = ""
    # Saved context scores were dropped as outdated; recommend nothing unheard until re-scored.
    stale_scoring: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": "multipass",
            "scoring_signature": self.scoring_signature,
            "stale_scoring": self.stale_scoring,
            "unresolved_verification": self.unresolved_verification,
            "baseline_text": self.baseline_text,
            "needs_audition": self.needs_audition,
            "decode_succeeded": self.decode_succeeded,
            "member_spans": list(self.member_spans),
            "row_index": int(self.row_index),
            "row_key": str(self.row_key),
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "current_text": str(self.current_text or ""),
            "candidates": [c.to_dict() for c in self.candidates],
            "whisper_text": str(self.whisper_text or ""),
            "qwen_text": str(self.qwen_text or ""),
            "recommended_text": str(self.recommended_text or ""),
            "status_note": str(self.status_note or ""),
            "is_merged": bool(self.is_merged),
            "source_rows": [int(r) for r in self.source_rows],
            "audio_metrics": dict(self.audio_metrics) if isinstance(self.audio_metrics, dict) else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultiPassRowResult":
        current = str(data.get("current_text") or "")
        whisper = _sanitize_trailing_kana_loop(data.get("whisper_text"))
        qwen = _sanitize_trailing_kana_loop(data.get("qwen_text"))
        # Model readings are evidence. Flags, order and recommendations are derived
        # and may have been produced by older loop detectors.
        saved = [MultiPassCandidate.from_dict(c) for c in data.get("candidates") or ()
                 if isinstance(c, dict) and isinstance(c.get("text"), str) and c["text"].strip()]
        readings = [(source, c.text) for c in saved for source in (c.sources or ["本地重听"])]
        cands, recommended, note = _rank_multipass_candidates(
            readings or [("Whisper重听", whisper), ("Qwen3-ASR重听", qwen)], current,
        )
        signature, keep_scores = _saved_scoring_state(data)
        stale = not keep_scores and any(c.chinese_gloss or c.fit_note or c.fit for c in saved)
        by_text = {}
        by_norm = {}
        rejected_cleaned = set()
        for c in saved:
            # Readings are reused; fits and glosses only while their scoring is still valid.
            if not keep_scores or not (c.chinese_gloss or c.fit_note or c.fit):
                continue
            if c.context_fit == "unlikely":
                rejected_cleaned.add(normalize(_sanitize_trailing_kana_loop(c.text)))
            by_text[c.text] = c
            # Only preserve cached gloss across spacing/punctuation cleanup (same normalized text),
            # never reuse a stale gloss whose source had a 90x trailing kana loop truncated away.
            norm_key = normalize(c.text)
            if norm_key:
                by_norm.setdefault(norm_key, c)
        for cand in cands:
            src = by_text.get(cand.text) or by_norm.get(normalize(cand.text))
            if src is not None:
                cand.chinese_gloss = src.chinese_gloss
                cand.fit_note = src.fit_note
                cand.fit = src.context_fit
            elif normalize(cand.text) in rejected_cleaned:
                cand.fit = "unlikely"
        return apply_multipass_context_ranking(cls(
            scoring_signature=signature,
            stale_scoring=stale or (data.get("stale_scoring") is True and not keep_scores),
            unresolved_verification=data.get("unresolved_verification") is True,
            row_index=int(data.get("row_index", -1)),
            member_spans=tuple(tuple(v) for v in data.get("member_spans") or ()),
            row_key=str(data.get("row_key") or ""),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            current_text=current,
            baseline_text=_sanitize_trailing_kana_loop(data.get("baseline_text") or data.get("recommended_text") or recommended),
            candidates=cands,
            whisper_text=whisper,
            qwen_text=qwen,
            recommended_text=recommended,
            status_note=note if cands else str(data.get("status_note") or note),
            decode_succeeded=data.get("decode_succeeded", bool(cands)) is True,
            is_merged=bool(data.get("is_merged", False)),
            source_rows=tuple(int(r) for r in (data.get("source_rows") or ())),
            audio_metrics=dict(data["audio_metrics"]) if isinstance(data.get("audio_metrics"), dict) else None,
        ))

    def candidate_for(self, text):
        key = normalize(text)
        return next((c for c in self.candidates if key and normalize(c.text) == key), None)

    def texts_for_context(self):
        candidates = [c for c in self.candidates if c.text and not c.is_looping]
        selected = candidates[:5]
        # When an edge variant competes with a corroborated original, grade both
        # within the same five slots, even if the original was sorted last.
        original = next((c for c in candidates[5:] if c.matches_rejected and c.both_models), None)
        if original:
            variant = next((c for c in selected if not c.both_models
                            and _minor_boundary_edit(original.text, c.text)), None)
            if variant:
                selected[-2 if variant is selected[-1] else -1] = original
        return [c.text for c in selected]

    def choice_record(self, text, *, explicit):
        candidate = self.candidate_for(text)
        candidate_risky = bool(candidate.risky) if candidate is not None else False
        return {
            "text": text,
            "explicit": bool(explicit),
            "high_risk": bool(self.needs_audition or candidate_risky),
        }

    def to_row_result(self) -> RowRetranscribeResult:
        """Convert to `RowRetranscribeResult` for seamless display in `RowRetranscribeDialog`."""
        return RowRetranscribeResult(
            scoring_signature=self.scoring_signature,
            stale_scoring=self.stale_scoring,
            unresolved_verification=self.unresolved_verification,
            row_index=self.row_index,
            row_key=self.row_key,
            start_ms=self.start_ms,
            end_ms=self.end_ms,
            current_text=self.current_text,
            whisper_text=self.whisper_text,
            qwen_text=self.qwen_text,
            recommended_text=self.recommended_text,
            status_note=self.status_note,
            decode_succeeded=self.decode_succeeded,
            agreement=None,
            is_merged=self.is_merged,
            source_rows=self.source_rows,
            member_spans=self.member_spans,
            audio_metrics=self.audio_metrics,
        )


def _single_model_stock(candidate):
    norm = normalize(candidate.text)
    # Legacy wide-only readings have no parent segment in their cache. Even a
    # second untimed wide reading cannot locate a template fragment in this row.
    wide_only = bool(candidate.sources) and all("扩窗" in src for src in candidate.sources)
    if wide_only and len(norm) >= 2 and any(
        phrase != norm and (phrase.startswith(norm) or phrase.endswith(norm))
        for phrase in WHISPER_SILENCE_TEMPLATES
    ):
        return True
    families = _model_families(candidate.sources)
    if {"whisper", "qwen"} <= families:
        return False
    if "whisper" in families:
        return whisper_stock_phrase(candidate.text)
    return _is_hallucination_phrase(candidate.text) or ("qwen" in families and norm in QWEN_SILENCE_STEMS)


def _candidate_priority(c):
    fit_order = {"good": 0, "possible": 1, "": 2, "unlikely": 3}
    return (c.is_looping, _single_model_stock(c), c.matches_rejected,
            fit_order[c.context_fit], -len(_model_families(c.sources)), -len(c.sources))


def audition_placeholder(target, *, multipass):
    fields = {k: v for k, v in target.items() if k != "audition_only"}
    fields.update(decode_succeeded=False, status_note="需试听：此碎行随相邻整段重听，可单独编辑")
    if multipass:
        return MultiPassRowResult(**fields, needs_audition=True)
    return RowRetranscribeResult(**fields)


def with_verification_spans(result, spans):
    """Re-evaluate saved and live readings against the current project's ASR decisions."""
    if spans is None:
        return result
    members = result.member_spans or ((result.start_ms, result.end_ms),)
    # A split cue inherits its parent's issue. Contact or a small edge overlap
    # with the next cue does not qualify. Ignore gaps between merged members.
    pending = any(
        shares_verification_span(start, end, left, right)
        for start, end in members if end > start for left, right in spans
    )
    if result.unresolved_verification == pending:
        return result
    result = replace(result, unresolved_verification=pending)
    if isinstance(result, RowRetranscribeResult):
        return result.with_context_ranking()
    return apply_multipass_context_ranking(result)


def _minor_boundary_edit(current, proposed):
    old, new = normalize(current), normalize(proposed)
    length = max(len(old), len(new))
    if old == new or abs(len(old) - len(new)) > 2:
        return False
    # At most two edge characters differ and at least 80% is one unchanged block.
    common = SequenceMatcher(None, old, new, autojunk=False).find_longest_match().size
    return common >= 4 and length - common <= 2 and common * 5 >= length * 4


def _is_corrupted_or_non_dialogue_original(text: str) -> bool:
    """True when the original ASR text is already a hallucination, loop, digit/Latin noise, or panting."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    if _is_hallucination_phrase(cleaned) or looks_looping(cleaned) or has_garbled_unicode(cleaned):
        return True
    norm = normalize(cleaned)
    if not norm:
        return True
    # Pure/mostly digits (e.g. `40404040`, `3637383940`)
    digits = sum(1 for ch in norm if ch.isdigit())
    if digits >= 4 and digits * 10 >= len(norm) * 6:
        return True
    # Predominantly Latin/English noise replacing Japanese speech (e.g. `I don't know what to do`, `bridge mapris`)
    latin = sum(1 for ch in norm if "a" <= ch <= "z")
    ja = len(_JAPANESE_CHAR_RE.findall(norm))
    if latin >= 6 and latin >= ja:
        return True
    # Repeated panting/moaning fragments (e.g. `はーあはーあはーあ`)
    if re.fullmatch(r"[あぁいぃうぅえぇおぉはふっんー]+", norm) and len(set(norm)) <= 4:
        return True
    return False


def _general_audition_reason(
    result,
    best,
    ranked,
    *,
    dual_support: bool,
    protected_terms: Sequence[str] = (),
):
    """Safety guardrails preventing risky auto-checked replacements on ANY row."""
    from app.core.subtitle_processor.subtitle_cleaner import is_nonverbal

    cur_norm = normalize(result.current_text)
    best_norm = normalize(best.text)
    # Never auto-overwrite a row containing a project glossary proper noun/term with a candidate that drops it
    # (e.g. `おとは様こんにちは` -> `お父様、こんにちは。`).
    dropped_term = _dropped_protected_term(result.current_text, best.text, protected_terms)
    if dropped_term and not _is_corrupted_or_non_dialogue_original(result.current_text):
        return f"旧原文命中项目专名「{dropped_term}」，替换可能误伤专名"

    # Never auto-collapse substantive dialogue into a short nonverbal grunt/single char
    # (unless the original itself was already a hallucination/loop/digit/Latin/panting artifact).
    if (
        len(cur_norm) >= 5
        and not is_nonverbal(result.current_text)
        and not _is_corrupted_or_non_dialogue_original(result.current_text)
        and (is_nonverbal(best.text) or len(best_norm) <= 2)
    ):
        return "候选将完整对白压缩为极短拟声或单字"

    if dual_support:
        return ""

    if result.end_ms - result.start_ms >= 10_000:
        return "单模型候选覆盖至少 10 秒"

    def sentence_count(value):
        return sum(bool(normalize(s)) for s in re.split(r"[。.!?！？…\n]+", value))

    if (
        len(best_norm) >= max(12, 2 * len(cur_norm))
        and sentence_count(best.text) >= max(2, sentence_count(result.current_text) + 1)
    ):
        return "单模型将短原文扩写成了多句"

    # Wide-window-only single-model candidate without narrow-window support often bleeds neighbor dialogue
    # or clips edge words. Require audition unless it is clearly corroborated and non-divergent.
    if best.sources and all("扩窗" in str(src) for src in best.sources):
        has_competing_narrow_novel = any(
            c is not best
            and not c.matches_rejected
            and not c.is_looping
            and not _single_model_stock(c)
            and any("扩窗" not in str(s) for s in c.sources)
            for c in ranked
        )
        is_truncated_sub = bool(cur_norm and best_norm and len(best_norm) < len(cur_norm) and best_norm in cur_norm)
        is_bleed_rewrite = False
        if cur_norm and best_norm and SequenceMatcher(None, cur_norm, best_norm, autojunk=False).ratio() < 0.25:
            from app.core.bk_asr.asr_verifier import compute_kana_similarity

            if (compute_kana_similarity(cur_norm, best_norm) or 0.0) < 0.30:
                is_bleed_rewrite = True
        if (
            best.context_fit != "good"
            or has_competing_narrow_novel
            or is_nonverbal(best.text)
            or len(best_norm) <= 2
            or is_truncated_sub
            or is_bleed_rewrite
        ):
            return "仅扩窗通道命中且缺少窄窗支持，可能混入邻句"

    other = {"whisper", "qwen"} - _model_families(best.sources)
    if other:
        other_novel = [
            normalize(c.text)
            for c in ranked
            if not c.matches_rejected
            and other.intersection(_model_families(c.sources))
            and not c.is_looping
            and not _single_model_stock(c)
        ]
        if (
            len(best_norm) >= 4
            and other_novel
            and all(SequenceMatcher(None, best_norm, alt, autojunk=False).ratio() < 0.4 for alt in other_novel)
        ):
            from app.core.bk_asr.asr_verifier import compute_kana_similarity

            if all((compute_kana_similarity(best_norm, alt) or 0) < 0.55 for alt in other_novel):
                return "两种模型的重听读数差异较大"

        # If the other model family corroborated the original text, require strong context_fit to override it.
        other_kept_original = any(
            c.matches_rejected
            and not c.is_looping
            and other.intersection(_model_families(c.sources))
            for c in ranked
        )
        if other_kept_original and best.context_fit != "good":
            return "另一模型支持旧原文，新候选缺少明确语境支持"

    return ""


def _unresolved_audition_reason(result, best, ranked):
    if best.context_fit != "good":
        return "新候选缺少独立模型和语境支持"
    if result.end_ms - result.start_ms >= 10_000:
        return "单模型候选覆盖至少 10 秒"
    def sentence_count(value):
        return sum(bool(normalize(s)) for s in re.split(r"[。.!?！？…\n]+", value))

    text = normalize(best.text)
    if (len(text) >= max(12, 2 * len(normalize(result.current_text)))
            and sentence_count(best.text) >= max(2, sentence_count(result.current_text) + 1)):
        return "单模型将短原文扩写成了多句"
    other = {"whisper", "qwen"} - _model_families(best.sources)
    alternatives = [normalize(c.text) for c in ranked
                    if other.intersection(_model_families(c.sources)) and not c.is_looping and not _single_model_stock(c)]
    if (len(text) >= 4 and alternatives
            and all(SequenceMatcher(None, text, alt, autojunk=False).ratio() < 0.4 for alt in alternatives)):
        # Allow phonetic agreement across kana and kanji before flagging a disagreement.
        from app.core.bk_asr.asr_verifier import compute_kana_similarity
        if all((compute_kana_similarity(text, alt) or 0) < 0.55 for alt in alternatives):
            return "两种模型的读数差异较大"
    return ""


def long_span_dialogue(result):
    """Find substantive readings that a short interjection could obscure."""
    from app.core.subtitle_processor.subtitle_cleaner import is_nonverbal

    if not result.decode_succeeded or result.end_ms - result.start_ms < 7000:
        return []
    return [
        c for c in result.candidates
        if not c.risky and not c.matches_rejected and len(normalize(c.text)) >= 8
        and not is_nonverbal(c.text)
        and not (c.sources and all("扩窗" in s for s in c.sources))
    ]


def apply_multipass_context_ranking(result, *, protected_terms: Sequence[str] = ()):
    """Apply the same recommendation policy to live results and restored evidence."""
    normalized_cands = []
    for c in result.candidates:
        if not c.matches_rejected and _is_spelling_variant_same_reading(result.current_text, c.text):
            c = replace(c, matches_rejected=True)
        normalized_cands.append(c)
    ranked = sorted(normalized_cands, key=_candidate_priority)
    # Repeated passes of the same model are not evidence that a one-syllable
    # response accounts for an entire long interval. Never auto-adopt the expansion.
    dialogue = (long_span_dialogue(replace(result, candidates=ranked))
                if any(len(normalize(c.text)) <= 2 and not c.is_looping for c in ranked) else [])
    if dialogue:
        ranked.sort(key=lambda c: c not in dialogue)
    baseline = result.baseline_text or result.recommended_text
    original = next((c for c in ranked if normalize(c.text) == normalize(baseline)), None)
    withdrawn = original is not None and original.context_fit == "unlikely"
    eligible = [c for c in ranked if not c.is_looping and not c.matches_rejected
                and not _single_model_stock(c) and c.context_fit != "unlikely"]
    if not result.decode_succeeded:
        eligible = []
    best = next((c for c in eligible if not withdrawn or c.context_fit == "good"), None)
    dual_support = best is not None and best.both_models
    audition = best is None or (withdrawn and not dual_support)
    note = result.status_note
    if best and result.stale_scoring:
        # Old scores were dropped. Readings stay listed, but nothing is recommended
        # until they are scored again under the current context or heard.
        best = None
        audition = True
        note = "需试听：保存的语境评分已过期（评分规则或上下文已变），读数仍可用，请重新评分或试听确认"
    elif dialogue:
        audition = True
        note = "需试听：长时段内短音与完整对白候选冲突，请听完整片段"
        if best not in dialogue:
            best = None
    elif (best and not dual_support
            and any(c.matches_rejected and not c.is_looping and c.context_fit == "good" and c.both_models
                    for c in ranked)
            and _minor_boundary_edit(result.current_text, best.text)):
        best = None
        audition = True
        note = "建议保留旧文：两种模型均支持原文，新候选仅改动首尾，可试听后手动选择"
    elif (best and result.unresolved_verification and not dual_support
          and (reason := _unresolved_audition_reason(result, best, ranked))):
        audition = True
        note = f"需试听：原始识别核验未决，{reason}"
    elif best and (reason := _general_audition_reason(
        result, best, ranked, dual_support=dual_support, protected_terms=protected_terms
    )):
        audition = True
        note = f"需试听：{reason}"
    elif best and audition:
        note = "需试听：原推荐已撤回，置顶候选仅有单模型支持"
    elif best:
        note = f"多路重听找到 {len(eligible)} 个新候选（优先：{best.source_label}）"
    elif any(c.matches_rejected and c.context_fit == "good" for c in ranked):
        note = "需试听：旧原文更契合语境，可试听后保留"
    elif withdrawn or any(c.context_fit == "unlikely" for c in ranked):
        note = "需试听：已撤回可疑推荐"

    def family_text(family):
        if not result.decode_succeeded:
            return ""
        # A withdrawn reading can still be heard, compared and explicitly selected.
        for pool in (eligible, ranked):
            for c in pool:
                if not c.is_looping and family in _model_families(c.sources):
                    return c.text
        return ""

    return replace(result, candidates=ranked, baseline_text=baseline,
                   recommended_text=best.text if best else "", needs_audition=audition,
                   status_note=note, whisper_text=family_text("whisper"), qwen_text=family_text("qwen"))


def _rank_multipass_candidates(
    raw_entries: Sequence[Tuple[str, str]],
    current_text: str,
) -> Tuple[List[MultiPassCandidate], str, str]:
    """Deduplicate, demote exact matches to rejected `current_text`, and pick best novel candidate."""
    cur_norm = normalize(current_text)
    by_norm: dict[str, MultiPassCandidate] = {}

    for label, text in raw_entries:
        cleaned = _sanitize_trailing_kana_loop(text)
        if not cleaned:
            continue
        key = normalize(cleaned) or cleaned
        existing = by_norm.get(key)
        if existing is None:
            cand = MultiPassCandidate(
                text=cleaned,
                sources=[label],
                matches_rejected=bool(
                    cur_norm and (key == cur_norm or _is_spelling_variant_same_reading(current_text, cleaned))
                ),
                is_looping=looks_looping(cleaned),
            )
            by_norm[key] = cand
        else:
            if label not in existing.sources:
                existing.sources.append(label)
            # Prefer version with punctuation / longer surface form when reading matches
            if len(cleaned) > len(existing.text):
                existing.text = cleaned

    candidates = sorted(by_norm.values(), key=_candidate_priority)

    if not candidates:
        return [], "", "当前时段未获得文字候选，可试听原声确认"

    novel = [
        c for c in candidates
        if not c.matches_rejected and not c.is_looping and not _single_model_stock(c)
    ]
    if novel:
        best = novel[0]
        note = f"多路重听找到 {len(novel)} 个新候选（优先：{best.source_label}）"
        return candidates, best.text, note

    if all(c.matches_rejected for c in candidates):
        return (
            candidates,
            "",
            "常规/轻声增强/扩窗多路结果均与旧原文一致（若确认声音不符，可尝试连邻行重听、标为待核对或删行）",
        )

    halluc_only = [
        c for c in candidates
        if not c.matches_rejected and not c.is_looping and _single_model_stock(c)
    ]
    if halluc_only:
        return (
            candidates,
            "",
            f"仅单模型识别出疑似套话/幻觉（{halluc_only[0].source_label}），请试听原声确认",
        )

    return candidates, "", "多路重听未找到可推荐的新候选，疑似复读，请试听原声确认"


def multipass_retranscribe_rows(
    media_path: str,
    rows_payload: Sequence[Tuple[int, str, int, int, str]],
    transcribe_config: Optional[TranscribeConfig] = None,
    progress: Optional[Callable[[int, str], None]] = None,
    *,
    include_merged: bool = True,
    include_wide: bool = True,
    targets_override=None,
    qwen_only: bool = True,
) -> List[MultiPassRowResult]:
    """Run local re-transcription: fast single-pass warm Qwen3-ASR (`qwen_only=True`) or full dual-model multi-pass.

    In `qwen_only=True` mode (recommended default for Japanese projects), only 1 clip per target is
    sliced in-memory (auto-boosted when quiet) and decoded by warm persistent Qwen3-ASR without
    loading Whisper. A missing or unsupported Qwen model never changes modes implicitly.
    """
    if not media_path or not Path(media_path).is_file():
        raise FileNotFoundError("找不到原音视频文件，请先右键「关联原音视频」")
    if not rows_payload:
        return []

    check_cancelled()
    planned = targets_override if targets_override is not None else relisten_targets(rows_payload, include_merged, selective=qwen_only)
    targets = [t for t in planned if not t.get("audition_only")]
    deferred = [audition_placeholder(t, multipass=True)
                for t in planned if t.get("audition_only")]
    if not targets:
        return deferred

    use_qwen_fast = qwen_only
    pre_qwen_model = require_fast_qwen(transcribe_config) if qwen_only else None

    pass_specs: List[Tuple[str, str, int, bool]] = (
        [("qwen_fast", "千问快听", 300, False)]
        if use_qwen_fast
        else [
            ("std", "常规原声", 300, False),
            ("boost", "轻声增强", 300, True),
            *([("wide", "扩窗±1s", 1000, True)] if include_wide else []),
        ]
    )

    results: List[MultiPassRowResult] = []
    with tempfile.TemporaryDirectory(prefix="caption-multipass-", dir=app_temp_dir()) as tmp_dir:
        folder = Path(tmp_dir)
        extraction_start = perf_counter()
        clips: List[dict] = []
        clip_meta: List[Tuple[int, str, str]] = []
        total_clips = len(targets) * len(pass_specs)
        clip_idx = 0
        row_metrics: dict[int, dict] = {}
        engine = None
        qwen_model = pre_qwen_model if use_qwen_fast else None

        for t_idx, target in enumerate(targets):
            for pass_id, pass_label, pad_ms, boost in pass_specs:
                check_cancelled()
                if progress:
                    progress(
                        5 + int(25 * clip_idx / max(1, total_clips)),
                        (
                            f"正在提取原声片段 ({clip_idx + 1}/{total_clips})…"
                            if use_qwen_fast
                            else f"正在提取多路原声片段 ({clip_idx + 1}/{total_clips})…"
                        ),
                    )
                wav_path = folder / f"t{t_idx:03d}-{pass_id}.wav"
                if use_qwen_fast:
                    metrics, boosted = _extract_fast_qwen_clip(
                        media_path,
                        target["start_ms"],
                        target["end_ms"],
                        wav_path,
                        pad_ms=pad_ms,
                    )
                    row_metrics[t_idx] = metrics
                    effective_label = "轻声增强" if boosted else "千问快听"
                else:
                    # Avoid running speechnorm boost on near-silent clips (amplifies breath/noise into hallucinations).
                    effective_boost = boost and not (
                        pass_id == "boost" and _is_near_silent_metrics(row_metrics.get(t_idx))
                    )
                    metrics = _extract_row_clip(
                        media_path,
                        target["start_ms"],
                        target["end_ms"],
                        wav_path,
                        pad_ms=pad_ms,
                        boost_audio=effective_boost,
                    )
                    if pass_id == "std":
                        row_metrics[t_idx] = metrics
                    effective_label = pass_label
                clip = {"index": clip_idx, "path": str(wav_path), "whisper": ""}
                if pass_id == "wide":
                    start_ms, end_ms = target["start_ms"], target["end_ms"]
                    clip_start, _ = _row_clip_bounds(start_ms, end_ms, pad_ms)
                    clip["target_bounds"] = (start_ms - clip_start, end_ms - clip_start)
                clips.append(clip)
                clip_meta.append((t_idx, pass_id, effective_label))
                if clip_idx == 0 and not use_qwen_fast:
                    engine, qwen_model = _resolve_clip_engines(clips[0]["path"], transcribe_config)
                clip_idx += 1

        decode_start = perf_counter()
        if engine is not None and engine.repair_model:
            if progress:
                progress(35, f"Faster-Whisper ({engine.repair_model}) 正在批量多路重听 {len(targets)} 项…")
            _whisper_clips(engine, clips, progress)

        qwen_start = perf_counter()
        qwen_map = {}
        if qwen_model is not None:
            if progress:
                progress(
                    35 if use_qwen_fast else 68,
                    (
                        f"Qwen3-ASR 正在快速重听 {len(targets)} 项…"
                        if use_qwen_fast
                        else f"Qwen3-ASR 正在独立批量多路复听 {len(targets)} 项…"
                    ),
                )
            qwen_map = _qwen_clips(SimpleNamespace(model_dir=qwen_model), clips, folder, progress)
        logger.info(
            "重听统计 targets=%d clips=%d extract=%.2fs whisper_inputs=%d whisper=%.2fs qwen_inputs=%d qwen=%.2fs",
            len(targets), len(clips), decode_start - extraction_start,
            len(clips) if engine is not None and engine.repair_model else 0, qwen_start - decode_start,
            len(clips) if qwen_model is not None else 0, perf_counter() - qwen_start,
        )

        per_target_entries: dict[int, List[Tuple[str, str]]] = {i: [] for i in range(len(targets))}
        decoded_targets = set()

        for c_idx, (t_idx, pass_id, pass_label) in enumerate(clip_meta):
            clip = clips[c_idx]
            w_txt = (clip.get("whisper") or "").strip()
            q_entry = qwen_map.get(c_idx)
            q_decoded = isinstance(q_entry, dict) and isinstance(q_entry.get("text"), str)
            q_txt = q_entry["text"].strip() if q_decoded else ""
            # Only a time-bounded reading can recover a row when both narrow
            # passes failed. The widened clip alone cannot establish silence.
            if w_txt or (pass_id != "wide" and (clip.get("whisper_decoded") or q_decoded)):
                decoded_targets.add(t_idx)
            if w_txt:
                per_target_entries[t_idx].append((f"{pass_label}·Whisper", w_txt))
            # Qwen's output has no timing. Wider clips can corroborate a line, but may contain its neighbors.
            if q_txt and (pass_id != "wide" or any(
                normalize(q_txt) == normalize(text) for _, text in per_target_entries[t_idx]
            )):
                per_target_entries[t_idx].append((f"{pass_label}·Qwen", q_txt))

        if not decoded_targets:
            raise RuntimeError("本地模型未完成重听，请检查日志和模型配置后重试")

        for t_idx, target in enumerate(targets):
            cands, best_text, note = _rank_multipass_candidates(
                per_target_entries[t_idx],
                target["current_text"],
            )
            if t_idx not in decoded_targets:
                note = "该行重听失败，请检查本地模型后重试"
            elif use_qwen_fast and cands and all(c.matches_rejected for c in cands):
                note = "千问复听与当前字幕一致，建议保留原文"
            results.append(apply_multipass_context_ranking(
                MultiPassRowResult(
                    row_index=target["row_index"],
                    row_key=target["row_key"],
                    start_ms=target["start_ms"],
                    end_ms=target["end_ms"],
                    current_text=target["current_text"],
                    candidates=cands,
                    recommended_text=best_text,
                    status_note=note,
                    decode_succeeded=t_idx in decoded_targets,
                    is_merged=target["is_merged"],
                    source_rows=target["source_rows"],
                    member_spans=tuple(target.get("member_spans", ())),
                    audio_metrics=row_metrics.get(t_idx),
                )
            ))

    if progress:
        progress(
            100,
            f"千问快速重听完成，共 {len(results)} 项" if use_qwen_fast else f"多路重听完成，共 {len(results)} 项",
        )
    return results + deferred
