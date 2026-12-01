"""Targeted local dual-model re-transcription for selected subtitle rows."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import tempfile
from typing import Callable, List, Optional, Sequence, Tuple
import wave

from app.config import BIN_PATH, MODEL_PATH
from app.core.bk_asr.faster_whisper import FasterWhisperASR, clean_cjk_inline_spaces
from app.core.bk_asr.gap_verifier import (
    READINGS_AGREE,
    _measure_pcm_metrics,
    _qwen_clips,
    _whisper_clips,
    compare_readings,
)
from app.core.bk_asr.qwen_runner import resolve_qwen_model_dir
from app.core.bk_asr.hallucination_phrases import load_phrase_catalog, looks_looping, normalize
from app.core.entities import TranscribeConfig
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("row_retranscriber")
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_TRAILING_KANA_LOOP_RE = re.compile(r"([ぁ-ゖァ-ヺ])\1{7,}[、。,.!?！？…ー〜~\s]*$")
_JA_HALLUCINATION_CATALOG = None


def _get_ja_phrase_catalog():
    global _JA_HALLUCINATION_CATALOG
    if _JA_HALLUCINATION_CATALOG is None:
        _JA_HALLUCINATION_CATALOG = load_phrase_catalog("ja")
    return _JA_HALLUCINATION_CATALOG


def _is_hallucination_phrase(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    catalog = _get_ja_phrase_catalog()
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

    def to_dict(self) -> dict:
        return {
            "kind": "row",
            "decode_succeeded": self.decode_succeeded,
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
        return cls(
            row_index=int(data.get("row_index", -1)),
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
            chinese_gloss_map=dict(data["chinese_gloss_map"]) if isinstance(data.get("chinese_gloss_map"), dict) else None,
        )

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
        return MultiPassRowResult(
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
            audio_metrics=self.audio_metrics,
        )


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
    """Slice a single 16 kHz mono PCM clip from media_path via fast two-stage FFmpeg seeking."""
    clip_start, clip_end = _row_clip_bounds(start_ms, end_ms, pad_ms)
    dur_ms = clip_end - clip_start
    pre_seek = max(0, clip_start - 2000)
    fine_seek = clip_start - pre_seek
    cmd = [
        str(BIN_PATH / "ffmpeg.exe"),
        "-v", "error",
        "-nostdin",
        "-y",
        "-ss", f"{pre_seek / 1000.0:.3f}",
        "-i", str(media_path),
        "-ss", f"{fine_seek / 1000.0:.3f}",
        "-t", f"{dur_ms / 1000.0:.3f}",
        "-map", "0:a:0",
    ]
    if boost_audio:
        cmd.extend(["-af", "speechnorm=e=6:r=0.0001:l=1"])
    cmd.extend(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output_wav)])
    run_process(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=30,
        creationflags=HIDDEN,
    )

    metrics = {}
    if output_wav.is_file():
        with wave.open(str(output_wav), "rb") as src:
            params = src.getparams()
            pcm = array("h")
            pcm.frombytes(src.readframes(src.getnframes()))
        if sys.byteorder != "little":
            pcm.byteswap()
        metrics = _measure_pcm_metrics(pcm)
        metrics["clip_duration_ms"] = len(pcm) * 1000 // params.framerate
        peak = max((abs(x) for x in pcm), default=0)
        if not boost_audio and 0 < peak < 8192:
            gain = min(4.0, 8192 / peak)
            pcm = array("h", (max(-32768, min(32767, round(x * gain))) for x in pcm))
            if sys.byteorder != "little":
                pcm.byteswap()
            with wave.open(str(output_wav), "wb") as out:
                out.setparams(params)
                out.writeframes(pcm.tobytes())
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
            batched=False,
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


def _resolve_clip_engines(clip_path: str, config: Optional[TranscribeConfig]):
    engine = _build_whisper_engine(clip_path, config)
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
) -> List[RowRetranscribeResult]:
    """Re-transcribe selected subtitle rows locally using Faster-Whisper + Qwen3-ASR.

    rows_payload items: (row_index, row_key, start_ms, end_ms, current_text)
    """
    if not media_path or not Path(media_path).is_file():
        raise FileNotFoundError("找不到原音视频文件，请先右键「关联原音视频」")
    if not rows_payload:
        return []

    check_cancelled()
    items = sorted(rows_payload, key=lambda item: (item[0], item[2]))
    targets: List[dict] = []

    # When multiple contiguous rows are selected (e.g. a 4-line hallucination block spanning <= 45s),
    # also decode the merged continuous span so the user can replace the whole hallucinated block at once.
    if include_merged and len(items) >= 2:
        row_indices = [item[0] for item in items]
        contiguous = row_indices == list(range(row_indices[0], row_indices[-1] + 1))
        merged_start = min(item[2] for item in items)
        merged_end = max(item[3] for item in items)
        if contiguous and 0 < (merged_end - merged_start) <= 45_000:
            merged_key = f"{items[0][1]}–{items[-1][1]} (合并整段)"
            merged_current = " / ".join(dict.fromkeys(item[4].strip() for item in items if item[4].strip()))
            targets.append(
                {
                    "row_index": -1,
                    "row_key": merged_key,
                    "start_ms": merged_start,
                    "end_ms": merged_end,
                    "current_text": merged_current,
                    "is_merged": True,
                    "source_rows": tuple(row_indices),
                }
            )

    for row_index, row_key, start_ms, end_ms, current_text in items:
        targets.append(
            {
                "row_index": row_index,
                "row_key": str(row_key),
                "start_ms": int(start_ms),
                "end_ms": int(end_ms),
                "current_text": str(current_text or ""),
                "is_merged": False,
                "source_rows": (row_index,),
            }
        )

    results: List[RowRetranscribeResult] = []
    with tempfile.TemporaryDirectory(prefix="caption-row-relisten-") as tmp_dir:
        folder = Path(tmp_dir)
        clips: List[dict] = []
        total = len(targets)
        engine = None
        qwen_model = None
        for idx, target in enumerate(targets):
            check_cancelled()
            if progress:
                progress(10 + int(25 * idx / max(1, total)), f"正在提取第 {idx + 1}/{total} 段原声音频")
            wav_path = folder / f"row-{idx:04d}.wav"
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
            if idx == 0:
                engine, qwen_model = _resolve_clip_engines(clips[0]["path"], transcribe_config)

        if engine is not None and engine.repair_model:
            if progress:
                progress(40, f"Faster-Whisper ({engine.repair_model}) 正在重听 {total} 段原声…")
            _whisper_clips(engine, clips, progress)

        qwen_map = {}
        if qwen_model is not None:
            if progress:
                progress(70, f"Qwen3-ASR 正在独立复听 {total} 段原声…")
            qwen_map = _qwen_clips(SimpleNamespace(model_dir=qwen_model), clips, folder, progress)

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
            if q_decoded:
                score, compare_reason = compare_readings(w_text, q_entry)
            elif not engine:
                compare_reason = "仅 Qwen3-ASR"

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
                    audio_metrics=clip.get("metrics"),
                )
            )

    if results and not any(item.decode_succeeded for item in results):
        raise RuntimeError("本地模型未完成重听，请检查日志和模型配置后重试")
    if progress:
        progress(100, f"重听完成，共 {len(results)} 项结果")
    return results


@dataclass
class MultiPassCandidate:
    """One deduplicated recognition candidate produced by multi-pass local re-listening."""

    text: str
    sources: List[str] = field(default_factory=list)
    matches_rejected: bool = False
    is_looping: bool = False
    chinese_gloss: str = ""
    fit_note: str = ""

    @property
    def source_label(self) -> str:
        return " + ".join(self.sources) if self.sources else "本地重听"

    def to_dict(self) -> dict:
        return {
            "text": str(self.text or ""),
            "sources": [str(s) for s in self.sources],
            "matches_rejected": bool(self.matches_rejected),
            "is_looping": bool(self.is_looping),
            "chinese_gloss": str(self.chinese_gloss or ""),
            "fit_note": str(self.fit_note or ""),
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

    def to_dict(self) -> dict:
        return {
            "kind": "multipass",
            "decode_succeeded": self.decode_succeeded,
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
        by_text = {}
        by_norm = {}
        for c in saved:
            if not (c.chinese_gloss or c.fit_note):
                continue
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
        return cls(
            row_index=int(data.get("row_index", -1)),
            row_key=str(data.get("row_key") or ""),
            start_ms=int(data.get("start_ms", 0)),
            end_ms=int(data.get("end_ms", 0)),
            current_text=current,
            candidates=cands,
            whisper_text=whisper,
            qwen_text=qwen,
            recommended_text=recommended,
            status_note=note if cands else str(data.get("status_note") or note),
            decode_succeeded=data.get("decode_succeeded", bool(cands)) is True,
            is_merged=bool(data.get("is_merged", False)),
            source_rows=tuple(int(r) for r in (data.get("source_rows") or ())),
            audio_metrics=dict(data["audio_metrics"]) if isinstance(data.get("audio_metrics"), dict) else None,
        )

    def to_row_result(self) -> RowRetranscribeResult:
        """Convert to `RowRetranscribeResult` for seamless display in `RowRetranscribeDialog`."""
        return RowRetranscribeResult(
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
            audio_metrics=self.audio_metrics,
        )


def _rank_multipass_candidates(
    raw_entries: Sequence[Tuple[str, str]],
    current_text: str,
) -> Tuple[List[MultiPassCandidate], str, str]:
    """Deduplicate, demote exact matches to rejected `current_text`, and pick best novel candidate."""
    cur_norm = normalize(current_text)
    by_norm: dict[str, MultiPassCandidate] = {}
    order: List[str] = []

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
                matches_rejected=bool(cur_norm and key == cur_norm),
                is_looping=looks_looping(cleaned),
            )
            by_norm[key] = cand
            order.append(key)
        else:
            if label not in existing.sources:
                existing.sources.append(label)
            # Prefer version with punctuation / longer surface form when reading matches
            if len(cleaned) > len(existing.text):
                existing.text = cleaned

    def _is_single_model_hallucination(cand: MultiPassCandidate) -> bool:
        return _is_hallucination_phrase(cand.text) and len(_model_families(cand.sources)) <= 1

    candidates = [by_norm[k] for k in order]
    candidates.sort(
        key=lambda c: (
            1 if c.is_looping else 0,
            1 if _is_single_model_hallucination(c) else 0,
            1 if c.matches_rejected else 0,
            -len(_model_families(c.sources)),
            -len(c.sources),
        )
    )

    if not candidates:
        return [], "", "当前时段未获得文字候选，可试听原声确认"

    novel = [
        c for c in candidates
        if not c.matches_rejected and not c.is_looping and not _is_single_model_hallucination(c)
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
        if not c.matches_rejected and not c.is_looping and _is_single_model_hallucination(c)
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
) -> List[MultiPassRowResult]:
    """Run batched multi-pass local re-transcription (standard + speechnorm + widened window)
    loading Faster-Whisper and Qwen3-ASR at most ONCE across all rows and passes.
    """
    if not media_path or not Path(media_path).is_file():
        raise FileNotFoundError("找不到原音视频文件，请先右键「关联原音视频」")
    if not rows_payload:
        return []

    check_cancelled()
    items = sorted(rows_payload, key=lambda item: (item[0], item[2]))
    targets: List[dict] = []

    if include_merged and len(items) >= 2:
        row_indices = [item[0] for item in items]
        contiguous = row_indices == list(range(row_indices[0], row_indices[-1] + 1))
        merged_start = min(item[2] for item in items)
        merged_end = max(item[3] for item in items)
        if contiguous and 0 < (merged_end - merged_start) <= 45_000:
            targets.append(
                {
                    "row_index": -1,
                    "row_key": f"{items[0][1]}–{items[-1][1]} (合并整段)",
                    "start_ms": merged_start,
                    "end_ms": merged_end,
                    "current_text": " / ".join(dict.fromkeys(item[4].strip() for item in items if item[4].strip())),
                    "is_merged": True,
                    "source_rows": tuple(row_indices),
                }
            )

    for row_index, row_key, start_ms, end_ms, current_text in items:
        targets.append(
            {
                "row_index": row_index,
                "row_key": str(row_key),
                "start_ms": int(start_ms),
                "end_ms": int(end_ms),
                "current_text": str(current_text or ""),
                "is_merged": False,
                "source_rows": (row_index,),
            }
        )

    pass_specs: List[Tuple[str, str, int, bool]] = [
        ("std", "常规原声", 300, False),
        ("boost", "轻声增强", 300, True),
    ]
    if include_wide:
        pass_specs.append(("wide", "扩窗±1s", 1000, True))

    results: List[MultiPassRowResult] = []
    with tempfile.TemporaryDirectory(prefix="caption-multipass-") as tmp_dir:
        folder = Path(tmp_dir)
        clips: List[dict] = []
        clip_meta: List[Tuple[int, str, str]] = []
        total_clips = len(targets) * len(pass_specs)
        clip_idx = 0
        row_metrics: dict[int, dict] = {}
        engine = None
        qwen_model = None

        for t_idx, target in enumerate(targets):
            for pass_id, pass_label, pad_ms, boost in pass_specs:
                check_cancelled()
                if progress:
                    progress(
                        5 + int(25 * clip_idx / max(1, total_clips)),
                        f"正在提取多路原声片段 ({clip_idx + 1}/{total_clips})…",
                    )
                wav_path = folder / f"t{t_idx:03d}-{pass_id}.wav"
                metrics = _extract_row_clip(
                    media_path,
                    target["start_ms"],
                    target["end_ms"],
                    wav_path,
                    pad_ms=pad_ms,
                    boost_audio=boost,
                )
                if pass_id == "std":
                    row_metrics[t_idx] = metrics
                clip = {"index": clip_idx, "path": str(wav_path), "whisper": ""}
                if pass_id == "wide":
                    start_ms, end_ms = target["start_ms"], target["end_ms"]
                    clip_start, _ = _row_clip_bounds(start_ms, end_ms, pad_ms)
                    clip["target_bounds"] = (start_ms - clip_start, end_ms - clip_start)
                clips.append(clip)
                clip_meta.append((t_idx, pass_id, pass_label))
                if clip_idx == 0:
                    engine, qwen_model = _resolve_clip_engines(clips[0]["path"], transcribe_config)
                clip_idx += 1

        if engine is not None and engine.repair_model:
            if progress:
                progress(35, f"Faster-Whisper ({engine.repair_model}) 正在批量多路重听 {len(targets)} 项…")
            _whisper_clips(engine, clips, progress)

        qwen_map = {}
        if qwen_model is not None:
            if progress:
                progress(68, f"Qwen3-ASR 正在独立批量多路复听 {len(targets)} 项…")
            qwen_map = _qwen_clips(SimpleNamespace(model_dir=qwen_model), clips, folder, progress)

        per_target_entries: dict[int, List[Tuple[str, str]]] = {i: [] for i in range(len(targets))}
        per_target_w: dict[int, str] = {}
        per_target_q: dict[int, str] = {}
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
                if pass_id == "std" or t_idx not in per_target_w:
                    per_target_w[t_idx] = w_txt
            # Qwen's output has no timing. Wider clips can corroborate a line, but may contain its neighbors.
            if q_txt and (pass_id != "wide" or any(
                normalize(q_txt) == normalize(text) for _, text in per_target_entries[t_idx]
            )):
                per_target_entries[t_idx].append((f"{pass_label}·Qwen", q_txt))
                if pass_id == "std" or t_idx not in per_target_q:
                    per_target_q[t_idx] = q_txt

        if not decoded_targets:
            raise RuntimeError("本地模型未完成重听，请检查日志和模型配置后重试")

        for t_idx, target in enumerate(targets):
            cands, best_text, note = _rank_multipass_candidates(
                per_target_entries[t_idx],
                target["current_text"],
            )
            if t_idx not in decoded_targets:
                note = "该行重听失败，请检查本地模型后重试"
            # Pick best non-rejected Whisper / Qwen representation for summary columns
            cur_norm = normalize(target["current_text"])
            best_w = next(
                (t for lbl, t in per_target_entries[t_idx] if "Whisper" in lbl and normalize(t) != cur_norm),
                per_target_w.get(t_idx, ""),
            )
            best_q = next(
                (t for lbl, t in per_target_entries[t_idx] if "Qwen" in lbl and normalize(t) != cur_norm),
                per_target_q.get(t_idx, ""),
            )
            results.append(
                MultiPassRowResult(
                    row_index=target["row_index"],
                    row_key=target["row_key"],
                    start_ms=target["start_ms"],
                    end_ms=target["end_ms"],
                    current_text=target["current_text"],
                    candidates=cands,
                    whisper_text=_sanitize_trailing_kana_loop(best_w),
                    qwen_text=_sanitize_trailing_kana_loop(best_q),
                    recommended_text=best_text,
                    status_note=note,
                    decode_succeeded=t_idx in decoded_targets,
                    is_merged=target["is_merged"],
                    source_rows=target["source_rows"],
                    audio_metrics=row_metrics.get(t_idx),
                )
            )

    if progress:
        progress(100, f"多路重听完成，共 {len(results)} 项")
    return results
