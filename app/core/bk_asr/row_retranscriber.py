"""Targeted local dual-model re-transcription for selected subtitle rows."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Callable, List, Optional, Sequence, Tuple
import wave

from app.config import BIN_PATH, MODEL_PATH
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.gap_verifier import (
    READINGS_AGREE,
    _measure_pcm_metrics,
    _qwen_clips,
    _whisper_clips,
    compare_readings,
)
from app.core.bk_asr.qwen_runner import resolve_qwen_model_dir
from app.core.bk_asr.hallucination_phrases import normalize
from app.core.entities import TranscribeConfig
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("row_retranscriber")
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_INLINE_LOOP_RE = re.compile(r"([^\s、。,.!?！？]{3,30})(?:[\s、。,.!?！？]*\1){2,}")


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


def _build_whisper_engine(media_path: str, config: Optional[TranscribeConfig]) -> Optional[FasterWhisperASR]:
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
            audio_path=media_path,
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
        logger.warning("初始化 Whisper 重听引擎失败（将尝试使用第二模型）：%s", exc)
        return None


def _looks_looping(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return bool(_INLINE_LOOP_RE.search(cleaned))


def _choose_recommended(
    whisper_text: str,
    qwen_text: str,
    compare_reason: str,
    current_text: str,
) -> Tuple[str, str]:
    w = (whisper_text or "").strip()
    q = (qwen_text or "").strip()
    if not w and not q:
        return "", "未识别到清晰人声，请点击「试听」人工确认"
    if w and not q:
        return w, "仅 Whisper 有重听结果"
    if q and not w:
        return q, "仅 Qwen3-ASR 有重听结果"

    if compare_reason == READINGS_AGREE:
        if _looks_looping(w) and not _looks_looping(q):
            return q, "Whisper 疑似复读，已优先推荐 Qwen3-ASR"
        return w, "双模型读音相符"

    if _looks_looping(w) and not _looks_looping(q):
        return q, "Whisper 疑似复读循环，建议优先参考 Qwen3-ASR"
    if _looks_looping(q) and not _looks_looping(w):
        return w, "Qwen3-ASR 疑似复读循环，建议优先参考 Whisper"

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

    engine = _build_whisper_engine(media_path, transcribe_config)
    has_qwen_model = resolve_qwen_model_dir(getattr(engine, "model_dir", None)) is not None
    if engine is None and not has_qwen_model:
        raise RuntimeError("未检测到可用的本地重听模型（Faster-Whisper 或 Qwen3-ASR），请先在转录设置中配置本地模型")

    results: List[RowRetranscribeResult] = []
    with tempfile.TemporaryDirectory(prefix="caption-row-relisten-") as tmp_dir:
        folder = Path(tmp_dir)
        clips: List[dict] = []
        total = len(targets)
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

        if engine is not None and engine.repair_model:
            if progress:
                progress(40, f"Faster-Whisper ({engine.repair_model}) 正在重听 {total} 段原声…")
            _whisper_clips(engine, clips, progress)

        qwen_map = {}
        if has_qwen_model:
            if progress:
                progress(70, f"Qwen3-ASR 正在独立复听 {total} 段原声…")
            # Build a lightweight proxy with model_dir if Whisper engine wasn't available
            qwen_engine = engine if engine is not None else type("_DirProxy", (), {"model_dir": str(MODEL_PATH)})()
            qwen_map = _qwen_clips(qwen_engine, clips, folder, progress)

        for idx, target in enumerate(targets):
            check_cancelled()
            clip = clips[idx]
            w_text = (clip.get("whisper") or "").strip()
            q_entry = qwen_map.get(idx)
            q_text = (q_entry.get("text") or "").strip() if isinstance(q_entry, dict) else ""

            score = None
            compare_reason = "第二模型未启用"
            if q_entry is not None:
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
                    whisper_text=w_text,
                    qwen_text=q_text,
                    recommended_text=recommended,
                    status_note=status_note,
                    agreement=score,
                    is_merged=target["is_merged"],
                    source_rows=target["source_rows"],
                    audio_metrics=clip.get("metrics"),
                )
            )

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
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        key = normalize(cleaned) or cleaned
        existing = by_norm.get(key)
        if existing is None:
            cand = MultiPassCandidate(
                text=cleaned,
                sources=[label],
                matches_rejected=bool(cur_norm and key == cur_norm),
                is_looping=_looks_looping(cleaned),
            )
            by_norm[key] = cand
            order.append(key)
        else:
            if label not in existing.sources:
                existing.sources.append(label)
            # Prefer version with punctuation / longer surface form when reading matches
            if len(cleaned) > len(existing.text):
                existing.text = cleaned

    candidates = [by_norm[k] for k in order]
    candidates.sort(
        key=lambda c: (
            1 if c.matches_rejected else 0,
            1 if c.is_looping else 0,
            -len(c.sources),
            -len(c.text),
        )
    )

    if not candidates:
        return [], "", "当前时段未获得文字候选，可试听原声确认"

    novel = [c for c in candidates if not c.matches_rejected and not c.is_looping]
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

    best = candidates[0]
    return candidates, best.text, f"多路候选存在复读风险（{best.source_label}），请结合中文参考谨慎确认"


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

    engine = _build_whisper_engine(media_path, transcribe_config)
    has_qwen_model = resolve_qwen_model_dir(getattr(engine, "model_dir", None)) is not None
    if engine is None and not has_qwen_model:
        raise RuntimeError("未检测到可用的本地重听模型（Faster-Whisper 或 Qwen3-ASR），请先在转录设置中配置本地模型")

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
                clip_idx += 1

        if engine is not None and engine.repair_model:
            if progress:
                progress(35, f"Faster-Whisper ({engine.repair_model}) 正在批量多路重听 {len(targets)} 项…")
            _whisper_clips(engine, clips, progress)

        qwen_map = {}
        if has_qwen_model:
            if progress:
                progress(68, f"Qwen3-ASR 正在独立批量多路复听 {len(targets)} 项…")
            qwen_engine = engine if engine is not None else type("_DirProxy", (), {"model_dir": str(MODEL_PATH)})()
            qwen_map = _qwen_clips(qwen_engine, clips, folder, progress)

        per_target_entries: dict[int, List[Tuple[str, str]]] = {i: [] for i in range(len(targets))}
        per_target_w: dict[int, str] = {}
        per_target_q: dict[int, str] = {}
        decoded_targets = set()

        for c_idx, (t_idx, pass_id, pass_label) in enumerate(clip_meta):
            clip = clips[c_idx]
            w_txt = (clip.get("whisper") or "").strip()
            q_entry = qwen_map.get(c_idx)
            q_txt = (q_entry.get("text") or "").strip() if isinstance(q_entry, dict) else ""
            if clip.get("whisper_decoded") or w_txt or (isinstance(q_entry, dict) and "text" in q_entry):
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
                    whisper_text=best_w,
                    qwen_text=best_q,
                    recommended_text=best_text,
                    status_note=note,
                    is_merged=target["is_merged"],
                    source_rows=target["source_rows"],
                    audio_metrics=row_metrics.get(t_idx),
                )
            )

    if progress:
        progress(100, f"多路重听完成，共 {len(results)} 项")
    return results
