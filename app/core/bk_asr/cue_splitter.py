"""Energy-pause speech island splitter + fast local ASR re-transcription for overlong cues."""

from __future__ import annotations

from array import array
import math
from operator import mul
import re
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Callable, List, Optional, Tuple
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
from app.core.bk_asr.gap_verifier import _qwen_clips
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.hallucination_phrases import looks_looping
from app.core.bk_asr.qwen_runner import preferred_qwen_dir as resolve_qwen_model_dir
from app.core.bk_asr.row_retranscriber import (
    _QUIET_AUTO_BOOST_RMS_DB,
    _is_hallucination_phrase,
    _is_near_silent_metrics,
    _is_qwen_language_supported,
    _sanitize_trailing_kana_loop,
)
from app.core.entities import TranscribeConfig
from app.core.utils.cancellation import TaskCancelled, check_cancelled, run_process


def detect_speech_islands(
    pcm: array,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 30,
    min_pause_ms: int = 360,
    min_island_ms: int = 320,
    max_island_ms: int = 6500,
    pad_ms: int = 120,
) -> List[Tuple[int, int]]:
    """Detect active speech intervals separated by low-energy pauses inside one PCM16 buffer.

    Returns relative `(start_ms, end_ms)` pairs sorted chronologically and non-overlapping.
    """
    if not pcm or sample_rate <= 0:
        return []
    frame_samples = max(1, int(sample_rate * frame_ms / 1000))
    num_frames = len(pcm) // frame_samples
    total_ms = len(pcm) * 1000 // sample_rate
    if num_frames < 4 or total_ms < min_island_ms * 2:
        return []

    frame_dbs: List[float] = []
    for i in range(num_frames):
        chunk = pcm[i * frame_samples : (i + 1) * frame_samples]
        energy = sum(map(mul, chunk, chunk))
        rms = math.sqrt(energy / frame_samples) if energy > 0 else 0.0
        frame_dbs.append(20.0 * math.log10(rms / 32768.0) if rms > 0 else -99.0)

    sorted_dbs = sorted(frame_dbs)
    p90 = sorted_dbs[int(0.90 * (num_frames - 1))]
    p15 = sorted_dbs[int(0.15 * (num_frames - 1))]
    if p90 < -48.0:
        return []
    # Adaptive speech threshold: halfway between background floor and speech peaks, clamped safely.
    threshold_db = max(-45.0, min(-24.0, max(p90 - 18.0, (p90 + max(p15, -60.0)) * 0.5)))

    min_pause_frames = max(2, min_pause_ms // frame_ms)
    active = [db >= threshold_db for db in frame_dbs]

    # Bridge short dips shorter than min_pause_frames inside continuous speech.
    idx = 0
    while idx < num_frames:
        if not active[idx]:
            end = idx
            while end < num_frames and not active[end]:
                end += 1
            if idx > 0 and end < num_frames and (end - idx) < min_pause_frames:
                for k in range(idx, end):
                    active[k] = True
            idx = end
        else:
            idx += 1

    raw_islands: List[Tuple[int, int]] = []
    idx = 0
    while idx < num_frames:
        if active[idx]:
            end = idx
            while end < num_frames and active[end]:
                end += 1
            s_ms = idx * frame_ms
            e_ms = min(total_ms, end * frame_ms)
            if e_ms - s_ms >= min_island_ms:
                raw_islands.append((s_ms, e_ms))
            idx = end
        else:
            idx += 1

    # Recursively bisect any island longer than max_island_ms at its quietest interior frame.
    def _split_long(s_ms: int, e_ms: int) -> List[Tuple[int, int]]:
        if e_ms - s_ms <= max_island_ms:
            return [(s_ms, e_ms)]
        f_start = max(0, s_ms // frame_ms)
        f_end = min(num_frames, e_ms // frame_ms)
        margin = max(2, int((f_end - f_start) * 0.2))
        if f_end - f_start <= margin * 2 + 1:
            return [(s_ms, e_ms)]
        # Smooth energy over 5 frames (~150ms) to pick the cleanest valley.
        best_f = None
        best_score = 1e9
        for f in range(f_start + margin, f_end - margin):
            lo = max(f_start, f - 2)
            hi = min(f_end, f + 3)
            score = sum(frame_dbs[lo:hi]) / max(1, hi - lo)
            if score < best_score:
                best_score = score
                best_f = f
        if best_f is None or best_score >= threshold_db:
            return [(s_ms, e_ms)]
        cut_ms = best_f * frame_ms
        if cut_ms - s_ms < min_island_ms or e_ms - cut_ms < min_island_ms:
            return [(s_ms, e_ms)]
        return _split_long(s_ms, cut_ms) + _split_long(cut_ms, e_ms)

    split_islands: List[Tuple[int, int]] = []
    for s_ms, e_ms in raw_islands:
        split_islands.extend(_split_long(s_ms, e_ms))

    if len(split_islands) < 2:
        return []

    # Add gentle boundary padding without overlapping adjacent islands.
    padded: List[Tuple[int, int]] = []
    for i, (s_ms, e_ms) in enumerate(split_islands):
        prev_e = padded[-1][1] if padded else 0
        next_s = split_islands[i + 1][0] if i + 1 < len(split_islands) else total_ms
        ns = max(prev_e, s_ms - pad_ms)
        ne = min(total_ms, e_ms + pad_ms)
        if i + 1 < len(split_islands) and ne > next_s:
            mid = (e_ms + next_s) // 2
            ne = max(e_ms, min(ne, mid))
        if ne - ns >= 250:
            padded.append((ns, ne))
    return padded


def split_overlong_cue_audio(
    media_path: str,
    start_ms: int,
    end_ms: int,
    transcribe_config: Optional[TranscribeConfig] = None,
    *,
    progress: Optional[Callable[[int, str], None]] = None,
) -> List[Tuple[int, int, str]]:
    """Auto-split one overlong cue into multiple timed dialogue cues using local speech islands + Qwen3-ASR.

    Returns a list of `(abs_start_ms, abs_end_ms, text)` tuples (empty when the audio does not
    cleanly separate into >=2 speech sub-cues).
    """
    if not media_path or not Path(media_path).is_file():
        raise FileNotFoundError("找不到原音视频文件，请先关联原音视频")
    start_ms = max(0, int(start_ms))
    end_ms = max(start_ms, int(end_ms))
    if end_ms - start_ms < 2000:
        return []

    check_cancelled()
    if progress:
        progress(10, "正在分析长段音频停顿与语音边界…")

    with tempfile.TemporaryDirectory(prefix="caption-cue-split-", dir=app_temp_dir()) as tmp_dir:
        folder = Path(tmp_dir)
        pcm = read_mono16_clip(media_path, start_ms, end_ms)
        sample_rate = 16000
        if pcm is None:
            full_wav = folder / "full.wav"
            extract_pcm16_clip(media_path, start_ms, end_ms, full_wav, boost_audio=False, fine_seek=True, runner=run_process)
            with wave.open(str(full_wav), "rb") as wf:
                pcm = read_pcm16(wf)
                sample_rate = wf.getframerate()

        islands = detect_speech_islands(pcm, sample_rate=sample_rate)
        if len(islands) < 2:
            return []

        check_cancelled()
        clips: List[dict] = []
        abs_spans: List[Tuple[int, int]] = []
        for idx, (rel_s, rel_e) in enumerate(islands):
            sub_s = int(rel_s * sample_rate / 1000)
            sub_e = min(len(pcm), int(rel_e * sample_rate / 1000))
            sub_pcm = pcm[sub_s:sub_e]
            if len(sub_pcm) < sample_rate // 5:
                raise RuntimeError('语音片段过短，已保留原字幕')
            metrics = pcm16_metrics(sub_pcm, sample_rate=sample_rate)
            if _is_near_silent_metrics(metrics):
                raise RuntimeError('部分语音过弱，已保留原字幕')
            if float(metrics.get("rms_db", -99.0)) < _QUIET_AUTO_BOOST_RMS_DB:
                out_pcm = boost_pcm16_in_memory(sub_pcm)
            else:
                out_pcm = normalize_pcm16_bounded(sub_pcm, target_peak=8192, max_gain=4, min_gain_to_apply=1)
            wav_path = folder / f"island-{idx:03d}.wav"
            write_pcm16(wav_path, out_pcm, sample_rate=sample_rate)
            clips.append({"index": len(clips), "path": str(wav_path), "whisper": ""})
            abs_spans.append((start_ms + rel_s, min(end_ms, start_ms + rel_e)))

        if len(clips) < 2:
            return []

        if progress:
            progress(45, f"检测到 {len(clips)} 个语音片段，正在快速识别拆句…")

        texts_by_idx: dict[int, str] = {}
        model_dir = getattr(transcribe_config, "faster_whisper_model_dir", None) or MODEL_PATH
        qwen_model = resolve_qwen_model_dir(model_dir) if _is_qwen_language_supported(transcribe_config) else None
        if qwen_model is None:
            raise RuntimeError("智能拆句需要本地千问和受支持的日语音频，已保留原字幕")
        qwen_map = _qwen_clips(SimpleNamespace(model_dir=qwen_model), clips, folder, progress)
        for c_idx, entry in qwen_map.items():
            if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                texts_by_idx[c_idx] = entry["text"].strip()

        results: List[Tuple[int, int, str]] = []
        for idx, (abs_s, abs_e) in enumerate(abs_spans):
            raw_text = _sanitize_trailing_kana_loop(texts_by_idx.get(idx, ""))
            if not raw_text or looks_looping(raw_text) or _is_hallucination_phrase(raw_text):
                raise RuntimeError("有语音片段未识别或疑似幻觉，已保留原字幕，请试听后手动拆句")
            results.append((abs_s, abs_e, raw_text))

        if progress:
            progress(100, f"智能拆句完成，共切出 {len(results)} 条对白")
        return results


def split_before_translation(segments, audio_path, protected_ids, *, logger, progress=None):
    """Only change timing when every recognized piece reconstructs the untouched source."""
    from app.core.bk_asr.asr_data import ASRDataSeg

    result = []
    for index, seg in enumerate(segments):
        check_cancelled()
        if (
            not 10000 <= seg.end_time - seg.start_time <= 120000
            or seg.segment_id in protected_ids
            or seg.translated_text or seg.corrected_text or seg.translation_note
            or seg.review_status not in ("", "pending")
            or seg.edit_origin not in ("", "asr")
            or seg.source_gap_id or seg.relisten_choice or seg.timing_origin in ("manual", "auto_split")
            or seg.correction_decision != "pending"
            or (seg.original_asr_text and seg.original_asr_text != seg.text)
            or not re.search(r"[ぁ-んァ-ヶ]", seg.text)
            or (index and segments[index - 1].end_time > seg.start_time)
            or (index + 1 < len(segments) and segments[index + 1].start_time < seg.end_time)
        ):
            result.append(seg)
            continue
        if progress:
            progress(0, f"翻译前检查第 {index + 1} 行的语音停顿")
        try:
            pieces = split_overlong_cue_audio(audio_path, seg.start_time, seg.end_time)
        except TaskCancelled:
            raise
        except (OSError, RuntimeError, ValueError, wave.Error) as exc:
            check_cancelled()
            logger.warning("第 %d 行未拆句，保留原文和时间轴，原因 %s", index + 1, exc)
            result.append(seg)
            continue
        # Keep punctuation, spaces and spelling byte-for-byte; no speculative ASR rewrite.
        cursor = seg.start_time
        valid = len(pieces) >= 2 and "".join(text for _, _, text in pieces) == seg.text
        for start, end, text in pieces:
            if not text.strip() or not cursor <= start < end <= seg.end_time or end - start < 300:
                valid = False
                break
            cursor = end
        if not valid:
            if pieces:
                logger.info("第 %d 行拆句与原文或时间轴不一致，保留原行供审校", index + 1)
            result.append(seg)
            continue
        result.extend(ASRDataSeg(text, start, end, original_asr_text=text, timing_origin="auto_split")
                      for start, end, text in pieces)
        logger.info("翻译前第 %d 行按停顿拆为 %d 行，已核对原文", index + 1, len(pieces))
    return result
