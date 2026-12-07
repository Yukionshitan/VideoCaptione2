"""Offline sequential Faster-Whisper CUDA 12.8 worker executed by runtime-gpu.

Uses CTranslate2 >= 4.9 (native Blackwell sm_120 cuBLAS 12.8) with exact
Faster-Whisper-XXL Silero v4 (1536-sample window) VAD parameters and emits
XXL-compatible SRT, JSON word evidence, and progress output.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

if __package__:
    from .vocal_separator_worker import enable_cuda_blocking_sync
else:
    from vocal_separator_worker import enable_cuda_blocking_sync

WORKER_VERSION = "ct2-blackwell-worker-v4"

_SENTENCE_END_CHARS = frozenset("。！？!?…")
_COMMA_CHARS = frozenset("、，,；;")
_CLOSING_ATTACH_CHARS = frozenset("」』）)]\"'。！？!?…、，,")


def expose_torch_cuda_libs() -> None:
    """Expose runtime-gpu's CUDA 12.8 cuBLAS/cuDNN DLLs to CTranslate2."""
    torch_lib = Path(sys.executable).resolve().parent / "Lib" / "site-packages" / "torch" / "lib"
    if not torch_lib.is_dir():
        return
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(torch_lib))
        except OSError:
            pass
    current = os.environ.get("PATH", "")
    lib_str = str(torch_lib)
    if lib_str.lower() not in current.lower().split(os.pathsep):
        os.environ["PATH"] = lib_str + os.pathsep + current


def format_srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _is_closing_only(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and all(ch in _CLOSING_ATTACH_CHARS for ch in stripped)


def _ends_sentence(word_text: str, accumulated_text: str, next_word: str) -> bool:
    stripped = word_text.rstrip()
    if not stripped:
        return False
    last = stripped[-1]
    if last in _SENTENCE_END_CHARS:
        return not _is_closing_only(next_word)
    if last == ".":
        # Avoid splitting decimals like "81.5%" or short abbreviations.
        if next_word and next_word.lstrip()[:1].isdigit():
            return False
        if len(accumulated_text) >= 4 and not _is_closing_only(next_word):
            return True
    return False


def _ends_comma(word_text: str) -> bool:
    stripped = word_text.rstrip()
    return bool(stripped) and stripped[-1] in _COMMA_CHARS


def split_segment_cues(
    segment: dict[str, Any],
    *,
    one_word: bool = False,
    sentence: bool = True,
    max_line_width: int = 30,
    max_comma: int = 20,
    max_comma_cent: int = 50,
) -> list[tuple[float, float, str]]:
    """Convert one Whisper metadata segment into SRT cue tuples `(start, end, text)`."""
    words = segment.get("words") or []
    if one_word and words:
        cues: list[tuple[float, float, str]] = []
        for word in words:
            text = str(word.get("word", "")).strip()
            if not text:
                continue
            start = float(word["start"])
            end = max(start + 0.02, float(word["end"]))
            cues.append((start, end, text))
        return cues

    seg_text = str(segment.get("text", "")).strip()
    if not seg_text:
        return []
    if not sentence or not words:
        start = float(segment["start"])
        end = max(start + 0.02, float(segment["end"]))
        return [(start, end, seg_text)]

    width_limit = max(8, int(max_line_width))
    comma_floor = max(4, min(int(max_comma), int(round(width_limit * max(1, int(max_comma_cent)) / 100.0))))

    cues: list[tuple[float, float, str]] = []
    buf: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        text = "".join(str(w.get("word", "")) for w in buf).strip()
        start = float(buf[0]["start"])
        end = max(start + 0.02, float(buf[-1]["end"]))
        buf = []
        if not text:
            return
        # Never emit a punctuation-only orphan cue; attach it to the previous cue.
        if cues and not any(char.isalnum() for char in text):
            prev_s, prev_e, prev_t = cues[-1]
            cues[-1] = (prev_s, max(prev_e, end), prev_t + text)
            return
        cues.append((start, end, text))

    total_words = len(words)
    for idx, word in enumerate(words):
        w_text = str(word.get("word", ""))
        if not w_text:
            continue
        buf.append(word)
        acc = "".join(str(w.get("word", "")) for w in buf).strip()
        next_text = str(words[idx + 1].get("word", "")) if idx + 1 < total_words else ""

        if _ends_sentence(w_text, acc, next_text):
            flush()
        elif _ends_comma(w_text) and len(acc) >= comma_floor and not _is_closing_only(next_text):
            flush()
        elif len(acc) >= width_limit and not _is_closing_only(next_text):
            flush()
    flush()
    return cues


def build_silero_v4_speech_timestamps(onnx_path: Path):
    """Build an exact Faster-Whisper-XXL Silero v4 VAD callable (1536-sample window)."""
    import numpy as np
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"], sess_options=opts)

    def speech_timestamps(
        audio: np.ndarray,
        vad_options=None,
        sampling_rate: int = 16000,
        window_size_samples: int = 1536,
    ) -> list[dict[str, int]]:
        threshold = getattr(vad_options, "threshold", 0.40) if vad_options else 0.40
        neg_threshold = getattr(vad_options, "neg_threshold", None) if vad_options else None
        if neg_threshold is None:
            neg_threshold = max(threshold - 0.15, 0.01)
        min_speech_duration_ms = getattr(vad_options, "min_speech_duration_ms", 250) if vad_options else 250
        max_speech_duration_s = getattr(vad_options, "max_speech_duration_s", float("inf")) if vad_options else float("inf")
        min_silence_duration_ms = getattr(vad_options, "min_silence_duration_ms", 3000) if vad_options else 3000
        speech_pad_ms = getattr(vad_options, "speech_pad_ms", 900) if vad_options else 900

        min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
        speech_pad_samples = sampling_rate * speech_pad_ms / 1000
        max_speech_samples = sampling_rate * max_speech_duration_s - window_size_samples - 2 * speech_pad_samples
        min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
        min_silence_samples_at_max_speech = sampling_rate * 98 / 1000

        audio_length_samples = len(audio)
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        sr = np.array(sampling_rate, dtype=np.int64)

        speech_probs: list[float] = []
        for start in range(0, audio_length_samples, window_size_samples):
            chunk = audio[start : start + window_size_samples]
            if len(chunk) < window_size_samples:
                chunk = np.pad(chunk, (0, window_size_samples - len(chunk)))
            out, h, c = session.run(None, {"input": chunk[None, :], "sr": sr, "h": h, "c": c})
            speech_probs.append(float(out[0, 0]))

        triggered = False
        speeches: list[dict[str, int]] = []
        current_speech: dict[str, int] = {}
        temp_end = 0
        prev_end = next_start = 0

        for i, speech_prob in enumerate(speech_probs):
            if (speech_prob >= threshold) and temp_end:
                temp_end = 0
                if next_start < prev_end:
                    next_start = window_size_samples * i
            if (speech_prob >= threshold) and not triggered:
                triggered = True
                current_speech["start"] = window_size_samples * i
                continue
            if triggered and (window_size_samples * i) - current_speech["start"] > max_speech_samples:
                if prev_end:
                    current_speech["end"] = prev_end
                    speeches.append(current_speech)
                    current_speech = {}
                    if next_start < prev_end:
                        triggered = False
                    else:
                        current_speech["start"] = next_start
                    prev_end = next_start = temp_end = 0
                else:
                    current_speech["end"] = window_size_samples * i
                    speeches.append(current_speech)
                    current_speech = {}
                    prev_end = next_start = temp_end = 0
                    triggered = False
                    continue
            if (speech_prob < neg_threshold) and triggered:
                if not temp_end:
                    temp_end = window_size_samples * i
                if ((window_size_samples * i) - temp_end) > min_silence_samples_at_max_speech:
                    prev_end = temp_end
                if (window_size_samples * i) - temp_end < min_silence_samples:
                    continue
                current_speech["end"] = temp_end
                if (current_speech["end"] - current_speech["start"]) > min_speech_samples:
                    speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False

        if current_speech and (audio_length_samples - current_speech["start"]) > min_speech_samples:
            current_speech["end"] = audio_length_samples
            speeches.append(current_speech)

        for i, speech in enumerate(speeches):
            if i == 0:
                speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
            if i != len(speeches) - 1:
                silence_duration = speeches[i + 1]["start"] - speech["end"]
                if silence_duration < 2 * speech_pad_samples:
                    speech["end"] += int(silence_duration // 2)
                    speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - silence_duration // 2))
                else:
                    speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
                    speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - speech_pad_samples))
            else:
                speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
        return speeches

    return speech_timestamps


def _serialize_segment(seg, index: int) -> dict[str, Any]:
    words = []
    for word in (seg.words or ()):
        words.append({
            "start": round(float(word.start), 3),
            "end": round(float(word.end), 3),
            "word": str(word.word),
            "probability": float(word.probability),
        })
    return {
        "id": index,
        "seek": int(getattr(seg, "seek", 0)),
        "start": round(float(seg.start), 3),
        "end": round(float(seg.end), 3),
        "text": str(seg.text or ""),
        "tokens": [int(t) for t in (getattr(seg, "tokens", None) or ())],
        "avg_logprob": float(getattr(seg, "avg_logprob", 0.0)),
        "compression_ratio": float(getattr(seg, "compression_ratio", 0.0)),
        "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0)),
        "words": words,
        "temperature": float(getattr(seg, "temperature", 0.0)),
    }


def transcribe_file(config: dict[str, Any]) -> None:
    enable_cuda_blocking_sync()
    expose_torch_cuda_libs()

    # The sibling module `app/core/bk_asr/faster_whisper.py` shares a name with the
    # third-party `faster_whisper` package; drop the script directory from sys.path
    # before importing the PyPI package.
    script_dir = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if p and str(Path(p).resolve()) != script_dir]

    import ctranslate2
    import faster_whisper.transcribe as fw_transcribe
    from faster_whisper import WhisperModel

    if ctranslate2.get_cuda_device_count() <= 0:
        raise RuntimeError("CTranslate2 CUDA device unavailable")

    model_dir = Path(config["model_dir"])
    audio_path = Path(config["audio_path"])
    output_srt = Path(config["output_srt"])
    output_json = Path(config["output_json"]) if config.get("output_json") else None
    compute_type = str(config.get("compute_type") or "float16")
    language = config.get("language") or None
    if isinstance(language, str) and language.strip().lower() in ("", "auto"):
        language = None
    vad_filter = bool(config.get("vad_filter", True))
    vad_threshold = float(config.get("vad_threshold", 0.40))
    silero_v4_onnx = Path(config["silero_v4_onnx"]) if config.get("silero_v4_onnx") else None
    one_word = bool(config.get("one_word", False))
    sentence = bool(config.get("sentence", True))
    max_line_width = int(config.get("max_line_width", 30))
    max_comma = int(config.get("max_comma", 20))
    max_comma_cent = int(config.get("max_comma_cent", 50))
    prompt = config.get("prompt") or None
    word_timestamps = bool(config.get("word_timestamps", True))
    beam_size = int(config.get("beam_size", 5))
    patience = float(config.get("patience", 1.0))
    condition_on_previous_text = bool(config.get("condition_on_previous_text", False))
    repetition_penalty = float(config.get("repetition_penalty", 1.0))
    no_repeat_ngram_size = int(config.get("no_repeat_ngram_size", 5))
    raw_hst = config.get("hallucination_silence_threshold", 3.0)
    hallucination_silence_threshold = (
        float(raw_hst) if (word_timestamps and raw_hst is not None and float(raw_hst) > 0) else None
    )
    vad_min_silence_ms = int(config.get("vad_min_silence_duration_ms", 2000))
    vad_speech_pad_ms = int(config.get("vad_speech_pad_ms", 600))
    vad_max_speech_s = float(config.get("vad_max_speech_duration_s", 30.0))

    print(f"CTranslate2 {ctranslate2.__version__} CUDA sequential worker loading model...", flush=True)
    captured_vad_spans: list[dict[str, Any]] = []
    if vad_filter:
        if silero_v4_onnx is None or not silero_v4_onnx.is_file():
            raise FileNotFoundError(f"Silero v4 ONNX not found: {silero_v4_onnx}")
        base_speech_timestamps = build_silero_v4_speech_timestamps(silero_v4_onnx)

        def recording_speech_timestamps(
            audio,
            vad_options=None,
            sampling_rate: int = 16000,
            window_size_samples: int = 1536,
        ):
            spans = base_speech_timestamps(
                audio,
                vad_options=vad_options,
                sampling_rate=sampling_rate,
                window_size_samples=window_size_samples,
            )
            sr = max(1, int(sampling_rate))
            captured_vad_spans.clear()
            for item in spans:
                s_ms = int(round(int(item["start"]) * 1000.0 / sr))
                e_ms = int(round(int(item["end"]) * 1000.0 / sr))
                if e_ms > s_ms:
                    captured_vad_spans.append({
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "duration_ms": e_ms - s_ms,
                        "detector": "silero_v4",
                    })
            return spans

        fw_transcribe.get_speech_timestamps = recording_speech_timestamps

    model = WhisperModel(
        str(model_dir),
        device="cuda",
        compute_type=compute_type,
        local_files_only=True,
    )
    print(f"Starting sequential faster-whisper inference ({compute_type}).", flush=True)

    vad_opts = fw_transcribe.VadOptions(
        threshold=vad_threshold,
        min_speech_duration_ms=250,
        max_speech_duration_s=vad_max_speech_s,
        min_silence_duration_ms=vad_min_silence_ms,
        speech_pad_ms=vad_speech_pad_ms,
    ) if vad_filter else None

    started = time.perf_counter()
    seg_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        patience=patience,
        best_of=5,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        condition_on_previous_text=condition_on_previous_text,
        hallucination_silence_threshold=hallucination_silence_threshold,
        initial_prompt=prompt,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
        vad_parameters=vad_opts,
    )

    total_duration = max(float(getattr(info, "duration", 0.0) or 0.0), 0.001)
    detected_language = str(getattr(info, "language", "") or language or "")
    metadata_segments: list[dict[str, Any]] = []
    last_pct = -1
    last_print = 0.0

    for idx, seg in enumerate(seg_iter, 1):
        metadata_segments.append(_serialize_segment(seg, idx))
        pos = min(total_duration, max(0.0, float(seg.end)))
        pct = min(99, int(pos * 100.0 / total_duration))
        now = time.perf_counter()
        if pct > last_pct and (now - last_print >= 0.5 or pct - last_pct >= 2):
            elapsed = max(now - started, 0.001)
            speed = pos / elapsed
            eta = (total_duration - pos) / max(speed, 0.01)
            print(
                f"{pct:3d}% | {int(pos):4d}/{int(total_duration)} | "
                f"{_format_mmss(elapsed)}<<{_format_mmss(eta)} | {speed:5.2f} audio seconds/s",
                flush=True,
            )
            last_pct = pct
            last_print = now

    elapsed = max(time.perf_counter() - started, 0.001)
    final_speed = total_duration / elapsed
    print(
        f"100% | {int(total_duration):4d}/{int(total_duration)} | "
        f"{_format_mmss(elapsed)}<<00:00 | {final_speed:5.2f} audio seconds/s",
        flush=True,
    )
    print(f"Transcription speed: {final_speed:.2f} audio seconds/s", flush=True)

    srt_blocks: list[str] = []
    cue_idx = 0
    for seg_dict in metadata_segments:
        for start, end, text in split_segment_cues(
            seg_dict,
            one_word=one_word,
            sentence=sentence,
            max_line_width=max_line_width,
            max_comma=max_comma,
            max_comma_cent=max_comma_cent,
        ):
            cue_idx += 1
            srt_blocks.append(
                f"{cue_idx}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{text}\n"
            )

    output_srt.parent.mkdir(parents=True, exist_ok=True)
    output_srt.write_text("\n".join(srt_blocks), encoding="utf-8")

    if output_json is not None:
        payload = {
            "segments": metadata_segments,
            "language": detected_language,
            "text": "".join(seg["text"] for seg in metadata_segments).strip(),
            "vad_speech_spans": captured_vad_spans,
        }
        output_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1])
    transcribe_file(json.loads(cfg_path.read_text(encoding="utf-8")))
