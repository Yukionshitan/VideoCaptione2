"""Decode a manifest in the private CUDA runtime and emit compatible JSONL."""

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
import unicodedata
import wave

if __package__:
    from .audio_clips import pcm16_metrics, read_pcm16
    from .qwen_gap_worker import result_with_readings
    from .vocal_separator_worker import configure_worker_torch_threads, enable_cuda_blocking_sync
else:
    from audio_clips import pcm16_metrics, read_pcm16
    from qwen_gap_worker import result_with_readings
    from vocal_separator_worker import configure_worker_torch_threads, enable_cuda_blocking_sync


def permitted_context(entry: dict) -> str:
    context = entry.get("context", "")
    if not isinstance(context, str) or not context.strip():
        return ""
    try:
        with wave.open(str(entry["path"]), "rb") as clip:
            metrics = pcm16_metrics(read_pcm16(clip), clip.getframerate())
    except (OSError, EOFError, ValueError, wave.Error):
        return ""
    if metrics["rms_db"] < -38 or metrics["voiced_frame_ratio"] < 0.25:
        return ""
    return context.strip()


def _comparable(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold()
                   if char.isalnum())


def echoes_context(text: str, context: str) -> bool:
    spoken, prompt = _comparable(text), _comparable(context)
    if not spoken or not prompt:
        return False
    if spoken == prompt:
        return True
    terms = [_comparable(term) for term in re.split(r"[\r\n、,，;；:：|。]+", context)]
    terms = [term for term in terms if term]
    if any(spoken == term for term in terms):
        return True
    # Catch partial multi-term glossary dumps even with short filler prefixes/suffixes,
    # while allowing natural sentences that happen to contain one or two glossary terms.
    distinct_terms = sorted({term for term in terms if len(term) >= 2}, key=len, reverse=True)
    matched_terms = 0
    covered_chars = 0
    residual = spoken
    for term in distinct_terms:
        if term in residual:
            matched_terms += 1
            covered_chars += len(term)
            residual = residual.replace(term, "", 1)
    if matched_terms >= 2 and covered_chars >= 0.6 * len(spoken):
        return True
    # Allow individual names to be recognized inside a longer sentence.
    contiguous = SequenceMatcher(None, spoken, prompt, autojunk=False).find_longest_match().size
    return contiguous >= 8 and (
        contiguous >= .8 * len(prompt) or contiguous >= .9 * len(spoken)
    )


def transcribe_batch(model, entries: list[dict]):
    files = [str(entry["path"]) for entry in entries]
    contexts = [permitted_context(entry) for entry in entries]
    results = model.transcribe(audio=files, language="Japanese", context=contexts)
    for index, (response, context) in enumerate(zip(results, contexts, strict=True)):
        if context and echoes_context(response.text, context):
            response = model.transcribe(audio=files[index], language="Japanese", context="")[0]
        yield response


def load_model(model_dir: Path):
    enable_cuda_blocking_sync()
    import torch
    configure_worker_torch_threads(torch)
    from pykakasi import kakasi
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-ASR-1.7B requires CUDA")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    converter = kakasi()
    model = Qwen3ASRModel.from_pretrained(
        str(model_dir), dtype=dtype, device_map="cuda:0",
        max_inference_batch_size=4, max_new_tokens=512, local_files_only=True,
    )
    return model, converter


def decode_loaded(model, converter, manifest: Path, output: Path) -> None:
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    with output.open("w", encoding="utf-8") as results:
        for offset in range(0, len(entries), 4):
            batch = entries[offset:offset + 4]
            for entry, response in zip(batch, transcribe_batch(model, batch), strict=True):
                row = result_with_readings(entry["index"], response.text.strip(), response.language,
                                           entry["whisper"], converter)
                row["backend"] = "qwen3_1.7b_gpu"
                results.write(json.dumps(row, ensure_ascii=False) + "\n")
                results.flush()


def decode(model_dir: Path, manifest: Path, output: Path) -> None:
    decode_loaded(*load_model(model_dir), manifest, output)


def serve(model_dir: Path) -> None:
    loaded = load_model(model_dir)
    for line in sys.stdin.buffer:
        manifest, output, marker = map(Path, json.loads(line))
        decode_loaded(*loaded, manifest, output)
        marker.touch(exist_ok=False)


if __name__ == "__main__":
    if sys.argv[2:] == ["--serve"]:
        serve(Path(sys.argv[1]))
    else:
        decode(*(Path(arg) for arg in sys.argv[1:]))
