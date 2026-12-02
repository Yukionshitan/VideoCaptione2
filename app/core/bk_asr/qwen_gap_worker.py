"""Optional CPU worker. Keep its ONNX runtime and NumPy out of the Qt process."""
import json
import os
import re
import sys
import unicodedata
import wave
from pathlib import Path


def decode(model, manifest, output):
    data_root = os.environ.get("VIDEOCAPTIONER_DATA_ROOT")
    default_deps = Path(__file__).resolve().parents[3] / "AppData" / "gap-review-runtime"
    dependencies = (
        Path(data_root) / "AppData" / "gap-review-runtime"
        if data_root
        else default_deps
    )
    if not dependencies.is_dir() and default_deps.is_dir():
        dependencies = default_deps
    if dependencies.is_dir():
        sys.path.insert(0, str(dependencies))
    import numpy as np
    import sherpa_onnx
    from pykakasi import kakasi

    converter = kakasi()
    def reading(text):
        chunks = converter.convert(unicodedata.normalize("NFKC", text))
        return "".join(part["hira"] for part in chunks)

    recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(model / "conv_frontend.onnx"),
        encoder=str(model / "encoder.int8.onnx"), decoder=str(model / "decoder.int8.onnx"),
        tokenizer=str(model / "tokenizer"), num_threads=4, max_new_tokens=96,
    )
    with output.open("w", encoding="utf-8") as results:
        for entry in json.loads(manifest.read_text(encoding="utf-8")):
            with wave.open(entry["path"], "rb") as clip:
                pcm = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
            stream = recognizer.create_stream()
            stream.set_option("language", "Japanese")
            stream.accept_waveform(16000, pcm.astype(np.float32) / 32768)
            recognizer.decode_stream(stream)
            raw = stream.result
            text = raw.text.strip()
            lang = (getattr(raw, "lang", "") or "").strip()
            tagged = re.fullmatch(r"language\s+(.+?)<asr_text>(.*)", text, flags=re.DOTALL | re.I)
            if tagged:
                lang, text = tagged.group(1), tagged.group(2).strip()
            result = dict(index=entry["index"], text=text, language=lang,
                          qwen_kana=reading(text), whisper_kana=reading(entry["whisper"]))
            whisper = entry["whisper"]
            for key, source, other in (("qwen_terms", text, whisper), ("whisper_terms", whisper, text)):
                result[key] = [reading(term) for term in re.findall(r"[㐀-鿿々]{2,}", source) if term not in other]
            results.write(json.dumps(result, ensure_ascii=False) + "\n")
            results.flush()


if __name__ == "__main__":
    decode(*(Path(arg) for arg in sys.argv[1:]))
