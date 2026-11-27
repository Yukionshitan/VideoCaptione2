"""Extract local PCM excerpts without modifying the source media."""

import argparse
import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starts", nargs="+", type=float, default=[600, 3600, 7200])
    parser.add_argument("--clip-seconds", type=float, default=300)
    parser.add_argument("--silence-seconds", type=float, default=0)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Input media does not exist")
    if args.output.exists():
        parser.error("Output already exists; choose another path")
    if args.clip_seconds <= 0 or args.silence_seconds < 0 or any(start < 0 for start in args.starts):
        parser.error("Invalid excerpt duration/start")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    excerpts = []
    silence_spans = []
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        assembled = Path(staging) / "assembled.wav"
        with wave.open(str(assembled), "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            for index, start in enumerate(args.starts):
                clip = Path(staging) / f"{index}.wav"
                subprocess.run([
                    str(ROOT / "resource/bin/ffmpeg.exe"), "-hide_banner", "-loglevel", "error",
                    "-ss", str(start), "-i", str(args.input.resolve()), "-t", str(args.clip_seconds),
                    "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(clip),
                ], check=True)
                with wave.open(str(clip), "rb") as source:
                    duration = source.getnframes() / source.getframerate()
                    if duration < args.clip_seconds - 1:
                        raise RuntimeError("Source media is shorter than the requested excerpt")
                    while frames := source.readframes(16000 * 30):
                        output.writeframesraw(frames)
                excerpts.append({"source_start_seconds": start, "duration_seconds": duration})
                if args.silence_seconds and index < len(args.starts) - 1:
                    begin = output.getnframes() / 16000
                    output.writeframesraw(b"\0" * (int(args.silence_seconds * 16000) * 2))
                    silence_spans.append({"start_seconds": begin, "end_seconds": output.getnframes() / 16000})
        assembled.replace(args.output)
    args.output.with_suffix(".source.json").write_text(json.dumps({
        "input": str(args.input.resolve()), "excerpts": excerpts,
        "inserted_silence_spans": silence_spans,
        "extraction_seconds": round(time.perf_counter() - started, 3),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "excerpts": excerpts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
