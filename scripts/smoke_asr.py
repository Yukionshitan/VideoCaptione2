"""Small real CPU/word-timestamp regression check; no translation requests."""

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from scripts.asr_benchmark import subtitle_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/cpu-smoke")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for words in (False, True):
        started = time.perf_counter()
        engine = FasterWhisperASR(
            str(args.audio.resolve()), str(ROOT / "resource/bin/Faster-Whisper-XXL-r245.4/faster-whisper-xxl.exe"),
            "large-v1", str(ROOT / "AppData/models"), language="ja", device=args.device,
            use_cache=False, need_word_time_stamp=words, vad_method="silero_v4",
        )
        try:
            data = engine.run()
            data.to_srt(save_path=str(args.output / ("words.srt" if words else "sentences.srt")))
            reports.append({"status": "success", "device": args.device, "word_timestamps": words,
                            "seconds": round(time.perf_counter() - started, 3), **subtitle_stats(data),
                            "actual_batch_size": engine.last_run.get("actual_batch_size")})
        except Exception as error:
            reports.append({"status": "error", "device": args.device, "word_timestamps": words,
                            "error": str(error)[-2000:]})
    (args.output / "report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False))
    if any(report["status"] != "success" for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
