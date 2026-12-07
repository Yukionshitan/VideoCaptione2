"""Compare audio preprocessing orders on the same local clip, optionally against a reference SRT."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import BIN_PATH, FASER_WHISPER_PATH, MODEL_PATH
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from scripts.asr_benchmark import character_error_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Local audio/video excerpt")
    parser.add_argument("output", type=Path, help="New results directory")
    parser.add_argument("--reference", type=Path, help="Checked source-language SRT for this exact clip")
    parser.add_argument("--language", default="ja")
    parser.add_argument("--model", default="large-v1")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    reference = None
    if args.reference:
        reference = "".join(s.text for s in ASRData.from_subtitle_file(args.reference))
        if not reference.strip():
            parser.error("Reference contains no usable source-language cues")
    if not args.clip.is_file():
        parser.error("Input clip does not exist")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with tempfile.TemporaryDirectory(prefix="caption-audio-ab-") as folder:
        original = Path(folder) / "original.wav"
        mono = Path(folder) / "mono.wav"
        for target, filters in [(original, []), (mono, ["-ac", "1", "-ar", "16000"])]:
            subprocess.run([str(BIN_PATH / "ffmpeg.exe"), "-v", "error", "-nostdin", "-i",
                            str(args.clip), "-map", "0:a:0", *filters, "-c:a", "pcm_s16le", str(target)],
                           check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        for name, audio, separate in [("mono-direct", mono, False), ("mono-mdx", mono, True),
                                      ("original-mdx", original, True)]:
            engine = FasterWhisperASR(
                str(audio), str(FASER_WHISPER_PATH / "faster-whisper-xxl.exe"), args.model,
                str(MODEL_PATH), language=args.language, device=args.device,
                vad_method="silero_v4",
                vad_threshold=.4, ff_mdx_kim2=separate, hallucination_filter={"enabled": False},
                audit_dir=Path(folder) / "audit",
            )
            started = time.monotonic()
            # Keep the decoder fixed across the audio preprocessing variants.
            with patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=None):
                data = engine.run()
            data.to_srt(save_path=str(args.output / f"{name}.srt"))
            text = "".join(cue.text for cue in data)
            results.append({"method": name, "engine": engine.program_info.release, "model": args.model,
                            "device": args.device, "language": args.language, "cues": len(data),
                            "seconds": round(time.monotonic() - started, 2),
                            "cer": character_error_rate(reference, text) if reference is not None else None})
            (args.output / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
