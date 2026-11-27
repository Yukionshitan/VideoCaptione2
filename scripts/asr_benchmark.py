"""Reproducible local XXL matrix/VAD/stability tests; never changes app settings."""

import argparse
import csv
import json
import logging
import os
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.asr_data import ASRData


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def character_error_rate(reference, hypothesis):
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    if not reference:
        raise ValueError("The manually checked reference must not be empty")
    previous = list(range(len(hypothesis) + 1))
    for i, char in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char != other)))
        previous = current
    return previous[-1] / len(reference)


class GPUWatcher:
    def __init__(self):
        self.samples = []
        self.stopped = threading.Event()
        self.thread = None

    @staticmethod
    def sample():
        try:
            result = subprocess.run([
                "nvidia-smi", "-i", "0",
                "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ], capture_output=True, text=True, timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode:
                return None
            values = result.stdout.strip().split(",")
            return {"time": time.time(), "used_mib": float(values[0]),
                    "total_mib": float(values[1]), "utilization_percent": float(values[2]),
                    "power_watts": float(values[3])}
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    def _collect(self):
        while not self.stopped.is_set():
            sample = self.sample()
            if sample:
                self.samples.append(sample)
            self.stopped.wait(0.5)

    def __enter__(self):
        self.before = self.sample()
        if self.before:
            self.samples.append(self.before)
        self.thread = threading.Thread(target=self._collect, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=12)
        self.after = self.sample()

    def metrics(self):
        if not self.samples:
            return {"gpu_sampling_available": False}
        peak = max(s["used_mib"] for s in self.samples)
        return {
            "gpu_sampling_available": True, "gpu_peak_mib": peak,
            "gpu_total_mib": self.samples[0]["total_mib"],
            "gpu_headroom_mib": self.samples[0]["total_mib"] - peak,
            "gpu_before_mib": self.before["used_mib"] if self.before else None,
            "gpu_after_mib": self.after["used_mib"] if self.after else None,
            "gpu_mean_utilization": statistics.mean(s["utilization_percent"] for s in self.samples),
            "gpu_peak_watts": max(s["power_watts"] for s in self.samples),
        }


def subtitle_stats(data):
    segments = data.segments
    return {
        "segments": len(segments),
        "invalid_timestamps": sum(s.start_time < 0 or s.end_time <= s.start_time for s in segments),
        "out_of_order": sum(b.start_time < a.start_time for a, b in zip(segments, segments[1:])),
        "short_segments_under_350ms": sum(s.end_time - s.start_time < 350 for s in segments),
        "adjacent_repeated_text": sum(normalize(a.text) == normalize(b.text) for a, b in zip(segments, segments[1:])),
        "characters": len(normalize("".join(s.text for s in segments))),
    }


def cases(args):
    if args.suite in ("matrix", "smoke"):
        yield ("baseline", args.baseline_program, "large-v1", 4, 0.4)
        if args.suite == "smoke":
            yield ("candidate", args.program, "large-v1", 4, 0.4)
            return
        for model in args.models:
            sizes = [4, 8] if model == "large-v1" else [4, 8, 16, 32]
            if model == "large-v3":
                sizes = [None, *sizes]
            for size in sizes:
                yield ("candidate", args.program, model, size, 0.4)
    elif args.suite == "vad":
        yield ("baseline", args.baseline_program, args.model, args.batch_size, 0.4)
        for threshold in (0.4, 0.35, 0.3, 0.45, 0.5):
            yield ("candidate", args.program, args.model, args.batch_size, threshold)
    else:
        yield ("candidate", args.program, args.model, args.batch_size, 0.4)


def summarize(rows, output):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"]].append(row)
    summaries = []
    for name, records in groups.items():
        good = [r for r in records if r["status"] == "success"]
        first = records[0]
        summary = {k: first[k] for k in ("case", "engine", "model", "batch_size", "vad_threshold")}
        summary.update({"successful_runs": len(good), "total_runs": len(records),
                        "statuses": sorted({r["status"] for r in records})})
        if good:
            summary.update({
                "first_run_seconds": good[0]["wall_seconds"],
                "median_seconds": statistics.median(r["wall_seconds"] for r in good),
                "subsequent_median_seconds": statistics.median(r["wall_seconds"] for r in good[1:]) if len(good) > 1 else None,
                "median_audio_seconds_per_second": statistics.median(r["audio_seconds_per_second"] for r in good),
                "peak_mib": max((r["gpu_peak_mib"] for r in good if r.get("gpu_sampling_available")), default=None),
                "minimum_headroom_mib": min((r["gpu_headroom_mib"] for r in good if r.get("gpu_sampling_available")), default=None),
                "median_cer": statistics.median(r["cer"] for r in good if r.get("cer") is not None) if any(r.get("cer") is not None for r in good) else None,
                "max_invalid_timestamps": max(r["invalid_timestamps"] + r["out_of_order"] for r in good),
            })
        summaries.append(summary)
    baseline = next((s for s in summaries if s["engine"] == "baseline" and s.get("median_seconds")), None)
    for summary in summaries:
        if baseline and summary.get("median_seconds"):
            summary["time_reduction_vs_baseline"] = 1 - summary["median_seconds"] / baseline["median_seconds"]
    report = {
        "accuracy_acceptance": "pending_manual_reference_and_audio_review",
        "default_configuration_changed": False,
        "notes": ["Each run starts a new engine process; subsequent runs do not imply a resident model.",
                  "GPU peaks are sampled, not allocator-level maxima.",
                  "Short/repeated subtitles are review flags, not automatic quality failures."],
        "cases": summaries,
    }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        fields = sorted({key for row in rows for key in row if key != "attempts"})
        with (output / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--program", type=Path, default=ROOT / "resource/bin/Faster-Whisper-XXL-r245.4/faster-whisper-xxl.exe")
    parser.add_argument("--baseline-program", type=Path, default=ROOT / "_backups/baseline-20261102/resource/bin/Faster-Whisper-XXL/faster-whisper-xxl.exe")
    parser.add_argument("--suite", choices=["matrix", "smoke", "vad", "stability"], default="matrix")
    parser.add_argument("--models", nargs="+", default=["large-v1", "large-v3-turbo", "large-v3"])
    parser.add_argument("--model", default="large-v1")
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8, 16, 32], default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sequential-runs", type=int, default=None,
                        help="Optional repetition limit for the slow non-batched reference")
    parser.add_argument("--reference", type=Path, help="Manually checked Japanese SRT for exactly this audio")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    if args.sequential_runs is not None and args.sequential_runs < 1:
        parser.error("sequential-runs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.audio), "rb") as stream:
        if stream.getnchannels() != 1 or stream.getframerate() != 16000 or stream.getsampwidth() != 2:
            parser.error("Use mono 16kHz PCM16 WAV excerpts prepared by prepare_benchmark_audio.py")
        duration = stream.getnframes() / stream.getframerate()
    if duration <= 0:
        parser.error("Audio must not be empty")
    reference = None
    if args.reference:
        reference = "".join(s.text for s in ASRData.from_subtitle_file(str(args.reference)).segments)
        if not normalize(reference):
            parser.error("Reference is empty")
    results_path = args.output / "results.jsonl"
    context = {"audio": str(args.audio.resolve()), "audio_bytes": args.audio.stat().st_size,
               "audio_modified_ns": args.audio.stat().st_mtime_ns, "suite": args.suite,
               "reference": str(args.reference.resolve()) if args.reference else None,
               "program": str(args.program.resolve()), "baseline_program": str(args.baseline_program.resolve())}
    context_file = args.output / "input.json"
    if context_file.exists() and json.loads(context_file.read_text(encoding="utf-8")) != context:
        parser.error("Output belongs to a different audio/configuration; choose a fresh output directory")
    context_file.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    history = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()] if results_path.exists() else []
    latest = {(row["case"], row["run"]): row for row in history}
    rows = list(latest.values())
    completed = {(row["case"], row["run"]) for row in rows if row["status"] in ("success", "oom", "skipped_after_oom")}
    oom_models = {row["model"] for row in rows if row["status"] == "oom" and row["engine"] == "candidate"}
    for engine, program, model, batch, threshold in cases(args):
        case = f"{engine}-{model}-b{batch or 'sequential'}-vad{threshold:.2f}"
        repetitions = args.sequential_runs if batch is None and args.sequential_runs is not None else args.runs
        for run in range(1, repetitions + 1):
            if (case, run) in completed:
                continue
            row = {"case": case, "run": run, "engine": engine, "program": str(program.resolve()),
                   "model": model, "batch_size": batch, "vad_threshold": threshold,
                   "audio_seconds": duration, "reference_provided": reference is not None}
            if engine == "candidate" and model in oom_models:
                row["status"] = "skipped_after_oom"
            elif not program.is_file():
                row["status"] = "missing_program"
            elif not (ROOT / f"AppData/models/faster-whisper-{model}/model.bin").is_file():
                row["status"] = "missing_model"
            else:
                (args.output / "progress.json").write_text(json.dumps({**row, "status": "running"}), encoding="utf-8")
                started = time.perf_counter()
                asr = None
                with GPUWatcher() as gpu:
                    try:
                        asr = FasterWhisperASR(
                            str(args.audio.resolve()), str(program.resolve()), model, str(ROOT / "AppData/models"),
                            language="ja", device="cuda", use_cache=False, need_word_time_stamp=False,
                            vad_filter=True, vad_method="silero_v4", vad_threshold=threshold,
                            batched=batch is not None, batch_size=batch or 4, auto_reduce_batch=False,
                        )
                        data = asr.run()
                        row["wall_seconds"] = round(time.perf_counter() - started, 3)
                        row["audio_seconds_per_second"] = duration / row["wall_seconds"]
                        row["rtf"] = row["wall_seconds"] / duration
                        row.update(subtitle_stats(data))
                        row["status"] = "success"
                        row["cer"] = character_error_rate(reference, "".join(s.text for s in data.segments)) if reference is not None else None
                        data.to_srt(save_path=str(args.output / f"{case}-run{run}.srt"))
                    except Exception as error:
                        row["wall_seconds"] = round(time.perf_counter() - started, 3)
                        row["status"] = "oom" if FasterWhisperASR._is_oom(str(error)) else "error"
                        row["error"] = str(error)[-4000:]
                        if row["status"] == "oom" and engine == "candidate":
                            oom_models.add(model)
                    if asr:
                        row.update({f"engine_{key}": value for key, value in asr.last_run.items() if key != "attempts"})
                        row["attempts"] = asr.last_run.get("attempts", [])
                row.update(gpu.metrics())
                (args.output / f"{case}-run{run}.gpu.json").write_text(json.dumps(gpu.samples), encoding="utf-8")
            rows = [r for r in rows if (r["case"], r["run"]) != (case, run)]
            rows.append(row)
            with results_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            summarize(rows, args.output)
            (args.output / "progress.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            print(json.dumps({k: row.get(k) for k in ("case", "run", "status", "wall_seconds", "gpu_peak_mib")}), flush=True)
            time.sleep(2)
    summarize(rows, args.output)


if __name__ == "__main__":
    main()
