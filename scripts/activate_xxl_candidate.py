"""Activate only an engine with successful local GPU runs; retain all model/VAD choices."""

import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    candidate = ROOT / "resource/bin/Faster-Whisper-XXL-r245.4"
    executable = candidate / "faster-whisper-xxl.exe"
    report = ROOT / "benchmarks/matrix-15min/summary.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    baseline = next(c for c in data["cases"] if c["case"] == "baseline-large-v1-b4-vad0.40")
    result = next(c for c in data["cases"] if c["case"] == "candidate-large-v1-b4-vad0.40")
    if result["successful_runs"] < 3 or result["statuses"] != ["success"]:
        raise RuntimeError("Three successful candidate GPU baseline runs are required")
    if result.get("max_invalid_timestamps", 0) > baseline.get("max_invalid_timestamps", 0):
        raise RuntimeError("Candidate introduced additional timestamp anomalies; review before activation")
    if not executable.is_file() or not (candidate / "engine.json").is_file():
        raise RuntimeError("Complete validated candidate not installed")
    settings = ROOT / "AppData/settings.json"
    config = json.loads(settings.read_text(encoding="utf-8-sig"))
    config.setdefault("FasterWhisper", {})["Program"] = str(executable)
    temporary = settings.with_suffix(".upgrade.tmp")
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    temporary.replace(settings)
    (candidate / "activated.json").write_text(json.dumps({
        "activated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_validation_report": str(report), "default_model_or_vad_changed": False,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"active_program": str(executable), "model_vad_preserved": True}))


if __name__ == "__main__":
    main()
