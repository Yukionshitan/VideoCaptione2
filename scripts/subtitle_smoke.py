"""Run a small subtitle workflow through the user's existing configured service."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt5.QtCore import QCoreApplication
from app.core.bk_asr.asr_data import ASRData
from app.core.task_factory import TaskFactory
from app.thread.subtitle_thread import SubtitleThread


class ErrorCounter(logging.Handler):
    def __init__(self):
        super().__init__(logging.ERROR)
        self.errors = 0

    def emit(self, record):
        self.errors += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/translation-smoke")
    parser.add_argument("--segments", type=int, default=10)
    parser.add_argument("--expected-base-url", required=True)
    parser.add_argument("--expected-model", required=True)
    args = parser.parse_args()
    app = QCoreApplication.instance() or QCoreApplication([])
    args.output.mkdir(parents=True, exist_ok=True)
    original = ASRData.from_subtitle_file(str(args.input))
    sample = ASRData(original.segments[:args.segments])
    if not sample.segments:
        raise ValueError("No subtitles to check")
    source = args.output / "input.srt"
    sample.to_srt(save_path=str(source))
    task = TaskFactory.create_subtitle_task(str(source), need_next_task=False)
    if task.subtitle_config.base_url.rstrip("/") != args.expected_base_url.rstrip("/"):
        raise ValueError("Configured API destination changed after authorization")
    if task.subtitle_config.llm_model != args.expected_model:
        raise ValueError("Configured model changed after authorization")
    task.output_path = str(args.output / "output.srt")
    counter = ErrorCounter()
    for name in ("subtitle_optimizer", "subtitle_translator", "subtitle_optimization_thread"):
        logging.getLogger(name).addHandler(counter)
    worker = SubtitleThread(task)
    errors = []
    finished = []
    updates = []
    worker.error.connect(lambda error: errors.append(error))
    worker.finished.connect(lambda *values: finished.append(True))
    worker.update_all.connect(lambda data: updates.append(data))
    started = time.perf_counter()
    worker.run()
    app.processEvents()
    report = {
        "input_segments": len(sample.segments), "finished": bool(finished),
        "worker_errors": len(errors), "logged_errors": counter.errors,
        "seconds": round(time.perf_counter() - started, 3),
        "translator": task.subtitle_config.translator_service.value,
        "model": task.subtitle_config.llm_model,
        "optimization_enabled": task.subtitle_config.need_optimize,
        "translation_enabled": task.subtitle_config.need_translate,
        "configuration_changed": False,
    }
    if updates:
        final = ASRData.from_json(updates[-1])
        report.update({
            "output_segments": len(final.segments),
            "timestamps_preserved": [(s.start_time, s.end_time) for s in sample.segments] == [(s.start_time, s.end_time) for s in final.segments],
            "missing_translations": sum(not s.translated_text.strip() or s.translated_text == "ERROR" for s in final.segments),
        })
    report["status"] = "success" if (
        finished and not errors and counter.errors == 0
        and report.get("output_segments") == len(sample.segments)
        and report.get("timestamps_preserved") and report.get("missing_translations") == 0
    ) else "needs_review"
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if report["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
