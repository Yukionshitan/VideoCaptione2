"""Stage timings contain no subtitle content or service credentials."""

import json
import time
from contextlib import contextmanager


@contextmanager
def measure_stage(logger, stage):
    started = time.perf_counter()
    outcome = "failed"
    details = {}
    try:
        yield details
        outcome = "partial" if details.get("skipped_rows") else "complete"
    finally:
        logger.info("阶段耗时 %s", json.dumps({
            "stage": stage, "seconds": round(time.perf_counter() - started, 3),
            "success": outcome == "complete", "outcome": outcome, **details,
        }, ensure_ascii=False))
