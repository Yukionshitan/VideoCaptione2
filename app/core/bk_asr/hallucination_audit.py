"""Persistent filter decisions, also available when an ASR cache entry is reused."""
import json
from pathlib import Path
import tempfile

from app.config import LOG_PATH

AUDIT_DIRECTORY = LOG_PATH / "hallucination"


def changed_boundaries(events):
    return sum(event.get("before") != event.get("after") for event in events if isinstance(event, dict))


def write_report(path: Path, report: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, ensure_ascii=False, indent=2)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_reports(directory=None, limit=50):
    directory = Path(directory) if directory is not None else AUDIT_DIRECTORY
    paths = sorted(
        (path for path in directory.glob("*.json") if not path.name.endswith(".evidence.json")),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    reports = []
    for path in paths:
        if len(reports) >= limit:
            break
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(report, dict):
                if "evidence_schema_version" in report and "decisions" not in report:
                    continue
                if isinstance(report.get("refinement_events"), list):
                    report["refined_boundaries"] = changed_boundaries(report["refinement_events"])
                reports.append(report)
        except (OSError, ValueError):
            continue
    return reports
