"""Persistent filter decisions, also available when an ASR cache entry is reused."""
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional
import re
import tempfile

from app.config import LOG_PATH
from .hallucination_phrases import looks_looping, normalize

AUDIT_DIRECTORY = LOG_PATH / "hallucination"
CACHE_BLOCKING_VERIFICATION_REASONS = frozenset({
    "suspicious_known_phrase_retry_failed", "suspicious_unlisted_retry_failed",
    "phrase_repeated_by_whisper", "whisper_retry_diverged", "whisper_retry_empty_unconfirmed",
})
REVIEW_VERIFICATION_REASONS = frozenset({
    "qwen_retry_diverged", "qwen_retry_empty_unconfirmed",
    "anomalous_with_word_support_kept_for_review",
})
FAILED_VERIFICATION_REASONS = CACHE_BLOCKING_VERIFICATION_REASONS | REVIEW_VERIFICATION_REASONS


def shares_verification_span(start, end, left, right):
    return (start < end and left < right
            and 2 * (min(end, right) - max(start, left)) >= min(end - start, right - left))


@dataclass(frozen=True)
class VerificationRegion:
    start_ms: int
    end_ms: int
    original: str
    retry: Optional[str]
    verification: str
    engine: str
    reason: str
    issue: str
    shared: tuple[str, ...]
    run_id: str


def _shared_fragments(first, second):
    if not first or not second or looks_looping(first) or looks_looping(second):
        return ()
    # Never join characters across sentence boundaries to manufacture agreement.
    def clauses(text):
        return [normalize(s) for s in re.split(r"[。！？!?、，,.…\n]+", text) if s.strip()]

    other = clauses(second)
    matches = set()
    for clause in clauses(first):
        for alt in other:
            for i, _, size in SequenceMatcher(None, clause, alt, autojunk=False).get_matching_blocks():
                if size >= 4:
                    matches.add(clause[i:i + size])
    return tuple(sorted(matches, key=lambda text: (-len(text), text))[:3])


def unresolved_verification_regions(decisions, run_id=""):
    by_span = {}
    for item in decisions:
        if not isinstance(item, dict) or item.get("decision") not in ("kept", "partially_filtered"):
            continue
        evidence = item.get("evidence")
        if not isinstance(evidence, dict):
            evidence = {}
        if not (item.get("reason") in FAILED_VERIFICATION_REASONS
                or item.get("reason") == "cue_mapping_mismatch" or item.get("repair_candidate")
                or item.get("unmatched_cues") or evidence.get("verification_issue")):
            continue
        start, end = item.get("start_ms"), item.get("end_ms")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            continue
        retry = str(evidence["retry_text"]) if evidence.get("retry_text") is not None else None
        verified = str(evidence.get("verification_text") or "")
        original = str(item.get("text") or "")
        engine = str(evidence.get("verification_engine") or "")
        issue = str(evidence.get("verification_issue") or "")
        first = original if retry is None else retry
        shared = _shared_fragments(first, verified) if engine == "qwen" and not issue else ()
        region = VerificationRegion(start, end, original, retry, verified, engine, item.get("reason", ""), issue,
                                    shared, run_id)
        previous = by_span.get((start, end))
        if previous is None or (bool(retry) + bool(verified)) > (bool(previous.retry) + bool(previous.verification)):
            by_span[start, end] = region
    return tuple(by_span[k] for k in sorted(by_span))


def weak_repetition_regions(report):
    """Join consecutive weak, low-confidence readings only after independent decoding."""
    group = []

    def make_region():
        if len(group) < 3:
            return None
        first, last = group[0], group[-1]
        return VerificationRegion(
            first.start_ms, last.end_ms, " / ".join(ev.primary_text for ev in group), None,
            " / ".join(ev.secondary_text or "（空读数）" for ev in group),
            "qwen", "weak_repeated_short", "looping_reading", (), first.asr_run_id,
        )

    for ev in sorted(getattr(report, "evidence", ()), key=lambda e: e.start_ms):
        codes = set(ev.reason_codes or ())
        if "weak_repeated_short" not in codes:
            continue
        disagree = ("qwen_empty" in codes or any(k.startswith("dual_model_disagreement_") for k in codes)
                    or "qwen_pure_filler" in codes)
        eligible = (disagree and "secondary_not_run" not in codes
                    and ev.decision == "shadow_candidate_recognition_error"
                    and normalize(ev.primary_text) != normalize(ev.secondary_text))
        if group and (not eligible or normalize(group[-1].primary_text) != normalize(ev.primary_text)
                      or group[-1].asr_run_id != ev.asr_run_id
                      or not 0 <= ev.start_ms - group[-1].end_ms <= 2500):
            if region := make_region():
                yield region
            group.clear()
        if eligible:
            group.append(ev)
    if region := make_region():
        yield region


def unresolved_verification_spans(decisions):
    return tuple((r.start_ms, r.end_ms) for r in unresolved_verification_regions(decisions))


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
