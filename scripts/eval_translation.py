"""Translation core benchmark & A/B evaluation harness.

Works identically across the pre-refactor baseline and v2.2 phases so every stage
can be quantitatively and blindly evaluated on fixed ASR inputs with configured
provider credentials (Gemini, DeepSeek, OpenAI-compatible, or local endpoints).
"""

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor.translate import OpenAITranslator


PROVIDER_SETTINGS_KEYS = {
    "gemini": ("Gemini_API_Base", "Gemini_API_Key", "Gemini_Model"),
    "deepseek": ("DeepSeek_API_Base", "DeepSeek_API_Key", "DeepSeek_Model"),
    "openai": ("OpenAI_API_Base", "OpenAI_API_Key", "OpenAI_Model"),
    "siliconcloud": ("SiliconCloud_API_Base", "SiliconCloud_API_Key", "SiliconCloud_Model"),
    "ollama": ("Ollama_API_Base", "Ollama_API_Key", "Ollama_Model"),
    "lmstudio": ("LM_Studio_API_Base", "LM_Studio_API_Key", "LM_Studio_Model"),
}


def load_provider_config(provider: str, settings_path: Path) -> Dict[str, str]:
    key = provider.lower().replace("-", "").replace("_", "")
    if key not in PROVIDER_SETTINGS_KEYS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose from: {sorted(PROVIDER_SETTINGS_KEYS)}")
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    llm = raw.get("LLM") or {}
    base_k, key_k, model_k = PROVIDER_SETTINGS_KEYS[key]
    base_url = str(llm.get(base_k) or "").strip()
    api_key = str(llm.get(key_k) or "").strip()
    model = str(llm.get(model_k) or "").strip()
    if not base_url or not api_key or not model:
        raise ValueError(f"Incomplete '{provider}' config in {settings_path} (base/key/model required)")
    return {"provider": key, "base_url": base_url, "api_key": api_key, "model": model}


class _APISpy:
    """Thread-safe wrapper around client.chat.completions.create for A/B telemetry."""

    def __init__(self, wrapped_fn):
        self._wrapped = wrapped_fn
        self._lock = threading.Lock()
        self.api_calls = 0
        self.error_calls = 0
        self.http_429_count = 0
        self.http_5xx_count = 0
        self.finish_reason_length_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.format_types_seen: List[str] = []
        self.errors: List[str] = []

    def __call__(self, *args, **kwargs):
        fmt = kwargs.get("response_format")
        fmt_type = fmt.get("type") if isinstance(fmt, dict) else "none"
        with self._lock:
            self.api_calls += 1
            self.format_types_seen.append(str(fmt_type))
        try:
            resp = self._wrapped(*args, **kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            with self._lock:
                self.error_calls += 1
                if status == 429:
                    self.http_429_count += 1
                elif isinstance(status, int) and status >= 500:
                    self.http_5xx_count += 1
                self.errors.append(f"{type(exc).__name__}({status}): {str(exc)[:160]}")
            raise
        usage = getattr(resp, "usage", None)
        choices = getattr(resp, "choices", None) or []
        finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
        with self._lock:
            if finish_reason == "length":
                self.finish_reason_length_count += 1
            if usage is not None:
                self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
        return resp

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "api_calls": self.api_calls,
                "error_calls": self.error_calls,
                "http_429_count": self.http_429_count,
                "http_5xx_count": self.http_5xx_count,
                "finish_reason_length_count": self.finish_reason_length_count,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "format_types_seen": list(self.format_types_seen),
                "errors": list(self.errors[:20]),
            }


def _norm_hash(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()[:16]


def run_eval(args) -> Dict[str, Any]:
    cfg_info = load_provider_config(args.provider, args.settings)
    model = args.model or cfg_info["model"]
    source_data = ASRData.from_subtitle_file(str(args.input))
    segs = source_data.segments[: args.limit] if args.limit and args.limit > 0 else list(source_data.segments)
    if not segs:
        raise ValueError(f"No segments loaded from {args.input}")

    input_snapshot = [
        {
            "index": i,
            "start_time": s.start_time,
            "end_time": s.end_time,
            "text": s.text,
            "segment_id": getattr(s, "segment_id", ""),
        }
        for i, s in enumerate(segs, 1)
    ]
    sample = ASRData([
        ASRDataSeg(s.text, s.start_time, s.end_time, segment_id=getattr(s, "segment_id", ""))
        for s in segs
    ])

    custom_prompt = ""
    if args.prompt_file and args.prompt_file.is_file():
        custom_prompt = args.prompt_file.read_text(encoding="utf-8").strip()

    translator = OpenAITranslator(
        thread_num=args.threads,
        batch_num=args.batch_size,
        target_language=args.target_language,
        model=model,
        custom_prompt=custom_prompt,
        is_reflect=args.reflect,
        temperature=args.temperature,
        timeout=args.timeout,
        use_cache=not args.no_cache,
        base_url=cfg_info["base_url"],
        api_key=cfg_info["api_key"],
    )
    spy = _APISpy(translator.client.chat.completions.create)
    translator.client.chat.completions.create = spy

    started = time.perf_counter()
    run_error = None
    result_data: Optional[ASRData] = None
    try:
        result_data = translator.translate_subtitle(sample)
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
    finally:
        elapsed = round(time.perf_counter() - started, 3)
        translator.stop()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing_translations = 0
    unapproved_overwrites = 0
    proposed_corrections = 0
    review_notes = 0
    timestamps_preserved = False

    if result_data is not None:
        timestamps_preserved = (
            len(result_data.segments) == len(input_snapshot)
            and all(
                (seg.start_time, seg.end_time) == (orig["start_time"], orig["end_time"])
                for seg, orig in zip(result_data.segments, input_snapshot)
            )
        )
        for orig, seg in zip(input_snapshot, result_data.segments):
            if seg.text != orig["text"]:
                unapproved_overwrites += 1
            tr = (seg.translated_text or "").strip()
            if not tr or tr == "ERROR":
                missing_translations += 1
            corr = (getattr(seg, "corrected_text", "") or "").strip()
            if corr and corr != orig["text"]:
                proposed_corrections += 1
            note = (getattr(seg, "translation_note", "") or "").strip()
            if note:
                review_notes += 1
            rows.append({
                "index": orig["index"],
                "segment_id": getattr(seg, "segment_id", ""),
                "start_time": seg.start_time,
                "end_time": seg.end_time,
                "original_text": orig["text"],
                "output_original_text": seg.text,
                "corrected_text": corr or None,
                "translated_text": tr,
                "translation_basis": getattr(seg, "translation_basis", ""),
                "basis_text_hash": getattr(seg, "basis_text_hash", ""),
                "translation_note": note,
            })
        result_data.to_srt(layout="原文在上", save_path=str(out_dir / f"{args.tag}.zh.srt"))

    missing_translations += max(0, len(input_snapshot) - len(rows))
    core_metrics = None
    metrics_obj = getattr(translator, "metrics", None)
    if metrics_obj is not None and hasattr(metrics_obj, "to_dict"):
        core_metrics = metrics_obj.to_dict()

    report = {
        "tag": args.tag,
        "provider": cfg_info["provider"],
        "base_url_host": cfg_info["base_url"].split("//", 1)[-1].split("/", 1)[0],
        "model": model,
        "input_file": str(args.input),
        "input_segments": len(input_snapshot),
        "output_segments": len(rows),
        "batch_size": args.batch_size,
        "threads": args.threads,
        "temperature": args.temperature,
        "target_language": args.target_language,
        "use_cache": not args.no_cache,
        "reflect": bool(args.reflect),
        "elapsed_seconds": elapsed,
        "status": "ok" if (run_error is None and missing_translations == 0 and unapproved_overwrites == 0 and timestamps_preserved) else "error",
        "error": run_error,
        "integrity": {
            "missing_rows": max(0, len(input_snapshot) - len(rows)),
            "missing_translations": missing_translations,
            "unapproved_original_overwrites": unapproved_overwrites,
            "timestamps_preserved": timestamps_preserved,
            "proposed_corrections": proposed_corrections,
            "review_notes": review_notes,
        },
        "api_spy": spy.summary(),
        "core_metrics": core_metrics,
        "negotiated_format_level": getattr(translator, "_format_level", None),
        "rows": rows,
    }
    report_path = out_dir / f"{args.tag}.report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console summary (never prints keys)
    summary = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return report


def compare_reports(args) -> None:
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag_a, tag_b = a["tag"], b["tag"]
    sa, sb = a["api_spy"], b["api_spy"]
    ia, ib = a["integrity"], b["integrity"]

    lines = [
        f"# Translation A/B Evaluation: `{tag_a}` vs `{tag_b}`",
        "",
        f"- **Model**: `{a['model']}` vs `{b['model']}`",
        f"- **Input**: `{a['input_file']}` ({a['input_segments']} segments)",
        "",
        "## 1. Quantitative Comparison",
        "",
        f"| Metric | {tag_a} | {tag_b} | Delta (B - A) |",
        "| --- | ---: | ---: | ---: |",
    ]

    def add_row(label, va, vb):
        delta = (vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else "-"
        if isinstance(delta, float):
            delta = f"{delta:+.3f}"
        elif isinstance(delta, int):
            delta = f"{delta:+d}"
        lines.append(f"| {label} | {va} | {vb} | {delta} |")

    def missing_translations(report):
        valid_indices = {
            row["index"] for row in report.get("rows", [])
            if (row.get("translated_text") or "").strip() not in ("", "ERROR")
        }
        return len(set(range(1, report["input_segments"] + 1)) - valid_indices)

    add_row("Status", a["status"], b["status"])
    add_row("Missing rows", ia["missing_rows"], ib["missing_rows"])
    add_row("Missing translations (including absent rows)", missing_translations(a), missing_translations(b))
    add_row("Unapproved original overwrites", ia["unapproved_original_overwrites"], ib["unapproved_original_overwrites"])
    add_row("Proposed corrections", ia["proposed_corrections"], ib["proposed_corrections"])
    add_row("Review notes", ia["review_notes"], ib["review_notes"])
    add_row("API calls", sa["api_calls"], sb["api_calls"])
    add_row("Error calls", sa["error_calls"], sb["error_calls"])
    add_row("HTTP 429 count", sa["http_429_count"], sb["http_429_count"])
    add_row("Length truncations", sa["finish_reason_length_count"], sb["finish_reason_length_count"])
    add_row("Prompt tokens", sa["prompt_tokens"], sb["prompt_tokens"])
    add_row("Completion tokens", sa["completion_tokens"], sb["completion_tokens"])
    add_row("Total tokens", sa["total_tokens"], sb["total_tokens"])
    add_row("Elapsed seconds", a["elapsed_seconds"], b["elapsed_seconds"])
    add_row("Negotiated format level", a.get("negotiated_format_level"), b.get("negotiated_format_level"))

    # Randomized blind rating sheet
    rng = random.Random(args.seed)
    blind_lines = [
        f"# Blind A/B Semantic Rating Sheet (`{tag_a}` vs `{tag_b}`)",
        "",
        "Rate each changed row as `1` (Option 1 better), `2` (Option 2 better), or `=` (tie).",
        "",
        "| # | Source (ASR) | Option 1 | Option 2 | Score (1/2/=) | Notes |",
        "| ---: | --- | --- | --- | :---: | --- |",
    ]
    key_map = []
    rows_a = {r["index"]: r for r in a.get("rows", [])}
    rows_b = {r["index"]: r for r in b.get("rows", [])}
    cue_fields = ("original_text", "start_time", "end_time")
    comparable = 0
    source_mismatches = 0
    for idx in sorted(rows_a.keys() & rows_b.keys()):
        ra, rb = rows_a[idx], rows_b[idx]
        if not ra.get("original_text") or any(ra.get(field) != rb.get(field) for field in cue_fields):
            source_mismatches += 1
            continue
        ta = (ra.get("translated_text") or "").strip()
        tb = (rb.get("translated_text") or "").strip()
        if ta in ("", "ERROR") or tb in ("", "ERROR"):
            continue
        comparable += 1
        ca = ra.get("corrected_text")
        cb = rb.get("corrected_text")
        if ta == tb and ca == cb and not args.include_identical:
            continue
        flip = rng.choice([False, True])
        opt1 = (tb, cb) if flip else (ta, ca)
        opt2 = (ta, ca) if flip else (tb, cb)
        key_map.append({"index": idx, "option_1": tag_b if flip else tag_a, "option_2": tag_a if flip else tag_b})

        def _fmt(tr, corr):
            text = (tr or "").replace("|", "\\|")
            if corr:
                safe_corr = corr.replace("|", "\\|")
                text += f" *(corr: {safe_corr})*"
            return text

        src = (ra.get("original_text") or rb.get("original_text") or "").replace("|", "\\|")
        blind_lines.append(f"| {idx} | {src} | {_fmt(*opt1)} | {_fmt(*opt2)} |  |  |")

    coverage = f"Comparable pairs: {comparable}. Source mismatches: {source_mismatches}."
    if not comparable:
        coverage += " No paired translations are available for semantic evaluation."
    lines.extend(["", coverage])
    blind_lines.insert(2, coverage + "\n")
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "blind_ab.md").write_text("\n".join(blind_lines) + "\n", encoding="utf-8")
    (out_dir / "blind_ab_key.json").write_text(
        json.dumps({"seed": args.seed, "tag_a": tag_a, "tag_b": tag_b, "rows": key_map}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote comparison.md, blind_ab.md ({len(key_map)} differing rows), and blind_ab_key.json to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="VideoCaptioner translation core benchmark & A/B harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a single translation evaluation pass")
    run_p.add_argument("--provider", default="gemini", help="Provider in settings.json (gemini/deepseek/openai/...)")
    run_p.add_argument("--settings", type=Path, default=ROOT / "AppData/settings.json")
    run_p.add_argument("--model", default="", help="Optional model override")
    run_p.add_argument("--input", type=Path, required=True)
    run_p.add_argument("--limit", type=int, default=0, help="Limit to first N cues (0 = all)")
    run_p.add_argument("--batch-size", type=int, default=20)
    run_p.add_argument("--threads", type=int, default=2)
    run_p.add_argument("--temperature", type=float, default=0.3)
    run_p.add_argument("--timeout", type=int, default=90)
    run_p.add_argument("--target-language", default="简体中文")
    run_p.add_argument("--prompt-file", type=Path, default=None)
    run_p.add_argument("--reflect", action="store_true")
    run_p.add_argument("--no-cache", action="store_true")
    run_p.add_argument("--tag", required=True)
    run_p.add_argument("--output-dir", type=Path, default=ROOT / "benchmarks/translation-v2")

    cmp_p = sub.add_parser("compare", help="Compare two evaluation reports and emit blind A/B sheet")
    cmp_p.add_argument("--a", required=True)
    cmp_p.add_argument("--b", required=True)
    cmp_p.add_argument("--out", required=True)
    cmp_p.add_argument("--seed", type=int, default=42)
    cmp_p.add_argument("--include-identical", action="store_true")

    args = parser.parse_args()
    if args.cmd == "run":
        run_eval(args)
    else:
        compare_reports(args)


if __name__ == "__main__":
    main()
