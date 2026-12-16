"""Summarize published projects and optionally replay cached candidate decisions offline."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_BUNDLED_RUNTIME = ROOT / "AppData" / "gap-review-runtime"
if _BUNDLED_RUNTIME.is_dir() and str(_BUNDLED_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_BUNDLED_RUNTIME))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summarize(state_path, replay):
    from app.core.bk_asr.asr_evidence import ASREvidenceTrack
    from app.core.bk_asr.hallucination_audit import unresolved_verification_spans
    from app.core.bk_asr.row_retranscriber import (
        MultiPassCandidate, MultiPassRowResult, RowRetranscribeResult, with_verification_spans,
    )
    from app.core.bk_asr.relisten_groups import group_relisten_rows

    state = read_json(state_path)
    published = state.get("reviewed_subtitle") or {}
    output = Path(published.get("output_path") or "")
    raw = Path(state.get("subtitle_path") or "")
    if not raw.is_file() or not output.is_file():
        raise ValueError("缺少原字幕或发布文件")
    for path, key in ((raw, "source_sha256"), (output, "output_sha256")):
        if sha256(path.read_bytes()).hexdigest() != published.get(key):
            raise ValueError("文件与发布记录不一致")
    raw_count = len(re.findall(r"(?m)^\s*\d+\s*\n\d+:\d+:\d+[,.]\d+ --> ", raw.read_text(encoding="utf-8-sig")))
    if not raw_count:
        raise ValueError("没有可计数的原始 SRT 行")
    entries = read_json(state_path.parent / "relisten_cache" / state_path.name)["entries"]
    verification_spans = None
    if replay and state.get("project_id"):
        track = ASREvidenceTrack.load(state_path.with_name(f"asr_evidence.{state['project_id']}.json"))
        if track and (not state.get("audio_sha256") or track.audio_sha256 == state["audio_sha256"]):
            verification_spans = unresolved_verification_spans(track.derived_verification.decisions)
    windows, historical = set(), defaultdict(set)
    stats = Counter()
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        data = entry.get("data")
        kind = entry.get("kind") or (data.get("kind") if isinstance(data, dict) else None)
        if kind not in ("row", "multipass"):
            continue
        if not isinstance(data, dict):
            raise ValueError(f"{kind} 重听记录缺少有效的 data")
        d = data
        stats["readings"] += 1
        span = (d["start_ms"], d["end_ms"])
        if not d.get("is_merged"):
            windows.add(span)
        elif d.get("member_spans"):
            windows.update(map(tuple, d["member_spans"]))
        else:
            stats["old_merged"] += 1
        old_text = d.get("recommended_text", "")
        if kind == "row":
            old = RowRetranscribeResult.from_dict(d)
            mp = old.to_multipass_result()
            # Historical scores come from the saved record. from_dict drops scores
            # made under an older scoring version, which is what replay should see.
            saved_fit = ((d.get("chinese_gloss_map") or {}).get(old_text) or {}).get("fit", "")
            rec = MultiPassCandidate(text=old_text, fit=str(saved_fit or "")) if old_text else None
        else:
            mp = MultiPassRowResult.from_dict(d)
            rec = next((MultiPassCandidate.from_dict(c) for c in d.get("candidates", [])
                        if c.get("text") == old_text and old_text), None)
        if rec and rec.context_fit == "unlikely":
            historical[span].add(rec.text)
            stats["old_unlikely"] += 1
        if replay:
            mp = with_verification_spans(mp, verification_spans)
            best = mp.candidate_for(mp.recommended_text)
            if mp.needs_audition:
                stats["audition"] += 1
            for c in mp.candidates:
                if c.chinese_gloss and (c.context_fit == "unlikely" or re.search(r"[ぁ-ゖァ-ヺヽヾゝゞｦ-ﾝ]", c.chinese_gloss)):
                    stats["suspect_gloss"] += 1
                    stats["unsafe_gloss"] += bool(c.reusable_gloss)
            if best and not mp.needs_audition and best.risky:
                stats["unsafe_default"] += 1
            if rec and rec.context_fit == "unlikely" and best and best.context_fit == "good":
                stats["good_alternative"] += 1
    for sid in published["segment_ids"]:
        seg = state["segments"][sid]
        if seg.get("review_status") != "frozen":
            continue
        text = seg["current_source_text"]
        choice = seg.get("relisten_choice") or {}
        if choice.get("text") == text:
            if choice.get("high_risk"):
                stats["explicit" if choice.get("explicit") else "unconfirmed"] += 1
        elif text in historical[(seg["start_ms"], seg["end_ms"])]:
            stats["unknown"] += 1
    groups = group_relisten_rows([(i, "", a, b, "") for i, (a, b) in enumerate(sorted(windows))])
    print(f"{state_path.parent.name}  原始 {raw_count} 行；每百行重听 {100*len(windows)/raw_count:.2f}"
          f"（{len(windows)} 行），预计试听 {100*len(groups)/raw_count:.2f} 段（{len(groups)} 段）；"
          f"高风险入成品：未单独确认 {stats['unconfirmed']}，已单独确认 {stats['explicit']}，"
          f"历史推荐命中但确认未知 {stats['unknown']}")
    if stats["old_merged"]:
        print(f"  {stats['old_merged']} 个旧合并记录缺少成员时间，单行统计仅计有时间记录的成员")
    if replay:
        from app.core.bk_asr import asr_verifier as _av
        _av._to_hiragana("漢字")
        kakasi_status = "可用" if _av._KAKASI_CONVERTER is not None else "不可用"
        print(f"  回放 {stats['readings']} 项重听记录（读音库 pykakasi={kakasi_status}）；原推荐评为疑幻觉 {stats['old_unlikely']}，"
              f"改推 good 备选 {stats['good_alternative']}，需试听 {stats['audition']}，"
              f"高风险仍默认选中 {stats['unsafe_default']}")
        print(f"  仍可复用的疑幻觉或含假名译文 {stats['unsafe_gloss']}/{stats['suspect_gloss']}")
    return not (stats["unsafe_default"] or stats["unsafe_gloss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="*", type=Path, help="项目目录，默认最近六个有重听缓存的项目")
    parser.add_argument("--replay", action="store_true", help="显示当前排序规则对历史缓存的处理结果")
    args = parser.parse_args()
    if args.projects:
        states = [p for directory in args.projects for p in directory.glob("translation_state*.json")]
        if any(not list(d.glob("translation_state*.json")) for d in args.projects):
            parser.error("指定目录缺少 translation_state")
    else:
        states = sorted((p for p in (ROOT / "work-dir").glob("*/translation_state*.json")
                         if (p.parent / "relisten_cache" / p.name).is_file()),
                        key=lambda p: p.stat().st_mtime, reverse=True)[:6]
    if not states:
        parser.error("未找到有状态文件的项目")
    success = True
    with TemporaryDirectory(prefix="relisten-report-") as profile:
        os.environ["VIDEOCAPTIONER_DATA_ROOT"] = profile
        try:
            for path in states:
                try:
                    success = summarize(path, args.replay) and success
                except (OSError, ValueError, KeyError) as exc:
                    print(f"{path.parent.name}：无法统计：{exc}", file=sys.stderr)
                    success = False
        finally:
            logging.shutdown()
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
