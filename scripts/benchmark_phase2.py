"""Phase 2 offline calibration & A/B benchmark for Global DP Segmenter and Shadow Mode ASRVerifier.

Evaluates strictly on frozen Phase 1 real GPU ASR evidence artifacts (START-606-C and MIMK-138-C):
1. Global DP Segmenter vs Production (ja-refiner-v3), including a reproducible weight/threshold
   calibration sweep + frozen-baseline multi-metric comparison via `scripts/eval_baseline.py`.
2. Shadow Mode ASRVerifier (3-stage AnomalyDetector -> Qwen3ASRLocalVerifier -> DecisionEngine),
   comparing original-only vs MDX-vocal-corroborated gating and measuring real precision/recall
   against START-606-C's 8 missed spoken references, outside-reference BGM gaps, single-kana loop,
   and alignment anomalies.

Never mutates frozen baselines, production code, or Layer 1 raw_evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_diagnostics import detect_alignment_anomalies
from app.core.bk_asr.asr_evidence import ASREvidenceTrack
from app.core.bk_asr.asr_verifier import ASRVerifier, ASRVerifierConfig
from app.core.bk_asr.dp_segmenter import DPSegmenterConfig, segment_evidence_dp
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text
from scripts.eval_baseline import evaluate_run, render_comparison_markdown

OUT_DIR = ROOT / "benchmarks" / "phase2-dp-and-verifier"

_KATA_END = re.compile(r"[ァ-ヺー]$")
_KATA_START = re.compile(r"^[ァ-ヺー]")
_KANJI_END = re.compile(r"[一-龥]$")
_HIRA_SHORT_START = re.compile(r"^[ぁ-ゖ]{1,2}(?:[、。！？?!]|$|\s)")
_BOUND_START = re.compile(
    r"^(?:[、。，．,.！？!?…・っーゃゅょァィゥェォッャュョ]|を|が|に|へ|の|は(?!い|は|あ)|で(?!も|は|き|す)|ます|です|ない|った|って|て(?:\s|る|い)|し(?:\s|よう|て|た)|けど|けれど|から|のに|ので|ね[。！？]?$|よ[。！？]?$)"
)


def _write_srt(segments: Sequence[ASRDataSeg], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ASRData(list(segments)).to_srt(), encoding="utf-8")


def _structural_metrics(
    cues: Sequence[ASRDataSeg],
    track: ASREvidenceTrack,
    *,
    expected_norm: str,
) -> Dict[str, Any]:
    kata_chops = 0
    kanji_okuri_chops = 0
    bound_starts = 0
    over_30_chars = 0
    over_8500_ms = 0
    under_400_ms = 0
    overlaps = 0
    char_lens: List[int] = []
    durs_ms: List[int] = []

    for idx, seg in enumerate(cues):
        txt = seg.text.strip()
        nlen = len(normalize_asr_text(txt))
        dur = max(0, seg.end_time - seg.start_time)
        char_lens.append(nlen)
        durs_ms.append(dur)
        if nlen > 30:
            over_30_chars += 1
        if dur > 8500:
            over_8500_ms += 1
        if dur < 400:
            under_400_ms += 1
        if idx > 0:
            prev = cues[idx - 1]
            prev_txt = prev.text.strip()
            gap_ms = seg.start_time - prev.end_time
            if gap_ms < 0:
                overlaps += 1
            if gap_ms < 300:
                if _KATA_END.search(prev_txt) and _KATA_START.match(txt):
                    kata_chops += 1
                if _KANJI_END.search(prev_txt) and _HIRA_SHORT_START.match(txt):
                    kanji_okuri_chops += 1
                if _BOUND_START.match(txt):
                    bound_starts += 1

    actual_norm = normalize_asr_text("".join(seg.text for seg in cues))
    align = detect_alignment_anomalies(track)
    drift_count = int(align["by_reason_code"].get("projection_boundary_drift", 0))
    char_lens_sorted = sorted(char_lens)
    durs_sorted = sorted(durs_ms)

    def _p(arr: List[int], q: float) -> int:
        if not arr:
            return 0
        return arr[min(len(arr) - 1, int(q * (len(arr) - 1)))]

    return {
        "cue_count": len(cues),
        "char_preserved": actual_norm == expected_norm,
        "raw_digest_intact": track.raw_evidence.verify_integrity(),
        "overlaps": overlaps,
        "kata_chops": kata_chops,
        "kanji_okuri_chops": kanji_okuri_chops,
        "bound_starts": bound_starts,
        "over_30_chars": over_30_chars,
        "over_8500_ms": over_8500_ms,
        "under_400_ms": under_400_ms,
        "projection_boundary_drift": drift_count,
        "total_alignment_anomalies": align["total_anomalies"],
        "char_len_p50": _p(char_lens_sorted, 0.50),
        "char_len_max": char_lens_sorted[-1] if char_lens_sorted else 0,
        "dur_ms_p50": _p(durs_sorted, 0.50),
        "dur_ms_max": durs_sorted[-1] if durs_sorted else 0,
    }


def _slice_window_cues(cues: Sequence[ASRDataSeg], start_ms: int, end_ms: int) -> List[str]:
    out = []
    for i, c in enumerate(cues, 1):
        if min(c.end_time, end_ms) > max(c.start_time, start_ms):
            out.append(f"#{i} [{c.start_time/1000:.2f}-{c.end_time/1000:.2f}s, {len(normalize_asr_text(c.text))}ch]: {c.text}")
    return out


def run_dp_benchmark() -> Dict[str, Any]:
    datasets = {
        "START-606-C": {
            "evidence_json": ROOT / "benchmarks/phase1-evidence-baseline/START-606-C/START-606-C.asr_evidence.json",
            "prod_srt": ROOT / "benchmarks/phase1-evidence-baseline/START-606-C/START-606-C.ja.srt",
            "baseline_dir": ROOT / "benchmarks/baseline-START-606-C",
            "audio_wav": ROOT / "benchmarks/baseline-START-606-C/mono.wav",
            "windows": {
                "katakana_tablet_108_118s": (108000, 118000),
                "robotic_reverb_517_538s": (517000, 538000),
            },
        },
        "MIMK-138-C": {
            "evidence_json": ROOT / "benchmarks/phase1-evidence-baseline/MIMK-138-C/MIMK-138-C.asr_evidence.json",
            "prod_srt": ROOT / "benchmarks/phase1-evidence-baseline/MIMK-138-C/MIMK-138-C.ja.srt",
            "baseline_dir": None,
            "audio_wav": ROOT / "benchmarks/accuracy-MIMK-138-C/mono.wav",
            "windows": {
                "compound_verb_127_138s": (127000, 138000),
                "kanji_compound_202_209s": (202000, 209000),
            },
        },
    }

    profiles: List[Tuple[str, DPSegmenterConfig]] = [
        ("dp-calibrated", DPSegmenterConfig(version="dp-segmenter-v1-calibrated")),
        (
            "dp-compact-22",
            DPSegmenterConfig(
                version="dp-segmenter-v1-compact22",
                target_max_chars=22,
                soft_max_chars=26,
            ),
        ),
        (
            "dp-with-onset-clamp",
            DPSegmenterConfig(
                version="dp-segmenter-v1-clamped",
                clamp_stretched_onset=True,
            ),
        ),
        (
            "dp-weak-semantic-ablation",
            DPSegmenterConfig(
                version="dp-segmenter-v1-weaksem",
                pen_split_katakana_run=1.5,
                pen_split_kanji_okurigana=1.5,
                pen_split_kanji_compound=1.0,
                pen_split_bound_right_start=1.5,
            ),
        ),
    ]

    dp_results: Dict[str, Any] = {}
    eval_reports_start606: List[Dict[str, Any]] = []

    for clip_id, cfg in datasets.items():
        track = ASREvidenceTrack.load(cfg["evidence_json"])
        assert track is not None
        orig_digest = track.raw_evidence.raw_evidence_digest
        prod_cues = [
            ASRDataSeg(c.text, c.start_ms, c.end_ms, segment_id=c.segment_id, source_word_ids=c.source_word_ids)
            for c in track.subtitle_projection.cues
        ]
        expected_norm = normalize_asr_text("".join(c.text for c in prod_cues))

        clip_out_dir = OUT_DIR / "dp" / clip_id
        clip_out_dir.mkdir(parents=True, exist_ok=True)

        entries: Dict[str, Any] = {}
        prod_struct = _structural_metrics(prod_cues, track, expected_norm=expected_norm)
        prod_entry: Dict[str, Any] = {
            "runtime_ms": 0.0,
            "used_fallback": False,
            "clamped_onsets": 0,
            "structural": prod_struct,
            "windows": {
                wname: _slice_window_cues(prod_cues, ws, we)
                for wname, (ws, we) in cfg["windows"].items()
            },
        }
        if cfg["baseline_dir"] is not None:
            ev_rep = evaluate_run(
                cfg["baseline_dir"],
                cfg["prod_srt"],
                evidence_json=cfg["evidence_json"],
                audio_wav=cfg["audio_wav"],
                run_id="prod-ja-refiner-v3",
            )
            prod_entry["baseline_eval"] = ev_rep
            eval_reports_start606.append(ev_rep)
            (clip_out_dir / "prod-ja-refiner-v3.eval.json").write_text(
                json.dumps(ev_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        entries["prod-ja-refiner-v3"] = prod_entry

        for pname, dp_cfg in profiles:
            res = segment_evidence_dp(track, config=dp_cfg)
            proj_track = res.build_projected_track(track)
            assert proj_track.raw_evidence.raw_evidence_digest == orig_digest
            assert track.raw_evidence.raw_evidence_digest == orig_digest

            srt_path = clip_out_dir / f"{pname}.ja.srt"
            ev_path = clip_out_dir / f"{pname}.asr_evidence.json"
            _write_srt(res.segments, srt_path)
            proj_track.save(ev_path, keep_backup=False)

            struct = _structural_metrics(res.segments, proj_track, expected_norm=expected_norm)
            entry: Dict[str, Any] = {
                "runtime_ms": res.elapsed_ms,
                "total_cost": res.total_cost,
                "cost_breakdown": res.cost_breakdown,
                "used_fallback": res.used_fallback,
                "fallback_reason": res.fallback_reason,
                "clamped_onsets": res.clamped_onset_count,
                "structural": struct,
                "windows": {
                    wname: _slice_window_cues(res.segments, ws, we)
                    for wname, (ws, we) in cfg["windows"].items()
                },
            }
            if cfg["baseline_dir"] is not None:
                ev_rep = evaluate_run(
                    cfg["baseline_dir"],
                    srt_path,
                    evidence_json=ev_path,
                    audio_wav=cfg["audio_wav"],
                    run_id=pname,
                )
                entry["baseline_eval"] = ev_rep
                eval_reports_start606.append(ev_rep)
                (clip_out_dir / f"{pname}.eval.json").write_text(
                    json.dumps(ev_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            entries[pname] = entry

        dp_results[clip_id] = entries

    if eval_reports_start606:
        cmp_md = render_comparison_markdown(
            eval_reports_start606,
            title="START-606-C Phase 2：生产分句 (ja-refiner-v3) vs 全局 DP 分句校准对照",
        )
        (OUT_DIR / "dp" / "START-606-C" / "comparison.md").write_text(cmp_md, encoding="utf-8")

    return dp_results


def _score_verifier_against_start606_refs(
    report_dict: Dict[str, Any],
    track: ASREvidenceTrack,
    ref_json_path: Path,
) -> Dict[str, Any]:
    ref_doc = json.loads(ref_json_path.read_text(encoding="utf-8"))
    refs = ref_doc["cues"]
    cues = track.subtitle_projection.cues

    missed_refs: List[Dict[str, Any]] = []
    for idx, r in enumerate(refs, 1):
        rs, re_ = int(r["start_ms"]), int(r["end_ms"])
        ov = sum(max(0, min(re_, c.end_ms) - max(rs, c.start_ms)) for c in cues)
        if ov < 150:
            missed_refs.append({"idx": idx, **r})

    ev_list = report_dict["evidence"]
    missing_evs = [e for e in ev_list if e["error_category"] == "missing_speech"]
    active_missing = [
        e for e in missing_evs if e["decision"] in ("shadow_candidate_missing", "shadow_logged")
    ]
    suppressed_missing = [e for e in missing_evs if e["decision"] == "shadow_noise_suppressed"]

    recalled_ref_indices = set()
    active_hit_missed = 0
    active_hit_partial = 0
    active_outside = 0
    confirmed_examples: List[Dict[str, Any]] = []

    for e in active_missing:
        a, b = int(e["start_ms"]), int(e["end_ms"])
        m_hits = [r["idx"] for r in missed_refs if min(b, int(r["end_ms"])) - max(a, int(r["start_ms"])) >= 120]
        a_hits = [i for i, r in enumerate(refs, 1) if min(b, int(r["end_ms"])) - max(a, int(r["start_ms"])) >= 120]
        if m_hits:
            active_hit_missed += 1
            recalled_ref_indices.update(m_hits)
            confirmed_examples.append(
                {
                    "span_s": f"{a/1000:.2f}-{b/1000:.2f}",
                    "kind": "missed_ref",
                    "decision": e["decision"],
                    "qwen": e["secondary_text"],
                    "ref_texts": [refs[i - 1]["ja"] for i in m_hits],
                    "energy_db": e["energy_db"],
                }
            )
        elif a_hits:
            active_hit_partial += 1
        else:
            active_outside += 1
            confirmed_examples.append(
                {
                    "span_s": f"{a/1000:.2f}-{b/1000:.2f}",
                    "kind": "outside_ref",
                    "decision": e["decision"],
                    "qwen": e["secondary_text"],
                    "energy_db": e["energy_db"],
                }
            )

    rec_errors = [
        {
            "span_s": f"{e['start_ms']/1000:.2f}-{e['end_ms']/1000:.2f}",
            "suspect_type": e["suspect_type"],
            "decision": e["decision"],
            "primary": e["primary_text"],
            "qwen": e["secondary_text"],
            "reasons": e["reason_codes"],
        }
        for e in ev_list
        if e["error_category"] == "recognition_error"
    ]
    align_verified = [
        {
            "span_s": f"{e['start_ms']/1000:.2f}-{e['end_ms']/1000:.2f}",
            "decision": e["decision"],
            "primary": e["primary_text"],
            "qwen": e["secondary_text"],
            "reasons": e["reason_codes"],
        }
        for e in ev_list
        if e["error_category"] == "alignment_anomaly" and e["secondary_text"]
    ]

    return {
        "missed_ref_total": len(missed_refs),
        "missed_ref_recalled": len(recalled_ref_indices),
        "missed_ref_recalled_ids": sorted(recalled_ref_indices),
        "missed_ref_unrecalled": [
            {"idx": r["idx"], "span_s": f"{r['start_ms']/1000:.2f}-{r['end_ms']/1000:.2f}", "ja": r["ja"]}
            for r in missed_refs
            if r["idx"] not in recalled_ref_indices
        ],
        "missing_ev_total": len(missing_evs),
        "missing_ev_active": len(active_missing),
        "missing_ev_suppressed": len(suppressed_missing),
        "active_hit_missed_frags": active_hit_missed,
        "active_hit_partial_frags": active_hit_partial,
        "active_outside_ref_fp": active_outside,
        "confirmed_examples": confirmed_examples,
        "recognition_errors": rec_errors,
        "alignment_with_qwen_examples": align_verified[:10],
    }


def run_verifier_benchmark() -> Dict[str, Any]:
    out_vdir = OUT_DIR / "verifier"
    out_vdir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    # 1. START-606-C
    s_track = ASREvidenceTrack.load(
        ROOT / "benchmarks/phase1-evidence-baseline/START-606-C/START-606-C.asr_evidence.json"
    )
    assert s_track is not None
    s_digest_before = s_track.raw_evidence.raw_evidence_digest
    s_cues_before = [c.to_dict() for c in s_track.subtitle_projection.cues]
    s_orig_wav = ROOT / "benchmarks/baseline-START-606-C/mono.wav"
    s_mdx_wav = ROOT / "benchmarks/baseline-START-606-C/opening-9min.wav_mdx1.wav"
    s_ref_json = ROOT / "benchmarks/baseline-START-606-C/reference-v2-前9分钟.json"

    s_runs: Dict[str, Any] = {}
    modes = [
        ("orig-gate-only", None, False),
        ("mdx-gate-only", s_mdx_wav, False),
        ("orig-plus-qwen-shadow", None, True),
        ("mdx-plus-qwen-shadow", s_mdx_wav, True),
    ]
    for label, vocal_wav, use_qwen in modes:
        verifier = ASRVerifier(config=ASRVerifierConfig())
        rep = verifier.run_shadow(
            s_track,
            wav_path=s_orig_wav,
            vocal_wav_path=vocal_wav,
            run_secondary=use_qwen,
        )
        attached = rep.attach_shadow_evidence(s_track)
        assert s_track.raw_evidence.raw_evidence_digest == s_digest_before
        assert attached.raw_evidence.raw_evidence_digest == s_digest_before
        assert [c.to_dict() for c in attached.subtitle_projection.cues] == s_cues_before
        assert all(ev.mode == "shadow" for ev in rep.evidence)

        rep_dict = rep.to_dict()
        scored = _score_verifier_against_start606_refs(rep_dict, s_track, s_ref_json)
        (out_vdir / f"START-606-C.{label}.json").write_text(
            json.dumps({"report": rep_dict, "scored": scored}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        s_runs[label] = {
            "elapsed_ms": rep.elapsed_ms,
            "secondary_decode_count": rep.secondary_decode_count,
            "secondary_elapsed_ms": rep.secondary_elapsed_ms,
            "telemetry": rep.telemetry,
            "summary": rep.summary,
            "scored": scored,
        }
    results["START-606-C"] = s_runs

    # 2. MIMK-138-C
    m_track = ASREvidenceTrack.load(
        ROOT / "benchmarks/phase1-evidence-baseline/MIMK-138-C/MIMK-138-C.asr_evidence.json"
    )
    assert m_track is not None
    m_digest_before = m_track.raw_evidence.raw_evidence_digest
    m_cues_before = [c.to_dict() for c in m_track.subtitle_projection.cues]
    m_orig_wav = ROOT / "benchmarks/accuracy-MIMK-138-C/mono.wav"
    m_mdx_wav = ROOT / "benchmarks/accuracy-MIMK-138-C/opening-4min.wav_mdx1.wav"

    m_runs: Dict[str, Any] = {}
    for label, vocal_wav, use_qwen in (
        ("orig-gate-only", None, False),
        ("mdx-gate-only", m_mdx_wav if m_mdx_wav.is_file() else None, False),
        ("mdx-plus-qwen-shadow", m_mdx_wav if m_mdx_wav.is_file() else None, True),
    ):
        verifier = ASRVerifier(config=ASRVerifierConfig())
        rep = verifier.run_shadow(
            m_track,
            wav_path=m_orig_wav,
            vocal_wav_path=vocal_wav,
            run_secondary=use_qwen,
        )
        attached = rep.attach_shadow_evidence(m_track)
        assert m_track.raw_evidence.raw_evidence_digest == m_digest_before
        assert attached.raw_evidence.raw_evidence_digest == m_digest_before
        assert [c.to_dict() for c in attached.subtitle_projection.cues] == m_cues_before
        rep_dict = rep.to_dict()
        (out_vdir / f"MIMK-138-C.{label}.json").write_text(
            json.dumps(rep_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        m_runs[label] = {
            "elapsed_ms": rep.elapsed_ms,
            "secondary_decode_count": rep.secondary_decode_count,
            "secondary_elapsed_ms": rep.secondary_elapsed_ms,
            "telemetry": rep.telemetry,
            "summary": rep.summary,
            "confirmed_missing_examples": [
                {
                    "span_s": f"{e.start_ms/1000:.2f}-{e.end_ms/1000:.2f}",
                    "qwen": e.secondary_text,
                    "energy_db": e.energy_db,
                }
                for e in rep.evidence
                if e.decision == "shadow_candidate_missing"
            ],
            "recognition_errors": [
                {
                    "span_s": f"{e.start_ms/1000:.2f}-{e.end_ms/1000:.2f}",
                    "suspect_type": e.suspect_type,
                    "decision": e.decision,
                    "primary": e.primary_text,
                    "qwen": e.secondary_text,
                    "reasons": e.reason_codes,
                }
                for e in rep.evidence
                if e.error_category == "recognition_error"
            ],
        }
    results["MIMK-138-C"] = m_runs
    return results


def render_report(dp_results: Dict[str, Any], verifier_results: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Phase 2 实测基准与校准报告：全局 DP 分句 & Shadow Mode ASRVerifier",
        "",
        "说明：本报告所有指标均基于冻结 Phase 1 真实 GPU `ASREvidenceTrack` 产物实测获得，未修改任何生产分句或 Qwen 自动采纳逻辑，Layer 1 `raw_evidence_digest` 100% 保持不变。",
        "",
        "## 一、全局 DP 分句 vs 生产基线 (`ja-refiner-v3`) 校准与 A/B 实测",
        "",
    ]

    for clip_id, entries in dp_results.items():
        lines.append(f"### 1.{1 if clip_id == 'START-606-C' else 2} `{clip_id}` 结构与性能对照")
        lines.append("")
        lines.append(
            "| 方案 | 耗时(ms) | 字幕条数 | 字符保真 | L1哈希完整 | 片假名拦腰切 | 汉字送假名切 | 孤立助词开头 | >30字 | >8.5s | <0.4s | 边界漂移异常 | 中位/最大字数 | 中位/最大时长(ms) |"
        )
        lines.append("|---|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, item in entries.items():
            s = item["structural"]
            lines.append(
                f"| `{name}` | {item['runtime_ms']:.2f} | {s['cue_count']} | "
                f"{'PASS' if s['char_preserved'] else 'FAIL'} | {'PASS' if s['raw_digest_intact'] else 'FAIL'} | "
                f"{s['kata_chops']} | {s['kanji_okuri_chops']} | {s['bound_starts']} | "
                f"{s['over_30_chars']} | {s['over_8500_ms']} | {s['under_400_ms']} | "
                f"{s['projection_boundary_drift']} | {s['char_len_p50']}/{s['char_len_max']} | "
                f"{s['dur_ms_p50']}/{s['dur_ms_max']} |"
            )
        lines.append("")

        if clip_id == "START-606-C":
            lines.append("#### `START-606-C` 冻结人工基线多维评测对照 (`eval_baseline.py`)")
            lines.append("")
            lines.append(
                "| 方案 | 一致性 | 半覆盖 | 语义覆盖 | 漏句 | 书面CER | 假名CER | 专名精确 | 专名读音 | 孤立碎片 | >=10s长条 | 参考拆分片段 |"
            )
            lines.append("|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for name, item in entries.items():
                ev = item.get("baseline_eval")
                if not ev:
                    continue
                lines.append(
                    f"| `{name}` | {'PASS' if ev['consistency']['passed'] else 'FAIL'} | "
                    f"{ev['coverage']['half_covered']}/{ev['coverage']['total_refs']} | "
                    f"{ev['coverage']['semantically_covered']}/{ev['coverage']['total_refs']} | "
                    f"{ev['coverage']['no_overlap']} | "
                    f"{ev['asr_accuracy']['written_cer']*100:.2f}% | "
                    f"{ev['asr_accuracy']['kana_cer']*100:.2f}% | "
                    f"{ev['entities']['exact_hits']}/{ev['entities']['total_occurrences']} | "
                    f"{ev['entities']['phonetic_hits']}/{ev['entities']['total_occurrences']} | "
                    f"{ev['segmentation']['orphaned_fragments']} | "
                    f"{ev['segmentation']['overlong_ge_10s']} | "
                    f"{ev['segmentation'].get('fragmented_refs', 0)} |"
                )
            lines.append("")

        lines.append(f"#### `{clip_id}` 重点真实问题窗口对照 (`prod-ja-refiner-v3` vs `dp-calibrated`)")
        lines.append("")
        for wname in entries["prod-ja-refiner-v3"]["windows"]:
            lines.append(f"- **{wname}**")
            lines.append("  - 生产 (`ja-refiner-v3`):")
            for row in entries["prod-ja-refiner-v3"]["windows"][wname]:
                lines.append(f"    - `{row}`")
            lines.append("  - 全局 DP (`dp-calibrated`):")
            for row in entries["dp-calibrated"]["windows"][wname]:
                lines.append(f"    - `{row}`")
        lines.append("")

    lines.append("## 二、Shadow Mode `ASRVerifier` 门控校准与真实 Qwen3-ASR 实测")
    lines.append("")
    lines.append("### 2.1 `START-606-C`（8 条真实漏翻人工参考 + 39 个非参考 BGM/叹气空档 + `#38` 单假名循环）")
    lines.append("")
    lines.append(
        "| 配置 | 总耗时(ms) | Qwen解码段数 | Qwen耗时(ms) | 原始空档 | 门控通过 | 有效漏句候选(条) | 召回漏翻参考(/8) | 参考外误报空档 | 识别异常候选 | 对齐异常条目 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, run in verifier_results["START-606-C"].items():
        sc = run["scored"]
        tel = run["telemetry"]
        by_cat = run["summary"]["by_error_category"]
        lines.append(
            f"| `{label}` | {run['elapsed_ms']:.1f} | {run['secondary_decode_count']} | {run['secondary_elapsed_ms']:.1f} | "
            f"{tel.get('raw_gap_count', 0)} | {tel.get('gated_gap_passed', 0)} | {sc['missing_ev_active']} | "
            f"{sc['missed_ref_recalled']}/{sc['missed_ref_total']} | {sc['active_outside_ref_fp']} | "
            f"{by_cat.get('recognition_error', 0)} | {by_cat.get('alignment_anomaly', 0)} |"
        )
    lines.append("")

    best_s = verifier_results["START-606-C"]["mdx-plus-qwen-shadow"]["scored"]
    lines.append("#### `mdx-plus-qwen-shadow` 真实 Qwen3-ASR 命中明细 (`START-606-C`)")
    lines.append("")
    for ex in best_s["confirmed_examples"]:
        if ex["kind"] == "missed_ref":
            lines.append(
                f"- **[漏句命中]** `{ex['span_s']}s` (`{ex['energy_db']} dB`) | Qwen: `{ex['qwen']}` | 人工参考: `{'; '.join(ex['ref_texts'])}`"
            )
        else:
            lines.append(
                f"- **[参考外候选]** `{ex['span_s']}s` (`{ex['energy_db']} dB`) | Qwen: `{ex['qwen']}`"
            )
    if best_s["missed_ref_unrecalled"]:
        lines.append("- **未召回人工漏句**:")
        for u in best_s["missed_ref_unrecalled"]:
            lines.append(f"  - `ref#{u['idx']}` `{u['span_s']}s`: `{u['ja']}`")
    lines.append("")
    lines.append("#### `START-606-C` 识别错误 (`recognition_error`) Shadow 检出")
    lines.append("")
    for r in best_s["recognition_errors"]:
        lines.append(
            f"- `{r['span_s']}s` [`{r['suspect_type']}` -> `{r['decision']}`] Primary=`{r['primary']}` | Qwen=`{r['qwen']}` | reasons=`{r['reasons']}`"
        )
    lines.append("")

    lines.append("### 2.2 `MIMK-138-C` Shadow Mode 实测")
    lines.append("")
    lines.append("| 配置 | 总耗时(ms) | Qwen解码段数 | Qwen耗时(ms) | 原始空档 | 门控通过 | Qwen确认漏句候选 | 识别异常 | 对齐异常 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, run in verifier_results["MIMK-138-C"].items():
        tel = run["telemetry"]
        by_cat = run["summary"]["by_error_category"]
        by_dec = run["summary"]["by_decision"]
        lines.append(
            f"| `{label}` | {run['elapsed_ms']:.1f} | {run['secondary_decode_count']} | {run['secondary_elapsed_ms']:.1f} | "
            f"{tel.get('raw_gap_count', 0)} | {tel.get('gated_gap_passed', 0)} | "
            f"{by_dec.get('shadow_candidate_missing', 0)} | "
            f"{by_cat.get('recognition_error', 0)} | {by_cat.get('alignment_anomaly', 0)} |"
        )
    lines.append("")
    m_best = verifier_results["MIMK-138-C"]["mdx-plus-qwen-shadow"]
    if m_best["confirmed_missing_examples"]:
        lines.append("#### `MIMK-138-C` `mdx-plus-qwen-shadow` 漏句候选样本")
        for ex in m_best["confirmed_missing_examples"]:
            lines.append(f"- `{ex['span_s']}s` (`{ex['energy_db']} dB`) | Qwen: `{ex['qwen']}`")
        lines.append("")
    if m_best["recognition_errors"]:
        lines.append("#### `MIMK-138-C` 识别异常 (`recognition_error`) Shadow 检出")
        for r in m_best["recognition_errors"]:
            lines.append(
                f"- `{r['span_s']}s` [`{r['suspect_type']}` -> `{r['decision']}`] Primary=`{r['primary']}` | Qwen=`{r['qwen']}` | reasons=`{r['reasons']}`"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reuse_verifier = "--reuse-verifier" in (argv or sys.argv[1:])
    print("Running Phase 2 DP Segmenter benchmark & calibration...")
    dp_results = run_dp_benchmark()

    summary_path = OUT_DIR / "summary.json"
    if reuse_verifier and summary_path.is_file():
        print("Reusing existing Phase 2 Shadow Mode ASRVerifier measurements from summary.json...")
        verifier_results = json.loads(summary_path.read_text(encoding="utf-8"))["verifier"]
    else:
        print("Running Phase 2 Shadow Mode ASRVerifier benchmark (including local Qwen3-ASR)...")
        verifier_results = run_verifier_benchmark()

    summary = {"dp": dp_results, "verifier": verifier_results}
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_md = render_report(dp_results, verifier_results)
    report_path = OUT_DIR / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Phase 2 benchmark completed. Report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
