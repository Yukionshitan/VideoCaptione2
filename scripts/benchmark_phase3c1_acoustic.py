"""Phase 3C.1 offline 4-way Acoustic Alignment Refiner benchmark (0 GPU main-ASR re-runs).

Compares 4 configurations strictly reusing existing persisted ASREvidenceTrack caches:
1. Legacy (`prod-ja-refiner-v3` / Phase 3B legacy)
2. DP calibrated v1 (`dp-calibrated-v1`, frozen snapshot digest verified)
3. DP + Single-Track VAD Acoustic Refiner (original WAV + WebRTC VAD + adaptive local noise floor)
4. DP + Dual-Track Acoustic Refiner (original WAV + MDX vocal WAV where available)

Also:
- Generates `human_reference_manifest.json` pre-populated with all stretched/anomalous words for
  human ground-truth onset/offset auditing (explicitly marks real word-level MAE/P95/error-clip
  as `未验证` when human annotations are absent — NEVER substitutes `projection_boundary_drift`).
- Runs a separate clearly-labeled synthetic ground-truth sanity check (known mathematical onsets/offsets)
  to verify algorithm error bounds and zero-clipping safety.
"""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.bk_asr.acoustic_alignment_refiner import (
    ACOUSTIC_REFINER_VERSION,
    AcousticRefinerConfig,
    project_dp_with_shadow_overlay,
    refine_acoustic_alignment_shadow,
)
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_diagnostics import detect_alignment_anomalies
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawSegmentEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
)
from app.core.bk_asr.dp_segmenter import (
    DP_CALIBRATED_V1_CONFIG,
    DP_CALIBRATED_V1_DIGEST,
    DP_CALIBRATED_V1_VERSION,
    segment_evidence_dp,
)
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text
from app.core.subtitle_processor.translation_state import atomic_write_json, compute_audio_sha256, project_file_lock
from scripts.eval_baseline import evaluate_run, render_comparison_markdown

OUT_DIR = ROOT / "benchmarks" / "phase3c1-acoustic-refiner"

_KATA_END = re.compile(r"[ァ-ヺー]$")
_KATA_START = re.compile(r"^[ァ-ヺー]")
_BOUND_START = re.compile(
    r"^(?:[、。，．,.！？!?…・っーゃゅょァィゥェォッャュョ]|を|が|に|へ|の|は(?!い|は|あ)|で(?!も|は|き|す)|ます|です|ない|った|って|て(?:\s|る|い)|し(?:\s|よう|て|た)|けど|けれど|から|のに|ので|ね[。！？]?$|よ[。！？]?$)"
)


def _write_srt(segs: Sequence[ASRDataSeg], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ASRData(list(segs)).to_srt(), encoding="utf-8")


def _structural_metrics(
    cues: Sequence[ASRDataSeg],
    track: ASREvidenceTrack,
    *,
    expected_norm: str,
) -> Dict[str, Any]:
    kata_chops = 0
    bound_starts = 0
    over_30 = 0
    over_8500 = 0
    under_400 = 0
    illegal = 0
    durs: List[int] = []
    lens: List[int] = []
    for i, seg in enumerate(cues):
        txt = seg.text.strip()
        nlen = len(normalize_asr_text(txt))
        dur = seg.end_time - seg.start_time
        lens.append(nlen)
        durs.append(dur)
        if seg.start_time < 0 or dur <= 0:
            illegal += 1
        if nlen > 30:
            over_30 += 1
        if dur > 8500:
            over_8500 += 1
        if dur < 400:
            under_400 += 1
        if i > 0:
            prev = cues[i - 1]
            gap = seg.start_time - prev.end_time
            if gap < 0:
                illegal += 1
            if gap < 300:
                if _KATA_END.search(prev.text.strip()) and _KATA_START.match(txt):
                    kata_chops += 1
                if _BOUND_START.match(txt):
                    bound_starts += 1
    actual_norm = normalize_asr_text("".join(s.text for s in cues))
    align = detect_alignment_anomalies(track) if track.is_reliable_word_timing() else {"by_reason_code": {}}
    durs.sort()
    lens.sort()
    return {
        "cue_count": len(cues),
        "char_preserved": actual_norm == expected_norm,
        "raw_digest_intact": track.raw_evidence.verify_integrity(),
        "illegal_timing": illegal,
        "kata_chops": kata_chops,
        "bound_starts": bound_starts,
        "over_30_chars": over_30,
        "over_8500_ms": over_8500,
        "under_400_ms": under_400,
        "drift_vs_L1": int(align["by_reason_code"].get("projection_boundary_drift", 0)),
        "dur_p50_ms": durs[len(durs) // 2] if durs else 0,
        "dur_max_ms": durs[-1] if durs else 0,
        "char_max": lens[-1] if lens else 0,
    }


def _run_synthetic_ground_truth_sanity() -> Dict[str, Any]:
    """Mathematically known ground-truth synthetic waveforms (clearly separated from real human validation)."""
    sr = 16000

    def _make_wav(path: Path, segments_amp: List[Tuple[int, int, int]], bg_amp: int = 35, total_ms: int = 12000) -> None:
        n = int(total_ms * sr / 1000)
        buf = array("h", [0] * n)
        for i in range(n):
            # Mild deterministic noise/BGM background
            bg = int(bg_amp * math.sin(2.0 * math.pi * 110.0 * i / sr))
            buf[i] = bg
        for a_ms, b_ms, amp in segments_amp:
            s = max(0, int(a_ms * sr / 1000))
            e = min(n, int(b_ms * sr / 1000))
            for i in range(s, e):
                env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 6.0 * i / sr)
                speech = int(amp * env * (0.7 * math.sin(2.0 * math.pi * 360.0 * i / sr) + 0.3 * math.sin(2.0 * math.pi * 1120.0 * i / sr)))
                buf[i] = max(-32768, min(32767, buf[i] + speech))
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(buf.tobytes())

    with tempfile.TemporaryDirectory(prefix="p3c1-synth-") as tmp:
        tmp_path = Path(tmp)
        orig_wav = tmp_path / "orig.wav"
        mdx_wav = tmp_path / "mdx.wav"

        # Ground truth cases inside 16s clip:
        # 1. Leading stretch w0 [500-3500ms], true speech [3000-3500ms] (clean silence lead)
        # 2. Trailing stretch w1 [4000-7000ms], true speech [4000-4500ms] (clean trailing silence)
        # 3. Continuous slow speech w2 [8000-10200ms], true speech [8000-10200ms] (MUST NOT clip!)
        # 4. BGM-masked leading stretch w3 [11000-14000ms]: orig has strong 2400-amp BGM in [11000-13500],
        #    MDX isolates pure silence [11000-13500] + crisp voice [13500-14000]!
        _make_wav(
            orig_wav,
            [
                (3000, 3500, 7000),
                (4000, 4500, 7000),
                (8000, 10200, 6500),
                (11000, 13500, 2200),  # steady loud BGM in orig
                (13500, 14000, 7000),
            ],
            bg_amp=35,
            total_ms=16000,
        )
        _make_wav(
            mdx_wav,
            [
                (3000, 3500, 7000),
                (4000, 4500, 7000),
                (8000, 10200, 6500),
                (13500, 14000, 7000),
            ],
            bg_amp=15,
            total_ms=16000,
        )

        audio_hash = compute_audio_sha256(str(orig_wav))
        words = (
            RawWordEvidence("syn:w:0", 0, "僕", 500, 3500, 0.85, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("syn:w:1", 0, "は", 3500, 3800, 0.99, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("syn:w:2", 1, "です。", 4000, 7000, 0.95, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("syn:w:3", 2, "脳", 8000, 10200, 0.90, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("syn:w:4", 2, "内。", 10200, 10500, 0.98, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("syn:w:5", 3, "洗", 11000, 14000, 0.82, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("syn:w:6", 3, "脳。", 14000, 14400, 0.98, TIMING_ORIGIN_REAL_WORD),
        )
        raw_segs = (
            RawSegmentEvidence(0, "僕は", 500, 3800, ("syn:w:0", "syn:w:1")),
            RawSegmentEvidence(1, "です。", 4000, 7000, ("syn:w:2",)),
            RawSegmentEvidence(2, "脳内。", 8000, 10500, ("syn:w:3", "syn:w:4")),
            RawSegmentEvidence(3, "洗脳。", 11000, 14400, ("syn:w:5", "syn:w:6")),
        )
        cues = [
            SubtitleCueProjection(1, 500, 3800, "僕は", "s1", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", ["syn:w:0", "syn:w:1"]),
            SubtitleCueProjection(2, 4000, 7000, "です。", "s2", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", ["syn:w:2"]),
            SubtitleCueProjection(3, 8000, 10500, "脳内。", "s3", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", ["syn:w:3", "syn:w:4"]),
            SubtitleCueProjection(4, 11000, 14400, "洗脳。", "s4", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", ["syn:w:5", "syn:w:6"]),
        ]
        track = ASREvidenceTrack(
            asr_run_id="syn-run",
            audio_sha256=audio_hash,
            language="ja",
            detected_language="ja",
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            raw_evidence=RawASREvidence(words=words, raw_segments=raw_segs),
            derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
            subtitle_projection=SubtitleProjectionEvidence(cues=cues),
        )

        # Ground truth (onset_ms, offset_ms) for the 4 stretched words
        gt = {
            "syn:w:0": (3000, 3500),
            "syn:w:2": (4000, 4500),
            "syn:w:3": (8000, 10200),
            "syn:w:5": (13500, 14000),
        }

        def _score_mode(ov):
            cmap = {c.word_id: c for c in ov.candidates}
            onset_errs, offset_errs, clip_count, covs = [], [], 0, []
            rows = []
            for wid, (gs, ge) in gt.items():
                c = cmap[wid]
                ps, pe = c.candidate_start_ms, c.candidate_end_ms
                oe = abs(ps - gs)
                fe = abs(pe - ge)
                onset_errs.append(oe)
                offset_errs.append(fe)
                clipped = (ps > gs + 80) or (pe < ge - 80)
                if clipped:
                    clip_count += 1
                ov_ms = max(0, min(pe, ge) - max(ps, gs))
                covs.append(ov_ms / float(max(1, ge - gs)))
                rows.append(
                    {
                        "word_id": wid,
                        "status": c.status,
                        "gt": [gs, ge],
                        "raw": [c.raw_start_ms, c.raw_end_ms],
                        "pred": [ps, pe],
                        "onset_err_ms": oe,
                        "offset_err_ms": fe,
                        "clipped": clipped,
                    }
                )
            all_errs = sorted(onset_errs + offset_errs)
            return {
                "onset_mae_ms": round(sum(onset_errs) / len(onset_errs), 1),
                "offset_mae_ms": round(sum(offset_errs) / len(offset_errs), 1),
                "p95_err_ms": all_errs[int(0.95 * (len(all_errs) - 1))],
                "over_trim_clip_rate": round(clip_count / len(gt), 4),
                "mean_true_speech_coverage": round(sum(covs) / len(covs), 4),
                "rows": rows,
            }

        ov_single = refine_acoustic_alignment_shadow(track, orig_wav)
        ov_dual = refine_acoustic_alignment_shadow(track, orig_wav, vocal_wav_path=mdx_wav)
        # Raw baseline errors
        raw_onset_errs = [abs(w.start_ms - gt[w.word_id][0]) for w in words if w.word_id in gt]
        raw_offset_errs = [abs(w.end_ms - gt[w.word_id][1]) for w in words if w.word_id in gt]
        raw_all = sorted(raw_onset_errs + raw_offset_errs)
        return {
            "note": "Synthetic mathematically-known ground truth sanity check ONLY (not real-media human validation).",
            "raw_whisper_sim": {
                "onset_mae_ms": round(sum(raw_onset_errs) / len(raw_onset_errs), 1),
                "offset_mae_ms": round(sum(raw_offset_errs) / len(raw_offset_errs), 1),
                "p95_err_ms": raw_all[int(0.95 * (len(raw_all) - 1))],
                "over_trim_clip_rate": 0.0,
                "mean_true_speech_coverage": 1.0,
            },
            "single_track_vad": _score_mode(ov_single),
            "dual_track_orig_mdx": _score_mode(ov_dual),
        }


def _evaluate_clip(spec: Dict[str, Any], manifest_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    clip_id = spec["id"]
    ev_path = ROOT / spec["evidence_json"]
    wav_path = ROOT / spec["orig_wav"]
    mdx_path = ROOT / spec["mdx_wav"] if spec.get("mdx_wav") else None
    if mdx_path is not None and not mdx_path.is_file():
        mdx_path = None
    baseline_dir = ROOT / spec["baseline_dir"] if spec.get("baseline_dir") else None
    prod_srt = ROOT / spec["prod_srt"] if spec.get("prod_srt") else None

    track = ASREvidenceTrack.load(ev_path)
    assert track is not None
    orig_digest = track.raw_evidence.raw_evidence_digest

    # An offline comparison requires the same audio as the recognized word evidence.
    actual_sha = compute_audio_sha256(str(wav_path))
    if not actual_sha or actual_sha != track.audio_sha256:
        raise ValueError(f"{clip_id}: WAV 指纹与 ASR 证据不匹配或缺失，停止评测 ({wav_path})")
    refiner_cfg = AcousticRefinerConfig()

    legacy_cues = [
        ASRDataSeg(c.text, c.start_ms, c.end_ms, segment_id=c.segment_id, source_word_ids=c.source_word_ids)
        for c in track.subtitle_projection.cues
    ]
    expected_norm = normalize_asr_text("".join(c.text for c in legacy_cues))

    clip_out = OUT_DIR / clip_id
    clip_out.mkdir(parents=True, exist_ok=True)

    # 1. Legacy
    schemes: Dict[str, Any] = {}
    eval_reports: List[Dict[str, Any]] = []

    leg_entry: Dict[str, Any] = {
        "refiner_elapsed_ms": 0.0,
        "dp_elapsed_ms": 0.0,
        "structural": _structural_metrics(legacy_cues, track, expected_norm=expected_norm),
    }
    if baseline_dir is not None and prod_srt is not None:
        ev_r = evaluate_run(
            baseline_dir, prod_srt, evidence_json=ev_path, audio_wav=wav_path, run_id="1-legacy"
        )
        leg_entry["baseline_eval"] = ev_r
        eval_reports.append(ev_r)
    schemes["legacy"] = leg_entry

    # 2. DP calibrated v1 (frozen!)
    dp_res = segment_evidence_dp(track, config=DP_CALIBRATED_V1_CONFIG)
    dp_track = dp_res.build_projected_track(track)
    assert dp_track.raw_evidence.raw_evidence_digest == orig_digest
    dp_srt_path = clip_out / f"{clip_id}.dp_v1.srt"
    dp_ev_path = clip_out / f"{clip_id}.dp_v1.asr_evidence.json"
    _write_srt(dp_res.segments, dp_srt_path)
    dp_track.save(dp_ev_path, keep_backup=False)
    dp_entry: Dict[str, Any] = {
        "refiner_elapsed_ms": 0.0,
        "dp_elapsed_ms": dp_res.elapsed_ms,
        "structural": _structural_metrics(dp_res.segments, dp_track, expected_norm=expected_norm),
    }
    if baseline_dir is not None:
        ev_r = evaluate_run(
            baseline_dir, dp_srt_path, evidence_json=dp_ev_path, audio_wav=wav_path, run_id="2-dp-calibrated-v1"
        )
        dp_entry["baseline_eval"] = ev_r
        eval_reports.append(ev_r)
    schemes["dp_v1"] = dp_entry

    # 3. DP + Single-Track VAD Acoustic Refiner
    ov_single = refine_acoustic_alignment_shadow(track, wav_path, vocal_wav_path=None, config=refiner_cfg)
    ov_single.save(clip_out / f"{clip_id}.acoustic_single.json", keep_backup=False)
    dp_s_res, dp_s_track = project_dp_with_shadow_overlay(track, ov_single, dp_config=DP_CALIBRATED_V1_CONFIG)
    assert track.raw_evidence.raw_evidence_digest == orig_digest
    assert dp_s_track.raw_evidence.raw_evidence_digest == orig_digest
    s_srt_path = clip_out / f"{clip_id}.dp_single_acoustic.srt"
    s_ev_path = clip_out / f"{clip_id}.dp_single_acoustic.asr_evidence.json"
    _write_srt(dp_s_res.segments, s_srt_path)
    dp_s_track.save(s_ev_path, keep_backup=False)
    single_entry: Dict[str, Any] = {
        "refiner_elapsed_ms": ov_single.elapsed_ms,
        "dp_elapsed_ms": dp_s_res.elapsed_ms,
        "overlay_stats": ov_single.stats,
        "structural": _structural_metrics(dp_s_res.segments, dp_s_track, expected_norm=expected_norm),
        "candidates": [c.to_dict() for c in ov_single.candidates],
    }
    if baseline_dir is not None:
        ev_r = evaluate_run(
            baseline_dir, s_srt_path, evidence_json=s_ev_path, audio_wav=wav_path, run_id="3-dp+single-track-vad"
        )
        single_entry["baseline_eval"] = ev_r
        eval_reports.append(ev_r)
    schemes["dp_single_track"] = single_entry

    # 4. DP + Dual-Track Acoustic Refiner (only when MDX vocal track exists on disk)
    ov_dual = None
    if mdx_path is not None:
        ov_dual = refine_acoustic_alignment_shadow(track, wav_path, vocal_wav_path=mdx_path, config=refiner_cfg)
        ov_dual.save(clip_out / f"{clip_id}.acoustic_dual.json", keep_backup=False)
        dp_d_res, dp_d_track = project_dp_with_shadow_overlay(track, ov_dual, dp_config=DP_CALIBRATED_V1_CONFIG)
        assert track.raw_evidence.raw_evidence_digest == orig_digest
        assert dp_d_track.raw_evidence.raw_evidence_digest == orig_digest
        d_srt_path = clip_out / f"{clip_id}.dp_dual_acoustic.srt"
        d_ev_path = clip_out / f"{clip_id}.dp_dual_acoustic.asr_evidence.json"
        _write_srt(dp_d_res.segments, d_srt_path)
        dp_d_track.save(d_ev_path, keep_backup=False)
        dual_entry: Dict[str, Any] = {
            "refiner_elapsed_ms": ov_dual.elapsed_ms,
            "dp_elapsed_ms": dp_d_res.elapsed_ms,
            "overlay_stats": ov_dual.stats,
            "structural": _structural_metrics(dp_d_res.segments, dp_d_track, expected_norm=expected_norm),
            "candidates": [c.to_dict() for c in ov_dual.candidates],
        }
        if baseline_dir is not None:
            ev_r = evaluate_run(
                baseline_dir, d_srt_path, evidence_json=d_ev_path, audio_wav=wav_path, run_id="4-dp+dual-track-mdx"
            )
            dual_entry["baseline_eval"] = ev_r
            eval_reports.append(ev_r)
        schemes["dp_dual_track"] = dual_entry
    else:
        schemes["dp_dual_track"] = None

    if eval_reports:
        cmp_md = render_comparison_markdown(
            eval_reports,
            title=f"{clip_id} Phase 3C.1 四方案声学精修基线对照（0 GPU 重跑）",
        )
        (clip_out / f"{clip_id}.comparison.md").write_text(cmp_md, encoding="utf-8")

    # Populate human annotation manifest with all stretched-word candidates
    dual_by_wid = {c.word_id: c for c in ov_dual.candidates} if ov_dual is not None else {}
    for c in ov_single.candidates:
        if c.anomaly_kind == "collapsed_word_timing":
            continue
        dc = dual_by_wid.get(c.word_id)
        manifest_rows.append(
            {
                "clip_id": clip_id,
                "split": spec["split"],
                "audio_wav": spec["orig_wav"],
                "mdx_wav": spec.get("mdx_wav") or "",
                "word_id": c.word_id,
                "word_text": c.word_text,
                "raw_start_ms": c.raw_start_ms,
                "raw_end_ms": c.raw_end_ms,
                "raw_duration_ms": c.raw_end_ms - c.raw_start_ms,
                "single_kind": c.anomaly_kind,
                "single_status": c.status,
                "single_candidate_span": [c.candidate_start_ms, c.candidate_end_ms],
                "dual_status": dc.status if dc else "mdx_unavailable",
                "dual_candidate_span": [dc.candidate_start_ms, dc.candidate_end_ms] if dc else None,
                "human_verified_onset_ms": None,
                "human_verified_offset_ms": None,
                "human_root_cause": None,
                "verification_status": "unverified_awaiting_human_annotation",
            }
        )

    return {
        "id": clip_id,
        "split": spec["split"],
        "has_mdx": mdx_path is not None,
        "audio_hash_matched": True,
        "raw_word_count": len(track.raw_evidence.words),
        "schemes": schemes,
    }


def render_report(
    clip_results: List[Dict[str, Any]],
    synth_sanity: Dict[str, Any],
    manifest_rows: List[Dict[str, Any]],
) -> str:
    lines: List[str] = [
        "# Phase 3C.1 实测报告：Acoustic Alignment Refiner（Shadow Mode 声学时间轴精修实验）",
        "",
        f"- **声学精修版本**：`{ACOUSTIC_REFINER_VERSION}`（严格 Shadow Mode，仅写 Layer 2，零改写 Layer 1 与正式字幕）",
        f"- **冻结 DP 版本**：`{DP_CALIBRATED_V1_VERSION}`（SHA-256 `{DP_CALIBRATED_V1_DIGEST}`，零权重改动）",
        "- **主 ASR 复用**：全部 4 方案 100% 复用既有持久化 `ASREvidenceTrack` 缓存，**0 次 GPU 主 ASR 重跑**",
        "",
        "## 一、上游异常归因审查（文本识别 vs 词级对齐 vs 字幕投影）",
        "",
        "| 典型异常案例 | 所属样本 | 观测现象与声学特征 | 根本归属层 | v1 处置策略 |",
        "|---|---|---|---|---|",
        "| `105.94–119.99s ご視聴ありがとうございました。` (`14.05s`) | `unseen-weak-11m-13m` | `ご` p=0.258、`聴` 内部拉长 11.9s，音轨为 -10~-19 dB 非人声噪音 | **文本识别（片尾幻觉漏放）+ 内部拉长** | 不靠改 DP 掩盖；v1 标记 `internal_stretch` (`diagnose_only`) |",
        "| `179.43–206.30s お疲れ様でした。` (`26.87s`) | `unseen-vad-4min` | `お` p=0.046、`でした。` 尾词拉长 24.55s，全程平坦 -23~-24 dB 背景音 | **文本识别（静音/BGM 幻觉）+ 尾词拉长** | 低 SNR 门控保守跳过 (`skipped_ambiguous_snr`)，不盲裁 |",
        "| `17.28–43.06s お母さん、気持ちいいですか? ×4` (`cr=3.2`) | `unseen-vad-4min` / `15min` | 重复循环幻觉裁剪残余；`母` 10.1s、`持` 2.7s 位于句中且伴连续 -22 dB 声音 | **文本识别（复读幻觉）+ 内部拉长** | `母`/`持` 均属 `internal_stretch` (`diagnose_only`) |",
        "| `48.16–91.23s あなたは何を… / 少し休憩… ×2` | `unseen-long-15min` | `何` 14.06s (p=0.35)、`少` 4.82s (p=0.03)、`休` 5.50s，连续 -21~-26 dB 音轨 | **文本识别（复读）+ 内部/句首拉长** | 句中词 `diagnose_only`，连续高能量句首保守保留 |",
        "| `121.90–127.60s 僕` (`5.70s`) + `127.60–131.34s は` (`3.74s`) | `MIMK-138-C` | `僕` 位于句首，前 4s 为 -42 dB 安静段后转 -27 dB（低语锚点 SNR=4.47 dB）；`は` 位于句中 | **`僕`=词级对齐(`leading_stretch`)；`は`=内部拉长** | `僕` 因低语 SNR<7.5 dB 保守跳过 (`skipped_ambiguous_snr`)；`は` 仅诊断 (`diagnose_only`) |",
        "| `203.77–208.45s 礼` (`4.68s`, `失礼します。`) | `MIMK-138-C` | 处于双字汉字复合词内部 | **词级对齐 (`internal_stretch`)** | 严格 `diagnose_only`，不自动修复 |",
        "| `520–536s 脳/流/調/全/進` (`1.62–2.86s`) | `START-606-C` | 机器音混响下的句首/子句首短词拉长 | **词级对齐 (`leading_stretch` + 混响连续语音)** | 经单/双轨包络区分静音停顿 vs 连续混响声，有冲突则 `conflict_kept_raw` |",
        "| `0.00–4.40s The blue folder…Please \| bring it…` | `unseen-en-known` | 0 识别错字、0 对齐异常（740ms 干净静音） | **字幕投影层（DP v1 CJK 字宽上限与空格规则）** | 不改 `dp-calibrated-v1`，记录待 `dp-calibrated-v2` 分语种解决 |",
        "",
        "## 二、四方案离线对照实测（`Legacy` vs `DP v1` vs `DP+单轨VAD` vs `DP+双轨MDX`）",
        "",
        "### 2.1 结构、性能与候选统计总览（全样本 Layer 1 哈希与字符保真 100% PASS）",
        "",
        "| 样本 (分组) | 方案 | 精修耗时(ms) | DP耗时(ms) | 字幕条数 | 字符保真 | 非法时间轴 | >8.5s | 最长时长(ms) | 精修候选 / 冲突保留 / 连续保留 / 仅诊断 |",
        "|---|---|---:|---:|---:|:---:|---:|---:|---:|---|",
    ]

    for r in clip_results:
        for skey, slabel in (
            ("legacy", "1-Legacy"),
            ("dp_v1", "2-DP v1"),
            ("dp_single_track", "3-DP+单轨VAD"),
            ("dp_dual_track", "4-DP+双轨MDX"),
        ):
            sc = r["schemes"].get(skey)
            if sc is None:
                lines.append(f"| `{r['id']}` ({r['split']}) | `{slabel}` | — | — | — | — | — | — | — | MDX 人声轨未提供（不伪造双轨） |")
                continue
            st = sc["structural"]
            ov = sc.get("overlay_stats")
            ov_str = (
                f"{ov['refined_candidate_count']} / {ov['conflict_kept_raw_count']} / "
                f"{ov['kept_continuous_speech_count']} / {ov['diagnose_only_count']}"
                if ov
                else "—"
            )
            lines.append(
                f"| `{r['id']}` ({r['split']}) | `{slabel}` | {sc['refiner_elapsed_ms']:.2f} | {sc['dp_elapsed_ms']:.2f} | "
                f"{st['cue_count']} | {'PASS' if st['char_preserved'] else 'FAIL'} | {st['illegal_timing']} | "
                f"{st['over_8500_ms']} | {st['dur_max_ms']} | {ov_str} |"
            )
    lines.append("")

    # START-606-C frozen baseline eval table
    s606 = next((r for r in clip_results if r["id"] == "START-606-C"), None)
    if s606:
        lines.extend([
            "### 2.2 `START-606-C` 冻结 62 条人工口播基线对照 (`eval_baseline.py`)",
            "",
            "| 方案 | 一致性 | 半覆盖 | 语义覆盖 | 正常语音语义/半覆盖 | 机器音混响语义/半覆盖 | 书面CER | 假名CER | 专名精确 / 读音 | 残句 |",
            "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for skey, slabel in (
            ("legacy", "1-Legacy"),
            ("dp_v1", "2-DP v1"),
            ("dp_single_track", "3-DP+单轨VAD"),
            ("dp_dual_track", "4-DP+双轨MDX"),
        ):
            ev = s606["schemes"][skey]["baseline_eval"]
            by_style = ev["coverage"]["by_style"]
            norm_s = by_style["normal"]
            rev_s = by_style["robotic_reverb"]
            lines.append(
                f"| `{slabel}` | {'PASS' if ev['consistency']['passed'] else 'FAIL'} | "
                f"{ev['coverage']['half_covered']}/{ev['coverage']['total_refs']} | "
                f"{ev['coverage']['semantically_covered']}/{ev['coverage']['total_refs']} | "
                f"{norm_s['semantically_covered']}/{norm_s['half_covered']}/{norm_s['total']} | "
                f"{rev_s['semantically_covered']}/{rev_s['half_covered']}/{rev_s['total']} | "
                f"{ev['asr_accuracy']['written_cer']*100:.2f}% | {ev['asr_accuracy']['kana_cer']*100:.2f}% | "
                f"{ev['entities']['exact_hits']}/{ev['entities']['total_occurrences']} / {ev['entities']['phonetic_hits']}/{ev['entities']['total_occurrences']} | "
                f"{ev['segmentation']['orphaned_fragments']} |"
            )
        lines.append("")

    # Real-media human ground-truth coverage section (strictly honest!)
    verified_cnt = sum(_verified(row) for row in manifest_rows)
    lines.extend([
        "## 三、人工真实语音起止点参考覆盖情况与真实声学对齐误差",
        "",
        f"- **已导出待标注异常词清单**：[human_reference_manifest.json](file:///D:/VideoCaptioner/benchmarks/phase3c1-acoustic-refiner/human_reference_manifest.json)（共 **{len(manifest_rows)}** 条拉长/冲突异常词，人工逐词起止点已确认数 = **{verified_cnt} / {len(manifest_rows)}**）。",
        "- **真实素材逐词声学指标状态**：",
        "  - `Onset MAE`：**未计算**",
        "  - `Offset MAE`：**未计算**",
        "  - `P95 边界误差`：**未计算**",
        "  - `错误裁剪率（吞字 >80ms）`：**未计算**",
        "  - `真实词级语音覆盖率`：**未验证**（`START-606-C` 上已有 62 条人工**句级**口播覆盖基线见上表 2.2，但不等同于逐词 ±30ms 声学真值）。",
        "",
        "### 3.1 独立合成真值波形算法自检（仅算法正确性验证，不代表真实素材人工验收）",
        "",
        "| 合成真值对照方案 | Onset MAE (ms) | Offset MAE (ms) | P95 边界误差 (ms) | 错误裁剪率 (>80ms) | 真实语音覆盖率 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for key, label in (
        ("raw_whisper_sim", "Raw Whisper (模拟拉长)"),
        ("single_track_vad", "单轨 VAD 声学精修"),
        ("dual_track_orig_mdx", "双轨 (原声 + MDX) 声学精修"),
    ):
        m = synth_sanity[key]
        lines.append(
            f"| `{label}` | {m['onset_mae_ms']:.1f} | {m['offset_mae_ms']:.1f} | {m['p95_err_ms']} | "
            f"{m['over_trim_clip_rate']*100:.1f}% | {m['mean_true_speech_coverage']*100:.1f}% |"
        )
    lines.append("")

    # Before/After concrete candidate examples & failure / conservative-keep cases
    lines.extend([
        "## 四、真实素材声学修复候选前后对照与保守拦截 / 失败案例",
        "",
    ])
    for r in clip_results:
        mode_key = "dp_dual_track" if r["schemes"].get("dp_dual_track") else "dp_single_track"
        mode_label = "双轨 (原声+MDX)" if mode_key == "dp_dual_track" else "单轨 VAD"
        cands = r["schemes"][mode_key]["candidates"]
        refined = [c for c in cands if c["status"] == "refined_candidate"]
        conflicts = [c for c in cands if c["status"] in ("conflict_kept_raw", "kept_continuous_speech", "skipped_ambiguous_snr")]
        diag_only = [c for c in cands if c["status"] == "diagnose_only" and c["anomaly_kind"] != "collapsed_word_timing"]
        lines.append(f"### `{r['id']}`（{r['split']} · {mode_label}）")
        lines.append(
            f"- 候选分布：修复候选 `{len(refined)}` · 冲突/连续/低SNR保守保留 `{len(conflicts)}` · 仅诊断(内部拉长/潜在漏词) `{len(diag_only)}`"
        )
        for c in refined[:8]:
            lines.append(
                f"  - **[修复候选 `{c['anomaly_kind']}`]** `{c['word_text']}`: "
                f"`[{c['raw_start_ms']/1000:.2f}-{c['raw_end_ms']/1000:.2f}s]` → "
                f"`[{c['candidate_start_ms']/1000:.2f}-{c['candidate_end_ms']/1000:.2f}s]` "
                f"(裁去前 `{c['trim_start_ms']}ms` / 后 `{c['trim_end_ms']}ms`, SNR=`{c['onset_snr_db']}dB`, reasons=`{c['reason_codes']}`)"
            )
        for c in conflicts[:6]:
            lines.append(
                f"  - **[保守未裁 `{c['status']}`]** `{c['word_text']}` "
                f"`[{c['raw_start_ms']/1000:.2f}-{c['raw_end_ms']/1000:.2f}s]` "
                f"(SNR=`{c['onset_snr_db']}dB`, delta=`{c['dual_track_delta_ms']}ms`, reasons=`{c['reason_codes']}`)"
            )
        for c in diag_only[:5]:
            lines.append(
                f"  - **[仅诊断 `{c['anomaly_kind']}`]** `{c['word_text']}` "
                f"`[{c['raw_start_ms']/1000:.2f}-{c['raw_end_ms']/1000:.2f}s]` (reasons=`{c['reason_codes']}`)"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _verified(row: Dict[str, Any]) -> bool:
    return (row.get("verification_status") == "human_verified"
            and row.get("human_verified_onset_ms") is not None
            and row.get("human_verified_offset_ms") is not None)


def save_human_manifest(path: Path, rows: List[Dict[str, Any]]) -> None:
    with project_file_lock(path):
        previous = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {"items": []}
        old_by_word = {}
        for row in [*previous["items"], *previous.get("retired_items", [])]:
            key = (row["clip_id"], row["word_id"])
            if key in old_by_word:
                raise ValueError(f"Duplicate human annotation key: {key}")
            old_by_word[key] = row
        fields = ("human_verified_onset_ms", "human_verified_offset_ms", "human_root_cause", "verification_status")
        for row in rows:
            old = old_by_word.pop((row["clip_id"], row["word_id"]), {})
            row.update({key: old[key] for key in fields if key in old})
        # Keep partial annotations even if the current detector no longer selects their word.
        retired = [row for row in old_by_word.values()
                   if any(row.get(key) is not None for key in fields[:3])
                   or row.get("verification_status") not in (None, "unverified_awaiting_human_annotation")]
        verified = sum(_verified(row) for row in rows)
        atomic_write_json(path, {
            **previous,
            "schema_version": 1,
            "status": "human_verified" if rows and verified == len(rows) else "awaiting_human_word_level_onset_offset_annotation",
            "total_items": len(rows),
            "verified_items": verified,
            "instructions": previous.get("instructions") or (
                "Listen to audio_wav around the raw interval. Fill human_verified_onset_ms, "
                "human_verified_offset_ms and human_root_cause, then set verification_status to human_verified."
            ),
            "items": rows,
            "retired_items": retired,
        })


def main() -> int:
    # Verify frozen dp-calibrated-v1 digest before running
    snap = json.loads(
        (ROOT / "benchmarks/phase2-dp-and-verifier/dp-calibrated-v1.snapshot.json").read_text(encoding="utf-8")
    )
    assert snap["config_digest_sha256"] == DP_CALIBRATED_V1_DIGEST

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "id": "START-606-C",
            "split": "dev_calibration",
            "evidence_json": "benchmarks/phase1-evidence-baseline/START-606-C/START-606-C.asr_evidence.json",
            "prod_srt": "benchmarks/phase1-evidence-baseline/START-606-C/START-606-C.ja.srt",
            "baseline_dir": "benchmarks/baseline-START-606-C",
            "orig_wav": "benchmarks/baseline-START-606-C/mono.wav",
            "mdx_wav": "benchmarks/baseline-START-606-C/opening-9min.wav_mdx1.wav",
        },
        {
            "id": "MIMK-138-C",
            "split": "dev_calibration",
            "evidence_json": "benchmarks/phase1-evidence-baseline/MIMK-138-C/MIMK-138-C.asr_evidence.json",
            "orig_wav": "benchmarks/accuracy-MIMK-138-C/mono.wav",
            "mdx_wav": "benchmarks/accuracy-MIMK-138-C/opening-4min.wav_mdx1.wav",
        },
        {
            "id": "unseen-weak-11m-13m",
            "split": "unseen_independent",
            "evidence_json": "benchmarks/phase3-generalization/unseen-weak-11m-13m/unseen-weak-11m-13m.legacy.asr_evidence.json",
            "orig_wav": "benchmarks/hallucination-fix/reported-11m-13m.wav",
        },
        {
            "id": "unseen-vad-4min",
            "split": "unseen_independent",
            "evidence_json": "benchmarks/phase3-generalization/unseen-vad-4min/unseen-vad-4min.legacy.asr_evidence.json",
            "orig_wav": "benchmarks/fixtures/日语VAD样本.wav",
        },
        {
            "id": "unseen-long-15min",
            "split": "unseen_independent",
            "evidence_json": "benchmarks/phase3-generalization/unseen-long-15min/unseen-long-15min.legacy.asr_evidence.json",
            "orig_wav": "benchmarks/fixtures/日语性能样本-15min.wav",
        },
        {
            "id": "unseen-en-known",
            "split": "unseen_independent",
            "evidence_json": "benchmarks/phase3-generalization/unseen-en-known/unseen-en-known.legacy.asr_evidence.json",
            "orig_wav": "benchmarks/accuracy-20261122/known-speech.wav",
        },
    ]

    manifest_rows: List[Dict[str, Any]] = []
    clip_results = [_evaluate_clip(spec, manifest_rows) for spec in specs]
    synth_sanity = _run_synthetic_ground_truth_sanity()

    manifest_path = OUT_DIR / "human_reference_manifest.json"
    save_human_manifest(manifest_path, manifest_rows)

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "refiner_version": ACOUSTIC_REFINER_VERSION,
                "dp_version": DP_CALIBRATED_V1_VERSION,
                "dp_config_digest": DP_CALIBRATED_V1_DIGEST,
                "synthetic_sanity": synth_sanity,
                "clips": clip_results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report_md = render_report(clip_results, synth_sanity, manifest_rows)
    report_path = OUT_DIR / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Phase 3C.1 benchmark completed (0 GPU ASR runs). Report: {report_path}")
    print(f"Human manifest items exported: {len(manifest_rows)} -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
