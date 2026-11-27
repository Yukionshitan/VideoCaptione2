"""Phase 3B independent generalization evaluation on unseen workspace media fixtures.

Strict rules:
1. NEVER uses development calibration set clips (`START-606-C`, `MIMK-138-C`).
2. Uses FROZEN `dp-calibrated-v1` weights (asserts exact `DP_CALIBRATED_V1_DIGEST`).
3. Measures real GPU ASR -> cache-separated `legacy` vs `dp_experimental` toggle (0 GPU reruns!),
   character preservation, illegal timeline, structural chop metrics, ground-truth CER where
   available, VAD/energy leading-silence acoustic proxy, Shadow ASRVerifier review burden,
   and explicitly reports uncovered genre gaps without fabrication.
"""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import MODEL_PATH
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_diagnostics import detect_alignment_anomalies
from app.core.bk_asr.asr_evidence import ASREvidenceTrack
from app.core.bk_asr.asr_verifier import ASRVerifier, ASRVerifierConfig
from app.core.bk_asr.dp_segmenter import (
    DP_CALIBRATED_V1_CONFIG,
    DP_CALIBRATED_V1_DIGEST,
    DP_CALIBRATED_V1_VERSION,
)
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text
from app.core.bk_asr.segmentation_router import is_dp_segmented_track
from app.core.storage.cache_manager import CacheManager
from scripts.asr_benchmark import character_error_rate

OUT_DIR = ROOT / "benchmarks" / "phase3-generalization"

_KATA_END = re.compile(r"[ァ-ヺー]$")
_KATA_START = re.compile(r"^[ァ-ヺー]")
_KANJI_END = re.compile(r"[一-龥]$")
_HIRA_SHORT_START = re.compile(r"^[ぁ-ゖ]{1,2}(?:[、。！？?!]|$|\s)")
_BOUND_START = re.compile(
    r"^(?:[、。，．,.！？!?…・っーゃゅょァィゥェォッャュョ]|を|が|に|へ|の|は(?!い|は|あ)|で(?!も|は|き|す)|ます|です|ない|った|って|て(?:\s|る|い)|し(?:\s|よう|て|た)|けど|けれど|から|のに|ので|ね[。！？]?$|よ[。！？]?$)"
)


def _measure_leading_silence_proxy(wav_path: Path, cues: Sequence[ASRDataSeg]) -> Dict[str, Any]:
    """Acoustic proxy (NOT human ground truth): ms from cue.start_ms to first > -42 dBFS 30ms frame."""
    if not wav_path.is_file() or not cues:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None, "ge_500ms_count": 0}
    with wave.open(str(wav_path), "rb") as audio:
        sr = audio.getframerate()
        ch = audio.getnchannels()
        sw = audio.getsampwidth()
        total_frames = audio.getnframes()
        if sw != 2:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None, "ge_500ms_count": 0}
        frame_samples = max(1, int(sr * 0.03))
        threshold_sq = 67746.0  # approx -42 dBFS (32768 * 10^(-42/20))^2
        lead_ms_list: List[int] = []
        for seg in cues:
            s_idx = max(0, min(total_frames, int(seg.start_time * sr / 1000)))
            e_idx = max(s_idx, min(total_frames, int(seg.end_time * sr / 1000)))
            if e_idx <= s_idx:
                continue
            audio.setpos(s_idx)
            pcm = array("h")
            pcm.frombytes(audio.readframes(e_idx - s_idx))
            if sys.byteorder != "little":
                pcm.byteswap()
            if ch > 1:
                pcm = array("h", (int(sum(pcm[i : i + ch]) / ch) for i in range(0, len(pcm) - ch + 1, ch)))
            n_frames = len(pcm) // frame_samples
            first_active = None
            for fi in range(n_frames):
                chunk = pcm[fi * frame_samples : (fi + 1) * frame_samples]
                if (sum(x * x for x in chunk) / frame_samples) >= threshold_sq:
                    first_active = fi * 30
                    break
            if first_active is not None:
                lead_ms_list.append(first_active)

    if not lead_ms_list:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None, "ge_500ms_count": 0}
    lead_ms_list.sort()
    n = len(lead_ms_list)
    return {
        "count": n,
        "p50_ms": lead_ms_list[int(0.50 * (n - 1))],
        "p95_ms": lead_ms_list[int(0.95 * (n - 1))],
        "max_ms": lead_ms_list[-1],
        "ge_500ms_count": sum(1 for x in lead_ms_list if x >= 500),
    }


def _structural_summary(
    cues: Sequence[ASRDataSeg],
    track: ASREvidenceTrack,
    *,
    expected_norm: str,
    wav_path: Path,
) -> Dict[str, Any]:
    kata_chops = 0
    kanji_okuri = 0
    bound_starts = 0
    over_30 = 0
    over_8500 = 0
    under_400 = 0
    illegal_timing = 0
    char_lens: List[int] = []
    durs: List[int] = []

    for i, seg in enumerate(cues):
        txt = seg.text.strip()
        nlen = len(normalize_asr_text(txt))
        dur = seg.end_time - seg.start_time
        char_lens.append(nlen)
        durs.append(dur)
        if seg.start_time < 0 or dur <= 0:
            illegal_timing += 1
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
                illegal_timing += 1
            if gap < 300:
                if _KATA_END.search(prev.text.strip()) and _KATA_START.match(txt):
                    kata_chops += 1
                if _KANJI_END.search(prev.text.strip()) and _HIRA_SHORT_START.match(txt):
                    kanji_okuri += 1
                if _BOUND_START.match(txt):
                    bound_starts += 1

    actual_norm = normalize_asr_text("".join(s.text for s in cues))
    align = detect_alignment_anomalies(track) if track.is_reliable_word_timing() else {"total_anomalies": 0, "by_reason_code": {}}
    char_lens.sort()
    durs.sort()
    p50_c = char_lens[len(char_lens) // 2] if char_lens else 0
    p50_d = durs[len(durs) // 2] if durs else 0

    return {
        "cue_count": len(cues),
        "char_preserved": actual_norm == expected_norm,
        "raw_digest_intact": track.raw_evidence.verify_integrity(),
        "illegal_timing_count": illegal_timing,
        "kata_chops": kata_chops,
        "kanji_okuri_chops": kanji_okuri,
        "bound_starts": bound_starts,
        "over_30_chars": over_30,
        "over_8500_ms": over_8500,
        "under_400_ms": under_400,
        "projection_boundary_drift_vs_L1": int(align["by_reason_code"].get("projection_boundary_drift", 0)),
        "stretched_short_words": int(align["by_reason_code"].get("stretched_short_word", 0)),
        "char_len_p50": p50_c,
        "char_len_max": char_lens[-1] if char_lens else 0,
        "dur_ms_p50": p50_d,
        "dur_ms_max": durs[-1] if durs else 0,
        "leading_silence_proxy": _measure_leading_silence_proxy(wav_path, cues),
    }


def _build_engine(
    wav_path: Path,
    cache_dir: Path,
    audit_dir: Path,
    *,
    language: str,
    segmentation_backend: str,
) -> FasterWhisperASR:
    engine = FasterWhisperASR(
        str(wav_path),
        faster_whisper_program="faster-whisper-xxl.exe",
        whisper_model="large-v3",
        model_dir=str(MODEL_PATH),
        language=language,
        device="cuda",
        use_cache=True,
        need_word_time_stamp=False,
        vad_filter=True,
        vad_threshold=0.40,
        vad_method="silero_v4",
        batched=True,
        batch_size=4,
        source_name=wav_path.name,
        audit_dir=audit_dir,
        segmentation_backend=segmentation_backend,
    )
    engine.cache_manager.db_manager.close()
    engine.cache_manager = CacheManager(str(cache_dir))
    return engine


def evaluate_unseen_clip(spec: Dict[str, Any]) -> Dict[str, Any]:
    clip_id = spec["id"]
    wav_path = ROOT / spec["wav"]
    language = spec["language"]
    run_qwen_shadow = bool(spec.get("run_qwen_shadow", False))
    ref_srt_rel = spec.get("ref_srt")

    clip_dir = OUT_DIR / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "rb") as wf:
        duration_s = round(wf.getnframes() / float(wf.getframerate()), 2)
        sr = wf.getframerate()
        ch = wf.getnchannels()

    # For Qwen/VAD diagnostics if sample rate != 16kHz (e.g. 22.05kHz English clip), check compatibility
    vad_compatible = (sr == 16000 and ch == 1)

    with tempfile.TemporaryDirectory(prefix=f"p3-cache-{clip_id}-") as tmp_cache:
        cache_dir = Path(tmp_cache) / "cache"
        audit_dir = Path(tmp_cache) / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)

        # 1. Cold GPU run with legacy backend
        t0 = time.perf_counter()
        eng_legacy = _build_engine(
            wav_path, cache_dir, audit_dir, language=language, segmentation_backend="legacy"
        )
        try:
            asr_legacy = eng_legacy.run()
            legacy_run_meta = dict(eng_legacy.last_run)
        finally:
            eng_legacy.cache_manager.db_manager.close()
        cold_legacy_s = round(time.perf_counter() - t0, 3)

        # 2. Warm toggle to dp_experimental -> MUST hit raw ASR cache (0 GPU reruns!)
        t1 = time.perf_counter()
        eng_dp = _build_engine(
            wav_path, cache_dir, audit_dir, language=language, segmentation_backend="dp_experimental"
        )
        try:
            asr_dp = eng_dp.run()
            dp_run_meta = dict(eng_dp.last_run)
        finally:
            eng_dp.cache_manager.db_manager.close()
        warm_dp_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        # 3. Warm toggle back to legacy -> MUST also hit cache!
        t2 = time.perf_counter()
        eng_leg2 = _build_engine(
            wav_path, cache_dir, audit_dir, language=language, segmentation_backend="legacy"
        )
        try:
            asr_leg2 = eng_leg2.run()
            leg2_run_meta = dict(eng_leg2.last_run)
        finally:
            eng_leg2.cache_manager.db_manager.close()
        warm_legacy_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    legacy_track = asr_legacy.evidence_track
    dp_track = asr_dp.evidence_track
    assert legacy_track is not None and dp_track is not None
    assert legacy_track.raw_evidence.raw_evidence_digest == dp_track.raw_evidence.raw_evidence_digest
    assert dp_run_meta.get("cache_hit") is True, f"Expected cache_hit on DP toggle: {dp_run_meta}"
    assert leg2_run_meta.get("cache_hit") is True, f"Expected cache_hit on legacy toggle: {leg2_run_meta}"
    assert is_dp_segmented_track(dp_track)
    assert len(asr_leg2.segments) == len(asr_legacy.segments)

    # Save projected SRT & evidence tracks for inspection
    asr_legacy.to_srt(save_path=str(clip_dir / f"{clip_id}.legacy.srt"))
    asr_dp.to_srt(save_path=str(clip_dir / f"{clip_id}.dp_v1.srt"))
    legacy_track.save(clip_dir / f"{clip_id}.legacy.asr_evidence.json", keep_backup=False)
    dp_track.save(clip_dir / f"{clip_id}.dp_v1.asr_evidence.json", keep_backup=False)

    expected_norm = normalize_asr_text("".join(s.text for s in asr_legacy.segments))
    legacy_struct = _structural_summary(asr_legacy.segments, legacy_track, expected_norm=expected_norm, wav_path=wav_path)
    dp_struct = _structural_summary(asr_dp.segments, dp_track, expected_norm=expected_norm, wav_path=wav_path)

    # Optional ground-truth CER if reference SRT is supplied
    gt_cer = None
    if ref_srt_rel:
        ref_path = ROOT / ref_srt_rel
        ref_cues = ASRData.from_srt(ref_path.read_text(encoding="utf-8-sig")).segments
        ref_text = " ".join(c.text.strip() for c in ref_cues)
        leg_text = " ".join(c.text.strip() for c in asr_legacy.segments)
        dp_text = " ".join(c.text.strip() for c in asr_dp.segments)
        gt_cer = {
            "ref_text": ref_text,
            "legacy_text": leg_text,
            "dp_text": dp_text,
            "legacy_cer": round(character_error_rate(ref_text, leg_text), 4),
            "dp_cer": round(character_error_rate(ref_text, dp_text), 4),
        }

    # Shadow Mode ASRVerifier evaluation (read-only)
    shadow_summary = None
    if dp_track.is_reliable_word_timing():
        verifier = ASRVerifier(config=ASRVerifierConfig())
        s_rep = verifier.run_shadow(
            legacy_track,
            wav_path=wav_path if vad_compatible else None,
            run_secondary=run_qwen_shadow and vad_compatible and language == "ja",
        )
        s_rep.save(clip_dir / f"{clip_id}.shadow_verifier.json", keep_backup=False)
        by_cat = s_rep.summary.get("by_error_category") or {}
        by_dec = s_rep.summary.get("by_decision") or {}
        actionable_items = sum(
            v
            for k, v in by_dec.items()
            if k in ("shadow_candidate_missing", "shadow_candidate_recognition_error", "shadow_candidate_alignment")
        )
        shadow_summary = {
            "run_secondary_qwen": bool(run_qwen_shadow and vad_compatible and language == "ja"),
            "elapsed_ms": s_rep.elapsed_ms,
            "secondary_decode_count": s_rep.secondary_decode_count,
            "secondary_elapsed_ms": s_rep.secondary_elapsed_ms,
            "raw_gaps": s_rep.telemetry.get("raw_gap_count", 0),
            "gated_gaps": s_rep.telemetry.get("gated_gap_passed", 0),
            "missing_confirmed": by_dec.get("shadow_candidate_missing", 0),
            "recognition_errors": by_cat.get("recognition_error", 0),
            "alignment_anomalies": by_cat.get("alignment_anomaly", 0),
            "noise_suppressed": by_dec.get("shadow_noise_suppressed", 0),
            "actionable_total": actionable_items,
            "actionable_per_min": round(actionable_items / max(0.1, duration_s / 60.0), 2),
        }

    # Capture sample diffs between legacy and DP for qualitative audit (first 8 differing spans)
    diff_samples = []
    leg_texts = [s.text for s in asr_legacy.segments]
    dp_texts = [s.text for s in asr_dp.segments]
    if leg_texts != dp_texts:
        # Pair overlapping windows where text differs
        for seg in asr_dp.segments:
            ov_leg = [
                f"[{l.start_time/1000:.2f}-{l.end_time/1000:.2f}s] {l.text}"
                for l in asr_legacy.segments
                if min(l.end_time, seg.end_time) > max(l.start_time, seg.start_time)
            ]
            if not any(seg.text == l.text for l in asr_legacy.segments if min(l.end_time, seg.end_time) > max(l.start_time, seg.start_time)):
                diff_samples.append(
                    {
                        "dp": f"[{seg.start_time/1000:.2f}-{seg.end_time/1000:.2f}s] {seg.text}",
                        "legacy_overlapping": ov_leg,
                    }
                )
                if len(diff_samples) >= 8:
                    break

    return {
        "id": clip_id,
        "genre_tag": spec["genre_tag"],
        "wav": spec["wav"],
        "language": language,
        "duration_s": duration_s,
        "raw_word_count": len(legacy_track.raw_evidence.words),
        "cold_gpu_legacy_s": cold_legacy_s,
        "warm_toggle_dp_ms": warm_dp_ms,
        "warm_toggle_legacy_ms": warm_legacy_ms,
        "cache_hit_on_dp_toggle": bool(dp_run_meta.get("cache_hit")),
        "dp_segmentation_outcome": dp_run_meta.get("segmentation"),
        "legacy": legacy_struct,
        "dp_v1": dp_struct,
        "ground_truth_cer": gt_cer,
        "shadow_verifier": shadow_summary,
        "sample_diffs": diff_samples,
    }


def render_report(results: List[Dict[str, Any]]) -> str:
    lines = [
        "# Phase 3B 独立泛化实验报告（冻结 `dp-calibrated-v1`）",
        "",
        f"- **冻结配置版本**：`{DP_CALIBRATED_V1_VERSION}`",
        f"- **配置 SHA-256 指纹**：`{DP_CALIBRATED_V1_DIGEST}`（与 Phase 2 冻结快照逐字节一致，零调参）",
        "- **开发标定集（已排除）**：`START-606-C`、`MIMK-138-C` 未参与本报告任何统计",
        "",
        "## 一、目标场景覆盖盘点（诚实声明）",
        "",
        "| 目标场景 | 本地独立未见素材 | 状态说明 |",
        "|---|---|---|",
        "| 普通日语对话 + 静音切换 | `benchmarks/fixtures/日语VAD样本.wav` (240s, DASS-985) & `日语性能样本-15min.wav` (900s, DASS-985) | **已实测** |",
        "| 弱语音 / 易幻觉片段 | `benchmarks/hallucination-fix/reported-11m-13m.wav` (120s) | **已实测** |",
        "| 非日语 / 英语有参考稿对照 | `benchmarks/accuracy-20261122/known-speech.wav` (5.43s + `known-text.srt`) | **已实测（含真实 CER）** |",
        "| 多人广播 | 无本地独立素材（沙箱无外网下载权限） | **未覆盖（待补采素材）** |",
        "| 游戏实况 | 无本地独立素材 | **未覆盖（待补采素材）** |",
        "| 独立未见混响 | 无本地独立未见混响素材（原混响仅在开发集 `START-606-C`） | **未覆盖（待补采素材）** |",
        "| 真实中英日混合语言 | 无本地真实混语素材 | **未覆盖（待补采素材）** |",
        "",
        "## 二、缓存隔离与切换耗时实测（`legacy` 冷跑 → `dp_experimental` 热切换 → `legacy` 热回切）",
        "",
        "| 未见样本 | 时长(s) | 词数 | 冷跑 GPU (`legacy`) | 热切 `dp_experimental` (0 GPU) | 热回切 `legacy` (0 GPU) | 缓存命中 |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['id']}` ({r['genre_tag']}) | {r['duration_s']:.1f} | {r['raw_word_count']} | "
            f"{r['cold_gpu_legacy_s']:.2f} s | **{r['warm_toggle_dp_ms']:.2f} ms** | "
            f"{r['warm_toggle_legacy_ms']:.2f} ms | {'PASS' if r['cache_hit_on_dp_toggle'] else 'FAIL'} |"
        )
    lines.append("")

    lines.extend([
        "## 三、断句质量、字符保真、时间轴合法性与声学前导静音代理对照（`legacy` vs `dp-calibrated-v1`）",
        "",
        "> 口径说明：`L1漂移` (`projection_boundary_drift`) 仅衡量相对 Layer 1 原始词时间戳的漂移；`前导静音代理(p50/p95/max)` 衡量字幕 `start_ms` 到首帧 `>-42 dBFS` 能量的间隔（用于观察拉长词现象，不替代人工声学起音真值）。",
        "",
        "| 样本 | 后端 | 条数 | 字符保真 | 非法时间轴 | 片假名切 | 汉字送假名切 | 助词开头 | >30字 | >8.5s | <0.4s | L1漂移 | 中位/最大字数 | 前导静音代理 p50/p95/max (ms) |",
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in results:
        for bkey, blabel in (("legacy", "legacy"), ("dp_v1", "dp-calibrated-v1")):
            s = r[bkey]
            lp = s["leading_silence_proxy"]
            lp_str = f"{lp['p50_ms']}/{lp['p95_ms']}/{lp['max_ms']} (≥500ms:{lp['ge_500ms_count']})" if lp["count"] else "—"
            lines.append(
                f"| `{r['id']}` | `{blabel}` | {s['cue_count']} | "
                f"{'PASS' if s['char_preserved'] else 'FAIL'} | {s['illegal_timing_count']} | "
                f"{s['kata_chops']} | {s['kanji_okuri_chops']} | {s['bound_starts']} | "
                f"{s['over_30_chars']} | {s['over_8500_ms']} | {s['under_400_ms']} | "
                f"{s['projection_boundary_drift_vs_L1']} | {s['char_len_p50']}/{s['char_len_max']} | {lp_str} |"
            )
    lines.append("")

    # Ground-truth CER section
    cer_rows = [r for r in results if r.get("ground_truth_cer")]
    if cer_rows:
        lines.append("## 四、有参考稿未见样本真实 CER 对照")
        lines.append("")
        for r in cer_rows:
            g = r["ground_truth_cer"]
            lines.append(
                f"- `{r['id']}`: ref=`{g['ref_text']}` | legacy CER=`{g['legacy_cer']*100:.2f}%` | dp-v1 CER=`{g['dp_cer']*100:.2f}%`"
            )
        lines.append("")

    lines.extend([
        "## 五、Shadow Mode `ASRVerifier` 人工复核负担实测",
        "",
        "| 样本 | 是否跑 Qwen | 耗时(ms) | 原始空档 | 门控通过 | Qwen确认漏句 | 识别异常 | 对齐异常 | 噪声抑制 | 可行动项/分钟 |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        sv = r.get("shadow_verifier")
        if not sv:
            continue
        lines.append(
            f"| `{r['id']}` | {'是' if sv['run_secondary_qwen'] else '仅Stage1'} | {sv['elapsed_ms']:.1f} | "
            f"{sv['raw_gaps']} | {sv['gated_gaps']} | {sv['missing_confirmed']} | "
            f"{sv['recognition_errors']} | {sv['alignment_anomalies']} | {sv['noise_suppressed']} | "
            f"{sv['actionable_per_min']:.2f} |"
        )
    lines.append("")

    lines.append("## 六、典型分句差异抽样（仅记录观察，不改动 `dp-calibrated-v1` 权重）")
    lines.append("")
    for r in results:
        diffs = r.get("sample_diffs") or []
        lines.append(f"### `{r['id']}`（抽样 {len(diffs)} 处）")
        if not diffs:
            lines.append("- `legacy` 与 `dp-calibrated-v1` 输出完全一致。")
        for d in diffs:
            lines.append(f"- **DP**: `{d['dp']}`")
            lines.append(f"  - Legacy 重叠行: `{' || '.join(d['legacy_overlapping'])}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    # Verify frozen snapshot digest before running
    snap = json.loads(
        (ROOT / "benchmarks/phase2-dp-and-verifier/dp-calibrated-v1.snapshot.json").read_text(encoding="utf-8")
    )
    assert snap["config_digest_sha256"] == DP_CALIBRATED_V1_DIGEST, "Frozen dp-calibrated-v1 digest mismatch!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "id": "unseen-en-known",
            "genre_tag": "英语参考稿",
            "wav": "benchmarks/accuracy-20261122/known-speech.wav",
            "language": "en",
            "ref_srt": "benchmarks/accuracy-20261122/known-text.srt",
            "run_qwen_shadow": False,
        },
        {
            "id": "unseen-weak-11m-13m",
            "genre_tag": "弱语音/易幻觉",
            "wav": "benchmarks/hallucination-fix/reported-11m-13m.wav",
            "language": "ja",
            "run_qwen_shadow": True,
        },
        {
            "id": "unseen-vad-4min",
            "genre_tag": "日语对话+静音切分",
            "wav": "benchmarks/fixtures/日语VAD样本.wav",
            "language": "ja",
            "run_qwen_shadow": True,
        },
        {
            "id": "unseen-long-15min",
            "genre_tag": "日语长音频15min",
            "wav": "benchmarks/fixtures/日语性能样本-15min.wav",
            "language": "ja",
            "run_qwen_shadow": False,  # Stage 1 acoustic + alignment audit; skip 15min un-MDX Qwen batch cap
        },
    ]

    results = []
    for spec in specs:
        print(f"=== Evaluating unseen clip: {spec['id']} ({spec['wav']}) ===")
        res = evaluate_unseen_clip(spec)
        results.append(res)
        print(
            f"  done: cold={res['cold_gpu_legacy_s']}s, warm_dp={res['warm_toggle_dp_ms']}ms, "
            f"cues legacy={res['legacy']['cue_count']} vs dp={res['dp_v1']['cue_count']}"
        )

    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "dp_version": DP_CALIBRATED_V1_VERSION,
                "dp_config_digest": DP_CALIBRATED_V1_DIGEST,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    report_md = render_report(results)
    report_path = OUT_DIR / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"Phase 3B generalization report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
