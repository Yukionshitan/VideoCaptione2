"""Phase 1 real-sample benchmark: measure ASREvidenceTrack persistence, SQLite cache recovery,
VAD word-level coverage, and Shadow Mode alignment_anomaly distribution.

Runs completely isolated from user AppData/cache and AppData/settings.json.
Never modifies frozen baseline directories or production splitting rules.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.bk_asr import base as asr_base
from app.core.bk_asr.asr_diagnostics import analyze_evidence_diagnostics
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from scripts.eval_baseline import evaluate_run, render_comparison_markdown


def _wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"仅支持 16kHz 单声道 16-bit PCM WAV: {wav_path}")
        return stream.getnframes() / float(stream.getframerate())


def run_evidence_benchmark(
    *,
    audio_path: Path,
    output_dir: Path,
    sample_name: str,
    model: str = "large-v3",
    device: str = "cuda",
    batched: bool = True,
    batch_size: int = 4,
    vad_method: str = "silero_v4",
    vad_threshold: float = 0.4,
    language: str = "ja",
    program: Path = ROOT / "resource/bin/Faster-Whisper-XXL-r245.4/faster-whisper-xxl.exe",
    model_dir: Path = ROOT / "AppData/models",
    baseline_dir: Path | None = None,
    clean_isolated_cache: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "_isolated_cache"
    audit_dir = output_dir / "_isolated_audit"
    if clean_isolated_cache:
        for d in (cache_dir, audit_dir):
            if d.exists():
                shutil.rmtree(d)
    cache_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    duration_s = _wav_duration_seconds(audio_path)

    def _make_engine():
        with patch.object(asr_base, "CACHE_PATH", str(cache_dir)):
            return FasterWhisperASR(
                audio_path=str(audio_path.resolve()),
                faster_whisper_program=str(program.resolve()),
                whisper_model=model,
                model_dir=str(model_dir.resolve()),
                language=language,
                device=device,
                use_cache=True,
                need_word_time_stamp=False,
                vad_filter=True,
                vad_threshold=vad_threshold,
                vad_method=vad_method,
                batched=batched,
                batch_size=batch_size,
                auto_reduce_batch=True,
                source_name=audio_path.name,
                audit_dir=audit_dir,
            )

    # Run 1: Cold ASR run -> writes ASRCache + ASREvidenceCache (SQLite) + sidecar
    engine1 = _make_engine()
    engine2 = None
    try:
        t0 = time.perf_counter()
        data1 = engine1.run()
        cold_seconds = round(time.perf_counter() - t0, 4)
        track1 = data1.evidence_track
        if track1 is None:
            raise RuntimeError("冷启动识别未产出 ASREvidenceTrack")

        srt_path = output_dir / f"{sample_name}.ja.srt"
        evidence_path = output_dir / f"{sample_name}.asr_evidence.json"
        data1.to_srt(save_path=str(srt_path))
        track1.save(evidence_path, keep_backup=False)

        # Remove audit sidecar before Run 2 so warm recovery is proven to come from SQLite ASREvidenceCache!
        cache_key = engine1._get_key()
        audit_ev_sidecar = engine1._evidence_cache_path(cache_key)
        if audit_ev_sidecar.exists():
            audit_ev_sidecar.unlink()
        ev_cache_stats = engine1.cache_manager.get_asr_evidence_stats()
        engine1.cache_manager.db_manager.close()

        sqlite_db_bytes = sum(
            p.stat().st_size
            for p in cache_dir.glob("cache.db*")
            if p.is_file()
        )
        evidence_json_bytes = evidence_path.stat().st_size

        # Run 2: Warm cache hit from fresh FasterWhisperASR instance
        engine2 = _make_engine()
        t1 = time.perf_counter()
        data2 = engine2.run()
        warm_recovery_seconds = round(time.perf_counter() - t1, 5)
        track2 = data2.evidence_track
        if track2 is None:
            raise RuntimeError("缓存命中未恢复 ASREvidenceTrack")

        cache_recovery_checks = {
            "cache_hit": bool(engine2.last_run.get("cache_hit")),
            "recovered_from_cache": bool(track2.recovered_from_cache),
            "legacy_cache_degraded": bool(track2.legacy_cache_degraded),
            "asr_run_id_identical": track2.asr_run_id == track1.asr_run_id,
            "raw_digest_identical": (
                track2.raw_evidence.raw_evidence_digest == track1.raw_evidence.raw_evidence_digest
            ),
            "word_ids_identical": (
                [w.word_id for w in track2.raw_evidence.words]
                == [w.word_id for w in track1.raw_evidence.words]
            ),
            "projection_lineage_identical": (
                [c.source_word_ids for c in track2.subtitle_projection.cues]
                == [c.source_word_ids for c in track1.subtitle_projection.cues]
            ),
            "cue_count_identical": len(data2.segments) == len(data1.segments),
        }
        cache_recovery_passed = all(
            [
                cache_recovery_checks["cache_hit"],
                cache_recovery_checks["recovered_from_cache"],
                not cache_recovery_checks["legacy_cache_degraded"],
                cache_recovery_checks["asr_run_id_identical"],
                cache_recovery_checks["raw_digest_identical"],
                cache_recovery_checks["word_ids_identical"],
                cache_recovery_checks["projection_lineage_identical"],
                cache_recovery_checks["cue_count_identical"],
            ]
        )

        # Phase 1 diagnostics on the cache-recovered track
        t_diag = time.perf_counter()
        diagnostics = analyze_evidence_diagnostics(track2, wav_path=audio_path)
        diagnostics_seconds = round(time.perf_counter() - t_diag, 4)

        baseline_eval = None
        if baseline_dir is not None and (baseline_dir / "baseline.json").is_file():
            baseline_eval = evaluate_run(
                baseline_dir,
                srt_path,
                evidence_json=evidence_path,
                audio_wav=audio_path,
                run_id=f"{sample_name}-{model}-b{batch_size if batched else 'seq'}",
            )
            eval_md = render_comparison_markdown(
                [baseline_eval], title=f"Phase 1 实测基线评测：{sample_name}"
            )
            (output_dir / f"{sample_name}.eval_baseline.md").write_text(eval_md, encoding="utf-8")
            (output_dir / f"{sample_name}.eval_baseline.json").write_text(
                json.dumps(baseline_eval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        report = {
            "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            "sample_name": sample_name,
            "audio_path": str(audio_path.resolve()),
            "audio_duration_seconds": round(duration_s, 3),
            "config": {
                "program": str(program.resolve()),
                "model": model,
                "device": device,
                "batched": batched,
                "batch_size": batch_size if batched else None,
                "vad_method": vad_method,
                "vad_threshold": vad_threshold,
                "language": language,
            },
            "cold_run": {
                "wall_seconds": cold_seconds,
                "audio_seconds_per_second": round(duration_s / cold_seconds, 2) if cold_seconds > 0 else None,
                "hallucination_check": engine1.last_run.get("hallucination_check"),
                "cue_count": len(data1.segments),
            },
            "storage": {
                "evidence_json_path": str(evidence_path),
                "evidence_json_bytes": evidence_json_bytes,
                "sqlite_cache_db_bytes": sqlite_db_bytes,
                "asr_evidence_cache_stats": ev_cache_stats,
            },
            "warm_cache_recovery": {
                "wall_seconds": warm_recovery_seconds,
                "wall_ms": round(warm_recovery_seconds * 1000.0, 2),
                "passed": cache_recovery_passed,
                "checks": cache_recovery_checks,
            },
            "diagnostics_wall_seconds": diagnostics_seconds,
            "diagnostics": diagnostics,
            "baseline_eval_summary": (
                {
                    "consistency_passed": baseline_eval["consistency"]["passed"],
                    "half_coverage_rate": baseline_eval["coverage"]["half_coverage_rate"],
                    "semantic_usability_rate": baseline_eval["coverage"]["semantic_usability_rate"],
                    "no_overlap": baseline_eval["coverage"]["no_overlap"],
                    "written_cer": baseline_eval["asr_accuracy"]["written_cer"],
                    "kana_cer": baseline_eval["asr_accuracy"]["kana_cer"],
                    "entity_exact_rate": baseline_eval["entities"]["exact_rate"],
                    "entity_phonetic_rate": baseline_eval["entities"]["phonetic_rate"],
                    "orphaned_fragments": baseline_eval["segmentation"]["orphaned_fragments"],
                    "overlong_ge_10s": baseline_eval["segmentation"]["overlong_ge_10s"],
                    "outside_reference_count": baseline_eval["hallucinations"]["outside_reference_count"],
                }
                if baseline_eval
                else None
            ),
        }
        (output_dir / f"{sample_name}.benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return report
    finally:
        engine1.cache_manager.db_manager.close()
        if engine2 is not None:
            engine2.cache_manager.db_manager.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-name", required=True)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-batched", action="store_true")
    parser.add_argument("--vad-method", default="silero_v4")
    parser.add_argument("--vad-threshold", type=float, default=0.4)
    parser.add_argument("--language", default="ja")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument(
        "--program",
        type=Path,
        default=ROOT / "resource/bin/Faster-Whisper-XXL-r245.4/faster-whisper-xxl.exe",
    )
    args = parser.parse_args(argv)

    report = run_evidence_benchmark(
        audio_path=args.audio,
        output_dir=args.output,
        sample_name=args.sample_name,
        model=args.model,
        device=args.device,
        batched=not args.no_batched,
        batch_size=args.batch_size,
        vad_method=args.vad_method,
        vad_threshold=args.vad_threshold,
        language=args.language,
        program=args.program,
        baseline_dir=args.baseline,
    )
    sm = report["diagnostics"]["summary"]
    wc = report["diagnostics"].get("word_coverage") or {}
    aa = report["diagnostics"].get("alignment_anomalies") or {}
    print(
        json.dumps(
            {
                "sample": report["sample_name"],
                "audio_s": report["audio_duration_seconds"],
                "cold_s": report["cold_run"]["wall_seconds"],
                "warm_cache_ms": report["warm_cache_recovery"]["wall_ms"],
                "cache_recovery_passed": report["warm_cache_recovery"]["passed"],
                "evidence_json_kb": round(report["storage"]["evidence_json_bytes"] / 1024.0, 2),
                "sqlite_db_kb": round(report["storage"]["sqlite_cache_db_bytes"] / 1024.0, 2),
                "raw_words": sm["raw_word_count"],
                "effective_words": sm["effective_word_count"],
                "cues": sm["projected_cue_count"],
                "exact_word_mapped_ratio": sm["exact_word_mapped_ratio"],
                "vad_word_coverage_ratio": wc.get("word_coverage_ratio"),
                "uncovered_gaps_inter_intra": [
                    wc.get("inter_cue_gap_count"),
                    wc.get("intra_cue_gap_count"),
                ],
                "shadow_alignment_anomalies": aa.get("total_anomalies"),
                "anomaly_by_reason": aa.get("by_reason_code"),
                "baseline_eval": report["baseline_eval_summary"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["warm_cache_recovery"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
