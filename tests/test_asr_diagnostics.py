"""Unit tests for Phase 1 ASR diagnostics, VAD word-level coverage, shadow alignment_anomaly,
eval_baseline --evidence-json integration, and CacheManager evidence stats/pruning.
"""

from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_UNKNOWN,
)
from app.core.bk_asr.asr_diagnostics import (
    DiagnosticsConfig,
    analyze_evidence_diagnostics,
    compute_word_coverage_gaps,
    detect_alignment_anomalies,
    extract_vad_speech_spans,
    summarize_evidence_track,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    UnreliableWordTimingError,
    build_from_faster_whisper,
)
from app.core.storage.cache_manager import CacheManager
from scripts.eval_baseline import evaluate_run, main as eval_main, render_comparison_markdown


def _write_synthetic_speech_wav(path: Path, total_ms: int, active_spans_ms: list[tuple[int, int]]) -> None:
    """Create a 16kHz mono PCM16 WAV with multi-harmonic voiced tone inside active_spans_ms."""
    sample_rate = 16000
    total_samples = int(total_ms * sample_rate / 1000)
    samples = array("h", [0] * total_samples)
    for start_ms, end_ms in active_spans_ms:
        a = max(0, int(start_ms * sample_rate / 1000))
        b = min(total_samples, int(end_ms * sample_rate / 1000))
        for n in range(a, b):
            t = n / sample_rate
            # Speech-like fundamental + harmonics (~180Hz/360Hz/720Hz) well above -45 dBFS
            val = (
                0.45 * math.sin(2.0 * math.pi * 180.0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 360.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 720.0 * t)
            )
            samples[n] = int(max(-30000, min(30000, val * 14000)))
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wf.writeframes(samples.tobytes())


class ASRDiagnosticsTests(unittest.TestCase):
    def _sample_track(self) -> ASREvidenceTrack:
        metadata_segments = [
            {
                "id": 0,
                "start": 1.0,
                "end": 5.0,
                "text": "あ、これはテストです。",
                "no_speech_prob": 0.01,
                "avg_logprob": -0.2,
                "compression_ratio": 1.0,
                "words": [
                    # Stretched short word (<=2 chars, 1.5s duration -> stretched_short_word)
                    {"word": "あ、", "start": 1.0, "end": 2.5, "probability": 0.90},
                    # Low-confidence cluster (>=3 consecutive words < 0.35) + collapsed timing (<=40ms)
                    {"word": "これ", "start": 4.0, "end": 4.03, "probability": 0.20},
                    {"word": "は", "start": 4.03, "end": 4.06, "probability": 0.25},
                    {"word": "テスト", "start": 4.06, "end": 4.5, "probability": 0.30},
                    {"word": "です。", "start": 4.5, "end": 5.0, "probability": 0.95},
                ],
            },
            {
                "id": 1,
                "start": 9.0,
                "end": 12.0,
                "text": "長い単語",
                "no_speech_prob": 0.02,
                "avg_logprob": -0.3,
                "compression_ratio": 1.0,
                "words": [
                    # Overlong single word (>= 2.5s, >2 chars -> overlong_word_duration)
                    {"word": "長い単語", "start": 9.0, "end": 12.0, "probability": 0.85},
                ],
            },
        ]
        kept = [
            ASRDataSeg("あ、これはテストです。", 1000, 5000),
            # Deliberately shift projected end by +700ms to test projection_boundary_drift
            ASRDataSeg("長い単語", 9000, 12700),
        ]
        return build_from_faster_whisper(
            metadata_segments=metadata_segments,
            kept_segments=kept,
            raw_srt=ASRData(kept).to_srt(),
            filter_status="checked",
            audio_sha256="a" * 64,
            audio_crc32="11223344",
            config_hash="c" * 64,
            cache_key="11223344-cfg",
            model_name="large-v3",
            language="ja",
        )

    def test_require_reliable_word_timing_rejects_estimated_and_unknown_tracks(self):
        for bad_origin in (TIMING_ORIGIN_ESTIMATED, TIMING_ORIGIN_UNKNOWN):
            track = ASREvidenceTrack(asr_run_id="asr-bad", timing_origin=bad_origin)
            with self.assertRaises(UnreliableWordTimingError):
                compute_word_coverage_gaps(track, [{"start_ms": 0, "end_ms": 1000}])
            with self.assertRaises(UnreliableWordTimingError):
                detect_alignment_anomalies(track)
            diag = analyze_evidence_diagnostics(track)
            self.assertIsNone(diag["word_coverage"])
            self.assertIsNone(diag["alignment_anomalies"])
            self.assertIn("unreliable_word_timing", diag["skipped_reason"])

    def test_word_coverage_set_difference_distinguishes_inter_cue_and_intra_cue_gaps(self):
        track = self._sample_track()
        # VAD spans:
        # 1) [1000, 5000]: has an INTRA-CUE uncovered speech gap around [2680, 3820] inside cue #1!
        # 2) [6000, 7500]: completely outside all cues -> INTER-CUE uncovered gap!
        # 3) [9000, 12000]: fully covered by cue #2 word [9000, 12000].
        vad_spans = [
            {"start_ms": 1000, "end_ms": 5000},
            {"start_ms": 6000, "end_ms": 7500},
            {"start_ms": 9000, "end_ms": 12000},
        ]
        cov = compute_word_coverage_gaps(track, vad_spans)
        self.assertEqual(cov["vad_span_count"], 3)
        self.assertEqual(cov["total_vad_speech_ms"], 8500)
        self.assertEqual(cov["suspect_gap_count"], 2)
        self.assertEqual(cov["intra_cue_gap_count"], 1)
        self.assertEqual(cov["inter_cue_gap_count"], 1)
        self.assertLess(cov["word_coverage_ratio"], 0.75)
        self.assertGreater(cov["word_coverage_ratio"], 0.55)

        kinds = {g["kind"]: g for g in cov["suspect_gaps"]}
        self.assertEqual(kinds["gap_intra_cue"]["overlapping_cue_indices"], [1])
        self.assertEqual(kinds["gap_inter_cue"]["overlapping_cue_indices"], [])

    def test_gap_index_preserves_projection_order_and_excludes_touching_boundaries(self):
        from app.core.bk_asr.asr_evidence import SubtitleCueProjection

        track = self._sample_track()
        track.subtitle_projection.cues = [
            SubtitleCueProjection(5, 7500, 8500, "late"),
            SubtitleCueProjection(3, 6100, 6500, "inside"),
            SubtitleCueProjection(1, 5000, 6000, "touch"),
            SubtitleCueProjection(4, 5500, 8500, "both"),
            SubtitleCueProjection(2, 6100, 6100, "zero"),
        ]
        result = compute_word_coverage_gaps(track, [
            {"start_ms": 6000, "end_ms": 7500}, {"start_ms": 7900, "end_ms": 8600},
        ])
        self.assertEqual([gap["overlapping_cue_indices"] for gap in result["suspect_gaps"]], [[3, 4], [5, 4]])

    def test_shadow_alignment_anomaly_detector_catches_all_five_categories_without_mutating_track(self):
        track = self._sample_track()
        before_digest = track.raw_evidence.raw_evidence_digest
        res = detect_alignment_anomalies(track)
        self.assertEqual(res["mode"], "shadow")
        codes = res["by_reason_code"]
        self.assertEqual(codes.get("stretched_short_word"), 1)
        self.assertEqual(codes.get("collapsed_word_timing"), 1)
        self.assertEqual(codes.get("low_confidence_word_cluster"), 1)
        self.assertEqual(codes.get("overlong_word_duration"), 1)
        self.assertEqual(codes.get("projection_boundary_drift"), 1)
        self.assertEqual(res["total_anomalies"], 5)
        self.assertEqual(res["affected_cue_count"], 2)
        # Verify strictly Shadow Mode & Layer 1 immutability
        for ev in res["shadow_evidence"]:
            self.assertEqual(ev["mode"], "shadow")
            self.assertEqual(ev["decision"], "shadow_logged")
            self.assertEqual(ev["suspect_type"], "alignment_anomaly")
            self.assertEqual(ev["error_category"], "alignment_anomaly")
        self.assertEqual(track.raw_evidence.raw_evidence_digest, before_digest)
        self.assertTrue(track.raw_evidence.verify_integrity())

    def test_extract_vad_speech_spans_on_synthetic_pcm_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "synth.wav"
            _write_synthetic_speech_wav(wav_path, total_ms=6000, active_spans_ms=[(1000, 2200), (3500, 4800)])
            spans, dur_ms = extract_vad_speech_spans(wav_path)
            self.assertEqual(dur_ms, 6000)
            self.assertGreaterEqual(len(spans), 2)
            self.assertTrue(all(s["rms_db"] > -45.0 for s in spans))

    def test_eval_baseline_integrates_evidence_json_and_detects_layer1_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "baseline"
            base.mkdir()
            wav_path = base / "mono.wav"
            _write_synthetic_speech_wav(wav_path, total_ms=14000, active_spans_ms=[(1000, 5000), (6000, 7200), (9000, 12000)])

            ja_ref = base / "ref.ja.srt"
            zh_ref = base / "ref.zh.srt"
            ASRData([
                ASRDataSeg("あ、これはテストです。", 1000, 5000),
                ASRDataSeg("長い単語", 9000, 12000),
            ]).to_srt(save_path=str(ja_ref))
            ASRData([
                ASRDataSeg("啊，这是测试。", 1000, 5000),
                ASRDataSeg("长单词", 9000, 12000),
            ]).to_srt(save_path=str(zh_ref))
            ref_doc = {
                "schema_version": "baseline-reference-v1",
                "baseline_id": "mini-ev-base",
                "frozen": True,
                "cue_count": 2,
                "entity_glossary": {
                    "test": {"canonical_ja": "テスト", "canonical_zh": "测试", "reading": "てすと", "kind": "domain_term", "accepted_ja": ["テスト"]},
                },
                "cues": [
                    {"ref_id": "ref_001", "index": 1, "start_ms": 1000, "end_ms": 5000, "ja": "あ、これはテストです。", "zh": "啊，这是测试。", "style": "normal", "entities": ["test"]},
                    {"ref_id": "ref_002", "index": 2, "start_ms": 9000, "end_ms": 12000, "ja": "長い単語", "zh": "长单词", "style": "normal", "entities": []},
                ],
            }
            ref_json = base / "reference.json"
            ref_json.write_text(json.dumps(ref_doc, ensure_ascii=False), encoding="utf-8")
            sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            manifest = {
                "baseline_id": "mini-ev-base",
                "frozen": True,
                "audio": {"mono_16k": {"file": wav_path.name, "sha256": sha(wav_path)}},
                "subtitles": {
                    "spoken_baseline_srt": zh_ref.name,
                    "spoken_baseline_srt_sha256": sha(zh_ref),
                    "reference_ja_srt": ja_ref.name,
                    "reference_ja_srt_sha256": sha(ja_ref),
                    "reference_json": ref_json.name,
                    "reference_json_sha256": sha(ref_json),
                },
            }
            (base / "baseline.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            track = self._sample_track()
            ev_path = root / "evidence.json"
            track.save(ev_path, keep_backup=False)

            report = evaluate_run(base, ja_ref, evidence_json=ev_path)
            self.assertTrue(report["consistency"]["passed"])
            ed = report["evidence_diagnostics"]
            self.assertIsNotNone(ed)
            self.assertEqual(ed["summary"]["exact_word_mapped_ratio"], 1.0)
            self.assertIsNotNone(ed["word_coverage"])
            self.assertEqual(ed["alignment_anomalies"]["total_anomalies"], 5)

            md = render_comparison_markdown([report])
            self.assertIn("ASR 词级证据与声学覆盖诊断", md)
            self.assertIn("real_word_timestamp", md)

            # CLI integration with --evidence-json
            rc = eval_main(["evaluate", "--baseline", str(base), "--ja-srt", str(ja_ref), "--evidence-json", str(ev_path)])
            self.assertEqual(rc, 0)

            # Tampering Layer 1 raw word in evidence JSON MUST fail eval_baseline consistency check
            tampered = json.loads(ev_path.read_text(encoding="utf-8"))
            tampered["raw_evidence"]["words"][0]["start_ms"] = 123
            ev_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
            bad_report = evaluate_run(base, ja_ref, evidence_json=ev_path)
            self.assertFalse(bad_report["consistency"]["passed"])
            self.assertTrue(any("完整性校验失败" in e for e in bad_report["consistency"]["errors"]))

    def test_cache_manager_asr_evidence_stats_and_orphan_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            cm = CacheManager(str(Path(tmp) / "cache"))
            try:
                cm.set_asr_result("key-live", "FasterWhisperASR", "1\n00:00:00,000 --> 00:00:01,000\nhello\n")
                cm.set_asr_evidence("key-live", "FasterWhisperASR", {"asr_run_id": "asr-live"})
                cm.set_asr_evidence("key-orphan", "FasterWhisperASR", {"asr_run_id": "asr-orphan"})

                stats_before = cm.get_asr_evidence_stats()
                self.assertEqual(stats_before["row_count"], 2)
                self.assertGreater(stats_before["approx_json_bytes"], 20)

                pruned = cm.prune_orphaned_asr_evidence()
                self.assertEqual(pruned, 1)
                stats_after = cm.get_asr_evidence_stats()
                self.assertEqual(stats_after["row_count"], 1)
                self.assertIsNotNone(cm.get_asr_evidence("key-live", "FasterWhisperASR"))
                self.assertIsNone(cm.get_asr_evidence("key-orphan", "FasterWhisperASR"))
            finally:
                cm.db_manager.close()


if __name__ == "__main__":
    unittest.main()
