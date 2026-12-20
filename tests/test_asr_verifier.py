"""Unit tests for Phase 2 Shadow Mode ASRVerifier (app/core/bk_asr/asr_verifier.py)."""

from __future__ import annotations

from array import array
from copy import deepcopy
from unittest.mock import patch
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import (
    ASRDataSeg,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawSegmentEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    UnreliableWordTimingError,
    build_from_segments,
)
from app.core.bk_asr.asr_verifier import (
    ASRVerifier,
    ASRVerifierConfig,
    AnomalyCandidate,
    _secondary_targets,
    SecondaryVerificationResult,
    compute_kana_similarity,
)


def _write_test_wav(path: Path, spans_amp: list[tuple[int, int, int]], total_ms: int = 8000, sr: int = 16000) -> None:
    """Write a synthetic PCM16 mono WAV with sine bursts at specified (start_ms, end_ms, amp)."""
    n_samples = int(total_ms * sr / 1000)
    samples = array("h", [0] * n_samples)
    for start_ms, end_ms, amp in spans_amp:
        s = max(0, int(start_ms * sr / 1000))
        e = min(n_samples, int(end_ms * sr / 1000))
        for i in range(s, e):
            # Modulated multi-tone speech-like envelope
            env = 0.5 + 0.5 * math.sin(2.0 * math.pi * 4.0 * i / sr)
            val = int(amp * env * math.sin(2.0 * math.pi * 340.0 * i / sr))
            samples[i] = max(-32768, min(32767, val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _build_mixed_anomaly_track() -> ASREvidenceTrack:
    run_id = "asr-verifier-test"
    words = [
        # Cue 1 (0.5-1.5s): normal cue
        RawWordEvidence(f"{run_id}:w:000000", 0, "おは", 500, 1000, 0.95, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence(f"{run_id}:w:000001", 0, "よう。", 1000, 1500, 0.96, TIMING_ORIGIN_REAL_WORD),
        # Gap in 2.0-3.5s (speech in orig & vocal) and 4.0-5.2s (BGM in orig only, silent in vocal)
        # Cue 2 (5.5-6.5s): single-kana repetition loop (5 x おお)
        RawWordEvidence(f"{run_id}:w:000002", 1, "おお", 5500, 5700, 0.41, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence(f"{run_id}:w:000003", 1, "おお", 5700, 5900, 0.25, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence(f"{run_id}:w:000004", 1, "おお", 5900, 6100, 0.45, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence(f"{run_id}:w:000005", 1, "おお", 6100, 6300, 0.48, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence(f"{run_id}:w:000006", 1, "おお", 6300, 6500, 0.50, TIMING_ORIGIN_REAL_WORD),
        # Cue 3 (6.8-9.2s): stretched word alignment anomaly (脳 = 2000ms)
        RawWordEvidence(f"{run_id}:w:000007", 2, "脳", 6800, 8800, 0.90, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence(f"{run_id}:w:000008", 2, "内", 8800, 9200, 0.95, TIMING_ORIGIN_REAL_WORD),
    ]
    raw_segs = (
        RawSegmentEvidence(0, "おはよう。", 500, 1500, (words[0].word_id, words[1].word_id), 0.05, -0.2, 1.1),
        RawSegmentEvidence(1, "おおおおおおおおおお", 5500, 6500, tuple(w.word_id for w in words[2:7]), 0.30, -0.8, 2.0),
        RawSegmentEvidence(2, "脳内", 6800, 9200, (words[7].word_id, words[8].word_id), 0.10, -0.3, 1.0),
    )
    cues = [
        SubtitleCueProjection(1, 500, 1500, "おはよう。", "seg-1", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", [words[0].word_id, words[1].word_id]),
        SubtitleCueProjection(2, 5500, 6500, "おおおおおおおおおお", "seg-2", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", [w.word_id for w in words[2:7]]),
        SubtitleCueProjection(3, 6800, 9200, "脳内", "seg-3", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", [words[7].word_id, words[8].word_id]),
    ]
    return ASREvidenceTrack(
        asr_run_id=run_id,
        language="ja",
        detected_language="ja",
        timing_origin=TIMING_ORIGIN_REAL_WORD,
        raw_evidence=RawASREvidence(words=tuple(words), raw_segments=raw_segs),
        derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
        subtitle_projection=SubtitleProjectionEvidence(cues=cues),
    )


class TestASRVerifierShadowMode(unittest.TestCase):
    def test_quiet_vocal_floor_keeps_activity_gate_and_mix_policy(self):
        track = _build_mixed_anomaly_track()
        verifier = ASRVerifier()
        spans = [{"start_ms": 2000, "end_ms": 3500}, {"start_ms": 4000, "end_ms": 5200}]
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "dialogue.wav"
            _write_test_wav(audio, [(2000, 3500, 500), (4000, 5200, 180)], total_ms=10000)
            mix = verifier.run_shadow(track, wav_path=audio, vad_speech_spans=spans, run_secondary=False)
            vocals = verifier.run_shadow(track, vocal_wav_path=audio, vad_speech_spans=spans, run_secondary=False)
        self.assertFalse([ev for ev in mix.evidence if ev.error_category == "missing_speech"])
        quiet, relative = [ev for ev in vocals.evidence if ev.error_category == "missing_speech"]
        self.assertTrue(-45 <= quiet.energy_db < -42)
        self.assertIn("quiet_vocal_gap", quiet.reason_codes)
        self.assertNotIn("relative_activity", quiet.reason_codes)
        self.assertIn("secondary_not_run", quiet.reason_codes)
        # The second modulated burst is below the absolute floor but stands out
        # against local silence. It is a candidate until independently decoded.
        self.assertEqual((relative.start_ms, relative.end_ms), (4000, 5200))
        self.assertTrue(-53 <= relative.energy_db < -52)
        self.assertIn("relative_activity", relative.reason_codes)
        self.assertIn("secondary_not_run", relative.reason_codes)
        self.assertEqual(relative.decision, "shadow_logged")
        self.assertEqual(vocals.secondary_decode_count, 0)

    def test_rebinding_requires_unchanged_projection_and_unambiguous_word_owners(self):
        track = _build_mixed_anomaly_track()
        unbound = deepcopy(track)
        for cue in unbound.subtitle_projection.cues:
            cue.segment_id = ""
        report = ASRVerifier().run_shadow(unbound, run_secondary=False)
        self.assertTrue(report.matches_track_structure(track))
        changed = deepcopy(track)
        changed.subtitle_projection.cues[0].text = "別の字幕"
        self.assertFalse(report.matches_track_structure(changed))
        original_digest = report.projection_digest
        self.assertEqual(report.rebind_segment_ids_from_track(changed), 0)
        self.assertEqual(report.projection_digest, original_digest)
        self.assertFalse(report.matches_track(changed))
        changed = deepcopy(track)
        changed.derived_verification.effective_word_ids.pop()
        self.assertFalse(report.matches_track_structure(changed))
        a, b, _ = track.subtitle_projection.cues
        ev = report.evidence[0]
        ev.error_category = "alignment_anomaly"
        ev.source_word_ids = [a.source_word_ids[-1], b.source_word_ids[0]]
        ev.primary_text = a.text
        ev.start_ms, ev.end_ms = a.start_ms, a.end_ms
        report.rebind_segment_ids_from_track(track)
        self.assertFalse(ev.segment_id)
        self.assertTrue(report.matches_track(track))

    def test_late_scan_cannot_overwrite_a_report_bound_during_translation(self):
        from app.application.project_service import ProjectService
        from app.core.bk_asr.asr_evidence import project_evidence_path
        from app.core.bk_asr.asr_verifier import save_project_shadow_verifier, load_project_shadow_verifier

        with tempfile.TemporaryDirectory() as tmp:
            source = str(Path(tmp) / "clip.raw.srt")
            Path(source).write_text("1\n00:00:00,500 --> 00:00:01,500\nおはよう。\n", encoding="utf-8")
            bound = _build_mixed_anomaly_track()
            unbound = deepcopy(bound)
            for cue in unbound.subtitle_projection.cues:
                cue.segment_id = ""
            path, *_ = project_evidence_path(source)
            unbound.save(path)
            verifier = ASRVerifier()
            new = verifier.run_shadow(bound, run_secondary=False)
            stale = verifier.run_shadow(unbound, run_secondary=False)
            def finish_translation(*args, **kwargs):
                bound.save(path)
                save_project_shadow_verifier(new, source)
                return stale

            with patch.object(ASRVerifier, "run_shadow", side_effect=finish_translation):
                result = ProjectService.compute_shadow_verifier(source, None)
            self.assertIsNone(result.report)
            stored, _ = load_project_shadow_verifier(source)
            self.assertTrue(stored.matches_track(bound))
            with patch.object(ASRVerifier, "run_shadow", side_effect=AssertionError("unexpected rescan")):
                reopened = ProjectService.compute_shadow_verifier(source, None)
            self.assertTrue(reopened.report.matches_track(bound))

    def test_preserve_only_unchanged_dismissal_ids(self):
        old = ASRVerifier().run_shadow(_build_mixed_anomaly_track(), run_secondary=False)
        new = deepcopy(old)
        for i, record in enumerate(new.evidence):
            record.evidence_id = f"new-{i}"
        new.evidence[0].primary_text = "変更"
        new.preserve_unchanged_ids(old)
        self.assertEqual(new.evidence[0].evidence_id, "new-0")
        self.assertEqual(new.evidence[1].evidence_id, old.evidence[1].evidence_id)

    def test_optional_secondary_decode_shares_budget_across_categories_and_time(self):
        candidates = [
            AnomalyCandidate(f"{cat}-{i}", "test", cat, i * 1000, i * 1000 + 500,
                             needs_secondary_decode=True, gate_passed=i != 0)
            for cat in ("missing_speech", "recognition_error", "alignment_anomaly") for i in range(20)
        ]
        selected = _secondary_targets(candidates, 6)
        self.assertEqual(len(selected), 6)
        self.assertTrue(all(c.gate_passed for c in selected))
        for cat in {c.error_category for c in candidates}:
            first, last = [c for c in selected if c.error_category == cat]
            self.assertLess(first.start_ms, 10000)
            self.assertGreater(last.start_ms, 10000)
        self.assertFalse(_secondary_targets(candidates, 0))

    def test_rejects_unreliable_timing_origin(self):
        track = build_from_segments(
            segments=[ASRDataSeg("テスト", 0, 1000)],
            timing_origin=TIMING_ORIGIN_ESTIMATED,
        )
        verifier = ASRVerifier(secondary_fn=lambda cands, wav, cfg: {})
        with self.assertRaises(UnreliableWordTimingError):
            verifier.run_shadow(track)

    def test_three_error_categories_mdx_gating_and_shadow_immutability(self):
        track = _build_mixed_anomaly_track()
        before_digest = track.raw_evidence.raw_evidence_digest
        before_cues = [c.to_dict() for c in track.subtitle_projection.cues]

        with tempfile.TemporaryDirectory() as tmp:
            orig_wav = Path(tmp) / "orig.wav"
            vocal_wav = Path(tmp) / "vocal.wav"
            # Both 2.0-3.5s (speech) and 4.0-5.2s (BGM) have energy in orig_wav;
            # ONLY 2.0-3.5s has energy in vocal_wav (44.1kHz to also test multi-rate MDX support!).
            _write_test_wav(orig_wav, [(500, 1500, 6000), (2000, 3500, 5000), (4000, 5200, 5000), (6800, 9200, 5000)], total_ms=10000, sr=16000)
            _write_test_wav(vocal_wav, [(500, 1500, 6000), (2000, 3500, 4800), (6800, 9200, 4800)], total_ms=10000, sr=44100)

            vad_spans = [
                {"start_ms": 500, "end_ms": 1500},
                {"start_ms": 2000, "end_ms": 3500},
                {"start_ms": 4000, "end_ms": 5200},
                {"start_ms": 6800, "end_ms": 9200},
            ]

            decoded_ids = []

            def fake_secondary(candidates, wav, cfg):
                out = {}
                for c in candidates:
                    if not c.needs_secondary_decode:
                        continue
                    decoded_ids.append(c.candidate_id)
                    if c.suspect_type == "gap":
                        out[c.candidate_id] = SecondaryVerificationResult(
                            candidate_id=c.candidate_id,
                            secondary_text="洗脳を開始します。",
                            secondary_kana="せんのうをかいしします",
                            secondary_language="ja",
                            backend="mock-qwen",
                        )
                    elif c.suspect_type == "repetition":
                        out[c.candidate_id] = SecondaryVerificationResult(
                            candidate_id=c.candidate_id,
                            secondary_text="",
                            backend="mock-qwen",
                        )
                    elif c.suspect_type == "alignment_anomaly":
                        out[c.candidate_id] = SecondaryVerificationResult(
                            candidate_id=c.candidate_id,
                            secondary_text="強制執行脳内",
                            secondary_kana="きょうせいしっこうのうない",
                            backend="mock-qwen",
                        )
                return out

            verifier = ASRVerifier(config=ASRVerifierConfig(), secondary_fn=fake_secondary)
            report = verifier.run_shadow(
                track,
                wav_path=orig_wav,
                vocal_wav_path=vocal_wav,
                vad_speech_spans=vad_spans,
            )

            self.assertEqual(report.mode, "shadow")
            self.assertTrue(all(ev.mode == "shadow" for ev in report.evidence))

            # 1. missing_speech: 2.0-3.5s passes MDX gate & Qwen confirms; 4.0-5.2s suppressed by MDX gate BEFORE Qwen!
            missing = [ev for ev in report.evidence if ev.error_category == "missing_speech"]
            self.assertEqual(len(missing), 2)
            confirmed = [ev for ev in missing if ev.decision == "shadow_candidate_missing"]
            suppressed = [ev for ev in missing if ev.decision == "shadow_noise_suppressed"]
            self.assertEqual(len(confirmed), 1)
            self.assertEqual(confirmed[0].secondary_text, "洗脳を開始します。")
            self.assertEqual(len(suppressed), 1)
            self.assertIn("mdx_vocal_rms_below_floor", suppressed[0].reason_codes)

            # 2. recognition_error: single-kana repetition caught & confirmed by empty Qwen output
            rec_errs = [ev for ev in report.evidence if ev.error_category == "recognition_error"]
            self.assertEqual(len(rec_errs), 1)
            self.assertEqual(rec_errs[0].suspect_type, "repetition")
            self.assertEqual(rec_errs[0].decision, "shadow_candidate_recognition_error")
            self.assertIn("single_kana_loop", rec_errs[0].reason_codes)

            # 3. alignment_anomaly: stretched short word separated into alignment_anomaly category
            aligns = [ev for ev in report.evidence if ev.error_category == "alignment_anomaly"]
            self.assertGreaterEqual(len(aligns), 1)
            self.assertEqual(aligns[0].suspect_type, "alignment_anomaly")
            self.assertEqual(aligns[0].decision, "shadow_candidate_alignment")

            # 4. Non-mutation guarantee on Layer 1 & Layer 3
            attached = report.attach_shadow_evidence(track)
            self.assertEqual(track.raw_evidence.raw_evidence_digest, before_digest)
            self.assertEqual(attached.raw_evidence.raw_evidence_digest, before_digest)
            self.assertEqual([c.to_dict() for c in track.subtitle_projection.cues], before_cues)
            self.assertEqual([c.to_dict() for c in attached.subtitle_projection.cues], before_cues)
            self.assertEqual(len(track.derived_verification.verifier_evidence), 0)
            self.assertEqual(len(attached.derived_verification.verifier_evidence), len(report.evidence))

    def test_kana_similarity_distinguishes_agreement_vs_disagreement(self):
        high = compute_kana_similarity("テストします", "てすとします", kana_a="てすとします", kana_b="てすとします")
        low = compute_kana_similarity("洗脳開始", "ありがとう", kana_a="せんのうかいし", kana_b="ありがとう")
        self.assertIsNotNone(high)
        self.assertIsNotNone(low)
        self.assertGreater(high, 0.9)
        self.assertLess(low, 0.3)


if __name__ == "__main__":
    unittest.main()
