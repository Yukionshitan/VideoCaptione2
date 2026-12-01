"""Unit & safety-degradation tests for Phase 3C.1 Shadow Acoustic Alignment Refiner."""

from __future__ import annotations

from array import array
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

from app.core.bk_asr.acoustic_alignment_refiner import (
    ACOUSTIC_REFINER_VERSION,
    AcousticRefinerConfig,
    load_project_acoustic_refiner,
    project_dp_with_shadow_overlay,
    refine_acoustic_alignment_shadow,
    save_project_acoustic_refiner,
)
from app.core.bk_asr.asr_data import (
    ASRDataSeg,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_UNKNOWN,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawSegmentEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    build_from_segments,
)
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    compute_audio_sha256,
)


def _write_synth_wav(
    path: Path,
    spans_amp: list[tuple[int, int, int]],
    *,
    bg_amp: int = 30,
    total_ms: int = 12000,
    sr: int = 16000,
) -> None:
    n = int(total_ms * sr / 1000)
    pcm = array("h", [0] * n)
    for i in range(n):
        pcm[i] = int(bg_amp * math.sin(2.0 * math.pi * 100.0 * i / sr))
    for a_ms, b_ms, amp in spans_amp:
        s = max(0, int(a_ms * sr / 1000))
        e = min(n, int(b_ms * sr / 1000))
        for i in range(s, e):
            env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 6.0 * i / sr)
            sig = int(amp * env * (0.7 * math.sin(2.0 * math.pi * 350.0 * i / sr) + 0.3 * math.sin(2.0 * math.pi * 1100.0 * i / sr)))
            pcm[i] = max(-32768, min(32767, pcm[i] + sig))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_track(
    word_specs: list[tuple[str, int, int, int, float]],
    cues_spec: list[tuple[str, int, int, str, list[int]]],
    *,
    audio_sha256: str = "",
    run_id: str = "asr-ac-test",
) -> ASREvidenceTrack:
    words = tuple(
        RawWordEvidence(
            word_id=f"{run_id}:w:{i:06d}",
            raw_seg_index=seg_i,
            text=txt,
            start_ms=s,
            end_ms=e,
            probability=prob,
            timing_origin=TIMING_ORIGIN_REAL_WORD,
        )
        for i, (txt, s, e, seg_i, prob) in enumerate(word_specs)
    )
    raw_segs = (
        RawSegmentEvidence(
            raw_seg_index=0,
            text="".join(w.text for w in words),
            start_ms=words[0].start_ms,
            end_ms=words[-1].end_ms,
            word_ids=tuple(w.word_id for w in words),
        ),
    )
    cues = [
        SubtitleCueProjection(
            cue_index=idx,
            segment_id=sid,
            start_ms=s,
            end_ms=e,
            text=txt,
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            alignment_status="exact_word_mapped",
            source_word_ids=[words[k].word_id for k in widxs],
        )
        for idx, (txt, s, e, sid, widxs) in enumerate(cues_spec, 1)
    ]
    return ASREvidenceTrack(
        asr_run_id=run_id,
        audio_sha256=audio_sha256,
        language="ja",
        detected_language="ja",
        timing_origin=TIMING_ORIGIN_REAL_WORD,
        raw_evidence=RawASREvidence(words=words, raw_segments=raw_segs),
        derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
        subtitle_projection=SubtitleProjectionEvidence(cues=cues),
    )


class TestAcousticAlignmentRefinerShadow(unittest.TestCase):
    def test_leading_and_trailing_stretch_refined_while_internal_and_collapsed_diagnose_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "orig.wav"
            # w0 leading stretch [500-3500], real speech [3000-3500]
            # w1 internal stretch 'は' [3500-5000] (diagnose_only!)
            # w2 normal [5000-5400]
            # w3 trailing stretch 'です。' [5400-8400], real speech [5400-5900]
            # w4, w5 collapsed run [9000-9020], [9020-9040] (diagnose_only!)
            _write_synth_wav(
                wav,
                [(3000, 3500, 7000), (3500, 5900, 6500), (9000, 9300, 6000)],
                total_ms=10500,
            )
            sha = compute_audio_sha256(str(wav))
            track = _make_track(
                [
                    ("僕", 500, 3500, 0, 0.85),
                    ("は", 3500, 5000, 0, 0.99),
                    ("学生", 5000, 5400, 0, 0.99),
                    ("です。", 5400, 8400, 0, 0.98),
                    ("は", 9000, 9020, 1, 0.95),
                    ("い。", 9020, 9040, 1, 0.95),
                ],
                [
                    ("僕は学生です。", 500, 8400, "seg-1", [0, 1, 2, 3]),
                    ("はい。", 9000, 9040, "seg-2", [4, 5]),
                ],
                audio_sha256=sha,
            )
            before_digest = track.raw_evidence.raw_evidence_digest
            before_w0_start = track.raw_evidence.words[0].start_ms

            overlay = refine_acoustic_alignment_shadow(track, wav)
            self.assertEqual(overlay.mode, "shadow")
            self.assertEqual(overlay.degraded_reason, "")

            by_wid = {c.word_id: c for c in overlay.candidates}
            # Leading stretch refined close to 3000ms without clipping real speech (>3080ms)
            c0 = by_wid["asr-ac-test:w:000000"]
            self.assertEqual(c0.anomaly_kind, "leading_stretch")
            self.assertEqual(c0.status, "refined_candidate")
            self.assertLessEqual(abs(c0.candidate_start_ms - 2920), 120)
            self.assertLessEqual(c0.candidate_start_ms, 3050)

            # Internal stretch strictly diagnose_only
            c1 = by_wid["asr-ac-test:w:000001"]
            self.assertEqual(c1.anomaly_kind, "internal_stretch")
            self.assertEqual(c1.status, "diagnose_only")
            self.assertEqual(c1.candidate_start_ms, 3500)
            self.assertEqual(c1.candidate_end_ms, 5000)

            # Trailing stretch refined close to 5900ms without clipping real speech (<5820ms)
            c3 = by_wid["asr-ac-test:w:000003"]
            self.assertEqual(c3.anomaly_kind, "trailing_stretch")
            self.assertEqual(c3.status, "refined_candidate")
            self.assertLessEqual(abs(c3.candidate_end_ms - 5980), 120)
            self.assertGreaterEqual(c3.candidate_end_ms, 5850)

            # Collapsed timing strictly diagnose_only
            c4 = by_wid["asr-ac-test:w:000004"]
            self.assertEqual(c4.anomaly_kind, "collapsed_word_timing")
            self.assertEqual(c4.status, "diagnose_only")

            # Layer 1 immutability even after offline shadow DP overlay projection
            _dp_res, proj_track = project_dp_with_shadow_overlay(track, overlay)
            self.assertEqual(track.raw_evidence.raw_evidence_digest, before_digest)
            self.assertEqual(proj_track.raw_evidence.raw_evidence_digest, before_digest)
            self.assertEqual(track.raw_evidence.words[0].start_ms, before_w0_start)

    def test_dual_track_conflict_and_potential_missing_speech_keep_raw_conservatively(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_wav = Path(tmp) / "orig.wav"
            mdx_wav = Path(tmp) / "mdx.wav"
            # Case A (w0 [500-3500]): orig onset ~2900ms, mdx onset ~1500ms (conflict delta ~1400ms > 350ms!) -> conflict_kept_raw
            # Case B (w2 [5000-8500]): separate speech burst [5200-6300] + silence + anchor [8000-8500] -> potential_missing_word (diagnose_only!)
            _write_synth_wav(
                orig_wav,
                [(2900, 3500, 7000), (5200, 6300, 6800), (8000, 8500, 7000)],
                total_ms=10000,
                sr=16000,
            )
            _write_synth_wav(
                mdx_wav,
                [(1500, 3500, 7000), (5200, 6300, 6800), (8000, 8500, 7000)],
                total_ms=10000,
                sr=44100,  # also verify 44.1kHz MDX track handling
            )
            sha = compute_audio_sha256(str(orig_wav))
            track = _make_track(
                [
                    ("脳", 500, 3500, 0, 0.90),
                    ("内。", 3500, 3800, 0, 0.98),
                    ("洗", 5000, 8500, 1, 0.85),
                    ("脳。", 8500, 8800, 1, 0.98),
                ],
                [
                    ("脳内。", 500, 3800, "seg-a", [0, 1]),
                    ("洗脳。", 5000, 8800, "seg-b", [2, 3]),
                ],
                audio_sha256=sha,
            )

            overlay = refine_acoustic_alignment_shadow(track, orig_wav, vocal_wav_path=mdx_wav)
            by_wid = {c.word_id: c for c in overlay.candidates}

            ca = by_wid["asr-ac-test:w:000000"]
            self.assertEqual(ca.status, "conflict_kept_raw")
            self.assertEqual(ca.candidate_start_ms, 500)
            self.assertGreater(ca.dual_track_delta_ms or 0, 350)

            cb = by_wid["asr-ac-test:w:000002"]
            self.assertEqual(cb.anomaly_kind, "potential_missing_word")
            self.assertEqual(cb.status, "diagnose_only")
            self.assertEqual(cb.candidate_start_ms, 5000)

    def test_safety_degradations_and_frozen_protection_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav = tmp_path / "orig.wav"
            other_wav = tmp_path / "other.wav"
            sub_path = tmp_path / "demo.srt"
            sub_path.write_text("1\n00:00:00,500 --> 00:00:03,800\n脳内。\n", encoding="utf-8")
            _write_synth_wav(wav, [(3000, 3500, 7000)], total_ms=5000)
            _write_synth_wav(other_wav, [(1000, 1500, 5000)], total_ms=5000)

            # 1. Estimated / unknown timestamps degrade cleanly
            est = build_from_segments(segments=[ASRDataSeg("テスト", 0, 2000)], timing_origin=TIMING_ORIGIN_ESTIMATED)
            ov_est = refine_acoustic_alignment_shadow(est, wav)
            self.assertIn("unreliable_word_timing", ov_est.degraded_reason)

            # 2. Legacy degraded cache degrades cleanly
            deg = build_from_segments(
                segments=[ASRDataSeg("テスト", 0, 2000)],
                timing_origin=TIMING_ORIGIN_UNKNOWN,
                legacy_cache_degraded=True,
            )
            ov_deg = refine_acoustic_alignment_shadow(deg, wav)
            self.assertEqual(ov_deg.degraded_reason, "legacy_cache_degraded")

            # 3. Audio hash mismatch degrades cleanly
            sha_orig = compute_audio_sha256(str(wav))
            track = _make_track(
                [("脳", 500, 3500, 0, 0.9), ("内。", 3500, 3800, 0, 0.99)],
                [("脳内。", 500, 3800, "seg-frozen", [0, 1])],
                audio_sha256=sha_orig,
            )
            ov_hash = refine_acoustic_alignment_shadow(track, other_wav)
            self.assertEqual(ov_hash.degraded_reason, "audio_hash_mismatch")

            # 4. Missing / invalid audio file degrades cleanly
            ov_missing = refine_acoustic_alignment_shadow(track, tmp_path / "nonexistent.wav")
            self.assertEqual(ov_missing.degraded_reason, "audio_file_missing")
            bad_wav = tmp_path / "corrupt.wav"
            bad_wav.write_bytes(b"not a wav file")
            ov_bad = refine_acoustic_alignment_shadow(
                track, bad_wav, config=AcousticRefinerConfig(verify_audio_hash=False)
            )
            self.assertEqual(ov_bad.degraded_reason, "invalid_original_wav")

            # 5. Frozen / manually edited row is strictly skipped_protected
            pstate = ProjectTranslationState(project_id="p-demo", project_label="demo")
            pstate.segments["seg-frozen"] = {"review_status": "frozen", "edit_origin": "user_edited"}
            ov_prot = refine_acoustic_alignment_shadow(track, wav, project_state=pstate)
            self.assertEqual(ov_prot.degraded_reason, "")
            self.assertEqual(len(ov_prot.candidates), 1)
            self.assertEqual(ov_prot.candidates[0].status, "skipped_protected")
            self.assertEqual(ov_prot.candidates[0].candidate_start_ms, 500)

            # 6. Project Layer 2 persistence round-trip with provenance binding
            saved_path = save_project_acoustic_refiner(ov_prot, str(sub_path))
            self.assertTrue(saved_path.is_file())
            loaded, _ = load_project_acoustic_refiner(str(sub_path))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.asr_run_id, "asr-ac-test")
            self.assertEqual(loaded.audio_hash, sha_orig)
            self.assertEqual(loaded.refiner_version, ACOUSTIC_REFINER_VERSION)
            self.assertEqual(loaded.mode, "shadow")
            self.assertEqual(loaded.candidates[0].word_id, "asr-ac-test:w:000000")


    def test_subword_katakana_and_small_kana_classified_as_internal_diagnose_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "orig.wav"
            _write_synth_wav(wav, [(500, 900, 6000), (2200, 2900, 6500), (3500, 4800, 6500)], total_ms=6000)
            sha = compute_audio_sha256(str(wav))
            track = _make_track(
                [
                    ("パ", 500, 800, 0, 0.9),
                    ("ンツ", 800, 2700, 0, 0.95),    # mid-segment katakana continuation -> internal_stretch
                    ("を", 2700, 2900, 0, 0.95),
                    ("も", 3000, 3200, 1, 0.9),
                    ("っと", 3200, 4500, 1, 0.95),   # mid-segment small-kana start -> internal_stretch
                    ("早く", 4500, 4800, 1, 0.95),
                ],
                [
                    ("パンツを", 500, 2900, "seg-k", [0, 1, 2]),
                    ("もっと早く", 3000, 4800, "seg-s", [3, 4, 5]),
                ],
                audio_sha256=sha,
            )
            ov = refine_acoustic_alignment_shadow(track, wav)
            by_wid = {c.word_id: c for c in ov.candidates}
            self.assertEqual(by_wid["asr-ac-test:w:000001"].anomaly_kind, "internal_stretch")
            self.assertEqual(by_wid["asr-ac-test:w:000001"].status, "diagnose_only")
            self.assertEqual(by_wid["asr-ac-test:w:000004"].anomaly_kind, "internal_stretch")
            self.assertEqual(by_wid["asr-ac-test:w:000004"].status, "diagnose_only")


if __name__ == "__main__":
    unittest.main()
