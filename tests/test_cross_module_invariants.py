"""Cross-module invariant, ASR evidence persistence, cache recovery, and compatibility tests.

Covers all Phase 0 locked constraints:
- Three-layer ASREvidenceTrack (immutable raw_evidence, derived_verification, subtitle_projection)
  with word_id / asr_run_id / audio_sha256 / config_hash / source_word_ids lineage
- Full ASR cache evidence recovery + legacy ASRCache graceful degradation (unknown_timestamp)
- Strict timing_origin guard rejecting estimated_timestamp / unknown_timestamp as acoustic evidence
- Multi-language historical translation preservation with independent basis_status
- Three distinct media/audio hashes (fast v1, fast v2, full SHA-256, audio SHA-256) + legacy project compatibility
- Triple optimistic-concurrency guard (row_content_hash + row_version + state_revision + frozen protection)
- TranscriptThread -> SubtitleThread end-to-end evidence sidecar persistence and segment_id binding
- Gap insertion -> selective BatchContextSnapshot invalidation + state_revision conflict lock
"""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as _qt_app  # noqa: F401
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_MISMATCH,
    BASIS_STATUS_SOURCE_CHANGED,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_UNKNOWN,
    compute_basis_text_hash,
    compute_row_content_hash,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    ASRVerificationEvidence,
    EVIDENCE_SCHEMA_VERSION,
    UnreliableWordTimingError,
    build_from_faster_whisper,
    load_project_evidence,
    project_evidence_path,
)
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.entities import (
    SubtitleConfig,
    SubtitleTask,
    TranscribeConfig,
    TranscribeModelEnum,
    TranscribeTask,
    TranslatorServiceEnum,
)
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.rate_limit import RateLimitRegistry
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_chunker import ChunkingConfig
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    build_media_identity,
    compute_audio_sha256,
    compute_fast_media_fingerprint,
    compute_fast_media_fingerprint_v2,
    compute_full_media_sha256,
    compute_project_identity,
)
from app.core.utils.faster_whisper_runtime import ProgramInfo
from app.thread.subtitle_thread import SubtitleThread
from app.thread.transcript_thread import TranscriptThread


def _llm_resp(items):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps({"items": items}, ensure_ascii=False)),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _sample_whisper_metadata():
    return {
        "language": "ja",
        "segments": [
            {
                "id": 0,
                "start": 1.0,
                "end": 3.0,
                "text": "実際の台詞です。",
                "no_speech_prob": 0.02,
                "avg_logprob": -0.15,
                "compression_ratio": 1.1,
                "words": [
                    {"word": "実際", "start": 1.0, "end": 1.6, "probability": 0.96},
                    {"word": "の", "start": 1.6, "end": 1.8, "probability": 0.99},
                    {"word": "台詞", "start": 1.8, "end": 2.4, "probability": 0.94},
                    {"word": "です。", "start": 2.4, "end": 3.0, "probability": 0.98},
                ],
            },
            {
                "id": 1,
                "start": 10.0,
                "end": 18.0,
                "text": "ご視聴ありがとうございました。",
                "no_speech_prob": 0.85,
                "avg_logprob": -1.4,
                "compression_ratio": 1.4,
                "words": [
                    {"word": "ご視聴", "start": 10.0, "end": 14.0, "probability": 0.12},
                    {"word": "ありがとうございました。", "start": 14.0, "end": 18.0, "probability": 0.15},
                ],
            },
        ],
    }


class ASREvidenceAndCacheRecoveryTests(unittest.TestCase):
    def _make_engine(self, root: Path, audio: Path, cache_dir: Path, *, use_cache: bool = True):
        exe = root / "faster-whisper-xxl.exe"
        exe.touch()
        model_bin = root / "faster-whisper-large-v3" / "model.bin"
        model_bin.parent.mkdir(parents=True, exist_ok=True)
        model_bin.touch()
        info = ProgramInfo(
            str(exe),
            "r245.4",
            "--batched --vad_method --word_timestamps --condition_on_previous_text "
            "--output_format [{json,srt} ...]",
            "test-engine-fp",
        )
        with (
            patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=info),
            patch("app.core.bk_asr.base.CACHE_PATH", str(cache_dir)),
        ):
            engine = FasterWhisperASR(
                str(audio),
                str(exe),
                "large-v3",
                str(root),
                language="ja",
                device="cuda",
                batch_size=4,
                use_cache=use_cache,
                audit_dir=root / "audit",
            )
        return engine

    def _fake_xxl_process(self, metadata_dict: dict, srt_text: str):
        def _start(cmd, **kwargs):
            wav = Path(cmd[cmd.index("-l") - 1])
            wav.with_suffix(".srt").write_text(srt_text, encoding="utf-8-sig")
            wav.with_suffix(".json").write_text(
                json.dumps(metadata_dict, ensure_ascii=False), encoding="utf-8"
            )
            proc = Mock()
            proc.stdout = io.BytesIO(b"100%\n")
            proc.wait.return_value = proc.poll.return_value = 0
            return proc

        return _start

    def test_three_layer_evidence_immutability_word_lineage_and_real_sqlite_cache_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            audio = root / "clip.wav"
            audio.write_bytes(b"RIFF-fake-wav-content-for-hash-verification-001")

            metadata = _sample_whisper_metadata()
            raw_srt = ASRData(
                [
                    ASRDataSeg("実際の台詞です。", 1000, 3000),
                    ASRDataSeg("ご視聴ありがとうございました。", 10000, 18000),
                ]
            ).to_srt()

            engine = self._make_engine(root, audio, cache_dir, use_cache=True)
            engine2 = None
            try:
                # First run: real SQLite cache miss -> builds & persists full 3-layer ASREvidenceTrack
                with (
                    patch.object(engine, "_verify_phrases_many", return_value={(10000, 18000): []}),
                    patch(
                        "app.core.bk_asr.faster_whisper.subprocess.Popen",
                        side_effect=self._fake_xxl_process(metadata, raw_srt),
                    ) as popen_mock,
                ):
                    data1 = engine.run()

                self.assertEqual(popen_mock.call_count, 1)
                self.assertEqual([s.text for s in data1.segments], ["実際の台詞です。"])
                track1 = data1.evidence_track
                self.assertIsNotNone(track1)
                self.assertEqual(track1.evidence_schema_version, EVIDENCE_SCHEMA_VERSION)
                self.assertTrue(track1.asr_run_id.startswith("asr-"))
                self.assertEqual(track1.audio_sha256, compute_audio_sha256(str(audio)))
                self.assertEqual(track1.config_hash, engine._config_hash())
                self.assertEqual(track1.timing_origin, TIMING_ORIGIN_REAL_WORD)
                self.assertTrue(track1.is_reliable_word_timing())
                self.assertTrue(data1.has_reliable_word_timestamps())
                self.assertFalse(track1.recovered_from_cache)

                # Layer 1 (raw_evidence): immutable, preserves ALL 6 raw words including filtered hallucination
                self.assertEqual(len(track1.raw_evidence.words), 6)
                self.assertTrue(track1.raw_evidence.verify_integrity())
                orig_digest = track1.raw_evidence.raw_evidence_digest

                # Layer 2 (derived_verification): effective_word_ids only holds the 4 surviving dialogue words
                self.assertEqual(len(track1.derived_verification.effective_word_ids), 4)
                self.assertTrue(track1.derived_verification.decisions)

                # Layer 3 (subtitle_projection): cue maps back to exact 4 Layer 1 word_ids
                self.assertEqual(len(track1.subtitle_projection.cues), 1)
                cue_proj = track1.subtitle_projection.cues[0]
                self.assertEqual(cue_proj.alignment_status, "exact_word_mapped")
                self.assertEqual(len(cue_proj.source_word_ids), 4)
                self.assertEqual(data1.segments[0].source_word_ids, cue_proj.source_word_ids)
                self.assertEqual(data1.segments[0].timing_origin, TIMING_ORIGIN_REAL_WORD)

                # optimize_timing updates ONLY Layer 3 projection; Layer 1 raw_evidence stays immutable
                data1.segments[0].end_time = 3200
                track1.sync_projection_timings(data1.segments, adjusted_by="optimize_timing")
                self.assertEqual(track1.subtitle_projection.cues[0].end_ms, 3200)
                self.assertEqual(track1.subtitle_projection.timing_adjusted_by, "optimize_timing")
                self.assertEqual(track1.raw_evidence.raw_segments[0].end_ms, 3000)
                self.assertEqual(track1.raw_evidence.raw_evidence_digest, orig_digest)
                self.assertTrue(track1.raw_evidence.verify_integrity())

                # Second run on a fresh engine instance: hits real SQLite cache and recovers FULL evidence!
                engine2 = self._make_engine(root, audio, cache_dir, use_cache=True)
                # Remove audit sidecar to prove recovery comes directly from SQLite ASREvidenceCache!
                sidecar = engine2._evidence_cache_path(engine2._get_key())
                if sidecar.exists():
                    sidecar.unlink()
                with patch("app.core.bk_asr.faster_whisper.subprocess.Popen") as popen2:
                    data2 = engine2.run()
                popen2.assert_not_called()
                track2 = data2.evidence_track
                self.assertIsNotNone(track2)
                self.assertTrue(track2.recovered_from_cache)
                self.assertFalse(track2.legacy_cache_degraded)
                self.assertEqual(track2.asr_run_id, track1.asr_run_id)
                self.assertEqual(track2.raw_evidence.raw_evidence_digest, orig_digest)
                self.assertEqual(
                    [w.word_id for w in track2.raw_evidence.words],
                    [w.word_id for w in track1.raw_evidence.words],
                )
                self.assertEqual(data2.segments[0].source_word_ids, cue_proj.source_word_ids)
                self.assertTrue(track2.is_reliable_word_timing())
                self.assertTrue(engine2.last_run["cache_hit"])
                self.assertEqual(engine2.last_run["evidence"]["asr_run_id"], track1.asr_run_id)
            finally:
                engine.cache_manager.db_manager.close()
                if engine2 is not None:
                    engine2.cache_manager.db_manager.close()

    def test_legacy_asr_cache_without_evidence_degrades_gracefully_without_fake_word_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            audio = root / "legacy.wav"
            audio.write_bytes(b"RIFF-legacy-wav-audio-payload")

            engine = self._make_engine(root, audio, cache_dir, use_cache=True)
            try:
                legacy_srt = ASRData([ASRDataSeg("古いキャッシュの台詞", 500, 2200)]).to_srt()
                # Seed ONLY legacy ASRCache table (no ASREvidenceCache row, no sidecar)
                engine.cache_manager.set_asr_result(engine._get_key(), "FasterWhisperASR", legacy_srt)

                with patch("app.core.bk_asr.faster_whisper.subprocess.Popen") as popen_mock:
                    data = engine.run()

                popen_mock.assert_not_called()
                self.assertEqual([s.text for s in data.segments], ["古いキャッシュの台詞"])
                self.assertIsNotNone(data.evidence_track)
                self.assertTrue(data.evidence_track.recovered_from_cache)
                self.assertTrue(data.evidence_track.legacy_cache_degraded)
                self.assertEqual(data.timing_origin, TIMING_ORIGIN_UNKNOWN)
                self.assertFalse(data.has_reliable_word_timestamps())
                self.assertFalse(data.evidence_track.is_reliable_word_timing())
                with self.assertRaises(UnreliableWordTimingError):
                    data.evidence_track.require_reliable_word_timing("coverage_gap_detector")
            finally:
                engine.cache_manager.db_manager.close()

    def test_estimated_word_timestamps_are_explicitly_marked_and_forbidden_as_acoustic_evidence(self):
        data = ASRData([ASRDataSeg("これはテストです", 1000, 3000)])
        self.assertFalse(data.has_reliable_word_timestamps())
        data.split_to_word_segments()
        # Production splitter still sees word-sized segments, but timing_origin strictly marks them estimated!
        self.assertTrue(data.is_word_timestamp())
        self.assertEqual(data.timing_origin, TIMING_ORIGIN_ESTIMATED)
        self.assertTrue(all(seg.timing_origin == TIMING_ORIGIN_ESTIMATED for seg in data.segments))
        self.assertFalse(data.has_reliable_word_timestamps())

        fake_track = ASREvidenceTrack(
            asr_run_id="asr-fake",
            timing_origin=TIMING_ORIGIN_ESTIMATED,
        )
        self.assertFalse(fake_track.is_reliable_word_timing())
        with self.assertRaises(UnreliableWordTimingError):
            fake_track.require_reliable_word_timing("alignment_anomaly_detector")

        # Verify shadow-mode alignment_anomaly schema round-trip on Layer 2
        ev = ASRVerificationEvidence(
            evidence_id="ev-align-1",
            asr_run_id="asr-1",
            start_ms=1000,
            end_ms=2500,
            suspect_type="alignment_anomaly",
            error_category="alignment_anomaly",
            decision="shadow_logged",
            reason_codes=["stretched_leading_word"],
            mode="shadow",
        )
        roundtrip = ASRVerificationEvidence.from_dict(ev.to_dict())
        self.assertEqual(roundtrip.suspect_type, "alignment_anomaly")
        self.assertEqual(roundtrip.error_category, "alignment_anomaly")
        self.assertEqual(roundtrip.mode, "shadow")

    def test_tampered_cached_evidence_is_rejected_and_degraded_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            audio = root / "tamper.wav"
            audio.write_bytes(b"RIFF-tamper-test-audio-bytes")
            engine = self._make_engine(root, audio, cache_dir, use_cache=True)
            try:
                srt = ASRData([ASRDataSeg("実際の台詞です。", 1000, 3000)]).to_srt()
                metadata = _sample_whisper_metadata()
                track = build_from_faster_whisper(
                    metadata_segments=metadata["segments"],
                    kept_segments=[ASRDataSeg("実際の台詞です。", 1000, 3000)],
                    raw_srt=srt,
                    filter_status="checked",
                    audio_sha256=engine.audio_sha256,
                    audio_crc32=engine.crc32_hex,
                    config_hash=engine._config_hash(),
                    cache_key=engine._get_key(),
                    model_name="large-v3",
                    language="ja",
                )
                tampered_dict = track.to_dict()
                # Tamper Layer 1 raw word timing without updating raw_evidence_digest
                tampered_dict["raw_evidence"]["words"][0]["start_ms"] = 999
                engine.cache_manager.set_asr_result(engine._get_key(), "FasterWhisperASR", srt)
                engine.cache_manager.set_asr_evidence(
                    engine._get_key(),
                    "FasterWhisperASR",
                    tampered_dict,
                    audio_sha256=engine.audio_sha256,
                    config_hash=engine._config_hash(),
                )
                with patch("app.core.bk_asr.faster_whisper.subprocess.Popen") as popen_mock:
                    data = engine.run()
                popen_mock.assert_not_called()
                self.assertEqual([s.text for s in data.segments], ["実際の台詞です。"])
                # Tampered evidence MUST be rejected and safely degraded to unknown_timestamp
                self.assertTrue(data.evidence_track.legacy_cache_degraded)
                self.assertEqual(data.timing_origin, TIMING_ORIGIN_UNKNOWN)
                self.assertFalse(data.has_reliable_word_timestamps())
            finally:
                engine.cache_manager.db_manager.close()

    def test_cloud_backends_extract_real_word_evidence_when_present(self):
        from app.core.bk_asr.bcut import BcutASR
        from app.core.bk_asr.jianying import JianYingASR

        with patch("app.core.bk_asr.base.CacheManager"):
            bcut = BcutASR(b"fake-audio-bytes", use_cache=False, need_word_time_stamp=False)
            bcut_resp = {
                "utterances": [
                    {
                        "transcript": "你好世界",
                        "start_time": 100,
                        "end_time": 900,
                        "words": [
                            {"label": "你好", "start_time": 100, "end_time": 500},
                            {"label": "世界", "start_time": 500, "end_time": 900},
                        ],
                    }
                ]
            }
            segs = bcut._make_segments(bcut_resp)
            track = bcut._build_evidence_track(bcut_resp, segs)
            self.assertEqual(track.timing_origin, TIMING_ORIGIN_REAL_WORD)
            self.assertTrue(track.is_reliable_word_timing())
            self.assertEqual(len(track.subtitle_projection.cues[0].source_word_ids), 2)

            jy = JianYingASR(b"fake-audio-bytes", use_cache=False, need_word_time_stamp=False)
            jy_resp = {
                "data": {
                    "utterances": [
                        {
                            "text": "こんにちは",
                            "start_time": 200,
                            "end_time": 1000,
                            "words": [
                                {"text": "こん", "start_time": 200, "end_time": 600},
                                {"text": "にちは", "start_time": 600, "end_time": 1000},
                            ],
                        }
                    ]
                }
            }
            jy_segs = jy._make_segments(jy_resp)
            jy_track = jy._build_evidence_track(jy_resp, jy_segs)
            self.assertEqual(jy_track.timing_origin, TIMING_ORIGIN_REAL_WORD)
            self.assertTrue(jy_track.is_reliable_word_timing())
            self.assertEqual(len(jy_track.subtitle_projection.cues[0].source_word_ids), 2)


class CrossModuleStateBasisFingerprintAndPipelineTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()

    def test_multilanguage_source_edit_preserves_historical_frozen_and_draft_with_basis_status(self):
        state = ProjectTranslationState(project_id="proj-multilang")
        seg = ASRDataSeg(
            "おはよう。",
            0,
            1500,
            "早上好。",
            segment_id="seg-ml-1",
            translation_language="简体中文",
            review_status="frozen",
            edit_origin="user_edited",
            translation_basis="source",
            basis_text="おはよう。",
            basis_text_hash=compute_basis_text_hash("おはよう。"),
        )
        state.sync_from_segments([seg], action="manual_save")
        self.assertEqual(seg.basis_status, BASIS_STATUS_ALIGNED)
        self.assertEqual(seg.row_version, 1)

        # Switch to English -> translate & freeze English
        state.prepare_language([seg], "English")
        self.assertEqual(seg.translated_text, "")
        seg.translated_text = "Good morning (frozen EN)."
        seg.review_status = "frozen"
        seg.edit_origin = "user_edited"
        seg.basis_text = "おはよう。"
        seg.basis_text_hash = compute_basis_text_hash("おはよう。")
        state.sync_from_segments([seg], action="manual_save")

        # Switch to French -> machine draft (non-frozen)
        state.prepare_language([seg], "法语")
        seg.translated_text = "Bonjour (draft FR)."
        seg.review_status = "pending"
        seg.edit_origin = "llm"
        seg.basis_text = "おはよう。"
        seg.basis_text_hash = compute_basis_text_hash("おはよう。")
        state.sync_from_segments([seg], action="translate")

        # Switch back to Chinese and edit source text!
        state.prepare_language([seg], "简体中文")
        self.assertEqual(seg.translated_text, "早上好。")
        seg.text = "おはようございます。"
        seg.translated_text = "早上好（敬语）。"
        seg.basis_text = "おはようございます。"
        seg.basis_text_hash = compute_basis_text_hash("おはようございます。")
        state.sync_from_segments([seg], action="manual_save")

        # Switch to English: historical frozen translation MUST be preserved (NOT wiped!) with basis_status=source_changed
        state.prepare_language([seg], "English")
        self.assertEqual(seg.translated_text, "Good morning (frozen EN).")
        self.assertEqual(seg.review_status, "frozen")
        self.assertEqual(seg.basis_status, BASIS_STATUS_SOURCE_CHANGED)
        self.assertIn("原文已变更", seg.translation_note)

        # Running OpenAITranslator on English MUST NOT overwrite frozen historical translation!
        with (
            patch.object(OpenAITranslator, "_init_client"),
            patch("app.core.subtitle_processor.translate.CacheManager"),
        ):
            translator = OpenAITranslator(
                thread_num=1,
                batch_num=4,
                target_language="English",
                model="test-model",
                use_cache=False,
                base_url="https://api.example/v1",
                api_key="sk-test",
            )
        translator.client = Mock()
        self.addCleanup(translator.stop)
        out = translator.translate_subtitle(ASRData([seg]))
        translator.client.chat.completions.create.assert_not_called()
        self.assertEqual(out.segments[0].translated_text, "Good morning (frozen EN).")
        self.assertEqual(out.segments[0].review_status, "frozen")
        self.assertEqual(out.segments[0].basis_status, BASIS_STATUS_SOURCE_CHANGED)

        # Switch to French (non-frozen draft): historical draft ALSO preserved (not silently cleared) with source_changed!
        state.prepare_language([seg], "法语")
        self.assertEqual(seg.translated_text, "Bonjour (draft FR).")
        self.assertEqual(seg.review_status, "pending")
        self.assertEqual(seg.basis_status, BASIS_STATUS_SOURCE_CHANGED)
        self.assertIn("原文已变更", seg.translation_note)

    def test_media_hashes_separation_and_legacy_project_identity_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            sub = root / "work" / "subtitle" / "movie.raw.srt"
            sub.parent.mkdir(parents=True, exist_ok=True)
            sub.write_text("", encoding="utf-8")

            # Construct two 512KiB media files identical at head/mid/tail 64KiB, differing ONLY at 25% offset!
            chunk = b"A" * (64 * 1024)
            base_bytes = bytearray(chunk * 8)  # 512 KiB
            alt_bytes = bytearray(base_bytes)
            alt_bytes[128 * 1024 + 100 : 128 * 1024 + 132] = b"DIFFERENT-AT-QUARTER-OFFSET-DATA"

            video_a = root / "dir_a" / "movie.mp4"
            video_b = root / "dir_b" / "movie.mp4"
            video_a.parent.mkdir(parents=True, exist_ok=True)
            video_b.parent.mkdir(parents=True, exist_ok=True)
            video_a.write_bytes(base_bytes)
            video_b.write_bytes(alt_bytes)
            wav_audio = root / "audio.wav"
            wav_audio.write_bytes(b"WAV-RECOGNIZED-AUDIO-BYTES")

            id_a = build_media_identity(str(video_a), include_full_sha256=True, audio_path=str(wav_audio))
            id_b = build_media_identity(str(video_b), include_full_sha256=True, audio_path=str(wav_audio))

            # Legacy fast v1 collides on 25%-only diff (preserved intentionally for legacy project_id compat),
            # whereas fast v2 and full media SHA-256 cleanly separate them, and audio_sha256 is distinct!
            self.assertEqual(id_a.fast_media_fingerprint, id_b.fast_media_fingerprint)
            self.assertNotEqual(id_a.fast_media_fingerprint_v2, id_b.fast_media_fingerprint_v2)
            self.assertNotEqual(id_a.full_media_sha256, id_b.full_media_sha256)
            self.assertNotEqual(id_a.full_media_sha256, id_a.audio_sha256)
            self.assertTrue(id_a.fast_media_fingerprint_v2.startswith("fpv2:"))

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir):
                pid_a, label_a, fp_v1 = compute_project_identity(str(sub), str(video_a))
                # Write a strictly LEGACY v1 state file (no fast_media_fingerprint_v2, no basis_status, no row_version)
                legacy_path = root / "work" / f"translation_state.{pid_a}.json"
                legacy_payload = {
                    "schema_version": 1,
                    "state_revision": 2,
                    "project_id": pid_a,
                    "project_label": label_a,
                    "media_fingerprint": fp_v1,
                    "subtitle_path": str(sub),
                    "segments": {
                        "seg-legacy-1": {
                            "segment_id": "seg-legacy-1",
                            "start_ms": 0,
                            "end_ms": 1500,
                            "original_asr_text": "おはよう",
                            "current_source_text": "おはよう",
                            "translated_text": "早安（旧项目定稿）",
                            "translation_language": "简体中文",
                            "translation_basis": "source",
                            "basis_text": "おはよう",
                            "basis_text_hash": compute_basis_text_hash("おはよう"),
                            "edit_origin": "user_edited",
                            "review_status": "frozen",
                        }
                    },
                }
                legacy_path.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")

                # Loading legacy project with original video_a MUST succeed and backfill fast v2!
                loaded, loaded_path = ProjectTranslationState.load(str(sub), str(video_a))
                self.assertEqual(loaded_path, legacy_path)
                self.assertEqual(loaded.project_id, pid_a)
                self.assertEqual(loaded.fast_media_fingerprint_v2, id_a.fast_media_fingerprint_v2)

                segs = [ASRDataSeg("おはよう", 0, 1500)]
                loaded.restore_into_segments(segs, expected_media_fingerprint=fp_v1)
                self.assertEqual(segs[0].review_status, "frozen")
                self.assertEqual(segs[0].translated_text, "早安（旧项目定稿）")
                self.assertEqual(segs[0].basis_status, BASIS_STATUS_ALIGNED)

                # Save backfills fast_media_fingerprint_v2; thereafter video_b (25% tampered) is REJECTED!
                loaded.save(loaded_path)
                with self.assertRaises(StateConflictError):
                    ProjectTranslationState.load(str(sub), str(video_b))

    def test_async_row_update_triple_guard_protects_frozen_and_concurrent_edits(self):
        state = ProjectTranslationState(project_id="proj-l3-guard", state_revision=5)
        seg_pending = ASRDataSeg(
            "漫画を前回買いました。",
            0,
            2000,
            "我上次买了漫画。",
            segment_id="seg-p1",
            translation_language="简体中文",
            review_status="pending",
            edit_origin="llm",
        )
        seg_frozen = ASRDataSeg(
            "ありがとう。",
            2100,
            3500,
            "谢谢（定稿）。",
            segment_id="seg-f1",
            translation_language="简体中文",
            review_status="frozen",
            edit_origin="user_edited",
        )
        state.sync_from_segments([seg_pending, seg_frozen], action="translate")

        rec_p = state.segments["seg-p1"]
        ok, reason = state.can_apply_async_row_update(
            segment_id="seg-p1",
            expected_row_content_hash=rec_p["row_content_hash"],
            expected_row_version=rec_p["row_version"],
            expected_state_revision=5,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        # 1. State revision mismatch rejected
        ok, reason = state.can_apply_async_row_update(
            segment_id="seg-p1",
            expected_row_content_hash=rec_p["row_content_hash"],
            expected_row_version=rec_p["row_version"],
            expected_state_revision=4,
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "state_revision_mismatch")

        # 2. Row content hash mismatch rejected
        ok, reason = state.can_apply_async_row_update(
            segment_id="seg-p1",
            expected_row_content_hash="tampered-hash",
            expected_row_version=rec_p["row_version"],
            expected_state_revision=5,
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "row_content_hash_mismatch")

        # 3. Row version mismatch rejected after an edit
        seg_pending.translated_text = "我买了全套漫画。"
        state.sync_from_segments([seg_pending], action="manual_save")
        ok, reason = state.can_apply_async_row_update(
            segment_id="seg-p1",
            expected_row_content_hash=rec_p["row_content_hash"],
            expected_row_version=1,
            expected_state_revision=5,
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "row_version_mismatch")

        # 4. Frozen / user_edited row is unconditionally rejected
        rec_f = state.segments["seg-f1"]
        ok, reason = state.can_apply_async_row_update(
            segment_id="seg-f1",
            expected_row_content_hash=rec_f["row_content_hash"],
            expected_row_version=rec_f["row_version"],
            expected_state_revision=5,
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "segment_frozen")

    def test_transcript_to_subtitle_thread_persists_evidence_and_binds_segment_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "cache"
            video = root / "videos" / "demo.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"demo-video-bytes" * 64)
            raw_srt_out = root / "work" / "demo" / "subtitle" / "demo.raw.srt"
            final_srt_out = root / "videos" / "demo.srt"

            metadata = _sample_whisper_metadata()
            kept_seg = ASRDataSeg("実際の台詞です。", 1000, 3000)
            removed_seg = ASRDataSeg("ご視聴ありがとうございました。" * 2, 100, 900)
            projected_segments = [removed_seg, kept_seg]
            track = build_from_faster_whisper(
                metadata_segments=metadata["segments"],
                kept_segments=projected_segments,
                raw_srt=ASRData(projected_segments).to_srt(),
                filter_status="checked",
                audio_sha256="a" * 64,
                audio_crc32="12345678",
                config_hash="b" * 64,
                cache_key="12345678-cfg",
                model_name="large-v3",
                language="ja",
            )
            track.apply_to_segments(projected_segments)
            fake_asr_data = ASRData(projected_segments, evidence_track=track, timing_origin=track.timing_origin)

            t_task = TranscribeTask(
                file_path=str(video),
                output_path=str(raw_srt_out),
                need_next_task=True,
                transcribe_config=TranscribeConfig(
                    transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
                    transcribe_language="ja",
                ),
            )

            with (
                patch("app.config.CACHE_PATH", cache_dir),
                patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir),
                patch("app.core.subtitle_processor.translation_state.APPDATA_PATH", root),
                patch("app.core.bk_asr.asr_evidence.CACHE_PATH", cache_dir),
                patch("app.core.subtitle_media.MEDIA_LINKS_PATH", root / "media.ini"),
                patch("app.thread.transcript_thread.DatabaseManager"),
                patch("app.thread.transcript_thread.ServiceUsageManager"),
                patch("app.thread.transcript_thread.video2audio", return_value=True),
                patch("app.thread.transcript_thread.transcribe", return_value=fake_asr_data),
            ):
                t_worker = TranscriptThread(t_task)
                t_errors = []
                t_worker.error.connect(t_errors.append)
                t_worker.run()
                self.assertFalse(t_errors, t_errors)

                ev_path, _pid, _lbl, _fp = project_evidence_path(str(raw_srt_out), str(video))
                self.assertTrue(ev_path.is_file())
                # Stored inside work/demo/, NOT inside user videos/ folder!
                self.assertEqual(ev_path.parent.resolve(), (root / "work" / "demo").resolve())
                loaded_ev, _ = load_project_evidence(str(raw_srt_out), str(video))
                self.assertIsNotNone(loaded_ev)
                self.assertEqual(loaded_ev.asr_run_id, track.asr_run_id)
                self.assertEqual(loaded_ev.subtitle_projection.cues[0].segment_id, "")

                # Now run SubtitleThread -> translates, assigns stable segment_id, binds Layer 3 & state audio_sha256
                s_task = SubtitleTask(
                    subtitle_path=str(raw_srt_out),
                    video_path=str(video),
                    output_path=str(final_srt_out),
                    need_next_task=False,
                    subtitle_config=SubtitleConfig(
                        need_split=False,
                        need_optimize=False,
                        need_translate=True,
                        translator_service=TranslatorServiceEnum.OPENAI,
                        base_url="http://mock.invalid/v1",
                        api_key="test-key",
                        llm_model="mock-model",
                        target_language="简体中文",
                        subtitle_layout="原文在上",
                        use_cache=False,
                    ),
                )
                with (
                    patch(
                        "app.thread.subtitle_thread.cfg",
                        SimpleNamespace(hallucination_enabled=SimpleNamespace(value=True)),
                    ),
                    patch("app.thread.subtitle_thread.DatabaseManager"),
                    patch("app.thread.subtitle_thread.ServiceUsageManager"),
                    patch.object(OpenAITranslator, "_init_client"),
                    patch("app.core.subtitle_processor.translate.CacheManager"),
                    patch.object(
                        OpenAITranslator,
                        "_call_api",
                        return_value=_llm_resp(
                            [{"id": "seg_0001", "corrected_text": None, "translation": "这是真实台词。"}]
                        ),
                    ),
                ):
                    s_worker = SubtitleThread(s_task)
                    s_errors = []
                    s_worker.error.connect(s_errors.append)
                    s_worker.run()
                    self.assertFalse(s_errors, s_errors)

                # Verify Layer 3 cue bound to stable segment_id while Layer 1 raw_evidence stayed immutable!
                bound_ev, _ = load_project_evidence(str(raw_srt_out), str(video))
                self.assertTrue(bound_ev.raw_evidence.verify_integrity())
                self.assertEqual(bound_ev.raw_evidence.raw_evidence_digest, track.raw_evidence.raw_evidence_digest)
                removed_cue, kept_cue = bound_ev.subtitle_projection.cues
                self.assertEqual(removed_cue.segment_id, "")
                bound_sid = kept_cue.segment_id
                self.assertTrue(bound_sid.startswith("seg-"))

                proj_state, _ = ProjectTranslationState.load(str(raw_srt_out), str(video))
                self.assertEqual(proj_state.audio_sha256, "a" * 64)
                self.assertEqual(len(proj_state.segments), 1)
                self.assertIn(bound_sid, proj_state.segments)
                self.assertEqual(proj_state.segments[bound_sid]["basis_status"], BASIS_STATUS_ALIGNED)

    def test_gap_insertion_selectively_invalidates_affected_batch_cache_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            with (
                patch.object(OpenAITranslator, "_init_client"),
                patch("app.core.subtitle_processor.translate.CACHE_PATH", str(cache_dir)),
            ):
                t = OpenAITranslator(
                    thread_num=1,
                    batch_num=3,
                    target_language="简体中文",
                    model="test-model",
                    use_cache=True,
                    base_url="https://api.example/v1",
                    api_key="sk-test",
                    chunking_config=ChunkingConfig(
                        min_items=2,
                        max_items=3,
                        scene_gap_sec=2.0,
                        neighbor_cutoff_gap_sec=3.0,
                        context_before_lines=1,
                        context_after_lines=1,
                    ),
                )
            t.client = Mock()
            try:
                def fake_create(**kwargs):
                    payload = json.loads(kwargs["messages"][-1]["content"])
                    return _llm_resp(
                        [
                            {"id": item["id"], "corrected_text": None, "translation": f"译:{item['src']}"}
                            for item in payload["targets"]
                        ]
                    )

                t.client.chat.completions.create.side_effect = fake_create

                # Initial two scenes separated by 5s gap
                base = [
                    ASRDataSeg("场景一A", 0, 1000),
                    ASRDataSeg("场景一B", 1100, 2000),
                    ASRDataSeg("场景二C", 7000, 8000),
                    ASRDataSeg("场景二D", 8100, 9000),
                ]
                t.translate_subtitle(ASRData(base))
                self.assertEqual(t.client.chat.completions.create.call_count, 2)

                # Insert a rescued gap cue inside Scene 1 -> Scene 1 invalidates (1 API call), Scene 2 stays 100% cached!
                t.client.chat.completions.create.reset_mock()
                with_gap = [
                    ASRDataSeg("场景一A", 0, 1000),
                    ASRDataSeg("补漏台詞", 1020, 1080, source_gap_id="gap-001"),
                    ASRDataSeg("场景一B", 1100, 2000),
                    ASRDataSeg("场景二C", 7000, 8000),
                    ASRDataSeg("场景二D", 8100, 9000),
                ]
                out = t.translate_subtitle(ASRData(with_gap))
                self.assertEqual(t.client.chat.completions.create.call_count, 1)
                sent = json.loads(t.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
                self.assertEqual([x["src"] for x in sent["targets"]], ["场景一A", "补漏台詞", "场景一B"])
                self.assertEqual(
                    [s.translated_text for s in out.segments],
                    ["译:场景一A", "译:补漏台詞", "译:场景一B", "译:场景二C", "译:场景二D"],
                )
            finally:
                t.stop()
                t.cache_manager.db_manager.close()


if __name__ == "__main__":
    unittest.main()
