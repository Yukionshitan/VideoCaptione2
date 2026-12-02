"""Regression tests for lightweight / on-demand audit fixes."""

from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PyQt5.QtGui import QShowEvent
from qfluentwidgets.common.config import QConfig

import qt_test_support  # noqa: F401
from app.application.project_service import ProjectService
from app.common.config import cfg
from app.components.FasterWhisperSettingWidget import FasterWhisperSettingWidget
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_evidence import (
    build_from_segments,
    project_evidence_path,
)
from app.core.bk_asr.base import BaseASR
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.whisper_api import WhisperAPI
from app.core.entities import (
    SubtitleConfig,
    SubtitleTask,
    TranscribeConfig,
    TranslatorServiceEnum,
    VadMethodEnum,
)
from app.core.storage.cache_manager import CacheManager
from app.core.storage.constants import TranslatorType
from app.core.storage.models import ASREvidenceCache, LLMCache, TranslationCache
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.pipeline_runner import (
    PipelineCallbacks,
    PipelineDeps,
    SubtitlePipelineRunner,
)
from app.core.subtitle_processor.translate import (
    BingTranslator,
    DeepLXTranslator,
    GoogleTranslator,
    OpenAITranslator,
)
from app.core.subtitle_processor.translation_state import (
    LEGACY_UNTAGGED_VARIANT_KEY,
    ProjectTranslationState,
    project_file_lock,
)
from app.core.task_factory import TaskFactory
from app.core.utils.cancellation import (
    CancellationToken,
    cancellation_scope,
    register_task_process,
    terminate_tracked_processes,
)
from app.core.utils.faster_whisper_runtime import ProgramInfo
from app.thread.file_download_thread import (
    FileDownloadThread,
    _build_aria2c_command,
    _verify_file_digest,
)
from app.thread.video_info_thread import VideoInfoThread
from app.view.main_window import MainWindow


class TestQuickFixesCon(unittest.TestCase):
    """CON-03 / CON-09 / CON-10 / CON-11 / CON-13 / TST-14."""

    def test_con03_aria2c_command_and_sha_verification(self):
        cmd = _build_aria2c_command("https://example.invalid/model.bin", "/tmp/cache", "model.bin")
        self.assertNotIn("--check-certificate=false", cmd)
        self.assertEqual(cmd[-1], "https://example.invalid/model.bin")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"whisper-model-bytes"
            good_sha1 = hashlib.sha1(payload).hexdigest()
            good_sha256 = hashlib.sha256(payload).hexdigest()
            sample = root / "sample.bin"
            sample.write_bytes(payload)

            self.assertTrue(_verify_file_digest(sample, ""))
            self.assertTrue(_verify_file_digest(sample, good_sha1))
            self.assertTrue(_verify_file_digest(sample, good_sha256))
            self.assertFalse(_verify_file_digest(sample, "0" * 40))

            cache_dir = root / "cache"
            target = root / "models" / "ggml-tiny.bin"
            dl_dir = cache_dir / "aria2c_download_cache"
            dl_dir.mkdir(parents=True, exist_ok=True)
            temp_file = dl_dir / target.name

            class _FakeProc:
                returncode = 0
                pid = None

                def __init__(self):
                    self.stdout = SimpleNamespace(readline=lambda: "")
                    self.stderr = SimpleNamespace(read=lambda: "")

                def poll(self):
                    return 0

            def _fake_popen(*args, **kwargs):
                temp_file.write_bytes(b"corrupted-payload")
                return _FakeProc()

            errors = []
            finished = []
            with (
                patch("app.thread.file_download_thread.CACHE_PATH", cache_dir),
                patch("app.thread.file_download_thread.subprocess.Popen", side_effect=_fake_popen),
            ):
                th = FileDownloadThread("https://example.invalid/m.bin", str(target), expected_sha=good_sha1)
                th.error.connect(errors.append)
                th.finished.connect(lambda: finished.append(True))
                th.run()

            self.assertEqual(finished, [])
            self.assertEqual(len(errors), 1)
            self.assertFalse(target.exists())
            self.assertFalse(temp_file.exists())

    def test_con09_main_window_stop_only_kills_registered_task_processes(self):
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = None
        register_task_process(fake_proc)
        try:
            fake_win = SimpleNamespace()
            MainWindow.stop(fake_win)
            fake_proc.kill.assert_called_once()
        finally:
            terminate_tracked_processes(timeout=0.1)

    def test_con10_video_info_thread_sets_subprocess_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"fake")
            thumb = Path(tmp) / "thumb.jpg"
            th = VideoInfoThread(str(video))
            seen_timeouts = []

            def _fake_run(cmd, **kwargs):
                seen_timeouts.append(kwargs.get("timeout"))
                return SimpleNamespace(
                    returncode=0,
                    stdout="",
                    stderr="Duration: 00:00:05.00\nStream #0:0: Video: h264, 1920x1080, 30 fps\n",
                )

            with patch("app.thread.video_info_thread.subprocess.run", side_effect=_fake_run):
                th._get_video_info(str(thumb))
                th._extract_thumbnail(1.0, str(thumb))

            self.assertGreaterEqual(len(seen_timeouts), 2)
            self.assertTrue(all(t == 15 for t in seen_timeouts))

    def test_con11_state_lock_uses_nonzero_stale_lock_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            with patch("app.core.subtitle_processor.translation_state.QLockFile") as mock_lock_cls:
                lock = mock_lock_cls.return_value
                lock.tryLock.return_value = True
                with project_file_lock(state_path):
                    pass
                lock.setStaleLockTime.assert_called_once_with(30000)

    def test_con13_and_asr12_cache_upsert_error_isolation_and_startup_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            cm = CacheManager(tmp)
            try:
                cm.set_translation("hello", "你好1", TranslatorType.GOOGLE.value, target_language="zh-CN")
                cm.set_translation("hello", "你好2", TranslatorType.GOOGLE.value, target_language="zh-CN")
                self.assertEqual(
                    cm.get_translation("hello", TranslatorType.GOOGLE.value, target_language="zh-CN"),
                    "你好2",
                )
                cm.set_llm_result("prompt-a", "res-1", "gpt-test", temperature=0.1)
                cm.set_llm_result("prompt-a", "res-2", "gpt-test", temperature=0.1)
                self.assertEqual(cm.get_llm_result("prompt-a", "gpt-test", temperature=0.1), "res-2")

                cm.set_asr_result("deadbeef", "FasterWhisperASR", {"v": 1})
                cm.set_asr_result("deadbeef", "FasterWhisperASR", {"v": 2})
                self.assertEqual(cm.get_asr_result("deadbeef", "FasterWhisperASR"), {"v": 2})

                with patch.object(cm.db_manager, "get_session", side_effect=RuntimeError("db locked")):
                    cm.set_translation("x", "y", TranslatorType.GOOGLE.value, target_language="zh-CN")
                    cm.set_llm_result("p", "r", "gpt-test")
                    cm.set_asr_result("11112222", "FasterWhisperASR", {"ok": True})

                old_dt = datetime.utcnow() - timedelta(days=30)
                with cm.db_manager.get_session() as session:
                    session.query(TranslationCache).update({"created_at": old_dt})
                    session.query(LLMCache).update({"created_at": old_dt})
                    session.add(
                        ASREvidenceCache(
                            cache_key="orphan-key",
                            asr_type="FasterWhisperASR",
                            evidence_data={"orphan": True},
                        )
                    )
                    session.commit()
            finally:
                cm.db_manager.close()

            MainWindow._run_startup_cache_cleanup(tmp)

            cm2 = CacheManager(tmp)
            try:
                self.assertIsNone(
                    cm2.get_translation("hello", TranslatorType.GOOGLE.value, target_language="zh-CN")
                )
                self.assertIsNone(cm2.get_llm_result("prompt-a", "gpt-test", temperature=0.1))
                self.assertEqual(cm2.get_asr_evidence_stats()["row_count"], 0)
            finally:
                cm2.db_manager.close()

    def test_tst14_localappdata_and_appdata_are_isolated(self):
        data_root = Path(os.environ["VIDEOCAPTIONER_DATA_ROOT"]).resolve()
        local_app = Path(os.environ["LOCALAPPDATA"]).resolve()
        roaming_app = Path(os.environ["APPDATA"]).resolve()
        self.assertTrue(str(local_app).startswith(str(data_root)))
        self.assertTrue(str(roaming_app).startswith(str(data_root)))


class TestQuickFixesUIAAndASR(unittest.TestCase):
    """UIA-07 / UIA-08 / ASR-04 / ASR-05 / ASR-12 / ASR-13 / ASR-14 / TST-02."""

    def test_uia07_finish_respects_task_stage_for_review_snapshot(self):
        from app.view.subtitle_interface import SubtitleInterface

        fake_view = MagicMock(spec=SubtitleInterface)
        fake_view.subtitle_optimization_thread = None
        fake_view._last_skipped_rows = []
        fake_view.workspace = MagicMock()
        fake_view.project_service = MagicMock()
        fake_view.project_service.resolve_save_target.return_value = "/tmp/out.srt"
        fake_view.task_progress = MagicMock()
        fake_view.model = MagicMock()
        fake_view.model.review_counts.return_value = {"flagged": 0, "corrected": 0}
        fake_view.task = SimpleNamespace(
            need_next_task=True,
            stage_for_review=False,
            review_before_synthesis=False,
            subtitle_config=SubtitleConfig(need_translate=False),
        )
        fake_view._delegate_review_to_parent = True
        fake_view._pending_synthesis = None
        fake_view.tr = lambda s: s

        orig = cfg.review_before_synthesis.value
        with patch.object(QConfig, "save"), patch("app.view.subtitle_interface.InfoBar.success"):
            try:
                cfg.review_before_synthesis.value = True
                SubtitleInterface.on_subtitle_optimization_finished(
                    fake_view, "/tmp/v.mp4", "/tmp/out.srt"
                )
            finally:
                cfg.review_before_synthesis.value = orig

        fake_view.review_requested.emit.assert_not_called()
        fake_view.finished.emit.assert_called_once_with("/tmp/v.mp4", "/tmp/out.srt")

    def test_uia08_asr_review_save_error_uses_err_parent_when_hidden(self):
        from PyQt5.QtWidgets import QWidget
        from app.view.asr_review_interface import ASRReviewInterface

        host = QWidget()
        fake = MagicMock(spec=ASRReviewInterface)
        fake.is_processing = False
        fake.isVisible.return_value = False
        fake.parentWidget.return_value = host
        fake.tr = lambda s: s
        fake._auto_fixed_count = 0
        fake.auto_fixed_tile = MagicMock()
        fake.model = MagicMock()
        fake.model.rowCount.return_value = 1
        fake.workspace = SimpleNamespace(subtitle_path="", source_subtitle_layout=None, dirty=True)
        fake.edit_service = MagicMock()
        fake.edit_service.auto_fix_timing_anomalies.return_value = 1
        fake.project_service = MagicMock()
        fake.project_service.save_project_subtitle.side_effect = OSError("disk full")

        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "a.srt"
            srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
            fake.workspace.subtitle_path = str(srt)
            with patch("app.view.asr_review_interface.InfoBar.error") as mock_err:
                ASRReviewInterface.enter_from_transcription(fake, str(srt), "", mode="smart")
            mock_err.assert_called_once()
            self.assertIs(mock_err.call_args.kwargs.get("parent"), host)
        host.deleteLater()

    def test_asr04_shadow_verifier_persists_report_and_reuses_on_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "clip.raw.srt"
            media = root / "clip.mp4"
            media.write_bytes(b"video-bytes")
            segs = [ASRDataSeg("おはよう", 0, 1000)]
            ASRData(segs).to_srt(save_path=str(srt))
            track = build_from_segments(
                segments=segs,
                raw_words_input=[{"text": "おはよう", "start_ms": 0, "end_ms": 1000}],
                timing_origin=TIMING_ORIGIN_REAL_WORD,
                audio_sha256="a" * 64,
                audio_crc32="12345678",
                config_hash="cfg",
                cache_key="k",
                asr_engine="FasterWhisperASR",
                model_name="large-v3",
                language="ja",
            )
            ev_path, *_ = project_evidence_path(str(srt), str(media))
            track.save(ev_path)

            res1 = ProjectService.compute_shadow_verifier(str(srt), str(media), [])
            self.assertTrue(res1.has_reliable_evidence)
            self.assertIsNotNone(res1.report)

            with patch("app.application.project_service.ASRVerifier.run_shadow") as mock_run:
                res2 = ProjectService.compute_shadow_verifier(str(srt), str(media), [])
                mock_run.assert_not_called()
            self.assertTrue(res2.has_reliable_evidence)
            self.assertIsNotNone(res2.report)

    def test_asr05_whisper_api_zh_cache_key_stable_and_language_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "a.mp3"
            audio.write_bytes(b"fake-audio-data")
            fake_resp = SimpleNamespace(
                to_dict=lambda: {"segments": [{"text": "你好", "start": 0.0, "end": 1.0}]}
            )
            calls = []

            class _FakeOpenAI:
                def __init__(self, **kwargs):
                    self.audio = SimpleNamespace(
                        transcriptions=SimpleNamespace(
                            create=lambda **kw: (calls.append(kw), fake_resp)[1]
                        )
                    )

            cm = CacheManager(tmp)
            try:
                with (
                    patch("app.core.bk_asr.whisper_api.OpenAI", _FakeOpenAI),
                    patch("app.core.bk_asr.base.CacheManager", return_value=cm),
                ):
                    api1 = WhisperAPI(
                        str(audio),
                        "whisper-1",
                        language="zh",
                        prompt="",
                        base_url="https://a.example/v1",
                        api_key="sk-test",
                        use_cache=True,
                    )
                    key_before = api1._get_key()
                    out1 = api1.run()
                    key_after = api1._get_key()
                    self.assertEqual(key_before, key_after)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["language"], "zh")
                    self.assertEqual(out1.segments[0].text, "你好")

                    api2 = WhisperAPI(
                        str(audio),
                        "whisper-1",
                        language="zh",
                        prompt="",
                        base_url="https://a.example/v1",
                        api_key="sk-test",
                        use_cache=True,
                    )
                    out2 = api2.run()
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(out2.segments[0].text, "你好")

                    api_other_url = WhisperAPI(
                        str(audio),
                        "whisper-1",
                        language="zh",
                        prompt="",
                        base_url="https://b.example/v1",
                        api_key="sk-test",
                        use_cache=True,
                    )
                    api_words = WhisperAPI(
                        str(audio),
                        "whisper-1",
                        need_word_time_stamp=True,
                        language="zh",
                        prompt="",
                        base_url="https://a.example/v1",
                        api_key="sk-test",
                        use_cache=True,
                    )
                    self.assertNotEqual(api1._get_key(), api_other_url._get_key())
                    self.assertNotEqual(api1._get_key(), api_words._get_key())

                    api_auto = WhisperAPI(
                        str(audio),
                        "whisper-1",
                        language="auto",
                        base_url="https://a.example/v1",
                        api_key="sk-test",
                        use_cache=False,
                    )
                    api_auto.run()
                    self.assertIsNone(calls[-1]["language"])
            finally:
                cm.db_manager.close()

    def test_asr12_and_asr13_enum_normalization_model_fingerprint_and_cache_write_guard(self):
        cfg_default = TranscribeConfig()
        self.assertIsInstance(cfg_default.faster_whisper_vad_method, str)
        self.assertEqual(cfg_default.faster_whisper_vad_method, "silero_v3")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "sample.wav"
            audio.write_bytes(b"RIFF0000WAVE")
            exe = root / "faster-whisper-xxl.exe"
            exe.touch()
            model_bin = root / "faster-whisper-large-v3" / "model.bin"
            model_bin.parent.mkdir(parents=True, exist_ok=True)
            model_bin.write_bytes(b"v1-weights")
            info = ProgramInfo(
                str(exe),
                "r245.4",
                "--batched --vad_method --word_timestamps --output_format [{json,srt}]",
                "test-engine",
            )
            with (
                patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=info),
                patch("app.core.bk_asr.base.CacheManager"),
            ):
                eng = FasterWhisperASR(
                    str(audio),
                    str(exe),
                    "large-v3",
                    str(root),
                    vad_method=VadMethodEnum.SILERO_V3,
                    language="ja",
                    device="cuda",
                )
                self.assertEqual(eng.vad_method, "silero_v3")
                cmd = eng._build_command(str(audio))
                self.assertIn("silero_v3", cmd)
                key1 = eng._get_key()

                model_bin.write_bytes(b"v2-weights-longer-payload")
                key2 = eng._get_key()
                self.assertNotEqual(key1, key2)

        class _DummyASR(BaseASR):
            def _run(self, callback=None):
                return {"ok": True}

            def _make_segments(self, resp_data):
                return [ASRDataSeg("hi", 0, 1000)]

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "a.wav"
            audio.write_bytes(b"1234")
            mock_cm = MagicMock()
            mock_cm.get_asr_result.return_value = None
            mock_cm.set_asr_result.side_effect = RuntimeError("disk full")
            with patch("app.core.bk_asr.base.CacheManager", return_value=mock_cm):
                asr = _DummyASR(str(audio), use_cache=True)
                out = asr.run()
            self.assertEqual(len(out.segments), 1)
            self.assertEqual(out.segments[0].text, "hi")

    def test_asr14_japanese_wrapped_cue_not_split_while_genuine_bilingual_splits(self):
        mono_mixed = (
            "1\n00:00:01,000 --> 00:00:02,000\nそうですね\n先生\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n"
        )
        parsed = ASRData.from_srt(mono_mixed)
        self.assertEqual(parsed.segments[0].text, "そうですね\n先生")
        self.assertEqual(parsed.segments[0].translated_text, "")

        mono_single = "1\n00:00:01,000 --> 00:00:02,000\nそうですね\n先生\n"
        parsed_single = ASRData.from_srt(mono_single)
        self.assertEqual(parsed_single.segments[0].text, "そうですね\n先生")
        self.assertEqual(parsed_single.segments[0].translated_text, "")

        bilingual_ja_zh = (
            "1\n00:00:01,000 --> 00:00:02,000\nおはよう\n早安\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n谢谢\n"
        )
        parsed_bi = ASRData.from_srt(bilingual_ja_zh)
        self.assertEqual(parsed_bi.segments[0].text, "おはよう")
        self.assertEqual(parsed_bi.segments[0].translated_text, "早安")
        self.assertEqual(parsed_bi.segments[1].text, "ありがとう")
        self.assertEqual(parsed_bi.segments[1].translated_text, "谢谢")

        bilingual_ja_en = (
            "1\n00:00:01,000 --> 00:00:02,000\nそうですね\nIndeed\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n"
        )
        parsed_en = ASRData.from_srt(bilingual_ja_en)
        self.assertEqual(parsed_en.segments[0].text, "そうですね")
        self.assertEqual(parsed_en.segments[0].translated_text, "Indeed")

    def test_tst02_faster_whisper_setting_widget_show_event_is_non_blocking(self):
        with (
            patch.object(QConfig, "save"),
            patch(
                "app.components.FasterWhisperSettingWidget.resolve_program",
                side_effect=EnvironmentError("missing engine"),
            ),
            patch.object(FasterWhisperSettingWidget, "show_error_info") as mock_banner,
            patch.object(FasterWhisperSettingWidget, "_show_model_manager") as mock_modal,
        ):
            widget = FasterWhisperSettingWidget()
            try:
                widget.showEvent(QShowEvent())
                mock_banner.assert_called_once()
                mock_modal.assert_not_called()
                self.assertFalse(hasattr(widget, "one_word_card"))
            finally:
                widget.deleteLater()


class TestQuickFixesTranslationAndPipeline(unittest.TestCase):
    """TRN-03 / TRN-04 / TRN-07 / TRN-10 / TRN-12 / TRN-14."""

    def test_trn03_optimizer_skips_user_edited_rows(self):
        opt = SubtitleOptimizer(
            thread_num=1,
            batch_num=10,
            model="gpt-test",
            base_url="https://api.example.invalid/v1",
            api_key="sk-test",
            use_cache=False,
        )
        self.addCleanup(opt.stop)
        seen_chunks = []

        def _fake_opt_chunk(chunk):
            seen_chunks.append(dict(chunk))
            return {k: f"OPT:{v}" for k, v in chunk.items()}

        segs = [
            ASRDataSeg("人工改好的原文", 0, 1000, edit_origin="user_edited", review_status="pending"),
            ASRDataSeg("普通原文", 1000, 2000, edit_origin="", review_status="pending"),
        ]
        with patch.object(opt, "_optimize_chunk", side_effect=_fake_opt_chunk):
            out = opt.optimize_subtitle(ASRData(segs))

        self.assertEqual(seen_chunks, [{"2": "普通原文"}])
        self.assertEqual(out.segments[0].text, "人工改好的原文")
        self.assertEqual(out.segments[1].text, "OPT:普通原文")

    def test_trn04_legacy_persisted_frozen_row_preserved_and_no_empty_variant_key(self):
        raw_dict = {
            "schema_version": 1,
            "project_id": "legacy-p1",
            "target_language": "简体中文",
            "segments": {
                "seg-1": {
                    "segment_id": "seg-1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "original_asr_text": "おはよう",
                    "current_source_text": "おはよう",
                    "translated_text": "早上好定稿",
                    "review_status": "frozen",
                    "translation_language": "",
                    "other_translations": {
                        "": {
                            "translated_text": "旧人工译文",
                            "translation_language": "",
                            "review_status": "frozen",
                        }
                    },
                }
            },
        }
        state = ProjectTranslationState.from_dict(raw_dict)
        variants = state.segments["seg-1"].get("other_translations", {})
        self.assertNotIn("", variants)
        self.assertEqual(variants["简体中文"]["translated_text"], "旧人工译文")

        seg = ASRDataSeg(
            "おはよう",
            0,
            1000,
            "早上好定稿",
            segment_id="seg-1",
            review_status="frozen",
            translation_language="",
        )
        state.prepare_language([seg], "简体中文")
        self.assertEqual(seg.review_status, "frozen")
        self.assertEqual(seg.translation_language, "简体中文")

        state.sync_from_segments([seg], action="translate")
        self.assertNotIn("", state.segments["seg-1"].get("other_translations", {}))

        state_en = ProjectTranslationState.from_dict(raw_dict)
        seg_en = ASRDataSeg(
            "おはよう",
            0,
            1000,
            "早上好定稿",
            segment_id="seg-1",
            review_status="frozen",
            translation_language="",
        )
        state_en.prepare_language([seg_en], "English")
        self.assertEqual(seg_en.review_status, "pending")

    def test_trn07_single_line_fallback_circuit_breaker_caps_requests(self):
        translator = OpenAITranslator(
            thread_num=1,
            batch_num=10,
            target_language="简体中文",
            model="gpt-test",
            base_url="https://api.example.invalid/v1",
            api_key="sk-test",
            use_cache=False,
            skip_failed=True,
        )
        self.addCleanup(translator.stop)
        single_calls = []

        def _broken_single(*args, **kwargs):
            single_calls.append(args[0])
            raise ValueError("broken model output")

        chunk = {str(i): f"台詞{i}" for i in range(1, 11)}
        with (
            patch.object(translator, "_invoke_api", return_value=(json.dumps({"items": []}), "stop")),
            patch.object(translator, "_patch_draft", lambda *a, **kw: None),
            patch.object(translator, "_translate_single", side_effect=_broken_single),
        ):
            out = translator._translate_chunk(chunk)

        self.assertEqual(len(single_calls), 4)
        self.assertEqual(len(out), 10)
        self.assertEqual(len(translator.skipped_rows), 10)

    def test_trn10_create_subtitle_task_never_collides_with_source_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "movie.mp4"
            srt_beside = root / "movie.srt"
            ass_beside = root / "movie.ass"
            video.write_bytes(b"v")
            srt_beside.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
            ass_beside.write_text("[Events]\n", encoding="utf-8")

            with patch.object(QConfig, "save"):
                orig_soft = cfg.soft_subtitle.value
                orig_review = cfg.review_before_synthesis.value
                try:
                    cfg.soft_subtitle.value = True
                    cfg.review_before_synthesis.value = False
                    t1 = TaskFactory.create_subtitle_task(
                        str(srt_beside), video_path=str(video), need_next_task=True
                    )
                    self.assertNotEqual(Path(t1.output_path).resolve(), srt_beside.resolve())

                    t2 = TaskFactory.create_subtitle_task(
                        str(srt_beside), video_path=str(video), need_next_task=False
                    )
                    self.assertNotEqual(Path(t2.output_path).resolve(), srt_beside.resolve())

                    cfg.soft_subtitle.value = False
                    t3 = TaskFactory.create_subtitle_task(
                        str(ass_beside), video_path=str(video), need_next_task=True
                    )
                    self.assertNotEqual(Path(t3.output_path).resolve(), ass_beside.resolve())
                finally:
                    cfg.soft_subtitle.value = orig_soft
                    cfg.review_before_synthesis.value = orig_review

    def test_trn12_pipeline_env_hygiene_split_cleanup_on_failure_and_post_commit_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "demo.raw.srt"
            out_srt = root / "demo.srt"
            ASRData([ASRDataSeg("hello", 0, 1000)]).to_srt(save_path=str(srt))

            class _FakeSplitter:
                def __init__(self, **kwargs):
                    pass

                def split_subtitle(self, data):
                    return data

                def stop(self):
                    pass

            class _FailingTranslator:
                skipped_rows = []

                def translate_subtitle(self, data):
                    raise RuntimeError("boom after split")

                def stop(self):
                    pass

            old_env = os.environ.get("DEEPLX_ENDPOINT")
            os.environ["DEEPLX_ENDPOINT"] = "https://keep-me.example/translate"
            try:
                task = SubtitleTask(
                    subtitle_path=str(srt),
                    output_path=str(out_srt),
                    subtitle_config=SubtitleConfig(
                        need_split=True,
                        need_optimize=False,
                        need_translate=True,
                        translator_service=TranslatorServiceEnum.BING,
                        deeplx_endpoint="",
                        target_language="简体中文",
                        subtitle_layout="原文在上",
                    ),
                )
                deps = PipelineDeps(
                    splitter_cls=_FakeSplitter,
                    translator_factory=SimpleNamespace(
                        create_translator=lambda **kw: _FailingTranslator()
                    ),
                    hallucination_enabled=False,
                )
                runner = SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks())
                with self.assertRaises(RuntimeError):
                    runner.run(task)
                self.assertEqual(os.environ.get("DEEPLX_ENDPOINT"), "https://keep-me.example/translate")
                self.assertFalse((root / "demo.split.srt").exists())
            finally:
                if old_env is None:
                    os.environ.pop("DEEPLX_ENDPOINT", None)
                else:
                    os.environ["DEEPLX_ENDPOINT"] = old_env

            token = CancellationToken()

            class _OkTranslator:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = "你好"
                        seg.translation_language = "简体中文"
                    return data

                def stop(self):
                    pass

            task_ok = SubtitleTask(
                subtitle_path=str(srt),
                output_path=str(out_srt),
                subtitle_config=SubtitleConfig(
                    need_split=False,
                    need_optimize=False,
                    need_translate=True,
                    export_all_layouts=True,
                    translator_service=TranslatorServiceEnum.BING,
                    target_language="简体中文",
                    subtitle_layout="原文在上",
                ),
            )
            deps_ok = PipelineDeps(
                translator_factory=SimpleNamespace(create_translator=lambda **kw: _OkTranslator()),
                hallucination_enabled=False,
            )
            callbacks_ok = PipelineCallbacks(on_state_saved=lambda _snap: token.cancel())
            runner_ok = SubtitlePipelineRunner(deps=deps_ok, callbacks=callbacks_ok)
            with cancellation_scope(token):
                res = runner_ok.run(task_ok)
            self.assertEqual(res.output_path, str(out_srt))
            self.assertTrue(out_srt.is_file())

    def test_trn14_mt_translators_respect_use_cache_and_consistent_5000_key(self):
        long_text = "a" * 5100
        truncated = long_text[:5000]

        g_no_cache = GoogleTranslator(thread_num=1, target_language="Chinese", use_cache=False)
        self.addCleanup(g_no_cache.stop)
        g_no_cache.cache_manager = MagicMock()
        fake_google_resp = SimpleNamespace(
            raise_for_status=lambda: None,
            text='<div class="result-container">译文</div>',
        )
        with patch.object(g_no_cache.session, "get", return_value=fake_google_resp):
            out = g_no_cache._translate_chunk({"1": "hi"})
        self.assertEqual(out["1"], "译文")
        g_no_cache.cache_manager.set_translation.assert_not_called()

        g_cache = GoogleTranslator(thread_num=1, target_language="Chinese", use_cache=True)
        self.addCleanup(g_cache.stop)
        g_cache.cache_manager = MagicMock()
        g_cache.cache_manager.get_translation.return_value = None
        with patch.object(g_cache.session, "get", return_value=fake_google_resp):
            g_cache._translate_chunk({"1": long_text})
        self.assertEqual(g_cache.cache_manager.get_translation.call_args.args[0], truncated)
        self.assertEqual(g_cache.cache_manager.set_translation.call_args.args[0], truncated)

        with patch.object(BingTranslator, "_init_session", lambda self: None):
            b_no_cache = BingTranslator(thread_num=1, target_language="Chinese", use_cache=False)
            self.addCleanup(b_no_cache.stop)
            b_no_cache.cache_manager = MagicMock()
            fake_bing_resp = SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: [{"translations": [{"text": "必应译文"}]}],
            )
            with patch.object(b_no_cache.session, "post", return_value=fake_bing_resp):
                out_b = b_no_cache._translate_chunk({"1": "hi"})
            self.assertEqual(out_b["1"], "必应译文")
            b_no_cache.cache_manager.set_translation.assert_not_called()

            b_cache = BingTranslator(thread_num=1, target_language="Chinese", use_cache=True)
            self.addCleanup(b_cache.stop)
            b_cache.cache_manager = MagicMock()
            b_cache.cache_manager.get_translation.return_value = None
            with patch.object(b_cache.session, "post", return_value=fake_bing_resp):
                b_cache._translate_chunk({"1": long_text})
            self.assertEqual(b_cache.cache_manager.get_translation.call_args.args[0], truncated)
            self.assertEqual(b_cache.cache_manager.set_translation.call_args.args[0], truncated)

        d_no_cache = DeepLXTranslator(
            thread_num=1,
            target_language="Chinese",
            use_cache=False,
            endpoint="https://deeplx.example/translate",
        )
        self.addCleanup(d_no_cache.stop)
        d_no_cache.cache_manager = MagicMock()
        fake_dlx_resp = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"code": 200, "data": "DeepLX译文"},
        )
        with patch.object(d_no_cache.session, "post", return_value=fake_dlx_resp):
            out_d = d_no_cache._translate_chunk({"1": "hi"})
        self.assertEqual(out_d["1"], "DeepLX译文")
        d_no_cache.cache_manager.set_translation.assert_not_called()


class TestFollowupP1P2Fixes(unittest.TestCase):
    """Regression tests for all 6 P1 and 6 P2 follow-up audit review items."""

    def test_p1_1_split_does_not_overwrite_or_delete_existing_split_srt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_srt = root / "movie.raw.srt"
            existing_split = root / "movie.split.srt"
            out_srt = root / "movie.srt"
            ASRData([ASRDataSeg("hello world", 0, 1000)]).to_srt(save_path=str(raw_srt))
            existing_split.write_text("USER KEPT SPLIT FILE", encoding="utf-8")

            class _FakeSplitter:
                def __init__(self, **kwargs):
                    pass

                def split_subtitle(self, data):
                    return data

                def stop(self):
                    pass

            class _FailTrans:
                skipped_rows = []

                def translate_subtitle(self, data):
                    raise RuntimeError("translate failed")

                def stop(self):
                    pass

            class _OkTrans:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = "你好世界"
                        seg.translation_language = "简体中文"
                    return data

                def stop(self):
                    pass

            for trans_cls, should_raise in ((_FailTrans, True), (_OkTrans, False)):
                task = SubtitleTask(
                    subtitle_path=str(raw_srt),
                    output_path=str(out_srt),
                    subtitle_config=SubtitleConfig(
                        need_split=True,
                        need_optimize=False,
                        need_translate=True,
                        translator_service=TranslatorServiceEnum.BING,
                        target_language="简体中文",
                        subtitle_layout="原文在上",
                    ),
                )
                deps = PipelineDeps(
                    splitter_cls=_FakeSplitter,
                    translator_factory=SimpleNamespace(create_translator=lambda **kw: trans_cls()),
                    hallucination_enabled=False,
                )
                runner = SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks())
                if should_raise:
                    with self.assertRaises(RuntimeError):
                        runner.run(task)
                else:
                    runner.run(task)
                self.assertTrue(existing_split.is_file())
                self.assertEqual(existing_split.read_text(encoding="utf-8"), "USER KEPT SPLIT FILE")

    def test_p1_2_export_all_layouts_protects_input_subtitle_from_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "movie.mp4"
            video.write_bytes(b"mp4-bytes")
            input_srt = root / "movie-仅原文.srt"
            original_content = "1\n00:00:00,000 --> 00:00:01,000\noriginal line\n"
            input_srt.write_text(original_content, encoding="utf-8")
            out_srt = root / "movie.srt"

            class _OkTrans:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.text = "rewritten source"
                        seg.translated_text = "新译文"
                        seg.translation_language = "简体中文"
                    return data

                def stop(self):
                    pass

            task = SubtitleTask(
                subtitle_path=str(input_srt),
                video_path=str(video),
                output_path=str(out_srt),
                subtitle_config=SubtitleConfig(
                    need_split=False,
                    need_optimize=False,
                    need_translate=True,
                    export_all_layouts=True,
                    translator_service=TranslatorServiceEnum.BING,
                    target_language="简体中文",
                    subtitle_layout="原文在上",
                ),
            )
            deps = PipelineDeps(
                translator_factory=SimpleNamespace(create_translator=lambda **kw: _OkTrans()),
                hallucination_enabled=False,
            )
            SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks()).run(task)
            self.assertEqual(input_srt.read_text(encoding="utf-8"), original_content)
            self.assertTrue((root / "movie-译文在上.srt").is_file())
            self.assertTrue((root / "movie-仅译文.srt").is_file())

    def test_p1_3_legacy_empty_variant_key_preserved_when_unclassifiable_or_colliding(self):
        # Case 1: cannot infer language -> preserved under LEGACY_UNTAGGED_VARIANT_KEY
        raw_unknown = {
            "schema_version": 1,
            "project_id": "p-unk",
            "target_language": "",
            "segments": {
                "seg-1": {
                    "segment_id": "seg-1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "original_asr_text": "hello",
                    "current_source_text": "hello",
                    "translated_text": "当前译文",
                    "review_status": "pending",
                    "translation_language": "",
                    "other_translations": {
                        "": {
                            "translated_text": "珍贵手工旧定稿",
                            "translation_language": "",
                            "review_status": "frozen",
                            "edit_origin": "user_edited",
                        }
                    },
                }
            },
        }
        st1 = ProjectTranslationState.from_dict(raw_unknown)
        v1 = st1.segments["seg-1"]["other_translations"]
        self.assertNotIn("", v1)
        self.assertEqual(v1[LEGACY_UNTAGGED_VARIANT_KEY]["translated_text"], "珍贵手工旧定稿")

        # Persisting via sync_from_segments keeps the preserved legacy variant
        seg = ASRDataSeg("hello", 0, 1000, "你好", segment_id="seg-1", translation_language="简体中文")
        st1.sync_from_segments([seg], action="translate")
        v1_after = st1.segments["seg-1"]["other_translations"]
        self.assertEqual(v1_after[LEGACY_UNTAGGED_VARIANT_KEY]["translated_text"], "珍贵手工旧定稿")

        # Case 2: target language slot already occupied -> preserved under LEGACY_UNTAGGED_VARIANT_KEY
        raw_collide = {
            "schema_version": 1,
            "project_id": "p-col",
            "target_language": "简体中文",
            "segments": {
                "seg-1": {
                    "segment_id": "seg-1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "original_asr_text": "hello",
                    "current_source_text": "hello",
                    "translated_text": "Bonjour",
                    "review_status": "pending",
                    "translation_language": "法语",
                    "other_translations": {
                        "简体中文": {"translated_text": "已有中文", "translation_language": "简体中文"},
                        "": {"translated_text": "另一份手工旧定稿", "translation_language": "", "review_status": "frozen"},
                    },
                }
            },
        }
        st2 = ProjectTranslationState.from_dict(raw_collide)
        v2 = st2.segments["seg-1"]["other_translations"]
        self.assertNotIn("", v2)
        self.assertEqual(v2["简体中文"]["translated_text"], "已有中文")
        self.assertEqual(v2[LEGACY_UNTAGGED_VARIANT_KEY]["translated_text"], "另一份手工旧定稿")

    def test_p1_4_unknown_language_legacy_frozen_row_not_mislabeled_across_languages(self):
        # English frozen row without language tag switched to French must NOT be tagged French/frozen
        raw_en = {
            "schema_version": 1,
            "project_id": "p-en-legacy",
            "target_language": "",
            "segments": {
                "seg-1": {
                    "segment_id": "seg-1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "original_asr_text": "ありがとう",
                    "current_source_text": "ありがとう",
                    "translated_text": "Thank you",
                    "review_status": "frozen",
                    "translation_language": "",
                }
            },
        }
        st_fr = ProjectTranslationState.from_dict(raw_en)
        seg_fr = ASRDataSeg(
            "ありがとう", 0, 1000, "Thank you",
            segment_id="seg-1", review_status="frozen", translation_language="",
        )
        st_fr.prepare_language([seg_fr], "法语")
        self.assertEqual(seg_fr.review_status, "pending")
        self.assertEqual(seg_fr.translation_language, "")
        self.assertEqual(
            st_fr.segments["seg-1"]["other_translations"][LEGACY_UNTAGGED_VARIANT_KEY]["translated_text"],
            "Thank you",
        )

        # Chinese pure-han frozen row without language tag switched to Japanese must NOT be tagged Japanese/frozen
        raw_zh = {
            "schema_version": 1,
            "project_id": "p-zh-legacy",
            "target_language": "",
            "segments": {
                "seg-1": {
                    "segment_id": "seg-1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "original_asr_text": "Hello",
                    "current_source_text": "Hello",
                    "translated_text": "你好世界",
                    "review_status": "frozen",
                    "translation_language": "",
                }
            },
        }
        st_ja = ProjectTranslationState.from_dict(raw_zh)
        seg_ja = ASRDataSeg(
            "Hello", 0, 1000, "你好世界",
            segment_id="seg-1", review_status="frozen", translation_language="",
        )
        st_ja.prepare_language([seg_ja], "日本語")
        self.assertEqual(seg_ja.review_status, "pending")
        self.assertEqual(seg_ja.translation_language, "")
        self.assertEqual(
            st_ja.segments["seg-1"]["other_translations"][LEGACY_UNTAGGED_VARIANT_KEY]["translated_text"],
            "你好世界",
        )

    def test_p1_5_batch_task_snapshots_review_before_synthesis_at_start(self):
        from app.core.entities import BatchTaskStatus, BatchTaskType
        from app.thread.batch_process_thread import BatchProcessThread, BatchTask

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "ep01.mp4"
            sub = root / "ep01.srt"
            video.write_bytes(b"v")
            ASRData([ASRDataSeg("おはよう", 0, 1000, "")]).to_srt(save_path=str(sub))

            orig_review = cfg.review_before_synthesis.value
            with patch.object(QConfig, "save"):
                try:
                    cfg.review_before_synthesis.value = True
                    worker = BatchProcessThread()
                    task = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
                    with patch.object(worker, "start"):
                        worker.add_task(task)
                    self.assertTrue(task.review_before_synthesis)

                    # User turns OFF global review_before_synthesis mid-flight
                    cfg.review_before_synthesis.value = False
                    task.status = BatchTaskStatus.RUNNING
                    task.current_thread = SimpleNamespace(untranslated_rows=["1"])
                    needs_review_events = []
                    worker.task_needs_review.connect(lambda p, n: needs_review_events.append((p, n)))
                    with patch.object(worker, "_start_full_process_synthesis") as mock_synth:
                        worker.on_full_process_subtitle_finished(
                            task,
                            str(video),
                            str(sub),
                            subtitle_config=SubtitleConfig(need_translate=True, subtitle_layout="原文在上"),
                        )
                        mock_synth.assert_not_called()
                    self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
                    self.assertEqual(needs_review_events, [(str(video), 1)])

                    # Resuming without force while missing translations remain still pauses
                    with patch.object(worker, "start"):
                        resumed = worker.resume_synthesis(str(video), force=False)
                    self.assertFalse(resumed)
                    self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
                finally:
                    cfg.review_before_synthesis.value = orig_review

    def test_p1_6_pipeline_rolls_back_output_subtitle_when_state_commit_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "clip.raw.srt"
            out_srt = root / "clip.srt"
            ASRData([ASRDataSeg("hello", 0, 1000)]).to_srt(save_path=str(srt))
            out_srt.write_text("PREVIOUS SAVED SUBTITLE", encoding="utf-8")

            class _OkTrans:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = "新译文"
                        seg.translation_language = "简体中文"
                    return data

                def stop(self):
                    pass

            task = SubtitleTask(
                subtitle_path=str(srt),
                output_path=str(out_srt),
                subtitle_config=SubtitleConfig(
                    need_split=False,
                    need_optimize=False,
                    need_translate=True,
                    translator_service=TranslatorServiceEnum.BING,
                    target_language="简体中文",
                    subtitle_layout="原文在上",
                ),
            )
            deps = PipelineDeps(
                translator_factory=SimpleNamespace(create_translator=lambda **kw: _OkTrans()),
                hallucination_enabled=False,
            )
            runner = SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks())
            with patch(
                "app.core.subtitle_processor.translation_state.atomic_write_json",
                side_effect=OSError("state disk full"),
            ):
                with self.assertRaises(OSError):
                    runner.run(task)
            self.assertEqual(out_srt.read_text(encoding="utf-8"), "PREVIOUS SAVED SUBTITLE")

    def test_p2_1_optimizer_total_failure_not_masked_by_user_edited_rows(self):
        from app.core.subtitle_processor.errors import RowFailure, SubtitleProcessError

        runner = SubtitlePipelineRunner(deps=PipelineDeps(), callbacks=PipelineCallbacks())
        data = ASRData(
            [
                ASRDataSeg("手工改好原文", 0, 1000, edit_origin="user_edited", review_status="pending"),
                ASRDataSeg("待校正1", 1000, 2000),
                ASRDataSeg("待校正2", 2000, 3000),
            ]
        )
        proc = SimpleNamespace(
            skipped_rows=[
                RowFailure(row_key="2", stage="optimize", reason="boom", original_text="待校正1"),
                RowFailure(row_key="3", stage="optimize", reason="boom", original_text="待校正2"),
            ]
        )
        task = SubtitleTask(subtitle_config=SubtitleConfig(need_optimize=True))
        with self.assertRaises(SubtitleProcessError):
            runner._stage_skips(task, proc, data, "optimize", automatic=True)

    def test_p2_2_post_commit_cancel_still_completes_ui_handoff(self):
        from app.view.subtitle_interface import SubtitleInterface

        def _make_view(saved_snapshot):
            token = CancellationToken()
            token.cancel()
            view = MagicMock(spec=SubtitleInterface)
            view.subtitle_optimization_thread = SimpleNamespace(
                cancel_token=token,
                saved_state_snapshot=saved_snapshot,
            )
            view._last_skipped_rows = []
            view.workspace = MagicMock()
            view.project_service = MagicMock()
            view.project_service.resolve_save_target.return_value = "/tmp/out.srt"
            view.task_progress = MagicMock()
            view.model = MagicMock()
            view.model.review_counts.return_value = {"flagged": 0, "corrected": 0}
            view.task = SimpleNamespace(
                need_next_task=True,
                stage_for_review=False,
                review_before_synthesis=False,
                subtitle_config=SubtitleConfig(need_translate=False),
            )
            view._delegate_review_to_parent = True
            view._pending_synthesis = None
            view.tr = lambda s: s
            return view

        with patch("app.view.subtitle_interface.InfoBar.success"):
            # Already committed -> do NOT run cancelled branch
            committed_view = _make_view((Path("/tmp/state.json"), 3))
            SubtitleInterface.on_subtitle_optimization_finished(committed_view, "/tmp/v.mp4", "/tmp/out.srt")
            committed_view.on_subtitle_optimization_cancelled.assert_not_called()
            committed_view.finished.emit.assert_called_once_with("/tmp/v.mp4", "/tmp/out.srt")

            # Not committed + cancelled -> still runs cancelled branch
            uncommitted_view = _make_view(None)
            SubtitleInterface.on_subtitle_optimization_finished(uncommitted_view, "/tmp/v.mp4", "/tmp/out.srt")
            uncommitted_view.on_subtitle_optimization_cancelled.assert_called_once()
            uncommitted_view.finished.emit.assert_not_called()

    def test_p2_3_multicue_monolingual_japanese_kana_over_kanji_not_split(self):
        mono_multi = (
            "1\n00:00:01,000 --> 00:00:02,000\nそうですね\n先生\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nこんにちは\n田中\n"
        )
        parsed = ASRData.from_srt(mono_multi)
        self.assertEqual(parsed.segments[0].text, "そうですね\n先生")
        self.assertEqual(parsed.segments[0].translated_text, "")
        self.assertEqual(parsed.segments[1].text, "こんにちは\n田中")
        self.assertEqual(parsed.segments[1].translated_text, "")

        # Traditional Chinese + Japanese bilingual SRT still splits
        bilingual_trad = (
            "1\n00:00:01,000 --> 00:00:02,000\nおはよう\n早安\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n謝謝你們\n"
        )
        parsed_trad = ASRData.from_srt(bilingual_trad)
        self.assertEqual(parsed_trad.segments[0].text, "おはよう")
        self.assertEqual(parsed_trad.segments[0].translated_text, "早安")
        self.assertEqual(parsed_trad.segments[1].text, "ありがとう")
        self.assertEqual(parsed_trad.segments[1].translated_text, "謝謝你們")

    def test_p2_4_qwen_cache_key_tracks_decoder_frontend_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "sample.wav"
            audio.write_bytes(b"RIFF0000WAVE")
            exe = root / "faster-whisper-xxl.exe"
            exe.touch()
            qwen_dir = root / "sherpa-onnx-qwen3-asr-test"
            tok_dir = qwen_dir / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            (qwen_dir / "conv_frontend.onnx").write_bytes(b"conv-v1")
            (qwen_dir / "encoder.int8.onnx").write_bytes(b"enc-v1")
            (qwen_dir / "decoder.int8.onnx").write_bytes(b"dec-v1")
            (tok_dir / "vocab.json").write_bytes(b'{"a":1}')

            info = ProgramInfo(
                str(exe), "r245.4",
                "--batched --vad_method --word_timestamps --output_format [{json,srt}]",
                "test-engine",
            )
            with (
                patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=info),
                patch("app.core.bk_asr.base.CacheManager"),
            ):
                eng = FasterWhisperASR(
                    str(audio), str(exe), "large-v3", str(root), language="ja", device="cuda",
                )
                k0 = eng._get_key()
                (qwen_dir / "decoder.int8.onnx").write_bytes(b"dec-v2")
                k1 = eng._get_key()
                self.assertNotEqual(k0, k1)
                (qwen_dir / "conv_frontend.onnx").write_bytes(b"conv-v2")
                k2 = eng._get_key()
                self.assertNotEqual(k1, k2)
                (tok_dir / "vocab.json").write_bytes(b'{"a":2}')
                k3 = eng._get_key()
                self.assertNotEqual(k2, k3)

    def test_p2_5_excessive_retry_after_not_replayed_in_skip_failed_mode(self):
        from app.core.subtitle_processor.rate_limit import BatchTransportError, RateLimitRegistry

        RateLimitRegistry.reset()
        translator = OpenAITranslator(
            thread_num=1,
            batch_num=5,
            target_language="简体中文",
            model="gpt-test",
            base_url="https://retry-cap.example.invalid/v1",
            api_key="sk-test",
            use_cache=False,
            skip_failed=True,
        )
        self.addCleanup(translator.stop)
        calls = []

        def _fake_send():
            calls.append(1)
            err = RuntimeError("daily quota exhausted")
            err.status_code = 429
            err.response = SimpleNamespace(headers={"Retry-After": "86400"})
            raise err

        with self.assertRaises(BatchTransportError) as ctx:
            translator._request_runner.invoke(_fake_send, metric_field="batch_requests")
        self.assertFalse(ctx.exception.retryable)

        # Subsequent chunk admission in the same pass also inherits retryable=False
        with self.assertRaises(BatchTransportError) as ctx2:
            translator._request_runner.invoke(_fake_send, metric_field="batch_requests")
        self.assertFalse(ctx2.exception.retryable)

        calls.clear()
        with patch.object(
            translator,
            "_safe_translate_chunk",
            side_effect=lambda *a, **kw: (
                calls.append(1),
                (_ for _ in ()).throw(BatchTransportError("cap", status_code=429, retryable=False)),
            ),
        ):
            translator._parallel_translate([{"1": "hi"}])
        # Must NOT replay after retryable=False BatchTransportError
        self.assertEqual(len(calls), 1)
        self.assertEqual(translator.metrics.replayed_batches, 0)

    def test_p2_6_prune_orphaned_asr_evidence_uses_sql_not_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            cm = CacheManager(tmp)
            try:
                cm.set_asr_result("live-key", "FasterWhisperASR", {"ok": True})
                cm.set_asr_evidence("live-key", "FasterWhisperASR", {"live": True})
                cm.set_asr_evidence("orphan-key-1", "FasterWhisperASR", {"orphan": 1})
                cm.set_asr_evidence("orphan-key-2", "FasterWhisperASR", {"orphan": 2})

                removed = cm.prune_orphaned_asr_evidence()
                self.assertEqual(removed, 2)
                self.assertEqual(cm.get_asr_evidence_stats()["row_count"], 1)
                self.assertEqual(cm.get_asr_evidence("live-key", "FasterWhisperASR"), {"live": True})
                self.assertIsNone(cm.get_asr_evidence("orphan-key-1", "FasterWhisperASR"))
            finally:
                cm.db_manager.close()


if __name__ == "__main__":
    unittest.main()
