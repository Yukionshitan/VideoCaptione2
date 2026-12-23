# -*- coding: utf-8 -*-
"""Regression tests reproducing and verifying all 8 workflow audit findings:
1. Soft-subtitle output staged in work-dir until review confirmation (never clobbers existing SRT beside video)
2. Project switch aborts cleanly when review draft save fails (never discards unsaved edits)
3. Isolated per-media work directories for same-named videos + explicit downloaded-subtitle binding (no blind glob)
4. Transcription retry preserves full-pipeline output path and continues to translation
5. Project target language persisted across session resume and row re-translation
6. Batch full-process pauses at NEEDS_REVIEW on missing translations, continues queue, and resumes synthesis only
7. Batch task type is bound per row; switching dropdown never cancels/clears existing tasks
8. Home routes existing SRT directly to translation/review; pure audio defaults to subtitle-only delivery + FFmpeg guard
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from qfluentwidgets.common.config import QConfig

from app.application.project_service import DraftSaveError
from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import (
    BatchTaskStatus,
    BatchTaskType,
    SubtitleConfig,
    SynthesisConfig,
    TargetLanguageEnum,
    TranscribeModelEnum,
    TranslatorServiceEnum,
)
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.task_factory import TaskFactory
from app.core.utils.video_utils import (
    _MEDIA_VIDEO_STREAM_CACHE,
    add_subtitles,
    is_audio_only_media,
)
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.thread.retranslate_rows_thread import RetranslateRowsThread
from app.thread.transcript_thread import TranscriptThread
from app.view.batch_process_interface import BatchProcessInterface
from app.view.home_interface import HomeInterface
from app.view.main_window import MainWindow
from app.view.subtitle_review_interface import SubtitleReviewInterface
from app.view.transcription_interface import TranscriptionInterface


class _IsolatedAuditCase(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        self._original_cfg = [
            (item, item.value)
            for item in items
            if hasattr(item, "serialize") and hasattr(item, "value")
        ]
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self._widgets = []

    def tearDown(self):
        for w in reversed(self._widgets):
            if not sip.isdeleted(w):
                w.close()
        self.app.processEvents()
        for item, val in self._original_cfg:
            if item.value != val:
                cfg.set(item, val, save=False)
        self._save_patch.stop()


class SoftSubtitlePublishTimingTests(_IsolatedAuditCase):
    def test_publishing_staged_srt_honors_new_layout_and_rolls_back_failed_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stage = root / "work" / "subtitle"
            stage.mkdir(parents=True)
            video = root / "episode.mp4"
            video.write_bytes(b"publish media")
            raw, draft = stage / "episode.raw.srt", stage / "episode.srt"
            ASRData([ASRDataSeg("hello", 0, 1000)]).to_srt(save_path=str(raw))
            hidden = ASRDataSeg("ignore", 1100, 2000, review_status="ignored")
            ASRData([ASRDataSeg("hello", 0, 1000, "你好"), hidden]).to_srt("译文在上", str(draft))
            task = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
            task.source_subtitle_path = str(raw)
            config = SubtitleConfig(need_translate=True, subtitle_layout="仅原文", export_all_layouts=True)
            publish = BatchProcessThread._publish_staged_soft_subtitle
            dest = Path(publish(task, str(video), str(draft), subtitle_config=config))
            self.assertEqual(dest.read_text(encoding="utf-8").splitlines()[2:], ["hello"])
            self.assertEqual(len(ASRData.from_subtitle_file(str(dest), include_ignored=True).segments), 2)
            expected = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.glob("*.srt")}
            state, state_file = ProjectTranslationState.load(str(raw), str(video))
            self.assertEqual(state.reviewed_output_for(raw), dest.resolve())
            state_bytes = state_file.read_bytes()

            config.subtitle_layout = "译文在上"
            ASRData([ASRDataSeg("hello", 0, 1000, "新译文"), hidden]).to_srt("译文在上", str(draft))
            from app.core.subtitle_processor import translation_state
            save_json = translation_state.atomic_write_json

            def fail_state(path, *args, **kwargs):
                if Path(path) == state_file:
                    raise OSError("cannot commit state")
                return save_json(path, *args, **kwargs)

            with patch.object(translation_state, "atomic_write_json", side_effect=fail_state), \
                    self.assertRaisesRegex(OSError, "cannot commit state"):
                publish(task, str(video), str(draft), subtitle_config=config)
            self.assertEqual(state_file.read_bytes(), state_bytes)
            for path, snapshot in expected.items():
                self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), snapshot)
                self.assertEqual(len(ASRData.from_subtitle_file(str(path), include_ignored=True).segments), 2)

            # A downloaded subtitle beside its video must survive publishing the reviewed translation.
            task.source_subtitle_path = str(dest)
            original = dest.read_bytes()
            delivery = Path(publish(task, str(video), str(draft), subtitle_config=config))
            self.assertNotEqual(delivery, dest)
            self.assertEqual(dest.read_bytes(), original)

    def test_soft_subtitle_with_review_stages_in_workdir_and_publishes_only_on_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            video_dir = root / "videos"
            video_dir.mkdir(parents=True)
            video = video_dir / "demo.mp4"
            video.write_bytes(b"video-content-soft-publish")
            existing_srt = video_dir / "demo.srt"
            existing_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n原有的正式字幕\n", encoding="utf-8")

            cfg.set(cfg.work_dir, str(work_dir), save=False)
            cfg.set(cfg.soft_subtitle, True, save=False)
            cfg.set(cfg.review_before_synthesis, True, save=False)
            cfg.set(cfg.need_translate, True, save=False)
            cfg.set(cfg.need_split, False, save=False)
            cfg.set(cfg.need_optimize, False, save=False)
            cfg.set(cfg.export_all_layouts, False, save=False)

            trans_task = TaskFactory.create_transcribe_task(str(video), need_next_task=True)
            raw_srt = Path(trans_task.output_path)
            raw_srt.parent.mkdir(parents=True, exist_ok=True)
            ASRData([
                ASRDataSeg("おはよう", 0, 1200),
                ASRDataSeg("ありがとう", 1500, 2800),
            ]).to_srt(save_path=str(raw_srt))

            sub_task = TaskFactory.create_subtitle_task(str(raw_srt), str(video), need_next_task=True)
            self.assertTrue(sub_task.stage_for_review)
            self.assertNotEqual(Path(sub_task.output_path).resolve(), existing_srt.resolve())
            self.assertEqual(Path(sub_task.output_path).parent.resolve(), raw_srt.parent.resolve())

            # Simulate 1 line translated, 1 line missing translation
            class _PartialTranslator:
                def __init__(self, *args, **kwargs):
                    self.skipped_rows = [{"row_key": "2", "stage": "translate", "reason": "mock timeout"}]

                def translate_subtitle(self, data: ASRData) -> ASRData:
                    data.segments[0].translated_text = "早安"
                    data.segments[0].translation_language = TargetLanguageEnum.CHINESE_SIMPLIFIED.value
                    return data

                def stop(self):
                    pass

            class _FakeFactory:
                @staticmethod
                def create_translator(*args, **kwargs):
                    return _PartialTranslator()

            sub_task.subtitle_config.translator_service = TranslatorServiceEnum.OPENAI
            sub_task.subtitle_config.llm_model = "mock-model"
            sub_task.subtitle_config.base_url = "https://example.invalid/v1"
            sub_task.subtitle_config.api_key = "sk-mock"
            runner = SubtitlePipelineRunner(
                deps=PipelineDeps(
                    translator_factory=_FakeFactory,
                    setup_api_config_fn=lambda: sub_task.subtitle_config,
                    hallucination_enabled=False,
                )
            )
            result = runner.run(sub_task)
            self.assertEqual(result.untranslated_rows, ["2"])
            self.assertTrue(Path(sub_task.output_path).is_file())
            # Critical invariant: existing SRT beside video is STILL untouched!
            self.assertIn("原有的正式字幕", existing_srt.read_text(encoding="utf-8"))

            # Enter SubtitleReviewInterface: intermediate Ctrl+S saves to work dir, still not clobbering video SRT
            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                self._widgets.append(home)
                review = home.subtitle_review_interface
                self.assertTrue(review.load_subtitle_file(str(raw_srt), task=sub_task, video_path=str(video)))
                review.workspace.pending_synthesis = (str(video), sub_task.output_path)
                self.assertTrue(review.edit_service.update_translation(1, "谢谢"))
                saved_mid = review.save_current_subtitle(notify=False)
                self.assertEqual(Path(saved_mid).resolve(), Path(sub_task.output_path).resolve())
                self.assertIn("原有的正式字幕", existing_srt.read_text(encoding="utf-8"))

                # Only clicking "确认字幕并完成" publishes the reviewed SRT beside the video
                with patch("app.view.subtitle_review_interface.InfoBar.success"):
                    review.confirm_and_proceed_to_synthesis()
                self.assertIn("原有的正式字幕", existing_srt.read_text(encoding="utf-8"))
                published = video_dir / "demo (2).srt"
                self.assertEqual(Path(review.workspace.publish_output_path), published)
                self.assertEqual(Path(sub_task.output_path), published)
                published_text = published.read_text(encoding="utf-8")
                self.assertIn("早安", published_text)
                self.assertIn("谢谢", published_text)


class DraftSaveFailureProtectionTests(_IsolatedAuditCase):
    def test_project_switch_aborts_and_preserves_edits_when_draft_dir_unwritable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt_a = root / "a.srt"
            srt_b = root / "b.srt"
            ASRData([ASRDataSeg("A原句", 0, 1000, "A旧译文")]).to_srt(save_path=str(srt_a))
            ASRData([ASRDataSeg("B原句", 0, 1000, "B旧译文")]).to_srt(save_path=str(srt_b))

            review = SubtitleReviewInterface()
            self._widgets.append(review)
            self.assertTrue(review.load_subtitle_file(str(srt_a)))
            self.assertTrue(review.edit_service.update_translation(0, "A修改后的新译文"))
            self.assertTrue(review.workspace.dirty)

            # Simulate unwritable draft directory during project switch
            with (
                patch("app.application.project_service.atomic_write_json", side_effect=PermissionError("draft dir read-only")),
                patch("app.view.subtitle_review_interface.InfoBar.error") as err_bar,
            ):
                loaded_b = review.load_subtitle_file(str(srt_b))

            self.assertFalse(loaded_b)
            err_bar.assert_called_once()
            # Current workspace MUST still hold Project A with unsaved edits intact
            self.assertEqual(review.workspace.subtitle_path, str(srt_a))
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "A修改后的新译文")
            self.assertTrue(review.workspace.dirty)

            # Direct service call raises DraftSaveError explicitly
            with patch("app.application.project_service.atomic_write_json", side_effect=PermissionError("read-only")):
                with self.assertRaises(DraftSaveError):
                    review.project_service.load_subtitle_project(str(srt_b))


class WorkDirIsolationAndDownloadedSubTests(_IsolatedAuditCase):
    def test_same_named_videos_use_distinct_work_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            cfg.set(cfg.work_dir, str(work_dir), save=False)
            dir_a = root / "A"
            dir_b = root / "B"
            dir_a.mkdir()
            dir_b.mkdir()
            vid_a = dir_a / "01.mp4"
            vid_b = dir_b / "01.mp4"
            # Even with identical content bytes, distinct paths must never collide
            vid_a.write_bytes(b"same-bytes")
            vid_b.write_bytes(b"same-bytes")

            task_a = TaskFactory.create_transcribe_task(str(vid_a), need_next_task=True)
            task_b = TaskFactory.create_transcribe_task(str(vid_b), need_next_task=True)
            self.assertNotEqual(Path(task_a.output_path).resolve(), Path(task_b.output_path).resolve())
            self.assertEqual(Path(task_a.output_path).name, "01.raw.srt")
            self.assertEqual(Path(task_b.output_path).name, "01.raw.srt")
            # Re-creating for the same video is deterministic
            task_a2 = TaskFactory.create_transcribe_task(str(vid_a), need_next_task=True)
            self.assertEqual(task_a.output_path, task_a2.output_path)

    def test_local_video_ignores_stray_downloaded_subtitle_and_explicit_binding_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.set(cfg.work_dir, str(root / "work"), save=False)
            video = root / "episode.mp4"
            video.write_bytes(b"episode-media")
            stray_dir = root / "subtitle"
            stray_dir.mkdir()
            stray_sub = stray_dir / "【下载字幕】other_video.srt"
            ASRData([ASRDataSeg("other movie", 0, 1000)]).to_srt(save_path=str(stray_sub))

            # 1. Local video without explicit downloaded_subtitle_path MUST transcribe, NOT skip!
            local_task = TaskFactory.create_transcribe_task(str(video), need_next_task=True)
            expected_raw = local_task.output_path
            worker = TranscriptThread(local_task)
            transcribed = []
            with (
                patch("app.thread.transcript_thread.video2audio", return_value=True),
                patch(
                    "app.thread.transcript_thread.transcribe",
                    side_effect=lambda *a, **kw: transcribed.append(a) or ASRData([ASRDataSeg("real audio", 0, 1000)]),
                ),
            ):
                worker.run()
            self.assertEqual(len(transcribed), 1)
            self.assertEqual(local_task.output_path, expected_raw)
            self.assertIn("real audio", Path(expected_raw).read_text(encoding="utf-8"))

            # 2. Explicit downloaded_subtitle_path (from VideoDownloadThread) IS reused accurately
            exact_sub = stray_dir / "【下载字幕】exact.vtt"
            exact_sub.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nhello\n", encoding="utf-8")
            dl_task = TaskFactory.create_transcribe_task(
                str(video), need_next_task=True, downloaded_subtitle_path=str(exact_sub)
            )
            finished = []
            worker2 = TranscriptThread(dl_task)
            worker2.finished.connect(finished.append)
            with patch("app.thread.transcript_thread.transcribe") as mock_tr:
                worker2.run()
                mock_tr.assert_not_called()
            self.assertEqual(len(finished), 1)
            self.assertEqual(dl_task.output_path, str(exact_sub))


class TranscriptionRetryPreservationTests(_IsolatedAuditCase):
    def test_retry_after_full_workflow_failure_keeps_output_path_and_need_next_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.set(cfg.work_dir, str(root / "work"), save=False)
            video = root / "clip.mp4"
            video.write_bytes(b"clip-bytes")

            page = TranscriptionInterface()
            self._widgets.append(page)
            orig_task = TaskFactory.create_transcribe_task(str(video), need_next_task=True)
            orig_output = orig_task.output_path
            page.task = orig_task
            page.video_info_card.set_task(orig_task)
            page.video_info_card.video_info = SimpleNamespace(file_path=str(video))

            # Failure sets retry state
            with patch("app.view.transcription_interface.InfoBar.error"):
                page.video_info_card.on_transcript_error("mock asr failure")
            self.assertEqual(page.video_info_card.start_button.text(), "重新转录")

            # Clicking retry preserves need_next_task=True and original work-dir output path
            created_threads = []
            with patch("app.view.transcription_interface.TranscriptThread") as mock_thread_cls:
                mock_thread = mock_thread_cls.return_value
                page.video_info_card.on_start_button_clicked()
                created_threads.append(mock_thread_cls.call_args.args[0])

            retried_task = created_threads[0]
            self.assertTrue(retried_task.need_next_task)
            self.assertEqual(retried_task.output_path, orig_output)

            # Finishing retried task emits TranscriptionInterface.finished to advance to translation
            forwarded = []
            page.finished.connect(lambda sub, vid: forwarded.append((sub, vid)))
            with patch("app.view.transcription_interface.InfoBar.success"):
                page.video_info_card.on_transcript_finished(retried_task)
            self.assertEqual(forwarded, [(orig_output, str(video))])


class ProjectTargetLanguagePersistenceTests(_IsolatedAuditCase):
    def test_resume_last_session_and_retranslate_preserve_project_target_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session_file = root / "last_session.json"
            sub_dir = root / "proj" / "subtitle"
            sub_dir.mkdir(parents=True)
            srt = sub_dir / "ep.srt"
            video = root / "ep.mp4"
            video.write_bytes(b"lang-test-video")
            ASRData([
                ASRDataSeg("おはよう", 0, 1200, "Good morning"),
                ASRDataSeg("おやすみ", 1500, 2800, ""),
            ]).to_srt(save_path=str(srt))

            cfg.set(cfg.target_language, TargetLanguageEnum.ENGLISH, save=False)
            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", session_file):
                home1 = HomeInterface()
                self._widgets.append(home1)
                self.assertTrue(home1.subtitle_review_interface.load_subtitle_file(str(srt), video_path=str(video)))
                home1.open_subtitle_review()
                home1.subtitle_review_interface.save_current_subtitle(notify=False)

                # Confirm persisted in both ProjectTranslationState and last_session.json
                state, _ = ProjectTranslationState.load(str(srt), str(video))
                self.assertEqual(state.target_language, TargetLanguageEnum.ENGLISH.value)

                # User switches global target language to Simplified Chinese
                cfg.set(cfg.target_language, TargetLanguageEnum.CHINESE_SIMPLIFIED, save=False)

                # Reopen app and click "继续上次审校"
                home2 = HomeInterface()
                self._widgets.append(home2)
                home2.task_creation_interface.resume_button.click()
                ws = home2.subtitle_workspace
                self.assertEqual(ws.effective_target_language(), TargetLanguageEnum.ENGLISH.value)
                self.assertEqual(
                    home2.subtitle_review_interface._agent_target_language(),
                    TargetLanguageEnum.ENGLISH.value,
                )

                # Retranslating row 2 MUST use English (project language), NOT Chinese!
                worker = RetranslateRowsThread.for_workspace(ws, [1], str(video))
                self.assertEqual(worker.subtitle_config.target_language, TargetLanguageEnum.ENGLISH.value)


class BatchReviewPauseAndPerRowTypeTests(_IsolatedAuditCase):
    def test_resume_keeps_review_rows_when_subtitles_cannot_be_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "review.mp4"
            video.write_bytes(b"review media")
            sub = video.with_suffix(".srt")
            worker = BatchProcessThread()
            task = BatchTask(str(video), BatchTaskType.FULL_PROCESS, review_before_synthesis=True)
            task.source_subtitle_path = task.subtitle_output_path = str(sub)
            task.subtitle_config = SubtitleConfig(need_translate=True, subtitle_layout="译文在上")
            task.status = BatchTaskStatus.NEEDS_REVIEW
            task.synthesis_only = True
            task.untranslated_rows = ["1"]
            worker.current_tasks[str(video)] = task
            with patch.object(worker, "isRunning", return_value=True):
                for content in (None, b"\xff\xff\xff", b"not a subtitle"):
                    if content is not None:
                        sub.write_bytes(content)
                    for force in (False, True):
                        with self.subTest(content=content, force=force):
                            self.assertFalse(worker.resume_synthesis(str(video), force=force))
                            self.assertEqual(task.untranslated_rows, ["1"])
                            self.assertTrue(worker.task_queue.empty())
                            self.assertIn("字幕", task.error_message)

                ASRData([ASRDataSeg("hello", 0, 1000, "你好")]).to_srt(save_path=str(sub), layout="译文在上")
                self.assertTrue(worker.resume_synthesis(str(video)))
                sub.write_text("damaged after enqueue", encoding="utf-8")
                with patch.object(worker, "_start_full_process_synthesis") as synth:
                    worker._process_task(worker.task_queue.get_nowait())
                    synth.assert_not_called()
                self.assertEqual(task.status, BatchTaskStatus.FAILED)
                self.assertEqual(task.untranslated_rows, ["1"])

    def test_batch_full_process_pauses_at_needs_review_on_missing_translation_and_resumes_synthesis_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "ep01.mp4"
            video.write_bytes(b"batch-video-1")
            ass = root / "ep01.ass"
            ASRData([
                ASRDataSeg("line1", 0, 1000, "第一行"),
                ASRDataSeg("line2", 1200, 2200, ""),
            ]).to_ass(None, "译文在上", str(ass))

            cfg.set(cfg.review_before_synthesis, True, save=False)
            cfg.set(cfg.soft_subtitle, False, save=False)
            cfg.set(cfg.need_video, True, save=False)

            worker = BatchProcessThread()
            task = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
            task.status = BatchTaskStatus.RUNNING
            task.source_subtitle_path = str(ass)
            task.current_thread = SimpleNamespace(untranslated_rows=["2"])
            worker.current_tasks[task.file_path] = task

            needs_review_events = []
            worker.task_needs_review.connect(lambda p, n: needs_review_events.append((p, n)))
            sub_cfg = SubtitleConfig(need_translate=True, target_language=TargetLanguageEnum.CHINESE_SIMPLIFIED.value)

            with patch("app.thread.batch_process_thread.VideoSynthesisThread") as mock_synth:
                worker.on_full_process_subtitle_finished(
                    task, str(video), str(ass), subtitle_config=sub_cfg
                )
                mock_synth.assert_not_called()

            self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
            self.assertTrue(task.synthesis_only)
            self.assertEqual(needs_review_events, [(str(video), 1)])

            # Resuming BEFORE filling the missing translation MUST be blocked!
            with (
                patch.object(worker, "isRunning", return_value=True),
                patch("app.thread.batch_process_thread.VideoSynthesisThread") as mock_synth,
            ):
                self.assertFalse(worker.resume_synthesis(str(video)))
                mock_synth.assert_not_called()
            self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)

            # Now genuinely fill row 2's translation in the saved subtitle
            ASRData([
                ASRDataSeg("line1", 0, 1000, "第一行"),
                ASRDataSeg("line2", 1200, 2200, "第二行"),
            ]).to_ass(None, "译文在上", str(ass))

            # After user fixes missing line and resumes, ONLY VideoSynthesisThread runs (no transcribe/translate)
            with (
                patch.object(worker, "isRunning", return_value=True),
                patch("app.thread.batch_process_thread.TranscriptThread") as mock_tr,
                patch("app.thread.batch_process_thread.SubtitleThread") as mock_sub,
                patch("app.thread.batch_process_thread.VideoSynthesisThread") as mock_synth,
            ):
                self.assertTrue(worker.resume_synthesis(str(video)))
                queued = worker.task_queue.get_nowait()
                worker._process_task(queued)
                mock_tr.assert_not_called()
                mock_sub.assert_not_called()
                mock_synth.assert_called_once()
                mock_synth.return_value.start.assert_called_once()

    def test_switching_batch_task_type_keeps_existing_tasks_and_binds_type_per_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1 = root / "v1.mp4"
            v2 = root / "v2.mp4"
            s1 = root / "s1.srt"
            v1.write_bytes(b"v1")
            v2.write_bytes(b"v2")
            ASRData([ASRDataSeg("hello", 0, 1000)]).to_srt(save_path=str(s1))

            page = BatchProcessInterface()
            self._widgets.append(page)

            # Add v1 as FULL_PROCESS and mark it running
            page.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
            page.add_files([str(v1)])
            running_task = BatchTask(str(v1), BatchTaskType.FULL_PROCESS)
            running_task.status = BatchTaskStatus.RUNNING
            page.batch_thread.current_tasks[str(v1)] = running_task
            page.update_task_progress(str(v1), 30, str(BatchTaskStatus.RUNNING))

            # Switch dropdown to TRANSCRIBE -> v1 must NOT be cancelled or removed!
            page.task_type_combo.setCurrentText(str(BatchTaskType.TRANSCRIBE))
            self.assertEqual(page.task_table.rowCount(), 1)
            self.assertFalse(running_task.cancelled)
            self.assertIn(str(v1), page.batch_thread.current_tasks)
            page.add_files([str(v2)])

            # Switch dropdown to SUBTITLE and add s1 -> all 3 rows kept with distinct bound types!
            page.task_type_combo.setCurrentText(str(BatchTaskType.SUBTITLE))
            page.add_files([str(s1)])
            self.assertEqual(page.task_table.rowCount(), 3)
            self.assertEqual(page._row_task_type(0), BatchTaskType.FULL_PROCESS)
            self.assertEqual(page._row_task_type(1), BatchTaskType.TRANSCRIBE)
            self.assertEqual(page._row_task_type(2), BatchTaskType.SUBTITLE)

            # Starting waiting tasks submits each with its OWN bound BatchTaskType
            submitted = []
            with (
                patch.object(page.batch_thread, "add_task", side_effect=lambda t: submitted.append((t.file_path, t.task_type)) or True),
                patch("app.view.batch_process_interface.InfoBar.success"),
            ):
                page.start_all_tasks()
            self.assertEqual(
                submitted,
                [
                    (str(v2), BatchTaskType.TRANSCRIBE),
                    (str(s1), BatchTaskType.SUBTITLE),
                ],
            )


class HomeInputRoutingAndAudioOnlyTests(_IsolatedAuditCase):
    def test_home_routes_existing_srt_directly_to_translation_or_review_without_transcription(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_srt = root / "untranslated.srt"
            done_srt = root / "translated.srt"
            ASRData([ASRDataSeg("おはよう", 0, 1200)]).to_srt(save_path=str(raw_srt))
            ASRData([ASRDataSeg("おはよう", 0, 1200, "早安")]).to_srt(save_path=str(done_srt))

            cfg.set(cfg.transcribe_model, TranscribeModelEnum.FASTER_WHISPER, save=False)
            cfg.set(cfg.need_translate, True, save=False)

            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                self._widgets.append(home)
                tc = home.task_creation_interface

                # 1. Untranslated SRT -> SubtitleInterface (no language dialog, no transcription!)
                tc.search_input.setText(str(raw_srt))
                with (
                    patch.object(tc, "show_language_settings") as lang_dlg,
                    patch.object(home, "switch_to_transcription") as to_transcribe,
                ):
                    tc.process()
                    lang_dlg.assert_not_called()
                    to_transcribe.assert_not_called()
                self.assertIs(home.stackedWidget.currentWidget(), home.subtitle_optimization_interface)
                self.assertEqual(home.subtitle_workspace.subtitle_path, str(raw_srt))

                # 2. Bilingual translated SRT -> SubtitleReviewInterface directly
                tc.search_input.setText(str(done_srt))
                with patch.object(tc, "show_language_settings") as lang_dlg:
                    tc.process()
                    lang_dlg.assert_not_called()
                self.assertIs(home.stackedWidget.currentWidget(), home.subtitle_review_interface)
                self.assertEqual(home.subtitle_workspace.subtitle_path, str(done_srt))

    def test_pure_audio_defaults_to_subtitle_delivery_and_ffmpeg_rejects_audio_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.set(cfg.work_dir, str(root / "work"), save=False)
            cfg.set(cfg.soft_subtitle, False, save=False)  # Global hard-subtitle ON!
            cfg.set(cfg.need_video, True, save=False)
            cfg.set(cfg.review_before_synthesis, True, save=False)

            wav = root / "podcast.wav"
            wav.write_bytes(b"RIFF....WAVEfmt ")
            self.assertTrue(is_audio_only_media(str(wav)))

            trans_task = TaskFactory.create_transcribe_task(str(wav), need_next_task=True)
            raw_srt = Path(trans_task.output_path)
            raw_srt.parent.mkdir(parents=True, exist_ok=True)
            ASRData([ASRDataSeg("hello", 0, 1200, "你好")]).to_srt(save_path=str(raw_srt))

            # SubtitleTask for WAV outputs clean .srt (staged for review), NOT .ass
            sub_task = TaskFactory.create_subtitle_task(str(raw_srt), str(wav), need_next_task=True)
            self.assertTrue(sub_task.output_path.endswith(".srt"))
            self.assertTrue(sub_task.stage_for_review)

            # SynthesisTask for WAV disables video rendering cleanly
            synth_task = TaskFactory.create_synthesis_task(str(wav), str(raw_srt), need_next_task=True)
            self.assertFalse(synth_task.synthesis_config.should_render_video)
            self.assertIsNone(synth_task.output_path)

            # Review confirm for WAV finishes in-place and publishes podcast.srt without entering synthesis
            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                self._widgets.append(home)
                review = home.subtitle_review_interface
                self.assertTrue(review.load_subtitle_file(str(raw_srt), task=sub_task, video_path=str(wav)))
                review.workspace.pending_synthesis = (str(wav), sub_task.output_path)
                review._refresh_confirm_action_text()
                self.assertEqual(review.confirm_synthesis_btn.text(), "确认字幕并完成")
                home.open_subtitle_review()
                with patch("app.view.subtitle_review_interface.InfoBar.success"):
                    review.confirm_and_proceed_to_synthesis()
                self.assertIs(home.stackedWidget.currentWidget(), review)
                self.assertTrue((root / "podcast.srt").is_file())

            # Direct add_subtitles() on WAV fails fast with a clear message before invoking FFmpeg
            with patch("app.core.utils.video_utils.start_process") as mock_ffmpeg:
                with self.assertRaisesRegex(ValueError, "纯音频"):
                    add_subtitles(str(wav), str(root / "podcast.srt"), str(root / "out.mp4"))
                mock_ffmpeg.assert_not_called()


class SecondPassAuditFixesTests(_IsolatedAuditCase):
    def test_resume_external_srt_and_downloaded_vtt_never_overwrite_source_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session_file = root / "last_session.json"
            cfg.set(cfg.soft_subtitle, True, save=False)
            cfg.set(cfg.review_before_synthesis, True, save=False)
            cfg.set(cfg.need_translate, True, save=False)
            cfg.set(cfg.need_split, False, save=False)
            cfg.set(cfg.need_optimize, False, save=False)
            cfg.set(cfg.export_all_layouts, False, save=False)

            # Part A: external.srt -> external-字幕.srt
            ext_srt = root / "external.srt"
            ASRData([ASRDataSeg("おはよう", 0, 1200)]).to_srt(save_path=str(ext_srt))
            ext_orig_bytes = ext_srt.read_bytes()
            ext_task = TaskFactory.create_subtitle_task(str(ext_srt))
            ext_out = Path(ext_task.output_path)
            self.assertEqual(ext_out.name, "external-字幕.srt")

            class _SimpleTranslator:
                def __init__(self, *a, **kw):
                    self.skipped_rows = []

                def translate_subtitle(self, data: ASRData) -> ASRData:
                    for seg in data.segments:
                        seg.translated_text = "早安"
                        seg.translation_language = TargetLanguageEnum.CHINESE_SIMPLIFIED.value
                    return data

                def stop(self):
                    pass

            class _FakeFactory:
                @staticmethod
                def create_translator(*a, **kw):
                    return _SimpleTranslator()

            ext_task.subtitle_config.translator_service = TranslatorServiceEnum.OPENAI
            ext_task.subtitle_config.llm_model = "mock"
            ext_task.subtitle_config.base_url = "https://example.invalid/v1"
            ext_task.subtitle_config.api_key = "sk-mock"
            SubtitlePipelineRunner(
                deps=PipelineDeps(
                    translator_factory=_FakeFactory,
                    setup_api_config_fn=lambda: ext_task.subtitle_config,
                    hallucination_enabled=False,
                )
            ).run(ext_task)
            self.assertEqual(ext_srt.read_bytes(), ext_orig_bytes)
            self.assertTrue(ext_out.is_file())

            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", session_file):
                home1 = HomeInterface()
                self._widgets.append(home1)
                self.assertTrue(home1.subtitle_review_interface.load_subtitle_file(str(ext_srt), task=ext_task))
                home1.open_subtitle_review()

                home2 = HomeInterface()
                self._widgets.append(home2)
                home2.task_creation_interface.resume_button.click()
                self.assertTrue(home2.subtitle_workspace.edit_service.update_translation(0, "早上好"))
                with patch("app.view.subtitle_review_interface.InfoBar.success"):
                    home2.subtitle_review_interface.confirm_and_proceed_to_synthesis()

            self.assertEqual(ext_srt.read_bytes(), ext_orig_bytes)
            self.assertIn("早上好", ext_out.read_text(encoding="utf-8"))

            # Part B: downloaded 【下载字幕】.vtt + video.mp4 -> video.srt (never mutates .vtt)
            dl_dir = root / "dl_proj"
            sub_dir = dl_dir / "subtitle"
            sub_dir.mkdir(parents=True)
            video = dl_dir / "clip.mp4"
            video.write_bytes(b"downloaded-video-bytes-12345")
            vtt = sub_dir / "【下载字幕】en.vtt"
            vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nHello world\n", encoding="utf-8")
            vtt_orig_bytes = vtt.read_bytes()

            dl_task = TaskFactory.create_subtitle_task(str(vtt), video_path=str(video), need_next_task=True)
            dl_task.subtitle_config.translator_service = TranslatorServiceEnum.OPENAI
            dl_task.subtitle_config.llm_model = "mock"
            dl_task.subtitle_config.base_url = "https://example.invalid/v1"
            dl_task.subtitle_config.api_key = "sk-mock"
            SubtitlePipelineRunner(
                deps=PipelineDeps(
                    translator_factory=_FakeFactory,
                    setup_api_config_fn=lambda: dl_task.subtitle_config,
                    hallucination_enabled=False,
                )
            ).run(dl_task)

            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", session_file):
                home3 = HomeInterface()
                self._widgets.append(home3)
                self.assertTrue(
                    home3.subtitle_review_interface.load_subtitle_file(str(vtt), task=dl_task, video_path=str(video))
                )
                home3.subtitle_workspace.pending_synthesis = (str(video), dl_task.output_path)
                home3.open_subtitle_review()

                home4 = HomeInterface()
                self._widgets.append(home4)
                home4.task_creation_interface.resume_button.click()
                self.assertTrue(home4.subtitle_workspace.edit_service.update_translation(0, "你好世界"))
                with patch("app.view.subtitle_review_interface.InfoBar.success"):
                    home4.subtitle_review_interface.confirm_and_proceed_to_synthesis()

            self.assertEqual(vtt.read_bytes(), vtt_orig_bytes)
            expected_video_srt = video.parent / "clip.srt"
            self.assertTrue(expected_video_srt.is_file())
            self.assertIn("你好世界", expected_video_srt.read_text(encoding="utf-8"))

    def test_batch_review_roundtrip_runs_single_synthesis_and_syncs_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "ep" / "subtitle"
            sub_dir.mkdir(parents=True)
            video = root / "ep.mp4"
            video.write_bytes(b"batch-roundtrip-vid")
            raw_srt = sub_dir / "ep.raw.srt"
            ass = sub_dir / "ep.ass"
            raw_segs = [
                ASRDataSeg("line1", 0, 1000, "", segment_id="seg-r1"),
                ASRDataSeg("line2", 1200, 2200, "", segment_id="seg-r2"),
            ]
            ASRData(raw_segs).to_srt(save_path=str(raw_srt))
            ass_segs = [
                ASRDataSeg("line1", 0, 1000, "第一行", segment_id="seg-r1"),
                ASRDataSeg("line2", 1200, 2200, "", segment_id="seg-r2"),
            ]
            ass_segs[0].translation_language = TargetLanguageEnum.CHINESE_SIMPLIFIED.value
            ASRData(ass_segs).to_ass(None, "译文在上", str(ass))
            st, st_path = ProjectTranslationState.load(str(raw_srt), str(video))
            st.sync_from_segments(ass_segs, action="translate")
            st.record_reviewed_subtitle(raw_srt, ass, ["seg-r1", "seg-r2"])
            st.save(st_path)

            cfg.set(cfg.review_before_synthesis, True, save=False)
            cfg.set(cfg.soft_subtitle, False, save=False)
            cfg.set(cfg.need_video, True, save=False)

            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                batch_ui = BatchProcessInterface()
                self._widgets.extend([home, batch_ui])

                batch_ui.add_files([str(video)])
                bt = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
                bt.status = BatchTaskStatus.NEEDS_REVIEW
                bt.source_subtitle_path = str(raw_srt)
                bt.subtitle_output_path = str(ass)
                bt.subtitle_config = SubtitleConfig(
                    need_translate=True,
                    subtitle_layout="译文在上",
                    target_language=TargetLanguageEnum.CHINESE_SIMPLIFIED.value,
                )
                bt.synthesis_config = SynthesisConfig(need_video=True, soft_subtitle=False)
                bt.untranslated_rows = ["2"]
                bt.synthesis_only = True
                batch_ui.batch_thread.current_tasks[str(video)] = bt
                batch_ui.on_task_needs_review(str(video), 1)

                switched = []
                fake_win = SimpleNamespace(
                    homeInterface=home,
                    batchProcessInterface=batch_ui,
                    switchTo=lambda iface: switched.append(iface),
                )
                home.subtitle_review_interface.batch_review_confirmed.connect(
                    lambda path: MainWindow._on_batch_review_confirmed(fake_win, path)
                )

                # Batch defaults and subsequent edits must not alter the global layout.
                cfg.set(cfg.subtitle_layout, "仅原文", save=False)
                MainWindow._open_batch_item_in_review(fake_win, str(raw_srt), str(video))
                self.assertEqual(cfg.subtitle_layout.value, "仅原文")
                self.assertEqual(home.subtitle_workspace.project_service.delivery_layout, "译文在上")
                home.subtitle_review_interface._set_delivery_layout("原文在上")
                self.assertEqual(home.subtitle_optimization_interface.layout_button.text(), "原文在上")
                self.assertEqual(cfg.subtitle_layout.value, "仅原文")
                self.assertEqual(
                    home.subtitle_review_interface.confirm_synthesis_btn.text(),
                    "保存并继续此批量任务",
                )
                # Fill missing row 2 in review
                self.assertTrue(home.subtitle_workspace.edit_service.update_translation(1, "第二行"))

                with (
                    patch.object(home.video_synthesis_interface, "process") as standalone_synth,
                    patch.object(batch_ui.batch_thread, "isRunning", return_value=True),
                    patch("app.view.batch_process_interface.InfoBar.success"),
                ):
                    home.subtitle_review_interface.confirm_and_proceed_to_synthesis()
                    standalone_synth.assert_not_called()

                self.assertEqual(bt.subtitle_config.subtitle_layout, "原文在上")
                self.assertEqual(home.subtitle_workspace.project_service.delivery_layout, "仅原文")
                # Queue switched back to WAITING (synthesis_only) without duplicate standalone synthesis
                self.assertIn(batch_ui, switched)
                self.assertEqual(bt.status, BatchTaskStatus.WAITING)
                self.assertTrue(bt.synthesis_only)

    def test_concurrent_url_downloads_pair_each_video_with_its_own_subtitle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vid_a = root / "A.mp4"
            vid_b = root / "B.mp4"
            sub_b = root / "B.vtt"
            vid_a.write_bytes(b"a")
            vid_b.write_bytes(b"b")
            sub_b.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nB sub\n", encoding="utf-8")

            home = HomeInterface()
            self._widgets.append(home)
            tc = home.task_creation_interface

            threads = []
            with (
                patch("app.view.task_creation_interface.VideoDownloadThread.start"),
                patch("app.view.task_creation_interface.InfoBar.info"),
                patch("app.view.task_creation_interface.InfoBar.warning"),
            ):
                tc._process_url("https://example.com/a")
                threads.append(tc.video_download_thread)
                tc._process_url("https://example.com/b")
                threads.append(tc.video_download_thread)

            emitted = []
            with (
                patch.object(tc, "finished"),
                patch("app.view.task_creation_interface.InfoBar.success"),
            ):
                # B finishes first with B.vtt, A finishes second with NO subtitle
                threads[1].download_finished.emit(str(vid_b), str(sub_b))
                threads[0].download_finished.emit(str(vid_a), "")
                emitted.append((tc.consume_downloaded_subtitle(str(vid_b)), tc.consume_downloaded_subtitle(str(vid_a))))

            self.assertEqual(emitted, [(str(sub_b), None)])

    def test_legacy_work_dir_reconnected_by_media_identity_while_other_same_named_video_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            cfg.set(cfg.work_dir, str(work_dir), save=False)
            dir_a = root / "A"
            dir_b = root / "B"
            dir_a.mkdir()
            dir_b.mkdir()
            vid_a = dir_a / "SPSF-93.mp4"
            vid_b = dir_b / "SPSF-93.mp4"
            vid_a.write_bytes(b"original-video-A-unique-content")
            vid_b.write_bytes(b"different-video-B-unique-content")

            # Seed legacy work-dir/SPSF-93 with a frozen translation for vid_a
            legacy_sub_dir = work_dir / "SPSF-93" / "subtitle"
            legacy_sub_dir.mkdir(parents=True)
            legacy_raw = legacy_sub_dir / "SPSF-93.raw.srt"
            seg = ASRDataSeg("元の台詞", 0, 1200, "人工冻结译文", segment_id="seg-frozen-1")
            seg.review_status = "frozen"
            ASRData([seg]).to_srt(save_path=str(legacy_raw))
            state, state_path = ProjectTranslationState.load(str(legacy_raw), str(vid_a))
            state.sync_from_segments([seg], freeze_all=True, action="confirm_freeze")
            state.save(state_path)

            # Re-running vid_a reconnects to legacy work-dir/SPSF-93 and preserves frozen translation!
            task_a = TaskFactory.create_transcribe_task(str(vid_a), need_next_task=True)
            self.assertEqual(Path(task_a.output_path).resolve(), legacy_raw.resolve())
            reloaded_state, _ = ProjectTranslationState.load(task_a.output_path, str(vid_a))
            self.assertEqual(reloaded_state.segments["seg-frozen-1"]["review_status"], "frozen")

            # Running different vid_b with same name gets an isolated hashed work-dir!
            task_b = TaskFactory.create_transcribe_task(str(vid_b), need_next_task=True)
            self.assertNotEqual(Path(task_b.output_path).parent.resolve(), legacy_sub_dir.resolve())
            self.assertTrue(Path(task_b.output_path).parent.parent.name.startswith("SPSF-93-"))

    def test_manual_edit_of_empty_translation_uses_project_target_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "en_proj.srt"
            ASRData([
                ASRDataSeg("おはよう", 0, 1200, "Good morning"),
                ASRDataSeg("おやすみ", 1500, 2800, ""),
            ]).to_srt(save_path=str(srt))

            cfg.set(cfg.target_language, TargetLanguageEnum.ENGLISH, save=False)
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            self.assertTrue(review.load_subtitle_file(str(srt)))
            review.save_current_subtitle(notify=False)

            # Switch global target language to Simplified Chinese
            cfg.set(cfg.target_language, TargetLanguageEnum.CHINESE_SIMPLIFIED, save=False)

            # Reopen English project and manually fill row 2's empty translation
            review2 = SubtitleReviewInterface()
            self._widgets.append(review2)
            self.assertTrue(review2.load_subtitle_file(str(srt)))
            self.assertTrue(review2.model.setData(review2.model.index(1, 3), "Good night"))
            self.assertEqual(review2.model._data["2"]["translation_language"], TargetLanguageEnum.ENGLISH.value)
            self.assertEqual(review2.model._data["2"]["review_status"], "frozen")

    def test_batch_mode_switch_and_export_all_layouts_preserve_frozen_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "ep" / "subtitle"
            sub_dir.mkdir(parents=True)
            video = root / "ep.mp4"
            video.write_bytes(b"batch-publish-video-xyz")
            raw_srt = sub_dir / "ep.raw.srt"
            ass = sub_dir / "ep.ass"
            seg = ASRDataSeg("おはよう", 0, 1200, "早安", segment_id="seg-b1")
            seg.review_status = "frozen"
            seg.translation_language = TargetLanguageEnum.CHINESE_SIMPLIFIED.value
            ASRData([ASRDataSeg("おはよう", 0, 1200, "", segment_id="seg-b1")]).to_srt(save_path=str(raw_srt))
            ASRData([seg]).to_ass(None, "译文在上", str(ass))
            state, state_path = ProjectTranslationState.load(str(raw_srt), str(video))
            state.sync_from_segments([seg], freeze_all=True, action="confirm_freeze")
            state.save(state_path)

            cfg.set(cfg.export_all_layouts, True, save=False)
            worker = BatchProcessThread()
            bt = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
            bt.status = BatchTaskStatus.RUNNING
            bt.source_subtitle_path = str(raw_srt)
            bt.subtitle_output_path = str(ass)
            bt.subtitle_config = SubtitleConfig(
                need_translate=True,
                subtitle_layout="译文在上",
                export_all_layouts=True,
                target_language=TargetLanguageEnum.CHINESE_SIMPLIFIED.value,
            )
            # Even when publishing an .ass working draft as soft subtitle, it converts to real SRT + exports all layouts
            bt.synthesis_config = SynthesisConfig(need_video=True, soft_subtitle=True)
            worker.current_tasks[str(video)] = bt
            worker._start_full_process_synthesis(bt, str(video), str(ass), subtitle_config=bt.subtitle_config)

            self.assertEqual(bt.status, BatchTaskStatus.COMPLETED)
            published_srt = video.parent / "ep.srt"
            self.assertTrue(published_srt.is_file())
            self.assertIn("早安", published_srt.read_text(encoding="utf-8"))
            for layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
                self.assertTrue((video.parent / f"ep-{layout}.srt").is_file())

            # Reopening the published SRT preserves frozen review status via project link!
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            self.assertTrue(review.load_subtitle_file(str(published_srt), video_path=str(video)))
            self.assertEqual(review.model._data["1"]["review_status"], "frozen")

    def test_audio_only_mp4_detected_by_stream_probe_and_routed_to_srt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.set(cfg.work_dir, str(root / "work"), save=False)
            cfg.set(cfg.soft_subtitle, False, save=False)
            cfg.set(cfg.need_video, True, save=False)
            cfg.set(cfg.review_before_synthesis, True, save=False)

            audio_mp4 = root / "audio_only.mp4"
            audio_mp4.write_bytes(b"\x00" * 512)
            _MEDIA_VIDEO_STREAM_CACHE.clear()

            fake_proc = SimpleNamespace(
                stderr=(
                    "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'audio_only.mp4':\n"
                    "  Duration: 00:00:05.00, start: 0.000000, bitrate: 128 kb/s\n"
                    "  Stream #0:0[0x1]: Audio: aac (LC), 48000 Hz, stereo, fltp, 125 kb/s\n"
                ),
                stdout="",
                returncode=1,
            )
            with patch("app.core.utils.video_utils.subprocess.run", return_value=fake_proc):
                self.assertTrue(is_audio_only_media(str(audio_mp4)))

            raw_srt = root / "work" / "audio_only" / "subtitle" / "audio_only.raw.srt"
            raw_srt.parent.mkdir(parents=True)
            ASRData([ASRDataSeg("hi", 0, 1000)]).to_srt(save_path=str(raw_srt))

            sub_task = TaskFactory.create_subtitle_task(str(raw_srt), str(audio_mp4), need_next_task=True)
            self.assertTrue(sub_task.output_path.endswith(".srt"))
            self.assertTrue(sub_task.stage_for_review)

            synth_task = TaskFactory.create_synthesis_task(str(audio_mp4), str(raw_srt), need_next_task=True)
            self.assertFalse(synth_task.synthesis_config.should_render_video)
            self.assertIsNone(synth_task.output_path)


if __name__ == "__main__":
    unittest.main()
