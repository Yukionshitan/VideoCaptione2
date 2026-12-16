"""Batch delivery must preserve existing files and only publish current translations."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application  # noqa: F401

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, compute_basis_text_hash
from app.core.entities import BatchTaskStatus, BatchTaskType, SubtitleConfig, SynthesisConfig, TranscribeTask
from app.core.subtitle_processor.translation_state import ProjectTranslationState, load_review_subtitle
from app.thread.batch_process_thread import BatchProcessThread, BatchTask


class BatchDeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.video = self.root / "episode.mp4"
        self.video.write_bytes(folder.name.encode())
        self.src = self.root / "work" / "episode.raw.srt"
        self.stage = self.src.with_name("episode.srt")
        self.data = ASRData([ASRDataSeg("雨です", 0, 1000, "下雨了", segment_id="r1")])
        self.data.save(str(self.src), layout="仅原文")
        self.data.save(str(self.stage), layout="原文在上")
        self.task = BatchTask(str(self.video), BatchTaskType.FULL_PROCESS, review_before_synthesis=False)
        self.task.source_subtitle_path = str(self.src)
        self.task.subtitle_output_path = str(self.stage)
        self.task.status = BatchTaskStatus.NEEDS_REVIEW
        self.task.synthesis_only = True
        self.task.subtitle_config = SubtitleConfig(need_translate=True, subtitle_layout="原文在上")
        self.task.synthesis_config = SynthesisConfig(soft_subtitle=True)
        self.worker = BatchProcessThread()
        self.worker.current_tasks[str(self.video)] = self.task

    def set_basis(self, status, basis="雨です"):
        state, path = ProjectTranslationState.load(str(self.src), str(self.video))
        state.sync_from_segments(self.data.segments, freeze_all=True)
        state.segments["r1"].update(basis_status=status, basis_text_hash=compute_basis_text_hash(basis))
        state.save(path)

    def publish(self):
        return Path(self.worker._publish_staged_soft_subtitle(
            self.task, str(self.video), str(self.stage), subtitle_config=self.task.subtitle_config,
        ))

    def test_stale_nonempty_translation_not_bypassed_by_review_switch_or_force(self):
        with patch.object(self.worker, "isRunning", return_value=True):
            for status, basis in (("source_changed", "雨です"), ("mismatch", "雨です"), ("aligned", "雪です")):
                self.set_basis(status, basis)
                for review in (True, False):
                    self.task.review_before_synthesis = review
                    for force in (False, True):
                        with self.subTest(status=status, review=review, force=force):
                            self.assertFalse(self.worker.resume_synthesis(str(self.video), force=force))
                            self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
                            self.assertEqual(self.task.untranslated_rows, ["1"])
                            self.assertTrue(self.worker.task_queue.empty())
            self.task.subtitle_config.subtitle_layout = "仅原文"
            self.assertTrue(self.worker.resume_synthesis(str(self.video)))

    def test_recheck_after_enqueue(self):
        with patch.object(self.worker, "isRunning", return_value=True):
            self.assertTrue(self.worker.resume_synthesis(str(self.video), force=True))
            self.set_basis("source_changed")
            with patch.object(self.worker, "_start_full_process_synthesis") as start:
                self.worker._process_task(self.worker.task_queue.get_nowait())
                start.assert_not_called()
        self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(self.worker.scheduler.active_count(), 0)

    def test_review_disabled_allows_missing_but_ignored_and_original_only_do_not_block(self):
        self.set_basis("source_changed")
        self.task.subtitle_config.subtitle_layout = "仅原文"
        original = self.publish()
        self.assertEqual(original.read_text(encoding="utf8").splitlines()[2:], ["雨です"])
        self.task.subtitle_config.subtitle_layout = "译文在上"
        with self.assertRaisesRegex(ValueError, "重译"):
            self.publish()
        state, path = ProjectTranslationState.load(str(self.src), str(self.video))
        state.segments["r1"]["review_status"] = "ignored"
        state.save(path)
        self.assertEqual(self.worker._find_remaining_untranslated_rows(self.task, str(self.stage)), [])
        ASRData([ASRDataSeg("別の行", 3000, 4000)]).save(str(self.stage))
        self.assertEqual(self.worker._find_remaining_untranslated_rows(self.task, str(self.stage)), ["1"])
        self.assertEqual(self.worker._find_remaining_untranslated_rows(
            self.task, str(self.stage), include_missing=False,
        ), [])

    def test_no_review_batch_routes_stage_before_publishing(self):
        existing = self.video.with_suffix(".srt")
        existing.write_bytes(b"keep me")
        self.addCleanup(cfg.set, cfg.soft_subtitle, cfg.soft_subtitle.value, save=False)
        cfg.set(cfg.soft_subtitle, True, save=False)
        for kind, callback in (
            (BatchTaskType.FULL_PROCESS, self.worker.on_full_process_finished),
            (BatchTaskType.TRANS_SUB, self.worker._on_trans_sub_finished_wrapper),
        ):
            task = BatchTask(str(self.video), kind, review_before_synthesis=False)
            self.worker.current_tasks[str(self.video)] = task
            task.status = BatchTaskStatus.RUNNING
            with (
                self.subTest(kind=kind),
                patch("app.core.task_factory.is_audio_only_media", return_value=False),
                patch.object(self.worker, "_start_worker") as start,
            ):
                callback(task, TranscribeTask(output_path=str(self.src)))
                start.assert_called_once()
                subtitle = start.call_args.args[1].task
                self.assertTrue(subtitle.stage_for_review)
                self.assertEqual(Path(subtitle.output_path).parent, self.stage.parent)
                self.assertFalse(task.review_before_synthesis)
                finish = start.call_args.kwargs
                finish["on_finished"](
                    task, str(self.video), subtitle.output_path, generation=finish["generation"],
                    **finish.get("finished_kwargs", {}),
                )
                self.assertEqual(task.status, BatchTaskStatus.COMPLETED)
                self.assertEqual(Path(task.subtitle_output_path).parent, self.root)
                self.assertNotEqual(Path(task.subtitle_output_path), existing)
                self.assertEqual(existing.read_bytes(), b"keep me")
                self.assertEqual(self.worker.scheduler.active_count(), 0)

    def test_first_pass_pauses_even_without_review(self):
        self.set_basis("source_changed")
        self.task.status = BatchTaskStatus.RUNNING
        self.task.synthesis_only = False
        with patch.object(self.worker, "_start_full_process_synthesis") as start:
            self.worker.on_full_process_subtitle_finished(
                self.task, str(self.video), str(self.stage), subtitle_config=self.task.subtitle_config,
            )
            start.assert_not_called()
        self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(self.worker.scheduler.active_count(), 0)

    def test_main_and_extra_layouts_preserve_existing_files_and_project_link(self):
        self.task.subtitle_config.export_all_layouts = True
        names = ["episode.srt", "episode (2).srt", "episode-字幕.srt", "episode-原文在上.srt",
                 "episode-仅原文.srt", "episode-译文在上.srt.layout.json"]
        for name in names:
            (self.root / name).write_bytes(name.encode())
        before = set(self.root.glob("*.srt"))
        first = self.publish()
        second = self.publish()
        for name in names:
            self.assertEqual((self.root / name).read_bytes(), name.encode())
        self.assertNotEqual(first, second)
        self.assertEqual(len(set(self.root.glob("*.srt")) - before), 10)
        self.assertEqual(self.task.subtitle_output_path, str(second))
        state, _ = ProjectTranslationState.load(str(self.src), str(self.video))
        self.assertEqual(state.reviewed_output_for(self.src), second.resolve())

    def test_rollback_removes_new_files_and_layout_metadata(self):
        self.task.subtitle_config.export_all_layouts = True
        old = self.video.with_suffix(".srt")
        old.write_bytes(b"original")
        before = set(self.root.iterdir())
        with patch("app.core.subtitle_processor.translation_state.atomic_write_json", side_effect=OSError("fail")):
            with self.assertRaises(OSError):
                self.publish()
        self.assertEqual(set(self.root.iterdir()), before)
        self.assertEqual(old.read_bytes(), b"original")

    def test_trans_sub_pauses_on_stale_translation_and_resumes_without_video_synthesis(self):
        self.set_basis("source_changed")
        self.addCleanup(cfg.set, cfg.need_video, cfg.need_video.value, save=False)
        self.addCleanup(cfg.set, cfg.soft_subtitle, cfg.soft_subtitle.value, save=False)
        cfg.set(cfg.need_video, True, save=False)
        cfg.set(cfg.soft_subtitle, False, save=False)

        task = BatchTask(str(self.video), BatchTaskType.TRANS_SUB, review_before_synthesis=False)
        self.worker.current_tasks[str(self.video)] = task
        task.status = BatchTaskStatus.RUNNING
        with (
            patch("app.core.task_factory.is_audio_only_media", return_value=False),
            patch.object(self.worker, "_start_worker") as start,
        ):
            self.worker._on_trans_sub_finished_wrapper(task, TranscribeTask(output_path=str(self.src)))
            start.assert_called_once()
            subtitle = start.call_args.args[1].task
            finish = start.call_args.kwargs
            finish["on_finished"](
                task, str(self.video), subtitle.output_path, generation=finish["generation"],
                **finish.get("finished_kwargs", {}),
            )

        self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(task.untranslated_rows, ["1"])
        self.assertEqual(self.worker.scheduler.active_count(), 0)

        # Fix the stale translation and resume: TRANS_SUB must publish soft SRT, never burn video.
        self.set_basis("aligned")
        with (
            patch.object(self.worker, "isRunning", return_value=True),
            patch("app.thread.batch_process_thread.VideoSynthesisThread") as synthesis,
        ):
            self.assertTrue(self.worker.resume_synthesis(str(self.video)))
            self.worker._process_task(self.worker.task_queue.get_nowait())
            synthesis.assert_not_called()
        self.assertEqual(task.status, BatchTaskStatus.COMPLETED)
        self.assertTrue(Path(task.subtitle_output_path).is_file())
        self.assertEqual(Path(task.subtitle_output_path).parent, self.root)

    def test_original_only_with_export_all_layouts_blocks_stale_soft_delivery_only(self):
        self.set_basis("source_changed")
        self.task.subtitle_config.subtitle_layout = "仅原文"
        self.task.subtitle_config.export_all_layouts = True
        with patch.object(self.worker, "isRunning", return_value=True):
            # Soft subtitle + export_all_layouts exports translated SRTs, so stale rows must pause cleanly.
            self.task.synthesis_config = SynthesisConfig(need_video=True, soft_subtitle=True)
            self.assertFalse(self.worker.resume_synthesis(str(self.video), force=True))
            self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
            self.assertEqual(self.task.untranslated_rows, ["1"])

            # Hard-burn video with layout="仅原文" does not publish extra translated SRTs, so it may proceed.
            self.task.synthesis_config = SynthesisConfig(need_video=True, soft_subtitle=False)
            with patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False):
                self.assertTrue(self.worker.resume_synthesis(str(self.video), force=True))

    def test_first_pass_merges_missing_and_stale_rows_before_scheduling_synthesis(self):
        rows = [
            ASRDataSeg("雨です", 0, 1000, "下雨了", segment_id="r1"),
            ASRDataSeg("雪です", 1500, 2500, "", segment_id="r2"),
        ]
        ASRData(rows).save(str(self.stage), layout="原文在上")
        state, path = ProjectTranslationState.load(str(self.src), str(self.video))
        state.sync_from_segments(rows, freeze_all=True)
        state.segments["r1"].update(basis_status="source_changed", basis_text_hash=compute_basis_text_hash("晴れです"))
        state.save(path)

        from types import SimpleNamespace
        self.task.review_before_synthesis = True
        self.task.status = BatchTaskStatus.RUNNING
        self.task.synthesis_only = False
        self.task.current_thread = SimpleNamespace(untranslated_rows=["2"])
        with patch.object(self.worker, "_schedule_next_stage") as schedule:
            self.worker.on_full_process_subtitle_finished(
                self.task, str(self.video), str(self.stage), subtitle_config=self.task.subtitle_config,
            )
            schedule.assert_not_called()
        self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(self.task.untranslated_rows, ["1", "2"])

        # Even with review disabled and no missing rows, stale rows pause before entering the synthesis queue.
        self.task.review_before_synthesis = False
        self.task.status = BatchTaskStatus.RUNNING
        self.task.synthesis_only = False
        self.task.current_thread = SimpleNamespace(untranslated_rows=[])
        with patch.object(self.worker, "_schedule_next_stage") as schedule:
            self.worker.on_full_process_subtitle_finished(
                self.task, str(self.video), str(self.stage), subtitle_config=self.task.subtitle_config,
            )
            schedule.assert_not_called()
        self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(self.task.untranslated_rows, ["1"])


class PortableLayoutTests(unittest.TestCase):
    def test_both_orders_round_trip_without_local_cache(self):
        rows = [("今日は\n雨です", "今天下雨"), ("おはよう", "早上好\n你好"), ("一行目\n二行目", "")]
        data = ASRData([ASRDataSeg(s, i * 1000, (i + 1) * 1000, t) for i, (s, t) in enumerate(rows)])
        with tempfile.TemporaryDirectory() as tmp:
            for layout, splits in (("原文在上", [2, 1, 0]), ("译文在上", [1, 2, 0])):
                path = Path(tmp) / "export.srt"
                data.save(str(path), layout=layout)
                sidecar = path.with_suffix(".srt.layout.json")
                self.assertEqual(json.loads(sidecar.read_text(encoding="utf8"))["breaks"], splits)
                with patch("app.config.CACHE_PATH", Path(tmp) / "fresh"):
                    for hint in (None, layout):
                        opened = ASRData.from_subtitle_file(str(path), layout=hint)
                        self.assertEqual([(s.text, s.translated_text) for s in opened.segments], rows)

    def test_per_file_splits_win_over_identical_bytes_with_other_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.srt", Path(tmp) / "b.srt"
            ASRData([ASRDataSeg("a\nb", 0, 1000, "c")]).save(str(a))
            ASRData([ASRDataSeg("a", 0, 1000, "b\nc")]).save(str(b))
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(ASRData.from_subtitle_file(str(a)).segments[0].text, "a\nb")

    def test_sidecar_is_invalidated_when_subtitle_is_edited(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.srt"
            ASRData([ASRDataSeg("a\nb", 0, 1000, "c")]).save(str(path))
            path.write_text("1\n00:00:00,000 --> 00:00:01,000\nd\ne\nf\n", encoding="utf8")
            with patch("app.config.CACHE_PATH", Path(tmp) / "fresh"):
                row = ASRData.from_subtitle_file(str(path), layout="原文在上").segments[0]
                self.assertEqual((row.text, row.translated_text), ("d", "e\nf"))

    def test_resaving_multiline_srt_as_single_line_removes_stale_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.srt"
            sidecar = path.with_suffix(".srt.layout.json")
            ASRData([ASRDataSeg("今日は\n雨です", 0, 1000, "今天下雨")]).save(str(path), layout="原文在上")
            self.assertTrue(sidecar.is_file())
            ASRData([ASRDataSeg("雨です", 0, 1000, "")]).save(str(path), layout="仅原文")
            self.assertFalse(sidecar.exists())

    def test_load_review_subtitle_preserves_sidecar_layout_without_project_state(self):
        rows = [("今日は\n雨です", "今天下雨"), ("おはよう", "早上好\n你好")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "portable.srt"
            ASRData([ASRDataSeg(s, i * 1000, (i + 1) * 1000, t) for i, (s, t) in enumerate(rows)]).save(
                str(path), layout="译文在上"
            )
            with patch("app.config.CACHE_PATH", Path(tmp) / "fresh"):
                data, _records, _state, _state_path, source_layout = load_review_subtitle(
                    str(path), include_source_layout=True
                )
            self.assertEqual(source_layout, "译文在上")
            self.assertEqual([(s.text, s.translated_text) for s in data.segments], rows)


if __name__ == "__main__":
    unittest.main()
