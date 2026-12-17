"""Batch delivery must preserve existing files and only publish current translations."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application  # noqa: F401

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, compute_basis_text_hash
from app.core.entities import (
    BatchTaskStatus, BatchTaskType, SubtitleConfig, SubtitleTask, SynthesisConfig,
    SynthesisTask, TranscribeTask, TranslatorServiceEnum,
)
from app.core.subtitle_processor.pipeline_runner import PipelineCallbacks, PipelineDeps, SubtitlePipelineRunner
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

    def test_original_only_with_export_all_layouts_blocks_stale_delivery(self):
        self.set_basis("source_changed")
        self.task.subtitle_config.subtitle_layout = "仅原文"
        self.task.subtitle_config.export_all_layouts = True
        with patch.object(self.worker, "isRunning", return_value=True):
            # Both soft and hard delivery export extra translated SRTs when export_all_layouts=True.
            for soft in (True, False):
                with self.subTest(soft_subtitle=soft):
                    self.task.synthesis_config = SynthesisConfig(need_video=True, soft_subtitle=soft)
                    self.assertFalse(self.worker.resume_synthesis(str(self.video), force=True))
                    self.assertEqual(self.task.status, BatchTaskStatus.NEEDS_REVIEW)
                    self.assertEqual(self.task.untranslated_rows, ["1"])

            # Without export_all_layouts, "仅原文" exports no translations and may proceed.
            self.task.subtitle_config.export_all_layouts = False
            self.task.synthesis_config = SynthesisConfig(need_video=True, soft_subtitle=False)
            with patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False):
                self.assertTrue(self.worker.resume_synthesis(str(self.video), force=True))

    def test_standalone_pipeline_runner_blocks_stale_source_changed_export(self):
        src = self.root / "clip.srt"
        out = self.root / "clip-字幕.srt"
        stale_data = ASRData([ASRDataSeg("戻ります", 0, 1000, "不会回来", segment_id="s1")])
        stale_data.save(str(src), layout="原文在上")
        state, state_path = ProjectTranslationState.load(str(src))
        state.sync_from_segments(stale_data.segments, freeze_all=True)
        state.segments["s1"].update(
            basis_status="source_changed",
            basis_text="戻りません",
            basis_text_hash=compute_basis_text_hash("戻りません"),
        )
        state.save(state_path)

        class _KeepExistingTranslator:
            skipped_rows = []

            def translate_subtitle(self, data):
                return data

            def stop(self):
                pass

        deps = PipelineDeps(
            translator_factory=SimpleNamespace(create_translator=lambda **kw: _KeepExistingTranslator()),
            hallucination_enabled=False,
        )
        runner = SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks())

        # 1) Direct standalone run with bilingual layout (both need_translate=False and True) must block!
        for need_translate, layout, export_all in (
            (False, "原文在上", False),
            (True, "原文在上", False),
            (True, "仅原文", True),
        ):
            with self.subTest(need_translate=need_translate, layout=layout, export_all=export_all):
                task = SubtitleTask(
                    subtitle_path=str(src),
                    output_path=str(out),
                    subtitle_config=SubtitleConfig(
                        need_split=False,
                        need_optimize=False,
                        need_translate=need_translate,
                        need_remove_punctuation=False,
                        export_all_layouts=export_all,
                        translator_service=TranslatorServiceEnum.GOOGLE,
                        target_language="简体中文",
                        subtitle_layout=layout,
                    ),
                )
                with self.assertRaisesRegex(ValueError, "重译|修订"):
                    runner.run(task)
                self.assertFalse(out.exists())
                self.assertEqual(list(self.root.glob("clip-仅译文*.srt")), [])

        # 2) Pure "仅原文" without export_all_layouts exports only source text and succeeds.
        mono_task = SubtitleTask(
            subtitle_path=str(src),
            output_path=str(out),
            subtitle_config=SubtitleConfig(
                need_split=False,
                need_optimize=False,
                need_translate=False,
                need_remove_punctuation=False,
                export_all_layouts=False,
                subtitle_layout="仅原文",
            ),
        )
        runner.run(mono_task)
        self.assertEqual(out.read_text(encoding="utf-8").splitlines()[2:], ["戻ります"])

        # 3) Staged task (stage_for_review=True) saves staged working copy for review without writing extra SRTs.
        staged_out = self.root / "work" / "clip.ass"
        staged_task = SubtitleTask(
            subtitle_path=str(src),
            output_path=str(staged_out),
            stage_for_review=True,
            subtitle_config=SubtitleConfig(
                need_split=False,
                need_optimize=False,
                need_translate=True,
                need_remove_punctuation=False,
                export_all_layouts=True,
                translator_service=TranslatorServiceEnum.GOOGLE,
                target_language="简体中文",
                subtitle_layout="原文在上",
            ),
        )
        runner.run(staged_task)
        self.assertTrue(staged_out.is_file())
        self.assertEqual(list(staged_out.parent.glob("clip-*.srt")), [])

    def test_pipeline_runner_extra_layouts_never_overwrite_existing_srt(self):
        sub_dir = self.root / "standalone"
        sub_dir.mkdir()
        raw = sub_dir / "clip.raw.srt"
        out = sub_dir / "clip.ass"
        ASRData([ASRDataSeg("戻ります", 0, 1000)]).save(str(raw), layout="仅原文")
        existing_zh = sub_dir / "clip-仅译文.srt"
        existing_zh.write_text("HAND EDITED TRANSLATION", encoding="utf-8")
        existing_sidecar = sub_dir / "clip-原文在上.srt.layout.json"
        existing_sidecar.write_text('{"keep": true}', encoding="utf-8")

        class _FreshTranslator:
            skipped_rows = []

            def translate_subtitle(self, data):
                for seg in data.segments:
                    seg.translated_text = "会回来"
                    seg.translation_language = "简体中文"
                return data

            def stop(self):
                pass

        task = SubtitleTask(
            subtitle_path=str(raw),
            output_path=str(out),
            stage_for_review=False,
            subtitle_config=SubtitleConfig(
                need_split=False,
                need_optimize=False,
                need_translate=True,
                need_remove_punctuation=False,
                export_all_layouts=True,
                translator_service=TranslatorServiceEnum.GOOGLE,
                target_language="简体中文",
                subtitle_layout="仅原文",
            ),
        )
        deps = PipelineDeps(
            translator_factory=SimpleNamespace(create_translator=lambda **kw: _FreshTranslator()),
            hallucination_enabled=False,
        )
        SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks()).run(task)
        self.assertEqual(existing_zh.read_text(encoding="utf-8"), "HAND EDITED TRANSLATION")
        self.assertEqual(existing_sidecar.read_text(encoding="utf-8"), '{"keep": true}')
        self.assertTrue((sub_dir / "clip-仅译文 (2).srt").is_file())
        self.assertTrue((sub_dir / "clip-原文在上 (2).srt").is_file())

    def test_hard_subtitle_batch_stages_extra_layouts_and_preserves_existing_srt(self):
        video = self.root / "clip.mp4"
        video.write_bytes(b"hard-batch-video")
        work_sub = self.root / "work" / "clip.raw.srt"
        ASRData([ASRDataSeg("戻ります", 0, 1000)]).save(str(work_sub), layout="仅原文")

        hand_work = work_sub.parent / "clip-仅译文.srt"
        hand_work.write_text("WORK HAND EDITED", encoding="utf-8")
        hand_video = self.root / "clip-仅译文.srt"
        hand_video.write_text("VIDEO DIR HAND EDITED", encoding="utf-8")

        for item, val in (
            (cfg.need_video, True),
            (cfg.soft_subtitle, False),
            (cfg.need_translate, True),
            (cfg.need_split, False),
            (cfg.need_optimize, False),
            (cfg.subtitle_layout, "仅原文"),
            (cfg.export_all_layouts, True),
        ):
            self.addCleanup(cfg.set, item, item.value, save=False)
            cfg.set(item, val, save=False)

        class _FreshTranslator:
            skipped_rows = []

            def translate_subtitle(self, data):
                for seg in data.segments:
                    seg.translated_text = "会回来"
                    seg.translation_language = "简体中文"
                return data

            def stop(self):
                pass

        task = BatchTask(str(video), BatchTaskType.FULL_PROCESS, review_before_synthesis=False)
        self.worker.current_tasks[str(video)] = task
        task.status = BatchTaskStatus.RUNNING

        with (
            patch("app.core.task_factory.is_audio_only_media", return_value=False),
            patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False),
            patch.object(self.worker, "_start_worker") as start_worker,
        ):
            self.worker.on_full_process_finished(task, TranscribeTask(output_path=str(work_sub)))
            start_worker.assert_called_once()
            sub_task = start_worker.call_args.args[1].task
            self.assertTrue(sub_task.stage_for_review)
            self.assertEqual(Path(sub_task.output_path).suffix.lower(), ".ass")

            # Running the subtitle pipeline must NOT touch hand-edited clip-仅译文.srt!
            sub_task.subtitle_config.translator_service = TranslatorServiceEnum.GOOGLE
            deps = PipelineDeps(
                translator_factory=SimpleNamespace(create_translator=lambda **kw: _FreshTranslator()),
                hallucination_enabled=False,
            )
            SubtitlePipelineRunner(deps=deps, callbacks=PipelineCallbacks()).run(sub_task)
            self.assertEqual(hand_work.read_text(encoding="utf-8"), "WORK HAND EDITED")
            self.assertEqual(hand_video.read_text(encoding="utf-8"), "VIDEO DIR HAND EDITED")

            # Advance to synthesis and simulate VideoSynthesisThread finishing.
            sub_finish = start_worker.call_args.kwargs
            start_worker.reset_mock()
            sub_finish["on_finished"](
                task, str(video), sub_task.output_path,
                generation=sub_finish["generation"],
                **sub_finish.get("finished_kwargs", {}),
            )
            start_worker.assert_called_once()
            synth_finish = start_worker.call_args.kwargs
            synth_finish["on_finished"](
                task, SynthesisTask(video_path=str(video), subtitle_path=sub_task.output_path, output_path=str(self.root / "clip中文字幕.mp4")),
                generation=synth_finish["generation"],
                **synth_finish.get("finished_kwargs", {}),
            )

        self.assertEqual(task.status, BatchTaskStatus.COMPLETED)
        self.assertEqual(hand_work.read_text(encoding="utf-8"), "WORK HAND EDITED")
        self.assertEqual(hand_video.read_text(encoding="utf-8"), "VIDEO DIR HAND EDITED")
        self.assertTrue((self.root / "clip-仅译文 (2).srt").is_file())
        self.assertTrue((self.root / "clip-原文在上.srt").is_file())
        self.assertEqual(self.worker.scheduler.active_count(), 0)

    def test_manual_export_all_layouts_preserves_existing_srt_and_rolls_back_on_error(self):
        from app.application.project_service import ProjectService
        from app.components.subtitle_table_model import SubtitleTableModel
        from app.core.subtitle_workspace import SubtitleWorkspace

        export_dir = self.root / "manual_export"
        export_dir.mkdir()
        existing_zh = export_dir / "clip-仅译文.srt"
        existing_zh.write_text("HAND EDITED MANUAL EXPORT", encoding="utf-8")
        existing_sidecar = export_dir / "clip-原文在上.srt.layout.json"
        existing_sidecar.write_text('{"keep": true}', encoding="utf-8")

        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.subtitle_path = str(self.src)
        service = ProjectService(ws)
        data = ASRData([ASRDataSeg("戻ります", 0, 1000, "会回来")])

        written = service.export_all_layouts_to_dir(data, export_dir, "clip")
        self.assertEqual(existing_zh.read_text(encoding="utf-8"), "HAND EDITED MANUAL EXPORT")
        self.assertEqual(existing_sidecar.read_text(encoding="utf-8"), '{"keep": true}')
        written_names = sorted(p.name for p in written)
        self.assertEqual(
            written_names,
            ["clip-仅原文.srt", "clip-仅译文 (2).srt", "clip-原文在上 (2).srt", "clip-译文在上.srt"],
        )

        # Mid-export failure must clean up newly reserved files and leave prior files untouched.
        before = set(export_dir.iterdir())
        orig_save = ASRData.save
        calls = {"n": 0}

        def fail_third(self_data, save_path, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk full")
            return orig_save(self_data, save_path, *args, **kwargs)

        with patch.object(ASRData, "save", fail_third), self.assertRaisesRegex(OSError, "disk full"):
            service.export_all_layouts_to_dir(data, export_dir, "clip")
        self.assertEqual(set(export_dir.iterdir()), before)
        self.assertEqual(existing_zh.read_text(encoding="utf-8"), "HAND EDITED MANUAL EXPORT")
        self.assertEqual(existing_sidecar.read_text(encoding="utf-8"), '{"keep": true}')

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
