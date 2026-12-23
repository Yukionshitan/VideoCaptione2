"""Regression checks for the primary SRT, translation basis and batch review handoff."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import application
from app.common.config import cfg
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import BatchTaskStatus, BatchTaskType, SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.translate import GoogleTranslator
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState, StateConflictError, load_review_subtitle,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.thread.review_threads import ShadowVerifierJobs
from app.view.batch_process_interface import BatchProcessInterface
from app.view.home_interface import HomeInterface
from app.view.main_window import MainWindow


class ReleaseDeliveryGuards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(tmp.name.encode())
        self.raw = self.root / "work" / "clip.raw.srt"
        self.draft = self.raw.with_name("clip.srt")
        self.final = self.video.with_suffix(".srt")
        self.data = ASRData([ASRDataSeg("行きましょう", 0, 1200), ASRDataSeg("今は雨です", 1300, 2600)])
        self.data.save(str(self.raw), layout="仅原文")
        for item, value in ((cfg.soft_subtitle, True), (cfg.subtitle_layout, "原文在上"),
                            (cfg.export_all_layouts, False), (cfg.work_dir, str(self.root / "work"))):
            self.addCleanup(cfg.set, item, item.value, save=False)
            cfg.set(item, value, save=False)
        self.task = SubtitleTask(
            subtitle_path=str(self.raw), video_path=str(self.video), output_path=str(self.final),
            need_next_task=True, subtitle_config=SubtitleConfig(
                need_split=False, need_translate=True, need_optimize=False, use_cache=False,
                target_language="简体中文", translator_service=TranslatorServiceEnum.GOOGLE,
                subtitle_layout="原文在上",
            ),
        )
        self.runner = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False))

    def workspace(self, **options):
        ws = SubtitleWorkspace(SubtitleTableModel(""))
        ws.project_service.load_subtitle_project(str(self.raw), video_path=str(self.video), **options)
        return ws

    def test_failed_or_skipped_translation_never_rebases_an_old_translation(self):
        ws = self.workspace(target_language="简体中文")
        ws.edit_service.update_translation(1, "现在下雨了")
        ws.edit_service.update_original(1, "今は雪です")
        self.task.subtitle_data = ws.model._data
        for skip in ([], ["2"]):
            self.task.skip_translate_keys = skip
            with self.subTest(skip=skip), patch.object(GoogleTranslator, "_translate_chunk", return_value={"1": "走吧"}):
                with self.assertRaisesRegex(ValueError, "原文依据"):
                    self.runner.run(self.task)
                self.assertFalse(self.final.exists())
        self.task.skip_translate_keys = []
        with patch.object(GoogleTranslator, "_translate_chunk", return_value={"1": "走吧", "2": "现在下雪了"}):
            result = self.runner.run(self.task)
        self.assertFalse(result.asr_data.segments[1].has_stale_translation)
        self.assertIn("现在下雪了", self.final.read_text(encoding="utf8"))

    def test_staged_failure_keeps_old_basis_after_reopen_and_blocks_force(self):
        ws = self.workspace(target_language="简体中文")
        ws.edit_service.update_translation(1, "现在下雨了")
        ws.edit_service.update_original(1, "今は雪です")
        self.task.subtitle_data = ws.model._data
        self.task.output_path = str(self.draft)
        self.task.stage_for_review = True
        with patch.object(GoogleTranslator, "_translate_chunk", return_value={"1": "走吧"}):
            self.runner.run(self.task)
        reopened = load_review_subtitle(str(self.raw), video_path=str(self.video))[0]
        seg = reopened.segments[1]
        self.assertTrue(seg.has_stale_translation)
        self.assertEqual((seg.translated_text, seg.basis_text), ("现在下雨了", "今は雨です"))
        self.assertIn("跳过", seg.translation_note)
        task = BatchTask(str(self.video), BatchTaskType.FULL_PROCESS)
        task.source_subtitle_path = str(self.raw)
        task.subtitle_config = self.task.subtitle_config
        self.assertEqual(BatchProcessThread._find_remaining_untranslated_rows(
            task, str(self.draft), include_missing=False), ["2"])

    def test_frozen_passthrough_does_not_validate_stale_text_but_ignored_rows_are_exempt(self):
        seg = self.data.segments[1]
        seg.translated_text = "现在下雪了"
        seg.translation_language = "简体中文"
        seg.basis_status = "source_changed"
        seg.review_status = "frozen"
        seg.edit_origin = "user_edited"
        self.task.subtitle_data = self.data.to_json()
        with patch.object(GoogleTranslator, "_translate_chunk", side_effect=lambda _: {"1": "走吧"}):
            with self.assertRaisesRegex(ValueError, "原文依据"):
                self.runner.run(self.task)
            self.assertFalse(self.final.exists())
            seg.review_status = "ignored"
            self.task.subtitle_data = self.data.to_json()
            self.runner.run(self.task)
        self.assertNotIn("现在下雪了", self.final.read_text(encoding="utf8"))

    def test_review_claims_new_name_and_remembers_it_without_redirecting_draft(self):
        self.final.write_bytes(b"hand edited")
        sidecar = self.root / "clip (2).srt.layout.json"
        sidecar.write_bytes(b"keep")
        ws = self.workspace(work_output_path=str(self.draft))
        ws.edit_service.update_translation(0, "走吧")
        ws.edit_service.update_translation(1, "正在下雨")
        service = ws.project_service
        service.save_project_subtitle()
        result = service.save_project_subtitle(service.resolve_save_target(publish=True), freeze_all=True)
        saved = self.root / "clip (3).srt"
        self.assertEqual(Path(result.target_path), saved)
        self.assertEqual(self.final.read_bytes(), b"hand edited")
        self.assertEqual(sidecar.read_bytes(), b"keep")
        self.assertEqual(Path(service.resolve_save_target(publish=True)), saved)
        self.assertEqual(Path(service.resolve_save_target()), self.draft)
        reopened = self.workspace().project_service
        self.assertEqual(Path(reopened.resolve_save_target(publish=True)), saved)
        self.assertEqual(Path(reopened.resolve_save_target()), self.draft)
        saved.write_bytes(b"external edit")
        with self.assertRaises(StateConflictError):
            reopened.save_project_subtitle(str(saved), freeze_all=True)
        self.assertEqual(saved.read_bytes(), b"external edit")

    def test_direct_pipeline_protects_srt_and_reuses_its_own_numbered_output(self):
        self.final.write_bytes(b"hand edited")
        numbered = self.root / "clip (2).srt"
        for translation in ("走吧", "出发吧"):
            self.task.output_path = str(self.final)
            with patch.object(GoogleTranslator, "_translate_chunk", return_value={"1": translation, "2": "下雨了"}):
                result = self.runner.run(self.task)
            self.assertEqual(self.final.read_bytes(), b"hand edited")
            self.assertEqual(Path(result.output_path), numbered)
            self.assertEqual(Path(self.task.output_path), numbered)
            self.assertIn(translation, numbered.read_text(encoding="utf8"))
            state, _ = ProjectTranslationState.load(str(self.raw), str(self.video))
            self.assertEqual(state.reviewed_output_for(self.raw), numbered)
            self.assertEqual(Path(self.workspace().project_service.resolve_save_target(publish=True)), numbered)
        self.assertFalse((self.root / "clip (3).srt").exists())

    def test_primary_reservations_roll_back_with_state_and_sidecars(self):
        self.final.write_bytes(b"hand edited")
        ws = self.workspace()
        ws.edit_service.update_translation(0, "走吧")
        for mode in ("pipeline", "review"):
            with self.subTest(mode=mode), patch.object(GoogleTranslator, "_translate_chunk",
                    return_value={"1": "走吧", "2": "下雨了"}), patch(
                    "app.core.subtitle_processor.translation_state.atomic_write_json", side_effect=OSError("locked")):
                with self.assertRaises(OSError):
                    if mode == "pipeline":
                        self.runner.run(self.task)
                    else:
                        ws.project_service.save_project_subtitle(str(self.final), freeze_all=True)
                self.assertEqual(self.final.read_bytes(), b"hand edited")
                self.assertFalse(list(self.root.glob("clip (*")))
                self.assertEqual(self.task.output_path, str(self.final))

    def test_external_source_change_during_translation_stops_before_commit(self):
        checkpoints = []
        self.runner.callbacks.on_checkpoint = checkpoints.append
        self.task.subtitle_data = self.data.to_json()

        def change(_chunk):
            self.raw.write_text(self.raw.read_text(encoding="utf8").replace("雨", "雪"), encoding="utf8")
            return {"1": "走吧", "2": "下雨了"}

        with patch.object(GoogleTranslator, "_translate_chunk", side_effect=change):
            with self.assertRaises(StateConflictError):
                self.runner.run(self.task)
        self.assertFalse(self.final.exists())
        data, _, state, _ = load_review_subtitle(str(self.raw), video_path=str(self.video))
        self.assertEqual(state.state_revision, 0)
        self.assertEqual(data.segments[1].text, "今は雪です")
        self.assertFalse(data.segments[1].translated_text)
        with patch.object(GoogleTranslator, "_translate_chunk") as retry:
            with self.assertRaises(StateConflictError):
                self.runner.run(self.task, checkpoint=checkpoints[-1])
            retry.assert_not_called()

    def test_change_during_output_write_restores_previous_release_and_state(self):
        with patch.object(GoogleTranslator, "_translate_chunk", return_value={"1": "走吧", "2": "下雨了"}):
            self.runner.run(self.task)
        original = self.final.read_bytes()
        state, path = ProjectTranslationState.load(str(self.raw), str(self.video))
        saved = path.read_bytes()
        save = ASRData.save

        def change(data, *args, **kwargs):
            save(data, *args, **kwargs)
            self.raw.write_text(self.raw.read_text(encoding="utf8").replace("雨", "雪"), encoding="utf8")

        with patch.object(ASRData, "save", change), patch.object(
                GoogleTranslator, "_translate_chunk", return_value={"1": "出发吧", "2": "下雨了"}):
            with self.assertRaises(StateConflictError):
                self.runner.run(self.task)
        self.assertEqual(path.read_bytes(), saved)
        self.assertEqual(self.final.read_bytes(), original)
        self.assertIn("雪", self.raw.read_text(encoding="utf8"))
        self.assertIsNone(state.reviewed_output_for(self.raw))

    def test_batch_cannot_resume_staged_output_after_external_source_change(self):
        self.task.output_path = str(self.draft)
        self.task.stage_for_review = True
        with patch.object(GoogleTranslator, "_translate_chunk", return_value={"1": "走吧", "2": "下雨了"}):
            self.runner.run(self.task)
        self.raw.write_text(self.raw.read_text(encoding="utf8").replace("雨", "雪"), encoding="utf8")
        batch = BatchTask(str(self.video), BatchTaskType.FULL_PROCESS)
        batch.source_subtitle_path = str(self.raw)
        batch.subtitle_config = self.task.subtitle_config
        with self.assertRaises(StateConflictError):
            BatchProcessThread._find_remaining_untranslated_rows(batch, str(self.draft), include_missing=False)
        with self.assertRaises(StateConflictError):
            BatchProcessThread._publish_staged_soft_subtitle(
                batch, str(self.video), str(self.draft), subtitle_config=batch.subtitle_config,
            )
        self.assertFalse(self.final.exists())

    def test_missing_translation_requires_consent_on_batch_resume(self):
        self._check_batch_review(accept_missing=False)

    def test_explicit_continue_allows_missing_on_batch_resume(self):
        self._check_batch_review(accept_missing=True)

    def _check_batch_review(self, *, accept_missing):
        with patch.object(ShadowVerifierJobs, "request"), patch(
                "app.view.task_creation_interface.LAST_SESSION_PATH", self.root / "last.json"):
            home = HomeInterface()
            ui = BatchProcessInterface()
            ui._queue_path = self.root / "queue.json"
            self.addCleanup(application.processEvents)
            for page in (home, ui):
                self.addCleanup(page.deleteLater)
                self.addCleanup(page.close)
            home.homeInterface, home.batchProcessInterface = home, ui
            home.switchTo = lambda _: None
            review = home.subtitle_review_interface
            review.batch_review_confirmed.connect(lambda path: MainWindow._on_batch_review_confirmed(home, path))
            task = BatchTask(str(self.video), BatchTaskType.FULL_PROCESS, review_before_synthesis=True)
            task.source_subtitle_path, task.subtitle_output_path = str(self.raw), str(self.draft)
            task.subtitle_config = self.task.subtitle_config
            task.subtitle_config.export_all_layouts = True
            task.subtitle_config.subtitle_layout = "仅原文"
            task.status = BatchTaskStatus.NEEDS_REVIEW
            task.untranslated_rows = ["2"]
            ui.batch_thread.current_tasks[str(self.video)] = task
            MainWindow._open_batch_item_in_review(home, str(self.raw), str(self.video))
            self.assertTrue(home.resume_last_session(str(self.raw), str(self.video)))
            ws = home.subtitle_workspace
            ws.edit_service.update_translation(0, "走吧")
            with patch.object(ui.batch_thread, "isRunning", return_value=True), patch(
                    "app.components.subtitle_edit_controls.QMessageBox") as dialog:
                dialog.return_value.clickedButton.return_value = None
                for layout in ("仅原文", "原文在上"):
                    review._set_delivery_layout(layout)
                    if layout == "原文在上":
                        ws.edit_service.update_translation(0, "")
                    dialog.reset_mock()
                    review.confirm_and_proceed_to_synthesis()
                    dialog.assert_called_once()
                    self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
                    self.assertTrue(ui.batch_thread.task_queue.empty())
                    self.assertFalse(self.draft.exists())
                ws.edit_service.update_translation(0, "走吧")
                if accept_missing:
                    review._set_delivery_layout("仅原文")
                    proceed = object()
                    dialog.return_value.addButton.side_effect = lambda label, role: (
                        proceed if label == "继续导出" else object()
                    )
                    dialog.return_value.clickedButton.return_value = proceed
                else:
                    ws.edit_service.update_translation(1, "下雨了")
                review.confirm_and_proceed_to_synthesis()
                self.assertEqual(task.status, BatchTaskStatus.WAITING)
                self.assertEqual(task.force_synthesis, accept_missing)
