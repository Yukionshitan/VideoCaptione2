# -*- coding: utf-8 -*-
"""Unit tests for the Phase 2B-C lightweight Application Service layer."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application

from app.application import ProjectService, ReviewService, SubtitleEditService
from app.common.config import cfg
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, BASIS_STATUS_SOURCE_CHANGED
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.subtitle_processor.translation_state import ProjectTranslationState


class ApplicationServicesTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        model = SubtitleTableModel(
            ASRData(
                [
                    ASRDataSeg("原文1", 1000, 2000, "译文1", segment_id="s1"),
                    ASRDataSeg("原文2", 3000, 4000, "译文2", segment_id="s2"),
                    ASRDataSeg("原文3", 5000, 6000, "", segment_id="s3"),
                ]
            ).to_json()
        )
        self.ws = SubtitleWorkspace(model=model)
        self.edit = SubtitleEditService(self.ws)
        self.project = ProjectService(self.ws)
        self.review = ReviewService(self.ws, self.edit)

    def test_edit_service_insert_merge_delete_maintains_unique_ids_and_signals(self):
        structural_hits = []
        self.ws.structural_edit_occurred.connect(lambda: structural_hits.append(1))

        new_idx = self.edit.insert_row_below(0)
        self.assertEqual(new_idx, 1)
        self.assertEqual(self.ws.model.rowCount(), 4)
        self.assertTrue(self.ws.dirty)
        new_sid = self.ws.segment_id_for_row(1)
        self.assertTrue(new_sid and new_sid not in {"s1", "s2", "s3"})

        merged_idx = self.edit.merge_rows([0, 1])
        self.assertEqual(merged_idx, 0)
        self.assertEqual(self.ws.model.rowCount(), 3)
        self.assertIsNone(self.ws.row_key_for_segment("s1"))

        deleted = self.edit.delete_rows([2])
        self.assertEqual(deleted, 1)
        self.assertEqual(self.ws.model.rowCount(), 2)
        self.assertEqual(len(structural_hits), 3)

    def test_edit_service_update_original_bumps_revision_and_marks_basis_changed(self):
        self.assertTrue(self.edit.update_original(0, "改写原文1"))
        self.assertEqual(self.ws.get_source_revision("s1"), 1)
        self.assertEqual(self.ws.model._data["1"]["basis_status"], BASIS_STATUS_SOURCE_CHANGED)

    def test_review_service_separates_source_and_translation_scopes(self):
        # Add a gap cue (source scope) and a translation note (translation scope)
        self.ws.model._data["1"]["translation_note"] = "专名不一致"
        cue = GapReviewCue(
            2100, 2800, "漏掉的台词", "漏掉的台词", reason="双模型一致",
            suggested="漏掉的台词", tier=TIER_AGREED, gap_id="gap-1",
        )
        self.ws.set_gap_scan_rows([cue])

        all_items = self.review.build_queue(scope="all")
        src_items = self.review.build_queue(scope="source")
        tr_items = self.review.build_queue(scope="translation")

        self.assertTrue(any(it.source == "gap" for it in all_items))
        self.assertTrue(any(it.source == "gap" for it in src_items))
        self.assertFalse(any(it.source == "gap" for it in tr_items))
        self.assertTrue(any(it.row_index == 0 for it in tr_items))

    def test_review_service_accept_gap_cue_inserts_via_edit_service_and_remaps(self):
        remaps = []
        self.ws.processing_rows_remapped.connect(remaps.append)
        cue = GapReviewCue(
            2200, 2700, "补充台词", "补充台词", reason="双模型一致",
            suggested="补充台词", tier=TIER_AGREED, gap_id="gap-accept",
        )
        self.ws.set_gap_scan_rows([cue])

        inserted_idx, seg_id = self.review.accept_gap_cue(
            cue=cue, text="补充台词", start_ms=2200, end_ms=2700, gap_id="gap-accept"
        )
        self.assertEqual(inserted_idx, 1)
        self.assertEqual(self.ws.row_index_for_segment(seg_id), 1)
        self.assertEqual(self.ws.gap_scan_rows, [])
        self.assertEqual(len(remaps), 1)

    def test_project_service_load_save_and_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.srt"
            src.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n",
                encoding="utf-8",
            )
            loaded = self.project.load_subtitle_project(str(src))
            self.assertEqual(loaded.row_count, 2)
            self.assertFalse(self.ws.dirty)

            self.assertTrue(self.edit.update_translation(0, "你好"))
            saved = self.project.save_project_subtitle(freeze_all=True)
            self.assertEqual(saved.target_path, str(src))
            self.assertFalse(self.ws.dirty)
            self.assertEqual(self.ws.model._data["1"]["review_status"], "frozen")

    def test_raw_reopen_recovers_draft_and_saves_formal_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cfg, "skip_nonverbal_translation", SimpleNamespace(value=True)):
            raw = Path(tmp) / "demo.raw.srt"
            original = ASRData([
                ASRDataSeg("これが台詞です", 0, 1000),
                ASRDataSeg("ああ ああああ", 1100, 2000),
                ASRDataSeg("ああ、本当ですか？", 2100, 3000),
            ]).to_srt()
            raw.write_text(original, encoding="utf-8")
            self.project.load_subtitle_project(str(raw))
            self.assertEqual(self.ws.model._data["2"]["review_status"], "ignored")
            self.assertNotEqual(self.ws.model._data["3"].get("review_status"), "ignored")
            self.assertTrue(self.edit.update_translation(0, "真正的对白"))
            self.assertEqual(self.edit.delete_rows([2]), 1)
            self.project.save_review_draft()
            self.assertEqual(raw.read_text(encoding="utf-8"), original)

            reopened = SubtitleWorkspace(model=SubtitleTableModel(""))
            reopened.project_service.load_subtitle_project(str(raw))
            self.assertTrue(reopened.dirty)
            self.assertEqual(reopened.model.rowCount(), 2)
            self.assertEqual(reopened.model._data["1"]["translated_subtitle"], "真正的对白")
            with self.assertRaisesRegex(ValueError, "原始转录字幕只能保存原文"):
                reopened.project_service.save_project_subtitle(str(raw), layout="原文在上")
            saved = reopened.project_service.save_project_subtitle(layout="原文在上", freeze_all=True)
            self.assertEqual(Path(saved.target_path), raw.with_name("demo.srt"))
            self.assertEqual(raw.read_text(encoding="utf-8"), original)
            text = Path(saved.target_path).read_text(encoding="utf-8")
            self.assertIn("真正的对白", text)
            self.assertNotIn("ああ ああああ", text)

    def test_draft_from_an_older_project_revision_does_not_replace_live_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.srt"
            ASRData([ASRDataSeg("元の台詞", 0, 1000)]).to_srt(save_path=str(source))
            self.project.load_subtitle_project(str(source))
            self.edit.update_original(0, "保存前の修正")
            self.project.save_review_draft()
            state, state_path = ProjectTranslationState.load(str(source))
            state.save(state_path)

            reopened = SubtitleWorkspace(model=SubtitleTableModel(""))
            stale_drafts = []
            reopened.review_draft_stale.connect(stale_drafts.append)
            reopened.project_service.load_subtitle_project(str(source))
            self.assertFalse(reopened.dirty)
            self.assertEqual(reopened.model._data["1"]["original_subtitle"], "元の台詞")
            self.assertEqual(len(stale_drafts), 1)
            self.assertTrue(Path(stale_drafts[0]).is_file())

    def test_failed_subtitle_replace_keeps_the_previous_file_and_pending_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.srt"
            ASRData([ASRDataSeg("元の台詞", 0, 1000)]).to_srt(save_path=str(source))
            original = source.read_bytes()
            self.project.load_subtitle_project(str(source))
            self.edit.update_original(0, "保存待ちの修正")
            with patch("app.core.bk_asr.asr_data.os.replace", side_effect=PermissionError("locked SRT")):
                with self.assertRaises(PermissionError):
                    self.project.save_project_subtitle()
            self.assertEqual(source.read_bytes(), original)
            self.assertTrue(self.ws.dirty)
            self.assertTrue(self.project.save_review_draft())

    def test_reopen_saved_review_and_import_bilingual_output_without_layout_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "demo.raw.srt"
            ASRData([
                ASRDataSeg("元の台詞", 0, 1000),
                ASRDataSeg("削除した台詞", 1100, 2000),
            ]).to_srt(save_path=str(raw))
            original = raw.read_bytes()
            self.project.load_subtitle_project(str(raw))
            self.edit.update_translation(0, "正确的对白")
            self.edit.update_translation(1, "应删除的对白")
            self.ws.model._data["2"]["review_status"] = "pending"
            self.project.save_project_subtitle(layout="译文在上")
            self.edit.delete_rows([1])
            self.edit.update_original(0, "修正した台詞")
            self.edit.update_translation(0, "修正后的对白")
            output = self.project.save_project_subtitle(layout="译文在上", freeze_all=True).target_path

            for case in ("current", "legacy"):
                with self.subTest(case=case), patch("app.config.CACHE_PATH", Path(tmp) / "empty-layout-cache"):
                    if case == "legacy":
                        state, state_path = ProjectTranslationState.load(str(raw))
                        state.reviewed_subtitle = {}
                        state.save(state_path)
                    for path in (str(raw), output):
                        reopened = SubtitleWorkspace(model=SubtitleTableModel(""))
                        reopened.project_service.load_subtitle_project(path)
                        self.assertEqual(reopened.model.rowCount(), 1)
                        row = reopened.model._data["1"]
                        self.assertEqual(row["original_subtitle"], "修正した台詞")
                        self.assertEqual(row["translated_subtitle"], "修正后的对白")
                        self.assertEqual(row["review_status"], "frozen")
                        self.assertEqual(reopened.project_service.resolve_save_target(), output)
            self.assertEqual(raw.read_bytes(), original)

    def test_canonical_save_clears_older_stale_drafts_and_load_survives_draft_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.srt"
            other = Path(tmp) / "other.srt"
            ASRData([ASRDataSeg("元の台詞", 0, 1000)]).to_srt(save_path=str(source))
            ASRData([ASRDataSeg("別の台詞", 0, 1000)]).to_srt(save_path=str(other))

            self.project.load_subtitle_project(str(source))
            self.edit.update_original(0, "草稿一")
            self.project.save_review_draft()
            # Simulate an external state bump leaving an older revision draft behind
            state, state_path = ProjectTranslationState.load(str(source))
            state.save(state_path)

            reopened = SubtitleWorkspace(model=SubtitleTableModel(""))
            reopened.project_service.load_subtitle_project(str(source))
            reopened.edit_service.update_original(0, "正式保存文本")
            reopened.project_service.save_project_subtitle(freeze_all=False)

            # Reopening after a canonical save must not emit stale draft warnings forever
            stale_after_save = []
            check_ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            check_ws.review_draft_stale.connect(stale_after_save.append)
            check_ws.project_service.load_subtitle_project(str(source))
            self.assertEqual(stale_after_save, [])

            # Unwritable draft on a dirty project MUST abort switching so unsaved edits are never lost
            from app.application.project_service import DraftSaveError

            check_ws.edit_service.update_original(0, "临时改动")
            with patch.object(check_ws.project_service, "save_review_draft", side_effect=OSError("disk readonly")):
                with self.assertRaises(DraftSaveError):
                    check_ws.project_service.load_subtitle_project(str(other))
            self.assertEqual(check_ws.subtitle_path, str(source))
            self.assertEqual(check_ws.model._data["1"]["original_subtitle"], "临时改动")

            # Once clean (after saving), switching to another project succeeds normally
            check_ws.project_service.save_project_subtitle(freeze_all=False)
            loaded = check_ws.project_service.load_subtitle_project(str(other))
            self.assertEqual(loaded.file_path, str(other))
            self.assertEqual(check_ws.model._data["1"]["original_subtitle"], "別の台詞")

    def test_close_save_for_monolingual_raw_subtitle_updates_raw_in_place(self):
        from app.view.home_interface import HomeInterface
        from app.view.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "episode.raw.srt"
            ASRData([ASRDataSeg("誤認識の台詞", 0, 1000)]).to_srt(save_path=str(raw))
            home = HomeInterface()
            try:
                home.subtitle_workspace.project_service.load_subtitle_project(str(raw), restore_reviewed=False)
                home.stackedWidget.setCurrentWidget(home.asr_review_interface)
                self.assertTrue(home.subtitle_workspace.edit_service.update_original(0, "正しい台詞"))
                self.assertTrue(home.subtitle_workspace.dirty)

                fake_win = SimpleNamespace(
                    homeInterface=home,
                    tr=lambda s: s,
                )
                with patch("app.view.main_window.QMessageBox") as prompt_cls:
                    prompt = prompt_cls.return_value
                    save_btn, discard_btn, cancel_btn = SimpleNamespace(setEnabled=lambda *_: None), object(), object()
                    prompt.addButton.side_effect = [save_btn, object(), discard_btn, cancel_btn]
                    prompt.clickedButton.return_value = save_btn
                    ok = MainWindow._confirm_subtitle_close(fake_win)

                self.assertTrue(ok)
                self.assertFalse(home.subtitle_workspace.dirty)
                self.assertIn("正しい台詞", raw.read_text(encoding="utf-8"))
                self.assertFalse(raw.with_name("episode.srt").exists())
            finally:
                home.close()
                home.deleteLater()

    def test_close_during_review_saves_draft_and_reopens_with_last_edit(self):
        from app.view.home_interface import HomeInterface
        from app.view.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.srt"
            ASRData([ASRDataSeg("元の台詞", 0, 1000)]).to_srt(save_path=str(path))
            original = path.read_bytes()
            home = HomeInterface()
            try:
                ws = home.subtitle_workspace
                ws.project_service.load_subtitle_project(str(path))
                self.assertTrue(ws.edit_service.update_translation(0, "审校中修改"))
                ws.set_processing(home.subtitle_review_interface, True)
                window = SimpleNamespace(homeInterface=home, tr=lambda text: text)
                with patch("app.view.main_window.QMessageBox") as prompt_cls:
                    save_btn, draft_btn, discard_btn, cancel_btn = SimpleNamespace(setEnabled=lambda *_: None), object(), object(), object()
                    prompt = prompt_cls.return_value
                    prompt.addButton.side_effect = [save_btn, draft_btn, discard_btn, cancel_btn]
                    prompt.clickedButton.return_value = draft_btn
                    self.assertTrue(MainWindow._confirm_subtitle_close(window))
                reopened = SubtitleWorkspace(model=SubtitleTableModel(""))
                reopened.project_service.load_subtitle_project(str(path))
                self.assertTrue(reopened.dirty)
                self.assertEqual(reopened.model._data["1"]["translated_subtitle"], "审校中修改")
                self.assertEqual(path.read_bytes(), original)
            finally:
                home.subtitle_workspace.set_processing(home.subtitle_review_interface, False)
                home.close()
                home.deleteLater()


if __name__ == "__main__":
    unittest.main()
