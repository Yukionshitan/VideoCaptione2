"""Offline regressions for the shared subtitle workflow."""
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtCore import Qt

from app.components.subtitle_edit_controls import SubtitleFindDialog
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import BatchTaskType, BatchTaskStatus, SubtitleConfig
from app.thread.batch_process_thread import BatchTask
from app.thread.review_threads import ShadowVerifierJobs
from app.view.home_interface import HomeInterface
from app.view.log_interface import LogInterface
from app.view.batch_process_interface import BatchProcessInterface
from app.view.main_window import MainWindow


class ReviewInteractionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for mock in (patch("app.view.task_creation_interface.LAST_SESSION_PATH", self.root / "last.json"),
                     patch.object(ShadowVerifierJobs, "request")):
            mock.start()
            self.addCleanup(mock.stop)
        self.home = HomeInterface()
        self.addCleanup(self.home.deleteLater)
        self.addCleanup(self.home.close)
        self.home.setAttribute(Qt.WA_DontShowOnScreen)
        self.home.resize(980, 790)
        self.home.show()
        self.review = self.home.subtitle_review_interface
        self.ws = self.home.subtitle_workspace
        self.data = ASRData([ASRDataSeg("確認" + str(i), i * 2000, i * 2000 + 1000,
                                       "保留" + str(i) if i % 2 else "") for i in range(8)])
        self.ws.model.update_all(self.data.to_json())
        self.home.open_subtitle_review()
        application.processEvents()

    def test_single_refresh_undo_and_failed_switch(self):
        with patch.object(self.ws.review_service, "build_queue", wraps=self.ws.review_service.build_queue) as build:
            self.assertEqual(self.ws.edit_service.replace_subtitle_text(re.compile("確認"), "編集", [2]), 8)
            self.assertEqual(build.call_count, 1)
        with patch("app.view.subtitle_review_interface.InfoBar"):
            self.assertFalse(self.review.load_subtitle_file(str(self.root / "absent.srt")))
        self.assertTrue(self.ws.edit_service.undo_last_edit())
        self.assertEqual(self.ws.model._data["2"]["original_subtitle"], "確認1")

    def test_ignored_translation_survives_publish_and_reload(self):
        src = self.root / "check.srt"
        self.data.to_srt(save_path=str(src), layout="译文在上")
        self.assertTrue(self.review.load_subtitle_file(str(src)))
        with patch("app.view.subtitle_review_interface.InfoBar"):
            self.assertEqual(self.review.mark_rows_ignored([1, 3]), 2)
        self.ws.project_service.save_project_subtitle(str(src), layout="译文在上", freeze_all=True,
                                                     is_main_output=True)
        self.assertNotIn("保留1", src.read_text(encoding="utf-8-sig"))
        self.assertTrue(self.review.load_subtitle_file(str(src)))
        self.assertEqual(self.ws.model._data["2"]["review_status"], "ignored")
        self.assertEqual(self.ws.model._data["2"]["translated_subtitle"], "保留1")

    def test_reopen_menu_and_undo_verifier_dismissal(self):
        from qfluentwidgets import RoundMenu

        key = "verifier:row@a"
        self.assertEqual(self.ws.edit_service.mark_ignored([1], dismissals=[key]), 1)
        self.assertIn(key, self.ws.dismissed_review_ids)
        menu = RoundMenu(parent=self.review)
        self.review._add_reopen_action(menu, [1])
        menu.menuActions()[0].trigger()
        self.assertEqual(self.ws.model._data["2"]["review_status"], "pending")
        self.assertEqual(self.ws.model._data["2"]["translated_subtitle"], "保留1")
        self.assertTrue(self.ws.edit_service.undo_last_edit())
        self.assertEqual(self.ws.model._data["2"]["review_status"], "ignored")
        self.assertTrue(self.ws.edit_service.undo_last_edit())
        self.assertNotIn(key, self.ws.dismissed_review_ids)

    def test_queue_multiselection_and_compact_layout(self):
        self.review.queue_table.selectAll()
        before = {i.item_id for i in self.review._selected_queue_items()}
        self.assertGreater(len(before), 1)
        self.ws.shadow_report_changed.emit()
        self.home.stackedWidget.setCurrentWidget(self.home.subtitle_optimization_interface)
        self.home.open_subtitle_review()
        self.assertEqual(before, {i.item_id for i in self.review._selected_queue_items()})
        self.home.resize(650, 660)
        application.processEvents()
        self.assertTrue(self.review.compact_review_bar.isVisible())
        self.assertFalse(self.review.subtitle_table.isVisible())
        self.home.resize(980, 790)
        application.processEvents()
        self.assertTrue(self.review.subtitle_table.isVisible())

    def test_compact_navigation_scrolls_to_current_issue(self):
        self.home.resize(650, 660)
        self.ws.model.update_all(ASRData([
            ASRDataSeg(f"確認{i}", i * 2000, i * 2000 + 1000, "译文" if i % 2 else "") for i in range(80)
        ]).to_json())
        application.processEvents()
        self.review._refresh_queue()
        table = self.review.queue_table
        self.assertGreater(table.rowCount(), 15)
        for _ in range(14):
            self.review._next_review_item()
        application.processEvents()
        self.assertEqual(table.currentRow(), 14)
        self.assertTrue(table.viewport().rect().intersects(table.visualRect(table.currentIndex())))

    def test_find_and_glossary_reveal_filtered_rows(self):
        page = self.home.subtitle_optimization_interface
        self.home.stackedWidget.setCurrentWidget(page)
        self.ws.model.set_row_errors([{"row_key": "1", "error": "test"}])
        dialog = SubtitleFindDialog(page)
        page._set_review_filter("failed")
        dialog.find_text.setText("確認0")
        dialog.find_next()
        self.assertEqual(page._review_filter, "all")
        self.assertFalse(page.subtitle_table.isRowHidden(1))
        for action in (dialog.find_next, dialog.jump_to, lambda: page.focus_subtitle_row(1)):
            page._set_review_filter("failed")
            self.assertTrue(page.subtitle_table.isRowHidden(1))
            dialog.find_text.setText("確認1")
            dialog.jump_text.setText("2")
            action()
            self.assertFalse(page.subtitle_table.isRowHidden(1))
            self.assertEqual(page.subtitle_table.currentIndex().row(), 1)

    def test_resume_batch_from_home_and_reject_removed_task(self):
        src = self.root / "check.srt"
        video = self.root / "check.mp4"
        video.touch()
        self.data.to_srt(save_path=str(src), layout="译文在上")
        batch = BatchProcessInterface()
        self.addCleanup(batch.close)
        batch._queue_path = self.root / "batch.json"
        self.home.batchProcessInterface = batch
        self.home.homeInterface = self.home
        self.home.switchTo = lambda _: None
        task = BatchTask(str(video), BatchTaskType.TRANS_SUB)
        task.status = BatchTaskStatus.NEEDS_REVIEW
        task.source_subtitle_path = str(src)
        task.subtitle_output_path = str(src)
        task.subtitle_config = SubtitleConfig(need_translate=True, subtitle_layout="原文在上")
        batch.batch_thread.current_tasks[str(video)] = task
        MainWindow._open_batch_item_in_review(self.home, str(src), str(video))
        self.home.stackedWidget.setCurrentWidget(self.home.task_creation_interface)
        self.home.task_creation_interface._on_resume_session_clicked()
        self.assertEqual(self.ws.batch_review_file_path, str(video))
        self.assertEqual(self.ws.batch_review_layout, "原文在上")
        self.assertIn("继续此批量任务", self.review.confirm_synthesis_btn.text())
        batch.batch_thread.current_tasks.clear()
        generation = self.ws.project_generation
        with patch("app.view.home_interface.InfoBar"):
            self.assertFalse(self.home.resume_last_session(str(src), str(video)))
        self.assertEqual(self.ws.project_generation, generation)

    def test_incremental_log_preserves_selection_and_redacts(self):
        path = self.root / "app.log"
        path.write_bytes(b"existing line\n")
        log = LogInterface(log_dir=self.root)
        self.addCleanup(log.deleteLater)
        log.log_text.selectAll()
        with path.open("ab") as f:
            f.write(b"more\n2026-10-11 12:22:00 - example - ERROR - api_key=secret\n")
        with patch.object(log.log_text, "setPlainText", wraps=log.log_text.setPlainText) as reset:
            log.update_log()
            reset.assert_not_called()
        self.assertEqual(log.log_text.textCursor().selectedText(), "existing line")
        self.assertEqual(log._error_block_numbers, [2])
        self.assertNotIn("secret", log.log_text.toPlainText())
