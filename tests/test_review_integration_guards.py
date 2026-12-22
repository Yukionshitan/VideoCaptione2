"""Offline checks for the shared review actions and derived-file retention."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox, QWidget
from qfluentwidgets import FluentIcon

from app.common.config import cfg
from app.components.LineEditSettingCard import LineEditSettingCard, qconfig
from app.components.subtitle_edit_controls import (
    OutputReviewSummary, _jump_to_risk, confirm_export_path, confirm_subtitle_output,
)
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, compute_basis_text_hash
from app.core.storage.review_cleanup import _CHECKPOINT, _prune
from app.core.subtitle_processor.review_assistant import comparison_context
from app.core.subtitle_processor.review_policy import ReviewQueueItem
from app.thread.review_threads import ShadowVerifierJobs
from app.view.home_interface import HomeInterface
from app.view.main_window import MainWindow
from app.view.setting_interface import LLMConnectionThread, SettingInterface
from app.view.subtitle_interface import SubtitleInterface


class ReviewActions(unittest.TestCase):
    def widget(self, kind):
        widget = kind()
        self.addCleanup(application.processEvents)
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        return widget

    def test_missing_shadow_uses_shared_worker_and_ignores_old_result(self):
        ui = self.widget(SubtitleInterface)
        ui.workspace.subtitle_path = "offline.srt"
        ui.setAttribute(Qt.WA_DontShowOnScreen)
        ui.show()
        jobs = ShadowVerifierJobs.for_workspace(ui.workspace)
        with patch.object(jobs, "request") as request, patch.object(
                ui.project_service, "load_or_run_shadow_verifier") as blocking, patch(
                "app.components.shadow_verifier_dialog.ShadowVerifierDialog") as dialog:
            ui.open_shadow_verifier_dialog()
            request.assert_called_once_with(force=True)
            blocking.assert_not_called()
            ui.workspace.project_generation += 1
            ui.workspace.shadow_report = object()
            jobs.completed.emit(NS(has_reliable_evidence=True), "")
            dialog.assert_not_called()
            ui.open_shadow_verifier_dialog()
            dialog.return_value.exec_.assert_called_once()
            self.assertEqual(request.call_count, 1)

    def test_comparison_filters_ignored_proposal_and_stale_neighbours_and_current_row(self):
        rows = {str(i + 1): dict(original_subtitle=f"行{i}", translated_subtitle=f"译{i}",
                                 segment_id=f"s{i}", start_time=i * 1000, end_time=i * 1000 + 900)
                for i in range(6)}
        rows["2"].update(review_status="ignored")
        rows["3"].update(original_asr_text="原始", correction_decision="accepted", review_status="frozen")
        rows["4"].update(translation_basis="proposed_correction")
        rows["5"].update(basis_text_hash=compute_basis_text_hash("历史"))
        item = ReviewQueueItem("i", "verifier", "asr", "high", "title", "", 3000, 3900,
                               row_index=2, segment_id="s3")
        context = comparison_context(rows, item)
        self.assertEqual(context["before"], [("行0", "译0"), ("原始", "")])
        self.assertEqual(context["after"], [("行4", ""), ("行5", "译5")])
        self.assertEqual(context["current_translation"], "")
        item.row_index, item.segment_id = -1, ""
        self.assertEqual(comparison_context(rows, item), dict(context, original_asr_text=""))

    def test_clean_unscanned_export_and_stale_retranslation(self):
        data = {"1": {"original_subtitle": "行", "translated_subtitle": "译", "start_time": 0, "end_time": 900}}
        model = NS(_data=data)
        view = NS(workspace=NS(task=None), model=model, tr=lambda text: text, retranslate_selected_rows=Mock())
        with patch("app.components.subtitle_edit_controls.InfoBar") as bar, patch(
                "app.components.subtitle_edit_controls.QMessageBox") as dialog:
            self.assertTrue(confirm_subtitle_output(view, all_layouts=True))
            bar.warning.assert_not_called()
            dialog.assert_not_called()
            data["1"].update(basis_status="mismatch")
            action = object()
            dialog.return_value.addButton.side_effect = [action, object(), object()]
            dialog.return_value.clickedButton.return_value = action
            self.assertFalse(confirm_subtitle_output(view, all_layouts=True))
            view.retranslate_selected_rows.assert_called_once_with([0])

    def test_export_to_main_and_filtered_table_jump(self):
        ui = self.widget(SubtitleInterface)
        ui.model.update_all(ASRData([ASRDataSeg("行", 0, 900, "译")]).to_json())
        ui._set_review_filter("failed")
        _jump_to_risk(ui, OutputReviewSummary((), (0,), (), (), 0, 1))
        self.assertEqual(ui._review_filter, "all")
        self.assertFalse(ui.subtitle_table.isRowHidden(0))
        self.assertEqual(ui.subtitle_table.currentIndex().row(), 0)
        with patch.object(ui.project_service, "resolve_save_target", return_value="out.srt"), patch(
                "app.components.subtitle_edit_controls.confirm_subtitle_output") as confirm:
            confirm_export_path(ui, "./out.srt", "srt")
            confirm.assert_called_once_with(ui, main_output=True)

    def test_jump_opens_source_tab_from_translation_and_selects_gap(self):
        home = self.widget(HomeInterface)
        ws = home.subtitle_workspace
        ws.model.update_all(ASRData([ASRDataSeg("行", 0, 900, "译")]).to_json())
        ws.gap_records = [dict(gap_id="test", start_ms=1200, end_ms=1800, text="漏句", resolution="pending")]
        item = next(it for it in ws.review_service.build_queue(scope="source") if it.gap_id == "test")
        home.open_subtitle_review()
        _jump_to_risk(home.subtitle_review_interface, OutputReviewSummary((), (), (), ((0, item.item_id),), 0, 1))
        page = home.asr_review_interface
        self.assertIs(home.stackedWidget.currentWidget(), page)
        self.assertGreaterEqual(page.queue_table.currentRow(), 0)
        self.assertEqual(page._items[page.queue_table.currentRow()].item_id, item.item_id)

    def test_exit_cancel_keeps_glossary_and_style(self):
        window = self.widget(QWidget)
        workbench = Mock()
        workbench.has_unsaved_changes.return_value = True
        window.glossaryInterface = NS(workbench=workbench)
        with patch("app.view.main_window.QMessageBox") as prompt:
            prompt.return_value.clickedButton.return_value = None
            self.assertFalse(MainWindow._confirm_subtitle_close(window))
            workbench.save_changes.assert_not_called()
        window.subtitleStyleInterface = NS(_style_dirty=True, _save_selected_style=Mock())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
            self.assertFalse(MainWindow._confirm_subtitle_close(window))
            window.subtitleStyleInterface._save_selected_style.assert_not_called()

    def test_setting_card_debounces_and_keeps_password_paste(self):
        card = LineEditSettingCard(cfg.openai_api_key, FluentIcon.LINK, "凭据", password=True)
        self.addCleanup(card.deleteLater)
        self.assertEqual(card.lineEdit.contextMenuPolicy(), Qt.DefaultContextMenu)
        self.assertIn("凭据", card.lineEdit.viewButton.toolTip())
        with patch.object(qconfig, "set") as save:
            card.lineEdit.setText("a")
            card.lineEdit.setText("ab")
            save.assert_not_called()
            card.lineEdit.editingFinished.emit()
            save.assert_called_once_with(cfg.openai_api_key, "ab")
            self.assertFalse(card._save_timer.isActive())

    def test_connection_results_cannot_update_a_different_service(self):
        ui = self.widget(SettingInterface)
        with patch.object(LLMConnectionThread, "start"), patch.object(
                ui, "_connection_inputs", side_effect=[("a", "https://example.invalid", "", "m"),
                                                      ("b", "https://example.invalid", "", "m")]), patch(
                "app.view.setting_interface.InfoBar") as bar:
            ui.checkLLMConnection()
            ui.connection_thread.result.emit(True, "ok", ["wrong"])
            self.assertTrue(ui.checkLLMConnectionCard.button.isEnabled())
            bar.success.assert_not_called()


class ReviewRetention(unittest.TestCase):
    def test_without_database_old_artifacts_only_and_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache" / "semantic_review"
            audit = root / "logs" / "hallucination"
            cache.mkdir(parents=True)
            audit.mkdir(parents=True)
            stem = "01234567-" + "a" * 32
            old = [audit / (stem + suffix) for suffix in (".json", ".evidence.json", "-unresolved.json")]
            old.append(cache / ("b" * 64 + ".json"))
            unrelated = audit / "notes.json"
            for path in [*old, unrelated]:
                path.write_text("[]")
                os.utime(path, (1000, 1000))
            current = cache / ("c" * 64 + ".json")
            current.write_text("[]")
            MainWindow._run_startup_cache_cleanup(cache.parent, audit.parent)
            self.assertTrue(current.exists() and unrelated.exists())
            self.assertFalse(any(path.exists() for path in old))
            _prune(cache, _CHECKPOINT, cutoff=0, max_bytes=1)
            self.assertFalse(current.exists())
