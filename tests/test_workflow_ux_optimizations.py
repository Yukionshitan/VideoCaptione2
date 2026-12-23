# -*- coding: utf-8 -*-
"""Tests for workflow & UI UX optimizations:
- Silent auto-save on exit (+ fallback to prompt on error/processing or when disabled)
- Home last-session resume banner
- Review checklist multi-select & batch translation correction actions (Review & ASR pages)
- Dynamic 5-step vs 6-step workflow tabs, streamlined review/translation UI, and soft-subtitle direct completion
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
from PyQt5.QtCore import QEvent, QItemSelectionModel, Qt
from PyQt5.QtGui import QKeyEvent
from PyQt5.QtWidgets import QAbstractItemView, QWidget
from qfluentwidgets import PrimaryPushButton
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    RowRetranscribeResult,
)
from app.core.subtitle_processor.agent_reviewer import export_agent_review_pack
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.subtitle_workspace import SubtitleWorkspace
from app.view.home_interface import HomeInterface
from app.view.main_window import MainWindow
from app.view.setting_interface import SettingInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface
from app.view.task_creation_interface import (
    TaskCreationInterface,
    _clear_last_session,
    _load_last_session,
    _save_last_session,
)


class _IsolatedUXCase(unittest.TestCase):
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


class ExitAutoSaveTests(_IsolatedUXCase):
    def test_exit_from_review_preserves_raw_file_when_every_row_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "movie.raw.srt"
            ASRData([ASRDataSeg("元の台詞", 1000, 2500)]).to_srt(save_path=str(source))
            raw_bytes = source.read_bytes()
            cfg.set(cfg.auto_save_on_exit, True, save=False)
            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                self.addCleanup(home.close)
                review = home.subtitle_review_interface
                self.assertTrue(review.load_subtitle_file(str(source)))
                home.open_subtitle_review()
                self.assertTrue(home.subtitle_workspace.edit_service.update_translation(0, "中文对白"))
                output = Path(review.save_current_subtitle(notify=False, freeze_all=True))
                self.assertTrue(output.read_bytes())
                with patch("app.view.subtitle_review_interface.InfoBar.success"):
                    self.assertEqual(review.mark_rows_ignored([0]), 1)
                window = SimpleNamespace(homeInterface=home, tr=lambda text: text)
                with patch("app.view.main_window.QMessageBox") as prompt:
                    self.assertTrue(MainWindow._confirm_subtitle_close(window))
                    prompt.assert_not_called()
                self.assertEqual(source.read_bytes(), raw_bytes)
                self.assertEqual(output.read_bytes(), b"")

    def test_exit_keeps_asr_dismissals_and_prompts_if_synthesis_is_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "movie.raw.srt"
            ASRData([ASRDataSeg("元の台詞", 1000, 2500)]).to_srt(save_path=str(source))
            raw_bytes = source.read_bytes()
            cfg.set(cfg.auto_save_on_exit, True, save=False)
            home = HomeInterface()
            self._widgets.append(home)
            ws = home.subtitle_workspace
            ws.project_service.load_subtitle_project(str(source), restore_reviewed=False)
            evidence = ASRVerificationEvidence(
                evidence_id="e1", segment_id=ws.model._data["1"]["segment_id"], start_ms=1000, end_ms=2500,
                suspect_type="disagreement", error_category="recognition_error", primary_text="元の台詞",
                secondary_text="異なる台詞", decision="shadow_candidate_recognition_error",
            )
            ws.set_shadow_report(SimpleNamespace(evidence=[evidence]))
            self.assertTrue(home.asr_review_interface.keep_selected_original())
            self.assertTrue(ws.review_metadata_dirty)
            self.assertFalse(ws.dirty)
            self.assertTrue(ws.project_service.save_review_draft())
            reopened = SubtitleWorkspace(model=SubtitleTableModel(""))
            reopened.project_service.load_subtitle_project(str(source), restore_reviewed=False)
            self.assertTrue(reopened.review_metadata_dirty)
            self.assertFalse(reopened.dirty)
            self.assertEqual(reopened.persistent_review_dismissals, ws.persistent_review_dismissals)
            window = SimpleNamespace(homeInterface=home, tr=lambda text: text)
            with patch("app.view.main_window.QMessageBox") as prompt:
                self.assertTrue(MainWindow._confirm_subtitle_close(window))
                prompt.assert_not_called()
            self.assertEqual(source.read_bytes(), raw_bytes)
            state, _ = ProjectTranslationState.load(str(source))
            self.assertEqual(len(state.agent_review_dismissals), 1)
            home.video_synthesis_interface.is_processing = True
            try:
                for dirty in (False, True):
                    ws.dirty = dirty
                    with patch("app.view.main_window.QMessageBox") as prompt_type, patch.object(
                        MainWindow, "_save_workspace_for_exit"
                    ) as auto_save:
                        prompt = prompt_type.return_value
                        cancel = object()
                        prompt.addButton.side_effect = [Mock(), Mock(), Mock(), cancel] if dirty else [Mock(), cancel]
                        prompt.clickedButton.return_value = cancel
                        self.assertFalse(MainWindow._confirm_subtitle_close(window))
                        auto_save.assert_not_called()
            finally:
                ws.dirty = False
                home.video_synthesis_interface.is_processing = False

    def test_exit_auto_saves_silently_by_default_and_falls_back_on_conflict_or_disable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "episode.srt"
            ASRData([ASRDataSeg("元の台詞", 0, 1500, "原译文")]).to_srt(save_path=str(srt))

            home = HomeInterface()
            self._widgets.append(home)
            ws = home.subtitle_workspace
            ws.project_service.load_subtitle_project(str(srt))

            # 1. Default auto_save_on_exit=True saves silently with NO confirmation popup
            cfg.set(cfg.auto_save_on_exit, True, save=False)
            self.assertTrue(ws.edit_service.update_translation(0, "自动保存的新译文"))
            self.assertTrue(ws.dirty)
            fake_win = SimpleNamespace(homeInterface=home, tr=lambda s: s)
            with patch("app.view.main_window.QMessageBox") as prompt_cls:
                ok = MainWindow._confirm_subtitle_close(fake_win)
                prompt_cls.assert_not_called()
            self.assertTrue(ok)
            self.assertFalse(ws.dirty)
            self.assertIn("自动保存的新译文", srt.read_text(encoding="utf-8"))

            # 2. Save conflict during exit auto-save falls back to QMessageBox so edits are not lost
            self.assertTrue(ws.edit_service.update_translation(0, "冲突中的新译文"))
            state, state_path = ProjectTranslationState.load(str(srt))
            with state.saving(state_path):
                pass
            with (
                patch("app.view.subtitle_review_interface.InfoBar.error"),
                patch("app.view.main_window.QMessageBox") as prompt_cls,
            ):
                prompt = prompt_cls.return_value
                save_btn, draft_btn, discard_btn, cancel_btn = (
                    SimpleNamespace(setEnabled=lambda *_: None),
                    object(),
                    object(),
                    object(),
                )
                prompt.addButton.side_effect = [save_btn, draft_btn, discard_btn, cancel_btn]
                prompt.clickedButton.return_value = cancel_btn
                ok_conflict = MainWindow._confirm_subtitle_close(fake_win)
                prompt_cls.assert_called_once()
            self.assertFalse(ok_conflict)
            self.assertTrue(ws.dirty)

            # 3. With auto_save_on_exit=False, closing prompts confirmation dialog as before
            ws.project_service.load_subtitle_project(str(srt))
            cfg.set(cfg.auto_save_on_exit, False, save=False)
            self.assertTrue(ws.edit_service.update_translation(0, "手动确认保存的译文"))
            with patch("app.view.main_window.QMessageBox") as prompt_cls:
                prompt = prompt_cls.return_value
                save_btn, draft_btn, discard_btn, cancel_btn = (
                    SimpleNamespace(setEnabled=lambda *_: None),
                    object(),
                    object(),
                    object(),
                )
                prompt.addButton.side_effect = [save_btn, draft_btn, discard_btn, cancel_btn]
                prompt.clickedButton.return_value = save_btn
                ok_manual = MainWindow._confirm_subtitle_close(fake_win)
                prompt_cls.assert_called_once()
            self.assertTrue(ok_manual)
            self.assertFalse(ws.dirty)
            self.assertIn("手动确认保存的译文", srt.read_text(encoding="utf-8"))

    def test_settings_exposes_auto_save_on_exit_switch(self):
        settings = SettingInterface()
        self._widgets.append(settings)
        self.assertTrue(hasattr(settings, "autoSaveOnExitCard"))
        self.assertIs(settings.autoSaveOnExitCard.configItem, cfg.auto_save_on_exit)


class LastSessionResumeTests(_IsolatedUXCase):
    def test_home_resume_card_loads_last_subtitle_directly_into_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session_file = root / "last_session.json"
            srt = root / "resume_demo.srt"
            vid = root / "resume_demo.mp4"
            vid.write_bytes(b"video")
            ASRData([ASRDataSeg("おはよう", 0, 1200, "早安")]).to_srt(save_path=str(srt))

            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", session_file):
                _save_last_session(str(srt), str(vid))
                loaded_meta = _load_last_session()
                self.assertIsNotNone(loaded_meta)
                self.assertEqual(loaded_meta["subtitle_path"], str(srt))

                home = HomeInterface()
                self._widgets.append(home)
                tc = home.task_creation_interface
                self.assertFalse(tc.resume_card.isHidden())
                self.assertIn("resume_demo.srt", tc.resume_title_label.text())
                # Strictly 1 PrimaryPushButton on TaskCreationInterface
                self.assertEqual(tc.findChildren(PrimaryPushButton), [tc.start_button])

                tc.resume_button.click()
                self.assertIs(home.stackedWidget.currentWidget(), home.subtitle_review_interface)
                self.assertEqual(home.subtitle_workspace.subtitle_path, str(srt))
                self.assertEqual(home.subtitle_workspace.audition_media_path, str(vid))

                tc._on_dismiss_resume_clicked()
                self.assertTrue(tc.resume_card.isHidden())
                self.assertIsNone(_load_last_session())
                _clear_last_session()


class ChecklistMultiSelectTests(_IsolatedUXCase):
    def _select_queue_rows(self, table, rows):
        sel_model = table.selectionModel()
        sel_model.clearSelection()
        for r in rows:
            idx = table.model().index(r, 0)
            sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
        if rows:
            sel_model.setCurrentIndex(table.model().index(rows[-1], 0), QItemSelectionModel.NoUpdate)
        self.app.processEvents()

    def test_review_checklist_multiselect_batch_adopt_reject_dismiss_and_agent_scope(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        self.assertEqual(review.queue_table.selectionMode(), QAbstractItemView.ExtendedSelection)

        review.model.update_all({
            "1": {
                "start_time": 1000, "end_time": 2500, "segment_id": "s1",
                "original_subtitle": "雨の刃1", "corrected_text": "破滅の刃1",
                "translated_subtitle": "破灭之刃1",
            },
            "2": {
                "start_time": 3000, "end_time": 4500, "segment_id": "s2",
                "original_subtitle": "雨の刃2", "corrected_text": "破滅の刃2",
                "translated_subtitle": "破灭之刃2",
            },
            "3": {
                "start_time": 5000, "end_time": 6500, "segment_id": "s3",
                "original_subtitle": "雨の刃3", "corrected_text": "破滅の刃3",
                "translated_subtitle": "破灭之刃3",
            },
            "4": {
                "start_time": 7000, "end_time": 8500, "segment_id": "s4",
                "original_subtitle": "変な文4", "translated_subtitle": "奇怪译文4",
                "translation_note": "待复核4",
            },
        })
        # Filter to "译文与校正" -> 4 items (row 4 is high priority, rows 1-3 are medium priority)
        review._set_queue_filter("translation")
        self.assertEqual(review.queue_table.rowCount(), 4)
        self.assertIn("→", review.queue_table.item(1, 3).text())

        # Multi-select 2 correction items (visual rows 1 & 2 -> subtitle rows 0 & 1)
        self._select_queue_rows(review.queue_table, [1, 2])
        self.assertFalse(review.batch_selection_panel.isHidden())
        self.assertTrue(review.single_inspector_widget.isHidden())
        self.assertIn("2", review.batch_title_label.text())
        self.assertFalse(review.batch_adopt_btn.isHidden())
        self.assertIn("(2)", review.batch_adopt_btn.text())
        self.assertEqual(review.findChildren(PrimaryPushButton), [review.confirm_synthesis_btn])

        # Agent export kwargs & batch_retranscribe_rows honor queue multi-selection
        export_kwargs = review._build_agent_export_kwargs()
        self.assertEqual(export_kwargs["selected_rows"], [0, 1])
        with patch.object(review, "retranscribe_selected_rows") as mock_relisten:
            review.batch_retranscribe_rows()
            mock_relisten.assert_called_once_with([0, 1], multipass_mode=True, auto_chinese_gloss=False)

        # Batch adopt ONLY the 2 selected corrections -> row 3's correction remains untouched!
        with patch("app.view.subtitle_review_interface.InfoBar.success"):
            review.batch_adopt_btn.click()
        self.assertEqual(review.model._data["1"]["original_subtitle"], "破滅の刃1")
        self.assertEqual(review.model._data["2"]["original_subtitle"], "破滅の刃2")
        self.assertEqual(review.model._data["3"]["original_subtitle"], "雨の刃3")
        self.assertEqual(review.model._data["3"].get("corrected_text"), "破滅の刃3")
        # Remaining queue has 2 items (row 4 note + row 3 correction) and inspector returns to single mode
        self.assertEqual(review.queue_table.rowCount(), 2)
        self.assertTrue(review.batch_selection_panel.isHidden())
        self.assertFalse(review.single_inspector_widget.isHidden())

        # Multi-select both remaining items and batch dismiss them in one click
        self._select_queue_rows(review.queue_table, [0, 1])
        self.assertFalse(review.batch_selection_panel.isHidden())
        with patch("app.view.subtitle_review_interface.InfoBar.info"):
            review.batch_dismiss_btn.click()
        self.assertEqual(review.queue_table.rowCount(), 0)

    def test_mixed_queue_scope_and_gap_only_operations_never_use_other_rows(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        review.model.update_all(ASRData([
            ASRDataSeg("最初の台詞", 1000, 2000, "第一句", segment_id="s1", translation_note="待核查"),
            ASRDataSeg("別の台詞", 8000, 9000, "其他句", segment_id="s2", translation_note="待核查"),
        ]).to_json())
        gaps = [GapReviewCue(
            start, start + 1000, "補足です", "補足です", reason="agreed",
            suggested="補足です", gap_id=f"g{start}", tier=TIER_AGREED,
        ) for start in (3200, 5500)]
        review.workspace.set_gap_review_state([cue.to_record() for cue in gaps], scan_rows=gaps)
        row = next(i for i, item in enumerate(review._visible_items) if item.segment_id == "s1")
        gap_rows = [i for i, item in enumerate(review._visible_items) if item.source == "gap"]
        self.assertEqual(len(gap_rows), 2)
        with tempfile.TemporaryDirectory() as tmp:
            self._select_queue_rows(review.queue_table, [row, gap_rows[0]])
            export = review._build_agent_export_kwargs()
            export.update(pack_dir=Path(tmp), slice_audio=False)
            pack = export_agent_review_pack(**export)
            self.assertEqual(len(pack.items), 2)
            self.assertEqual({item.segment_id for item in pack.items if item.segment_id}, {"s1"})
            self.assertEqual({item.gap_id for item in pack.items if item.gap_id}, {gaps[0].gap_id})
            with patch.object(review, "retranscribe_selected_rows") as relisten:
                review.batch_retranscribe_rows()
                relisten.assert_called_once_with([0], multipass_mode=True, auto_chinese_gloss=False)

            self._select_queue_rows(review.queue_table, gap_rows)
            export = review._build_agent_export_kwargs()
            export.update(pack_dir=Path(tmp), slice_audio=False)
            pack = export_agent_review_pack(**export)
            self.assertEqual({item.gap_id for item in pack.items}, {cue.gap_id for cue in gaps})
            self._select_queue_rows(review.subtitle_table, [1])
            self._select_queue_rows(review.queue_table, gap_rows)
            with patch.object(review.queue_table, "hasFocus", return_value=True), patch.object(
                review, "retranslate_selected_rows"
            ) as retranslate:
                review.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_R, Qt.ControlModifier))
                retranslate.assert_not_called()

        notifications = Mock()
        review.workspace.gap_scan_changed.connect(notifications)
        with patch("app.view.subtitle_review_interface.InfoBar.info"):
            self.assertEqual(review.dismiss_selected_queue_items(), 2)
        notifications.assert_called_once()
        self.assertTrue(review.workspace.review_metadata_dirty)

    def test_asr_review_queue_supports_multiselect_batch_keep_and_adopt(self):
        home = HomeInterface()
        self._widgets.append(home)
        asr = home.asr_review_interface
        ws = home.subtitle_workspace
        self.assertEqual(asr.queue_table.selectionMode(), QAbstractItemView.ExtendedSelection)

        ws.model.update_all({
            "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "雨の刃", "translated_subtitle": "", "segment_id": "a1"},
            "2": {"start_time": 3000, "end_time": 4000, "original_subtitle": "前回", "translated_subtitle": "", "segment_id": "a2"},
        })
        ws.set_shadow_report(SimpleNamespace(evidence=[
            ASRVerificationEvidence(
                evidence_id="e1", segment_id="a1", start_ms=1000, end_ms=2000,
                suspect_type="disagreement", error_category="recognition_error",
                primary_text="雨の刃", secondary_text="破滅の刃", decision="shadow_candidate_recognition_error",
            ),
            ASRVerificationEvidence(
                evidence_id="e2", segment_id="a2", start_ms=3000, end_ms=4000,
                suspect_type="disagreement", error_category="recognition_error",
                primary_text="前回", secondary_text="全巻", decision="shadow_candidate_recognition_error",
            ),
        ]))
        self.assertEqual(asr.queue_table.rowCount(), 2)
        asr.queue_table.selectAll()
        self.app.processEvents()
        self.assertIn("(2)", asr.adopt_candidate_btn.text())
        self.assertTrue(asr.adopt_selected_candidate())
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "破滅の刃")
        self.assertEqual(ws.model._data["2"]["original_subtitle"], "全巻")
        self.assertEqual(asr.queue_table.rowCount(), 0)


class UIStreamliningTests(_IsolatedUXCase):
    def test_home_hides_asr_tab_by_default_and_shows_it_in_pro_mode(self):
        cfg.set(cfg.asr_review_mode, "smart", save=False)
        home = HomeInterface()
        self._widgets.append(home)

        self.assertTrue(home.pivot.widget("ASRReviewInterface").isHidden())
        self.assertEqual(home.pivot.widget("SubtitleInterface").text(), "3  字幕翻译")
        self.assertEqual(home.pivot.widget("SubtitleReviewInterface").text(), "4  字幕审校")
        self.assertEqual(home.pivot.widget("VideoSynthesisInterface").text(), "5  视频合成")

        # Switching to pro mode reveals ASR tab and renumbers cleanly to 6 steps
        cfg.set(cfg.asr_review_mode, "pro", save=False)
        self.assertFalse(home.pivot.widget("ASRReviewInterface").isHidden())
        self.assertEqual(home.pivot.widget("ASRReviewInterface").text(), "3  ASR 核查")
        self.assertEqual(home.pivot.widget("SubtitleInterface").text(), "4  字幕翻译")
        self.assertEqual(home.pivot.widget("SubtitleReviewInterface").text(), "5  字幕审校")
        self.assertEqual(home.pivot.widget("VideoSynthesisInterface").text(), "6  视频合成")

        # Embedded SubtitleInterface hides redundant audition/retranscribe/review controls
        tr = home.subtitle_optimization_interface
        self.assertTrue(tr.audition_button.isHidden())
        self.assertTrue(tr.retranscribe_button.isHidden())

    def test_soft_subtitle_confirm_finishes_in_place_without_jumping_to_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "movie.mp4"
            source_dir = root / "raw"
            source_dir.mkdir()
            raw_srt = source_dir / "movie.raw.srt"
            video.write_bytes(b"video")
            ASRData([ASRDataSeg("おはよう", 0, 1500, "早安")]).to_srt(save_path=str(raw_srt))

            cfg.set(cfg.soft_subtitle, True, save=False)
            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                review = home.subtitle_review_interface
                review.load_subtitle_file(str(raw_srt), video_path=str(video))
                output = root / "movie.srt"
                review.workspace.pending_synthesis = (str(video), str(output))
                home.open_subtitle_review()
                self.assertEqual(_load_last_session()["subtitle_path"], str(raw_srt))

                bar = QWidget(review)
                bar.addWidget = Mock()
                with patch("app.view.subtitle_review_interface.InfoBar.success", return_value=bar):
                    review.confirm_and_proceed_to_synthesis()
                self.assertIs(home.stackedWidget.currentWidget(), review)
                self.assertTrue(output.is_file())
                with patch.object(review, "_open_subtitle_folder") as open_folder:
                    bar.addWidget.call_args.args[0].click()
                    open_folder.assert_called_once_with(str(output))
                self.assertIsNone(_load_last_session())
                self.assertTrue(home.task_creation_interface.resume_card.isHidden())
                home.close()
                self.assertIsNone(_load_last_session())

    def test_synthesis_completion_keeps_newer_review_session(self):
        cfg.set(cfg.soft_subtitle, False, save=False)
        cfg.set(cfg.need_video, True, save=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first.srt"
            second = root / "second.srt"
            video = first.with_suffix(".mp4")
            video.write_bytes(b"test video")
            for path in (first, second):
                ASRData([ASRDataSeg("元の台詞", 1000, 2000)]).to_srt(save_path=str(path))

            with patch("app.view.task_creation_interface.LAST_SESSION_PATH", root / "session.json"):
                home = HomeInterface()
                self._widgets.append(home)
                review = home.subtitle_review_interface
                self.assertTrue(review.load_subtitle_file(str(first), video_path=str(video)))
                home.open_subtitle_review()
                with patch.object(home.video_synthesis_interface, "process"):
                    home.switch_to_video_synthesis(str(video), str(first))
                self.assertIsNotNone(home._synthesis_review_session)
                home.video_synthesis_interface.finished.emit()
                self.assertIsNone(_load_last_session())

                self.assertTrue(review.load_subtitle_file(str(first), video_path=str(video)))
                home.open_subtitle_review()
                with patch.object(home.video_synthesis_interface, "process"):
                    home.switch_to_video_synthesis(str(video), str(first))
                self.assertTrue(review.load_subtitle_file(str(second)))
                home.open_subtitle_review()
                home.video_synthesis_interface.finished.emit()
                self.assertEqual(_load_last_session()["subtitle_path"], str(second))

    def test_review_toggle_subtitle_table_and_save_state_label(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        self.assertFalse(review.subtitle_table.isHidden())
        review.toggle_table_btn.click()
        self.assertTrue(review.subtitle_table.isHidden())
        self.assertEqual(review.toggle_table_btn.text(), "展开全片表")
        review.toggle_table_btn.click()
        self.assertFalse(review.subtitle_table.isHidden())

        review.model.update_all({
            "1": {"start_time": 0, "end_time": 1000, "original_subtitle": "a", "translated_subtitle": "甲"},
        })
        review.workspace.dirty = True
        cfg.set(cfg.auto_save_on_exit, True, save=False)
        self.assertIn("自动保存", review.save_state_label.text())
        cfg.set(cfg.auto_save_on_exit, False, save=False)
        self.assertIn("未保存", review.save_state_label.text())
        review.workspace.dirty = False
        self.assertEqual(review.save_state_label.text(), "已保存")


class BatchRelistenPersistenceTests(_IsolatedUXCase):
    def test_failed_rows_can_retry_while_confirmed_empty_rows_restore_from_cache(self):
        import json
        from app.core.subtitle_workspace import SubtitleWorkspace
        service = SubtitleWorkspace().project_service
        empty = MultiPassRowResult(0, "1", 1000, 2000, "前の行")
        failed = MultiPassRowResult(1, "2", 3000, 4000, "次の行", decode_succeeded=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            service, "relisten_cache_path", return_value=Path(tmp) / "relisten.json"
        ):
            self.assertEqual(service.save_relisten_results([empty, failed]), 1)
            loaded = list(service.load_relisten_cache().values())
            self.assertEqual([(row.row_key, row.candidates) for row in loaded], [("1", [])])
            path = service.relisten_cache_path()
            legacy = json.loads(path.read_text("utf-8"))
            for entry in legacy["entries"].values():
                entry["data"].pop("decode_succeeded")
            path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(service.load_relisten_cache(), {})

    @staticmethod
    def _make_mp(row_index: int, start_ms: int, end_ms: int, current_text: str, new_text: str, gloss: str) -> MultiPassRowResult:
        return MultiPassRowResult(
            row_index=row_index,
            row_key=str(row_index + 1),
            start_ms=start_ms,
            end_ms=end_ms,
            current_text=current_text,
            candidates=[
                MultiPassCandidate(
                    text=new_text,
                    sources=["Whisper(轻声增强)", "Qwen(扩窗重听)"],
                    matches_rejected=False,
                    chinese_gloss=gloss,
                    fit_note="契合剧情",
                ),
                MultiPassCandidate(
                    text=current_text,
                    sources=["Whisper(常规原声)"],
                    matches_rejected=True,
                    chinese_gloss="旧译参考",
                ),
            ],
            whisper_text=new_text,
            qwen_text=new_text,
            recommended_text=new_text,
            status_note="多路重听找到 1 个新候选",
            source_rows=(row_index,),
        )

    def test_batch_relisten_button_is_visible_on_top_command_bar(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        self.assertTrue(hasattr(review, "batch_relisten_button"))
        self.assertIs(review.batch_relisten_button.parentWidget(), review.command_bar)
        self.assertFalse(review.batch_relisten_button.isHidden())
        self.assertEqual(review.batch_relisten_button.text(), "批量重听")
        self.assertFalse(hasattr(review, "batch_relisten_action"))
        self.assertEqual(review.findChildren(PrimaryPushButton), [review.confirm_synthesis_btn])

    def test_batch_relisten_persists_on_dialog_close_and_survives_restart(self):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work_proj" / "subtitle"
            sub_dir.mkdir(parents=True)
            srt = sub_dir / "ep01.srt"
            video = root / "ep01.mp4"
            video.write_bytes(b"unique-video-bytes-for-relisten-test-1")
            ASRData([
                ASRDataSeg("雨の刃", 1000, 2500, "雨之刃"),
                ASRDataSeg("前回", 3000, 4500, "上次"),
            ]).to_srt(save_path=str(srt))

            review = SubtitleReviewInterface()
            self._widgets.append(review)
            self.assertTrue(review.load_subtitle_file(str(srt), video_path=str(video)))

            mp0 = self._make_mp(0, 1000, 2500, "雨の刃", "破滅の刃", "破灭之刃")
            mp1 = self._make_mp(1, 3000, 4500, "前回", "全巻", "全卷")

            # 1. Run batch re-listen and CLOSE/CANCEL the dialog without applying yet
            captured_dialogs = []

            def _wait_and_cancel(dlg):
                captured_dialogs.append(dlg)
                if dlg.worker is not None:
                    self.assertTrue(dlg.worker.wait(3000))
                    self.app.processEvents()
                self.assertEqual(dlg.cancel_btn.text(), "关闭")
                return 0  # QDialog.Rejected (user closed dialog without applying)

            with (
                patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", return_value=[mp0, mp1]) as mock_mp,
                patch("app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", return_value={}),
                patch.object(RowRetranscribeDialog, "exec_", new=_wait_and_cancel),
            ):
                review.retranscribe_selected_rows([0, 1], multipass_mode=True, auto_chinese_gloss=True)
                self.assertEqual(mock_mp.call_count, 1)

            cache_file = review.project_service.relisten_cache_path(media_path=str(video))
            self.assertIsNotNone(cache_file)
            self.assertTrue(cache_file.is_file())

            # Selecting row 0 in the main review page immediately surfaces the persisted candidates
            review.subtitle_table.setCurrentIndex(review.model.index(0, 2))
            self.app.processEvents()
            self.assertFalse(review.multipass_panel.isHidden())
            panel_text = " ".join(lbl.text() for lbl in review.multipass_panel.findChildren(type(review.detail_title_label)))
            self.assertIn("破灭之刃", panel_text)

            # 2. Re-opening batch re-listen restores from cache immediately WITHOUT re-running ASR
            reopened_dialogs = []

            def _verify_cached_and_force_rerun(dlg):
                reopened_dialogs.append((dlg.restored_from_cache, dlg.worker, len(dlg.results)))
                # Trigger manual force rerun ("重新识别") to verify overwrite
                dlg.rerun_btn.click()
                if dlg.worker is not None:
                    self.assertTrue(dlg.worker.wait(3000))
                    self.app.processEvents()
                return 0

            mp0_v2 = self._make_mp(0, 1000, 2500, "雨の刃", "鬼滅の刃", "鬼灭之刃")
            with (
                patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", return_value=[mp0_v2, mp1]) as mock_mp2,
                patch("app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", return_value={}),
                patch.object(RowRetranscribeDialog, "exec_", new=_verify_cached_and_force_rerun),
            ):
                review.retranscribe_selected_rows([0, 1], multipass_mode=True, auto_chinese_gloss=True)
                self.assertEqual(len(reopened_dialogs), 1)
                self.assertTrue(reopened_dialogs[0][0])   # restored_from_cache == True
                self.assertIsNone(reopened_dialogs[0][1]) # no worker launched on initial open
                self.assertEqual(reopened_dialogs[0][2], 2)
                self.assertEqual(mock_mp2.call_count, 1)  # only called after clicking rerun_btn

            # 3. Simulate full app restart with a brand-new SubtitleReviewInterface
            restarted = SubtitleReviewInterface()
            self._widgets.append(restarted)
            self.assertTrue(restarted.load_subtitle_file(str(srt), video_path=str(video)))
            restarted.subtitle_table.setCurrentIndex(restarted.model.index(0, 2))
            self.app.processEvents()
            self.assertFalse(restarted.multipass_panel.isHidden())
            restarted_text = " ".join(lbl.text() for lbl in restarted.multipass_panel.findChildren(type(restarted.detail_title_label)))
            self.assertIn("鬼灭之刃", restarted_text)

            # Agent export kwargs also picks up persisted multi-pass cache after restart
            export_kwargs = restarted._build_agent_export_kwargs()
            self.assertIn((restarted.workspace.project_generation, 0, "雨の刃"), export_kwargs["multipass_cache"])

            # 4. Editing original text invalidates the cached panel cleanly
            self.assertTrue(restarted.model.setData(restarted.model.index(0, 2), "鬼滅の刃"))
            self.app.processEvents()
            self.assertTrue(restarted.multipass_panel.isHidden())

    def test_batch_relisten_partial_cache_hit_only_runs_uncached_rows(self):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work_proj" / "subtitle"
            sub_dir.mkdir(parents=True)
            srt = sub_dir / "ep02.srt"
            video = root / "ep02.mp4"
            video.write_bytes(b"unique-video-bytes-for-relisten-test-2")
            ASRData([
                ASRDataSeg("雨の刃", 1000, 2500, "雨之刃"),
                ASRDataSeg("前回", 3000, 4500, "上次"),
            ]).to_srt(save_path=str(srt))

            review = SubtitleReviewInterface()
            self._widgets.append(review)
            self.assertTrue(review.load_subtitle_file(str(srt), video_path=str(video)))

            mp0 = self._make_mp(0, 1000, 2500, "雨の刃", "破滅の刃", "破灭之刃")
            mp1 = self._make_mp(1, 3000, 4500, "前回", "全巻", "全卷")
            # Seed cache with row 0 only
            self.assertEqual(review.project_service.save_relisten_results([mp0], mode="qwen_fast_v1", media_path=str(video)), 1)

            seen_payloads = []

            def _fake_mp(media_path, rows_payload, *args, **kwargs):
                seen_payloads.append(list(rows_payload))
                return [mp1]

            table_counts = []

            def _wait_and_inspect(dlg):
                self.assertIsNotNone(dlg.worker)
                self.assertTrue(dlg.worker.wait(3000))
                self.app.processEvents()
                table_counts.append((len(dlg.results), [r.row_index for r in dlg.results]))
                return 0

            with (
                patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", side_effect=_fake_mp),
                patch("app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", return_value={}),
                patch.object(RowRetranscribeDialog, "exec_", new=_wait_and_inspect),
            ):
                review.retranscribe_selected_rows([0, 1], multipass_mode=True, auto_chinese_gloss=True)

            # Worker only ran row 1 (missing from cache), while dialog merged both row 0 & row 1
            self.assertEqual(len(seen_payloads), 1)
            self.assertEqual([item[0] for item in seen_payloads[0]], [1])
            self.assertEqual(table_counts, [(2, [0, 1])])
            loaded = review.project_service.load_relisten_cache(media_path=str(video))
            self.assertEqual(len(loaded), 2)

    def test_inline_multipass_relisten_persists_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work_proj" / "subtitle"
            sub_dir.mkdir(parents=True)
            srt = sub_dir / "ep03.srt"
            video = root / "ep03.mp4"
            video.write_bytes(b"unique-video-bytes-for-relisten-test-3")
            ASRData([ASRDataSeg("雨の刃", 1000, 2500, "雨之刃")]).to_srt(save_path=str(srt))

            review = SubtitleReviewInterface()
            self._widgets.append(review)
            self.assertTrue(review.load_subtitle_file(str(srt), video_path=str(video)))
            review.subtitle_table.setCurrentIndex(review.model.index(0, 2))
            self.app.processEvents()

            mp0 = self._make_mp(0, 1000, 2500, "雨の刃", "破滅の刃", "破灭之刃")
            with (
                patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", return_value=[mp0]),
                patch("app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", return_value={}),
            ):
                review.start_inline_multipass_relisten()
                self.assertIsNotNone(review._local_worker)
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()

            restarted = SubtitleReviewInterface()
            self._widgets.append(restarted)
            self.assertTrue(restarted.load_subtitle_file(str(srt), video_path=str(video)))
            restarted.subtitle_table.setCurrentIndex(restarted.model.index(0, 2))
            self.app.processEvents()
            self.assertFalse(restarted.multipass_panel.isHidden())
            panel_text = " ".join(lbl.text() for lbl in restarted.multipass_panel.findChildren(type(restarted.detail_title_label)))
            self.assertIn("破灭之刃", panel_text)


class BatchRelistenScopeSelectionTests(_IsolatedUXCase):
    def _build_mixed_review(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        # Rows 1-2: translation HIGH (translation_note)
        # Row 3: translation MEDIUM (corrected_text) AND ASR HIGH (repetition) -> cross-category test!
        # Row 4: translation MEDIUM (corrected_text) only
        # Row 5: ASR HIGH (repetition) only
        # Row 6: ASR MEDIUM (weak_speech) only
        review.model.update_all({
            "1": {
                "start_time": 1000, "end_time": 2000, "segment_id": "s1",
                "original_subtitle": "もっとついてよ", "translated_subtitle": "请再多跟紧一点",
                "translation_note": "连续重复 3 次，疑似幻觉",
            },
            "2": {
                "start_time": 3000, "end_time": 4000, "segment_id": "s2",
                "original_subtitle": "いく", "translated_subtitle": "去!",
                "translation_note": "需复核译文",
            },
            "3": {
                "start_time": 5000, "end_time": 6000, "segment_id": "s3",
                "original_subtitle": "雨の刃", "corrected_text": "破滅の刃",
                "translated_subtitle": "破灭之刃",
            },
            "4": {
                "start_time": 7000, "end_time": 8000, "segment_id": "s4",
                "original_subtitle": "前回", "corrected_text": "全巻",
                "translated_subtitle": "全卷",
            },
            "5": {
                "start_time": 9000, "end_time": 10000, "segment_id": "s5",
                "original_subtitle": "あああああ", "translated_subtitle": "啊啊啊啊啊",
            },
            "6": {
                "start_time": 11000, "end_time": 12000, "segment_id": "s6",
                "original_subtitle": "小さい声", "translated_subtitle": "小声说",
            },
        })
        review.workspace.set_shadow_report(SimpleNamespace(evidence=[
            ASRVerificationEvidence(
                evidence_id="ev-s3-high", segment_id="s3", start_ms=5000, end_ms=6000,
                suspect_type="repetition", error_category="recognition_error",
                primary_text="雨の刃", secondary_text="破滅の刃",
                decision="shadow_candidate_recognition_error",
                reason_codes=("phrase_repetition_loop",),
            ),
            ASRVerificationEvidence(
                evidence_id="ev-s5-high", segment_id="s5", start_ms=9000, end_ms=10000,
                suspect_type="repetition", error_category="recognition_error",
                primary_text="あああああ", secondary_text="やめて",
                decision="shadow_candidate_recognition_error",
                reason_codes=("single_kana_loop",),
            ),
            ASRVerificationEvidence(
                evidence_id="ev-s6-med", segment_id="s6", start_ms=11000, end_ms=12000,
                suspect_type="weak_speech", error_category="recognition_error",
                primary_text="小さい声", secondary_text="",
                decision="shadow_candidate_weak_speech",
                reason_codes=("weak_speech",),
            ),
        ]))
        self.app.processEvents()
        return review

    def test_combinable_high_priority_filter_and_select_high_button_on_translation_tab(self):
        review = self._build_mixed_review()
        review._set_queue_filter("translation")
        self.assertEqual(review.queue_table.rowCount(), 4)  # rows 0,1 (HIGH) + rows 2,3 (MEDIUM)
        self.assertFalse(review.select_high_queue_btn.isHidden())
        self.assertIn("2", review.select_high_queue_btn.text())

        # Clicking "选高优先" selects ONLY the 2 translation HIGH rows and exposes batch relisten
        review.select_high_queue_btn.click()
        self.app.processEvents()
        self.assertFalse(review.batch_selection_panel.isHidden())
        self.assertEqual(review._editable_rows_from_items(review._selected_queue_items()), [0, 1])
        self.assertEqual(review.batch_relisten_queue_btn.text(), "批量重听 (2)")

        # Checking "仅看高优先" narrows the translation tab directly to ONLY its 2 high-priority items
        review.high_priority_only_checkbox.setChecked(True)
        self.app.processEvents()
        self.assertEqual([it.row_index for it in review._visible_items], [0, 1])
        self.assertTrue(review.select_high_queue_btn.isHidden())
        self.assertIn("译文与校正 · 仅高优先", review.queue_summary_label.text())

        # Switching to ASR tab while "仅看高优先" stays checked shows ONLY ASR high-priority rows (rows 2 & 4)
        review._set_queue_filter("asr")
        self.app.processEvents()
        self.assertEqual([it.row_index for it in review._visible_items], [2, 4])

    def test_top_batch_relisten_button_opens_scope_picker_with_exact_category_priority_and_cache(self):
        from app.components.row_retranscribe_dialog import BatchRelistenScopeDialog

        review = self._build_mixed_review()
        # Seed multipass cache for row 0 so cache status & "仅选未缓存行" are exercised
        mp0 = BatchRelistenPersistenceTests._make_mp(0, 1000, 2000, "もっとついてよ", "もっと来てよ", "再过来点")
        review._multipass_cache[0] = (review._multipass_key(0), mp0)

        # User is viewing "译文与校正" tab (NOT multi-selected) and clicks top "批量重听"
        review._set_queue_filter("translation")
        self.app.processEvents()

        observed = {}

        def _drive_picker(dlg: BatchRelistenScopeDialog):
            # Strict single PrimaryPushButton design invariant
            self.assertEqual(dlg.findChildren(PrimaryPushButton), [dlg.start_btn])
            # Defaults strictly to current tab ("译文与校正") + "高优先" -> ONLY rows [0, 1] (NOT row 2!)
            self.assertTrue(dlg.cat_translation_cb.isChecked())
            self.assertFalse(dlg.cat_asr_cb.isChecked())
            self.assertTrue(dlg.prio_high_cb.isChecked())
            self.assertFalse(dlg.prio_medium_cb.isChecked())
            observed["initial"] = dlg.selected_rows()

            # Both are text-only issues. Manual selection still overrides the default.
            self.assertTrue(dlg.skip_cached_cb.isChecked())
            self.assertEqual(dlg.selected_rows(), [])
            dlg.skip_cached_cb.setChecked(False)
            self.assertEqual(dlg.selected_rows(), [])

            # Cross-category check: switching to ASR + 高优先 yields [2, 4] (row 2 IS ASR high)
            dlg.cat_translation_cb.setChecked(False)
            dlg.cat_asr_cb.setChecked(True)
            observed["asr_high"] = dlg.selected_rows()

            # Combining BOTH categories + 高优先 deduplicates cleanly -> [0, 1, 2, 4]
            dlg.cat_translation_cb.setChecked(True)
            observed["both_high"] = dlg.selected_rows()

            dlg.cat_asr_cb.setChecked(False)
            dlg.prio_medium_cb.setChecked(True)
            self.assertEqual(dlg.selected_rows(), [2])
            dlg._select_all_visible()
            self.assertEqual(dlg.selected_rows(), [0, 1, 2, 3])
            vis_idx_of_3 = next(i for i, c in enumerate(dlg._visible_rows) if c.row_index == 3)
            dlg.table.item(vis_idx_of_3, 0).setCheckState(Qt.Unchecked)
            observed["after_manual_uncheck"] = dlg.selected_rows()
            dlg.prio_medium_cb.setChecked(False)
            return 1  # QDialog.Accepted

        with (
            patch.object(BatchRelistenScopeDialog, "exec_", new=_drive_picker),
            patch.object(review, "retranscribe_selected_rows") as mock_relisten,
        ):
            review.batch_relisten_button.click()
            mock_relisten.assert_called_once_with([0, 1], multipass_mode=True, auto_chinese_gloss=False)

        self.assertEqual(observed["initial"], [])
        self.assertEqual(observed["asr_high"], [2])
        self.assertEqual(observed["both_high"], [2])
        self.assertEqual(observed["after_manual_uncheck"], [0, 1, 2])

    def test_batch_relisten_removes_15_row_cap_and_honors_preselection_mode(self):
        from app.components.row_retranscribe_dialog import BatchRelistenScopeDialog

        review = SubtitleReviewInterface()
        self._widgets.append(review)
        data = {}
        for i in range(20):
            data[str(i + 1)] = {
                "start_time": i * 2000,
                "end_time": i * 2000 + 1500,
                "segment_id": f"seg-{i + 1}",
                "original_subtitle": f"台詞{i + 1}",
                "translated_subtitle": f"译文{i + 1}",
                "translation_note": "需复核译文",
            }
        review.model.update_all(data)
        review._set_queue_filter("translation")
        self.assertEqual(review.queue_table.rowCount(), 20)

        # 1. Selecting all 20 rows in queue shows full (20) count and passes all 20 rows without 15-row cap
        review.queue_table.selectAll()
        self.app.processEvents()
        self.assertEqual(review.batch_relisten_queue_btn.text(), "批量重听 (20)")
        with patch.object(review, "retranscribe_selected_rows") as mock_relisten:
            review.retranscribe_selected_queue_items()
            mock_relisten.assert_called_once_with(list(range(20)), multipass_mode=True, auto_chinese_gloss=False)

        # 2. Multi-selecting 3 specific rows and clicking top "批量重听" defaults to preselected-only mode
        sel_model = review.queue_table.selectionModel()
        sel_model.clearSelection()
        for r in (2, 7, 18):
            sel_model.select(review.queue_table.model().index(r, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
        self.app.processEvents()

        seen = {}

        def _inspect_preselected(dlg: BatchRelistenScopeDialog):
            self.assertIsNotNone(dlg.preselected_only_cb)
            self.assertTrue(dlg.preselected_only_cb.isChecked())
            seen["preselected"] = dlg.selected_rows()
            # Unchecking preselected-only unlocks full 20-row scope
            dlg.preselected_only_cb.setChecked(False)
            self.assertEqual(dlg.selected_rows(), [])
            dlg._select_all_visible()
            seen["full_scope"] = dlg.selected_rows()
            return 1

        with (
            patch.object(BatchRelistenScopeDialog, "exec_", new=_inspect_preselected),
            patch.object(review, "retranscribe_selected_rows") as mock_relisten,
        ):
            review.batch_relisten_button.click()
            mock_relisten.assert_called_once_with(list(range(20)), multipass_mode=True, auto_chinese_gloss=False)

        self.assertEqual(seen["preselected"], [2, 7, 18])
        self.assertEqual(seen["full_scope"], list(range(20)))

    def test_gloss_candidates_batch_chunks_large_batches_and_preserves_partial_results(self):
        import json as _json
        from app.core.subtitle_processor.review_assistant import gloss_candidates_batch_in_chinese

        calls = []

        class _FakeClient:
            class _Chat:
                class _Completions:
                    def create(self, **kwargs):
                        payload = _json.loads(kwargs["messages"][1]["content"])
                        ids = [it["id"] for it in payload["items"]]
                        calls.append(ids)
                        # Simulate chunk 2 returning invalid JSON to verify chunk 1 & 3 still succeed
                        if len(calls) == 2:
                            content = "not-json"
                        else:
                            content = _json.dumps({
                                "items": [
                                    {
                                        "id": rid,
                                        "glosses": [{"text": f"orig-{rid}", "chinese": f"中-{rid}", "fit": "good", "note": ""}],
                                    }
                                    for rid in ids
                                ]
                            }, ensure_ascii=False)
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                        )

                completions = _Completions()

            chat = _Chat()

        reqs = [{"id": str(i), "candidates": [f"orig-{i}"]} for i in range(35)]
        progress_events = []
        result = gloss_candidates_batch_in_chinese(
            reqs,
            client=_FakeClient(),
            chunk_size=15,
            progress=lambda done, total: progress_events.append((done, total)),
        )
        self.assertEqual([len(c) for c in calls], [15, 15, 5])
        self.assertEqual(progress_events, [(15, 35), (30, 35), (35, 35)])
        # Chunks 1 (0..14) and 3 (30..34) succeeded even though chunk 2 failed
        self.assertEqual(len(result), 20)
        self.assertEqual(result["0"]["orig-0"]["chinese"], "中-0")
        self.assertEqual(result["34"]["orig-34"]["chinese"], "中-34")


class ChineseGlossReuseTests(unittest.TestCase):
    """Verify reusing Chinese gloss directly saves redundant retranslation API calls."""

    @classmethod
    def setUpClass(cls):
        cls.app = qt_application

    def setUp(self):
        self._widgets = []

    def tearDown(self):
        for w in reversed(self._widgets):
            try:
                w.close()
                w.deleteLater()
            except Exception:
                pass
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()
        for w in reversed(self._widgets):
            if not sip.isdeleted(w):
                sip.delete(w)
        self._widgets.clear()
        self.app.processEvents()

    def test_multipass_from_dict_preserves_chinese_gloss_after_sanitization(self):
        from app.core.bk_asr.row_retranscriber import MultiPassRowResult

        raw = {
            "kind": "multipass",
            # Current-format record (pre-signature records lose their scores on load).
            "scoring_signature": "",
            "row_index": 414,
            "row_key": "415",
            "start_ms": 1000,
            "end_ms": 3000,
            "current_text": "行く!",
            "whisper_text": "はい、 どうでしょう?",
            "qwen_text": "気持ち、気持ちいい。" + "あ" * 90,
            "candidates": [
                {
                    "text": "はい、 どうでしょう?",
                    "sources": ["常规原声·Whisper"],
                    "chinese_gloss": "是啊，怎么样？",
                    "fit_note": "契合剧情",
                },
                {
                    "text": "気持ち、気持ちいい。" + "あ" * 90,
                    "sources": ["常规原声·Qwen", "轻声增强·Qwen"],
                    "chinese_gloss": "好舒服，太舒服了……",
                    "fit_note": "契合当前语气",
                },
            ],
        }
        restored = MultiPassRowResult.from_dict(raw)
        by_text = {c.text: c for c in restored.candidates}
        # Space-cleaned candidate preserves its exact matching cached gloss
        self.assertIn("はい、どうでしょう?", by_text)
        self.assertEqual(by_text["はい、どうでしょう?"].chinese_gloss, "是啊，怎么样？")
        self.assertEqual(by_text["はい、どうでしょう?"].fit_note, "契合剧情")
        # Truncated 90x trailing kana loop drops its stale long-tail gloss so it is not reused verbatim
        self.assertIn("気持ち、気持ちいい。あああ…", by_text)
        self.assertFalse(by_text["気持ち、気持ちいい。あああ…"].chinese_gloss)

    def test_inline_multipass_card_adopts_source_and_chinese_gloss_without_retranslate_api(self):
        from PyQt5.QtWidgets import QPushButton
        from app.core.bk_asr.asr_data import BASIS_STATUS_ALIGNED, compute_basis_text_hash
        from app.core.entities import TargetLanguageEnum

        review = SubtitleReviewInterface()
        self._widgets.append(review)
        review.model.update_all({
            "1": {
                "start_time": 1000,
                "end_time": 2500,
                "segment_id": "seg-1",
                "original_subtitle": "お!",
                "translated_subtitle": "哦！",
                "translation_note": "需复核译文",
                "edit_origin": "llm",
                "review_status": "pending",
            },
        })
        review.workspace.target_language = "简体中文"
        review._refresh_queue()
        review.queue_table.selectRow(0)
        self.app.processEvents()

        mp = BatchRelistenPersistenceTests._make_mp(0, 1000, 2500, "お!", "気持ちいい！", "好舒服！")
        review._multipass_cache[0] = (review._multipass_key(0), mp)
        review._update_inspector(review._selected_item, keep_gap_text=True)
        self.app.processEvents()

        buttons = {b.text(): b for b in review.multipass_panel.findChildren(QPushButton)}
        self.assertIn("采用原文+译文", buttons)
        self.assertIn("采用并重译", buttons)
        self.assertIn("仅换原文", buttons)
        # Single PrimaryPushButton invariant on page preserved
        self.assertEqual(len(review.findChildren(PrimaryPushButton)), 1)

        with patch.object(review, "retranslate_selected_rows") as mock_retranslate:
            buttons["采用原文+译文"].click()
            self.app.processEvents()
            mock_retranslate.assert_not_called()

        seg = review.model._data["1"]
        self.assertEqual(seg["original_subtitle"], "気持ちいい！")
        self.assertEqual(seg["translated_subtitle"], "好舒服！")
        self.assertEqual(seg["edit_origin"], "user_edited")
        self.assertEqual(seg["review_status"], "frozen")
        self.assertEqual(seg["basis_status"], BASIS_STATUS_ALIGNED)
        self.assertEqual(seg["basis_text_hash"], compute_basis_text_hash("気持ちいい！"))
        self.assertFalse(seg.get("translation_note"))

        # Even when target translation equals previous translation text, basis_text_hash & note still align cleanly
        review.model.setData(review.model.index(0, 2), "あ!")
        self.assertIn("原文已修改", review.model._data["1"].get("translation_note", ""))
        review.workspace.edit_service.apply_retranscribed_rows([
            {"is_merged": False, "row_index": 0, "text": "ああ！", "translated_text": "好舒服！"}
        ])
        self.assertEqual(review.model._data["1"]["basis_status"], BASIS_STATUS_ALIGNED)
        self.assertFalse(review.model._data["1"].get("translation_note"))

        # Non-Chinese target language hides "采用原文+译文" so Chinese gloss never pollutes English subtitles
        review.workspace.target_language = TargetLanguageEnum.ENGLISH.value
        review.model._data["1"]["translation_note"] = "需复核"
        review._refresh_queue()
        review.queue_table.selectRow(0)
        mp_en = BatchRelistenPersistenceTests._make_mp(0, 1000, 2500, "ああ！", "行くよ！", "走了哦！")
        review._multipass_cache[0] = (review._multipass_key(0), mp_en)
        review._update_inspector(review._selected_item, keep_gap_text=True)
        self.app.processEvents()
        buttons_en = {b.text(): b for b in review.multipass_panel.findChildren(QPushButton)}
        self.assertNotIn("采用原文+译文", buttons_en)
        self.assertIn("采用并重译", buttons_en)

    def test_batch_retranscribe_dialog_and_coordinator_reuse_gloss_and_only_retranslate_missing(self):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        from app.core.bk_asr.row_retranscriber import relisten_span_key
        from app.core.entities import SubtitleConfig
        from app.core.subtitle_processor.review_assistant import (
            gloss_candidates_batch_in_chinese,
            is_chinese_target_language,
        )

        self.assertTrue(is_chinese_target_language("简体中文"))
        self.assertTrue(is_chinese_target_language("繁体中文"))
        self.assertFalse(is_chinese_target_language("英语"))

        # Verify Traditional Chinese prompt instruction
        captured_sys = []

        class _CaptureClient:
            class _Chat:
                class _Completions:
                    def create(self, **kwargs):
                        captured_sys.append(kwargs["messages"][0]["content"])
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content='{"items":[]}'))]
                        )

                completions = _Completions()

            chat = _Chat()

        gloss_candidates_batch_in_chinese(
            [{"id": "0", "candidates": ["お疲れ様"]}],
            target_language="繁体中文",
            client=_CaptureClient(),
        )
        self.assertIn("繁体中文", captured_sys[0])

        # Full coordinator test: row 0 matches cached Chinese gloss -> reused (0 API), row 1 edited manually -> API only for [1]
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        with tempfile.TemporaryDirectory() as tmp:
            sub_path = Path(tmp) / "demo.srt"
            sub_path.write_text("", encoding="utf-8")
            media_path = Path(tmp) / "demo.mp4"
            media_path.write_bytes(b"video")
            review.workspace.subtitle_path = str(sub_path)
            review.workspace.audition_media_path = str(media_path)
            review.workspace.target_language = "简体中文"
            review.model.update_all({
                "1": {
                    "start_time": 1000, "end_time": 2000, "segment_id": "seg-1",
                    "original_subtitle": "雨の刃", "translated_subtitle": "雨之刃",
                    "translation_note": "需复核",
                },
                "2": {
                    "start_time": 3000, "end_time": 4000, "segment_id": "seg-2",
                    "original_subtitle": "旧文", "translated_subtitle": "旧译",
                    "translation_note": "需复核",
                },
            })
            mp0 = BatchRelistenPersistenceTests._make_mp(0, 1000, 2000, "雨の刃", "破滅の刃", "破灭之刃")
            mp1 = BatchRelistenPersistenceTests._make_mp(1, 3000, 4000, "旧文", "新候補", "新候选")
            cache = {
                f"qwen_fast_v1|{relisten_span_key(1000, 2000, '雨の刃')}": mp0,
                f"qwen_fast_v1|{relisten_span_key(3000, 4000, '旧文')}": mp1,
            }

            def _drive_dialog_partial(dlg: RowRetranscribeDialog):
                self.assertEqual(len(dlg.findChildren(PrimaryPushButton)), 1)
                self.assertTrue(dlg.reuse_gloss_checkbox.isChecked())
                # User manually edits row 1's source text -> no longer matches glossed candidate
                dlg.table.item(1, 5).setText("完全に手入力した台詞")
                dlg._accept_and_retranslate()
                return 1

            with (
                patch.object(review.workspace.project_service, "load_relisten_cache", return_value=cache),
                patch.object(RowRetranscribeDialog, "exec_", new=_drive_dialog_partial),
                patch.object(review, "retranslate_selected_rows") as mock_retrans,
            ):
                review.retranscribe_selected_rows([0, 1], multipass_mode=True, auto_chinese_gloss=True)
                # Row 0 reused Chinese gloss directly; ONLY row 1 is sent to retranslate API!
                mock_retrans.assert_called_once_with([1])

            self.assertEqual(review.model._data["1"]["original_subtitle"], "破滅の刃")
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "破灭之刃")
            self.assertEqual(review.model._data["1"]["review_status"], "frozen")
            self.assertEqual(review.model._data["1"]["edit_origin"], "user_edited")
            self.assertEqual(review.model._data["2"]["original_subtitle"], "完全に手入力した台詞")

            # Case 2: All checked rows match cached Chinese gloss -> 0 API calls at all!
            review.model.update_all({
                "1": {
                    "start_time": 1000, "end_time": 2000, "segment_id": "seg-1",
                    "original_subtitle": "雨の刃", "translated_subtitle": "雨之刃",
                },
            })

            def _drive_dialog_all_reused(dlg: RowRetranscribeDialog):
                dlg._accept_and_retranslate()
                return 1

            with (
                patch.object(review.workspace.project_service, "load_relisten_cache", return_value=cache),
                patch.object(RowRetranscribeDialog, "exec_", new=_drive_dialog_all_reused),
                patch.object(review, "retranslate_selected_rows") as mock_retrans_zero,
            ):
                review.retranscribe_selected_rows([0], multipass_mode=True, auto_chinese_gloss=True)
                mock_retrans_zero.assert_not_called()
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "破灭之刃")

    def test_translation_metrics_records_server_prompt_cache_tokens_across_providers(self):
        from unittest.mock import Mock
        from app.core.subtitle_processor.rate_limit import TranslationMetrics

        metrics = TranslationMetrics()
        # 1) OpenAI / Gemini / Qwen nested prompt_tokens_details.cached_tokens
        metrics.record_usage(SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                prompt_tokens_details=SimpleNamespace(cached_tokens=800),
            )
        ))
        # 2) DeepSeek top-level prompt_cache_hit_tokens
        metrics.record_usage(SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=1000,
                completion_tokens=150,
                total_tokens=1150,
                prompt_cache_hit_tokens=600,
            )
        ))
        # 3) Claude-compatible gateway cache_read_input_tokens (dict usage)
        metrics.record_usage(SimpleNamespace(
            usage={
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "total_tokens": 600,
                "cache_read_input_tokens": 400,
            }
        ))
        # 4) Plain Mock without cached_tokens fields must not crash
        metrics.record_usage(SimpleNamespace(usage=Mock(prompt_tokens=500, completion_tokens=50, total_tokens=550)))

        snap = metrics.to_dict()
        self.assertEqual(snap["prompt_tokens"], 3000)
        self.assertEqual(snap["cached_prompt_tokens"], 1800)
        self.assertEqual(snap["completion_tokens"], 500)
        self.assertEqual(snap["total_tokens"], 3500)
        self.assertAlmostEqual(snap["prompt_cache_hit_ratio"], 0.6, places=4)

    def test_compare_candidates_persists_in_sqlite_and_survives_review_page_restart(self):
        import json as _json
        from app.core.storage.cache_manager import CacheManager
        from app.core.subtitle_processor.review_assistant import (
            CandidateComparisonResult,
            compare_candidates_in_chinese,
        )

        # Part A: SQLite CacheManager caching inside compare_candidates_in_chinese
        with tempfile.TemporaryDirectory() as tmp:
            cm = CacheManager(tmp)
            try:
                api_calls = []

                class _CompareClient:
                    class _Chat:
                        class _Completions:
                            def create(self, **kwargs):
                                api_calls.append(kwargs["messages"][1]["content"])
                                if "BROKEN_TRIGGER" in kwargs["messages"][1]["content"]:
                                    content = "not valid json"
                                else:
                                    content = _json.dumps({
                                        "meaning_a": "雨之刃",
                                        "meaning_b": "破灭之刃",
                                        "difference_summary": "A 是雨之刃，B 是破灭之刃",
                                        "recommendation": "B",
                                        "reason": "更贴合后文招式名",
                                        "confidence": "high",
                                    }, ensure_ascii=False)
                                return SimpleNamespace(
                                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                                )

                        completions = _Completions()

                    chat = _Chat()

                common = dict(
                    label_a="Whisper", text_a="雨の刃",
                    label_b="Qwen", text_b="破滅の刃",
                    before_context=[("前の台詞", "前文")],
                    after_context=[("後の台詞", "必杀技")],
                    client=_CompareClient(),
                    use_cache=True,
                    cache_manager=cm,
                )
                r1 = compare_candidates_in_chinese(**common)
                self.assertTrue(r1.used_llm)
                self.assertEqual(r1.recommendation, "B")
                self.assertEqual(len(api_calls), 1)

                # Identical call hits SQLite cache -> 0 extra API calls
                r2 = compare_candidates_in_chinese(**common)
                self.assertEqual(len(api_calls), 1)
                self.assertEqual(r2.to_dict(), r1.to_dict())

                # Changing context invalidates cache -> calls API once more
                r3 = compare_candidates_in_chinese(**{**common, "after_context": [("後の台詞", "天气预报")]})
                self.assertEqual(len(api_calls), 2)
                self.assertTrue(r3.used_llm)

                # Invalid JSON fallback must NOT be persisted in cache
                bad1 = compare_candidates_in_chinese(**{**common, "text_a": "BROKEN_TRIGGER"})
                bad2 = compare_candidates_in_chinese(**{**common, "text_a": "BROKEN_TRIGGER"})
                self.assertFalse(bad1.used_llm)
                self.assertFalse(bad2.used_llm)
                self.assertEqual(len(api_calls), 4)
            finally:
                cm.db_manager.close()

        # Part B: Project-level persistence across SubtitleReviewInterface restart
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "proj" / "subtitle"
            sub_dir.mkdir(parents=True)
            srt = sub_dir / "ep02.srt"
            video = root / "ep02.mp4"
            video.write_bytes(b"unique-video-bytes-for-compare-persist")
            ASRData([
                ASRDataSeg("雨の刃", 1000, 2500, "雨之刃"),
                ASRDataSeg("必殺技だ", 3000, 4500, "这是必杀技"),
            ]).to_srt(save_path=str(srt))

            review1 = SubtitleReviewInterface()
            self._widgets.append(review1)
            self.assertTrue(review1.load_subtitle_file(str(srt), video_path=str(video)))
            review1.model._data["1"]["translation_note"] = "需复核译文"
            review1._refresh_queue()
            review1.queue_table.selectRow(0)
            self.app.processEvents()

            llm_result = CandidateComparisonResult(
                meaning_a="雨之刃",
                difference_summary="持久化对比结果验证",
                recommendation="A",
                reason="贴合剧情",
                confidence="high",
                used_llm=True,
            )
            with patch(
                "app.core.subtitle_processor.review_assistant.compare_candidates_in_chinese",
                return_value=llm_result,
            ):
                review1.compare_selected_item_in_chinese()
                self.assertTrue(review1._compare_worker.wait(3000))
                self.app.processEvents()
            self.assertIn("持久化对比结果验证", review1.compare_result_label.text())

            # Simulate fresh app restart: brand-new SubtitleReviewInterface loads same project
            review2 = SubtitleReviewInterface()
            self._widgets.append(review2)
            self.assertTrue(review2.load_subtitle_file(str(srt), video_path=str(video)))
            review2.model._data["1"]["translation_note"] = "需复核译文"
            review2._refresh_queue()
            review2.queue_table.selectRow(0)
            self.app.processEvents()
            # Persisted comparison restores automatically without calling API again
            self.assertIn("持久化对比结果验证", review2.compare_result_label.text())

            # Editing surrounding translation invalidates the persisted comparison cleanly
            review2.model.setData(review2.model.index(1, 3), "完全不同的后文")
            self.app.processEvents()
            self.assertNotIn("持久化对比结果验证", review2.compare_result_label.text())

    def test_batch_relisten_dialogs_select_all_and_clear_all_buttons(self):
        from app.components.row_retranscribe_dialog import (
            BatchRelistenScopeDialog,
            RELISTEN_BUCKET_ASR,
            RELISTEN_BUCKET_TRANSLATION,
            RelistenCandidateRow,
            RowRetranscribeDialog,
        )
        from app.core.bk_asr.row_retranscriber import MultiPassCandidate, MultiPassRowResult, RowRetranscribeResult

        # 1. BatchRelistenScopeDialog: "选择全部" unlocks all categories/priorities & selects all rows
        cands = [
            RelistenCandidateRow(0, "1", 0, 1000, "a", is_cached=True, category_priorities={RELISTEN_BUCKET_TRANSLATION: "high"}),
            RelistenCandidateRow(1, "2", 1000, 2000, "b", category_priorities={RELISTEN_BUCKET_ASR: "medium"}),
            RelistenCandidateRow(2, "3", 2000, 3000, "c", category_priorities={RELISTEN_BUCKET_ASR: "low"}),
        ]
        scope_dlg = BatchRelistenScopeDialog(cands, initial_filter="translation", initial_high_only=True)
        self._widgets.append(scope_dlg)
        self.assertEqual(scope_dlg.findChildren(PrimaryPushButton), [scope_dlg.start_btn])
        self.assertTrue(scope_dlg.skip_cached_cb.isChecked())
        self.assertEqual(scope_dlg.selected_rows(), [])
        self.assertTrue(scope_dlg.select_all_scope_btn.isEnabled())
        scope_dlg.select_all_scope_btn.click()
        self.assertEqual(scope_dlg.selected_rows(), [0, 1, 2])
        self.assertFalse(scope_dlg.select_all_scope_btn.isEnabled())
        scope_dlg.clear_all_btn.click()
        self.assertEqual(scope_dlg.selected_rows(), [])
        self.assertTrue(scope_dlg.select_all_scope_btn.isEnabled())

        # 2. RowRetranscribeDialog: "选择全部" checks all conflict-free rows (including 需试听) and keeps single PrimaryPushButton
        with patch.object(RowRetranscribeDialog, "_start_worker"):
            res_dlg = RowRetranscribeDialog(
                "dummy.mp4",
                [(0, "1", 1000, 2000, "旧1"), (1, "2", 2000, 3000, "旧2"), (2, "3", 5000, 6000, "旧3")],
                None,
            )
        self._widgets.append(res_dlg)
        self.assertEqual(len(res_dlg.findChildren(PrimaryPushButton)), 1)
        mp_audition = MultiPassRowResult(
            2,
            "3",
            5000,
            6000,
            "旧3",
            [MultiPassCandidate("新3", ["轻声增强·Whisper"], fit="possible", chinese_gloss="新三")],
            recommended_text="新3",
            needs_audition=True,
        )
        res_dlg._on_finished([
            RowRetranscribeResult(-1, "1–2 (合并整段)", 1000, 3000, "旧1 / 旧2", "合并新", "合并新", "合并新", "双模型读音相符", 1.0, True, (0, 1)),
            RowRetranscribeResult(0, "1", 1000, 2000, "旧1", "新1", "新1", "新1", "双模型读音相符", 1.0, False, (0,)),
            RowRetranscribeResult(1, "2", 2000, 3000, "旧2", "新2", "新2", "新2", "双模型读音相符", 1.0, False, (1,)),
            mp_audition,
        ])
        # Row 3 (index 3, 需试听) is initially unchecked; clicking "选择全部" selects rows 1, 2, 3 (skipping conflicting merged row 0)
        self.assertEqual(res_dlg.table.item(0, 0).checkState(), Qt.Unchecked)
        self.assertEqual(res_dlg.table.item(3, 0).checkState(), Qt.Unchecked)
        self.assertTrue(res_dlg.select_all_btn.isEnabled())

        res_dlg.select_all_btn.click()
        self.assertEqual(res_dlg.table.item(0, 0).checkState(), Qt.Unchecked)
        self.assertEqual(res_dlg.table.item(1, 0).checkState(), Qt.Checked)
        self.assertEqual(res_dlg.table.item(2, 0).checkState(), Qt.Checked)
        self.assertEqual(res_dlg.table.item(3, 0).checkState(), Qt.Checked)
        self.assertFalse(res_dlg.select_all_btn.isEnabled())
        self.assertTrue(res_dlg.clear_all_btn.isEnabled())
        self.assertIn("3 / 3", res_dlg.selection_count_label.text())
        chosen = res_dlg.selected_replacements()
        self.assertEqual([c["row_index"] for c in chosen], [0, 1, 2])
        self.assertTrue(all(c["relisten_choice"]["explicit"] for c in chosen))

        # Clicking "取消全选" unchecks all rows and disables apply buttons
        res_dlg.clear_all_btn.click()
        self.assertEqual(res_dlg.selected_replacements(), [])
        self.assertFalse(res_dlg.apply_only_btn.isEnabled())
        self.assertFalse(res_dlg.apply_and_translate_btn.isEnabled())
        self.assertTrue(res_dlg.select_all_btn.isEnabled())


if __name__ == "__main__":
    unittest.main()
