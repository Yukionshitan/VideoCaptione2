# -*- coding: utf-8 -*-
"""Targeted end-to-end regression tests for all 14 P1 & P2 audit findings."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.asr_verifier import Qwen3ASRLocalVerifier
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED
from app.core.bk_asr.qwen_runner import QWEN_MODEL_FOLDER, QwenLocalRunner, resolve_qwen_model_dir
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.review_assistant import CandidateComparisonResult
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.thread.retranslate_rows_thread import RetranslateRowsThread
from app.thread.subtitle_thread import SubtitleThread
from app.view.home_interface import HomeInterface


class _IsolatedCase(unittest.TestCase):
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
        self._audition_patch = patch("app.view.subtitle_interface.SubtitleInterface._prepare_audition")
        self._audition_patch.start()
        self._widgets = []

    def tearDown(self):
        for w in reversed(self._widgets):
            if not sip.isdeleted(w):
                w.close()
        self.app.processEvents()
        for item, val in self._original_cfg:
            if item.value != val:
                cfg.set(item, val, save=False)
        self._audition_patch.stop()
        self._save_patch.stop()


class AuditP1FixesTests(_IsolatedCase):
    def test_p1_1_auto_fix_timing_never_overwrites_input_with_export_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "ep01.raw.srt"
            video = root / "ep01.mp4"
            video.write_bytes(b"ep01-" + uuid4().bytes)
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,500\nおはよう\n\n"
                "2\n00:00:03,000 --> 00:00:05,000\nありがとう\n",
                encoding="utf-8",
            )
            # Pre-seed ProjectTranslationState with Chinese translations AND set export layout to 仅译文
            segs = ASRData.from_subtitle_file(str(srt)).segments
            segs[0].translated_text = "早安"
            segs[1].translated_text = "谢谢"
            state, state_path = ProjectTranslationState.load(str(srt), str(video))
            state.sync_from_segments(segs, action="translate")
            with state.saving(state_path):
                pass

            cfg.subtitle_layout.value = "仅译文"
            cfg.asr_review_mode.value = "smart"

            home = HomeInterface()
            self._widgets.append(home)
            with (
                patch("app.view.subtitle_interface.SubtitleThread.start"),
                patch.object(home.subtitle_optimization_interface, "_prepare_audition"),
                patch.object(ASRData, "from_subtitle_file", wraps=ASRData.from_subtitle_file) as read_subtitle,
            ):
                home.switch_to_asr_review(str(srt), str(video))
                self.assertEqual(read_subtitle.call_count, 1)
            self.assertEqual(home.subtitle_optimization_interface.task.subtitle_data["1"]["end_time"], 3000)
            home.subtitle_optimization_interface.set_processing(False)

            disk_text = srt.read_text(encoding="utf-8")
            self.assertIn("おはよう", disk_text)
            self.assertIn("ありがとう", disk_text)
            self.assertNotIn("早安", disk_text)
            self.assertNotIn("谢谢", disk_text)
            reloaded = ASRData.from_subtitle_file(str(srt))
            self.assertEqual(reloaded.segments[0].end_time, 3000)

    def test_p1_2_save_conflict_blocks_proceeding_to_translation_preserving_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "conflict.srt"
            video = root / "conflict.mp4"
            video.write_bytes(b"conflict-" + uuid4().bytes)
            srt.write_text("1\n00:00:01,000 --> 00:00:02,500\n元の台詞\n", encoding="utf-8")

            cfg.asr_review_mode.value = "pro"
            home = HomeInterface()
            self._widgets.append(home)
            asr_page = home.asr_review_interface
            home.switch_to_asr_review(str(srt), str(video))

            # User edits original text via ASR Review candidate adoption
            self.assertTrue(asr_page.edit_service.update_original(0, "修正した台詞"))
            self.assertTrue(asr_page.workspace.dirty)

            # Simulate concurrent modification on disk bumping ProjectTranslationState revision
            state, state_path = ProjectTranslationState.load(str(srt), str(video))
            with state.saving(state_path):
                pass

            with (
                patch("app.view.asr_review_interface.InfoBar.error") as err_toast,
                patch.object(home, "switch_to_subtitle_optimization") as mock_tr,
            ):
                asr_page.proceed_translation_btn.click()
                err_toast.assert_called_once()
                mock_tr.assert_not_called()
            self.assertIs(home.stackedWidget.currentWidget(), asr_page)
            self.assertEqual(asr_page.model._data["1"]["original_subtitle"], "修正した台詞")

    def test_p1_3_failed_load_never_mutates_or_advances_previous_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt_a = root / "project_a.srt"
            vid_a = root / "project_a.mp4"
            broken = root / "broken.srt"
            vid_b = root / "project_b.mp4"
            vid_a.write_bytes(b"a")
            vid_b.write_bytes(b"b")
            srt_a.write_text("1\n00:00:01,000 --> 00:00:03,500\n项目A\n\n2\n00:00:03,000 --> 00:00:05,000\n第二句\n", encoding="utf-8")
            broken.write_text("", encoding="utf-8")  # invalid empty SRT

            home = HomeInterface()
            self._widgets.append(home)
            home.subtitle_optimization_interface.load_subtitle_file(str(srt_a))
            home.subtitle_workspace.audition_media_path = str(vid_a)

            cfg.asr_review_mode.value = "smart"
            with (
                patch("app.view.asr_review_interface.InfoBar.error") as err_toast,
                patch.object(home, "_start_stage") as mock_start,
            ):
                home.switch_to_asr_review(str(broken), str(vid_b))
                err_toast.assert_called_once()
                mock_start.assert_not_called()
            self.assertEqual(home.subtitle_workspace.subtitle_path, str(srt_a))
            self.assertEqual(home.subtitle_workspace.audition_media_path, str(vid_a))
            # Project A's overlapping row was NOT auto-repaired by the failed Project B entry
            self.assertEqual(home.subtitle_workspace.model._data["1"]["end_time"], 3500)

    def test_p1_4_standalone_subtitle_never_inherits_previous_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt_a = root / "a.srt"
            vid_a = root / "a.mp4"
            standalone = root / "standalone.srt"
            vid_a.write_bytes(b"a")
            srt_a.write_text("1\n00:00:01,000 --> 00:00:02,000\n甲\n", encoding="utf-8")
            standalone.write_text("1\n00:00:01,000 --> 00:00:02,000\n独立字幕\n", encoding="utf-8")

            cfg.asr_review_mode.value = "pro"
            home = HomeInterface()
            self._widgets.append(home)
            home.switch_to_asr_review(str(srt_a), str(vid_a))

            # User now manually imports an independent subtitle with no media file
            self.assertTrue(home.subtitle_optimization_interface.load_subtitle_file(str(standalone)))
            self.assertIsNone(home.subtitle_workspace.audition_media_path)

            home.stackedWidget.setCurrentWidget(home.asr_review_interface)
            with patch.object(home, "_start_stage") as mock_start:
                home.asr_review_interface.proceed_translation_btn.click()
                mock_start.assert_called_once()
                self.assertEqual(mock_start.call_args.args[2], str(standalone))
                self.assertIsNone(mock_start.call_args.args[3])
                self.assertFalse(mock_start.call_args.kwargs.get("need_next_task"))

    def test_p1_5_adopt_and_keep_blocked_while_translation_is_running(self):
        home = HomeInterface()
        self._widgets.append(home)
        asr_page = home.asr_review_interface
        tr_page = home.subtitle_optimization_interface
        ws = home.subtitle_workspace

        ws.model.update_all(
            {
                "1": {
                    "start_time": 1000,
                    "end_time": 2500,
                    "original_subtitle": "雨の刃",
                    "translated_subtitle": "",
                    "segment_id": "seg-run-1",
                }
            }
        )
        ev = ASRVerificationEvidence(
            evidence_id="ev-run-1",
            segment_id="seg-run-1",
            start_ms=1000,
            end_ms=2500,
            suspect_type="disagreement",
            error_category="recognition_error",
            primary_text="雨の刃",
            secondary_text="破滅の刃",
            decision="shadow_candidate_recognition_error",
            reason_codes=["disagreement"],
            mode="shadow",
        )
        ws.set_shadow_report(SimpleNamespace(evidence=[ev]))
        self.assertTrue(asr_page.adopt_candidate_btn.isEnabled())

        tr_page.set_processing(True)
        try:
            self.assertFalse(asr_page.adopt_candidate_btn.isEnabled())
            self.assertFalse(asr_page.keep_original_btn.isEnabled())
            self.assertFalse(asr_page.adopt_selected_candidate())
            self.assertFalse(asr_page.keep_selected_original())
            self.assertEqual(ws.model._data["1"]["original_subtitle"], "雨の刃")
        finally:
            tr_page.set_processing(False)

    def test_p1_6_mismatched_timing_or_unbound_diagnostic_cannot_overwrite_row(self):
        home = HomeInterface()
        self._widgets.append(home)
        asr_page = home.asr_review_interface
        ws = home.subtitle_workspace

        ws.model.update_all(
            {
                "1": {
                    "start_time": 8000,
                    "end_time": 9500,
                    "original_subtitle": "雨の刃",
                    "translated_subtitle": "",
                    "segment_id": "seg-shifted",
                }
            }
        )
        # Unbound Shadow evidence whose segment_id exists on row 1, but timing (1000-2500) no longer overlaps (8000-9500)
        ev_unbound = ASRVerificationEvidence(
            evidence_id="ev-mismatch",
            segment_id="seg-shifted",
            start_ms=1000,
            end_ms=2500,
            suspect_type="disagreement",
            error_category="recognition_error",
            primary_text="雨の刃",
            secondary_text="破滅の刃",
            decision="shadow_candidate_recognition_error",
            reason_codes=["disagreement"],
            mode="shadow",
        )
        ws.set_shadow_report(SimpleNamespace(evidence=[ev_unbound]))
        self.assertEqual(asr_page.queue_table.rowCount(), 1)
        self.assertFalse(asr_page.adopt_candidate_btn.isEnabled())
        self.assertFalse(asr_page.adopt_selected_candidate())
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "雨の刃")

        # Also test bound item that becomes mismatched AFTER selection (row timing moved before click)
        ws.model.set_row_timing(0, 1000, 2500)
        self.assertTrue(asr_page.adopt_candidate_btn.isEnabled())
        selected = asr_page._selected_item
        self.assertIsNotNone(selected)
        # Move timing behind the scenes without refreshing selection
        ws.model._data["1"]["start_time"] = 9000
        ws.model._data["1"]["end_time"] = 10500
        asr_page._selected_item = selected
        self.assertFalse(asr_page.adopt_selected_candidate())
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "雨の刃")

    def test_p1_7_qwen_runner_finds_installed_sherpa_onnx_qwen_model_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp)
            installed = models_root / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
            installed.mkdir(parents=True)
            (installed / "decoder.int8.onnx").write_bytes(b"onnx")

            self.assertEqual(QWEN_MODEL_FOLDER, "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25")
            resolved = resolve_qwen_model_dir(extra_roots=(models_root,))
            self.assertEqual(resolved, installed)

            runner = QwenLocalRunner(extra_roots=(models_root,))
            self.assertTrue(runner.available)
            self.assertEqual(runner.model_dir, installed)

            with patch("app.core.bk_asr.qwen_runner.MODEL_PATH", models_root):
                verifier = Qwen3ASRLocalVerifier()
                self.assertTrue(verifier.available)
                self.assertEqual(verifier.model_dir, installed)


class AuditP2FixesTests(_IsolatedCase):
    def test_p2_1_extra_layout_export_failure_updates_snapshot_so_retry_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "retry.srt"
            out = root / "retry.out.srt"
            srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")

            home = HomeInterface()
            self._widgets.append(home)
            tr_page = home.subtitle_optimization_interface
            self.assertTrue(tr_page.load_subtitle_file(str(srt)))

            class FakeTranslator:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = "你好"
                    return data

                def stop(self):
                    pass

            sub_cfg = SubtitleConfig(
                need_split=False,
                need_optimize=False,
                need_translate=True,
                translator_service=TranslatorServiceEnum.GOOGLE,
                target_language="简体中文",
                subtitle_layout="译文在上",
                export_all_layouts=True,
                need_remove_punctuation=False,
                use_cache=False,
            )
            task = SubtitleTask(
                subtitle_path=str(srt),
                output_path=str(out),
                subtitle_config=sub_cfg,
                video_path=None,
            )

            orig_save = ASRData.save
            fail_once = {"triggered": False}

            def flaky_save(self_data, save_path, *args, **kwargs):
                if "-" in Path(save_path).stem and not fail_once["triggered"]:
                    fail_once["triggered"] = True
                    raise OSError("extra layout locked")
                return orig_save(self_data, save_path, *args, **kwargs)

            with (
                patch("app.thread.subtitle_thread.DatabaseManager"),
                patch("app.thread.subtitle_thread.ServiceUsageManager"),
                patch("app.thread.subtitle_thread.TranslatorFactory.create_translator", return_value=FakeTranslator()),
                patch.object(ASRData, "save", flaky_save),
                patch("app.view.subtitle_interface.InfoBar.error"),
                patch("app.view.subtitle_interface.InfoBar.success"),
            ):
                # First run fails during extra layout export AFTER ProjectTranslationState was saved
                w1 = SubtitleThread(task)
                w1.state_snapshot = tr_page._state_snapshot
                tr_page.subtitle_optimization_thread = w1
                tr_page.set_processing(True)
                w1.error.connect(tr_page.on_subtitle_optimization_error)
                w1.run()
                self.app.processEvents()
                self.assertTrue(fail_once["triggered"])
                self.assertIsNotNone(w1.saved_state_snapshot)
                self.assertEqual(tr_page._state_snapshot, w1.saved_state_snapshot)

                # Second run (normal retry) MUST NOT raise StateConflictError!
                errors = []
                w2 = SubtitleThread(task)
                w2.state_snapshot = tr_page._state_snapshot
                w2.error.connect(errors.append)
                w2.run()
                self.assertEqual(errors, [])

    def test_p2_2_rejected_frozen_row_retranslate_shows_warning_not_success(self):
        home = HomeInterface()
        self._widgets.append(home)
        tr_page = home.subtitle_optimization_interface
        tr_page.model.update_all(
            {
                "1": {
                    "start_time": 1000,
                    "end_time": 2000,
                    "original_subtitle": "おはよう",
                    "translated_subtitle": "已冻结译文",
                    "review_status": "frozen",
                    "segment_id": "seg-frozen",
                }
            }
        )
        with (
            patch.object(RetranslateRowsThread, "start"),
            patch("app.view.subtitle_interface.InfoBar.success") as mock_ok,
            patch("app.view.subtitle_interface.InfoBar.warning") as mock_warn,
        ):
            with patch.object(RetranslateRowsThread, "for_workspace") as factory:
                tr_page.retranslate_selected_rows([0])
                factory.assert_not_called()
                mock_warn.assert_called_once()
                mock_warn.reset_mock()
            # Also guard a row frozen after dispatch.
            tr_page.model._data["1"]["review_status"] = "pending"
            tr_page.retranslate_selected_rows([0])
            worker = tr_page.retranslate_thread
            tr_page.model._data["1"]["review_status"] = "frozen"
            worker.row_updated.emit("1", "不应覆盖的新译文")
            worker.finished.emit(1)
            self.app.processEvents()
            mock_ok.assert_not_called()
            mock_warn.assert_called_once()
        self.assertEqual(tr_page.model._data["1"]["translated_subtitle"], "已冻结译文")

    def test_p2_3_agreed_gap_cue_is_adoptable_in_asr_review(self):
        home = HomeInterface()
        self._widgets.append(home)
        asr_page = home.asr_review_interface
        ws = home.subtitle_workspace
        ws.model.update_all(
            {
                "1": {
                    "start_time": 1000,
                    "end_time": 2000,
                    "original_subtitle": "前の台詞",
                    "translated_subtitle": "",
                    "segment_id": "seg-1",
                }
            }
        )
        cue = GapReviewCue(
            3000,
            4500,
            "ちょっと待って",
            "ちょっと待って",
            reason="两模型读音相符",
            suggested="ちょっと待って",
            tier=TIER_AGREED,
            gap_id="gap-agreed-1",
        )
        ws.set_gap_scan_rows([cue])
        self.assertEqual(asr_page.queue_table.rowCount(), 1)
        self.assertTrue(asr_page.adopt_candidate_btn.isEnabled())
        self.assertIn("空档", asr_page.orig_asr_label.text())
        self.assertEqual(asr_page.cand_asr_label.text(), "ちょっと待って")

        self.assertTrue(asr_page.adopt_selected_candidate())
        self.assertEqual(ws.model.rowCount(), 2)
        self.assertEqual(ws.model._data["2"]["original_subtitle"], "ちょっと待って")

    def test_p2_4_keep_original_decision_persists_into_next_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "keep_test.srt"
            video = root / "keep_test.mp4"
            video.write_bytes(b"keep-" + uuid4().bytes)
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:02,500\nそれは違う\n\n"
                "2\n00:00:04,000 --> 00:00:06,000\nご視聴ありがとうございました\n",
                encoding="utf-8",
            )

            cfg.asr_review_mode.value = "pro"
            home = HomeInterface()
            self._widgets.append(home)
            asr_page = home.asr_review_interface
            ws = home.subtitle_workspace
            home.switch_to_asr_review(str(srt), str(video))
            sid = ws.model._data["1"]["segment_id"]
            ev = ASRVerificationEvidence(
                evidence_id="ev-keep-1",
                segment_id=sid,
                start_ms=1000,
                end_ms=2500,
                suspect_type="disagreement",
                error_category="recognition_error",
                primary_text="それは違う",
                secondary_text="それは違うよ",
                decision="shadow_candidate_recognition_error",
                reason_codes=["disagreement"],
                mode="shadow",
            )
            ws.set_shadow_report(SimpleNamespace(evidence=[ev]))
            # Both the Shadow disagreement item AND the segment_id-keyed heuristic hallucination item appear
            self.assertEqual(asr_page.queue_table.rowCount(), 2)

            # Apply both decisions, then move the shared project to the translation page.
            self.assertTrue(asr_page.keep_selected_original())
            self.assertTrue(asr_page.keep_selected_original())
            self.assertEqual(asr_page.queue_table.rowCount(), 0)
            with (
                patch("app.view.subtitle_interface.SubtitleThread.start"),
                patch.object(home.subtitle_optimization_interface, "_prepare_audition"),
            ):
                asr_page.proceed_translation_btn.click()
            home.subtitle_optimization_interface.set_processing(False)

            # The workspace and the saved project must retain the decisions.
            self.assertEqual(ws.model._data["1"]["segment_id"], sid)
            state, _ = ProjectTranslationState.load(str(srt), str(video))
            self.assertEqual(len(state.agent_review_dismissals), 2)
            ws.set_shadow_report(SimpleNamespace(evidence=[ev]))
            self.assertEqual(asr_page.queue_table.rowCount(), 0)

    def test_p2_5_stale_chinese_diagnostic_cannot_write_into_reloaded_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt_a = root / "diag_a.srt"
            srt_b = root / "diag_b.srt"
            srt_a.write_text("1\n00:00:01,000 --> 00:00:02,500\n雨の刃\n", encoding="utf-8")
            srt_b.write_text("1\n00:00:01,000 --> 00:00:02,500\n別の台詞\n", encoding="utf-8")

            home = HomeInterface()
            self._widgets.append(home)
            asr_page = home.asr_review_interface
            ws = home.subtitle_workspace
            self.assertTrue(home.subtitle_optimization_interface.load_subtitle_file(str(srt_a)))
            sid_a = ws.model._data["1"]["segment_id"]
            ev = ASRVerificationEvidence(
                evidence_id="ev-diag-1",
                segment_id=sid_a,
                start_ms=1000,
                end_ms=2500,
                suspect_type="disagreement",
                error_category="recognition_error",
                primary_text="雨の刃",
                secondary_text="破滅の刃",
                decision="shadow_candidate_recognition_error",
                reason_codes=["disagreement"],
                mode="shadow",
            )
            ws.set_shadow_report(SimpleNamespace(evidence=[ev]))

            release = threading.Event()
            started = threading.Event()

            def slow_compare(**_kwargs):
                started.set()
                release.wait(3.0)
                return CandidateComparisonResult(
                    meaning_a="旧项目A释义",
                    meaning_b="旧项目B释义",
                    difference_summary="过期诊断",
                    used_llm=True,
                )

            with patch(
                "app.core.subtitle_processor.review_assistant.compare_candidates_in_chinese",
                side_effect=slow_compare,
            ):
                asr_page.compare_selected_in_chinese()
                old_worker = asr_page._compare_worker
                self.assertTrue(started.wait(2.0))
                # Release worker right before loading Project B; even if finished fires late, it must be dropped
                old_gen = ws.project_generation
                old_key = asr_page._compare_request_key
                release.set()
                self.assertTrue(old_worker.wait(3000))
                # Load Project B
                self.assertTrue(home.subtitle_optimization_interface.load_subtitle_file(str(srt_b)))
                self.assertNotEqual(ws.project_generation, old_gen)
                # Simulate delayed queued slot delivery from old_worker after Project B loaded
                asr_page._on_compare_finished(
                    old_worker,
                    old_gen,
                    old_key,
                    CandidateComparisonResult(meaning_a="过期", difference_summary="过期"),
                )
                self.assertEqual(ws.ephemeral_asr_diagnostics, {})

    def test_p2_6_batch_translation_updates_never_rebuild_asr_queue_per_row(self):
        home = HomeInterface()
        self._widgets.append(home)
        asr_page = home.asr_review_interface
        ws = home.subtitle_workspace
        ws.model.update_all(
            {
                str(i): {
                    "start_time": i * 1000,
                    "end_time": i * 1000 + 800,
                    "original_subtitle": f"台詞{i}",
                    "translated_subtitle": "",
                    "segment_id": f"seg-{i}",
                }
                for i in range(1, 21)
            }
        )
        with patch.object(asr_page, "_refresh_queue", wraps=asr_page._refresh_queue) as spy_refresh:
            ws.model.update_data({str(i): f"译文{i}" for i in range(1, 21)})
            self.assertEqual(spy_refresh.call_count, 0)

    def test_p2_7_standalone_subtitle_without_video_never_starts_video_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            standalone = root / "only_sub.srt"
            out_srt = root / "only_sub-字幕.srt"
            standalone.write_text("1\n00:00:01,000 --> 00:00:02,000\nおはよう\n", encoding="utf-8")

            cfg.review_before_synthesis.value = True
            home = HomeInterface()
            self._widgets.append(home)
            tr_page = home.subtitle_optimization_interface
            self.assertTrue(tr_page.load_subtitle_file(str(standalone)))

            home.stackedWidget.setCurrentWidget(home.asr_review_interface)
            with patch("app.view.subtitle_interface.SubtitleThread.start"):
                home.asr_review_interface.proceed_translation_btn.click()

            self.assertIsNotNone(tr_page.task)
            self.assertIsNone(tr_page.task.video_path)
            self.assertFalse(tr_page.task.need_next_task)

            with (
                patch("app.view.subtitle_interface.InfoBar.success"),
                patch.object(home.video_synthesis_interface, "process") as mock_synth,
            ):
                tr_page.on_subtitle_optimization_finished(None, str(out_srt))
                mock_synth.assert_not_called()
            self.assertIsNot(home.stackedWidget.currentWidget(), home.video_synthesis_interface)
            tr_page.set_processing(False)


if __name__ == "__main__":
    unittest.main()
