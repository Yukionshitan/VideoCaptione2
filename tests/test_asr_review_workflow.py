# -*- coding: utf-8 -*-
"""Tests for Phase 5: 6-step workflow, AI-assisted `3 ASR 核查`, 3 modes, and ephemeral isolation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from qfluentwidgets import PrimaryPushButton
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.subtitle_processor.review_assistant import CandidateComparisonResult
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.subtitle_workspace import SubtitleWorkspace
from app.thread.review_threads import ShadowVerifierJobs, ShadowVerifierThread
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


class ASRReviewWorkflowTests(_IsolatedCase):
    def test_shared_shadow_refresh_coalesces_and_drops_stale_projects(self):
        ws = SubtitleWorkspace()
        ws.subtitle_path = "example.srt"
        jobs = ShadowVerifierJobs.for_workspace(ws)
        self.assertIs(jobs, ShadowVerifierJobs.for_workspace(ws))
        result = SimpleNamespace(has_reliable_evidence=True, report=SimpleNamespace(evidence=[]))
        key = (ws.project_generation, ws.subtitle_path, None)
        with patch.object(ws.project_service, "shadow_input_key", return_value=key) as inputs, patch.object(
            ShadowVerifierThread, "start",
        ) as start:
            jobs.request()
            jobs.request()
            start.assert_called_once()
            first = jobs.worker
            inputs.return_value = (*key, "ids-bound")
            first.ready.emit(result)
            self.assertIsNone(ws.shadow_report)
            self.assertEqual(start.call_count, 2)
            second = jobs.worker
            first.ready.emit(result)
            self.assertIs(jobs.worker, second)
            second.ready.emit(result)
            self.assertIs(ws.shadow_report, result.report)
            jobs.request()
            self.assertEqual(start.call_count, 2)
            jobs.request(force=True)
            late = jobs.worker
            ws.reset_review_ephemera()
            late.ready.emit(result)
            self.assertIsNone(ws.shadow_report)

    def test_auto_advance_does_not_wait_for_acoustic_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "demo.srt"
            sub.write_text("1\n00:00:00,000 --> 00:00:02,000\nどうぞ。\n", encoding="utf-8")
            home = HomeInterface()
            self._widgets.append(home)
            jobs = home.asr_review_interface._shadow_jobs
            self.assertIs(jobs, home.subtitle_review_interface._shadow_jobs)
            with patch.object(ShadowVerifierThread, "start") as start, patch.object(
                home, "_start_stage",
            ) as launch, patch.object(home.subtitle_workspace.project_service, "load_or_run_shadow_verifier") as sync:
                home.asr_review_interface.enter_from_transcription(str(sub), "", mode="smart")
                start.assert_called_once()
                launch.assert_called_once()
                sync.assert_not_called()
                self.assertIsNotNone(jobs.worker)
                jobs.stop()

    def test_timing_repair_batches_queue_refresh_and_revises_each_changed_row(self):
        home = HomeInterface()
        self._widgets.append(home)
        page = home.asr_review_interface
        workspace = home.subtitle_workspace
        workspace.model.update_all({
            str(i + 1): {
                "start_time": i * 1000, "end_time": i * 1000 + 1200,
                "original_subtitle": "これが台詞です", "translated_subtitle": "", "segment_id": f"seg-{i}",
            }
            for i in range(20)
        })
        with patch.object(page, "_refresh_queue", wraps=page._refresh_queue) as refresh:
            page.auto_fix_btn.click()
        self.assertEqual(refresh.call_count, 1)
        self.assertEqual(page.auto_fixed_value_label.text(), "19")
        self.assertEqual(workspace.model._data["19"]["end_time"], 19000)
        self.assertEqual([workspace.get_source_revision(f"seg-{i}") for i in range(20)], [1] * 19 + [0])

    def test_asr_handoff_reloads_changed_file_and_blocks_a_stale_project_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subtitle = root / "clip.srt"
            cue = "1\n00:00:01,000 --> 00:00:02,000\n"
            subtitle.write_text(cue + "以前の台詞\n", encoding="utf-8")
            cfg.set(cfg.asr_review_mode, "pro", save=False)
            home = HomeInterface()
            self._widgets.append(home)
            page = home.asr_review_interface
            translate = home.subtitle_optimization_interface
            home.switch_to_asr_review(str(subtitle), "")

            state, state_path = ProjectTranslationState.load(str(subtitle))
            with state.saving(state_path):
                pass
            with patch.object(translate, "process") as process, patch("app.view.subtitle_interface.InfoBar.error"):
                page.proceed_translation_btn.click()
                process.assert_not_called()
            self.assertIs(home.stackedWidget.currentWidget(), page)

            home.switch_to_asr_review(str(subtitle), "")
            subtitle.write_text(cue + "別のアプリから修正した台詞\n", encoding="utf-8")
            with patch.object(translate, "process") as process:
                page.proceed_translation_btn.click()
                process.assert_called_once()
            self.assertEqual(translate.model._data["1"]["original_subtitle"], "別のアプリから修正した台詞")

    def test_six_step_home_layout_shared_workspace_and_single_primary_button(self):
        home = HomeInterface()
        self._widgets.append(home)

        self.assertEqual(home.stackedWidget.count(), 6)
        self.assertIs(home.stackedWidget.widget(0), home.task_creation_interface)
        self.assertIs(home.stackedWidget.widget(1), home.transcription_interface)
        self.assertIs(home.stackedWidget.widget(2), home.asr_review_interface)
        self.assertIs(home.stackedWidget.widget(3), home.subtitle_optimization_interface)
        self.assertIs(home.stackedWidget.widget(4), home.subtitle_review_interface)
        self.assertIs(home.stackedWidget.widget(5), home.video_synthesis_interface)

        # Single PrimaryPushButton invariant on ASR Review page
        primaries = home.asr_review_interface.findChildren(PrimaryPushButton)
        self.assertEqual(primaries, [home.asr_review_interface.proceed_translation_btn])

        # Switching tabs stops audition on ASR Review as well as Translation and Review pages
        with (
            patch.object(home.asr_review_interface, "stop_audition") as stop_asr,
            patch.object(home.subtitle_optimization_interface, "stop_audition") as stop_tr,
            patch.object(home.subtitle_review_interface, "stop_audition") as stop_rv,
        ):
            home.stackedWidget.setCurrentWidget(home.asr_review_interface)
            home.stackedWidget.setCurrentWidget(home.subtitle_optimization_interface)
            self.assertGreaterEqual(stop_asr.call_count, 1)
            self.assertGreaterEqual(stop_tr.call_count, 1)
            self.assertGreaterEqual(stop_rv.call_count, 1)

    def test_three_asr_review_modes_fast_smart_and_pro(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "overlap.srt"
            video = root / "overlap.mp4"
            video.write_bytes(b"video")
            # Overlapping timestamps: row 1 ends at 3500ms while row 2 starts at 3000ms
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,500\nそれはちょっと違うと思います。\n\n"
                "2\n00:00:03,000 --> 00:00:05,000\nありがとう。\n",
                encoding="utf-8",
            )

            home = HomeInterface()
            self._widgets.append(home)
            asr_page = home.asr_review_interface

            # 1. Fast mode: immediately forwards to `4 字幕翻译`, does not auto-fix timing
            cfg.set(cfg.asr_review_mode, "fast", save=False)
            with patch.object(home, "_start_stage") as mock_start:
                home.switch_to_asr_review(str(srt), str(video))
                mock_start.assert_called_once()
                self.assertIs(mock_start.call_args.args[0], home.subtitle_optimization_interface)
                self.assertEqual(mock_start.call_args.args[2:], (str(srt), str(video)))
            self.assertEqual(asr_page.auto_fixed_value_label.text(), "0")
            self.assertEqual(asr_page.model._data["1"]["end_time"], 3500)

            # 2. Smart mode (default): deterministically repairs timing overlap & auto-advances
            cfg.set(cfg.asr_review_mode, "smart", save=False)
            with patch.object(home, "_start_stage") as mock_start:
                home.switch_to_asr_review(str(srt), str(video))
                mock_start.assert_called_once()
                self.assertIs(mock_start.call_args.args[0], home.subtitle_optimization_interface)
                self.assertEqual(mock_start.call_args.args[2:], (str(srt), str(video)))
            self.assertEqual(asr_page.auto_fixed_value_label.text(), "1")
            self.assertEqual(asr_page.model._data["1"]["end_time"], 3000)

            # 3. Pro mode: pauses on `3 ASR 核查` until user clicks `进入字幕翻译` or `跳过核查直接翻译`
            cfg.set(cfg.asr_review_mode, "pro", save=False)
            with patch.object(home, "_start_stage") as mock_start:
                home.switch_to_asr_review(str(srt), str(video))
                mock_start.assert_not_called()
                self.assertIs(home.stackedWidget.currentWidget(), asr_page)
                asr_page.proceed_translation_btn.click()
                mock_start.assert_called_once()
                self.assertIs(mock_start.call_args.args[0], home.subtitle_optimization_interface)
                self.assertEqual(mock_start.call_args.args[2:], (str(srt), str(video)))

    def test_ephemeral_chinese_diagnostic_is_strictly_isolated_from_translation_cache_and_rows(self):
        home = HomeInterface()
        self._widgets.append(home)
        asr_page = home.asr_review_interface
        tr_page = home.subtitle_optimization_interface
        ws = home.subtitle_workspace

        ws.model.update_all(
            {
                "1": {
                    "start_time": 4000,
                    "end_time": 6600,
                    "original_subtitle": "それはちょっと違うと思います。",
                    "translated_subtitle": "",
                    "segment_id": "seg-disagree-1",
                }
            }
        )
        ev = ASRVerificationEvidence(
            evidence_id="ev-disagree-1",
            segment_id="seg-disagree-1",
            start_ms=4000,
            end_ms=6600,
            suspect_type="disagreement",
            error_category="recognition_error",
            primary_text="それはちょっと違うと思います。",
            secondary_text="それはちょっと違うと思うんです。",
            decision="shadow_candidate_recognition_error",
            reason_codes=["disagreement"],
            mode="shadow",
        )
        ws.set_shadow_report(SimpleNamespace(evidence=[ev]))
        self.assertEqual(asr_page.queue_table.rowCount(), 1)
        self.assertEqual(asr_page.suggested_review_value_label.text(), "1")

        fake_cmp = CandidateComparisonResult(
            meaning_a="我觉得那有点不一样。",
            meaning_b="我是觉得那有点不一样。",
            difference_summary="两个候选语义基本一致，主要差异为句尾语气。",
            recommendation="same",
            reason="现有证据不足以确认哪个版本更符合音频，建议保留原文。",
            confidence="low",
            used_llm=True,
        )
        with (
            patch(
                "app.core.subtitle_processor.review_assistant.compare_candidates_in_chinese",
                return_value=fake_cmp,
            ),
            patch("app.core.storage.cache_manager.CacheManager.__init__", return_value=None) as mock_cache_init,
            patch("app.core.storage.cache_manager.CacheManager.set_translation") as mock_legacy_cache,
            patch("app.core.storage.cache_manager.CacheManager.set_llm_result") as mock_llm_cache,
        ):
            asr_page.compare_selected_in_chinese()
            self.assertIsNotNone(asr_page._compare_worker)
            self.assertTrue(asr_page._compare_worker.wait(3000))
            self.app.processEvents()

            # Ephemeral Chinese diagnostic rendered on card and stored only in workspace.ephemeral_asr_diagnostics
            self.assertIn("我觉得那有点不一样", asr_page.orig_zh_ref_label.text())
            self.assertIn("我是觉得那有点不一样", asr_page.cand_zh_ref_label.text())
            self.assertEqual(len(ws.ephemeral_asr_diagnostics), 1)
            # Zero pollution of formal Translation Cache / SegmentTranslationCache or translated_subtitle!
            mock_cache_init.assert_not_called()
            mock_legacy_cache.assert_not_called()
            mock_llm_cache.assert_not_called()
            self.assertEqual(tr_page.model._data["1"]["translated_subtitle"], "")

        # Adopting candidate updates shared workspace original_subtitle & bumps source_revision
        before_rev = ws.get_source_revision("seg-disagree-1")
        self.assertTrue(asr_page.adopt_selected_candidate())
        self.assertEqual(
            tr_page.model._data["1"]["original_subtitle"],
            "それはちょっと違うと思うんです。",
        )
        self.assertGreater(ws.get_source_revision("seg-disagree-1"), before_rev)
        self.assertEqual(asr_page.queue_table.rowCount(), 0)


if __name__ == "__main__":
    unittest.main()
