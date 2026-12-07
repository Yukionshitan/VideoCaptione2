"""Regression tests for 2D fixes (UIA-01/02/03/04/05/06, CON-06/08, TRN-02/05)."""

from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PyQt5.QtWidgets import QApplication, QLineEdit, QMessageBox
from qfluentwidgets.common.config import QConfig

import qt_test_support  # noqa: F401
from app.common.config import cfg
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.gap_review import sync_gap_records
from app.core.entities import (
    SubtitleConfig,
    SubtitleTask,
    SynthesisConfig,
    TargetLanguageEnum,
    TranslatorServiceEnum,
)
from app.core.subtitle_processor.cast_validator import CastPair
from app.core.subtitle_processor.errors import SubtitleProcessError
from app.core.subtitle_processor.pipeline_runner import SubtitlePipelineRunner
from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    LLMRequestRunner,
    RateLimitRegistry,
)
from app.core.subtitle_processor.segment_cache import BatchContextSnapshot
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_workspace import SubtitleWorkspace
from app.thread.batch_process_thread import BatchTask, BatchTaskStatus, BatchTaskType
from app.view.batch_process_interface import BatchProcessInterface
from app.view.home_interface import HomeInterface
from app.view.main_window import MainWindow


class _IsolatedHomeCase(unittest.TestCase):
    def setUp(self):
        self.app = qt_test_support.application
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self.addCleanup(self._save_patch.stop)
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        self._original_cfg = [(item, item.value) for item in items if hasattr(item, "serialize")]
        self.addCleanup(self._restore_cfg)
        self._widgets = []
        self.addCleanup(self._close_widgets)
        RateLimitRegistry.reset()
        self.addCleanup(RateLimitRegistry.reset)

    def _restore_cfg(self):
        for item, value in self._original_cfg:
            item.value = value

    def _close_widgets(self):
        for w in self._widgets:
            try:
                w.close()
                w.deleteLater()
            except Exception:
                pass
        self.app.processEvents()


class EditorSwitchAndBusyGuardTests(_IsolatedHomeCase):
    def test_uia01_open_editor_commits_to_project_a_not_project_b_on_background_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_a = root / "project_a.srt"
            sub_b = root / "project_b.srt"
            ASRData([ASRDataSeg("A原文", 0, 1200, "A旧译文")]).to_srt(save_path=str(sub_a), layout="原文在上")
            ASRData([ASRDataSeg("B原文", 0, 1200, "")]).to_srt(save_path=str(sub_b), layout="原文在上")

            home = HomeInterface()
            self._widgets.append(home)
            review = home.subtitle_review_interface
            self.assertTrue(review.load_subtitle_file(str(sub_a)))
            home.open_subtitle_review()
            self.app.processEvents()

            # Open an active in-place cell editor on row 0, col 3 (translated subtitle)
            idx = review.model.index(0, 3)
            review.subtitle_table.setCurrentIndex(idx)
            review.subtitle_table.edit(idx)
            self.app.processEvents()
            editors = [
                ed for ed in review.subtitle_table.viewport().findChildren(QLineEdit)
                if not ed.isHidden()
            ]
            self.assertTrue(editors, "Expected active cell editor")
            editors[0].setText("A正在输入的新译文")

            # Background project switch to B (like smart/fast transcription completion)
            home.subtitle_workspace.project_service.load_subtitle_project(str(sub_b))
            self.app.processEvents()

            # B's row must NOT receive A's typed text or become frozen
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "")
            self.assertNotEqual(review.model._data["1"].get("review_status"), "frozen")

            # Reload A and verify its draft preserved the typed text!
            home.subtitle_workspace.project_service.load_subtitle_project(str(sub_a))
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "A正在输入的新译文")

    def test_uia02_background_transcription_does_not_hijack_active_review_and_respects_batch_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_a = root / "project_a.srt"
            sub_b = root / "project_b.raw.srt"
            vid_b = root / "project_b.mp4"
            vid_b.write_bytes(b"video-b")
            ASRData([ASRDataSeg("A原文", 0, 1000, "A译文")]).to_srt(save_path=str(sub_a), layout="原文在上")
            ASRData([ASRDataSeg("B原文", 0, 1000, "")]).to_srt(save_path=str(sub_b), layout="仅原文")

            home = HomeInterface()
            self._widgets.append(home)
            self.assertTrue(home.subtitle_review_interface.load_subtitle_file(str(sub_a)))
            home.open_subtitle_review()
            home.subtitle_workspace.dirty = True

            # 1) While Step 2 transcription is busy, review/translation pages refuse loading another subtitle
            home.transcription_interface.is_processing = True
            with patch("app.view.subtitle_review_interface.InfoBar.warning"), \
                    patch("app.view.subtitle_interface.InfoBar.warning"):
                self.assertFalse(home.subtitle_review_interface.load_subtitle_file(str(sub_b)))
                self.assertFalse(home.subtitle_optimization_interface.load_subtitle_file(str(sub_b)))
            home.transcription_interface.is_processing = False

            # 2) When transcription of B finishes while user is actively editing A on Step 5, do NOT hijack or auto-translate
            with patch("app.view.home_interface.InfoBar.info"), \
                    patch.object(home.subtitle_optimization_interface, "process") as auto_tr:
                home.switch_to_asr_review(str(sub_b), str(vid_b))
            auto_tr.assert_not_called()
            self.assertEqual(Path(home.subtitle_workspace.subtitle_path).resolve(), sub_a.resolve())
            self.assertEqual(home._pending_transcription_result, (str(sub_b), str(vid_b)))

            # 3) Batch same-media conflict blocks HomeInterface from starting transcription on same media
            batch_ui = BatchProcessInterface()
            self._widgets.append(batch_ui)
            bt = BatchTask(str(vid_b), BatchTaskType.FULL_PROCESS)
            bt.status = BatchTaskStatus.RUNNING
            batch_ui.batch_thread.current_tasks[str(vid_b)] = bt
            fake_win = SimpleNamespace(batchProcessInterface=batch_ui, tr=lambda s: s)
            home.set_batch_conflict_checker(lambda media_path=None: MainWindow._batch_conflict_reason(fake_win, media_path))
            self.assertIsNotNone(home.busy_reason(media_path=str(vid_b)))
            with patch("app.view.home_interface.InfoBar.warning"), \
                    patch.object(home.transcription_interface, "process") as tr_start:
                home.switch_to_transcription(str(vid_b))
            tr_start.assert_not_called()


class SourceFlagDirtyAndDraftExitTests(_IsolatedHomeCase):
    def test_uia03_tab_switch_preserves_editing_source_subtitle_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_srt = root / "clip.raw.srt"
            ASRData([ASRDataSeg("原始句", 0, 1200)]).to_srt(save_path=str(raw_srt), layout="仅原文")

            home = HomeInterface()
            self._widgets.append(home)
            home.subtitle_workspace.project_service.load_subtitle_project(
                str(raw_srt), restore_reviewed=False
            )
            self.assertTrue(home.subtitle_workspace.editing_source_subtitle)

            # Switch to Step 4 and Step 5 and back -> flag MUST stay True
            home.stackedWidget.setCurrentWidget(home.subtitle_optimization_interface)
            self.app.processEvents()
            self.assertTrue(home.subtitle_workspace.editing_source_subtitle)

            home.stackedWidget.setCurrentWidget(home.subtitle_review_interface)
            self.app.processEvents()
            self.assertTrue(home.subtitle_workspace.editing_source_subtitle)

            home.stackedWidget.setCurrentWidget(home.asr_review_interface)
            self.app.processEvents()
            self.assertTrue(home.subtitle_workspace.editing_source_subtitle)

    def test_uia04_row_error_highlights_do_not_dirty_workspace_while_real_edits_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "demo.srt"
            ASRData([ASRDataSeg("原文1", 0, 1000, "译文1")]).to_srt(save_path=str(sub), layout="原文在上")

            home = HomeInterface()
            self._widgets.append(home)
            tr_page = home.subtitle_optimization_interface
            self.assertTrue(tr_page.load_subtitle_file(str(sub)))
            self.assertFalse(home.subtitle_workspace.dirty)

            # Simulating failed run error highlighting must NOT mark dirty
            tr_page.set_processing(True)
            tr_page._pending_error_detail = {
                "stage": "translate",
                "failed_rows": [{"row_key": "1", "reason": "timeout", "stage": "translate"}],
            }
            with patch("app.view.subtitle_interface.InfoBar.error"):
                tr_page.on_subtitle_optimization_error("timeout")
            self.assertFalse(home.subtitle_workspace.dirty)

            # Direct set_row_errors / clear_row_errors outside processing must NOT mark dirty
            home.subtitle_workspace.model.set_row_errors([{"row_key": "1", "reason": "err"}])
            self.assertFalse(home.subtitle_workspace.dirty)
            home.subtitle_workspace.model.clear_row_errors()
            self.assertFalse(home.subtitle_workspace.dirty)

            # Genuine user cell edit DOES mark dirty
            home.subtitle_workspace.model.setData(home.subtitle_workspace.model.index(0, 3), "新译文")
            self.assertTrue(home.subtitle_workspace.dirty)

    def test_con08_exit_draft_not_overwritten_by_about_to_quit_flush(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "demo.srt"
            ASRData([ASRDataSeg("原文1", 0, 1000, "旧译文")]).to_srt(save_path=str(sub), layout="原文在上")

            home = HomeInterface()
            self._widgets.append(home)
            tr_page = home.subtitle_optimization_interface
            self.assertTrue(tr_page.load_subtitle_file(str(sub)))
            home.subtitle_workspace.model.setData(home.subtitle_workspace.model.index(0, 3), "审校好的译文")
            self.assertTrue(home.subtitle_workspace.dirty)

            # Processing starts -> pre-run draft saves "审校好的译文"
            tr_page.set_processing(True)
            # Pipeline displays temporary intermediate row
            home.subtitle_workspace.model._data["1"]["translated_subtitle"] = "PIPELINE-INTERMEDIATE"

            # User chooses "保存草稿并退出" -> keeps pre-run draft and locks exit draft
            self.assertTrue(home.save_subtitle_draft_on_exit())
            # Window closes: translation thread stops & releases processing, then aboutToQuit calls flush_subtitle_draft
            tr_page.set_processing(False)
            home.flush_subtitle_draft()

            # Reloading recovers "审校好的译文", NOT "PIPELINE-INTERMEDIATE"
            draft_path = home.subtitle_workspace.project_service._current_draft_path()
            draft_payload = home.subtitle_workspace.project_service._read_review_draft(draft_path)
            self.assertIsNotNone(draft_payload)
            self.assertEqual(draft_payload["rows"]["1"]["translated_subtitle"], "审校好的译文")


class BatchHandoffAndGapMergeTests(_IsolatedHomeCase):
    def test_uia05_batch_review_handoff_honors_keep_original_and_preserves_link_on_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.set(cfg.work_dir, str(root / "work"), save=False)
            cfg.set(cfg.review_before_synthesis, True, save=False)
            cfg.set(cfg.need_translate, True, save=False)
            video = root / "clip.mp4"
            video.write_bytes(b"vid")
            raw_srt = root / "work" / "clip" / "subtitle" / "clip.raw.srt"
            raw_srt.parent.mkdir(parents=True, exist_ok=True)
            ASRData([
                ASRDataSeg("第一行", 0, 1000, "译文1"),
                ASRDataSeg("第二行未翻", 1200, 2200, ""),
            ]).to_srt(save_path=str(raw_srt), layout="原文在上")

            home = HomeInterface()
            batch_ui = BatchProcessInterface()
            self._widgets.extend([home, batch_ui])

            bt = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
            bt.status = BatchTaskStatus.NEEDS_REVIEW
            bt.source_subtitle_path = str(raw_srt)
            bt.subtitle_output_path = str(raw_srt)
            bt.subtitle_config = SubtitleConfig(
                need_translate=True,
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
            MainWindow._open_batch_item_in_review(fake_win, str(raw_srt), str(video))
            self.assertEqual(home.subtitle_workspace.batch_review_file_path, str(video))
            switched.clear()

            # 1) If resume_synthesis_task rejects (returns False), batch_review_file_path MUST stay attached
            with patch.object(home.subtitle_review_interface, "_confirm_untranslated_rows", return_value=True), \
                    patch.object(batch_ui, "resume_synthesis_task", return_value=False):
                home.subtitle_review_interface.confirm_and_proceed_to_synthesis()
            self.assertEqual(home.subtitle_workspace.batch_review_file_path, str(video))
            self.assertEqual(switched, [])

            # 2) User chooses "保留原文并继续" -> real resume_synthesis_task receives force=True and succeeds!
            with patch.object(home.subtitle_review_interface, "_confirm_untranslated_rows", return_value=True), \
                    patch.object(batch_ui.batch_thread, "isRunning", return_value=True), \
                    patch("app.view.batch_process_interface.InfoBar.success"):
                home.subtitle_review_interface.confirm_and_proceed_to_synthesis()
            self.assertEqual(bt.status, BatchTaskStatus.WAITING)
            self.assertTrue(bt.force_synthesis)
            self.assertIsNone(home.subtitle_workspace.batch_review_file_path)
            self.assertIn(batch_ui, switched)

    def test_uia06_merge_rows_preserves_non_first_and_multiple_gap_ids_across_sync(self):
        model = SubtitleTableModel({
            "1": {"start_time": 0, "end_time": 1000, "original_subtitle": "普通句", "translated_subtitle": "译1", "segment_id": "s1"},
            "2": {"start_time": 1100, "end_time": 2000, "original_subtitle": "漏句A", "translated_subtitle": "译2", "segment_id": "s2", "source_gap_id": "gap-1"},
            "3": {"start_time": 2100, "end_time": 3000, "original_subtitle": "漏句B", "translated_subtitle": "译3", "segment_id": "s3", "source_gap_id": "gap-2"},
        })
        ws = SubtitleWorkspace(model)
        ws.set_gap_review_state([
            {"gap_id": "gap-1", "start_ms": 1100, "end_ms": 2000, "resolution": "accepted", "linked_segment_id": "s2"},
            {"gap_id": "gap-2", "start_ms": 2100, "end_ms": 3000, "resolution": "accepted", "linked_segment_id": "s3"},
        ])

        # Merge ordinary row 0 + gap row 1 -> gap-1 must be preserved and remain accepted
        idx = ws.edit_service.merge_rows([0, 1])
        self.assertEqual(idx, 0)
        self.assertEqual(model._data["1"]["source_gap_id"], "gap-1")
        rec1 = next(r for r in ws.gap_records if r["gap_id"] == "gap-1")
        self.assertEqual(rec1["resolution"], "accepted")
        self.assertEqual(rec1["linked_segment_id"], model._data["1"]["segment_id"])

        # Merge again with gap row 2 -> BOTH gap-1 and gap-2 remain accepted across sync_gap_records!
        ws.edit_service.merge_rows([0, 1])
        self.assertEqual(model._data["1"]["source_gap_id"], "gap-1,gap-2")
        segs = ASRData.from_json(model._data).segments
        resynced = sync_gap_records(ws.gap_records, segs)
        self.assertEqual({r["gap_id"]: r["resolution"] for r in resynced}, {"gap-1": "accepted", "gap-2": "accepted"})


class RateLimitFrozenFailureAndCastCacheTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()
        self.addCleanup(RateLimitRegistry.reset)

    def test_con06_huge_retry_after_raises_immediately_without_poisoning_bucket(self):
        bucket = RateLimitRegistry.get_bucket("https://api.example.invalid/v1", "k1", max_concurrency=2)
        stop = threading.Event()
        logger = MagicMock()
        runner = LLMRequestRunner(bucket, stop, logger, stage="translate", cancel_message="cancelled")

        class Fake429(Exception):
            status_code = 429
            response = SimpleNamespace(headers={"Retry-After": "86400"})

        t0 = time.monotonic()
        with self.assertRaises(BatchTransportError) as ctx:
            runner.invoke(lambda: (_ for _ in ()).throw(Fake429("daily quota")))
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertIn("86400", str(ctx.exception))
        # Shared bucket must NOT lock cooldown_until (sleep) for 86400s
        self.assertLessEqual(bucket.cooldown_until, time.monotonic() + 1.0)
        self.assertGreater(bucket.blocked_until, time.monotonic() + 1000.0)

        # A second runner on the SAME bucket fails fast without sleeping OR hitting the server
        t1 = time.monotonic()
        runner2 = LLMRequestRunner(bucket, stop, logger, stage="translate", cancel_message="cancelled")
        sent = []
        with self.assertRaises(BatchTransportError) as ctx2:
            runner2.invoke(lambda: sent.append(1) or "ok")
        self.assertLess(time.monotonic() - t1, 1.0)
        self.assertFalse(ctx2.exception.retryable)
        self.assertEqual(sent, [])

        # An isolated bucket (different key) still proceeds immediately
        other_bucket = RateLimitRegistry.get_bucket("https://api.example.invalid/v1", "k2", max_concurrency=2)
        runner3 = LLMRequestRunner(other_bucket, stop, logger, stage="translate", cancel_message="cancelled")
        self.assertEqual(runner3.invoke(lambda: "ok"), "ok")

    def test_trn02_total_failure_guard_triggers_even_when_frozen_rows_exist(self):
        runner = SubtitlePipelineRunner()
        data = ASRData([
            ASRDataSeg("冻结行", 0, 1000, "已定稿", review_status="frozen", translation_language="简体中文"),
            ASRDataSeg("待翻1", 1000, 2000, "", review_status="pending"),
            ASRDataSeg("待翻2", 2000, 3000, "", review_status="pending"),
        ])
        task = SubtitleTask(
            subtitle_path="demo.srt",
            output_path="out.srt",
            subtitle_config=SubtitleConfig(target_language="简体中文"),
        )
        proc = SimpleNamespace(skipped_rows=[
            {"row_key": "2", "stage": "translate", "reason": "HTTP 503"},
            {"row_key": "3", "stage": "translate", "reason": "HTTP 503"},
        ])
        with self.assertRaises(SubtitleProcessError):
            runner._stage_skips(task, proc, data, "translate", automatic=True)

        opt_proc = SimpleNamespace(skipped_rows=[
            {"row_key": "2", "stage": "optimize", "reason": "HTTP 503"},
            {"row_key": "3", "stage": "optimize", "reason": "HTTP 503"},
        ])
        with self.assertRaises(SubtitleProcessError):
            runner._stage_skips(task, opt_proc, data, "optimize", automatic=True)

    def test_trn05_active_cast_presets_change_effective_glossary_version_and_segment_cache_key(self):
        with patch.object(OpenAITranslator, "_init_client"), \
                patch("app.core.subtitle_processor.translate.CacheManager"):
            tr = OpenAITranslator(
                thread_num=1, batch_num=5, target_language="简体中文",
                model="gpt-4o-mini", base_url="http://localhost:8000/v1", api_key="k",
            )
        tr._active_cast_pairs = []
        v_none = tr._effective_glossary_version()

        tr._active_cast_pairs = [CastPair(role_ja="春香", va_ja="中村繪里子", role_zh="春香", va_zh="中村绘里子")]
        v_preset1 = tr._effective_glossary_version()

        tr._active_cast_pairs = [CastPair(role_ja="春香", va_ja="中村繪里子", role_zh="天海春香", va_zh="中村绘里子")]
        v_preset2 = tr._effective_glossary_version()

        self.assertNotEqual(v_none, v_preset1)
        self.assertNotEqual(v_preset1, v_preset2)

        row = {"text": "春香役の中村です"}
        snap_none = BatchContextSnapshot.build(
            batch_rows=[row], before=(), after=(), source_language="ja", target_language="简体中文",
            base_url="http://localhost:8000/v1", model_name="gpt-4o-mini", temperature=0.3,
            is_reflect=False, prompt_hash="p1", glossary_version=v_none,
        )
        snap_p1 = BatchContextSnapshot.build(
            batch_rows=[row], before=(), after=(), source_language="ja", target_language="简体中文",
            base_url="http://localhost:8000/v1", model_name="gpt-4o-mini", temperature=0.3,
            is_reflect=False, prompt_hash="p1", glossary_version=v_preset1,
        )
        snap_p2 = BatchContextSnapshot.build(
            batch_rows=[row], before=(), after=(), source_language="ja", target_language="简体中文",
            base_url="http://localhost:8000/v1", model_name="gpt-4o-mini", temperature=0.3,
            is_reflect=False, prompt_hash="p1", glossary_version=v_preset2,
        )
        k0 = snap_none.segment_cache_key(0, row["text"])
        k1 = snap_p1.segment_cache_key(0, row["text"])
        k2 = snap_p2.segment_cache_key(0, row["text"])
        self.assertEqual(len({k0, k1, k2}), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
