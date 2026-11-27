# -*- coding: utf-8 -*-
"""Regression tests for anti-freeze & performance fixes across relisten, gap review, logger, and UI."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "tests")]

from qt_test_support import application as app
from PyQt5 import sip
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget

from qfluentwidgets import InfoBar, QConfig

from app.components.gap_review_dialog import GapReviewDialog, GapReviewThread
from app.components.row_retranscribe_dialog import RowRetranscribeThread
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.gap_verifier import (
    GapReviewCue,
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LOW_CONFIDENCE,
    _whisper_clips,
)
from app.core.bk_asr.qwen_runner import QwenLocalRunner
from app.core.bk_asr.row_retranscriber import RowRetranscribeResult
from app.core.entities import SubtitleConfig, SubtitleTask, TranscribeConfig, TranscribeTask
from app.core.utils import logger as logger_mod
from app.core.utils.cancellation import (
    CancellationToken,
    TaskCancelled,
    cancellation_scope,
    run_process,
)
from app.thread.cancellable_thread import CancellableThread
from app.thread.subtitle_thread import SubtitleThread
from app.thread.transcript_thread import TranscriptThread
from app.view.home_interface import HomeInterface
from app.view.subtitle_interface import SubtitleInterface


class FreezeAndPerformanceFixTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(QConfig, "save"))
        for method in ("success", "error", "info", "warning"):
            self.stack.enter_context(patch.object(InfoBar, method))
        self.widgets = []

    def tearDown(self):
        for widget in self.widgets:
            try:
                widget.close()
            except Exception:
                pass
            if not sip.isdeleted(widget):
                sip.delete(widget)
        app.processEvents()
        self.stack.close()

    # ------------------------------------------------------------------ 1. Logger lock storm

    def test_logger_shares_single_file_handler_and_rolls_over_cleanly(self):
        log_file = self.root / "shared_perf.log"
        resolved = str(log_file.resolve())
        loggers = []
        try:
            for idx in range(40):
                lg = logger_mod.setup_logger(
                    f"perf_shared_logger_{id(self)}_{idx}",
                    log_file=str(log_file),
                    console_output=False,
                )
                loggers.append(lg)

            file_handlers = {
                h
                for lg in loggers
                for h in lg.handlers
                if isinstance(h, logging.handlers.RotatingFileHandler)
            }
            self.assertEqual(len(file_handlers), 1, "All 40 loggers must share 1 single file handler")
            shared = next(iter(file_handlers))
            shared.maxBytes = 180

            for idx, lg in enumerate(loggers):
                lg.info("line-%02d-" + ("x" * 60), idx)

            backup = Path(f"{log_file}.1")
            self.assertTrue(backup.is_file(), "Shared single-handle rollover must succeed on Windows")

            # Simulate an external process holding the log file during rollover -> must never raise.
            with patch.object(
                logging.handlers.RotatingFileHandler,
                "doRollover",
                side_effect=PermissionError(13, "WinError 32"),
            ):
                shared.doRollover()
                loggers[0].info("still logs cleanly after transient lock")
        finally:
            shared = logger_mod._SHARED_FILE_HANDLERS.pop(resolved, None)
            for lg in loggers:
                for h in list(lg.handlers):
                    lg.removeHandler(h)
            if shared is not None:
                shared.close()

    # ------------------------------------------------------------------ 2. Cancellation & deadlocks

    def test_run_process_cancellation_cleanup_is_bounded_and_never_deadlocks(self):
        token = CancellationToken()
        fake_proc = MagicMock()
        fake_proc.pid = None
        fake_proc.args = ["fake-tool"]
        fake_proc.poll.return_value = None
        fake_proc.stdout = MagicMock()
        fake_proc.stderr = MagicMock()

        comm_timeouts = []

        def fake_communicate(timeout=None):
            comm_timeouts.append(timeout)
            if len(comm_timeouts) == 1:
                token.event.set()
                raise subprocess.TimeoutExpired(fake_proc.args, timeout or 0.2)
            # Cleanup communicate must pass a finite timeout instead of blocking forever.
            self.assertIsNotNone(timeout)
            raise subprocess.TimeoutExpired(fake_proc.args, timeout)

        fake_proc.communicate.side_effect = fake_communicate

        with patch("app.core.utils.cancellation.start_process", return_value=fake_proc):
            with self.assertRaises(TaskCancelled):
                with cancellation_scope(token):
                    run_process(["fake-tool"], capture_output=True)

        self.assertGreaterEqual(len(comm_timeouts), 2)
        self.assertIsNotNone(comm_timeouts[-1], "Cleanup communicate() must be bounded with a timeout")
        self.assertTrue(fake_proc.kill.called)

    def test_cancellable_thread_stop_does_not_block_gui_thread(self):
        thread = CancellableThread()
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        thread.cancel_token.track(fake_proc)

        reaped = threading.Event()

        def slow_kill(_proc):
            time.sleep(0.25)
            reaped.set()

        with patch("app.core.utils.cancellation.kill_process", side_effect=slow_kill):
            t0 = time.perf_counter()
            thread.stop()
            elapsed = time.perf_counter() - t0

        self.assertTrue(thread.cancel_token.event.is_set())
        self.assertLess(elapsed, 0.12, "CancellableThread.stop() must not stall the Qt GUI thread")
        self.assertTrue(reaped.wait(2.0), "Background reaper must still terminate tracked subprocesses")

    # ------------------------------------------------------------------ 3. Relisten & Gap review

    def test_row_retranscribe_thread_passes_stop_event_to_chinese_gloss(self):
        media = self.root / "sample.mp4"
        media.write_bytes(b"00")
        rows_payload = [(0, "1", 0, 2000, "こんにちは")]
        sub_cfg = SubtitleConfig(base_url="https://api.example.com/v1", api_key="k", llm_model="m")
        worker = RowRetranscribeThread(
            str(media),
            rows_payload,
            None,
            subtitle_rows={"1": {"original_subtitle": "こんにちは", "translated_subtitle": "你好"}},
            subtitle_config=sub_cfg,
            auto_chinese_gloss=True,
        )
        fake_result = RowRetranscribeResult(
            row_index=0,
            row_key="1",
            start_ms=0,
            end_ms=2000,
            current_text="こんにちは",
            whisper_text="こんばんは",
            qwen_text="こんばんは",
            recommended_text="こんばんは",
        )
        captured = {}

        def fake_gloss(reqs, **kwargs):
            captured.update(kwargs)
            return {"0": {"こんばんは": {"chinese": "晚上好", "fit": "good", "note": ""}}}

        with patch(
            "app.components.row_retranscribe_dialog.retranscribe_subtitle_rows",
            return_value=[fake_result],
        ), patch(
            "app.components.row_retranscribe_dialog.gloss_candidates_batch_in_chinese",
            side_effect=fake_gloss,
        ):
            worker.run()

        self.assertIs(captured.get("stop_event"), worker._stop_event)
        worker.stop()
        self.assertTrue(worker._stop_event.is_set())

    def test_whisper_clips_and_qwen_runner_emit_heartbeat_and_cap_timeout(self):
        engine = SimpleNamespace(
            repair_model="large-v3",
            program_info=SimpleNamespace(help_text="audio [audio ...]"),
            _build_command=lambda first, **_kw: ["fw.exe", first],
            _make_segments=lambda _srt: [],
        )
        clips = [{"index": i, "path": str(self.root / f"c{i}.wav"), "whisper": ""} for i in range(64)]
        calls = []
        progress_msgs = []

        def fake_run_process(cmd, **kwargs):
            calls.append(kwargs)
            if kwargs.get("heartbeat"):
                kwargs["heartbeat"](3.2)
            return subprocess.CompletedProcess(cmd, 0)

        with patch("app.core.bk_asr.gap_verifier.run_process", side_effect=fake_run_process):
            _whisper_clips(engine, clips, lambda pct, msg: progress_msgs.append((pct, msg)))

        self.assertEqual(len(calls), 1)
        self.assertIsNotNone(calls[0].get("heartbeat"))
        self.assertLessEqual(calls[0]["timeout"], 1800)
        self.assertTrue(any("已耗时 3 秒" in msg for _, msg in progress_msgs))

        model_dir = self.root / "qwen-model"
        model_dir.mkdir()
        (model_dir / "decoder.int8.onnx").write_bytes(b"ok")
        runner = QwenLocalRunner(model_dir=model_dir)
        qwen_calls = []

        def fake_qwen_run(cmd, **kwargs):
            qwen_calls.append(kwargs)
            return subprocess.CompletedProcess(cmd, 0)

        with patch("app.core.bk_asr.qwen_runner.run_process", side_effect=fake_qwen_run):
            runner.run_manifest(clips, self.root)

        self.assertEqual(len(qwen_calls), 1)
        self.assertLessEqual(qwen_calls[0]["timeout"], 1800)

    def test_gap_review_dialog_removes_heavy_drop_shadow_and_populates_250_rows_fast(self):
        parent = QWidget()
        parent.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.widgets.append(parent)
        with patch.object(GapReviewThread, "start"):
            dialog = GapReviewDialog("dummy.mp4", [], None, parent)
            dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
            self.widgets.append(dialog)

        self.assertIsNone(
            dialog.container.graphicsEffect(),
            "GapReviewDialog must not apply software QGraphicsDropShadowEffect over IndeterminateProgressBar",
        )
        rows = [
            GapReviewCue(
                i * 2000,
                i * 2000 + 1500,
                whisper=f"テスト発話 {i}",
                qwen=f"テスト別候補 {i}",
                reason="两模型读音有分歧",
                tier=TIER_DISPUTED if i % 3 == 0 else (TIER_AGREED if i % 3 == 1 else TIER_LOW_CONFIDENCE),
                suggested=f"テスト発話 {i}" if i % 3 == 1 else "",
                gap_id=f"gap-{i}",
            )
            for i in range(250)
        ]
        t0 = time.perf_counter()
        dialog._show_rows(rows)
        elapsed = time.perf_counter() - t0

        self.assertEqual(dialog.table.rowCount(), 250)
        self.assertLess(elapsed, 1.5, f"Populating 250 gap rows took too long: {elapsed:.2f}s")
        dialog.done(0)

    # ------------------------------------------------------------------ 4. UI storms & shared audition

    def test_subtitle_interface_skips_setRowHidden_loop_when_filter_is_all(self):
        src = self.root / "fifty.srt"
        ASRData([ASRDataSeg(f"Line {i}", i * 1000, i * 1000 + 800) for i in range(1, 51)]).to_srt(
            save_path=str(src)
        )
        page = SubtitleInterface()
        page.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.widgets.append(page)
        with patch.object(page, "_prepare_audition"):
            page.load_subtitle_file(str(src))

        with patch.object(page.subtitle_table, "setRowHidden", wraps=page.subtitle_table.setRowHidden) as spy:
            page._refresh_review_ui()
            self.assertEqual(spy.call_count, 0, "Filter='all' with no hidden rows must not touch setRowHidden")

            page._set_review_filter("untranslated")
            self.assertEqual(spy.call_count, 50)
            spy.reset_mock()

            page._set_review_filter("all")
            self.assertEqual(spy.call_count, 50)
            self.assertFalse(page._has_hidden_rows)
            spy.reset_mock()

            page._refresh_review_ui()
            self.assertEqual(spy.call_count, 0)

    def test_home_interface_shares_single_audition_controller_and_sleeps_hidden_tabs(self):
        home = HomeInterface()
        home.setAttribute(Qt.WA_DontShowOnScreen, True)
        home.show()
        self.widgets.append(home)

        self.assertIs(home.asr_review_interface.audition_controller, home.audition_controller)
        self.assertIs(home.subtitle_optimization_interface.audition_controller, home.audition_controller)
        self.assertIs(home.subtitle_review_interface.audition_controller, home.audition_controller)

        # Starts on TaskCreationInterface -> ASR Review & Subtitle Review tabs sleep while host is visible
        self.assertFalse(home.asr_review_interface._tab_active)
        self.assertFalse(home.subtitle_review_interface._tab_active)
        self.assertTrue(home.subtitle_review_interface._is_tab_sleeping())

        with patch.object(home.subtitle_review_interface, "_populate_queue_table") as pop_spy:
            home.subtitle_review_interface._refresh_queue()
            self.assertEqual(pop_spy.call_count, 0, "Hidden review tab must defer queue table rebuilds")
            self.assertTrue(home.subtitle_review_interface._queue_refresh_pending)

        # Switching to Subtitle Review wakes the tab and refreshes once
        home.stackedWidget.setCurrentWidget(home.subtitle_review_interface)
        self.assertTrue(home.subtitle_review_interface._tab_active)
        self.assertFalse(home.subtitle_review_interface._queue_refresh_pending)

    # ------------------------------------------------------------------ 5. Deferred DB init

    def test_worker_threads_defer_database_init_off_main_thread(self):
        sub_task = SubtitleTask(
            subtitle_path=str(self.root / "a.srt"),
            output_path=str(self.root / "b.srt"),
            subtitle_config=SubtitleConfig(),
        )
        tr_task = TranscribeTask(
            file_path=str(self.root / "v.mp4"),
            output_path=str(self.root / "a.srt"),
            transcribe_config=TranscribeConfig(),
        )
        with patch("app.thread.subtitle_thread.DatabaseManager") as sub_db, patch(
            "app.thread.transcript_thread.DatabaseManager"
        ) as tr_db:
            st = SubtitleThread(sub_task)
            tt = TranscriptThread(tr_task)
            self.assertEqual(sub_db.call_count, 0, "SubtitleThread.__init__ must not open SQLite on GUI thread")
            self.assertEqual(tr_db.call_count, 0, "TranscriptThread.__init__ must not open SQLite on GUI thread")
            # Accessing property lazily creates DB on demand (e.g. worker thread for public service)
            _ = st.service_manager
            _ = tt.service_manager
            self.assertEqual(sub_db.call_count, 1)
            self.assertEqual(tr_db.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
