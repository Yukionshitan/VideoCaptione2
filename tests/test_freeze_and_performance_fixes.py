# -*- coding: utf-8 -*-
"""Regression tests for anti-freeze & performance fixes across relisten, gap review, logger, and UI."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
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
from app.core.bk_asr.row_retranscriber import RowRetranscribeResult, _build_whisper_engine
from app.core.entities import SubtitleConfig, SubtitleTask, TranscribeConfig, TranscribeTask
from app.core.subtitle_processor import agent_reviewer
from app.core.subtitle_processor.review_assistant import build_review_queue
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

    def test_whisper_clips_recovers_zero_duration_srt_from_windowed_json(self):
        wav = self.root / "clip.wav"
        wav.with_suffix(".srt").write_text("1\n00:00:01,100 --> 00:00:01,100\n落ちた単語\n", encoding="utf-8")
        wav.with_suffix(".json").write_text(json.dumps({"segments": [{
            "start": 0.3, "end": 2.5, "text": "隣の台詞 落ちた単語 次の台詞",
            "words": [
                {"start": 0.3, "end": 0.9, "word": "隣の台詞"},
                {"start": 1.1, "end": 1.45, "word": "落ちた"},
                {"start": 1.45, "end": 1.45, "word": "単"},
                {"start": 1.45, "end": 1.7, "word": "語"},
                {"start": 1.9, "end": 2.5, "word": "次の台詞"},
            ],
        }]}), encoding="utf-8")
        engine = SimpleNamespace(
            repair_model="large-v3", program_info=SimpleNamespace(help_text=""),
            _build_command=lambda audio, **kwargs: ["whisper.exe", audio],
        )
        clip = {"path": str(wav), "target_bounds": (1000, 1800)}
        with patch("app.core.bk_asr.gap_verifier.run_process"):
            _whisper_clips(engine, [clip], None)
        self.assertEqual(clip["whisper"], "落ちた単語")
        self.assertEqual(clip["bounds"], (1100, 1700))
        self.assertTrue(clip["whisper_decoded"])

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

    # ------------------------------------------------------------------ 6. Agent chunking, smart slicing & Whisper str model

    def test_agent_cli_chunked_splits_large_pack_and_preserves_partial_success(self):
        model_data = {
            str(i): {
                "start_time": i * 2000,
                "end_time": i * 2000 + 1500,
                "original_subtitle": f"テスト {i}",
                "translated_subtitle": f"测试 {i}",
                "translation_note": "请核对",
                "segment_id": f"seg-{i}",
            }
            for i in range(1, 46)
        }
        media = self.root / "ep.mp4"
        media.write_bytes(b"mp4")
        sub = self.root / "ep.srt"
        sub.write_text("1\n00:00:02,000 --> 00:00:03,500\nテスト 1\n", encoding="utf-8")

        def fake_slice(_m, _s, _e, out_wav, **_kw):
            Path(out_wav).write_bytes(b"RIFF....WAVE")
            return {"rms_db": -20.0}

        with patch("app.core.subtitle_processor.agent_reviewer._extract_row_clip", side_effect=fake_slice):
            pack = agent_reviewer.export_agent_review_pack(
                model_data,
                build_review_queue(model_data),
                subtitle_path=str(sub),
                media_path=str(media),
                cli_run=True,
            )

        self.assertEqual(pack.item_count, 45)
        seen_chunk_sizes = []
        progress_events = []

        def fake_run_cli(backend, subpack, **kwargs):
            seen_chunk_sizes.append(subpack.item_count)
            self.assertEqual(subpack.audio_clip_count, subpack.item_count)
            for item in subpack.items:
                self.assertTrue((subpack.pack_dir / item.audio_clip).is_file())
            if kwargs.get("progress"):
                kwargs["progress"](65, "running")
            return agent_reviewer.AgentDecisionBundle(
                decisions=[
                    agent_reviewer.AgentDecision(it.item_id, "keep", "high", "", "", "ok")
                    for it in subpack.items
                ],
                agent_name="antigravity",
                audio_listened=True,
                batch_id=subpack.batch_id,
            )

        with patch("app.core.subtitle_processor.agent_reviewer.run_agent_cli", side_effect=fake_run_cli):
            merged = agent_reviewer.run_agent_cli_chunked(
                "antigravity",
                pack,
                chunk_size=20,
                progress=lambda pct, msg: progress_events.append((pct, msg)),
            )

        self.assertEqual(seen_chunk_sizes, [20, 20, 5])
        self.assertEqual(len(merged.decisions), 45)
        self.assertEqual(merged.batch_id, pack.batch_id)
        self.assertTrue(merged.audio_listened)
        self.assertTrue(any("[第 1/3 批]" in msg for _, msg in progress_events))

        # Partial failure on chunk 2 preserves chunk 1 decisions instead of losing them
        call_num = {"n": 0}

        def fail_on_second(backend, subpack, **kwargs):
            call_num["n"] += 1
            if call_num["n"] == 2:
                raise RuntimeError("transient timeout")
            return agent_reviewer.AgentDecisionBundle(
                decisions=[
                    agent_reviewer.AgentDecision(it.item_id, "keep", "high", "", "", "ok")
                    for it in subpack.items
                ],
                agent_name="antigravity",
                audio_listened=True,
                batch_id=subpack.batch_id,
            )

        with patch("app.core.subtitle_processor.agent_reviewer.run_agent_cli", side_effect=fail_on_second):
            partial = agent_reviewer.run_agent_cli_chunked("antigravity", pack, chunk_size=20)
        self.assertEqual(len(partial.decisions), 20)
        self.assertIn("已保留前 1 批", partial.raw_source)

    def test_agent_worker_preflights_and_reuses_first_chunk_when_cli_fails(self):
        from app.thread.review_threads import AgentCliReviewThread

        model_data = ASRData([
            ASRDataSeg(f"台詞{i}", i * 2000, i * 2000 + 1200, "译文",
                       translation_note="请核对", segment_id=f"row-{i}")
            for i in range(5)
        ]).to_json()
        media = self.root / "clip.mp4"
        media.write_bytes(b"original media")
        pack_root = self.root / "managed-pack-cache"
        kwargs = {
            "model_data": model_data, "all_items": build_review_queue(model_data),
            "media_path": str(media), "slice_audio": True,
        }

        def cut(_media, start, end, output, *, pad_ms, **_opts):
            duration = end + pad_ms - max(0, start - pad_ms)
            with wave.open(str(output), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(duration * 32))
            return {"rms_db": -23.0, "clip_duration_ms": duration}

        with (
            patch.object(agent_reviewer, "probe_agent_cli", return_value=(False, "CLI missing")) as probe,
            patch.object(agent_reviewer, "run_agent_cli", side_effect=RuntimeError("unexpected EOF")) as run,
            patch("app.thread.review_threads.managed_cli_pack_root", return_value=pack_root),
            patch("app.core.subtitle_processor.agent_review.packer._extract_row_clip", side_effect=cut) as extract,
        ):
            def execute():
                worker = AgentCliReviewThread(backend="antigravity", custom_template="", export_kwargs=kwargs, chunk_size=2)
                errors = []
                worker.error.connect(errors.append)
                worker.run()
                return errors

            self.assertEqual(execute(), ["CLI missing"])
            self.assertFalse(pack_root.exists())
            run.assert_not_called()
            probe.return_value = True, "CLI available"
            self.assertEqual(execute(), ["unexpected EOF"])
            self.assertEqual(extract.call_count, 2)
            self.assertEqual(execute(), ["unexpected EOF"])
            self.assertEqual(extract.call_count, 2)
            media.write_bytes(b"different media source")
            execute()
            self.assertEqual(extract.call_count, 4)
            execute()
            self.assertEqual(extract.call_count, 4)
            self.assertEqual(len(list(pack_root.glob("batch-*"))), 3)
            # A modified cached clip must be sliced again. The other clip stays reusable.
            latest = max(pack_root.glob("batch-*"))
            damaged = next((latest / "clips").glob("*.wav"))
            damaged.write_bytes(damaged.read_bytes()[:-2] + b"\x01\x00")
            execute()
            self.assertEqual(extract.call_count, 5)

    def test_agent_pack_skips_redundant_audio_slice_for_untranslated_and_failed_rows(self):
        model_data = {
            "1": {
                "start_time": 1000,
                "end_time": 2000,
                "original_subtitle": "原文一",
                "translated_subtitle": "",
                "segment_id": "seg-empty",
            },
            "2": {
                "start_time": 3000,
                "end_time": 4000,
                "original_subtitle": "原文二",
                "translated_subtitle": "译文二",
                "segment_id": "seg-fail",
            },
            "3": {
                "start_time": 5000,
                "end_time": 6000,
                "original_subtitle": "原文三",
                "translated_subtitle": "译文三",
                "translation_note": "请核对原声",
                "segment_id": "seg-note",
            },
        }
        media = self.root / "clip.mp4"
        media.write_bytes(b"mp4")
        sub = self.root / "clip.srt"
        sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n原文一\n", encoding="utf-8")
        queue = build_review_queue(
            model_data,
            row_errors={"2": {"stage": "translate", "reason": "HTTP 503"}},
        )
        sliced_spans = []

        def fake_slice(_m, s, e, out_wav, **_kw):
            sliced_spans.append((s, e))
            Path(out_wav).write_bytes(b"RIFF....WAVE")
            return {"rms_db": -19.0}

        with patch("app.core.subtitle_processor.agent_reviewer._extract_row_clip", side_effect=fake_slice):
            pack = agent_reviewer.export_agent_review_pack(
                model_data,
                queue,
                subtitle_path=str(sub),
                media_path=str(media),
                slice_audio=True,
            )

        self.assertEqual(pack.item_count, 3)
        self.assertEqual(pack.audio_clip_count, 1)
        self.assertEqual(sliced_spans, [(5000, 6000)])

    def test_agent_cli_emits_heartbeat_and_formats_timeout_clearly(self):
        pdir = self.root / "pack_hb"
        pdir.mkdir()
        info = SimpleNamespace(
            pack_dir=pdir,
            manifest_path=pdir / "manifest.json",
            prompt_path=pdir / "PROMPT.md",
            decisions_path=pdir / "decisions.json",
            item_count=5,
            audio_clip_count=0,
            batch_id="hb-batch",
        )
        hb_msgs = []

        def fake_timeout(argv, **kwargs):
            self.assertIsNotNone(kwargs.get("heartbeat"))
            kwargs["heartbeat"](12.0)
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 120))

        with patch(
            "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
            return_value="/usr/bin/agy",
        ), patch("app.core.subtitle_processor.agent_reviewer.run_process", side_effect=fake_timeout):
            with self.assertRaisesRegex(RuntimeError, "执行超时（超过 120 秒，本批共 5 条）"):
                agent_reviewer.run_agent_cli(
                    "antigravity",
                    info,
                    timeout=120,
                    progress=lambda pct, msg: hb_msgs.append((pct, msg)),
                )

        self.assertTrue(any("已耗时 12 秒" in msg for _, msg in hb_msgs))

    def test_row_retranscriber_build_whisper_engine_accepts_plain_str_model(self):
        cfg_obj = TranscribeConfig(
            faster_whisper_program="fw.exe",
            faster_whisper_model="large-v3",
            faster_whisper_device="cuda",
            transcribe_language="ja",
        )
        with patch("app.core.bk_asr.row_retranscriber.FasterWhisperASR") as mock_asr:
            mock_asr.return_value = SimpleNamespace(repair_model="large-v3", model_path="large-v3")
            engine = _build_whisper_engine("clip.wav", cfg_obj)
        self.assertIsNotNone(engine)
        self.assertEqual(mock_asr.call_args.kwargs["whisper_model"], "large-v3")

    def test_row_relisten_uses_the_extracted_wav_for_a_video_in_both_paths(self):
        from app.core.bk_asr import row_retranscriber as rr

        video = self.root / "clip.mp4"
        video.write_bytes(b"video")
        rows = [(0, "1", 1000, 2000, "台詞")]

        def extract(_media, _start, _end, target, **_options):
            target.write_bytes(b"RIFF")
            return {}

        def build(clip, _config):
            self.assertTrue(Path(clip).is_file())
            self.assertEqual(Path(clip).suffix, ".wav")
            return SimpleNamespace(repair_model="large-v3", model_dir=self.root)

        def decode(_engine, clips, _progress):
            for clip in clips:
                clip["whisper"] = "新しい台詞"

        with (
            patch.object(rr, "_extract_row_clip", side_effect=extract),
            patch.object(rr, "_build_whisper_engine", side_effect=build) as engine,
            patch.object(rr, "resolve_qwen_model_dir", return_value=None),
            patch.object(rr, "_whisper_clips", side_effect=decode) as whisper,
        ):
            rr.retranscribe_subtitle_rows(str(video), rows, qwen_only=False)
            rr.multipass_retranscribe_rows(str(video), rows, qwen_only=False)
        self.assertEqual(engine.call_count, 2)
        self.assertEqual(whisper.call_count, 2)

    def test_row_relisten_fails_fast_after_first_clip_when_no_local_models(self):
        from app.core.bk_asr import row_retranscriber as rr

        video = self.root / "clip.mp4"
        video.write_bytes(b"video")
        rows = [
            (0, "1", 1000, 2000, "台詞一"),
            (1, "2", 3000, 4000, "台詞二"),
            (2, "3", 5000, 6000, "台詞三"),
        ]
        extracted = []

        def extract(_media, s, e, target, **_options):
            extracted.append((s, e))
            target.write_bytes(b"RIFF")
            return {}

        with (
            patch.object(rr, "_extract_row_clip", side_effect=extract),
            patch.object(rr, "_build_whisper_engine", return_value=None),
            patch.object(rr, "resolve_qwen_model_dir", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "未检测到可用的本地重听模型"):
                rr.retranscribe_subtitle_rows(str(video), rows, qwen_only=False)
            self.assertEqual(len(extracted), 1)
            extracted.clear()
            with self.assertRaisesRegex(RuntimeError, "未检测到可用的本地重听模型"):
                rr.multipass_retranscribe_rows(str(video), rows, qwen_only=False)
            self.assertEqual(len(extracted), 1)

    def test_probe_agent_cli_runs_version_once_and_failure_hint_keeps_path_and_detail(self):
        fake_agy = self.root / "agy.exe"
        fake_agy.write_bytes(b"MZ")
        calls = []

        def fake_run(argv, **kwargs):
            calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="agy 2.1.0\n", stderr="")

        with (
            patch("shutil.which", return_value=None),
            patch("app.core.subtitle_processor.agent_reviewer._candidate_cli_paths", return_value=[fake_agy]),
            patch("app.core.subtitle_processor.agent_reviewer.run_process", side_effect=fake_run),
        ):
            ok, detail = agent_reviewer.probe_agent_cli("antigravity")

        self.assertTrue(ok)
        self.assertIn("2.1.0", detail)
        self.assertEqual(len(calls), 1)

        pdir = self.root / "pack_hint"
        pdir.mkdir()
        info = SimpleNamespace(
            pack_dir=pdir,
            manifest_path=pdir / "manifest.json",
            prompt_path=pdir / "PROMPT.md",
            decisions_path=pdir / "decisions.json",
            item_count=2,
            audio_clip_count=1,
            batch_id="b-hint",
        )
        with (
            patch("app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable", return_value="/usr/bin/agy"),
            patch(
                "app.core.subtitle_processor.agent_reviewer.run_process",
                return_value=subprocess.CompletedProcess(["agy"], 0, stdout="", stderr="headless mode cannot prompt for read_file"),
            ),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                agent_reviewer.run_agent_cli("antigravity", info)
        self.assertIn(str(pdir), str(ctx.exception))
        self.assertIn("read_file", str(ctx.exception))

        with (
            patch("app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable", return_value="/usr/bin/codex"),
            patch(
                "app.core.subtitle_processor.agent_reviewer.run_process",
                return_value=subprocess.CompletedProcess(["codex"], 1, stdout="", stderr="usage limit reached, try again at 10:11 PM"),
            ),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                agent_reviewer.run_agent_cli("codex", info)
        self.assertIn("配额", str(ctx.exception))
        self.assertIn("10:11 PM", str(ctx.exception))

    def test_finalize_managed_cli_pack_preserves_clip_caches_past_empty_failures(self):
        from app.core.subtitle_processor.agent_review.packer import (
            _recent_cli_clips,
            finalize_managed_cli_pack,
        )

        root = self.root / "managed_cache"
        root.mkdir()
        sig = [1, "media.mp4", 100, 200, 300, 1000, False]

        clip_batch = root / "batch-20261127-100000-000001-clip"
        (clip_batch / "clips").mkdir(parents=True)
        wav = clip_batch / "clips" / "001_item.wav"
        wav.write_bytes(b"RIFFWAVE")
        (clip_batch / "manifest.json").write_text(
            __import__("json").dumps({
                "audio_cache_signature": sig,
                "items": [{
                    "audio_clip": "clips/001_item.wav",
                    "audio_start_ms": 1000,
                    "audio_end_ms": 2000,
                    "audio_metrics": {"rms_db": -18.0},
                }],
            }),
            encoding="utf-8",
        )
        finalize_managed_cli_pack(root, SimpleNamespace(pack_dir=clip_batch))

        for i in range(1, 5):
            empty_batch = root / f"batch-20261127-10000{i}-000001-empty"
            (empty_batch / "clips").mkdir(parents=True)
            (empty_batch / "manifest.json").write_text("{}", encoding="utf-8")
            finalize_managed_cli_pack(root, SimpleNamespace(pack_dir=empty_batch))

        self.assertTrue(clip_batch.is_dir(), "Empty failed batches must not evict clip-bearing cache")
        active = root / "batch-20261127-100009-000001-active"
        (active / "clips").mkdir(parents=True)
        cached = _recent_cli_clips(active, sig)
        self.assertIn((1000, 2000), cached)

    def test_agent_cli_extracts_json_with_ansi_trailing_text_and_string_structured_output(self):
        payload = {
            "schema_version": agent_reviewer.AGENT_PACK_SCHEMA_VERSION,
            "batch_id": "b-ansi",
            "agent_name": "antigravity",
            "audio_listened": True,
            "decisions": [],
        }
        raw = (
            "\x1b[32m[agy] running\x1b[0m\n"
            + __import__("json").dumps({"status": "SUCCESS", "structured_output": __import__("json").dumps(payload)})
            + "\nFinished in 4.2s\n"
        )
        extracted = agent_reviewer._extract_decisions_from_text(raw)
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["batch_id"], "b-ansi")

    def test_bottom_bars_remove_shortcut_hint_and_persist_error_next_to_progress(self):
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        sub_page = SubtitleInterface()
        rev_page = SubtitleReviewInterface()
        sub_page.setAttribute(Qt.WA_DontShowOnScreen, True)
        rev_page.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.widgets.extend([sub_page, rev_page])

        self.assertEqual(sub_page.shortcut_hint_label.text(), "")
        self.assertEqual(rev_page.shortcut_hint_label.text(), "")
        self.assertTrue(rev_page.copy_error_btn.isHidden())

        rev_page._report_local_error("Agent 裁判未能完成", "Antigravity CLI 未生成有效 JSON（退出码 0）")
        self.assertIn("未生成有效 JSON", rev_page.bottom_error_label.text())
        self.assertFalse(rev_page.copy_error_btn.isHidden())

        # Audition stopping must NOT wipe out the persistent error
        rev_page._on_audition_state_changed("idle")
        self.assertIn("未生成有效 JSON", rev_page.bottom_error_label.text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
