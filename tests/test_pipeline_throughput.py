"""Offline regression checks for worker reuse, bounded scheduling and partial refresh."""
from array import array
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from app.core.bk_asr import gpu_runtime
from app.core.bk_asr.audio_clips import write_pcm16
from app.core.bk_asr.qwen_session import QwenGpuSession
from app.core.subtitle_processor.agent_review import packer
from app.core.subtitle_processor.agent_review.models import AgentPackItem
from app.core.subtitle_processor.rate_limit import BatchTransportError, RateLimitRegistry
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.utils.cancellation import CancellationToken, TaskCancelled, cancellation_scope
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface


class SessionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.worker = root / "worker.py"
        self.model = root / "model"
        self.model.mkdir()
        self.worker.write_text("""
import json, os, sys, time
from pathlib import Path
for line in sys.stdin.buffer:
    manifest, output, marker = map(Path, json.loads(line))
    value = manifest.read_text()
    if value == 'stall':
        time.sleep(15)
    if value == 'crash':
        print('worker error', file=sys.stderr, flush=True)
        sys.exit(4)
    print('batch diagnostic', file=sys.stderr, flush=True)
    output.write_text(str(os.getpid()) + ':' + value)
    marker.touch()
""", encoding="utf-8")
        self.manifest = root / "请求.json"
        self.output = root / "result"
        self.session = QwenGpuSession()
        self.addCleanup(self.session.close)

    def send(self, value, timeout=5, heartbeat=None):
        self.manifest.write_text(value)
        self.assertTrue(self.session.run(
            [sys.executable, "-B", str(self.worker), str(self.model)], self.manifest, self.output,
            env=gpu_runtime.worker_env(), timeout=timeout, heartbeat=heartbeat))
        return self.output.read_text().split(":")

    def test_reuse_rebind_and_exclusive_gpu_handoff(self):
        with patch.object(gpu_runtime, "gpu_session", self.session):
            token = CancellationToken()
            with cancellation_scope(token), gpu_runtime.gpu_worker_slot(keep_qwen=True):
                first, _ = self.send("first")
            token.cancel()
            with gpu_runtime.gpu_worker_slot(keep_qwen=True):
                self.assertEqual(self.send("next"), [first, "next"])
                prior = self.session._process
                (self.model / "config.json").write_text("{}")
                self.assertEqual(self.send("updated")[1], "updated")
                self.assertIsNotNone(prior.poll())
            proc = self.session._process
            with gpu_runtime.gpu_worker_slot(False):
                self.assertIsNone(proc.poll())
            with gpu_runtime.gpu_worker_slot():
                self.assertIsNotNone(proc.poll())

    def test_timeout_cancel_crash_then_recover(self):
        self.send("warm")
        with self.assertRaises(subprocess.TimeoutExpired):
            self.send("stall", timeout=.15)
        self.assertIsNone(self.session._process)
        token = CancellationToken()
        with self.assertRaises(TaskCancelled), cancellation_scope(token):
            self.send("stall", heartbeat=lambda _: token.cancel())
        self.assertIsNone(self.session._process)
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.send("crash")
        self.assertIn(b"worker error", error.exception.stderr)
        self.assertNotIn(b"batch diagnostic", error.exception.stderr)
        self.assertEqual(self.send("retry")[1], "retry")

    def test_broken_pipe_on_reuse_restarts_once(self):
        first, _ = self.send("warm")
        self.assertEqual(self.session._stderr_tail(), b"")
        self.output.unlink()
        old = self.session._process
        with patch.object(old.stdin, "write", side_effect=BrokenPipeError), patch.object(
                self.session, "_start", wraps=self.session._start) as start:
            second, value = self.send("after")
            start.assert_called_once()
        self.assertNotEqual(first, second)
        self.assertEqual(value, "after")
        self.assertIsNotNone(old.poll())

    def test_cleanup_detaches_even_if_wait_times_out(self):
        proc, log = Mock(), Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("worker", 5)
        self.session._process, self.session._log = proc, log
        with patch("app.core.bk_asr.qwen_session.kill_process"), self.assertRaises(subprocess.TimeoutExpired):
            self.session.close()
        proc.stdin.close.assert_called_once()
        log.close.assert_called_once()
        self.assertIsNone(self.session._process)
        self.assertIsNone(self.session._log)

    def test_idle_reclamation(self):
        self.session.idle_seconds = .25
        self.send("short")
        proc = self.session._process
        if proc is not None:
            proc.wait(timeout=4)
        self.assertEqual(self.send("restarted")[1], "restarted")


class AudioBatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "混音.wav"
        write_pcm16(self.source, array("h", [0, 1051, 0, -1051]) * 33075, sample_rate=22050)

    def extract(self, name, boost, single=False):
        target = self.root / name
        (target / "clips").mkdir(parents=True)
        items = [AgentPackItem(str(i), "semantic", "translation", "high", "疑点", "复听",
                               i * 480, i * 480 + 620) for i in range(8)]
        extract = packer._extract_row_clip
        count = packer._slice_agent_items(list(enumerate(items, 1)), target, self.source, boost,
                                         (lambda *a, **kw: extract(*a, **kw)) if single else extract)
        self.assertEqual(count, len(items))
        return [(it.to_manifest_dict(), (target / it.audio_clip).read_bytes()) for it in items]

    def test_independent_seek_gain_and_metrics_match_single_extraction(self):
        for boost in (False, True):
            reference = self.extract(f"single{boost}", boost, True)
            with patch.object(packer, "extract_pcm16_batch", wraps=packer.extract_pcm16_batch) as batch:
                self.assertEqual(self.extract(f"batch{boost}", boost), reference)
                self.assertEqual(batch.call_count, 2)

    def test_batch_failure_does_not_lose_clips(self):
        reference = self.extract("single", False, True)
        with patch.object(packer, "extract_pcm16_batch", side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            self.assertEqual(self.extract("retry", False), reference)


class TranslationWindowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(RateLimitRegistry, "_buckets", {}))
        with patch("app.core.subtitle_processor.translate.OpenAI"), patch(
                "app.core.subtitle_processor.translate.CacheManager"):
            self.tr = OpenAITranslator(thread_num=4, skip_failed=True, use_cache=False,
                                       base_url="https://example.invalid", api_key="offline")
        self.addCleanup(self.tr.stop)
        self.requests = [({str(k): "原文"}, {"_validated": {}}) for k in range(8)]

    def test_dispatch_shrinks_and_recovers_with_endpoint_limit(self):
        bucket = self.tr._rate_limiter
        bucket.on_rate_limit(1)
        self.assertEqual(bucket.dispatch_limit(), 2)
        with patch.object(self.tr, "_safe_translate_chunk", return_value={}), patch.object(
                self.tr.executor, "submit", wraps=self.tr.executor.submit) as submit:
            pending = self.tr._dispatch_batches(self.requests, set(), True)
            self.addCleanup(pending.close)
            next(pending)
            self.assertEqual(submit.call_count, 2)
            with bucket._cond:
                bucket.effective_limit = 4
            completed = list(pending)
            self.assertEqual(len(completed), 7)
            self.assertEqual(submit.call_count, 8)

    def test_unsent_work_keeps_context_and_cache_recovery(self):
        bucket = self.tr._rate_limiter
        bucket.update_ceiling(1)
        calls = []
        def run(chunk, **options):
            calls.append(next(iter(chunk)))
            if "0" in chunk:
                self.tr._request_runner._overload_status = 503
                raise BatchTransportError("busy", status_code=503)
            return {k: "缓存" for k in chunk}

        with patch.object(self.tr, "_safe_translate_chunk", side_effect=run):
            deferred = self.tr._collect_batches(self.requests, {}, [], defer_overload=True)
            self.assertEqual(calls, ["0"])
            self.assertEqual(deferred, self.requests)
            self.assertIs(deferred[-1][1], self.requests[-1][1])
            self.tr.use_cache = True
            self.tr._request_runner.start_pass()
            delivered = {}
            deferred = self.tr._collect_batches(self.requests, delivered, [], defer_overload=True)
            self.assertEqual(len(delivered), 7)
            self.assertEqual(deferred, self.requests[:1])


class PartialRefreshTests(unittest.TestCase):
    def tearDown(self):
        self.page.close()
        self.page.deleteLater()
        application.processEvents()

    @staticmethod
    def rows():
        return {str(i + 1): dict(segment_id=f"s{i}", original_subtitle=f"おはよう{i}",
                                 translated_subtitle="早上好", start_time=i*2000, end_time=i*2000+1000,
                                 translation_note="检查一下") for i in range(50)}

    def test_filter_updates_only_changed_rows_and_resets_for_new_data(self):
        self.page = ui = SubtitleInterface()
        rows = self.rows()
        rows["4"].pop("translation_note")
        ui.model.update_all(rows)
        ui._set_review_filter("flagged")
        self.assertTrue(ui.subtitle_table.isRowHidden(3))
        with patch.object(ui.subtitle_table, "setRowHidden", wraps=ui.subtitle_table.setRowHidden) as hide:
            ui._refresh_review_ui()
            hide.assert_not_called()
            ui.model.clear_review_notes([4])
            hide.assert_called_once_with(4, True)
        ui.model.update_all(self.rows())
        self.assertFalse(ui.subtitle_table.isRowHidden(3))
        self.assertFalse(ui.subtitle_table.isRowHidden(4))

    def test_inspector_uses_live_data_without_replacing_unchanged_cells(self):
        self.page = ui = SubtitleReviewInterface(review_scope="translation")
        ui.model.update_all(self.rows())
        ui._refresh_queue()
        self.assertEqual(ui.queue_table.rowCount(), 50)
        first = ui.queue_table.item(0, 3)
        with patch.object(ui.queue_table, "setItem", wraps=ui.queue_table.setItem) as install:
            ui._refresh_queue()
            install.assert_not_called()
            ui.model._data["25"]["translated_subtitle"] = "修改后的译文"
            ui._refresh_queue()
            self.assertEqual(install.call_count, 4)
            self.assertEqual(ui.queue_table.item(24, 3).text(), "修改后的译文")
            self.assertIs(first, ui.queue_table.item(0, 3))
