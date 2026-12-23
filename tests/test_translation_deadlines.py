"""Offline translation deadlines, transport retries and Qt progress."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
import anyio
import httpx
from openai import APITimeoutError, AsyncOpenAI

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import SubtitleConfig, SubtitleTask
from app.core.subtitle_processor.rate_limit import BatchTransportError, RateLimitRegistry
from app.core.subtitle_processor.translate import OpenAITranslator
from app.thread.subtitle_thread import SubtitleThread


def reply(content):
    return httpx.Response(200, json={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
    })


class TranslationDeadlineTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()
        self.addCleanup(RateLimitRegistry.reset)
        self.enterContext(patch("app.core.subtitle_processor.rate_limit.compute_backoff", return_value=0))

    def translator(self, handler, **options):
        # Use the real SDK and response reader. No connections leave the process.
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("app.core.subtitle_processor.translation_client.AsyncOpenAI",
                   side_effect=lambda **kw: AsyncOpenAI(http_client=client, **kw)), \
                patch("app.core.subtitle_processor.translate.CacheManager"):
            translator = OpenAITranslator(
                thread_num=1, batch_num=2, target_language="简体中文", use_cache=False,
                base_url="https://example.test/v1", api_key="test", **options,
            )
        self.addCleanup(translator.stop)
        return translator

    def test_trickling_response_is_cancelled_before_retrying_only_its_own_batch(self):
        targets, closed, results = [], [], []

        class SlowStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for _ in range(100):
                    yield b" "
                    await anyio.sleep(.01)
                raise AssertionError("deadline did not interrupt the response")

            async def aclose(self):
                closed.append(len(targets))

        async def handler(request):
            body = json.loads(json.loads(request.content)["messages"][-1]["content"])
            ids = [t["id"] for t in body["targets"]]
            targets.append(ids)
            if len(targets) == 2:
                return httpx.Response(200, stream=SlowStream())
            return reply(json.dumps({"items": [
                dict(id=i, corrected_text=None, translation="好的。") for i in ids
            ]}))

        statuses = []
        tr = self.translator(handler, timeout=.2, update_callback=results.append)
        tr.set_retry_callback(statuses.append)
        data = ASRData([ASRDataSeg("はい", i * 500, i * 500 + 400) for i in range(4)])
        out = tr.translate_subtitle(data)
        self.assertEqual(targets, [["seg_0001", "seg_0002"], ["seg_0003", "seg_0004"],
                                   ["seg_0003", "seg_0004"]])
        self.assertEqual(closed, [2])
        self.assertEqual([set(result) for result in results], [{"1", "2"}, {"3", "4"}])
        self.assertEqual([s.translated_text for s in out], ["好的。"] * 4)
        self.assertEqual(tr.metrics.request_timeouts, 1)
        self.assertEqual(len(statuses), 1)
        self.assertIn("超时", statuses[0])
        self.assertEqual(tr._rate_limiter.in_flight, 0)

    def test_socket_timeout_exhaustion_keeps_old_translation_without_single_fallback(self):
        async def handler(request):
            raise httpx.ReadTimeout("private body", request=request)

        tr = self.translator(handler, skip_failed=True)
        self.assertEqual(tr.timeout, 30)
        out = tr.translate_subtitle(ASRData([ASRDataSeg("はい", 0, 500, "原有译文")]))
        self.assertEqual(out.segments[0].translated_text, "原有译文")
        self.assertIn("请求超时", out.segments[0].translation_note)
        self.assertNotIn("private body", out.segments[0].translation_note)
        self.assertEqual((tr.metrics.batch_requests, tr.metrics.request_timeouts), (3, 3))
        self.assertEqual((tr.metrics.single_requests, tr.metrics.transient_retries), (0, 2))
        self.assertEqual([row.row_key for row in tr.skipped_rows], ["1"])

    def test_stop_cancels_an_active_request_without_retry(self):
        entered = threading.Event()
        cancelled = threading.Event()

        async def handler(request):
            entered.set()
            try:
                await anyio.sleep_forever()
            finally:
                cancelled.set()

        tr = self.translator(handler, timeout=3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(tr._invoke_api, "prompt", "content")
            self.assertTrue(entered.wait(2))
            tr.stop()
            with self.assertRaisesRegex(RuntimeError, "取消"):
                future.result(timeout=1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(tr.metrics.total_requests, 1)
        self.assertEqual(tr.metrics.request_timeouts, 0)
        self.assertEqual(tr._rate_limiter.in_flight, 0)

    def test_overload_respects_retry_after_and_distinguishes_waiting_from_sending(self):
        sent, messages = [], []
        now = 100.0

        def wait(delay):
            nonlocal now
            now += delay
            return False

        async def handler(request):
            sent.append(now)
            if len(sent) <= 2:
                return httpx.Response(503 if len(sent) == 1 else 429, headers={"Retry-After": "8"})
            return reply("好的")

        tr = self.translator(handler)
        tr.set_retry_callback(messages.append)
        with patch("app.core.subtitle_processor.rate_limit.time") as clock, \
                patch.object(tr._stop_event, "wait", side_effect=wait):
            clock.monotonic.side_effect = lambda: now
            self.assertEqual(tr._invoke_api("prompt", "content")[0], "好的")
        self.assertEqual(sent, [100, 108, 116])
        self.assertEqual(tr.metrics.request_timeouts, 0)
        self.assertIn("503", messages[0])
        self.assertIn("8 秒后", messages[0])
        self.assertIn("正在重试", messages[1])
        self.assertIn("429", messages[2])
        self.assertIn("正在重试", messages[3])

    def test_timeout_retries_are_also_bounded_by_transient_budget(self):
        statuses = iter([408, 502, 408])

        async def handler(request):
            if next(statuses) == 408:
                raise httpx.ReadTimeout("timeout", request=request)
            return httpx.Response(502)

        tr = self.translator(handler)
        tr.max_transient_retries = 2
        with self.assertRaises(BatchTransportError):
            tr._invoke_api("prompt", "content", metric_field="l3_review_requests")
        self.assertEqual(tr.metrics.l3_review_requests, 3)
        self.assertEqual(tr.metrics.request_timeouts, 2)
        self.assertEqual(tr.metrics.transient_retries, 2)

    def test_retry_messages_do_not_change_progress_or_count_ignored_rows(self):
        worker = SubtitleThread(SubtitleTask(subtitle_path="test.srt", subtitle_config=SubtitleConfig()))
        progress = []
        worker.progress.connect(lambda pct, status: progress.append((pct, status)))
        data = ASRData([ASRDataSeg("はい", 0, 400), ASRDataSeg("ん", 400, 900, review_status="ignored"),
                        ASRDataSeg("そうです", 900, 1400)])
        worker._begin_stage(data, "正在翻译字幕")
        tr = self.translator(lambda request: reply("好的"))
        worker._set_processor(tr)
        worker.callback({"1": "好的"})
        timeout = APITimeoutError(request=httpx.Request("POST", "https://example.test"))
        with patch.object(tr, "_call_api", side_effect=timeout), self.assertRaises(BatchTransportError):
            tr._invoke_api("test", "test", metric_field="single_requests")
        application.processEvents()
        worker.callback({"3": "是的"})
        self.assertEqual([pct for pct, _ in progress], [0, 50, 50, 50, 99])
        self.assertIn("1/2", progress[2][1])
        self.assertIn("2/2", progress[3][1])
        self.assertEqual(progress[-1][1], "正在翻译字幕")
