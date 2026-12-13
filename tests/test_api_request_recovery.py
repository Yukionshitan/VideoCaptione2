"""Offline checks for physical requests, shared cooldown and editor batch retries."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import httpx
from openai import BadRequestError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as _qt_app  # noqa: F401
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import SubtitleConfig, TranslatorServiceEnum
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.rate_limit import BatchTransportError, RateLimitRegistry, normalize_llm_credentials
from app.core.subtitle_processor.split import SubtitleSplitter
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_alignment import RiskFlag, RowIssue, make_translation_row
from app.core.utils.performance import measure_stage
from app.core.utils.test_opanai import test_openai as check_openai
from app.view.subtitle_interface import RetranslateRowsThread


class Unavailable(Exception):
    status_code = 503
    response = SimpleNamespace(headers={"Retry-After": "6"})


@contextmanager
def virtual_clock(*events):
    clock = SimpleNamespace(now=100.0)

    def wait(seconds):
        clock.now += seconds
        return False

    with ExitStack() as stack:
        stack.enter_context(patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock.now))
        for event in events:
            stack.enter_context(patch.object(event, "wait", side_effect=wait))
        yield clock


def response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")])


def reply_to(payload):
    return response(json.dumps({
        "items": [dict(id=row["id"], corrected_text=None, translation="收到。") for row in payload["targets"]],
    }, ensure_ascii=False))


class APIRequestRecoveryTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()
        self.addCleanup(RateLimitRegistry.reset)

    def translator(self, **options):
        config = dict(
            thread_num=1, batch_num=2, target_language="简体中文", use_cache=False,
            base_url="https://llm.example.test/v1", api_key="test-key",
        )
        config.update(options)
        with patch("app.core.subtitle_processor.translate.OpenAI"), patch("app.core.subtitle_processor.translate.CacheManager"):
            translator = OpenAITranslator(**config)
        self.addCleanup(translator.stop)
        return translator

    def test_ceiling_changes_keep_pressure_state_and_releases_are_paced(self):
        registry = RateLimitRegistry.get_bucket
        bucket = registry("https://llm.example.test/v1", "key", max_concurrency=5)
        stop_event = threading.Event()
        with virtual_clock(stop_event) as clock:
            self.assertEqual(bucket.on_rate_limit(6), 2)
            registry("https://llm.example.test/v1/", "key", max_concurrency=1)
            self.assertEqual((bucket.max_concurrency, bucket.effective_limit), (1, 1))
            registry("https://llm.example.test/v1", "key", max_concurrency=4)
            self.assertEqual((bucket.max_concurrency, bucket.effective_limit), (4, 1))
            with bucket.acquire(stop_event):
                first = clock.now
            with bucket.acquire(stop_event):
                self.assertGreaterEqual(clock.now - first, 4.09)
            self.assertGreaterEqual(first, 106.0)

    def test_503_replays_only_unfinished_batches_after_retry_after(self):
        translator = self.translator(skip_failed=True)
        translator.max_transient_retries = 0
        calls = Counter()
        times = []

        def send(_prompt, content, **_kwargs):
            payload = json.loads(content)
            first_target = payload["targets"][0]["id"]
            calls[first_target] += 1
            times.append(clock.now)
            if first_target == "seg_0003" and calls[first_target] == 1:
                raise Unavailable("busy")
            return reply_to(payload)

        src = ASRData([ASRDataSeg("はい", i * 500, i * 500 + 450) for i in range(6)])
        with virtual_clock(translator._stop_event) as clock, patch.object(translator, "_call_api", side_effect=send):
            out = translator.translate_subtitle(src)
        self.assertEqual(calls, {"seg_0001": 1, "seg_0003": 2, "seg_0005": 1})
        self.assertGreaterEqual(times[2] - times[1], 6)
        self.assertEqual([seg.translated_text for seg in out], ["收到。"] * 6)
        self.assertEqual(translator.metrics.replayed_batches, 2)
        self.assertFalse(translator.skipped_rows)

    def test_sustained_overload_opens_the_gate_until_one_replay_pass(self):
        translator = self.translator(skip_failed=True)
        translator.max_transient_retries = 0
        src = ASRData([ASRDataSeg("はい", i * 500, i * 500 + 450) for i in range(10)])
        with virtual_clock(translator._stop_event), patch.object(
            translator, "_call_api", side_effect=Unavailable("busy"),
        ) as send:
            translator.translate_subtitle(src)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(translator.metrics.single_requests, 0)
        self.assertEqual({row.row_key for row in translator.skipped_rows}, {str(n) for n in range(1, 11)})

    def test_probe_retries_one_batch_then_continues_with_original_context(self):
        translator = self.translator(skip_failed=True)
        translator.max_transient_retries = 1
        calls = []

        def send(_prompt, content, **kwargs):
            payload = json.loads(content)
            calls.append((clock.now, payload))
            if 2 <= len(calls) <= 4:
                raise Unavailable("busy")
            return reply_to(payload)

        src = ASRData([ASRDataSeg("はい", i * 500, i * 500 + 450) for i in range(6)])
        with virtual_clock(translator._stop_event) as clock, patch.object(translator, "_call_api", side_effect=send):
            out = translator.translate_subtitle(src)
        self.assertEqual([p["targets"][0]["id"] for _, p in calls], [
            "seg_0001", "seg_0003", "seg_0003", "seg_0003", "seg_0003", "seg_0005",
        ])
        self.assertEqual(calls[1][1], calls[4][1])
        self.assertGreaterEqual(calls[4][0] - calls[3][0], 6)
        self.assertEqual(translator.metrics.recovery_probes, 2)
        self.assertTrue(all(seg.translated_text == "收到。" for seg in out))

    def test_cooldown_budget_does_not_release_unsent_batches_or_ignore_retry_after(self):
        translator = self.translator(skip_failed=True)
        translator.max_rate_limit_retries = 2
        translator._request_runner.max_retry_after = 10
        error = Unavailable("busy")
        error.status_code = 429
        src = ASRData([ASRDataSeg("はい", i * 500, i * 500 + 450) for i in range(6)])
        with virtual_clock(translator._stop_event), patch.object(translator, "_call_api", side_effect=error) as send:
            out = translator.translate_subtitle(src)
        self.assertEqual(send.call_count, 4)  # Initial, two retries and a single six-second probe.
        self.assertEqual(translator.metrics.recovery_probes, 1)
        self.assertEqual(len(translator.skipped_rows), 6)
        self.assertTrue(all(not seg.translated_text and "429" in seg.translation_note for seg in out))

    def test_cancel_during_recovery_wait(self):
        translator = self.translator(skip_failed=True)
        translator.max_transient_retries = 0
        def cancel(_seconds):
            translator._stop_event.set()
            return True
        src = ASRData([ASRDataSeg("はい", 0, 500)])
        with patch.object(translator._stop_event, "wait", side_effect=cancel), patch.object(
            translator, "_call_api", side_effect=Unavailable("busy"),
        ) as send, self.assertRaisesRegex(RuntimeError, "取消"):
            translator.translate_subtitle(src)
        self.assertEqual(send.call_count, 1)

    def test_overload_retains_validated_cache_hit_and_distinguishes_intentional_skip(self):
        translator = self.translator(skip_failed=True, use_cache=True, batch_num=3, skip_keys=["3"])
        translator.max_transient_retries = 0
        translator.cache_manager._use_segment_cache = True
        translator.cache_manager.get_segment_translation.side_effect = [
            {"translated_text": "已核实。", "corrected_text": "確認した。"}, None, None,
        ]
        updates = []
        translator.row_result_callback = updates.append
        src = ASRData([ASRDataSeg("確認する。", i * 500, i * 500 + 450) for i in range(3)])
        with virtual_clock(translator._stop_event), patch.object(
            translator, "_call_api", side_effect=Unavailable("busy"),
        ) as send:
            out = translator.translate_subtitle(src)
        self.assertEqual(send.call_count, 2)
        for call in send.call_args_list:
            payload = json.loads(call.args[1])
            self.assertEqual([r["id"] for r in payload["targets"]], ["seg_0002"])
            self.assertEqual(payload["before"][-1]["src"], "確認する。")
        self.assertEqual([s.translated_text for s in out], ["已核实。", "", ""])
        self.assertEqual(out.segments[0].corrected_text, "確認した。")
        self.assertIn("503", out.segments[1].translation_note)
        self.assertTrue(out.segments[2].translation_note.startswith("已跳过翻译"))
        self.assertEqual(updates[0]["1"].translation, "已核实。")
        self.assertEqual({item.row_key for item in translator.skipped_rows}, {"2", "3"})

    def test_targeted_review_overload_replays_only_unresolved_rows_with_neighbors(self):
        translator = self.translator(skip_failed=True, enable_l3_review=True)
        translator.max_transient_retries = 0
        requests = []
        def send(_prompt, content, **kwargs):
            payload = json.loads(content)
            requests.append(payload)
            if "risks" in payload:
                raise Unavailable("busy")
            return reply_to(payload)

        src = ASRData([ASRDataSeg("そうです。", 0, 900), ASRDataSeg("はい。", 900, 1800)])
        risks = {1: [RiskFlag("glossary_mismatch", "L2", "核对术语")]}
        with virtual_clock(translator._stop_event), patch.object(translator, "_call_api", side_effect=send), patch(
            "app.core.subtitle_processor.translate.assess_content_risks", side_effect=[risks, {}],
        ):
            out = translator.translate_subtitle(src)
        self.assertEqual([[r["id"] for r in req["targets"]] for req in requests],
                         [["seg_0001", "seg_0002"], ["seg_0002"], ["seg_0002"]])
        self.assertEqual(requests[-1]["before"][-1]["src"], "そうです。")
        self.assertEqual([s.translated_text for s in out], ["收到。", "收到。"])
        self.assertFalse(translator.skipped_rows)

    def test_split_batch_preserves_completed_half_on_transport_failure(self):
        translator = self.translator(skip_failed=True)
        translator.max_transient_retries = 0
        calls = []
        def send(_prompt, content, **kwargs):
            payload = json.loads(content)
            targets = [item["id"] for item in payload["targets"]]
            calls.append(targets)
            if len(targets) > 1:
                truncated = response("{")
                truncated.choices[0].finish_reason = "length"
                return truncated
            if targets == ["seg_0002"]:
                raise Unavailable("busy")
            return reply_to(payload)

        src = ASRData([ASRDataSeg("そうです。", 0, 900), ASRDataSeg("はい。", 900, 1800)])
        with virtual_clock(translator._stop_event), patch.object(translator, "_call_api", side_effect=send):
            out = translator.translate_subtitle(src)
        self.assertEqual(calls, [["seg_0001", "seg_0002"], ["seg_0001"], ["seg_0002"], ["seg_0002"]])
        self.assertEqual([s.translated_text for s in out], ["收到。", ""])
        self.assertEqual([item.row_key for item in translator.skipped_rows], ["2"])

    def test_single_repair_transport_error_stops_other_single_requests(self):
        translator = self.translator(skip_failed=True)
        with (
            patch.object(translator, "_call_api", return_value=response('{"items": []}')),
            patch.object(translator, "_patch_draft"),
            patch.object(translator, "_translate_single", side_effect=BatchTransportError("busy", status_code=503)) as send,
        ):
            with self.assertRaises(BatchTransportError):
                translator._translate_chunk({"1": "おはよう", "2": "また明日"})
        self.assertEqual(send.call_count, 1)

    def test_second_alignment_pass_stops_on_first_transport_error(self):
        translator = self.translator(skip_failed=True)
        rows = {"1": make_translation_row("おはよう", None, "早安。"), "2": make_translation_row("また明日", None, "明天见。")}
        issue = RowIssue("translation", "requires retry")
        occupied = {"items": [{"id": "1", "corrected_text": None, "translation": "早安。"}]}
        with (
            patch.object(translator, "_call_api", return_value=response(json.dumps(occupied))),
            patch.object(translator, "_patch_draft"),
            patch.object(translator, "_check_rows", return_value=(rows, {"1": issue})),
            patch("app.core.subtitle_processor.translate.alignment_issues", return_value={0: issue, 1: issue}),
            patch.object(translator, "_translate_single", side_effect=["早安。", BatchTransportError("busy", status_code=503)]) as send,
        ):
            with self.assertRaises(BatchTransportError):
                translator._translate_chunk({"1": "おはよう", "2": "また明日"})
        self.assertEqual(send.call_count, 2)

    def test_cancel_during_shared_cooldown_prevents_retry(self):
        translator = self.translator()

        def cancel(_seconds):
            translator.stop()
            return True

        with patch.object(translator._stop_event, "wait", side_effect=cancel), patch.object(
            translator, "_call_api", side_effect=Unavailable("busy"),
        ) as send:
            with self.assertRaisesRegex(RuntimeError, "取消"):
                translator._translate_chunk({"1": "はい"})
        self.assertEqual(send.call_count, 1)

    def test_concurrent_format_probe_is_sent_once_and_every_attempt_is_counted(self):
        translator = self.translator(thread_num=4)
        seen = []
        request = httpx.Request("POST", "https://llm.example.test/v1/chat/completions")
        error = BadRequestError("response_schema is unsupported", response=httpx.Response(400, request=request), body=None)

        def send(**kwargs):
            fmt = kwargs["response_format"]["type"]
            seen.append(fmt)
            self.assertGreater(translator._rate_limiter.in_flight, 0)
            if fmt == "json_schema":
                raise error
            return response('{"items": []}')

        translator.client.chat.completions.create.side_effect = send
        start = threading.Barrier(4)

        def send_batch(index):
            start.wait(timeout=5)
            return translator._invoke_api("JSON", str(index), target_ids=[str(index)])

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(len(list(pool.map(send_batch, range(4)))), 4)
        self.assertEqual(seen, ["json_schema", "json_object", "json_object", "json_object", "json_object"])
        self.assertEqual(translator.metrics.total_requests, 5)
        self.assertEqual(translator.metrics.format_downgrades, 1)

    def test_editor_packs_260_selected_rows_into_26_requests_with_readonly_neighbors(self):
        rows = {
            str(i + 1): dict(start_time=i * 500, end_time=i * 500 + 450, original_subtitle="はい")
            for i in range(270)
        }
        selected = [i for i in range(270) if i % 27 != 0]
        cfg = SubtitleConfig(
            translator_service=TranslatorServiceEnum.OPENAI, base_url=" http://localhost:62723/v1 ",
            api_key=" ", llm_model=" mock-model ", thread_num=4, batch_size=10, target_language="简体中文",
        )
        worker = RetranslateRowsThread(selected, rows, cfg)
        updates, errors, finished, payloads = [], [], [], []
        worker.row_updated.connect(lambda key, text: updates.append((key, text)))
        worker.error.connect(errors.append)
        worker.finished.connect(finished.append)

        def send(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            payloads.append(payload)
            return reply_to(payload)

        with patch("app.core.subtitle_processor.translate.OpenAI") as sdk, patch("app.core.subtitle_processor.translate.CacheManager"):
            sdk.return_value.chat.completions.create.side_effect = send
            worker.run()
            _qt_app.processEvents()
            sdk.assert_called_once_with(base_url="http://localhost:62723/v1", api_key="local", max_retries=0)
            sdk.return_value.close.assert_called_once()
        self.assertEqual(errors, [])
        self.assertEqual(finished, [260])
        self.assertEqual(len(payloads), 26)
        self.assertEqual(len(updates), 260)
        self.assertEqual({key for key, _ in updates}, {str(i + 1) for i in selected})
        self.assertTrue(any(any("id" not in row for row in payload.get("window", ())) for payload in payloads))

    def test_split_and_optimize_share_503_cooldown_and_close_their_clients(self):
        endpoint = dict(base_url="https://llm.example.test/v1", api_key="test-key")
        with (
            patch("app.core.subtitle_processor.split.OpenAI") as split_sdk,
            patch("app.core.subtitle_processor.optimize.OpenAI") as optimize_sdk,
            patch("app.core.subtitle_processor.split.CacheManager"),
            patch("app.core.subtitle_processor.optimize.CacheManager"),
        ):
            splitter = SubtitleSplitter(thread_num=4, use_cache=False, **endpoint)
            optimizer = SubtitleOptimizer(thread_num=4, use_cache=False, **endpoint)
            self.addCleanup(splitter.stop)
            self.addCleanup(optimizer.stop)
            split_sdk.assert_called_once_with(**endpoint, max_retries=0)
            optimize_sdk.assert_called_once_with(**endpoint, max_retries=0)
        optimize_sdk.return_value.chat.completions.create.side_effect = [Unavailable("busy"), response('{"1":"Hello"}')]
        split_sdk.return_value.chat.completions.create.return_value = response("Hello")
        with virtual_clock(splitter._stop_event, optimizer._stop_event) as clock:
            optimizer._request_completion([{"role": "user", "content": "Hello"}])
            self.assertGreaterEqual(clock.now, 106.0)
            splitter._process_by_llm([ASRDataSeg("Hello", 0, 1000)])
            self.assertGreaterEqual(clock.now, 108.0)
        self.assertIs(splitter._request_runner.bucket, optimizer._request_runner.bucket)
        splitter.stop()
        optimizer.stop()
        split_sdk.return_value.close.assert_called_once()
        optimize_sdk.return_value.close.assert_called_once()

    def test_local_credentials_connection_probe_and_partial_stage_log(self):
        self.assertEqual(normalize_llm_credentials(" http://[::1]:1234/v1 ", ""), ("http://[::1]:1234/v1", "local"))
        with self.assertRaisesRegex(ValueError, "API Key"):
            normalize_llm_credentials("https://llm.example.test/v1", "  ")
        manager = MagicMock()
        client = manager.__enter__.return_value
        client.chat.completions.create.return_value = response("OK")
        with patch("app.core.utils.test_opanai.openai.OpenAI", return_value=manager) as sdk:
            self.assertEqual(check_openai("http://localhost:1234/v1", "", " mock-model "), (True, "OK"))
            self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)
            self.assertNotIn("max_tokens", client.chat.completions.create.call_args.kwargs)
            manager.__exit__.assert_called_once()
        logger = Mock()
        with measure_stage(logger, "translation") as details:
            details["skipped_rows"] = 2
        payload = json.loads(logger.info.call_args.args[1])
        self.assertEqual((payload["outcome"], payload["success"], payload["skipped_rows"]), ("partial", False, 2))
