"""Phase 1 unit tests for translation core v2.2:
- Static items JSON schema + sparse complete-sentence corrected_text
- translation_basis / basis_text / basis_text_hash mismatch detection
- Strict 1-to-1 cross-session segment_id recovery (zero frozen inheritance on ambiguity)
- Per-(endpoint, API key) isolated rate limiting + Retry-After + zero 429/5xx single-line storm
- Bounded output truncation bisection (finish_reason == "length" and truncated JSON)
- Fatal 401/403/404 immediate abort
"""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    compute_basis_text_hash,
    is_translation_basis_mismatched,
)
from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    FatalAPIError,
    RateLimitRegistry,
    parse_retry_after,
)
from app.core.subtitle_processor.segment_identity import (
    PersistedSegmentAnchor,
    apply_recovered_identities,
    recover_segment_identities,
)
from app.core.subtitle_processor.translate import ITEMS_JSON_SCHEMA, OpenAITranslator


def _resp(payload, *, finish_reason="stop", prompt_tokens=10, completion_tokens=5):
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class Phase1ProtocolAndBasisTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()

    def _translator(self, **kwargs):
        defaults = dict(
            thread_num=2,
            batch_num=10,
            target_language="简体中文",
            model="test-model",
            use_cache=False,
            base_url="https://api.provider-a.example/v1",
            api_key="key-a",
        )
        defaults.update(kwargs)
        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CacheManager"
        ):
            t = OpenAITranslator(**defaults)
        t.client = Mock()
        t.cache_manager.get_llm_result.return_value = None
        self.addCleanup(t.stop)
        return t

    def test_static_items_schema_and_sparse_null_vs_proposed_correction_basis(self):
        t = self._translator()
        t.client.chat.completions.create.return_value = _resp(
            {
                "items": [
                    {"id": "seg_0001", "corrected_text": None, "translation": "原来是这样。"},
                    {
                        "id": "seg_0002",
                        "corrected_text": "漫画を全巻買いました。",
                        "translation": "我买了整套漫画。",
                    },
                ]
            }
        )
        src = ASRData([
            ASRDataSeg("そうなんですね。", 0, 1500),
            ASRDataSeg("漫画を前回買いました。", 1600, 3500),
        ])
        out = t.translate_subtitle(src)

        # Static schema is constant regardless of target_ids
        rf = t.client.chat.completions.create.call_args.kwargs["response_format"]
        self.assertEqual(rf["type"], "json_schema")
        self.assertEqual(rf["json_schema"]["schema"], ITEMS_JSON_SCHEMA)

        # Row 1: sparse null -> basis=source, original untouched, no corrected_text
        s1, s2 = out.segments[0], out.segments[1]
        self.assertEqual(s1.text, "そうなんですね。")
        self.assertEqual(s1.corrected_text, "")
        self.assertEqual(s1.translation_basis, "source")
        self.assertEqual(s1.basis_text, "そうなんですね。")
        self.assertEqual(s1.basis_text_hash, compute_basis_text_hash("そうなんですね。"))
        self.assertFalse(is_translation_basis_mismatched(s1.text, s1.basis_text_hash))

        # Row 2: proposed full-sentence correction -> original ASR text NEVER silently overwritten
        self.assertEqual(s2.text, "漫画を前回買いました。")
        self.assertEqual(s2.corrected_text, "漫画を全巻買いました。")
        self.assertEqual(s2.translation_basis, "proposed_correction")
        self.assertEqual(s2.basis_text, "漫画を全巻買いました。")
        self.assertEqual(s2.basis_text_hash, compute_basis_text_hash("漫画を全巻買いました。"))
        # If user rejects the correction and keeps original ASR text -> mismatch immediately detected!
        self.assertTrue(is_translation_basis_mismatched(s2.text, s2.basis_text_hash))
        # If user adopts the correction -> matches basis_text_hash cleanly!
        self.assertFalse(is_translation_basis_mismatched(s2.corrected_text, s2.basis_text_hash))

        # Round-trip through JSON preserves all basis/origin/review fields
        roundtrip = ASRData.from_json(out.to_json()).segments[1]
        self.assertEqual(roundtrip.translation_basis, "proposed_correction")
        self.assertEqual(roundtrip.basis_text, "漫画を全巻買いました。")
        self.assertEqual(roundtrip.basis_text_hash, s2.basis_text_hash)
        self.assertEqual(roundtrip.edit_origin, "llm")
        self.assertEqual(roundtrip.review_status, "pending")
        self.assertEqual(t.metrics.prompt_tokens, 10)
        self.assertEqual(t.metrics.completion_tokens, 5)
        self.assertEqual(t.metrics.batch_requests, 1)

    def test_duplicate_and_out_of_scope_ids_in_items_array_are_rejected_and_patched(self):
        t = self._translator()
        # First reply duplicates seg_0001 and injects out-of-scope seg_9999
        first = _resp(
            {
                "items": [
                    {"id": "seg_0001", "corrected_text": None, "translation": "第一版"},
                    {"id": "seg_0001", "corrected_text": None, "translation": "重复覆写"},
                    {"id": "seg_0002", "corrected_text": None, "translation": "第二句"},
                    {"id": "seg_9999", "corrected_text": None, "translation": "越界"},
                ]
            }
        )
        # Scoped patch fixes only seg_0001
        second = _resp(
            {"items": [{"id": "seg_0001", "corrected_text": None, "translation": "修复后的第一句"}]}
        )
        t.client.chat.completions.create.side_effect = [first, second]
        src = ASRData([ASRDataSeg("おはよう", 0, 1000), ASRDataSeg("こんにちは", 1100, 2000)])
        out = t.translate_subtitle(src)

        self.assertEqual([s.translated_text for s in out.segments], ["修复后的第一句", "第二句"])
        self.assertEqual(t.metrics.batch_requests, 1)
        self.assertEqual(t.metrics.patch_requests, 1)
        self.assertEqual(t.metrics.single_requests, 0)

    def test_429_isolated_per_endpoint_and_key_parses_retry_after_and_never_falls_back_to_single(self):
        class Fake429(Exception):
            status_code = 429

            def __init__(self, msg, retry_after=None):
                super().__init__(msg)
                self.response = SimpleNamespace(
                    headers={"Retry-After": retry_after} if retry_after is not None else {}
                )

        self.assertEqual(parse_retry_after(Fake429("rl", "3.5")), 3.5)

        t_deepseek = self._translator(
            thread_num=4,
            base_url="https://api.deepseek.com/v1",
            api_key="sk-deepseek-1",
        )
        t_gemini = self._translator(
            thread_num=4,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="key-gemini-1",
        )
        self.assertNotEqual(t_deepseek._rate_limiter.bucket_key, t_gemini._rate_limiter.bucket_key)

        # Exhaust all 4 retries on DeepSeek -> must raise BatchTransportError with 0 single-line calls
        t_deepseek.max_rate_limit_retries = 2
        clock = SimpleNamespace(now=100.0)

        def wait(seconds):
            clock.now += seconds
            return False

        with patch.object(t_deepseek, "_call_api", side_effect=Fake429("rate limited", "1.0")) as ds_call, \
                patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock.now), \
                patch.object(t_deepseek._stop_event, "wait", side_effect=wait), \
                patch.object(t_deepseek, "_translate_single", side_effect=AssertionError("NEVER single-fallback on 429")):
            with self.assertRaises(BatchTransportError):
                t_deepseek._translate_chunk({"1": "a", "2": "b"})
        self.assertEqual(ds_call.call_count, 3)  # 1 initial + 2 retries
        self.assertEqual(t_deepseek.metrics.rate_limit_retries, 2)
        self.assertLess(t_deepseek._rate_limiter.effective_limit, 4)

        # Independent Gemini bucket must remain completely unaffected!
        self.assertEqual(t_gemini._rate_limiter.effective_limit, 4)
        self.assertEqual(t_gemini._rate_limiter.cooldown_until, 0.0)

    def test_503_transient_outage_retries_bounded_and_never_storms_single_lines(self):
        class Fake503(Exception):
            status_code = 503

        t = self._translator()
        t.max_transient_retries = 2
        clock = SimpleNamespace(now=100.0)

        def wait(seconds):
            clock.now += seconds
            return False

        with patch.object(t, "_call_api", side_effect=Fake503("unavailable")) as call_api, \
                patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock.now), \
                patch.object(t._stop_event, "wait", side_effect=wait), \
                patch.object(t, "_translate_single", side_effect=AssertionError("NEVER single-fallback on 503 outage")):
            with self.assertRaises(BatchTransportError):
                t._translate_chunk({"1": "a", "2": "b", "3": "c"})
        self.assertEqual(call_api.call_count, 3)
        self.assertEqual(t.metrics.transient_retries, 2)
        self.assertEqual(t._rate_limiter.effective_limit, 1)
        # AIMD 503 backoff: isolated 1st retry (~2s) + consecutive 2nd retry (~8s), avoiding legacy 45s stall
        self.assertGreaterEqual(clock.now, 110.0)
        self.assertLess(clock.now, 130.0)

    def test_length_truncation_bisects_at_largest_gap_and_preserves_all_rows(self):
        t = self._translator(batch_num=4)
        src = ASRData([
            ASRDataSeg("一", 0, 1000),
            ASRDataSeg("二", 1100, 2000),
            ASRDataSeg("三", 5000, 6000),  # 3.0s gap right here -> ideal bisect split!
            ASRDataSeg("四", 6100, 7000),
        ])

        seen_target_sizes = []

        def fake_create(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            targets = payload["targets"]
            seen_target_sizes.append([x["id"] for x in targets])
            if len(targets) == 4:
                return _resp('{"items": [{"id": "seg_0001", "corrected_text": null, "transla', finish_reason="length")
            return _resp(
                {
                    "items": [
                        {"id": x["id"], "corrected_text": None, "translation": f"译:{x['src']}"}
                        for x in targets
                    ]
                }
            )

        t.client.chat.completions.create.side_effect = fake_create
        out = t.translate_subtitle(src)

        self.assertEqual(
            seen_target_sizes,
            [
                ["seg_0001", "seg_0002", "seg_0003", "seg_0004"],
                ["seg_0001", "seg_0002"],
                ["seg_0003", "seg_0004"],
            ],
        )
        self.assertEqual([s.translated_text for s in out.segments], ["译:一", "译:二", "译:三", "译:四"])
        self.assertEqual(t.metrics.bisect_splits, 1)
        self.assertEqual(t.metrics.single_requests, 0)

    def test_404_immediately_aborts_all_chunks_without_fallback(self):
        class Fake404(Exception):
            status_code = 404

        t = self._translator(thread_num=1, batch_num=1)
        src = ASRData([ASRDataSeg("a", 0, 1000), ASRDataSeg("b", 1100, 2000)])
        with patch.object(t, "_call_api", side_effect=Fake404("model not found")) as call_api:
            with self.assertRaises(FatalAPIError):
                t.translate_subtitle(src)
        self.assertEqual(call_api.call_count, 1)
        self.assertFalse(t.is_running)


class CrossSessionIdentityRecoveryTests(unittest.TestCase):
    def test_shifted_repeated_text_matches_only_nearby_anchors(self):
        count = 300
        incoming = [ASRDataSeg("はい", i * 1000 + 100, i * 1000 + 800) for i in range(count)]
        persisted = [
            PersistedSegmentAnchor(f"seg-{i}", i * 1000, i * 1000 + 700, original_asr_text="はい")
            for i in reversed(range(count))
        ]
        from app.core.subtitle_processor import segment_identity

        with patch.object(segment_identity, "_interval_iou", wraps=segment_identity._interval_iou) as overlap:
            result = recover_segment_identities(incoming, persisted)
        self.assertEqual([result.matched[i].segment_id for i in range(count)], [f"seg-{i}" for i in range(count)])
        self.assertEqual(overlap.call_count, count)

    def test_unique_matches_restore_segment_id_and_frozen_status(self):
        persisted = [
            PersistedSegmentAnchor(
                segment_id="seg-fixed-1",
                start_ms=0,
                end_ms=1500,
                original_asr_text="おはよう",
                current_source_text="おはよう",
                translated_text="早安（人工定稿）",
                translation_basis="source",
                basis_text="おはよう",
                basis_text_hash=compute_basis_text_hash("おはよう"),
                edit_origin="user_edited",
                review_status="frozen",
            ),
            PersistedSegmentAnchor(
                segment_id="seg-fixed-2",
                start_ms=2000,
                end_ms=4000,
                original_asr_text="ありがとう",
                current_source_text="ありがとう",
                translated_text="谢谢（人工定稿）",
                review_status="frozen",
            ),
        ]
        # Reloaded from plain SRT (no segment_id; row 2 shifted by 100ms)
        incoming = [
            ASRDataSeg("おはよう", 0, 1500),
            ASRDataSeg("ありがとう", 2100, 4050),
            ASRDataSeg("新插入的行", 5000, 6000),
        ]
        rec = apply_recovered_identities(incoming, persisted)
        self.assertEqual(sorted(rec.matched.keys()), [0, 1])
        self.assertEqual(rec.ambiguous_indices, [])
        self.assertEqual(rec.unmatched_indices, [2])
        self.assertEqual(incoming[0].segment_id, "seg-fixed-1")
        self.assertEqual(incoming[0].review_status, "frozen")
        self.assertEqual(incoming[0].translated_text, "早安（人工定稿）")
        self.assertEqual(incoming[1].segment_id, "seg-fixed-2")
        self.assertEqual(incoming[1].review_status, "frozen")
        self.assertTrue(incoming[2].segment_id.startswith("seg-"))
        self.assertNotEqual(incoming[2].review_status, "frozen")

    def test_ambiguous_split_merge_and_duplicates_never_inherit_frozen_status(self):
        # Case 1: 1-to-2 split (two incoming segments both overlap 1 persisted anchor with same text)
        persisted_split = [
            PersistedSegmentAnchor(
                segment_id="seg-frozen-orig",
                start_ms=1000,
                end_ms=2000,
                original_asr_text="はい",
                current_source_text="はい",
                translated_text="好的",
                review_status="frozen",
            )
        ]
        incoming_split = [
            ASRDataSeg("はい", 1000, 1450),
            ASRDataSeg("はい", 1460, 2000),
        ]
        rec1 = apply_recovered_identities(incoming_split, persisted_split)
        self.assertEqual(rec1.matched, {})
        self.assertEqual(rec1.ambiguous_indices, [0, 1])
        for seg in incoming_split:
            self.assertNotEqual(seg.segment_id, "seg-frozen-orig")
            self.assertNotEqual(seg.review_status, "frozen")

        # Case 2: exact duplicate timestamps + text in incoming -> must be ambiguous
        incoming_dup = [
            ASRDataSeg("はい", 1000, 2000),
            ASRDataSeg("はい", 1000, 2000),
        ]
        rec2 = recover_segment_identities(incoming_dup, persisted_split)
        self.assertEqual(rec2.matched, {})
        self.assertEqual(rec2.ambiguous_indices, [0, 1])


class Phase2AProjectStateContextAndChunkerTests(unittest.TestCase):
    def test_same_filename_different_videos_get_isolated_project_ids_and_states(self):
        import tempfile
        from app.core.subtitle_processor.translation_state import (
            ProjectTranslationState,
            StateConflictError,
            compute_project_identity,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            v1 = Path(tmp) / "dir_a" / "episode.mp4"
            v2 = Path(tmp) / "dir_b" / "episode.mp4"
            s1 = Path(tmp) / "work_a" / "subtitle" / "episode.raw.srt"
            s2 = Path(tmp) / "work_b" / "subtitle" / "episode.raw.srt"
            for p in (v1, v2, s1, s2):
                p.parent.mkdir(parents=True, exist_ok=True)
            v1.write_bytes(b"video-content-alpha" * 100)
            v2.write_bytes(b"video-content-beta" * 100)
            s1.write_text("", encoding="utf-8")
            s2.write_text("", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir):
                pid1, _lbl1, fp1 = compute_project_identity(str(s1), str(v1))
                pid2, _lbl2, fp2 = compute_project_identity(str(s2), str(v2))
                self.assertNotEqual(pid1, pid2)
                self.assertNotEqual(fp1, fp2)

                # Save frozen segment on Project 1, corrupt primary file -> auto-recovers from .bak!
                st1, path1 = ProjectTranslationState.load(str(s1), str(v1))
                seg = ASRDataSeg("おはよう", 0, 1000, "早安（定稿）")
                st1.sync_from_segments([seg], freeze_all=True, action="confirm_freeze")
                st1.save(path1)
                # Second write rotates .bak
                st1.save(path1)
                self.assertTrue(Path(str(path1) + ".bak").is_file())

                # Conflict guard detects stale in-memory state_revision
                stale = ProjectTranslationState.from_dict(st1.to_dict())
                stale.state_revision = 0
                with self.assertRaises(StateConflictError):
                    stale.save(path1, force=False)

                # Corrupt primary file -> reload recovers cleanly from .bak
                path1.write_text("{corrupt json", encoding="utf-8")
                recovered, _ = ProjectTranslationState.load(str(s1), str(v1))
                self.assertTrue(recovered.recovered_from_backup)
                self.assertIn(seg.segment_id, recovered.frozen_segment_ids())

                # Reopening plain SRT restores frozen status with 0 loss
                reloaded_segs = [ASRDataSeg("おはよう", 0, 1000)]
                recovered.restore_into_segments(reloaded_segs, expected_media_fingerprint=fp1)
                self.assertEqual(reloaded_segs[0].review_status, "frozen")
                self.assertEqual(reloaded_segs[0].translated_text, "早安（定稿）")

                # Media fingerprint mismatch refuses cross-project restore
                wrong_segs = [ASRDataSeg("おはよう", 0, 1000)]
                recovered.restore_into_segments(wrong_segs, expected_media_fingerprint=fp2)
                self.assertNotEqual(wrong_segs[0].review_status, "frozen")

    def test_frozen_segments_are_never_overwritten_on_retranslate_run(self):
        RateLimitRegistry.reset()
        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CacheManager"
        ):
            t = OpenAITranslator(
                thread_num=1,
                batch_num=4,
                target_language="简体中文",
                model="test-model",
                use_cache=False,
                base_url="https://api.example/v1",
                api_key="sk-test",
            )
        t.client = Mock()
        t.cache_manager.get_llm_result.return_value = None
        self.addCleanup(t.stop)

        t.client.chat.completions.create.return_value = _resp(
            {"items": [{"id": "seg_0002", "corrected_text": None, "translation": "新译文2"}]}
        )
        frozen_seg = ASRDataSeg(
            "おはよう",
            0,
            1000,
            "人工确认早安",
            segment_id="seg-keep-1",
            review_status="frozen",
            edit_origin="user_edited",
            translation_language="简体中文",
        )
        fresh_seg = ASRDataSeg("こんばんは", 1200, 2200, segment_id="seg-new-2")
        out = t.translate_subtitle(ASRData([frozen_seg, fresh_seg]))

        self.assertEqual(out.segments[0].translated_text, "人工确认早安")
        self.assertEqual(out.segments[0].review_status, "frozen")
        self.assertEqual(out.segments[1].translated_text, "新译文2")
        self.assertEqual(t.metrics.frozen_skips, 1)
        sent = json.loads(t.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual([x["id"] for x in sent["targets"]], ["seg_0002"])

    def test_project_context_only_injects_user_verified_glossary_and_isolates_projects(self):
        import tempfile
        from app.core.subtitle_processor.translation_context import (
            GlossaryEntry,
            ProjectTranslationContext,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sub_a = Path(tmp) / "a.srt"
            sub_b = Path(tmp) / "b.srt"
            sub_a.write_text("", encoding="utf-8")
            sub_b.write_text("", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ):
                ctx_a, path_a = ProjectTranslationContext.load(str(sub_a))
                ctx_a.background = "项目A背景"
                ctx_a.glossary = [
                    GlossaryEntry("天神羽衣", "天神羽衣", status="user_verified"),
                    GlossaryEntry("未确认词", "瞎猜译名", status="model_suggested"),
                    GlossaryEntry("已拒绝词", "旧译名", status="rejected"),
                ]
                ctx_a.save(path_a)

                loaded_a, _ = ProjectTranslationContext.load(str(sub_a))
                prompt_a = loaded_a.compile_prompt_text()
                self.assertIn("天神羽衣", prompt_a)
                self.assertNotIn("未确认词", prompt_a)
                self.assertNotIn("已拒绝词", prompt_a)

                # Project B does not see Project A's glossary
                loaded_b, _ = ProjectTranslationContext.load(str(sub_b))
                self.assertFalse(loaded_b.exists_on_disk)
                self.assertEqual(loaded_b.compile_prompt_text(), "")

    def test_parameterized_chunker_prefers_scene_gap_avoids_overlap_and_cuts_off_distant_neighbors(self):
        from app.core.subtitle_processor.translation_chunker import (
            ChunkingConfig,
            chunk_subtitle_rows,
        )

        rows = {
            "1": {"id": "seg_0001", "gap": 0.0, "src": "前のシーンの台詞。"},
            "2": {"id": "seg_0002", "gap": 0.2, "src": "まだ続いて、"},
            "3": {"id": "seg_0003", "gap": -0.2, "src": "被せて話す。"},
            "4": {"id": "seg_0004", "gap": 4.5, "src": "別シーンの開始。"},  # >= 3.0s silence!
            "5": {"id": "seg_0005", "gap": 0.2, "src": "次の台詞です。"},
            "6": {"id": "seg_0006", "gap": 0.2, "src": "最後の台詞です。"},
        }
        cfg = ChunkingConfig(
            min_items=2,
            max_items=4,
            scene_gap_sec=2.0,
            neighbor_cutoff_gap_sec=3.0,
            context_before_lines=2,
            context_after_lines=2,
        )
        chunks = chunk_subtitle_rows(rows, cfg)
        self.assertEqual(len(chunks), 2)
        # Must split right before row "4" (4.5s scene gap), NOT through row "3" (-0.2s overlap)
        self.assertEqual(chunks[0].keys, ["1", "2", "3"])
        self.assertEqual(chunks[1].keys, ["4", "5", "6"])
        # Because gap between chunk 0 and chunk 1 is 4.5s >= 3.0s cutoff, read-only neighbors do NOT cross scenes!
        self.assertEqual(chunks[0].after, [])
        self.assertEqual(chunks[1].before, [])


class Phase2BTwoLayerSegmentCacheTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()

    def _make_translator_with_real_cache(self, cache_dir: Path, **kwargs):
        from app.core.storage.cache_manager import CacheManager
        from app.core.subtitle_processor.translation_chunker import ChunkingConfig

        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CACHE_PATH", str(cache_dir)
        ):
            t = OpenAITranslator(
                thread_num=1,
                batch_num=2,
                target_language="简体中文",
                model="test-model",
                use_cache=True,
                base_url="https://api.example/v1",
                api_key="sk-test",
                chunking_config=ChunkingConfig(
                    min_items=2,
                    max_items=2,
                    neighbor_cutoff_gap_sec=3.0,
                    context_before_lines=1,
                    context_after_lines=1,
                ),
                **kwargs,
            )
        t.client = Mock()
        self.addCleanup(t.cache_manager.db_manager.close)
        self.addCleanup(t.stop)
        return t

    def test_unrelated_insertion_keeps_other_batch_cached_while_in_batch_edit_invalidates_stale_context(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            t = self._make_translator_with_real_cache(Path(tmp) / "cache")
            try:
                def fake_create(**kwargs):
                    payload = json.loads(kwargs["messages"][-1]["content"])
                    return _resp(
                        {
                            "items": [
                                {"id": item["id"], "corrected_text": None, "translation": f"译:{item['src']}"}
                                for item in payload["targets"]
                            ]
                        }
                    )

                t.client.chat.completions.create.side_effect = fake_create

                # Run 1: two scenes separated by 5s silence (2 batches of 2 rows each -> 2 API calls)
                base_segs = [
                    ASRDataSeg("场景一A", 0, 1000),
                    ASRDataSeg("场景一B", 1100, 2000),
                    ASRDataSeg("场景二C", 7000, 8000),
                    ASRDataSeg("场景二D", 8100, 9000),
                ]
                out1 = t.translate_subtitle(ASRData(base_segs))
                self.assertEqual(t.client.chat.completions.create.call_count, 2)
                self.assertEqual([s.translated_text for s in out1], ["译:场景一A", "译:场景一B", "译:场景二C", "译:场景二D"])

                # Run 2: edit row B inside Batch 1 -> Batch 1 window_context_hash changes (MUST NOT reuse stale A!),
                # while Batch 2 (separated by 5s silence) stays 100% cache-hit!
                t.client.chat.completions.create.reset_mock()
                edited_segs = [
                    ASRDataSeg("场景一A", 0, 1000),
                    ASRDataSeg("场景一B改", 1100, 2000),
                    ASRDataSeg("场景二C", 7000, 8000),
                    ASRDataSeg("场景二D", 8100, 9000),
                ]
                out2 = t.translate_subtitle(ASRData(edited_segs))
                self.assertEqual(t.client.chat.completions.create.call_count, 1)
                sent = json.loads(t.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
                self.assertEqual([x["src"] for x in sent["targets"]], ["场景一A", "场景一B改"])
                self.assertEqual([s.translated_text for s in out2], ["译:场景一A", "译:场景一B改", "译:场景二C", "译:场景二D"])
            finally:
                t.stop()

    def test_partial_cache_hit_on_identical_window_requests_only_missing_targets(self):
        import tempfile
        from app.core.subtitle_processor.segment_cache import BatchContextSnapshot

        with tempfile.TemporaryDirectory() as tmp:
            t = self._make_translator_with_real_cache(Path(tmp) / "cache")
            try:
                chunk = {
                    "1": {"id": "seg_0001", "gap": 0.0, "src": "一句目"},
                    "2": {"id": "seg_0002", "gap": 0.2, "src": "二句目"},
                }
                from string import Template
                from app.core.subtitle_processor.prompt import TRANSLATE_PROMPT

                prompt = Template(TRANSLATE_PROMPT).safe_substitute(
                    target_language="简体中文", custom_prompt=""
                )
                params = t._cache_params(prompt)
                snap = BatchContextSnapshot.build(
                    batch_rows=list(chunk.values()),
                    before=(),
                    after=(),
                    source_language="",
                    target_language="简体中文",
                    base_url="https://api.example/v1",
                    model_name="test-model",
                    temperature=0.3,
                    is_reflect=False,
                    prompt_hash=params["prompt_hash"],
                    glossary_version="",
                    mode="batch",
                )
                t.cache_manager.set_segment_translation(
                    snap.segment_cache_key(0, "一句目"),
                    model_name="test-model",
                    target_language="简体中文",
                    source_text="一句目",
                    corrected_text=None,
                    translated_text="缓存第一句",
                    translation_basis="source",
                    basis_text_hash=compute_basis_text_hash("一句目"),
                )

                t.client.chat.completions.create.return_value = _resp(
                    {"items": [{"id": "seg_0002", "corrected_text": None, "translation": "新翻第二句"}]}
                )
                res = t._translate_chunk(chunk)
                self.assertEqual(res["1"].translation, "缓存第一句")
                self.assertEqual(res["2"].translation, "新翻第二句")
                sent = json.loads(t.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
                self.assertEqual([x["id"] for x in sent["targets"]], ["seg_0002"])
                self.assertEqual([x["src"] for x in sent["before"]], ["一句目"])
            finally:
                t.stop()


class Phase3LayeredAlignmentAndUILinkageTests(unittest.TestCase):
    def test_l2_checks_preserve_proper_names_flag_long_copies_fragments_and_never_bypass_glossary(self):
        from app.core.subtitle_processor.translation_alignment import (
            assess_content_risks,
            make_translation_row,
        )

        sources = [
            "NASA",
            "We are going to the central station right now tomorrow morning.",
            "漫画を前回買いました。",
            "あいうえおかきくけこさしすせそ",
            "黒田さんが来た。",
        ]
        rows = {
            # Proper acronym copied verbatim -> ZERO flags
            0: make_translation_row(sources[0], None, "NASA"),
            # Long English sentence copied into Chinese -> L2 suspected_untranslated (NOT auto-erased)
            1: make_translation_row(sources[1], None, sources[1]),
            # Fragment correction ("全巻" instead of full sentence) -> L2 fragment_correction
            2: make_translation_row(sources[2], "全巻", "我买了整套漫画。"),
            # Completely unrelated rewrite containing a verified glossary term -> MUST STILL flag phonetic_divergence (R5)
            3: make_translation_row(sources[3], "天神羽衣は東京で映画を見た。", "天神羽衣在东京看了电影。"),
            # Verified glossary term missing in translation -> L2 glossary_mismatch
            4: make_translation_row(sources[4], None, "库洛达来了。"),
        }
        verified_glossary = [("天神羽衣", "天神羽衣"), ("黒田", "黑田同学")]
        risks = assess_content_risks(
            sources, rows, "简体中文", verified_glossary=verified_glossary
        )

        self.assertNotIn(0, risks)
        self.assertIn("suspected_untranslated", {f.code for f in risks[1]})
        self.assertIn("fragment_correction", {f.code for f in risks[2]})
        self.assertIn("phonetic_divergence", {f.code for f in risks[3]})
        self.assertIn("glossary_mismatch", {f.code for f in risks[4]})

        # Phonetically plausible full-sentence homophone correction (前回 -> 全巻) must NOT false-alarm!
        homophone_risks = assess_content_risks(
            ["漫画を前回買いました。"],
            {0: make_translation_row("漫画を前回買いました。", "漫画を全巻買いました。", "我买了整套漫画。")},
            "简体中文",
        )
        self.assertEqual(homophone_risks, {})

    def test_l3_targeted_review_runs_only_for_flagged_rows_and_preserves_healthy_rows(self):
        RateLimitRegistry.reset()
        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CacheManager"
        ):
            t = OpenAITranslator(
                thread_num=1,
                batch_num=4,
                target_language="简体中文",
                model="test-model",
                use_cache=False,
                base_url="https://api.example/v1",
                api_key="sk-test",
                verified_glossary=[("黒田", "黑田同学")],
                enable_l3_review=True,
            )
        t.client = Mock()
        t.cache_manager.get_llm_result.return_value = None
        self.addCleanup(t.stop)

        batch_resp = _resp(
            {
                "items": [
                    {"id": "seg_0001", "corrected_text": None, "translation": "早上好。"},
                    {"id": "seg_0002", "corrected_text": None, "translation": "库洛达来了。"},
                ]
            }
        )
        l3_resp = _resp(
            {"items": [{"id": "seg_0002", "corrected_text": None, "translation": "黑田同学来了。"}]}
        )
        t.client.chat.completions.create.side_effect = [batch_resp, l3_resp]

        out = t.translate_subtitle(
            ASRData([ASRDataSeg("おはよう。", 0, 1000), ASRDataSeg("黒田が来た。", 1100, 2000)])
        )
        self.assertEqual([s.translated_text for s in out.segments], ["早上好。", "黑田同学来了。"])
        self.assertEqual(t.metrics.batch_requests, 1)
        self.assertEqual(t.metrics.l3_review_requests, 1)
        # Verify L3 only requested the single flagged ID seg_0002, NOT healthy seg_0001
        l3_payload = json.loads(
            t.client.chat.completions.create.call_args_list[1].kwargs["messages"][-1]["content"]
        )
        self.assertEqual([x["id"] for x in l3_payload["targets"]], ["seg_0002"])

    def test_ui_reject_correction_and_source_edit_always_alert_basis_mismatch(self):
        from qt_test_support import application as qt_application
        from PyQt5 import sip
        from PyQt5.QtCore import QEvent
        from qfluentwidgets import PrimaryPushButton
        from app.view.subtitle_interface import SubtitleInterface, SubtitleTableModel

        model = SubtitleTableModel(
            {
                "1": {
                    "start_time": 0,
                    "end_time": 1500,
                    "original_subtitle": "漫画を前回買いました。",
                    "corrected_text": "漫画を全巻買いました。",
                    "translated_subtitle": "我买了整套漫画。",
                    "translation_basis": "proposed_correction",
                    "basis_text": "漫画を全巻買いました。",
                    "basis_text_hash": compute_basis_text_hash("漫画を全巻買いました。"),
                    "edit_origin": "llm",
                    "review_status": "pending",
                }
            }
        )
        # Rejecting proposed correction MUST alert basis mismatch on translation_note (0 silent mismatches)
        rejected, mismatched = model.reject_corrected_text([0])
        self.assertEqual((rejected, mismatched), (1, 1))
        self.assertNotIn("corrected_text", model._data["1"])
        self.assertIn("已拒绝校正建议", model._data["1"].get("translation_note", ""))

        # Manually editing Column 3 (Translation) clears mismatch, updates basis_text_hash, and freezes row
        model.setData(model.index(0, 3), "我上次买了漫画。")
        self.assertFalse(model._data["1"].get("translation_note"))
        self.assertEqual(model._data["1"]["basis_text_hash"], compute_basis_text_hash("漫画を前回買いました。"))
        self.assertEqual(model._data["1"]["edit_origin"], "user_edited")
        self.assertEqual(model._data["1"]["review_status"], "frozen")

        # Editing Column 2 (Original) again MUST immediately alert basis mismatch!
        model.setData(model.index(0, 2), "別のセリフに変更した。")
        self.assertIn("原文已修改", model._data["1"].get("translation_note", ""))

        # Single PrimaryPushButton invariant still holds with reject_row_btn added
        view = SubtitleInterface()
        try:
            self.assertEqual(view.findChildren(PrimaryPushButton), [view.start_button])
            self.assertTrue(hasattr(view, "reject_row_btn"))
        finally:
            view.close()
            qt_application.sendPostedEvents(None, QEvent.DeferredDelete)
            qt_application.processEvents()
            if not sip.isdeleted(view):
                sip.delete(view)
                qt_application.processEvents()


class ReviewFixesRegressionTests(unittest.TestCase):
    """Permanent regression guards for the P1/P2 review fixes and edge cases."""

    def setUp(self):
        RateLimitRegistry.reset()

    def test_language_isolation_for_direct_translator_and_untagged_fallback(self):
        from app.core.subtitle_processor.translation_state import ProjectTranslationState

        # 1) Direct translator MUST NOT skip untagged frozen rows across languages
        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CacheManager"
        ):
            t = OpenAITranslator(
                thread_num=1,
                batch_num=4,
                target_language="English",
                model="test-model",
                use_cache=False,
                base_url="https://api.example/v1",
                api_key="sk-test",
            )
        t.client = Mock()
        t.cache_manager.get_llm_result.return_value = None
        t.client.chat.completions.create.return_value = _resp(
            {"items": [{"id": "seg_0001", "corrected_text": None, "translation": "Good morning."}]}
        )
        self.addCleanup(t.stop)
        untagged_frozen = ASRDataSeg(
            "おはよう。", 0, 1000, "中文旧定稿", review_status="frozen", translation_language=""
        )
        out = t.translate_subtitle(ASRData([untagged_frozen]))
        self.assertEqual(out.segments[0].translated_text, "Good morning.")
        self.assertEqual(out.segments[0].translation_language, "English")

        # 2) prepare_language preserves untagged translated_text as fallback while unfreezing it
        st = ProjectTranslationState(project_id="p-lang")
        seg = ASRDataSeg(
            "ありがとう。", 0, 1000, "manual translation",
            segment_id="seg-untagged", review_status="frozen", translation_language="",
        )
        st.prepare_language([seg], "简体中文")
        self.assertEqual(seg.translated_text, "manual translation")
        self.assertEqual(seg.review_status, "pending")

        # 3) Switching from a known language (Chinese -> English -> Chinese) isolates & restores frozen tracks
        zh_seg = ASRDataSeg(
            "おはよう。", 0, 1000, "中文定稿",
            segment_id="seg-zh", review_status="frozen", translation_language="简体中文",
        )
        st.prepare_language([zh_seg], "English")
        self.assertEqual(zh_seg.translated_text, "")
        self.assertEqual(zh_seg.review_status, "pending")
        self.assertEqual(zh_seg.translation_language, "English")
        zh_seg.translated_text = "Good morning."
        st.sync_from_segments([zh_seg], action="translate")
        st.prepare_language([zh_seg], "简体中文")
        self.assertEqual(zh_seg.translated_text, "中文定稿")
        self.assertEqual(zh_seg.review_status, "frozen")
        self.assertEqual(zh_seg.translation_language, "简体中文")

    def test_editing_existing_translation_keeps_row_language_when_dropdown_changed(self):
        from qt_test_support import application as _qt_app
        from qfluentwidgets.common.config import QConfig
        from app.common.config import cfg
        from app.core.entities import TargetLanguageEnum
        from app.view.subtitle_interface import SubtitleTableModel

        orig_lang = cfg.target_language.value
        with patch.object(QConfig, "save"):
            try:
                model = SubtitleTableModel(
                    {
                        "1": {
                            "start_time": 0,
                            "end_time": 1000,
                            "original_subtitle": "おはよう。",
                            "translated_subtitle": "早上好",
                            "segment_id": "seg-1",
                            "review_status": "pending",
                            "translation_language": "简体中文",
                        },
                        "2": {
                            "start_time": 1000,
                            "end_time": 2000,
                            "original_subtitle": "ありがとう。",
                            "translated_subtitle": "",
                            "segment_id": "seg-2",
                            "review_status": "pending",
                        },
                    }
                )
                cfg.set(cfg.target_language, TargetLanguageEnum.ENGLISH, save=False)
                # Editing existing Chinese cell keeps its Chinese language tag
                model.setData(model.index(0, 3), "早上好！")
                self.assertEqual(model._data["1"]["translation_language"], "简体中文")
                self.assertEqual(model._data["1"]["review_status"], "frozen")
                # Typing into an empty cell adopts the current dropdown language
                model.setData(model.index(1, 3), "Thank you.")
                self.assertEqual(model._data["2"]["translation_language"], TargetLanguageEnum.ENGLISH.value)
                self.assertEqual(model._data["2"]["review_status"], "frozen")
                # Clearing a cell removes translation_language and returns to pending
                model.setData(model.index(0, 3), "")
                self.assertNotIn("translation_language", model._data["1"])
                self.assertEqual(model._data["1"]["review_status"], "pending")
            finally:
                cfg.set(cfg.target_language, orig_lang, save=False)

    def test_partial_cache_hit_middle_row_preserved_in_ordered_window_and_proper_name_kept_in_l2(self):
        import tempfile
        from string import Template
        from app.core.subtitle_processor.prompt import TRANSLATE_PROMPT
        from app.core.subtitle_processor.segment_cache import BatchContextSnapshot
        from app.core.subtitle_processor.translation_chunker import ChunkingConfig

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(OpenAITranslator, "_init_client"), patch(
                "app.core.subtitle_processor.translate.CACHE_PATH", str(Path(tmp) / "cache")
            ):
                t = OpenAITranslator(
                    thread_num=1,
                    batch_num=3,
                    target_language="简体中文",
                    model="test-model",
                    use_cache=True,
                    base_url="https://api.example/v1",
                    api_key="sk-test",
                    chunking_config=ChunkingConfig(
                        min_items=3, max_items=3, context_before_lines=0, context_after_lines=0
                    ),
                )
            t.client = Mock()
            try:
                chunk = {
                    "1": {"id": "seg_0001", "gap": 0.0, "src": "一句目A"},
                    "2": {"id": "seg_0002", "gap": 0.2, "src": "二句目B"},
                    "3": {"id": "seg_0003", "gap": 0.2, "src": "ポケットモンスター"},
                }
                prompt = Template(TRANSLATE_PROMPT).safe_substitute(
                    target_language="简体中文", custom_prompt=""
                )
                params = t._cache_params(prompt)
                snap = BatchContextSnapshot.build(
                    batch_rows=list(chunk.values()),
                    before=(),
                    after=(),
                    source_language="",
                    target_language="简体中文",
                    base_url="https://api.example/v1",
                    model_name="test-model",
                    temperature=0.3,
                    is_reflect=False,
                    prompt_hash=params["prompt_hash"],
                    glossary_version="",
                    mode="batch",
                )
                t.cache_manager.set_segment_translation(
                    snap.segment_cache_key(1, "二句目B"),
                    model_name="test-model",
                    target_language="简体中文",
                    source_text="二句目B",
                    corrected_text=None,
                    translated_text="缓存中间句B",
                    translation_basis="source",
                    basis_text_hash=compute_basis_text_hash("二句目B"),
                )
                t.client.chat.completions.create.return_value = _resp(
                    {
                        "items": [
                            {"id": "seg_0001", "corrected_text": None, "translation": "新翻A"},
                            {"id": "seg_0003", "corrected_text": None, "translation": "ポケットモンスター"},
                        ]
                    }
                )
                res = t._translate_chunk(chunk)
                self.assertEqual(res["1"].translation, "新翻A")
                self.assertEqual(res["2"].translation, "缓存中间句B")
                # Legitimate Japanese proper name preserved with L2 note and 0 re-translations
                self.assertEqual(res["3"].translation, "ポケットモンスター")
                self.assertIn("疑似漏翻", res["3"].review_note)
                self.assertEqual(t.metrics.patch_requests, 0)
                self.assertEqual(t.metrics.single_requests, 0)
                sent = json.loads(t.client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])
                self.assertEqual([x["id"] for x in sent["targets"]], ["seg_0001", "seg_0003"])
                self.assertEqual(sent["window"][0], {"id": "seg_0001"})
                self.assertEqual(sent["window"][1]["src"], "二句目B")
                self.assertNotIn("id", sent["window"][1])
                self.assertEqual(sent["window"][2], {"id": "seg_0003"})
            finally:
                t.stop()

    def test_qlockfile_permission_error_is_distinguished_from_concurrent_lock(self):
        import tempfile
        from PyQt5.QtCore import QLockFile
        from app.core.subtitle_processor.translation_state import (
            ProjectTranslationState,
            StateConflictError,
        )

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            st = ProjectTranslationState(project_id="p-perm")
            fake_lock = Mock()
            fake_lock.tryLock.return_value = False
            mock_cls = Mock(return_value=fake_lock)
            mock_cls.PermissionError = QLockFile.PermissionError
            mock_cls.LockFailedError = QLockFile.LockFailedError
            with patch("app.core.subtitle_processor.translation_state.QLockFile", mock_cls):
                fake_lock.error.return_value = QLockFile.PermissionError
                with self.assertRaises(PermissionError):
                    st.save(state_path)
                fake_lock.error.return_value = QLockFile.LockFailedError
                with self.assertRaises(StateConflictError):
                    st.save(state_path)


if __name__ == "__main__":
    unittest.main()
