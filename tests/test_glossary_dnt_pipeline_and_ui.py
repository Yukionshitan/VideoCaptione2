# -*- coding: utf-8 -*-
"""End-to-end integration tests for per-batch glossary caching, DNT placeholder protection & safe fallback,
single-row retranslation, DeepLX/Google/Optimizer DNT, final exported subtitle integrity, and sidebar Glossary UI.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qt_test_support import application

from PyQt5.QtWidgets import QApplication, QWidget

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.errors import SubtitleValidationError
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.translate import (
    DeepLXTranslator,
    GoogleTranslator,
    OpenAITranslator,
    TranslatorFactory,
    TranslatorType,
)
from app.core.subtitle_processor.translation_alignment import (
    assess_content_risks,
    make_translation_row,
)
from app.core.subtitle_processor.translation_chunker import ChunkingConfig
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry,
    GlossaryEntry,
    ProjectTranslationContext,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.components.subtitle_table_model import SubtitleTableModel
from app.thread.retranslate_rows_thread import RetranslateRowsThread


def _resp(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


class EndToEndGlossaryAndDntPipelineTests(unittest.TestCase):
    def test_cache_hit_rechecks_new_homophone_term_without_network(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "app.core.subtitle_processor.translate.CACHE_PATH", Path(directory)
        ), patch("app.core.subtitle_processor.translate.OpenAI") as client, patch(
            "app.core.subtitle_processor.translation_alignment._get_kakasi", return_value=object()
        ), patch("app.core.subtitle_processor.translation_alignment.japanese_text_reading", return_value="せんのう"):
            create = client.return_value.chat.completions.create
            create.return_value = _resp(json.dumps({"items": [
                {"id": "seg_0001", "corrected_text": None, "translation": "全脑"}
            ]}))
            def translate(entries):
                translator = OpenAITranslator(
                    target_language="简体中文", source_language="ja", thread_num=1,
                    base_url="https://api.example/v1", api_key="test", model="glossary-cache",
                    glossary_entries=entries, verified_glossary=entries,
                )
                try:
                    data = translator.translate_subtitle(ASRData([ASRDataSeg("全脳を", 0, 1000)]))
                    return data.segments[0], translator.metrics.cache_hits
                finally:
                    translator.stop()
            first, _ = translate([])
            self.assertFalse(first.translation_note)
            second, hits = translate([GlossaryEntry("洗脳", "洗脑")])
            self.assertEqual(hits, 1)
            self.assertEqual(create.call_count, 1)
            self.assertIn("洗脳", second.translation_note)

    def test_two_layer_segment_cache_only_invalidates_matched_batch(self):
        """Adding/changing a glossary term MUST keep unmatched batches at 100% cache hit."""
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            segments = [
                ASRDataSeg("今日はいい天気ですね。", 0, 2000),
                ASRDataSeg("本当にそうですね。", 2100, 4000),
                # Scene gap >= 3s splits cleanly into Batch 2
                ASRDataSeg("佐々木さんが来ました。", 9000, 11000),
                ASRDataSeg("佐々木さんに挨拶しよう。", 11100, 13000),
            ]
            chunk_cfg = ChunkingConfig(min_items=2, max_items=2, scene_gap_sec=2.0)

            def _make_fake_client(reply_map):
                calls = []

                def _create(**kwargs):
                    calls.append(kwargs)
                    user_msg = json.loads(kwargs["messages"][-1]["content"])
                    items = []
                    for t in user_msg["targets"]:
                        src = t["src"]
                        tr = reply_map(src, kwargs["messages"][0]["content"])
                        items.append({"id": t["id"], "corrected_text": None, "translation": tr})
                    return _resp(json.dumps({"items": items}, ensure_ascii=False))

                client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
                    close=lambda: None,
                )
                return client, calls

            # Pass 1: no glossary entries -> both batches call LLM (2 calls), returning clean healthy Chinese
            zh_map = {
                "今日はいい天気ですね。": "今天天气真好。",
                "本当にそうですね。": "确实如此。",
                "佐々木さんが来ました。": "佐佐木来了。",
                "佐々木さんに挨拶しよう。": "去和佐佐木打招呼吧。",
            }
            ctx = ProjectTranslationContext(project_id="p_cache", target_language="简体中文", background="校园日常")
            client1, calls1 = _make_fake_client(lambda src, _sys: zh_map.get(src, "好的。"))
            with patch("app.core.subtitle_processor.translate.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translate.OpenAI", return_value=client1
            ):
                tr1 = OpenAITranslator(
                    thread_num=1, batch_num=2, target_language="简体中文",
                    model="test-m", custom_prompt=ctx.compile_base_prompt_text(),
                    use_cache=True, base_url="https://api.example/v1", api_key="sk-test",
                    chunking_config=chunk_cfg, source_language="ja",
                    glossary_version=ctx.global_context_version("简体中文"),
                    glossary_entries=ctx.active_glossary_entries("简体中文"),
                )
                try:
                    tr1.translate_subtitle(ASRData([ASRDataSeg(s.text, s.start_time, s.end_time) for s in segments]))
                    self.assertEqual(len(calls1), 2)
                finally:
                    tr1.stop()

            # Pass 2: add 佐々木 -> 佐佐木先生 (only appears in Batch 2!)
            ctx.set_glossary_for_language("简体中文", [
                GlossaryEntry("佐々木", "佐佐木先生", status="user_verified"),
            ])
            client2, calls2 = _make_fake_client(
                lambda src, sys_p: "佐佐木先生来了。" if "佐佐木先生" in sys_p else zh_map.get(src, "好的。")
            )
            with patch("app.core.subtitle_processor.translate.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translate.OpenAI", return_value=client2
            ):
                tr2 = OpenAITranslator(
                    thread_num=1, batch_num=2, target_language="简体中文",
                    model="test-m", custom_prompt=ctx.compile_base_prompt_text(),
                    use_cache=True, base_url="https://api.example/v1", api_key="sk-test",
                    chunking_config=chunk_cfg, source_language="ja",
                    glossary_version=ctx.global_context_version("简体中文"),
                    glossary_entries=ctx.active_glossary_entries("简体中文"),
                )
                try:
                    out2 = tr2.translate_subtitle(ASRData([ASRDataSeg(s.text, s.start_time, s.end_time) for s in segments]))
                    # Batch 1 MUST hit cache (0 calls); ONLY Batch 2 retranslates (1 call)!
                    self.assertEqual(len(calls2), 1)
                    self.assertEqual(tr2.metrics.to_dict()["cache_hits"], 2)
                    self.assertEqual(tr2.metrics.to_dict()["cache_misses"], 2)
                    self.assertIn("佐佐木先生", calls2[0]["messages"][0]["content"])
                    self.assertEqual(out2.segments[2].translated_text, "佐佐木先生来了。")
                finally:
                    tr2.stop()

    def test_dnt_drop_triggers_retry_and_persistent_failure_never_ships_broken_translation_or_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            dnt = [DoNotTranslateEntry("Project SEKAI")]

            # Case 1: Batch drops placeholder -> Patch recovers -> clean unmasked output
            call_count = [0]

            def _recover_create(**kwargs):
                call_count[0] += 1
                msg = kwargs["messages"][-1]["content"]
                payload = json.loads(msg)
                tid = payload["targets"][0]["id"]
                if call_count[0] == 1:
                    # Model drops [[DNT_0]]!
                    return _resp(json.dumps({"items": [{"id": tid, "corrected_text": None, "translation": "这里是。"}]}, ensure_ascii=False))
                # Patch recovers [[DNT_0]]!
                return _resp(json.dumps({"items": [{"id": tid, "corrected_text": None, "translation": "这里是[[DNT_0]]。"}]}, ensure_ascii=False))

            fake_client_ok = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=_recover_create)),
                close=lambda: None,
            )
            with patch("app.core.subtitle_processor.translate.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translate.OpenAI", return_value=fake_client_ok
            ):
                tr = OpenAITranslator(
                    thread_num=1, batch_num=2, target_language="简体中文",
                    model="test-m", use_cache=True,
                    base_url="https://api.example/v1", api_key="sk-test",
                    do_not_translate_rules=dnt,
                )
                out = tr.translate_subtitle(ASRData([ASRDataSeg("こちらはProject SEKAIです。", 0, 2000)]))
                self.assertEqual(out.segments[0].translated_text, "这里是Project SEKAI。")
                self.assertGreaterEqual(call_count[0], 2)
                tr.stop()

            # Case 2: Model ALWAYS drops [[DNT_0]] -> skip_failed=False MUST raise; skip_failed=True MUST NOT write "这里是。" or cache!
            def _always_drop(**kwargs):
                msg = kwargs["messages"][-1]["content"]
                if msg.startswith("{"):
                    payload = json.loads(msg)
                    tid = payload["targets"][0]["id"]
                    return _resp(json.dumps({"items": [{"id": tid, "corrected_text": None, "translation": "这里是。"}]}, ensure_ascii=False))
                return _resp("这里是。")

            fake_client_bad = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=_always_drop)),
                close=lambda: None,
            )
            cache_dir2 = Path(tmp) / "cache2"
            with patch("app.core.subtitle_processor.translate.CACHE_PATH", cache_dir2), patch(
                "app.core.subtitle_processor.translate.OpenAI", return_value=fake_client_bad
            ):
                tr_strict = OpenAITranslator(
                    thread_num=1, batch_num=2, target_language="简体中文",
                    model="test-m", use_cache=True, skip_failed=False,
                    base_url="https://api.example/v1", api_key="sk-test",
                    do_not_translate_rules=dnt,
                )
                with self.assertRaises(Exception):
                    tr_strict.translate_subtitle(ASRData([ASRDataSeg("こちらはProject SEKAIです。", 0, 2000)]))
                tr_strict.stop()

                # skip_failed=True: existing translation preserved, broken "这里是。" NEVER written, RowFailure recorded, NOT cached!
                seg_with_old = ASRDataSeg("こちらはProject SEKAIです。", 0, 2000, translated_text="旧译文Project SEKAI")
                tr_skip = OpenAITranslator(
                    thread_num=1, batch_num=2, target_language="简体中文",
                    model="test-m", use_cache=True, skip_failed=True,
                    base_url="https://api.example/v1", api_key="sk-test",
                    do_not_translate_rules=dnt,
                )
                out_skip = tr_skip.translate_subtitle(ASRData([seg_with_old]))
                self.assertEqual(out_skip.segments[0].translated_text, "旧译文Project SEKAI")
                self.assertNotEqual(out_skip.segments[0].translated_text, "这里是。")
                self.assertIn("翻译失败已跳过", out_skip.segments[0].translation_note)
                self.assertEqual(len(tr_skip.skipped_rows), 1)
                tr_skip.stop()

            # Case 3: corrected_text corrupts placeholder -> discarded, basis_text stays raw original with ZERO placeholder leak!
            def _bad_corr_create(**kwargs):
                payload = json.loads(kwargs["messages"][-1]["content"])
                tid = payload["targets"][0]["id"]
                return _resp(json.dumps({
                    "items": [{
                        "id": tid,
                        "corrected_text": "こちらは壊れたです。",  # dropped [[DNT_0]]!
                        "translation": "这里是[[DNT_0]]。",
                    }]
                }, ensure_ascii=False))

            fake_client_corr = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=_bad_corr_create)),
                close=lambda: None,
            )
            with patch("app.core.subtitle_processor.translate.CACHE_PATH", cache_dir2), patch(
                "app.core.subtitle_processor.translate.OpenAI", return_value=fake_client_corr
            ):
                tr_c = OpenAITranslator(
                    thread_num=1, batch_num=2, target_language="简体中文",
                    model="test-m", use_cache=False,
                    base_url="https://api.example/v1", api_key="sk-test",
                    do_not_translate_rules=dnt,
                )
                out_c = tr_c.translate_subtitle(ASRData([ASRDataSeg("こちらはProject SEKAIです。", 0, 2000)]))
                self.assertEqual(out_c.segments[0].corrected_text, "")
                self.assertEqual(out_c.segments[0].basis_text, "こちらはProject SEKAIです。")
                self.assertEqual(out_c.segments[0].translated_text, "这里是Project SEKAI。")
                tr_c.stop()

    def test_single_row_retranslate_and_deeplx_google_optimizer_dnt_protection(self):
        dnt = [DoNotTranslateEntry("Project SEKAI"), DoNotTranslateEntry("U.S.A.")]

        # 1. OpenAITranslator._translate_single protects & unmasks DNT + fails safely if dropped
        sent_single = []

        def _single_ok(**kwargs):
            sent_single.append(kwargs["messages"][-1]["content"])
            return _resp("这是[[DNT_0]]来自[[DNT_1]]。")

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_single_ok)),
            close=lambda: None,
        )
        with patch("app.core.subtitle_processor.translate.OpenAI", return_value=fake_client):
            tr = OpenAITranslator(
                thread_num=1, batch_num=2, target_language="简体中文",
                model="test-m", use_cache=False,
                base_url="https://api.example/v1", api_key="sk-test",
                do_not_translate_rules=dnt,
            )
            res = tr._translate_single("これはProject SEKAI from U.S.A.です。", [], [])
            self.assertIn("[[DNT_0]]", sent_single[0])
            self.assertIn("[[DNT_1]]", sent_single[0])
            self.assertEqual(res, "这是Project SEKAI来自U.S.A.。")
            tr.stop()

        # 2. DeepLXTranslator masks & restores DNT
        deeplx = DeepLXTranslator(
            thread_num=1, batch_num=2, target_language="简体中文",
            use_cache=False, endpoint="http://127.0.0.1:1188/translate",
            do_not_translate_rules=dnt,
        )
        posted = []

        def _fake_post(_url, json=None, timeout=None):
            posted.append(json["text"])
            m = MagicMock()
            m.raise_for_status = lambda: None
            m.json = lambda: {"code": 200, "data": json["text"].replace("Hello", "你好")}
            return m

        deeplx.session.post = _fake_post
        out_dlx = deeplx._translate_chunk({"1": "Hello Project SEKAI"})
        self.assertIn("[[DNT_0]]", posted[0])
        self.assertEqual(out_dlx["1"], "你好 Project SEKAI")
        deeplx.stop()

        # 3. GoogleTranslator masks & restores DNT
        google = GoogleTranslator(
            thread_num=1, batch_num=2, target_language="简体中文",
            use_cache=False, do_not_translate_rules=dnt,
        )
        queried = []

        def _fake_get(_url, params=None, headers=None, timeout=None):
            queried.append(params["q"])
            m = MagicMock()
            m.raise_for_status = lambda: None
            m.text = f'<div class="result-container">{params["q"].replace("Hello", "你好")}</div>'
            return m

        google.session.get = _fake_get
        out_g = google._translate_chunk({"1": "Hello U.S.A."})
        self.assertIn("[[DNT_0]]", queried[0])
        self.assertEqual(out_g["1"], "你好 U.S.A.")
        google.stop()

        # 4. SubtitleOptimizer preserves DNT and falls back to untouched original if LLM drops placeholder
        opt_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: _resp(json.dumps({"1": "Fixed [[DNT_0]]", "2": "Broken missing token"}, ensure_ascii=False))
                )
            ),
            close=lambda: None,
        )
        with patch("app.core.subtitle_processor.optimize.OpenAI", return_value=opt_client):
            opt = SubtitleOptimizer(
                thread_num=1, batch_num=5, model="test-m", use_cache=False,
                base_url="https://api.example/v1", api_key="sk-test",
                do_not_translate_rules=dnt,
            )
            res_opt = opt._optimize_chunk({"1": "um Project SEKAI", "2": "um U.S.A."})
            self.assertEqual(res_opt["1"], "Fixed Project SEKAI")
            # Row 2 dropped placeholder -> MUST fall back to untouched original!
            self.assertEqual(res_opt["2"], "um U.S.A.")
            opt.stop()

    def test_l2_option_a_and_dnt_exempts_kana_leakage_false_positives(self):
        # Option A: user_verified triggers glossary_mismatch; model_suggested does NOT
        entries = [
            GlossaryEntry("佐々木", "佐佐木", status="user_verified"),
            GlossaryEntry("ユナ", "优奈", status="model_suggested"),
        ]
        dnt = [DoNotTranslateEntry("にゃんぱすー")]
        rows = {
            0: make_translation_row("佐々木さんおはよう", None, "傻傻木早安"),
            1: make_translation_row("ユナちゃんおはよう", None, "由奈早安"),
            2: make_translation_row("にゃんぱすー！元気？", None, "にゃんぱすー！你好吗？"),
        }
        risks = assess_content_risks(
            ["佐々木さんおはよう", "ユナちゃんおはよう", "にゃんぱすー！元気？"],
            rows,
            "简体中文",
            source_language="ja",
            verified_glossary=entries,
            do_not_translate_rules=dnt,
        )
        self.assertIn("glossary_mismatch", [f.code for f in risks.get(0, ())])
        self.assertNotIn("glossary_mismatch", [f.code for f in risks.get(1, ())])
        self.assertNotIn("kana_in_chinese_translation", [f.code for f in risks.get(2, ())])

    def test_full_pipeline_final_exported_srt_preserves_dnt_punctuation_with_remove_punctuation_enabled(self):
        """Acceptance test: verify FINAL exported .srt on disk keeps U.S.A., Co., Ltd., Project SEKAI intact!"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "cache"
            srt = tmp_dir / "demo.raw.srt"
            out = tmp_dir / "demo.srt"
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,000\nこれはU.S.A.です。\n\n"
                "2\n00:00:04,000 --> 00:00:06,000\nこちらはCo., Ltd.です。\n\n"
                "3\n00:00:07,000 --> 00:00:09,000\nここはProject SEKAIです。\n",
                encoding="utf-8",
            )
            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ), patch("app.core.subtitle_processor.translate.CACHE_PATH", cache_dir):
                ctx, ctx_path = ProjectTranslationContext.load(str(srt))
                ctx.do_not_translate = [
                    DoNotTranslateEntry("U.S.A."),
                    DoNotTranslateEntry("Co., Ltd."),
                    DoNotTranslateEntry("Project SEKAI"),
                ]
                ctx.auto_glossary_enabled = False
                ctx.save(ctx_path)

                def _fake_llm(**kwargs):
                    payload = json.loads(kwargs["messages"][-1]["content"])
                    items = []
                    for t in payload["targets"]:
                        src = t["src"]
                        # Keep placeholders verbatim and add trailing Chinese period to test trimming!
                        tr = src.replace("これは", "这是").replace("こちらは", "这家是").replace("ここは", "这里是").replace("です。", "。")
                        items.append({"id": t["id"], "corrected_text": None, "translation": tr})
                    return _resp(json.dumps({"items": items}, ensure_ascii=False))

                fake_client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_llm)),
                    close=lambda: None,
                )
                sub_cfg = SubtitleConfig(
                    need_translate=True,
                    need_optimize=False,
                    need_split=False,
                    need_remove_punctuation=True,  # CRITICAL: punctuation cleanup enabled!
                    translator_service=TranslatorServiceEnum.OPENAI,
                    target_language="简体中文",
                    subtitle_layout="仅译文",
                    base_url="https://api.example/v1",
                    api_key="sk-test",
                    llm_model="test-model",
                    use_cache=False,
                    thread_num=1,
                    batch_size=10,
                )
                task = SubtitleTask(subtitle_path=str(srt), output_path=str(out), subtitle_config=sub_cfg)
                runner = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False))
                with patch("app.core.subtitle_processor.translate.OpenAI", return_value=fake_client):
                    runner.run(task)

                exported_text = out.read_text(encoding="utf-8")
                # Trailing Chinese 。 must be stripped, while DNT trailing periods MUST survive byte-for-byte!
                self.assertIn("这是U.S.A.", exported_text)
                self.assertNotIn("这是U.S.A\n", exported_text)
                self.assertIn("这家是Co., Ltd.", exported_text)
                self.assertNotIn("这家是Co., Ltd\n", exported_text)
                self.assertIn("这里是Project SEKAI", exported_text)


class SidebarGlossaryUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = application

    def test_workbench_fits_collapsed_navigation_and_long_titles(self):
        from PyQt5.QtCore import Qt
        from app.view.glossary_interface import GlossaryInterface
        with tempfile.TemporaryDirectory() as directory:
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.subtitle_path = str(Path(directory) / ("很长的项目名称" * 12 + ".srt"))
            ws.target_language = "简体中文"
            page = GlossaryInterface(workspace=ws)
            self.addCleanup(page.close)
            page.setAttribute(Qt.WA_DontShowOnScreen)
            page.resize(650, 700)
            page.show()
            wb = page.workbench
            wb._glossary_entries = [GlossaryEntry("東京", "东京")]
            wb.refresh_stats_only()
            self._app.processEvents()
            self.assertLessEqual(page.width(), 650)
            self.assertEqual(wb.glossary_table.horizontalScrollBar().maximum(), 0)
            self.assertIn("很长的项目名称", wb.scope_combo.toolTip())
            for controls in (
                (wb.scope_combo, wb.lang_combo, wb.transfer_btn, wb.save_btn),
                (wb.glossary_enable_check, wb.auto_glossary_check, wb.edit_extract_prompt_btn, wb.extract_now_btn),
                (wb.glossary_search, wb.show_rejected_check, wb.paste_glossary_btn, wb.add_glossary_btn),
            ):
                for left, right in zip(controls, controls[1:]):
                    self.assertLess(left.geometry().right(), right.geometry().left())
                for button in controls[1:]:
                    self.assertGreaterEqual(button.width(), button.fontMetrics().horizontalAdvance(button.text()))
            self.assertEqual(wb.glossary_table.cellWidget(0, 5).text(), "人工")
            page.resize(1030, 700)
            self._app.processEvents()
            self.assertEqual(wb.glossary_table.cellWidget(0, 5).text(), "人工确认")

    def test_empty_startup_then_project_and_late_worker(self):
        from app.components.glossary_workbench import AutoGlossaryExtractThread, GlossaryWorkbenchWidget
        with tempfile.TemporaryDirectory() as directory, patch("app.components.glossary_workbench.InfoBar"):
            paths = [Path(directory) / f"{n}.srt" for n in ("A", "B")]
            for path in paths:
                path.write_text("1\n00:00:00,000 --> 00:00:01,000\n東京へ\n", encoding="utf8")
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            wb = GlossaryWorkbenchWidget(workspace=ws)
            self.addCleanup(wb.close)
            self.assertEqual(wb.scope_combo.currentData(), "global")
            with patch.object(wb, "refresh_stats_only", wraps=wb.refresh_stats_only) as refresh:
                ws.project_service.load_subtitle_project(str(paths[0]), restore_reviewed=False)
                self.assertTrue(wb._reload_pending)
                refresh.assert_not_called()
                wb.show()
                self._app.processEvents()
                refresh.assert_called_once()
            self.assertEqual(wb.scope_combo.currentData(), "project")
            self.assertEqual(len(wb._workspace_rows()), 1)
            with patch.object(AutoGlossaryExtractThread, "start", lambda self: None):
                wb.extract_terms_now()
                worker = wb._extract_thread
                ws.project_service.load_subtitle_project(str(paths[1]), restore_reviewed=False)
                wb.lang_combo.setCurrentText("英语")
                worker.extracted.emit([("東京", "东京", "地名")], "ok", "late")
                self.assertEqual(wb._glossary_entries, [])
                self.assertTrue(wb.save_changes(prompt_retranslate=False))
                on_disk, _ = ProjectTranslationContext.load(str(paths[1]))
                self.assertEqual(on_disk.active_glossary_entries("英语"), [])

    def test_cancel_switch_preserves_project_and_save_writes_old_context_only(self):
        from PyQt5.QtWidgets import QMessageBox
        from app.application.project_service import ProjectSwitchCancelled
        from app.components.glossary_workbench import GlossaryWorkbenchWidget

        with tempfile.TemporaryDirectory() as directory, patch("app.components.glossary_workbench.InfoBar"):
            old, new = (str(Path(directory) / name) for name in ("old.srt", "new.srt"))
            for path in (old, new):
                ASRData([ASRDataSeg("テスト", 0, 1000)]).to_srt(save_path=path)
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.project_service.load_subtitle_project(old)
            wb = GlossaryWorkbenchWidget(workspace=ws)
            self.addCleanup(wb.close)
            wb.background_edit.setPlainText("原项目的草稿")
            generation = ws.project_generation
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
                with self.assertRaises(ProjectSwitchCancelled):
                    ws.project_service.load_subtitle_project(new)
            self.assertEqual((ws.subtitle_path, ws.project_generation), (old, generation))
            self.assertTrue(wb.has_unsaved_changes())
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Save):
                ws.project_service.load_subtitle_project(new)
            self.assertTrue(wb._reload_pending)
            self.assertEqual(ProjectTranslationContext.load(old)[0].background, "原项目的草稿")
            self.assertNotEqual(ws.active_project_context.background, "原项目的草稿")
            wb.refresh_on_return()
            self.assertFalse(wb.has_unsaved_changes())
            self.assertEqual(wb._loaded_paths[0], new)

    def test_auto_notification_keeps_unsaved_foreground_edits(self):
        from app.components.glossary_workbench import GlossaryWorkbenchWidget
        with tempfile.TemporaryDirectory() as directory, patch("app.components.glossary_workbench.InfoBar"):
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.subtitle_path = str(Path(directory) / "concurrent.srt")
            ws.target_language = "简体中文"
            wb = GlossaryWorkbenchWidget(workspace=ws)
            self.addCleanup(wb.close)
            wb._glossary_entries = [GlossaryEntry("東京", "东京都")]
            wb.background_edit.setPlainText("还没保存的背景")
            updated, _ = ProjectTranslationContext.merge_auto_glossary_on_disk(
                ws.subtitle_path, None, ws.target_language, [("東京", "东京", ""), ("黒田", "黑田", "")]
            )
            ws.project_context_updated.emit(updated)
            self.assertTrue(wb.save_changes(prompt_retranslate=False))
            disk, _ = ProjectTranslationContext.load(ws.subtitle_path)
            self.assertEqual(disk.background, "还没保存的背景")
            self.assertEqual({e.source: e.target for e in disk.active_glossary_entries(ws.target_language)},
                             {"東京": "东京都", "黒田": "黑田"})

    def test_quick_dialog_round_trip_preserves_advanced_rules(self):
        from app.components.prompt_dialog import PromptDialog
        with tempfile.TemporaryDirectory() as directory:
            p = str(Path(directory) / "test.srt")
            ctx, path = ProjectTranslationContext.load(p)
            ctx.set_glossary_for_language("简体中文", [
                GlossaryEntry("東京", "东京", reading="とうきょう", note="地名"),
                GlossaryEntry("人名", "姓名", enabled=False),
                GlossaryEntry(r"第\d+話", "集", match_mode="regex"),
            ])
            ctx.do_not_translate = [
                DoNotTranslateEntry("OpenAI", case_sensitive=False, note="品牌"),
                DoNotTranslateEntry("VIP", enabled=False),
                DoNotTranslateEntry(r"ID-\d+", match_mode="regex"),
            ]
            ctx.save(path)
            parent = QWidget()
            self.addCleanup(parent.close)
            dlg = PromptDialog(parent, subtitle_path=p, target_language="简体中文")
            dlg.save_prompt()
            saved, _ = ProjectTranslationContext.load(p)
            self.assertEqual(ctx.glossary_for_language("简体中文"), saved.glossary_for_language("简体中文"))
            self.assertEqual(ctx.do_not_translate, saved.do_not_translate)
            dlg.glossary_edit.setPlainText("東京 -> 东京都")
            dlg.save_prompt()
            saved, _ = ProjectTranslationContext.load(p)
            self.assertEqual(saved.verified_glossary("简体中文")[0].reading, "とうきょう")
            self.assertEqual(saved.verified_glossary("简体中文")[0].target, "东京都")

    def test_other_language_edit_no_chinese_job_and_no_hidden_invalid_rules(self):
        from app.components.glossary_workbench import GlossaryWorkbenchWidget
        with tempfile.TemporaryDirectory() as directory, patch("app.components.glossary_workbench.InfoBar"):
            ws = SubtitleWorkspace(model=SubtitleTableModel({
                "1": {"original_subtitle": "東京", "translated_subtitle": "东京", "start_time": 0, "end_time": 1000}
            }))
            ws.subtitle_path = str(Path(directory) / "lang.srt")
            ws.target_language = "简体中文"
            wb = GlossaryWorkbenchWidget(workspace=ws)
            self.addCleanup(wb.close)
            wb._glossary_entries = [GlossaryEntry(".*", "bad", match_mode="regex")]
            wb.lang_combo.setCurrentText("英语")
            self.assertFalse(wb.save_changes())
            wb.lang_combo.setCurrentText("简体中文")
            wb._glossary_entries = [GlossaryEntry("東京", "东京")]
            wb.lang_combo.setCurrentText("英语")
            wb._glossary_entries = [GlossaryEntry("東京", "Tokyo")]
            with patch("app.components.glossary_workbench.AffectedRowsRetranslateDialog") as dialog:
                self.assertTrue(wb.save_changes())
                dialog.assert_not_called()
            self.assertNotIn("Tokyo", ws.base_prompt_text)
            self.assertIn("东京", ws.base_prompt_text)

    def test_inherited_template_and_disabled_last_term(self):
        from app.core.subtitle_processor.translation_context import load_default_context, save_default_context
        with tempfile.TemporaryDirectory() as directory, patch(
            "app.core.subtitle_processor.translation_context.APPDATA_PATH", Path(directory)
        ):
            default = load_default_context()
            default.do_not_translate = [DoNotTranslateEntry("U.S.A.")]
            default.auto_glossary_enabled = False
            save_default_context(default)
            p = str(Path(directory) / "clip.srt")
            ctx, path = ProjectTranslationContext.load(p)
            self.assertFalse(ctx.exists_on_disk)
            self.assertFalse(ctx.auto_glossary_enabled)
            self.assertEqual(ctx.active_do_not_translate(), default.do_not_translate)
            ctx.set_glossary_for_language("简体中文", [GlossaryEntry("東京", "东京", enabled=False)])
            ctx.save(path, expected_revision=0)
            self.assertEqual(load_default_context().glossary_for_language("简体中文"), [])
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.subtitle_path = p
            ws.target_language = "简体中文"
            ws.auto_glossary_prompt = "東京 -> 东京"
            worker = RetranslateRowsThread.for_workspace(ws, [], None)
            self.assertNotIn("东京", worker.custom_prompt_text)
            self.assertFalse(worker.glossary_entries)

    def test_sidebar_glossary_workbench_stats_jump_validation_and_language_isolation(self):
        from app.view.glossary_interface import GlossaryInterface

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sub = Path(tmp) / "ep01.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n佐々木さんおはよう\n", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ):
                data = {
                    "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "佐々木さんおはよう", "translated_subtitle": "傻傻木早安", "review_status": "pending", "edit_origin": "llm"},
                    "2": {"start_time": 3000, "end_time": 4000, "original_subtitle": "佐々木さん定稿", "translated_subtitle": "佐佐木定稿", "review_status": "frozen", "edit_origin": "user_edited"},
                }
                ws = SubtitleWorkspace(model=SubtitleTableModel(data))
                ws.subtitle_path = str(sub)
                ws.target_language = "简体中文"

                ctx, ctx_path = ProjectTranslationContext.load(str(sub))
                ctx.set_glossary_for_language("简体中文", [
                    GlossaryEntry("佐々木", "佐佐木", status="user_verified"),
                ])
                ctx.set_glossary_for_language("英语", [
                    GlossaryEntry("佐々木", "Sasaki", status="user_verified"),
                ])
                ctx.do_not_translate = [DoNotTranslateEntry("U.S.A.")]
                ctx.save(ctx_path)

                page = GlossaryInterface(workspace=ws)
                self.addCleanup(page.close)
                wb = page.workbench

                # Loaded Chinese glossary + shared DNT
                self.assertEqual(len(wb._glossary_entries), 1)
                self.assertEqual(wb._glossary_entries[0].target, "佐佐木")
                self.assertEqual(len(wb._dnt_entries), 1)

                # Hit & unfollowed stats computed accurately, clicking jump emits locate_row_requested(0, ...)
                self.assertEqual(wb._stats_by_index[0].hit_count, 2)
                self.assertEqual(wb._stats_by_index[0].unfollowed_rows, (0,))
                located = []
                page.locate_row_requested.connect(lambda idx, lbl: located.append((idx, lbl)))
                wb._jump_next_unfollowed(0)
                self.assertEqual(located, [(0, "佐々木 -> 佐佐木")])

                # Switch target language to 英语 -> isolated bucket shows Sasaki while DNT stays shared
                wb.lang_combo.setCurrentText("英语")
                self.assertEqual(len(wb._glossary_entries), 1)
                self.assertEqual(wb._glossary_entries[0].target, "Sasaki")
                self.assertEqual(len(wb._dnt_entries), 1)

                # Invalid empty-matching regex MUST block save
                wb._glossary_entries.append(GlossaryEntry(".*", "bad", match_mode="regex", status="user_verified"))
                self.assertFalse(wb.save_changes(prompt_retranslate=False))
                wb._glossary_entries.pop()

                # Valid save persists and increments context_revision
                self.assertTrue(wb.save_changes(prompt_retranslate=False))
                reloaded, _ = ProjectTranslationContext.load(str(sub))
                self.assertEqual(reloaded.context_revision, 2)

    def test_main_window_mounts_glossary_sidebar_navigation_and_retranslate_single_dnt_protection(self):
        from app.view.main_window import MainWindow
        from app.view.glossary_interface import GlossaryInterface

        # 1. Verify MainWindow registers GlossaryInterface in the left sidebar navigation
        fake_win = SimpleNamespace(
            homeInterface=QWidget(),
            batchProcessInterface=QWidget(),
            glossaryInterface=GlossaryInterface(),
            subtitleStyleInterface=QWidget(),
            settingInterface=QWidget(),
            navigationInterface=SimpleNamespace(addSeparator=MagicMock()),
            added=[],
            switched=[],
            tr=lambda s: s,
        )
        self.addCleanup(fake_win.homeInterface.close)
        self.addCleanup(fake_win.batchProcessInterface.close)
        self.addCleanup(fake_win.glossaryInterface.close)
        self.addCleanup(fake_win.subtitleStyleInterface.close)
        self.addCleanup(fake_win.settingInterface.close)
        fake_win.addSubInterface = lambda iface, icon, text, *a: fake_win.added.append((iface, text))
        fake_win.switchTo = lambda iface: fake_win.switched.append(iface)

        MainWindow.initNavigation(fake_win)
        labels = [text for _iface, text in fake_win.added]
        self.assertIn("术语表", labels)
        self.assertIs(fake_win.added[labels.index("术语表")][0], fake_win.glossaryInterface)

        # 2. Verify RetranslateRowsThread single-row path preserves U.S.A. even with need_remove_punctuation=True
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sub = Path(tmp) / "single.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nこれはU.S.A.です。\n", encoding="utf-8")
            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ):
                ctx, ctx_path = ProjectTranslationContext.load(str(sub))
                ctx.do_not_translate = [DoNotTranslateEntry("U.S.A.")]
                ctx.save(ctx_path)

                data = {
                    "1": {
                        "start_time": 1000,
                        "end_time": 2000,
                        "original_subtitle": "これはU.S.A.です。",
                        "translated_subtitle": "旧译文",
                        "review_status": "pending",
                        "edit_origin": "llm",
                    }
                }
                ws = SubtitleWorkspace(model=SubtitleTableModel(data))
                ws.subtitle_path = str(sub)
                ws.target_language = "简体中文"

                worker = RetranslateRowsThread.for_workspace(ws, [0], None)
                worker.subtitle_config.need_remove_punctuation = True
                worker.subtitle_config.translator_service = TranslatorServiceEnum.OPENAI
                worker.subtitle_config.base_url = "https://api.example/v1"
                worker.subtitle_config.api_key = "sk-test"
                worker.subtitle_config.llm_model = "test-model"

                published = []
                worker.row_updated.connect(lambda k, txt: published.append((k, txt)))
                fake_client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _resp("这是[[DNT_0]]。"))),
                    close=lambda: None,
                )
                with patch("app.core.subtitle_processor.translate.OpenAI", return_value=fake_client):
                    worker.run()
                self.assertEqual(published, [("1", "这是U.S.A.")])

    def test_review_quick_add_inherits_default_reenables_dnt_and_clears_stale_auto_prompt(self):
        from app.core.subtitle_processor.translation_context import load_default_context, save_default_context
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "cache"
            appdata_dir = tmp_dir / "appdata"
            sub = tmp_dir / "review_add.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nOpenAI and U.S.A.\n", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ), patch("app.core.subtitle_processor.translation_context.APPDATA_PATH", appdata_dir):
                # Global default disables auto-glossary and has disabled OpenAI DNT + enabled U.S.A.
                default_ctx = load_default_context()
                default_ctx.auto_glossary_enabled = False
                default_ctx.do_not_translate = [
                    DoNotTranslateEntry("U.S.A.", enabled=True),
                    DoNotTranslateEntry("OpenAI", case_sensitive=False, enabled=False),
                ]
                save_default_context(default_ctx)

                data = {
                    "1": {
                        "start_time": 1000,
                        "end_time": 2000,
                        "original_subtitle": "OpenAI and U.S.A.",
                        "translated_subtitle": "旧译文",
                        "review_status": "pending",
                        "edit_origin": "llm",
                    }
                }
                ws = SubtitleWorkspace(model=SubtitleTableModel(data))
                ws.subtitle_path = str(sub)
                ws.target_language = "简体中文"
                ws.auto_glossary_prompt = "【自动术语表】\n旧自动词 -> 旧译"
                review = SubtitleReviewInterface(workspace=ws)
                self.addCleanup(review.close)

                class _FakeQuickDlg:
                    def __init__(self, **_kw):
                        pass

                    def exec_(self):
                        return True

                    def build_dnt_entry(self):
                        return DoNotTranslateEntry("OpenAI", note="品牌", case_sensitive=False, enabled=True)

                with patch("app.components.glossary_workbench.QuickAddTermDialog", _FakeQuickDlg), patch(
                    "app.view.subtitle_review_interface.InfoBar"
                ):
                    review._quick_add_term_from_row(0, mode="dnt")

                reloaded, _ = ProjectTranslationContext.load(str(sub))
                self.assertFalse(reloaded.auto_glossary_enabled)
                active_dnt = {d.pattern: d for d in reloaded.active_do_not_translate()}
                self.assertIn("U.S.A.", active_dnt)
                self.assertIn("OpenAI", active_dnt)
                self.assertEqual(active_dnt["OpenAI"].note, "品牌")
                self.assertEqual(ws.auto_glossary_prompt, "")

    def _demo_workbench(self):
        from PyQt5.QtCore import Qt
        from app.view.glossary_interface import GlossaryInterface

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        sub = Path(directory.name) / "demo.srt"
        sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nSEKAI\n", encoding="utf-8")
        rows = {
            str(i): dict(start_time=i*1000, end_time=i*1000+900, original_subtitle="SEKAI",
                         translated_subtitle=target, review_status="pending", edit_origin="llm")
            for i, target in enumerate(("错译", "世界", ""), 1)
        }
        ws = SubtitleWorkspace(model=SubtitleTableModel(rows))
        ws.subtitle_path = str(sub)
        ws.target_language = "简体中文"
        ctx, path = ProjectTranslationContext.load(str(sub))
        ctx.set_glossary_for_language(ws.target_language, [
            GlossaryEntry("SEKAI", "世界", status="model_suggested")
        ])
        ctx.do_not_translate = [DoNotTranslateEntry("sekai", case_sensitive=True)]
        ctx.save(path)
        page = GlossaryInterface(workspace=ws)
        self.addCleanup(page.close)
        page.setAttribute(Qt.WA_DontShowOnScreen)
        page.resize(1000, 740)
        page.show()
        self._app.processEvents()
        return page

    @patch("app.components.glossary_workbench.InfoBar")
    def test_return_confirmation_scope_cancel_and_impact(self, info):
        from PyQt5.QtWidgets import QMessageBox
        page = self._demo_workbench()
        wb = page.workbench
        hits = []
        page.locate_row_requested.connect(lambda idx, label: hits.append(idx))
        wb.glossary_test_input.setText("SEKAI")
        wb.confirm_all_auto_btn.click()
        self.assertIn("人工", wb.glossary_test_result.text())
        wb._jump_next_hit(0)
        page.refresh()
        wb._jump_next_hit(0)
        self.assertEqual(hits, [0, 1])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Cancel):
            wb.scope_combo.setCurrentIndex(1)
        self.assertEqual(wb.scope_combo.currentData(), "project")
        self.assertTrue(wb.has_unsaved_changes())
        with patch("app.components.glossary_workbench.AffectedRowsRetranslateDialog") as dialog:
            dialog.return_value.exec_.return_value = False
            wb.save_btn.click()
            self.assertEqual([r.row_index for r in dialog.call_args.args[0]], [0])
        self.assertFalse(wb.has_unsaved_changes())

    @patch("app.components.glossary_workbench.InfoBar")
    def test_disabled_transfer_and_live_rule_preview(self, info):
        page = self._demo_workbench()
        wb = page.workbench
        wb.glossary_test_input.setText("SEKAI")
        with patch("app.components.glossary_workbench.CompiledPromptPreviewDialog") as dialog:
            wb.open_prompt_preview()
            self.assertIn("SEKAI", dialog.call_args.kwargs["prompt_text"])
        wb._set_dnt_case(0, False)
        self.assertIn("禁翻优先", wb.glossary_test_result.text())
        wb.dnt_enable_check.setChecked(False)
        wb._move_glossary_to_dnt(0)
        self.assertTrue(wb._glossary_entries[0].enabled)
        self.assertEqual(len(wb._dnt_entries), 1)
        wb.dnt_enable_check.setChecked(True)
        wb._dnt_entries = [DoNotTranslateEntry("SEKAI", enabled=False)]
        wb._move_glossary_to_dnt(0)
        self.assertTrue(wb._glossary_entries[0].enabled)

    @patch("app.components.glossary_workbench.InfoBar")
    def test_resize_dnt_during_edit_then_save(self, info):
        from PyQt5.QtWidgets import QLineEdit
        page = self._demo_workbench()
        wb = page.workbench
        wb.pivot.setCurrentItem("dnt")
        table = wb.dnt_table
        table.setCurrentCell(0, 1)
        table.editItem(table.item(0, 1))
        editor = table.findChild(QLineEdit)
        editor.setText("updated")
        page.resize(700, 710)
        self._app.processEvents()
        self.assertTrue(editor.isVisible())
        table.commitData(editor)
        table.closeEditor(editor, 0)
        self.assertTrue(wb.save_changes(prompt_retranslate=False))
        disk, _ = ProjectTranslationContext.load(wb.workspace.subtitle_path)
        self.assertEqual(disk.do_not_translate[0].pattern, "updated")

    @patch("app.components.glossary_workbench.InfoBar")
    def test_background_update_and_failed_extraction(self, info):
        from app.components.glossary_workbench import AutoGlossaryExtractThread
        page = self._demo_workbench()
        wb = page.workbench
        ws = wb.workspace
        updated, _ = ProjectTranslationContext.merge_auto_glossary_on_disk(
            ws.subtitle_path, None, ws.target_language, [("東京", "东京", "")]
        )
        ws.project_context_updated.emit(updated)
        self.assertEqual(len(wb._glossary_entries), 2)
        self.assertFalse(wb.has_unsaved_changes())
        page.resize(651, 604)
        with patch.object(AutoGlossaryExtractThread, "start", lambda thread: None):
            wb.extract_terms_now()
            self._app.processEvents()
            self.assertGreaterEqual(wb.glossary_table.viewport().height(), wb.glossary_table.rowHeight(0))
            wb._extract_thread.extracted.emit([], "failed", "fp")
            wb._extract_thread.finished.emit()
            info.error.assert_called_once()

    def test_auto_notifications_keep_language_drafts_and_ignore_late_results(self):
        wb = self._demo_workbench().workbench
        ws = wb.workspace
        wb.lang_combo.setCurrentText("英语")
        wb.background_edit.setPlainText("未保存的背景")
        updates = []
        for source, target in (("東京", "东京"), ("大阪", "大阪")):
            updated, _ = ProjectTranslationContext.merge_auto_glossary_on_disk(
                ws.subtitle_path, None, ws.target_language, [(source, target, "")]
            )
            updates.append(updated)
        for updated in reversed(updates):
            ws.project_context_updated.emit(updated)
        self.assertEqual(wb.background_edit.toPlainText(), "未保存的背景")
        self.assertTrue(wb.has_unsaved_changes())
        wb.background_edit.clear()
        self.assertFalse(wb.has_unsaved_changes())
        self.assertFalse(wb._glossary_entries)
        wb.lang_combo.setCurrentText(ws.target_language)
        self.assertEqual({e.source for e in wb._glossary_entries}, {"SEKAI", "東京", "大阪"})

    def test_short_prompt_dialog_and_stale_sample_rows(self):
        from PyQt5.QtCore import Qt
        from app.components.prompt_dialog import PromptDialog
        page = self._demo_workbench()
        wb = page.workbench
        page.resize(650, 604)
        dialog = PromptDialog(page, subtitle_path=wb.workspace.subtitle_path)
        self.addCleanup(dialog.close)
        dialog.setAttribute(Qt.WA_DontShowOnScreen)
        dialog.show()
        self._app.processEvents()
        self.assertFalse(dialog.glossary_edit.geometry().intersects(dialog.dnt_edit.geometry()))
        self.assertGreater(dialog.form_scroll.verticalScrollBar().maximum(), 0)
        self.assertEqual(dialog.form_scroll.horizontalScrollBar().maximum(), 0)
        wb.workspace.model._data["1"]["original_subtitle"] = "other"
        wb._set_dnt_case(0, False)
        wb.refresh_stats_only()
        wb.workspace.model.load_data(json.dumps({"1": {"original_subtitle": "other"}}))
        wb._fill_dnt_preview_sample()
        self.assertEqual(wb.dnt_preview_input.text(), "other")
        wb.dnt_enable_check.setChecked(False)
        wb.workspace.model.load_data(json.dumps({"1": {"original_subtitle": "other"}, "2": {"original_subtitle": "SEKAI"}}))
        wb.refresh_stats_only()
        wb.workspace.model.load_data(json.dumps({"1": {"original_subtitle": "other"}}))
        wb._fill_glossary_test_sample()
        self.assertEqual(wb.glossary_test_input.text(), "other")

    def test_workbench_status_banner_dirty_discard_filters_dnt_hits_and_previews(self):
        from PyQt5.QtCore import Qt
        from app.components.glossary_workbench import AutoGlossaryExtractThread
        from app.components.prompt_dialog import PromptDialog
        from app.view.glossary_interface import GlossaryInterface

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sub = Path(tmp) / "ux_demo.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n佐々木さんおはよう\n", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ), patch("app.components.glossary_workbench.InfoBar"):
                data = {
                    "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "佐々木さんおはよう", "translated_subtitle": "傻傻木早安", "review_status": "pending", "edit_origin": "llm"},
                    "2": {"start_time": 3000, "end_time": 4000, "original_subtitle": "ユナちゃんとProject SEKAIへ", "translated_subtitle": "和优奈去Project SEKAI", "review_status": "pending", "edit_origin": "llm"},
                    "3": {"start_time": 5000, "end_time": 6000, "original_subtitle": "破滅の刃を読んだ", "translated_subtitle": "", "review_status": "pending", "edit_origin": "llm"},
                }
                ws = SubtitleWorkspace(model=SubtitleTableModel(data))
                ws.subtitle_path = str(sub)
                ws.target_language = "简体中文"

                ctx, ctx_path = ProjectTranslationContext.load(str(sub))
                ctx.set_glossary_for_language("简体中文", [
                    GlossaryEntry("佐々木", "佐佐木", note="男主", status="user_verified"),
                    GlossaryEntry("ユナ", "优奈", note="女主", status="model_suggested"),
                    GlossaryEntry("SEKAI", "世界", note="被禁翻遮挡", status="user_verified"),
                    GlossaryEntry("破滅の刃", "破灭之刃", note="漫画名", status="user_verified"),
                ])
                ctx.do_not_translate = [DoNotTranslateEntry("Project SEKAI", note="游戏名")]
                ctx.save(ctx_path)

                page = GlossaryInterface(workspace=ws)
                self.addCleanup(page.close)
                page.setAttribute(Qt.WA_DontShowOnScreen)
                page.resize(1040, 720)
                page.show()
                self._app.processEvents()
                wb = page.workbench

                # Clean initial state with unfollowed alert on status banner & DNT hit stats
                self.assertFalse(wb.has_unsaved_changes())
                self.assertEqual(wb.save_btn.text(), "保存设置")
                self.assertIn("未遵守 1", wb.scope_status_badge.text())
                self.assertEqual(wb._dnt_hit_rows.get(0), (1,))

                # Filter pills isolate suggested & unfollowed entries cleanly
                wb._set_glossary_filter("suggested")
                self.assertEqual(wb.glossary_table.rowCount(), 1)
                self.assertEqual(wb.glossary_table.item(0, 1).text(), "ユナ")
                wb._set_glossary_filter("unfollowed")
                self.assertEqual(wb.glossary_table.rowCount(), 1)
                self.assertEqual(wb.glossary_table.item(0, 1).text(), "佐々木")
                wb._set_glossary_filter("all")
                self.assertEqual(wb.glossary_table.rowCount(), 4)

                # Live test preview explains DNT precedence & shadowed glossary term
                wb.glossary_test_input.setText("ユナちゃんとProject SEKAIへ")
                self.assertIn("ユナ → 优奈", wb.glossary_test_result.text())
                self.assertIn("禁翻优先锁定", wb.glossary_test_result.text())
                self.assertIn("SEKAI", wb.glossary_test_result.text())

                # Live DNT preview demystifies placeholders
                wb.dnt_preview_input.setText("こちらはProject SEKAIです。")
                self.assertIn("已锁定原样保留", wb.dnt_preview_output.text())
                self.assertIn("译后自动还原", wb.dnt_preview_output.text())

                # Hit jumps emit explicit labels for both glossary hits and DNT hits
                located = []
                page.locate_row_requested.connect(lambda idx, lbl: located.append((idx, lbl)))
                wb._jump_next_hit(3)
                wb._jump_next_dnt_hit(0)
                self.assertEqual(located, [(2, "命中术语：破滅の刃 -> 破灭之刃"), (1, "命中禁翻：Project SEKAI")])

                # Batch confirm upgrades auto-suggested terms, triggers dirty badge, and discard restores
                wb._confirm_all_suggested()
                self.assertTrue(wb.has_unsaved_changes())
                self.assertEqual(wb.save_btn.text(), "保存设置 *")
                self.assertEqual(wb.scope_status_badge.text(), "未保存")
                self.assertEqual(wb._status_action_kind, "discard")
                wb._on_status_action_clicked()
                self.assertFalse(wb.has_unsaved_changes())
                self.assertEqual(wb._glossary_entries[1].normalized_status(), "model_suggested")

                # Language mismatch banner offers one-click switch back
                wb.lang_combo.setCurrentText("英语")
                self.assertEqual(wb.scope_status_badge.text(), "非当前语言")
                self.assertEqual(wb._status_action_kind, "switch_lang")
                wb._on_status_action_clicked()
                self.assertEqual(wb.lang_combo.currentText(), "简体中文")

                # Extraction progress card shows while running and hides on finish
                with patch.object(AutoGlossaryExtractThread, "start", lambda self: None):
                    wb.extract_terms_now()
                    self.assertFalse(wb.extract_progress_card.isHidden())
                    self.assertIn("3 条字幕", wb.extract_status_label.text())
                    wb._extract_thread.finished.emit()
                    self.assertTrue(wb.extract_progress_card.isHidden())

                # Narrow layout fits both glossary & DNT tables without horizontal overflow
                page.resize(650, 700)
                self._app.processEvents()
                self.assertLessEqual(page.width(), 650)
                self.assertEqual(wb.glossary_table.horizontalScrollBar().maximum(), 0)
                wb.pivot.setCurrentItem("dnt")
                wb._on_tab_changed("dnt")
                self._app.processEvents()
                self.assertEqual(wb.dnt_table.horizontalScrollBar().maximum(), 0)

                # PromptDialog reports hidden auto-suggested rules count clearly
                dlg = PromptDialog(page, subtitle_path=str(sub), target_language="简体中文")
                self.addCleanup(dlg.close)
                self.assertIn("1 条自动添加/正则/停用术语", dlg.scope_caption.text())


if __name__ == "__main__":
    unittest.main()
