import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from app.core.bk_asr.row_retranscriber import MultiPassCandidate, MultiPassRowResult
from app.core.subtitle_processor.review_detection import (
    audio_observation, audit_key, audit_sample, local_signals, plan_audio_checks, timing_evidence,
)
from app.core.subtitle_processor.review_delivery import character_warnings
from app.core.subtitle_processor.review_policy import (
    CATEGORY_MISSING, PRIORITY_HIGH, PRIORITY_MEDIUM, ReviewQueueItem, has_relisten_evidence,
)
from app.core.subtitle_processor.semantic_review import (
    scan_subtitles, semantic_coverage, semantic_items, restore_semantic_report, serialize_semantic_report,
)
from app.view.subtitle_review_interface import SubtitleReviewInterface

LANG = "简体中文"


def row(i, src="こんにちは", tr="你好", **more):
    return dict(segment_id=f"s{i}", original_subtitle=src, translated_subtitle=tr,
                start_time=i*1500, end_time=i*1500+1100, **more)


def data(rows):
    return {str(i + 1): r for i, r in enumerate(rows)}


def response(*issues):
    return NS(choices=[NS(message=NS(content=json.dumps({"issues": issues})), finish_reason="stop")],
              usage=NS(prompt_tokens=137, completion_tokens=12))


def fake(fn=lambda **kw: response()):
    return NS(chat=NS(completions=NS(create=fn)))


class DetectionTests(unittest.TestCase):
    def test_crossing_word_does_not_turn_a_short_cue_into_a_long_word(self):
        r = row(1)
        r.update(start_time=608650, end_time=609700)
        ev = NS(segment_id="s1", reason_codes=["stretched_short_word"], start_ms=605980, end_ms=609000)
        stretched, edges = timing_evidence([r], [ev])
        self.assertEqual(stretched, {})
        self.assertEqual(edges, {"s1": (3020, 350)})
        report = scan_subtitles([r], language=LANG, client=fake(), stretched_words=stretched, boundary_words=edges)
        self.assertEqual(report.findings[0].priority, PRIORITY_MEDIUM)
        self.assertIn("350 ms", report.findings[0].reason)
        ev.end_ms = 608650
        self.assertEqual(timing_evidence([r], [ev]), ({}, {}))

    def test_quantities_direction_modal_and_unverified_source(self):
        rows = [
            row(1, "五万円", "五千日元"), row(2, "三日前", "三天后"),
            row(3, "行かなくていい", "必须去"), row(4, "四回", "4次"),
            row(5, "5万円", "五万日元"), row(6, "二人", "两人"),
            row(7, "3人です", "3人", original_asr_text="七人です", correction_decision="accepted", review_status="frozen"),
            row(8, "行かなくてもいい", "不一定要去"), row(9, "四回", "5次", review_status="ignored"),
        ]
        before = deepcopy(rows)
        report = scan_subtitles(rows, language=LANG, client=fake())
        items = semantic_items(report, data(rows), LANG, set())
        self.assertEqual([i.row_index for i in items], [0, 1, 2, 6])
        self.assertTrue(all(i.text_only_issue for i in items[:3]))
        self.assertIn("原文校正偏差", items[3].title)
        self.assertFalse(plan_audio_checks(items, data(rows), {}, {}))
        self.assertEqual(rows, before)

    def test_names_group_links_no_date_prefix_or_age_only_match(self):
        rows = [row(1, "あの日沼田さん"), row(2, "沼田さん"), row(3, "上木玲、27歳"),
                row(4, "神木麗、27歳"), row(5, "佐藤翔、27歳")]
        self.assertEqual(set(character_warnings(data(rows), None, LANG)), {2, 3})
        report = scan_subtitles(rows, language=LANG, client=fake())
        self.assertEqual(len(report.findings), 1)
        item, = semantic_items(report, data(rows), LANG, set())
        self.assertEqual(item.related_rows, (3,))
        rows[3]["original_subtitle"] = "別人です"
        self.assertFalse(semantic_items(report, data(rows), LANG, set()))

    def test_context_aware_incremental_usage_and_cross_line_checks(self):
        rows = [row(0, "いつ来たの？", "什么时候来的"), row(1, "はい", "是的"), row(2)]
        sent = []
        def create(**kwargs):
            sent.append([r[0] for r in json.loads(kwargs["messages"][1]["content"])["rows"]])
            return response()
        first = scan_subtitles(rows, language=LANG, client=fake(create))
        self.assertIn("问答", first.findings[0].title)
        self.assertEqual((first.input_tokens, first.output_tokens, first.estimated), (137, 12, False))
        restored = restore_semantic_report(serialize_semantic_report(first), rows, LANG, None)
        repeat = scan_subtitles(rows, language=LANG, client=fake(create), previous=restored)
        self.assertEqual((repeat.cache_hits, repeat.requests), (3, 0))
        rows[1]["original_subtitle"] = "昨日です"
        self.assertEqual(semantic_coverage(repeat, rows, LANG), (1, 3))
        rerun = scan_subtitles(rows, language=LANG, client=fake(create), previous=repeat)
        self.assertFalse(rerun.findings)
        self.assertEqual(sent, [[1, 2, 3], [1, 2]])
        mixed = [row(1, "5回", "6次"), row(2, "6回", "5次"),
                 row(3, "大事なお知らせ", "小心前方的车辆"), row(4, "どうしましょう", "小心前方的车辆")]
        self.assertTrue({"跨行错位", "疑似重复译文"} <= {s[1] for s in local_signals(mixed, None, LANG)})

    def test_repeated_family_reference_needs_matching_name_and_role(self):
        rows = [row(1, "田中さんの兄です", "田中先生的哥哥"), row(2, "田中さんの弟です", "田中先生的弟弟")]
        self.assertFalse(character_warnings(data(rows), None, LANG))
        rows.append(row(3, "田中さんの兄は元気", "田中先生的弟弟身体很好"))
        names = character_warnings(data(rows), None, LANG)
        self.assertEqual(set(names), {0, 2})
        self.assertIn("关系译法不一", names[0][0])

    def test_related_edit_preserves_independent_ai_finding(self):
        rows = [row(1, "上木玲、27歳"), row(2, "神木麗、27歳")]
        report = scan_subtitles(rows, language=LANG, client=fake(
            lambda **kw: response(dict(id=1, kind="translation", reason="译文遗漏年龄"))))
        rows[1]["original_subtitle"] = "别的内容"
        item, = semantic_items(report, data(rows), LANG, set())
        self.assertIn("疑似误译", item.title)
        self.assertNotIn("姓名线索", item.title)
        self.assertTrue(item.text_only_issue)

    def test_verified_term_mixed_usage_routes_to_text(self):
        from app.core.subtitle_processor.translation_context import GlossaryEntry, ProjectTranslationContext
        ctx = ProjectTranslationContext("demo", target_language=LANG, glossary=[GlossaryEntry("部長", "部长")])
        rows = [row(0, "部長です", "部长"), row(1, "部長は", "经理")]
        report = scan_subtitles(rows, language=LANG, context=ctx, client=fake())
        item, = semantic_items(report, data(rows), LANG, set(), context=ctx)
        self.assertEqual(item.row_index, 1)
        self.assertIn("术语不一致", item.title)
        self.assertTrue(item.text_only_issue)
        self.assertEqual(item.related_rows, (0,))

    def test_audio_contradiction_extra_turn_and_repeat(self):
        mp = MultiPassRowResult(0, "1", 10, 3230, "あったかいです",
                                candidates=[MultiPassCandidate("あったかいですか？あったかいです", ["千问快听·Qwen"])])
        self.assertIn("多人问答", audio_observation(mp.current_text, mp))
        mp.candidates = [MultiPassCandidate(mp.current_text)]
        self.assertIn("一致", audio_observation(mp.current_text, mp))
        mp.candidates = [MultiPassCandidate("だめです")]
        self.assertIn("不同", audio_observation(mp.current_text, mp))

    def test_failure_does_not_invent_zero_billed_usage(self):
        def failed(**_):
            raise RuntimeError("unavailable")
        result = scan_subtitles([row(0)], language=LANG, client=fake(failed))
        self.assertEqual(result.scanned, 0)
        self.assertEqual(result.no_response, 1)
        self.assertIn("用量未知", result.usage_text())

    def test_gap_routing_and_skips(self):
        gap = ReviewQueueItem(item_id="gap", source="verifier", category=CATEGORY_MISSING, priority=PRIORITY_HIGH,
                              title="gap", plain_reason="", start_ms=3000, end_ms=4200)
        self.assertEqual(plan_audio_checks([gap, gap], {}, {}, {}), [(-1, "gap", 3000, 4200, "")])
        self.assertFalse(plan_audio_checks([gap], data([row(2)]), {}, {}))
        gap.candidate_b_text = "已有复听"
        self.assertFalse(plan_audio_checks([gap], {}, {}, {}))
        gap.candidate_b_text = ""
        gap.priority = PRIORITY_MEDIUM
        gap.raw_ref = NS(reason_codes=["secondary_not_run", "gap_vad_blind_acoustic"])
        self.assertFalse(plan_audio_checks([gap], data([row(0), row(8)]), {}, {}))
        self.assertTrue(plan_audio_checks([gap], data([row(1), row(3)]), {}, {}))
        self.assertTrue(plan_audio_checks([gap], data([row(1, "いつ来たの？")]), {}, {}))
        gap.raw_ref = NS(reason_codes=["secondary_not_run", "gap_inter_cue"], vad_probability=.25)
        self.assertFalse(plan_audio_checks([gap], data([row(1), row(3)]), {}, {}))
        gap.raw_ref.vad_probability = .8
        self.assertTrue(plan_audio_checks([gap], data([row(1), row(3)]), {}, {}))
        rs = [row(1)]
        report = scan_subtitles(rs, language=LANG, client=fake(
            lambda **kw: response(dict(id=1, kind="homophone", reason="近音"))))
        item, = semantic_items(report, data(rs), LANG, set())
        self.assertTrue(has_relisten_evidence(item))
        self.assertFalse(plan_audio_checks([item], data(rs), {"s1": {}}, {}))
        self.assertEqual(len(plan_audio_checks([item, item], data(rs), {}, {})), 1)
        item.is_dismissed = True
        self.assertFalse(plan_audio_checks([item], data(rs), {}, {}))


class DetectionUiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ui = ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        self.addCleanup(ui.close)
        self.media = Path(self.tmp.name) / "demo.wav"
        self.media.write_bytes(b"fixture")
        ui.workspace.subtitle_path = str(self.media.with_suffix(".srt"))
        ui.workspace.audition_media_path = str(self.media)
        ui.workspace.target_language = LANG
        ui.model.update_all(data([row(1, "ハナさん", "小花"), row(2, "四回", "五次")]))
        ui._refresh_queue()

    def test_one_click_qwen_only_no_edits_cache_and_usage(self):
        ui = self.ui
        orig = deepcopy(ui.model._data)
        create = lambda **kwargs: response(dict(id=1, kind="homophone", reason="人名读音"))
        config = NS(base_url="http://localhost:1234/v1", api_key="", llm_model="mock", thread_num=1)
        def decode(media, rows, config, **opts):
            return [MultiPassRowResult(*r, candidates=[MultiPassCandidate("花さん", ["千问快听"])]) for r in rows]
        with (patch("app.view.subtitle_review_interface.TaskFactory.create_subtitle_task",
                    return_value=NS(subtitle_config=config)),
              patch("app.view.subtitle_review_interface.TaskFactory.create_transcribe_task",
                    return_value=NS(transcribe_config=object())),
              patch.object(ui, "_resolve_audition_media", return_value=str(self.media)),
              patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=None),
              patch("app.core.subtitle_processor.semantic_review.OpenAI", return_value=fake(create)),
              patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", side_effect=decode) as qwen,
              patch("app.thread.review_threads.score_relisten_results") as score):
            ui.scan_listen_btn.click()
            self.assertTrue(ui._local_worker.wait(10000))
            application.processEvents()
            self.assertIsNotNone(ui._local_worker)
            self.assertTrue(ui._local_worker.wait(10000))
            application.processEvents()
            self.assertFalse(ui.is_processing)
            self.assertIsNone(ui._local_worker)
            self.assertEqual([r[0] for r in qwen.call_args.args[1]], [0])
            self.assertTrue(qwen.call_args.kwargs["qwen_only"])
            self.assertFalse(qwen.call_args.kwargs["include_wide"])
            self.assertFalse(qwen.call_args.kwargs["include_merged"])
            self.assertEqual(ui.workspace.semantic_report.input_tokens, 137)
            self.assertIsNotNone(ui._resolve_multipass_for_row(0))
            ui.scan_listen_btn.click()
            self.assertTrue(ui._local_worker.wait(10000))
            application.processEvents()
            self.assertIsNone(ui._local_worker)
            self.assertEqual(qwen.call_count, 1)
            self.assertEqual(ui.workspace.semantic_report.requests, 0)
            score.assert_not_called()
        self.assertEqual(ui.model._data, orig)

    def test_stale_audio_and_rows_do_not_enter_cache(self):
        ui = self.ui
        sig = ui.project_service.relisten_audio_signature(str(self.media))
        worker = NS(detection_source=(str(self.media), sig, deepcopy(ui.workspace.active_project_context)),
                    subtitle_rows=deepcopy(ui.model._data), target_language=ui._agent_target_language())
        with patch.object(ui.project_service, "save_relisten_results") as save:
            with patch.object(ui.project_service, "relisten_audio_signature", return_value=("changed",)):
                ui._accept_detection_results(worker, [])
            ui.model._data["1"]["translated_subtitle"] = "已编辑"
            ui._accept_detection_results(worker, [])
            save.assert_not_called()

    def test_no_audio_or_cancel_never_starts_worker(self):
        ui = self.ui
        ui.workspace.semantic_report = scan_subtitles(
            list(ui.model._data.values()), language=LANG, context=ui.workspace.active_project_context,
            client=fake(lambda **kw: response(dict(id=1, kind="homophone", reason="疑似错听"))))
        with (patch.object(ui, "_start_local_worker") as start,
              patch.object(ui, "_resolve_audition_media", return_value=None),
              patch.object(ui.task_progress, "fail") as fail):
            ui._start_detection_listen("partial", partial=True)
            fail.assert_called_once()
            start.assert_not_called()
        with (patch.object(ui, "_finish_local_worker", return_value=False),
              patch.object(ui, "_start_detection_listen") as auto):
            ui._on_semantic_finished(ui.workspace.semantic_report)
            auto.assert_not_called()

    def test_name_group_dismissal_also_removes_delivery_duplicate(self):
        from app.components.review_delivery_filters import delivery_groups
        ui = self.ui
        rows = [row(1, "上木玲、27歳"), row(2, "神木麗、27歳")]
        ui.model.update_all(data(rows))
        ui.workspace.semantic_report = scan_subtitles(rows, language=LANG, client=fake(),
                                                       context=ui.workspace.active_project_context)
        ui._refresh_queue()
        _, groups = delivery_groups(ui)
        item, = groups["delivery_names"]
        self.assertEqual(item.related_rows, (1,))
        ui.review_service.dismiss_review_items([item.dismissal_key])
        ui._refresh_queue()
        self.assertFalse(delivery_groups(ui)[1]["delivery_names"])

    def test_reopen_project_keeps_group_evidence_and_audit_without_new_ai_calls(self):
        from app.components.subtitle_table_model import SubtitleTableModel
        from app.core.subtitle_workspace import SubtitleWorkspace

        path = Path(self.tmp.name) / "reopen.srt"
        path.write_text("1\n00:00:01,500 --> 00:00:02,600\n田中さんの兄です\n", encoding="utf8")

        def reopen():
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.project_service.load_subtitle_project(str(path), target_language=LANG)
            return ws

        ws = reopen()
        ws.model.update_all(data([row(1, "田中さんの兄です", "田中先生的哥哥"),
                                  row(2, "田中さんの兄は元気", "田中先生的弟弟身体很好"),
                                  row(3, "上木玲、27歳", "上木玲，27岁"),
                                  row(4, "神木麗、27歳", "神木丽，27岁"),
                                  row(5, "おはよう", "早上好")]))
        ws.semantic_report = scan_subtitles(list(ws.model._data.values()), language=LANG, client=fake(),
                                            context=ws.active_project_context)
        ws.review_audit[audit_key(ws.model._data["5"], LANG)] = "missed"
        ws.review_metadata_dirty = True
        self.assertTrue(ws.project_service.save_review_draft())
        restored = reopen()
        self.assertEqual(restored.review_audit, ws.review_audit)
        items = restored.review_service.build_queue()
        self.assertTrue(any(it.item_id.startswith("heur-audit:") and it.row_index == 4 for it in items))
        self.assertEqual({it.row_index: it.related_rows for it in items if it.source == "semantic"},
                         {0: (1,), 2: (3,)})
        report = scan_subtitles(list(restored.model._data.values()), language=LANG,
                                client=fake(lambda **kw: self.fail("unexpected rescan")),
                                previous=restored.semantic_report, context=restored.active_project_context)
        self.assertEqual((report.cache_hits, report.requests), (5, 0))

    def test_audit_feedback_roundtrip(self):
        ui = self.ui
        ws = ui.workspace
        ui._set_queue_filter("delivery_sample")
        ui.queue_table.selectRow(0)
        action = next(a for a in ui._detail_more_menu.actions() if "抽查发现" in a.text())
        action.trigger()
        self.assertEqual(list(ws.review_audit.values()), ["missed"])
        snap = ui.review_service.review_snapshot()
        ws.review_audit.clear()
        ui.review_service.restore_review_snapshot(snap)
        alerts = [it for it in ui.review_service.build_queue() if it.item_id.startswith("heur-audit:")]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].priority, PRIORITY_HIGH)
        idx = alerts[0].row_index
        self.assertNotIn(idx, dict(audit_sample(ui.model._data, [], ws.review_audit, LANG)))
        self.assertEqual(alerts[0].item_id, audit_key(ui.model._data[str(idx+1)], LANG))
        ui.model._data[str(idx+1)]["translated_subtitle"] = "改动"
        self.assertFalse([it for it in ui.review_service.build_queue() if it.item_id.startswith("heur-audit:")])
