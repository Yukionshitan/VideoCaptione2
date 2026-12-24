"""End-to-end semantic screening with local fixtures and no paid requests."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtCore import QCoreApplication, QEvent, Qt
from PyQt5.QtWidgets import QApplication

from app.core.bk_asr.asr_data import ASRData  # noqa: F401
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.components.subtitle_edit_controls import confirm_subtitle_output, output_review_summary
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate, MultiPassRowResult, apply_multipass_context_ranking, relisten_span_key,
)
from app.core.subtitle_processor.agent_reviewer import (
    AgentDecision, AgentDecisionBundle, apply_agent_decisions_to_model_data,
    export_agent_review_pack, run_agent_cli_chunked, select_agent_review_items, validate_agent_manifest_items,
)
from app.core.subtitle_processor.rate_limit import FatalAPIError
from app.core.subtitle_processor.review_policy import PRIORITY_HIGH, PRIORITY_LOW
from app.core.subtitle_processor.review_queue import build_review_queue
from app.core.subtitle_processor.semantic_review import (
    original_dialogue, restore_semantic_report, scan_subtitles, semantic_items, serialize_semantic_report,
)
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry, GlossaryEntry, ProjectTranslationContext, review_context_hash,
)
from app.view.subtitle_review_interface import SubtitleReviewInterface

LANG = "简体中文"


def row(n, src="お待たせ", tr="久等了", **kw):
    return dict(segment_id=f"s{n}", original_subtitle=src, translated_subtitle=tr,
                start_time=n * 1000, end_time=(n + 1) * 1000, **kw)


def response(issues):
    text = json.dumps({"issues": issues}, ensure_ascii=False)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])


def client(create=lambda **kw: response([])):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class SemanticTests(unittest.TestCase):
    def test_all_743_active_rows_scan_once_with_context_including_frozen(self):
        rows = [row(n, review_status="frozen") for n in range(744)]
        rows[1] = row(1, "不要发送", review_status="ignored")
        before = deepcopy(rows)
        requests = []

        def create(**kwargs):
            request = json.loads(kwargs["messages"][1]["content"])
            self.assertNotIn("不要发送", str(request))
            requests.append(request)
            return response([dict(id=request["rows"][0][0], kind="homophone", reason="承接上句时含义矛盾")])

        report = scan_subtitles(rows, language=LANG, client=client(create))
        self.assertEqual((report.total, report.scanned, report.warning), (743, 743, ""))
        self.assertEqual([r[0] for b in requests for r in b["rows"]], [i for i in range(1, 745) if i != 2])
        self.assertEqual(requests[0]["after"], requests[1]["rows"][:3])
        self.assertEqual(requests[1]["before"], requests[0]["rows"][-3:])
        self.assertEqual(rows, before)
        data = dict(enumerate(rows))
        items = semantic_items(report, data, LANG, set())
        self.assertEqual(len(items), 8)
        self.assertIn("受保护", items[0].plain_reason)
        self.assertTrue(semantic_items(report, data, LANG, {items[0].dismissal_key})[0].is_dismissed)
        self.assertFalse(semantic_items(report, data, "English", set()))
        rows[0]["translated_subtitle"] = "手动改译"
        self.assertEqual(len(semantic_items(report, data, LANG, set())), 7)
        self.assertFalse(semantic_items(report, data, LANG, set())[0].is_dismissed)

    def test_rare_terms_kana_and_exemptions(self):
        context = ProjectTranslationContext(
            "demo", target_language=LANG,
            glossary=[
                GlossaryEntry("サリ", "沙莉", category="人名"),
                GlossaryEntry("柔道", "柔道", status="model_suggested"),
                GlossaryEntry("挨拶", "招呼", status="model_suggested"),
                GlossaryEntry("カメラ", "カメラ"),
                GlossaryEntry("地域", "本地", status="rejected"),
                GlossaryEntry("作業", "工作", status="model_suggested", enabled=False),
            ], do_not_translate=[DoNotTranslateEntry("ココ")],
        )
        rows = [row(0, "サリさん", "沙莉さん"), row(1, "柔道", "柔道", corrected_text="他"),
                row(2, "地域作業ココ", "本地工作ココ"), row(3, "カメラ", "カメラ"),
                row(4, "サリ", "サリ", review_status="ignored")]
        rows += [row(i, "挨拶", "打招呼") for i in range(5, 9)]
        report = scan_subtitles(rows, language=LANG, context=context, client=client())
        self.assertEqual([f.segment_id for f in report.findings], ["s0", "s1"])
        self.assertIn("低频人名", report.findings[0].title)
        self.assertIn("假名残留", report.findings[0].title)
        self.assertIn("待确认术语", report.findings[1].title)
        self.assertFalse(scan_subtitles(rows, language="日本語", client=client()).findings)

    def test_partial_invalid_response_keeps_local_findings_and_cancellation_propagates(self):
        rows = [row(i) for i in range(201)]
        rows[100]["translated_subtitle"] = "まだ"

        def create(**kwargs):
            data = json.loads(kwargs["messages"][1]["content"])
            if data["rows"][0][0] == 101:
                return response([dict(id=100, kind="context", reason="前一批越界")])
            if data["rows"][0][0] == 201:
                return response([dict(id=201, kind="name", reason="称呼存疑")])
            return response([dict(id=2, kind="context", reason="前后矛盾")])

        report = scan_subtitles(rows, language=LANG, client=client(create))
        self.assertEqual((report.scanned, report.total), (101, 201))
        self.assertTrue(report.warning)
        self.assertEqual([f.segment_id for f in report.findings], ["s1", "s100", "s200"])
        stop = threading.Event()
        stop.set()
        with self.assertRaisesRegex(RuntimeError, "取消"):
            scan_subtitles(rows, language=LANG, stop_event=stop, client=client())

    def test_long_dialogue_ahead_of_short_model_consensus_but_requires_audition(self):
        text = "そろそろ帰る時間ですよ"
        mp = MultiPassRowResult(0, "1", 0, 28310, "元の認識", candidates=[
            MultiPassCandidate("あ", ["Qwen", "Qwen 增强"], fit="good"),
            MultiPassCandidate(text, ["Whisper"], fit="possible"),
        ], recommended_text="あ")
        ranked = apply_multipass_context_ranking(mp)
        self.assertEqual((ranked.recommended_text, ranked.candidates[0].text), (text, text))
        self.assertTrue(ranked.needs_audition)
        self.assertFalse(apply_multipass_context_ranking(replace(mp, stale_scoring=True)).recommended_text)
        self.assertNotEqual(apply_multipass_context_ranking(replace(mp, end_ms=1500)).candidates[0].text, text)
        r = row(0, "あ", "啊", original_asr_text=mp.current_text)
        r["end_time"] = mp.end_ms
        key = "multipass|" + relisten_span_key(0, mp.end_ms, mp.current_text)
        self.assertEqual(original_dialogue(r, {key: ranked}), text)
        self.assertFalse(original_dialogue(r, {key: replace(ranked, start_ms=42)}))
        self.assertFalse(original_dialogue(r, {key: replace(ranked, is_merged=True)}))
        self.assertFalse(original_dialogue(r, {key: replace(ranked, decode_succeeded=False)}))
        report = scan_subtitles([r], language=LANG, client=client(), readings={0: text})
        self.assertEqual(report.findings[0].reading, text)
        self.assertIn("长段短句", report.findings[0].title)

    def test_missing_audio_unheard_and_changed_rows_are_never_auto_applied(self):
        r = row(1, tr="待って", translation_note="独立提示", corrected_text="別案")
        data = {"1": r}
        report = scan_subtitles([r], language=LANG, client=client())
        items = semantic_items(report, data, LANG, set())
        pack, _ = select_agent_review_items(data, items)
        item = pack[0]
        dec = AgentDecision(item.item_id, "replace", "high", new_translation="等一下")
        bundle = AgentDecisionBundle([dec], audio_listened=True)
        for heard, clip in [(True, ""), (False, "clips/a.wav")]:
            item.audio_clip = clip
            result, _, _, summary = apply_agent_decisions_to_model_data(data, pack, replace(bundle, audio_listened=heard))
            self.assertEqual(result, data)
            self.assertFalse(summary.advisories[item.item_id]["adoptable"])
        kept, _, _, summary = apply_agent_decisions_to_model_data(
            data, pack, replace(bundle, decisions=[replace(dec, action="keep", new_translation="")]))
        self.assertEqual(kept, data)
        self.assertEqual(summary.applied_keep, 1)
        r["end_time"] += 100
        changed, _, _, summary = apply_agent_decisions_to_model_data(data, pack, bundle)
        self.assertEqual(changed, data)
        self.assertEqual(summary.skipped_stale, 1)

    def test_one_unheard_cli_chunk_cannot_certify_the_whole_batch(self):
        pack = SimpleNamespace(items=["a", "b"], batch_id="batch")
        parts = [AgentDecisionBundle([AgentDecision(n, "keep", "high")], audio_listened=heard)
                 for n, heard in zip(pack.items, [True, False])]
        with (patch("app.core.subtitle_processor.agent_reviewer.build_chunk_subpack"),
              patch("app.core.subtitle_processor.agent_reviewer.run_agent_cli", side_effect=parts)):
            result = run_agent_cli_chunked("agy", pack, chunk_size=1)
        self.assertFalse(result.audio_listened)
        self.assertEqual(len(result.decisions), 2)

    def test_imported_chinese_translation_must_resolve_unprotected_kana(self):
        data = {"1": row(1, "サリさん", "沙莉さん")}
        report = scan_subtitles(list(data.values()), language=LANG, client=client())
        pack, _ = select_agent_review_items(data, semantic_items(report, data, LANG, set()))
        pack[0].audio_clip = "clips/1.wav"
        iid = pack[0].item_id
        decision = AgentDecision(iid, "replace", "high", new_translation="サリ小姐")
        bundle = AgentDecisionBundle([decision], audio_listened=True)
        result, _, _, summary = apply_agent_decisions_to_model_data(data, pack, bundle, target_language=LANG)
        self.assertEqual(result, data)
        self.assertIn("假名", summary.advisories[iid]["reason"])
        self.assertFalse(summary.advisories[iid]["adoptable"])
        ctx = ProjectTranslationContext("demo", do_not_translate=[DoNotTranslateEntry("サリ")])
        result, _, _, summary = apply_agent_decisions_to_model_data(
            data, pack, bundle, target_language=LANG, project_context=ctx)
        self.assertEqual(result["1"]["translated_subtitle"], "サリ小姐")
        self.assertEqual(summary.applied_replace, 1)

    def _review_package(self, *, frozen=False, correction=""):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        self.addCleanup(ui.close)
        media, sub = root / "demo.wav", root / "demo.srt"
        sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nハナです\n", encoding="utf-8")
        with wave.open(str(media), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(4 * 32000))
        ws = ui.workspace
        ws.subtitle_path, ws.audition_media_path, ws.target_language = str(sub), str(media), LANG
        ws.active_project_context = ProjectTranslationContext("demo", background="介绍花草")
        ui.model.update_all({"1": row(1, "ハナです", "花", corrected_text=correction,
                                      review_status="frozen" if frozen else "pending")})
        ws.semantic_report = scan_subtitles(
            list(ui.model._data.values()), language=LANG, context=ws.active_project_context,
            client=client(lambda **kw: response([dict(id=1, kind="name", reason="确认是否为人名")])),
        )
        ui._refresh_queue()
        pack = export_agent_review_pack(**ui._prepare_agent_export(semantic_only=True), pack_dir=root)
        decision = AgentDecision(pack.items[0].item_id, "replace", "high", new_translation="小花", reason="听音确认")
        pack.decisions_path.write_text(json.dumps(dict(
            schema_version=2, batch_id=pack.batch_id, agent_name="offline", audio_listened=True,
            decisions=[decision.to_dict()],
        )), encoding="utf-8")
        return ui, pack, decision

    def test_semantic_import_requires_live_finding_and_unchanged_context(self):
        ui, pack, _ = self._review_package()
        ws = ui.workspace
        original = ws.semantic_report
        ws.active_project_context.background = "介绍人物"
        # Even the combined tab may still show the old queue before its next repaint.
        with patch("app.view.subtitle_review_interface.InfoBar"):
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")
            ws.semantic_report = scan_subtitles(
                list(ui.model._data.values()), language=LANG, context=ws.active_project_context,
                client=client(lambda **kw: response([dict(id=1, kind="name", reason="确认是否为人名")])),
            )
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")
            ws.active_project_context.background = "介绍花草"
            ws.semantic_report = replace(original, findings=())
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")
            ws.semantic_report = original
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "小花")

    def test_import_refreshes_export_coverage_guide_and_undo(self):
        ui, pack, _ = self._review_package()
        ws = ui.workspace
        original = ws.semantic_report
        with patch("app.view.subtitle_review_interface.InfoBar"):
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
        summary = output_review_summary(ui)
        self.assertEqual((summary.covered, summary.total, summary.risks), (1, 1, ()))
        self.assertFalse(ui._semantic_incomplete())
        self.assertNotIn("复核包已导出", ui.guide_step2_label.text())
        self.assertFalse(ui.semantic_export_action.isEnabled())
        saved = serialize_semantic_report(ws.semantic_report)
        rows = list(ui.model._data.values())
        self.assertIsNone(restore_semantic_report(saved, rows, "英语", ws.active_project_context))
        self.assertIsNone(restore_semantic_report(saved, rows, LANG, None))
        self.assertIsNone(restore_semantic_report(dict(saved, version="old"), rows, LANG, ws.active_project_context))
        self.assertTrue(ui.undo_last_agent_review())
        self.assertEqual(ws.semantic_report, original)
        self.assertEqual(len(output_review_summary(ui).risks), 1)
        self.assertEqual(restore_semantic_report(
            saved, ui.model._data.values(), LANG, ws.active_project_context,
        ).scanned, 0)

    def test_timed_split_requires_preview_and_undo_restores_advice(self):
        ui, pack, decision = self._review_package()
        payload = json.loads(pack.decisions_path.read_text(encoding="utf8"))
        payload["decisions"][0].update(action="needs_human", new_translation="",
                                      suggestion=dict(kind="split", cues=[[1000, 1480, "ハナ"], [1500, 2000, "です"]]))
        pack.decisions_path.write_text(json.dumps(payload), encoding="utf8")
        with patch("app.view.subtitle_review_interface.InfoBar"), patch("app.view.subtitle_review_interface.QMessageBox") as box:
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            box.return_value.exec_.return_value = box.No
            ui._preview_timed_advice(decision.item_id)
            self.assertEqual(ui.model.rowCount(), 1)
            box.return_value.exec_.return_value = box.Yes
            ui._preview_timed_advice(decision.item_id)
            self.assertEqual(ui.model.rowCount(), 2)
            self.assertFalse(ui.workspace.agent_advisories)
            self.assertTrue(ui.edit_service.undo_last_edit())
            self.assertEqual(ui.model.rowCount(), 1)
            self.assertIn(decision.item_id, ui.workspace.agent_advisories)

    def test_review_and_delivery_without_agent(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        self.addCleanup(ui.close)
        ws = ui.workspace
        ws.target_language = LANG
        with (patch.object(ui, "export_agent_review_pack") as export,
              patch.object(ui, "start_agent_cli_review") as run_cli,
              patch.object(ui, "import_agent_decisions") as load):
            ui.model.update_all({"1": row(1, "ハナです", "小花")})
            ui._refresh_queue()
            self.assertIn("可选", ui.agent_menu.title())
            self.assertIn(ui.semantic_export_action, ui.agent_menu.actions())
            self.assertIn(ui.agent_import_action, ui.agent_menu.actions())
            self.assertNotIn("Agent", ui.guide_step2_label.text())
            self.assertTrue(confirm_subtitle_output(ui, all_layouts=True))
            ws.semantic_report = scan_subtitles(
                list(ui.model._data.values()), language=LANG, context=ws.active_project_context,
                client=client(lambda **kw: response([dict(id=1, kind="name", reason="核对人名")]))
            )
            ui._refresh_queue()
            self.assertIn("批量重听", ui.guide_step2_label.text())
            self.assertNotIn("Agent", ui.guide_step2_label.text())
            self.assertFalse(ui.resume_local_action.isEnabled())
            self.assertEqual(ui._build_batch_relisten_candidates()[0][0].skip_reason, "")
            ui._set_queue_filter("semantic")
            ui.queue_table.selectRow(0)
            ui.detail_dismiss_btn.click()
            ui._refresh_queue()
            self.assertFalse(output_review_summary(ui).risks)
            self.assertTrue(confirm_subtitle_output(ui, all_layouts=True))
            self.assertFalse(ws.pending_audio_review)
            self.assertFalse(ws.review_receipts)
            export.assert_not_called()
            run_cli.assert_not_called()
            load.assert_not_called()

    def test_resume_local_review_releases_export_without_resolving_or_editing_rows(self):
        ui, pack, _ = self._review_package(correction="花です")
        ws = ui.workspace
        with patch("app.view.subtitle_review_interface.InfoBar"), patch.object(ui, "_finish_local_worker", return_value=True):
            ui._on_agent_pack_exported(pack)
            self.assertIn("等待裁决", ui._build_batch_relisten_candidates()[0][0].skip_reason)
            self.assertEqual(ui.review_service.count_bulk_adopt_skipped([0]), 1)
            ws.review_metadata_dirty = False
            ui.resume_local_action.trigger()
            self.assertFalse(ui.resume_local_action.isEnabled())
            self.assertTrue(ws.review_metadata_dirty)
            self.assertFalse(ui.review_service.review_snapshot().get("pending"))
            self.assertEqual(ui._build_batch_relisten_candidates()[0][0].skip_reason, "")
            self.assertEqual(ui.review_service.count_bulk_adopt_skipped([0]), 0)
            self.assertEqual(ui.model._data["1"]["original_subtitle"], "ハナです")
            self.assertTrue(output_review_summary(ui).risks)
            self.assertTrue(pack.decisions_path.is_file())
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "小花")

    def test_bulk_adoption_waits_for_exported_audio_and_reimport_is_idempotent(self):
        ui, pack, _ = self._review_package(correction="花です")
        service = ui.review_service
        ui.model.update_all({"1": ui.model._data["1"], "2": row(2, corrected_text="別案")})
        with patch("app.view.subtitle_review_interface.InfoBar"), patch.object(ui, "_finish_local_worker", return_value=True):
            ui._on_agent_pack_exported(pack)
            self.assertEqual(service.count_bulk_adopt_skipped([0, 1]), 1)
            ui.adopt_all_corrected_rows()
            self.assertEqual(ui.model._data["1"]["original_subtitle"], "ハナです")
            self.assertEqual(ui.model._data["2"]["original_subtitle"], "別案")
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "小花")
            self.assertFalse(ui.workspace.pending_audio_review)
            snapshot = ui.workspace.agent_undo_snapshot
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertIs(ui.workspace.agent_undo_snapshot, snapshot)
            self.assertTrue(ui.undo_last_agent_review())
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")

    def test_deliberate_edit_after_audio_export_still_wins(self):
        ui, pack, _ = self._review_package(correction="花です")
        with patch("app.view.subtitle_review_interface.InfoBar") as info, patch.object(ui, "_finish_local_worker", return_value=True):
            ui._on_agent_pack_exported(pack)
            self.assertEqual(ui.review_service.adopt_corrected_rows([0]), 1)
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertEqual(ui.model._data["1"]["original_subtitle"], "花です")
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")
            self.assertIn("导出时第 1 行", info.warning.call_args.args[1])
            self.assertTrue(ui._semantic_incomplete())

    def test_audio_review_verifier_rebinds_replacement_and_deletion_only(self):
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.target_language = LANG
        ws.active_project_context = ProjectTranslationContext("demo")
        ws.model.update_all({str(n): row(n) for n in range(1, 4)})
        evidence = [
            ASRVerificationEvidence(
                evidence_id=f"e{n}", segment_id=f"s{n}", start_ms=n * 1000, end_ms=n * 1000 + 1000,
                suspect_type="disagreement", error_category="alignment_anomaly" if n == 1 else "recognition_error",
                primary_text="お待たせ", secondary_text="待って", decision="shadow_candidate_recognition_error",
            ) for n in range(1, 4)
        ]
        ws.set_shadow_report(SimpleNamespace(evidence=evidence, audio_hash="original"))
        service = ws.review_service
        queue = [it for it in service.build_queue() if it.source == "verifier"]
        keys = {it.item_id: it.dismissal_key for it in queue}
        for item in queue:
            item.review_with_audio = True
            item.review_context_hash = review_context_hash(ws.active_project_context)
        pack, _ = select_agent_review_items(ws.model._data, queue, selected_item_ids=tuple(keys))
        for item in pack:
            item.audio_clip = "clips/test.wav"
        decisions = [AgentDecision("verifier:e1", "replace", "high", new_original="待って", new_translation="等等"),
                     AgentDecision("verifier:e2", "delete", "high"), AgentDecision("verifier:e3", "needs_human", "high")]
        result = service.apply_agent_bundle(
            [item.to_manifest_dict() for item in pack], AgentDecisionBundle(decisions, audio_listened=True),
            project_id="demo", target_language=LANG, current_alert_keys=keys,
        )
        self.assertEqual(result.summary.total_applied, 2)
        self.assertEqual(result.summary.deferred_for_human, 1)
        self.assertIsNone(ws.semantic_report)
        alerts = {it.item_id: it.is_dismissed for it in service.build_queue() if it.source == "verifier"}
        self.assertEqual(alerts, {"verifier:e1": True, "verifier:e2": True, "verifier:e3": False})
        ws.set_shadow_report(SimpleNamespace(evidence=evidence, audio_hash="new"))
        self.assertFalse(any(it.is_dismissed for it in service.build_queue()))

    def test_keep_survives_draft_and_project_reopen_without_hiding_new_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.srt"
            source.write_text("1\n00:00:01,000 --> 00:00:02,000\nハナです\n", encoding="utf-8")

            def reopen():
                ws = SubtitleWorkspace(model=SubtitleTableModel(""))
                ws.project_service.load_subtitle_project(str(source), target_language=LANG)
                return ws

            ws = reopen()
            data = ws.model._data
            data["1"].update(translated_subtitle="小花", translation_note="请试听核查")
            ws.semantic_report = scan_subtitles(
                list(data.values()), language=LANG, context=ws.active_project_context,
                client=client(lambda **kw: response([dict(id=1, kind="name", reason="确认是否为人名")])),
            )
            keys = {it.item_id: it.dismissal_key for it in ws.review_service.build_queue()}
            self.assertEqual({k.split(":")[0] for k in keys}, {"semantic", "tr-note"})
            ws.dismissed_review_ids.update(keys.values())
            ws.dirty = True
            self.assertTrue(ws.project_service.save_review_draft())
            draft = reopen()
            self.assertEqual(draft.semantic_report.scanned, 1)
            self.assertTrue(all(it.is_dismissed for it in draft.review_service.build_queue()))
            draft.project_service.save_project_subtitle(str(Path(tmp) / "review.srt"), freeze_all=True)
            saved = reopen()
            self.assertEqual(saved.semantic_report.scanned, 1)
            self.assertEqual(saved.persistent_review_dismissals, set(keys.values()))
            self.assertFalse(any(not it.is_dismissed for it in saved.review_service.build_queue()))
            saved.model._data["1"]["translation_note"] = "另一条新提示"
            self.assertEqual([it.source for it in saved.review_service.build_queue() if not it.is_dismissed],
                             ["translation"])

    def test_audio_keep_clears_only_the_confirmed_export_note(self):
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.target_language = LANG
        ws.active_project_context = ProjectTranslationContext("demo")
        ws.model.update_all({"1": row(1, translation_note="已拦截高风险校正")})
        view = SimpleNamespace(workspace=ws, model=ws.model)
        self.assertEqual(output_review_summary(view).unverified, (0,))
        item = next(it for it in ws.review_service.build_queue() if it.item_id == "tr-note:s1")
        item.review_with_audio = True
        item.review_context_hash = review_context_hash(ws.active_project_context)
        pack, _ = select_agent_review_items(ws.model._data, [item], selected_item_ids=[item.item_id])
        pack[0].audio_clip = "clips/row.wav"
        ws.review_service.apply_agent_bundle(
            [pack[0].to_manifest_dict()],
            AgentDecisionBundle([AgentDecision(item.item_id, "keep", "high")], audio_listened=True),
            project_id="demo", target_language=LANG, current_alert_keys={item.item_id: item.dismissal_key},
        )
        self.assertEqual(output_review_summary(view).unverified, ())
        self.assertTrue(ws.review_service.undo_last_agent_bundle())
        self.assertEqual(output_review_summary(view).unverified, (0,))

    def test_semantic_clips_require_hash_readable_frames_and_full_span(self):
        ui, pack, decision = self._review_package()
        item = pack.items[0]
        clip = pack.pack_dir / item.audio_clip
        valid = clip.read_bytes()
        clip.write_bytes(valid[:-2] + b"\x01\x00")
        with patch("app.view.subtitle_review_interface.InfoBar"), patch.object(ui, "_finish_local_worker", return_value=True):
            bundle = AgentDecisionBundle([decision], batch_id=pack.batch_id, audio_listened=True)
            ui._on_agent_cli_finished((pack, bundle))
            self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")
            self.assertFalse(ui.workspace.agent_advisories[item.item_id]["adoptable"])
        for mode in ("truncated", "short", "missing_digest", "valid"):
            with self.subTest(mode=mode):
                entry = item.to_manifest_dict()
                clip.write_bytes(valid)
                if mode == "truncated":
                    clip.write_bytes(valid[:-100])
                    entry["audio_sha256"] = hashlib.sha256(clip.read_bytes()).hexdigest()
                elif mode == "short":
                    with wave.open(str(clip), "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", ""))
                        wav.writeframes(bytes(4000))
                    entry["audio_sha256"] = hashlib.sha256(clip.read_bytes()).hexdigest()
                    entry["audio_metrics"] = {"clip_duration_ms": 125}
                elif mode == "missing_digest":
                    entry.pop("audio_sha256")
                validate_agent_manifest_items([entry], pack_dir=pack.pack_dir)
                self.assertEqual(bool(entry["audio_clip"]), mode == "valid")

    def test_manual_adoption_rechecks_original_pack_after_clip_change(self):
        ui, pack, _ = self._review_package(frozen=True)
        item = pack.items[0]
        with patch("app.view.subtitle_review_interface.InfoBar"):
            self.assertTrue(ui.import_agent_decisions(str(pack.decisions_path)))
            self.assertTrue(ui.workspace.agent_advisories[item.item_id]["can_unlock_adopt"])
            (pack.pack_dir / item.audio_clip).unlink()
            ui._selected_item = next(it for it in ui._all_items if it.item_id == item.item_id)
            ui._adopt_selected_agent_advisory(allow_protected=True)
        self.assertEqual(ui.model._data["1"]["translated_subtitle"], "花")
        self.assertFalse(ui.workspace.agent_advisories[item.item_id]["can_unlock_adopt"])

    def test_qt_menu_to_wav_export_import_protected_advice_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp, (
            patch("app.view.subtitle_review_interface.InfoBar.success")
        ), patch.object(QApplication, "clipboard", return_value=None):
            base = Path(tmp)
            sub = base / "demo.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nサリさん\n", encoding="utf-8")
            media = base / "demo.wav"
            with wave.open(str(media), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(16000 * 2 * 7))
            ui = SubtitleReviewInterface()
            try:
                ui.setAttribute(Qt.WA_DontShowOnScreen)
                ui.resize(700, 800)
                ui.show()
                application.processEvents()
                ui.workspace.subtitle_path = str(sub)
                ui.workspace.audition_media_path = str(media)
                ui.workspace.target_language = LANG
                ui.model.update_all({
                    "1": row(1, "サリさん", "沙莉", review_status="frozen"),
                    "2": row(2, "人参", "人参"),
                    "3": row(3, "大丈夫", "大丈夫です"),
                    "4": row(4, "挨拶", "打招呼", translation_note="另一个问题"),
                })
                def create(**kwargs):
                    self.assertEqual(kwargs["model"], "fake-model")
                    return response([dict(id=1, kind="name", reason="疑似近音假人名"),
                                     dict(id=2, kind="translation", reason="结合前文可能指胡萝卜")])
                config = SimpleNamespace(base_url="http://localhost:1234/v1", api_key="", llm_model="fake-model", thread_num=1)
                with (patch("app.view.subtitle_review_interface.TaskFactory.create_subtitle_task",
                            return_value=SimpleNamespace(subtitle_config=config)),
                      patch("app.core.subtitle_processor.semantic_review.OpenAI", return_value=client(create))):
                    ui.semantic_scan_btn.click()
                    self.assertTrue(ui._local_worker.wait(5000))
                    application.processEvents()
                self.assertEqual(ui.workspace.semantic_report.scanned, 4)
                self.assertEqual(ui._queue_filter, "semantic")
                self.assertEqual(ui.queue_table.rowCount(), 3)
                self.assertTrue(ui.semantic_export_action.isEnabled())
                self.assertTrue(ui.semantic_cli_action.isEnabled())
                ui.subtitle_table.selectAll()
                with patch.object(ui, "_resolve_audition_media", return_value=str(media)):
                    ui.semantic_export_action.trigger()
                    self.assertTrue(ui._local_worker.wait(10000))
                    application.processEvents()
                folder = Path(ui.workspace.last_agent_pack_dir)
                manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual({it["item_id"] for it in manifest["items"]}, {"semantic:s1", "semantic:s2", "semantic:s3", "tr-note:s4"})
                for it in manifest["items"]:
                    with wave.open(str(folder / it["audio_clip"])) as wav:
                        self.assertGreaterEqual(wav.getnframes(), wav.getframerate())
                (folder / "decisions.json").write_text(json.dumps(dict(
                    schema_version=2, batch_id=manifest["batch_id"], agent_name="fixture",
                    audio_listened=True, decisions=[
                        dict(item_id=f"semantic:s{i}", action="replace", new_translation=tr,
                             confidence="high", reason="测试裁决")
                        for i, tr in enumerate(["小兔", "胡萝卜", "没问题"], 1)
                    ])), encoding="utf-8")
                self.assertTrue(ui.resume_local_action.isEnabled())
                application.processEvents()
                for btn in (ui.semantic_scan_btn, ui.batch_relisten_button, ui.bulk_review_btn):
                    self.assertTrue(ui.command_bar.rect().contains(btn.geometry()))
                ui.agent_import_action.trigger()
                # The fourth (translation note) item has no decision in this partial file.
                self.assertTrue(ui.resume_local_action.isEnabled())
                self.assertEqual(ui.model._data["1"]["translated_subtitle"], "沙莉")
                self.assertFalse(ui.workspace.agent_advisories["semantic:s1"]["adoptable"])
                self.assertTrue(ui.workspace.agent_advisories["semantic:s1"]["can_unlock_adopt"])
                self.assertEqual(ui.model._data["2"]["translated_subtitle"], "胡萝卜")
                self.assertEqual(ui.model._data["3"]["translated_subtitle"], "没问题")
                with patch("app.view.subtitle_review_interface.InfoBar.info"):
                    ui.resume_local_action.trigger()
                self.assertFalse(ui.resume_local_action.isEnabled())
                self.assertIn("semantic:s1", ui.workspace.agent_advisories)
                self.assertTrue(ui.workspace.review_receipts)
                self.assertTrue(ui.undo_last_agent_review())
                self.assertFalse(ui.workspace.pending_audio_review)
                self.assertEqual(ui.model._data["2"]["translated_subtitle"], "人参")
                self.assertEqual(ui.model._data["3"]["translated_subtitle"], "大丈夫です")
                self.assertEqual(ui.queue_table.rowCount(), 3)
                lost = next(it for it in manifest["items"] if it["item_id"] == "semantic:s2")
                (folder / lost["audio_clip"]).unlink()
                self.assertTrue(ui.import_agent_decisions())
                self.assertEqual(ui.model._data["2"]["translated_subtitle"], "人参")
                self.assertFalse(ui.workspace.agent_advisories["semantic:s2"]["adoptable"])
                self.assertFalse(ui.workspace.agent_advisories["semantic:s2"]["can_unlock_adopt"])
                self.assertEqual(ui.model._data["3"]["translated_subtitle"], "没问题")
                # Explicit manual unlock adoption on frozen row s1 succeeds and supports 1-click undo.
                ui._selected_item = next(it for it in ui._all_items if it.item_id == "semantic:s1")
                ui._adopt_selected_agent_advisory(allow_protected=False)
                self.assertEqual(ui.model._data["1"]["translated_subtitle"], "沙莉")
                ui._adopt_selected_agent_advisory(allow_protected=True)
                self.assertEqual(ui.model._data["1"]["translated_subtitle"], "小兔")
                self.assertTrue(ui.undo_last_agent_review())
                self.assertEqual(ui.model._data["1"]["translated_subtitle"], "沙莉")
            finally:
                ui.close()
                ui.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
                application.processEvents()

    def test_semantic_scan_strips_think_keeps_romaji_leak_stage_tags_and_fatal_error(self):
        rows = [
            row(0, "笑い声", "笑声"),
            row(1, "ううううう、よいち", "呜呜呜呜呜，Yoichi"),
            row(2, "カメラ", "カメラ"),
        ]
        ctx = ProjectTranslationContext(
            "demo", target_language=LANG,
            glossary=[GlossaryEntry("カメラ", "カメラ")],
        )

        def create(**kwargs):
            self.assertEqual(kwargs.get("temperature"), 0.1)
            body = "<think>analyze</think>\n```json\n" + json.dumps({
                "issues": [
                    {"id": 2, "kind": "kana", "reason": "译文残留罗马音 Yoichi"},
                    {"id": 3, "kind": "kana", "reason": "误报已确认豁免术语"},
                ]
            }, ensure_ascii=False) + "\n```"
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")])

        report = scan_subtitles(rows, language=LANG, context=ctx, client=client(create))
        by_sid = {f.segment_id: f for f in report.findings}
        self.assertIn("s0", by_sid)
        self.assertIn("非对白标签", by_sid["s0"].title)
        self.assertIn("s1", by_sid)
        self.assertIn("源语残留", by_sid["s1"].title)
        self.assertNotIn("s2", by_sid)

        def fail_fatal(**kwargs):
            raise FatalAPIError("LLM 请求失败（HTTP 401，API Key 无效）", status_code=401)

        fatal_report = scan_subtitles(rows, language=LANG, context=ctx, client=client(fail_fatal))
        self.assertIn("401", fatal_report.warning)
        self.assertIn("s0", {f.segment_id for f in fatal_report.findings})

    def test_stage_direction_tag_is_risky_and_prolonged_mark_blocks_reusable_gloss(self):
        mp = MultiPassRowResult(
            0, "1", 0, 7200, "おやすみなさい",
            candidates=[
                MultiPassCandidate("笑い声", ["常规原声·Whisper", "轻声增强·Whisper"], fit="good", chinese_gloss="笑声"),
            ],
            recommended_text="笑い声",
        )
        ranked = apply_multipass_context_ranking(mp)
        self.assertTrue(ranked.candidates[0].risky)
        self.assertEqual(ranked.candidates[0].reusable_gloss, "")
        self.assertEqual(ranked.recommended_text, "")
        self.assertTrue(ranked.needs_audition)
        prolonged = MultiPassCandidate("すごい", ["常规原声·Qwen"], fit="good", chinese_gloss="好厉害ー")
        self.assertEqual(prolonged.reusable_gloss, "")

    def test_single_row_retranslate_retries_on_kana_leak_and_respects_dnt(self):
        t = OpenAITranslator(
            thread_num=1, batch_num=2, target_language=LANG, model="test-model",
            use_cache=False, base_url="https://unit.invalid/v1", api_key="mock-key",
        )
        replies = [
            "希望能用巨大的肉棒把人家堵上呢ピョン",
            "希望能用大肉棒帮人家堵上呀",
        ]
        prompts = []

        def fake_invoke(prompt, send_text, reference=None, metric_field="single_requests"):
            prompts.append(prompt)
            return replies.pop(0), "stop"

        with patch.object(t, "_invoke_api", side_effect=fake_invoke):
            out = t._translate_single("デカチンポで蓋してほしいピョン。", [], [])
        self.assertEqual(out, "希望能用大肉棒帮人家堵上呀")
        self.assertEqual(len(prompts), 2)
        self.assertIn("假名", prompts[1])

        # DNT-protected kana stays untouched on first pass without extra retry.
        t_dnt = OpenAITranslator(
            thread_num=1, batch_num=2, target_language=LANG, model="test-model",
            use_cache=False, base_url="https://unit.invalid/v1", api_key="mock-key",
            do_not_translate_rules=[DoNotTranslateEntry("ピョン")],
        )
        dnt_calls = []

        def fake_invoke_dnt(prompt, send_text, reference=None, metric_field="single_requests"):
            dnt_calls.append(send_text)
            return send_text.replace("デカチンポで蓋してほしい", "请帮人家堵上"), "stop"

        with patch.object(t_dnt, "_invoke_api", side_effect=fake_invoke_dnt):
            out_dnt = t_dnt._translate_single("デカチンポで蓋してほしいピョン。", [], [])
        self.assertIn("ピョン", out_dnt)
        self.assertEqual(len(dnt_calls), 1)

    def test_short_backchannel_repetition_notes_demoted_to_low_priority(self):
        model_data = {
            "1": row(1, "うん", "嗯", translation_note="连续重复 5 次，疑似语音识别幻觉/循环，建议试听原声或点击「重听」重新识别"),
            "2": row(2, "あはっ", "啊哈", translation_note="连续重复 4 次，疑似语音识别幻觉/循环，建议试听原声或点击「重听」重新识别"),
            "3": row(3, "もっとついてよ", "请再多跟紧一点", translation_note="连续重复 3 次，疑似语音识别幻觉/循环，建议试听原声或点击「重听」重新识别"),
            "4": dict(row(4, "うん", "嗯", translation_note="连续重复 5 次，疑似语音识别幻觉/循环，建议试听原声或点击「重听」重新识别"), end_time=10000),
        }
        items = {it.segment_id: it for it in build_review_queue(model_data)}
        self.assertEqual(items["s1"].priority, PRIORITY_LOW)
        self.assertEqual(items["s2"].priority, PRIORITY_LOW)
        self.assertEqual(items["s3"].priority, PRIORITY_HIGH)
        self.assertEqual(items["s4"].priority, PRIORITY_HIGH)


if __name__ == "__main__":
    unittest.main()
