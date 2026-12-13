"""Regression cases for partial translation and source triage."""
import json
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application  # noqa: F401
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.entities import SubtitleConfig, TranslatorServiceEnum
from app.core.bk_asr.asr_data import compute_basis_text_hash
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.review_policy import filter_review_items
from app.core.subtitle_processor.review_assistant import build_review_queue
from app.core.subtitle_processor.translation_alignment import TranslationRow, assess_sequence_risks, make_translation_row
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.subtitle_workspace import SubtitleWorkspace
from app.thread.retranslate_rows_thread import RetranslateRowsThread
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface


def rows():
    return {
        str(i): dict(start_time=i*1500, end_time=i*1500+1200, segment_id=f"s{i}",
                     original_subtitle="もう一度", translated_subtitle="", review_status="pending")
        for i in range(1, 4)
    }


def signal(kind, code, ident="one"):
    return ASRVerificationEvidence(
        evidence_id=ident, segment_id="s1", start_ms=1510, end_ms=1900,
        suspect_type=kind, error_category="recognition_error" if kind == "weak_speech" else "alignment_anomaly",
        primary_text="もう一度", reason_codes=[code],
    )


class RecoveryTriageTests(unittest.TestCase):
    def test_project_glossary_survives_translation_page_load_and_uses_current_project_only(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "clip.raw.srt"
            other = Path(folder) / "other.raw.srt"
            for path in (source, other):
                path.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは。\n", encoding="utf-8")
            state, path = ProjectTranslationState.load(str(source))
            state.auto_glossary_prompt = "【自动术语表】\n夕陽 -> 夕阳"
            state.target_language = "简体中文"
            state.save(path)
            page = SubtitleInterface()
            self.addCleanup(page.close)
            ws = page.workspace
            ws.project_service.load_subtitle_project(str(source))
            ws.model._data["1"]["translation_note"] = "翻译失败已跳过：HTTP 503"
            worker = RetranslateRowsThread.for_workspace(ws, [0], None, resume_keys={"1"})
            self.assertEqual(worker.custom_prompt_text.count(state.auto_glossary_prompt), 1)
            ws.project_service.load_subtitle_project(str(other))
            self.assertNotIn(state.auto_glossary_prompt, ws.custom_prompt_text)
            self.assertFalse(worker.apply_result(ws, "1", "你好"))

    def test_fill_commits_pending_translation_before_deciding_which_rows_are_empty(self):
        for page_cls in (SubtitleInterface, SubtitleReviewInterface):
            with self.subTest(page=page_cls.__name__):
                data = rows()
                data["1"]["translation_note"] = "翻译失败已跳过：HTTP 503"
                data["2"]["translated_subtitle"] = data["3"]["translated_subtitle"] = "再来一次"
                page = page_cls(workspace=SubtitleWorkspace(model=SubtitleTableModel(data)))
                self.addCleanup(page.close)
                with patch.object(page, "_commit_subtitle_editor", side_effect=lambda: data["1"].update(
                    translated_subtitle="人工定稿", review_status="frozen",
                )), patch.object(page, "retranslate_selected_rows") as launch:
                    page.retranslate_untranslated_rows()
                    launch.assert_not_called()

    def test_rejected_correction_cannot_reappear_from_a_late_failed_row_retry(self):
        data = rows()
        data["1"]["translation_note"] = "翻译失败已跳过：HTTP 429"
        ws = SubtitleWorkspace(model=SubtitleTableModel(data))
        worker = RetranslateRowsThread.for_workspace(ws, [0], None, resume_keys={"1"})
        data["1"]["correction_decision"] = "rejected"
        self.assertFalse(worker.apply_result(ws, "1", "已过时"))
        data["1"].update(corrected_text="もう一回", correction_decision="pending")
        self.assertEqual(ws.model.reject_corrected_text([0]), (1, 0))
        self.assertFalse(ws.model.translation_resume_keys([0]))
        self.assertEqual(data["1"]["edit_origin"], "user_requested")

    def test_ignored_row_does_not_start_translation(self):
        data = rows()
        data["2"].update(review_status="ignored", translated_subtitle="再一次")
        self.assertEqual(build_review_queue(data), [])
        data["1"].update(source_gap_id="missing-1")
        self.assertEqual([i.item_id for i in build_review_queue(data)], ["tr-empty:s1"])

    def test_pending_or_failed_translation_is_not_an_asr_vote(self):
        data = rows()
        data["3"]["translated_subtitle"] = "再一次"
        shadow = SimpleNamespace(evidence=[signal("weak_speech", "low_mean_word_probability")])
        reason = "翻译失败已跳过：HTTP 429"
        for note, errors in [("", {}), (reason, {}), (reason, {"1": {"stage": "translate", "reason": reason}})]:
            data["1"]["translation_note"] = note
            items = build_review_queue(data, shadow_report=shadow, row_errors=errors)
            row = [it for it in items if it.row_index == 0]
            self.assertEqual(len(row), 2)
            self.assertEqual({it.source: it.priority for it in row}, {"translation": "high", "verifier": "medium"})
            self.assertFalse(any("多维确认" in badge for it in row for badge in it.meta_badges))

    def test_real_fused_timing_alert_plays_row_and_does_not_say_low_risk(self):
        shadow = SimpleNamespace(evidence=[
            signal("alignment_anomaly", "collapsed_word_timing"),
            signal("alignment_anomaly", "low_confidence_word_cluster", "two"),
        ])
        item, = build_review_queue(rows(), shadow_report=shadow)
        self.assertEqual(item.priority, "high")
        self.assertNotIn("低风险", item.title)
        self.assertEqual((item.start_ms, item.end_ms), (1500, 2700))

    def test_source_warnings_survive_but_cleared_and_superseded_warnings_do_not_return(self):
        data = rows()
        note = assess_sequence_risks(list(data.values()))[0][0].message
        for row in data.values():
            row["translation_note"] = "翻译失败已跳过：HTTP 429\n" + note
        ws = SubtitleWorkspace(model=SubtitleTableModel(data))
        worker = RetranslateRowsThread(
            [0, 1], deepcopy(data), SubtitleConfig(target_language="简体中文"),
            project_generation=ws.project_generation, write_guards=ws.capture_write_guards([0, 1]),
        )
        data["2"].pop("translation_note")
        self.assertTrue(worker.apply_result(ws, "1", "再一次"))
        self.assertTrue(worker.apply_result(ws, "2", "再一次"))
        self.assertEqual(data["1"].get("translation_note"), note)
        self.assertFalse(data["2"].get("translation_note"))
        self.assertIn("429", data["3"]["translation_note"])

    def test_bulk_fill_restores_proposals_only_for_unedited_failed_rows(self):
        data = rows()
        data["1"].update(original_subtitle="明日は雨でしょ。", translation_note="翻译失败已跳过：HTTP 503", edit_origin="llm")
        data["2"].update(original_subtitle="はい。", translation_note="翻译失败已跳过：HTTP 429", edit_origin="user_edited")
        data["3"].update(translated_subtitle="再一次")
        ws = SubtitleWorkspace(model=SubtitleTableModel(data))
        cfg = SubtitleConfig(
            target_language="简体中文", use_cache=True, translator_service=TranslatorServiceEnum.OPENAI,
            base_url="https://resume.example.test/v1", api_key="test-key", thread_num=1,
        )
        resume = ws.model.translation_resume_keys([0, 1])
        self.assertEqual(resume, {"1"})
        worker = RetranslateRowsThread(
            [0, 1], deepcopy(data), cfg, project_generation=ws.project_generation,
            write_guards=ws.capture_write_guards([0, 1]), resume_keys=resume,
        )
        results, errors, calls = [], [], []
        worker.error.connect(errors.append)
        worker.row_updated.connect(lambda key, text: results.append(worker.apply_result(ws, key, text)))

        def send(translator, prompt, content, **kwargs):
            payload = json.loads(content)
            calls.append((translator.source_is_final, translator.use_cache, payload))
            item, = payload["targets"]
            reply = dict(id=item["id"], corrected_text=None if translator.source_is_final else "明日は雨でしょう。",
                         translation="是的。" if translator.source_is_final else "明天会下雨吧。")
            message = SimpleNamespace(content=json.dumps({"items": [reply]}, ensure_ascii=False))
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        with patch("app.core.subtitle_processor.translate.OpenAI"), patch.object(OpenAITranslator, "_call_api", send):
            worker.run()
            application.processEvents()
        self.assertEqual(errors, [])
        self.assertEqual(results, [True, True])
        self.assertEqual([call[:2] for call in calls], [(False, True), (True, False)])
        self.assertEqual(calls[0][2]["after"][0]["src"], "はい。")
        self.assertEqual(data["1"]["original_subtitle"], "明日は雨でしょ。")
        self.assertEqual(data["1"]["corrected_text"], "明日は雨でしょう。")
        self.assertEqual(data["1"]["basis_text_hash"], compute_basis_text_hash("明日は雨でしょう。"))
        self.assertEqual(data["1"]["translation_basis"], "proposed_correction")
        self.assertFalse(data["2"].get("corrected_text"))
        self.assertEqual(data["2"]["edit_origin"], "user_edited")
        self.assertEqual(data["3"]["translated_subtitle"], "再一次")

    def test_all_failed_rows_remain_fillable_but_no_reopening_confirmed_sources(self):
        data = rows()
        for row in data.values():
            row["translation_note"] = "翻译失败已跳过：HTTP 503"
        data["2"]["corrected_text"] = "もう一回"
        data["3"]["correction_decision"] = "rejected"
        model = SubtitleTableModel(data)
        self.assertEqual(model.review_groups()["untranslated"], {0, 1, 2})
        self.assertEqual(model.translation_resume_keys([0, 1, 2]), {"1"})
        data["1"]["review_status"] = "frozen"
        self.assertFalse(model.translation_resume_keys([0]))
        data["1"].update(review_status="pending", translation_note="已跳过翻译，请手动补翻")
        model.set_row_errors([{"row_key": "1", "stage": "translate", "reason": "已跳过翻译"}])
        self.assertFalse(model.translation_resume_keys([0]))

    def test_successful_resume_keeps_a_manual_audition_flag(self):
        data = rows()
        data["1"]["translation_note"] = "翻译失败已跳过：HTTP 503\n人工试听存疑：发音"
        model = SubtitleTableModel(data)
        model.update_data({"1": "再来一次"})
        self.assertEqual(data["1"]["translation_note"], "人工试听存疑：发音")

    def test_repeated_prefix_requires_multiple_independent_timing_rows(self):
        data = {
            str(i): dict(start_time=i*1600, end_time=i*1600+1400, segment_id=f"s{i}", original_subtitle=text)
            for i, text in enumerate(("あなたの本", "あなたの車", "あなたに会う", "あなたの家"), 1)
        }
        def regions():
            return [it for it in build_review_queue(data, shadow_report=shadow) if it.is_verification_region]

        ev = signal("alignment_anomaly", "collapsed_word_timing")
        ev.start_ms, ev.end_ms, ev.primary_text = 1601, 1720, "あなた"
        shadow = SimpleNamespace(evidence=[ev, deepcopy(ev)])
        self.assertFalse(regions())
        other = shadow.evidence[-1]
        other.segment_id, other.start_ms, other.end_ms = "s2", 3201, 3310
        item, = regions()
        self.assertEqual((item.start_ms, item.end_ms, item.priority, item.row_index), (1600, 7800, "high", -1))
        self.assertEqual(item.live_region_rows(data), [0, 1, 2, 3])
        self.assertFalse(item.candidate_b_text)
        data["1"]["review_status"] = "frozen"
        self.assertEqual(item.live_region_rows(data), [1, 2, 3])
        data["3"]["review_status"] = "ignored"
        self.assertFalse(regions())

    def test_spaced_repetition_does_not_raise_an_alert_for_text_alone(self):
        data, evidence = {}, []
        for i in range(5):
            start = i * 11000
            data[str(i+1)] = dict(start_time=start, end_time=start+1500, segment_id=f"r{i}",
                                  original_subtitle="もう一度", translated_subtitle="再来一次")
            ev = signal("alignment_anomaly", "stretched_short_word", str(i))
            ev.segment_id, ev.start_ms, ev.end_ms = f"r{i}", start, start+1300
            evidence.append(ev)
        def regions(ev):
            return [it for it in build_review_queue(data, shadow_report=SimpleNamespace(evidence=ev))
                    if it.is_verification_region]
        self.assertFalse(regions(evidence[:1]))
        item, = regions(evidence)
        self.assertEqual(len(item.region_members), 5)
        self.assertEqual(item.end_ms, 45500)

    def test_folded_gaps_remain_accessible_and_confirmed_candidates_stay_visible(self):
        def gap(i, duration, text="", extra=()):
            return ASRVerificationEvidence(
                str(i), start_ms=i * 10000, end_ms=i * 10000+duration, secondary_text=text,
                reason_codes=["gap_inter_cue", *extra] + ([] if text else ["secondary_not_run"]),
            )
        report = SimpleNamespace(evidence=[
            gap(1, 8000), gap(2, 3000), gap(3, 2000, "もう一度"), gap(4, 3000, extra=("quiet_vocal_gap",)),
        ])
        items = build_review_queue({}, shadow_report=report)
        options = dict(high_only=False, hide_low=False, hide_dismissed=True, fold_secondary=False, fold_acoustic_gaps=True)
        self.assertEqual([i.evidence_id for i in filter_review_items(items, "all", **options)], ["3"])
        self.assertEqual([i.evidence_id for i in filter_review_items(items, "missing", **options)], ["3", "2", "1", "4"])
        self.assertTrue(items[-1].is_low_risk)

    def test_resumed_punctuation_only_correction_is_ignored_when_cleaning_punctuation(self):
        data = rows()
        data["1"]["original_subtitle"] = "はい"
        model = SubtitleTableModel(data)
        model.update_data(
            {"1": "好的"},
            clean_corrections=True,
            resumed_rows={"1": TranslationRow("はい。", "好的", "")},
        )
        self.assertFalse(data["1"].get("corrected_text"))
        self.assertEqual(data["1"].get("translation_basis"), "source")
        self.assertEqual(data["1"].get("basis_status"), "aligned")

    def test_unchanged_punctuated_source_is_not_a_proposal_after_resume(self):
        for proposed in (None, "はい。", "はい", "はい、"):
            with self.subTest(proposed=proposed):
                data = rows()
                data["1"]["original_subtitle"] = "はい。"
                model = SubtitleTableModel(data)
                model.update_data(
                    {"1": "好的"}, clean_corrections=True,
                    resumed_rows={"1": make_translation_row("はい。", proposed, "好的")},
                )
                self.assertFalse(data["1"].get("corrected_text"))
                self.assertEqual(data["1"]["translation_basis"], "source")
                self.assertEqual(data["1"]["basis_text_hash"], compute_basis_text_hash("はい。"))

    def test_review_interface_folds_and_unfolds_acoustic_gaps_low_risk_and_secondary_asr(self):
        data = rows()
        data["1"].update(start_time=0, end_time=1200, original_subtitle="明日は雨", translated_subtitle="明天有雨")
        data["2"].update(start_time=2000, end_time=10000, original_subtitle="もう一度", translated_subtitle="再一次")
        data["3"].update(start_time=12000, end_time=13500, original_subtitle="わかった", translated_subtitle="知道了")
        report = SimpleNamespace(
            evidence=[
                ASRVerificationEvidence(
                    "g-intra", start_ms=1500, end_ms=4200,
                    reason_codes=["gap_intra_cue", "secondary_not_run"],
                ),
                ASRVerificationEvidence(
                    "g-inter-short", start_ms=20000, end_ms=23000,
                    reason_codes=["gap_inter_cue", "secondary_not_run"],
                ),
                ASRVerificationEvidence(
                    "g-inter-long", start_ms=30000, end_ms=38000,
                    reason_codes=["gap_inter_cue", "secondary_not_run"],
                ),
                ASRVerificationEvidence(
                    "g-quiet", start_ms=45000, end_ms=48000,
                    reason_codes=["gap_inter_cue", "quiet_vocal_gap", "secondary_not_run"],
                ),
                ASRVerificationEvidence(
                    "g-confirmed", start_ms=55000, end_ms=57000, secondary_text="ほら",
                    reason_codes=["gap_inter_cue", "qwen_speech_confirmed"],
                ),
                ASRVerificationEvidence(
                    "weak-row1", segment_id="s1", start_ms=0, end_ms=1200,
                    suspect_type="weak_speech", error_category="recognition_error",
                    primary_text="明日は雨", reason_codes=["low_mean_word_probability"],
                ),
            ]
        )
        ws = SubtitleWorkspace(model=SubtitleTableModel(data))
        ws.set_shadow_report(report)
        page = SubtitleReviewInterface(workspace=ws)
        try:
            page._refresh_queue()
            self.assertTrue(page.fold_acoustic_gaps_action.isChecked())
            self.assertTrue(page.hide_low_risk_checkbox.isChecked())
            self.assertEqual([it.evidence_id for it in page._visible_items], ["g-confirmed", "weak-row1"])
            self.assertIn("未复听空档见「漏句候选」", page.queue_summary_label.text())
            self.assertIn("4 项仅有声学信号", page.filter_missing_btn.toolTip())

            page._set_queue_filter("missing")
            self.assertEqual(
                [it.evidence_id for it in page._visible_items],
                ["g-confirmed", "g-intra", "g-inter-short", "g-inter-long"],
            )
            page.hide_low_risk_checkbox.setChecked(False)
            self.assertEqual(
                [it.evidence_id for it in page._visible_items],
                ["g-confirmed", "g-intra", "g-inter-short", "g-inter-long", "g-quiet"],
            )

            page._set_queue_filter("all")
            self.assertEqual([it.evidence_id for it in page._visible_items], ["g-confirmed", "weak-row1"])
            page.fold_acoustic_gaps_action.setChecked(False)
            page._populate_queue_table()
            self.assertEqual(
                {it.evidence_id for it in page._visible_items},
                {"g-confirmed", "weak-row1", "g-intra", "g-inter-short", "g-inter-long", "g-quiet"},
            )

            page.fold_secondary_asr_action.setChecked(True)
            page._populate_queue_table()
            self.assertNotIn("weak-row1", {it.evidence_id for it in page._visible_items})
            page.fold_secondary_asr_action.setChecked(False)
            page._populate_queue_table()
            self.assertIn("weak-row1", {it.evidence_id for it in page._visible_items})
        finally:
            page.close()
            page.deleteLater()
            application.processEvents()
