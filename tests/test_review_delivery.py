import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtWidgets import QDialog

from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.hallucination_audit import VerificationRegion
from app.core.subtitle_processor.agent_review.cli import parse_agent_decisions_dict
from app.core.subtitle_processor.agent_review.packer import select_agent_review_items
from app.core.subtitle_processor.review_delivery import character_warnings, timed_suggestion
from app.core.subtitle_processor.translation_context import review_context_hash
from app.core.subtitle_workspace import SubtitleWorkspace
from app.view.subtitle_review_interface import SubtitleReviewInterface

LANG = "简体中文"


def demo():
    return dict(segment_id="s1", original_subtitle="声です", corrected_text="声でした",
                translated_subtitle="声音", translation_note="待核查", start_time=1000, end_time=2000)


def prepare(ws):
    queue = ws.review_service.build_queue()
    for it in queue:
        it.review_with_audio = True
        it.review_context_hash = review_context_hash(ws.active_project_context)
    keys = {it.item_id: it.dismissal_key for it in queue}
    pack, _ = select_agent_review_items(ws.model._data, queue, selected_item_ids=tuple(keys))
    for it in pack:
        it.audio_clip = "clips/demo.wav"
    return [it.to_manifest_dict() for it in pack], keys


def apply(ws, entries, keys, decisions):
    bundle = parse_agent_decisions_dict(dict(schema_version=2, batch_id="test", audio_listened=True,
                                             decisions=decisions))
    return ws.review_service.apply_agent_bundle(entries, bundle, project_id="demo", target_language=LANG,
                                                current_alert_keys=keys).summary


class ReviewDeliveryTests(unittest.TestCase):
    def test_export_draft_and_human_advice_reopen_block_bulk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.srt"
            path.write_text("1\n00:00:01,000 --> 00:00:02,000\n声です\n", encoding="utf8")

            def reopen():
                ws = SubtitleWorkspace(model=SubtitleTableModel(""))
                ws.project_service.load_subtitle_project(str(path), target_language=LANG)
                return ws

            ws = reopen()
            ws.model.update_all({"1": demo()})
            entries, keys = prepare(ws)
            ws.pending_audio_review["s1"] = dict(entries[0], batch_id="test")
            ws.review_metadata_dirty = True
            self.assertTrue(ws.project_service.save_review_draft())
            draft = reopen()
            self.assertEqual(draft.review_service.count_bulk_adopt_skipped([0]), 1)
            outcome = apply(draft, entries, keys, [dict(item_id=entries[0]["item_id"], action="needs_human",
                                                        confidence="low", reason="音节模糊")])
            self.assertEqual(outcome.deferred_for_human, 1)
            self.assertFalse(draft.pending_audio_review)
            self.assertTrue(draft.project_service.save_review_draft())
            restored = reopen()
            self.assertEqual(len(restored.agent_advisories), 1)
            self.assertEqual(restored.review_service.adopt_corrected_rows([0], skip_high_risk=True), 0)
            self.assertEqual(restored.review_service.adopt_corrected_rows([0]), 1)

    def test_region_needs_explicit_high_link_and_unique_exact_span(self):
        for end, confidence, linked in [(2000, "high", True), (2001, "high", False), (2000, "low", False)]:
            with self.subTest(end=end, confidence=confidence):
                ws = SubtitleWorkspace(model=SubtitleTableModel(""))
                ws.target_language = LANG
                ws.model.update_all({"1": demo()})
                region = VerificationRegion(1000, end, "声です", None, "声でした", "Qwen",
                                            "cue_mapping_mismatch", "", (), "run")
                ws.project_service.verification_regions = lambda: [region]
                entries, keys = prepare(ws)
                row = next(it for it in entries if it["row_index"] == 0)
                second = next(it for it in entries if it["row_index"] == -1)
                summary = apply(ws, entries, keys, [
                    dict(item_id=second["item_id"], action="needs_human", confidence=confidence,
                         suggestion=dict(kind="linked", item_id=row["item_id"])),
                    dict(item_id=row["item_id"], action="replace", confidence="high",
                         new_original="声でした", new_translation="是声音"),
                ])
                self.assertEqual(second["item_id"] in summary.dismissed_item_ids, linked)
                self.assertTrue(ws.review_service.undo_last_agent_bundle())
                self.assertFalse(ws.review_receipts)

    def test_timing_rejects_overlap_relative_and_empty(self):
        entry = dict(row_start_ms=1000, row_end_ms=2000)
        valid = [[1000, 1400, "甲"], [1450, 2000, "乙"]]
        self.assertEqual(len(timed_suggestion(entry, dict(kind="split", cues=valid), [])), 2)
        for cues in [[[0, 500, "甲"], valid[1]], [valid[0], [1300, 1800, "乙"]],
                     [[1000, 1400, ""], valid[1]], [valid[0]]]:
            with self.assertRaises(ValueError):
                timed_suggestion(entry, dict(kind="split", cues=cues), [])
        gap = dict(start_ms=1000, end_ms=2000, source="verifier", row_index=-1)
        with self.assertRaises(ValueError):
            timed_suggestion(gap, dict(kind="insert", cues=valid), [demo()])

    def test_character_filter_reuses_queue_and_inspector(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        self.addCleanup(ui.close)
        ui.model.update_all({"1": dict(demo(), original_subtitle="神木さん", translated_subtitle="神木先生"),
                             "2": dict(demo(), segment_id="s2", original_subtitle="神木さん",
                                       translated_subtitle="神木小姐", start_time=2100, end_time=2900)})
        self.assertEqual(set(character_warnings(ui.model._data, None, LANG)), {0, 1})
        with patch.object(QDialog, "exec_", side_effect=AssertionError("unexpected dialog")):
            ui.delivery_filter.click()
            names = next(a for a in ui.delivery_menu.actions() if a.text() == "人名与称呼 (2)")
            names.trigger()
            self.assertEqual(ui.queue_table.rowCount(), 2)
            ui.queue_table.setCurrentCell(1, 2)
            self.assertEqual(ui.subtitle_table.currentIndex().row(), 1)
            self.assertIn("称呼不一", ui.detail_reason_label.text())
            ui.workspace.review_receipts["batch/one"] = {
                "title": "第一行", "action": "keep", "segment_id": "s1", "reason": "听音确认",
            }
            ui.delivery_filter.click()
            history = next(a for a in ui.delivery_menu.actions() if a.text() == "裁决记录 (1)")
            history.trigger()
            self.assertEqual(ui._selected_queue_items(), [])
            self.assertIn("听音确认", ui.detail_reason_label.text())
            self.assertTrue(ui.detail_dismiss_btn.isHidden())
            ui.filter_all_btn.click()
            self.assertEqual(ui._queue_filter, "all")
            self.assertTrue(ui.high_priority_only_checkbox.isEnabled())
        application.processEvents()

    def test_inline_translation_action_rechecks_live_rows(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        self.addCleanup(ui.close)
        ui.model.update_all({"1": dict(demo(), translated_subtitle=""),
                             "2": dict(demo(), segment_id="s2", basis_status="source_changed")})
        ui.delivery_filter.click()
        actions = ui.delivery_menu.actions()
        next(a for a in actions if a.text() == "缺译与过期 (2)").trigger()
        self.assertEqual([it.row_index for it in ui._visible_items], [0, 1])
        ui.model._data["1"]["translated_subtitle"] = "已补译"
        with patch.object(ui, "retranslate_selected_rows") as translate:
            next(a for a in actions if a.text() == "补翻缺译及过期行").trigger()
            translate.assert_called_once_with([1])
