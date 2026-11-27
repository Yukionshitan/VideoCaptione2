"""Unit tests for Phase 1: stable segment_id index, revisions, and AsyncWriteGuard."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, BASIS_STATUS_SOURCE_CHANGED
from app.core.subtitle_workspace import SubtitleWorkspace
from app.view.subtitle_interface import RetranslateRowsThread, SubtitleInterface, SubtitleTableModel


class AsyncRevisionGuardTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        self._widgets = []

    def tearDown(self):
        for w in self._widgets:
            try:
                w.close()
                w.deleteLater()
            except Exception:
                pass
        self.app.processEvents()

    def _make_workspace(self):
        model = SubtitleTableModel(
            ASRData(
                [
                    ASRDataSeg("原文A", 1000, 2000, "旧译A", segment_id="seg-a"),
                    ASRDataSeg("原文B", 3000, 4000, "", segment_id="seg-b"),
                    ASRDataSeg("原文C", 5000, 6000, "", segment_id="seg-c"),
                ]
            ).to_json()
        )
        ws = SubtitleWorkspace(model=model)
        return ws, model

    def test_retranslate_rejected_when_source_revision_advances(self):
        ws, model = self._make_workspace()
        worker = RetranslateRowsThread.for_workspace(ws, [0], None)
        self.assertEqual(ws.get_source_revision("seg-a"), 0)

        # User edits original text on seg-a -> source_revision advances 0 -> 1
        self.assertTrue(model.setData(model.index(0, 2), "修改后的原文A"))
        self.assertEqual(ws.get_source_revision("seg-a"), 1)
        self.assertEqual(model._data["1"]["basis_status"], BASIS_STATUS_SOURCE_CHANGED)

        # Stale worker returns result computed on source_revision=0
        applied = worker.apply_result(ws, "1", "基于旧原文A的译文")
        self.assertFalse(applied)
        self.assertEqual(model._data["1"]["translated_subtitle"], "旧译A")
        self.assertEqual(len(ws.stale_write_rejections), 1)
        self.assertEqual(ws.stale_write_rejections[0].reason, "source_revision_changed")
        self.assertEqual(ws.stale_write_rejections[0].segment_id, "seg-a")

    def test_retranslate_resolves_live_row_by_segment_id_after_row_shift(self):
        ws, model = self._make_workspace()
        # Capture guard for seg-b (initially row key "2")
        worker = RetranslateRowsThread.for_workspace(ws, [1], None)

        # Insert a new timed row at 500ms -> shifts seg-a to "2", seg-b to "3", seg-c to "4"
        inserted_idx, _ = model.insert_timed_row(
            {
                "start_time": 200,
                "end_time": 800,
                "original_subtitle": "新插入首行",
                "translated_subtitle": "",
            }
        )
        self.assertEqual(inserted_idx, 0)
        self.assertEqual(ws.row_key_for_segment("seg-b"), "3")

        # Worker emits snapshot key "2" (which used to be seg-b)
        applied = worker.apply_result(ws, "2", "译文B")
        self.assertTrue(applied)
        # Must write to seg-b's LIVE row ("3"), NEVER corrupt shifted row "2" (seg-a)
        self.assertEqual(model._data["3"]["segment_id"], "seg-b")
        self.assertEqual(model._data["3"]["translated_subtitle"], "译文B")
        self.assertEqual(model._data["2"]["segment_id"], "seg-a")
        self.assertEqual(model._data["2"]["translated_subtitle"], "旧译A")

    def test_retranslate_rejected_after_segment_merged_or_deleted(self):
        ws, model = self._make_workspace()
        page = SubtitleInterface(workspace=ws)
        self._widgets.append(page)
        worker = RetranslateRowsThread.for_workspace(ws, [1], None)

        # Merge rows 0 and 1 (seg-a + seg-b) into a brand-new segment_id
        page.merge_selected_rows([0, 1])
        self.assertIsNone(ws.row_key_for_segment("seg-b"))

        applied = worker.apply_result(ws, "2", "过期译文B")
        self.assertFalse(applied)
        self.assertEqual(ws.stale_write_rejections[-1].reason, "segment_missing")

    def test_retranslate_rejected_when_user_manually_edits_and_freezes_translation(self):
        ws, model = self._make_workspace()
        worker = RetranslateRowsThread.for_workspace(ws, [1], None)

        # User manually enters translation on seg-b -> sets review_status="frozen" and bumps translation_revision
        self.assertTrue(model.setData(model.index(1, 3), "人工精校译文B"))
        self.assertEqual(model._data["2"]["review_status"], "frozen")
        self.assertEqual(ws.get_translation_revision("seg-b"), 1)

        applied = worker.apply_result(ws, "2", "旧重译译文B")
        self.assertFalse(applied)
        self.assertEqual(model._data["2"]["translated_subtitle"], "人工精校译文B")
        self.assertEqual(ws.stale_write_rejections[-1].reason, "row_frozen")

    def test_retranscribe_guard_tracks_shifted_segment_and_rejects_modified_segment(self):
        ws, model = self._make_workspace()
        page = SubtitleInterface(workspace=ws)
        self._widgets.append(page)
        guards = ws.capture_write_guards([0, 1])

        # Modify seg-a so its guard becomes stale, and insert a row above so seg-b shifts from 1 -> 2
        self.assertTrue(model.setData(model.index(0, 2), "人工改后的原文A"))
        model.insert_timed_row(
            {
                "start_time": 100,
                "end_time": 400,
                "original_subtitle": "前置插入行",
                "translated_subtitle": "",
            }
        )
        self.assertEqual(ws.row_key_for_segment("seg-b"), "3")

        updated = page._apply_retranscribed_rows(
            [
                {"is_merged": False, "row_index": 0, "text": "过期重听A"},
                {"is_merged": False, "row_index": 1, "text": "重听新原文B"},
            ],
            write_guards=guards,
        )
        # seg-a must be rejected, seg-b must be resolved at its shifted row index 2 ("3")
        self.assertEqual(updated, [2])
        self.assertEqual(model._data["2"]["original_subtitle"], "人工改后的原文A")
        self.assertEqual(model._data["3"]["original_subtitle"], "重听新原文B")
        self.assertEqual(ws.get_source_revision("seg-b"), 1)

    def test_evidence_revision_and_project_generation_monotonic(self):
        ws, _ = self._make_workspace()
        ev0 = ws.evidence_revision
        gen0 = ws.project_generation
        ws.set_gap_scan_rows([{"gap_id": "g1"}])
        self.assertEqual(ws.evidence_revision, ev0 + 1)
        ws.set_shadow_report({"ok": True})
        self.assertEqual(ws.evidence_revision, ev0 + 2)
        ws.reset_review_ephemera()
        self.assertEqual(ws.project_generation, gen0 + 1)
        self.assertEqual(ws.evidence_revision, ev0 + 3)
        self.assertEqual(ws.ephemeral_asr_diagnostics, {})


if __name__ == "__main__":
    unittest.main()
