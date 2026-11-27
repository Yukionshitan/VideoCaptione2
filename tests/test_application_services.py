# -*- coding: utf-8 -*-
"""Unit tests for the Phase 2B-C lightweight Application Service layer."""

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application

from app.application import ProjectService, ReviewService, SubtitleEditService
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, BASIS_STATUS_SOURCE_CHANGED
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED
from app.core.subtitle_workspace import SubtitleWorkspace


class ApplicationServicesTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        model = SubtitleTableModel(
            ASRData(
                [
                    ASRDataSeg("原文1", 1000, 2000, "译文1", segment_id="s1"),
                    ASRDataSeg("原文2", 3000, 4000, "译文2", segment_id="s2"),
                    ASRDataSeg("原文3", 5000, 6000, "", segment_id="s3"),
                ]
            ).to_json()
        )
        self.ws = SubtitleWorkspace(model=model)
        self.edit = SubtitleEditService(self.ws)
        self.project = ProjectService(self.ws)
        self.review = ReviewService(self.ws, self.edit)

    def test_edit_service_insert_merge_delete_maintains_unique_ids_and_signals(self):
        structural_hits = []
        self.ws.structural_edit_occurred.connect(lambda: structural_hits.append(1))

        new_idx = self.edit.insert_row_below(0)
        self.assertEqual(new_idx, 1)
        self.assertEqual(self.ws.model.rowCount(), 4)
        self.assertTrue(self.ws.dirty)
        new_sid = self.ws.segment_id_for_row(1)
        self.assertTrue(new_sid and new_sid not in {"s1", "s2", "s3"})

        merged_idx = self.edit.merge_rows([0, 1])
        self.assertEqual(merged_idx, 0)
        self.assertEqual(self.ws.model.rowCount(), 3)
        self.assertIsNone(self.ws.row_key_for_segment("s1"))

        deleted = self.edit.delete_rows([2])
        self.assertEqual(deleted, 1)
        self.assertEqual(self.ws.model.rowCount(), 2)
        self.assertEqual(len(structural_hits), 3)

    def test_edit_service_update_original_bumps_revision_and_marks_basis_changed(self):
        self.assertTrue(self.edit.update_original(0, "改写原文1"))
        self.assertEqual(self.ws.get_source_revision("s1"), 1)
        self.assertEqual(self.ws.model._data["1"]["basis_status"], BASIS_STATUS_SOURCE_CHANGED)

    def test_review_service_separates_source_and_translation_scopes(self):
        # Add a gap cue (source scope) and a translation note (translation scope)
        self.ws.model._data["1"]["translation_note"] = "专名不一致"
        cue = GapReviewCue(
            2100, 2800, "漏掉的台词", "漏掉的台词", reason="双模型一致",
            suggested="漏掉的台词", tier=TIER_AGREED, gap_id="gap-1",
        )
        self.ws.set_gap_scan_rows([cue])

        all_items = self.review.build_queue(scope="all")
        src_items = self.review.build_queue(scope="source")
        tr_items = self.review.build_queue(scope="translation")

        self.assertTrue(any(it.source == "gap" for it in all_items))
        self.assertTrue(any(it.source == "gap" for it in src_items))
        self.assertFalse(any(it.source == "gap" for it in tr_items))
        self.assertTrue(any(it.row_index == 0 for it in tr_items))

    def test_review_service_accept_gap_cue_inserts_via_edit_service_and_remaps(self):
        remaps = []
        self.ws.processing_rows_remapped.connect(remaps.append)
        cue = GapReviewCue(
            2200, 2700, "补充台词", "补充台词", reason="双模型一致",
            suggested="补充台词", tier=TIER_AGREED, gap_id="gap-accept",
        )
        self.ws.set_gap_scan_rows([cue])

        inserted_idx, seg_id = self.review.accept_gap_cue(
            cue=cue, text="补充台词", start_ms=2200, end_ms=2700, gap_id="gap-accept"
        )
        self.assertEqual(inserted_idx, 1)
        self.assertEqual(self.ws.row_index_for_segment(seg_id), 1)
        self.assertEqual(self.ws.gap_scan_rows, [])
        self.assertEqual(len(remaps), 1)

    def test_project_service_load_save_and_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.srt"
            src.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n",
                encoding="utf-8",
            )
            loaded = self.project.load_subtitle_project(str(src))
            self.assertEqual(loaded.row_count, 2)
            self.assertFalse(self.ws.dirty)

            self.assertTrue(self.edit.update_translation(0, "你好"))
            saved = self.project.save_project_subtitle(freeze_all=True)
            self.assertEqual(saved.target_path, str(src))
            self.assertFalse(self.ws.dirty)
            self.assertEqual(self.ws.model._data["1"]["review_status"], "frozen")


if __name__ == "__main__":
    unittest.main()
