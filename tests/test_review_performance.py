"""Offline review optimizations must preserve ordering, row protection and exact metrics."""
from array import array
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from app.core.bk_asr import asr_diagnostics
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.audio_clips import pcm16_metrics, pcm16_metrics_with_frames, voiced_frame_ratio
from app.core.bk_asr.hallucination_audit import VerificationRegion
from app.core.subtitle_processor import review_queue as queue
from app.core.subtitle_processor.agent_review.packer import select_agent_review_items
from app.core.subtitle_processor.term_rules import compute_glossary_stats
from app.core.subtitle_processor.translation_context import DoNotTranslateEntry, GlossaryEntry


def cue(start, end, text="これから", **kw):
    return dict(start_time=start, end_time=end, original_subtitle=text, translated_subtitle="接下来", **kw)


def region(start, end):
    return VerificationRegion(start, end, "原文", None, "核验", "qwen", "qwen_retry_diverged", "", (), "sn")


class ReviewPerformanceTests(unittest.TestCase):
    def test_region_index_preserves_nested_intervals_and_table_order(self):
        rows = {"1": cue(7000, 7300), "2": cue(0, 15000, review_status="frozen"),
                "3": cue(6000, 6700), "4": cue(7000, 7100, review_status="ignored"),
                "5": cue(6500, 7500), "6": cue(6700, 7000)}
        items = queue.build_review_queue(rows, verification_regions=[region(7000, 7500)])
        item, = [it for it in items if it.is_verification_region]
        self.assertEqual([member[0] for member in item.region_members], [0, 1, 4])
        again = queue.build_review_queue(rows, verification_regions=[region(7000, 7500)],
                                         dismissed_ids={item.dismissal_key})
        self.assertTrue(next(it for it in again if it.is_verification_region).is_dismissed)

    def test_unbound_points_only_consider_nearby_rows_including_ignored(self):
        rows = {str(i+1): cue(i*3000, i*3000+1200) for i in range(500)}
        point = ASRVerificationEvidence("e", start_ms=1500, end_ms=1500, primary_text="から",
                                        error_category="alignment_anomaly", reason_codes=["collapsed_word_timing"])
        with patch.object(queue, "_matches_evidence_row", wraps=queue._matches_evidence_row) as match:
            items = queue.build_review_queue(rows, shadow_report=SimpleNamespace(evidence=[point]))
            self.assertEqual([it.row_index for it in items if it.source == "verifier"], [0])
            self.assertEqual(match.call_count, 1)
        rows["501"] = cue(1500, 2000, review_status="ignored")
        items = queue.build_review_queue(rows, shadow_report=SimpleNamespace(evidence=[point]))
        self.assertFalse([it for it in items if it.source == "verifier" and it.row_index >= 0])

    def test_repeated_text_checks_still_follow_timing_translation_and_edits(self):
        rows = {"1": cue(0, 1000, "おはようございます")}
        self.assertFalse(queue.build_review_queue(rows))
        rows["1"]["end_time"] = 8000
        self.assertTrue(any(it.item_id.startswith("heur-halluc:") for it in queue.build_review_queue(rows)))
        rows["1"].update(end_time=160, translated_subtitle="字幕显示时间很短")
        self.assertTrue(any(it.priority == "high" for it in queue.build_review_queue(rows)))
        rows["1"].update(original_subtitle="こんにちは", end_time=900)
        self.assertFalse(queue.build_review_queue(rows))
        rows["1"]["original_subtitle"] = "こんにちは\ufffd"
        self.assertTrue(any(it.item_id.startswith("heur-lang:") for it in queue.build_review_queue(rows)))

    def test_agent_context_includes_equal_start_times_and_handles_unsorted_rows(self):
        for starts in ([0, 100, 100, 100, 110, 130, 140, 150], [140, 100, 50, 130, 0, 150, 100, 110]):
            rows = {str(i+1): cue(t, t+50) for i, t in enumerate(starts)}
            items = list(queue.verification_region_items([region(100, 150), region(105, 160)], rows, set()))
            pack, _ = select_agent_review_items(rows, items, selected_item_ids=[it.item_id for it in items])
            self.assertEqual(len(pack), 2)
            for item in pack:
                before = [key for key, r in rows.items() if r["start_time"] <= item.start_ms][-3:]
                after = [key for key, r in rows.items() if r["start_time"] > item.start_ms][:3]
                self.assertEqual([r["row_key"] for r in item.before_context], before)
                self.assertEqual([r["row_key"] for r in item.after_context], after)

    def test_glossary_block_filter_keeps_alias_regex_dnt_and_hiragana_rules(self):
        rows = [cue(i, i+1) for i in range(194)]
        for i, text in [(63, "カン"), (64, "ナ"), (65, "カンナ"), (129, "かんなちゃん"),
                        (130, "わかんない"), (145, "かんな"), (151, "かんなさん"), (193, "かんな")]:
            rows[i]["original_subtitle"] = text
        rows[145]["review_status"] = "ignored"
        rows[193]["translated_subtitle"] = "环奈"
        entries = [GlossaryEntry("かんな", "环奈", aliases=("カンナ",)),
                   GlossaryEntry("^ナ$", "那", match_mode="regex"), GlossaryEntry("カン\nナ", "跨行")]
        stats = compute_glossary_stats(rows, entries, dnt_rules=[DoNotTranslateEntry("かんなさん")])
        self.assertEqual(stats[0].hit_rows, (65, 129, 193))
        self.assertEqual(stats[0].unfollowed_rows, (65, 129))
        self.assertEqual(stats[1].hit_rows, (64,))
        self.assertFalse(stats[2].hit_rows)

    def test_frame_reuse_preserves_peak_partial_tail_and_exact_floor(self):
        samples = array("h", [0] * 480 + [184] * 480 + [185] * 480 + [-32768])
        metrics, energies = pcm16_metrics_with_frames(samples)
        self.assertEqual(metrics["peak_db"], 0.0)
        self.assertEqual(energies, [0, 184**2 * 480, 185**2 * 480])
        self.assertEqual(metrics["voiced_frame_ratio"], .333)
        self.assertEqual(voiced_frame_ratio(energies, floor_db=-55), .667)
        self.assertEqual(pcm16_metrics(samples, voiced_floor_db=-55)["voiced_frame_ratio"], .667)
        self.assertEqual(pcm16_metrics(array("h", [0]) * 960)["peak_db"], -99.0)

    def test_adaptive_measurement_reads_each_quiet_window_once(self):
        track = SimpleNamespace(require_reliable_word_timing=lambda _: None, effective_words=lambda: [],
                                subtitle_projection=SimpleNamespace(cues=[]))
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "dialogue.wav"
            samples = array("h", [0]) * (16000 * 10)
            samples[16000*4:16000*4+8000] = array("h", [-130, 130]) * 4000
            with wave.open(str(wav), "wb") as fp:
                fp.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                fp.writeframes(samples.tobytes())
            with patch.object(asr_diagnostics, "read_pcm16", wraps=asr_diagnostics.read_pcm16) as read:
                cov = asr_diagnostics.compute_word_coverage_gaps(
                    track, [dict(start_ms=4000, end_ms=6000)], wav_path=wav)
            self.assertIn("relative_score", cov["suspect_gaps"][0])
            self.assertEqual(sum(c.args[1:] == (4000, 6000) for c in read.call_args_list), 1)
