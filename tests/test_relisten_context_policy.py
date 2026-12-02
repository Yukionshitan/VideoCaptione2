"""Offline regression cases for cached and freshly graded re-listening results."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from app.application.subtitle_edit_service import SubtitleEditService
from app.core.bk_asr.gap_verifier import _read_whisper_json_cues
from app.core.bk_asr.relisten_groups import group_relisten_rows, relisten_targets
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate, MultiPassRowResult, RowRetranscribeResult, apply_multipass_context_ranking,
)


def ranked(candidates):
    result = MultiPassRowResult(0, "1", 0, 2000, "旧文", candidates,
                                recommended_text=candidates[0].text)
    return apply_multipass_context_ranking(result)


class RelistenContextTests(unittest.TestCase):
    def setUp(self):
        self.bad = MultiPassCandidate("ノートが重い。", ["常规原声·Whisper"],
                                      fit="unlikely", chinese_gloss="笔记本很重。")
        self.good = MultiPassCandidate("大事にして。", ["轻声增强·Whisper"], fit="good",
                                       chinese_gloss="请珍惜。")

    def test_single_family_promotion_requires_audition_after_cache_reload(self):
        result = ranked([self.bad, self.good])
        for item in (result, MultiPassRowResult.from_dict(result.to_dict())):
            self.assertTrue(item.needs_audition)
            self.assertEqual(item.recommended_text, self.good.text)
            self.assertEqual(item.whisper_text, self.good.text)
            self.assertEqual(item.candidates[0].text, self.good.text)
            self.assertFalse(item.candidate_for(self.bad.text).reusable_gloss)

    def test_independent_support_can_restore_default_selection(self):
        agreed = replace(self.good, sources=["常规原声·Whisper", "常规原声·Qwen"])
        result = ranked([self.bad, agreed])
        self.assertFalse(result.needs_audition)
        self.assertEqual(result.whisper_text, result.qwen_text)
        self.assertEqual(result.qwen_text, agreed.text)

    def test_all_bad_or_only_unrated_alternative_withdraws_recommendation(self):
        for candidates in ([self.bad], [self.bad, replace(self.good, fit="")]):
            result = ranked(candidates)
            self.assertEqual(result.recommended_text, "")
            self.assertTrue(result.needs_audition)

    def test_withdrawn_rows_keep_nonlooping_model_readings(self):
        confirmed_old = MultiPassCandidate("旧文", ["常规原声·Qwen"], matches_rejected=True, fit="good")
        for result in (ranked([self.bad, confirmed_old]),
                       MultiPassRowResult.from_dict(ranked([self.bad, confirmed_old]).to_dict())):
            self.assertEqual((result.whisper_text, result.qwen_text), (self.bad.text, "旧文"))
            self.assertFalse(result.recommended_text)
            self.assertTrue(result.needs_audition)
            self.assertFalse(result.candidate_for(result.whisper_text).reusable_gloss)
        loop = MultiPassCandidate("あ" * 20, ["Qwen"], is_looping=True)
        self.assertEqual(ranked([self.bad, loop]).qwen_text, "")

    def test_single_pass_agreement_note_survives_ranking_and_restore(self):
        row = RowRetranscribeResult(0, "1", 0, 1000, "旧文", whisper_text="話して!",
                                    qwen_text="はなして!", recommended_text="話して!",
                                    status_note="双模型读音相符")
        for result in (row.with_context_ranking(), RowRetranscribeResult.from_dict(row.to_dict())):
            self.assertEqual(result.to_multipass_result().status_note, "双模型读音相符")
        graded = replace(row, chinese_gloss_map={"話して!": {"fit": "unlikely"}}).to_multipass_result()
        self.assertTrue(graded.needs_audition)
        self.assertNotEqual(graded.status_note, "双模型读音相符")

    def test_cache_partition_marks_short_placeholder_for_audition(self):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        dialog = Mock(rows_payload=[(0, "1", 0, 20, "短"), (1, "2", 20, 900, "长")], _cached_results={})
        cached, missing = RowRetranscribeDialog._match_cached_payload(dialog, "multipass")
        self.assertEqual(len(cached), 1)
        self.assertTrue(cached[0].needs_audition)
        self.assertFalse(cached[0].decode_succeeded)
        self.assertEqual([t["source_rows"] for t in missing], [(0, 1), (1,)])

    def test_video_thanks_is_withdrawn_without_hiding_whisper_reading(self):
        for text in ("この動画は、私のビデオを見てくれてありがとう。", "この動画をご覧いただきありがとうございます。"):
            result = ranked([MultiPassCandidate(text, ["轻声增强·Whisper"], fit="possible")])
            self.assertTrue(result.needs_audition)
            self.assertFalse(result.recommended_text)
            self.assertEqual(result.whisper_text, text)
        other = "この動画を見て気付いたことがある。手伝ってくれてありがとう。"
        self.assertEqual(ranked([MultiPassCandidate(other, ["Whisper"])]).recommended_text, other)

    def test_legacy_prefix_and_single_pass_fit(self):
        old = ranked([self.bad]).to_dict()
        old.pop("baseline_text")
        old["recommended_text"] = self.bad.text
        old["candidates"][0].pop("fit")
        old["candidates"][0]["fit_note"] = "不太通顺/疑幻觉 · 不符合上下文"
        self.assertFalse(MultiPassRowResult.from_dict(old).recommended_text)
        single = RowRetranscribeResult(0, "1", 0, 2000, "旧文", whisper_text=self.bad.text,
            recommended_text=self.bad.text, chinese_gloss_map={
                self.bad.text: {"fit": "unlikely", "chinese": "笔记本很重。"}})
        self.assertTrue(single.to_multipass_result().needs_audition)
        self.assertFalse(single.to_multipass_result().recommended_text)

    def test_bad_gloss_and_stock_fragments(self):
        for gloss in ("是的。はい。", "把シャフト给你。"):
            self.assertFalse(replace(self.good, chinese_gloss=gloss).reusable_gloss)
        for text, source in (("ご視", "扩窗±1s·Whisper"), ("すみなさい。", "扩窗±1s·Whisper"),
                             ("視聴ありがとうございました。", "扩窗±1s·Whisper"),
                             ("はい、では、始めましょう。", "常规原声·Whisper"), ("システム", "常规原声·Qwen")):
            self.assertFalse(ranked([MultiPassCandidate(text, [source], fit="good")]).recommended_text)
        self.assertEqual(self.good.reusable_gloss, "请珍惜。")

    def test_choice_record_distinguishes_explicit_and_default(self):
        result = ranked([self.bad, self.good])
        self.assertEqual(result.choice_record(self.good.text, explicit=True),
                         {"text": self.good.text, "explicit": True, "high_risk": True})
        agreed = ranked([replace(self.good, sources=["Whisper", "Qwen"])])
        self.assertEqual(agreed.choice_record(self.good.text, explicit=False),
                         {"text": self.good.text, "explicit": False, "high_risk": False})

    def test_dialog_and_sidebar_gloss_policy_match(self):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        result = ranked([self.bad, replace(self.good, chinese_gloss="喜欢シャフト")])
        dialog = Mock(results=[result.to_row_result()], _multipass_details=[result])
        for candidate in result.candidates:
            self.assertFalse(candidate.reusable_gloss)
            self.assertEqual(RowRetranscribeDialog._gloss_for_text(dialog, 0, candidate.text), "")

    def test_only_crossing_stock_or_looping_parent_is_suppressed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.json"
            for text, word, expected in (("おやすみなさい。", "すみなさい。", []),
                                         ("あ" * 16, "ああ", []),
                                         ("財布を取り出した。", "財布", ["財布"])):
                parent = {"start": 0, "end": 2, "text": text,
                          "words": [{"start": 0.5, "end": 1, "word": word}]}
                path.write_text(json.dumps({"segments": [parent]}), encoding="utf-8")
                self.assertEqual([c.text for c in _read_whisper_json_cues(path, (500, 1000))], expected)
                self.assertEqual([c.text for c in _read_whisper_json_cues(path, None)], [text])

    def test_disjoint_groups_and_short_members(self):
        rows = [(0, "1", 0, 20, "短"), (1, "2", 420, 900, "长"), (5, "6", 1000, 1100, "短"),
                (6, "7", 1100, 15000, "长"), (7, "8", 15000, 17000, "末")]
        targets = relisten_targets(rows, True)
        self.assertEqual([t["source_rows"] for t in targets if t["is_merged"]], [(0, 1), (5, 6)])
        self.assertEqual([t["row_index"] for t in targets if t.get("audition_only")], [0, 5])
        self.assertEqual([len(g) for g in group_relisten_rows(rows)], [3, 1, 1])
        self.assertFalse(relisten_targets(rows[:1], True)[0].get("audition_only"))

    def test_writeback_keeps_two_groups_and_the_single_between_them(self):
        model = Mock()
        model.rowCount.return_value = 5
        model._data = {str(i+1): {"start_time": 1000*i, "end_time": 1000*i+800,
                                  "original_subtitle": "旧"} for i in range(5)}
        workspace = Mock(is_processing=False, model=model)
        service = SubtitleEditService(workspace)
        service._sync_gap_records_if_present = Mock()
        def set_single(row, text, translated, **kwargs):
            model._data[str(row+1)].update(original_subtitle=text, translated_subtitle=translated)
        model.set_row_source_and_translation.side_effect = set_single
        choices = [{"is_merged": True, "source_rows": rows, "text": text}
                   for rows, text in (((0, 1), "前"), ((3, 4), "后"))]
        choices.append({"row_index": 2, "text": "中", "translated_text": "中"})
        self.assertEqual(service.apply_retranscribed_rows(choices), [0, 1, 2])
        saved = model.update_all.call_args.args[0]
        self.assertEqual([r["original_subtitle"] for r in saved.values()], ["前", "中", "后"])
