"""Offline regression cases for cached and freshly graded re-listening results."""
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from app.application.subtitle_edit_service import SubtitleEditService
from app.core.bk_asr.gap_verifier import _read_whisper_json_cues
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.hallucination_audit import unresolved_verification_regions, unresolved_verification_spans
from app.core.bk_asr.relisten_groups import group_relisten_rows, relisten_targets
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate, MultiPassRowResult, RowRetranscribeResult, apply_multipass_context_ranking,
    with_verification_spans,
)
from app.core.subtitle_processor.review_assistant import PRIORITY_HIGH, build_review_queue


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

    def test_corroborated_original_beats_a_single_family_edge_cut(self):
        old = MultiPassCandidate("扉を開けてください。", ["Whisper", "Qwen"], matches_rejected=True, fit="good")
        cut = MultiPassCandidate("を開けてください", ["扩窗±1s·Whisper"], fit="good")
        row = MultiPassRowResult(0, "1", 0, 1000, old.text, [cut, old], recommended_text=cut.text)
        for result in (apply_multipass_context_ranking(row), MultiPassRowResult.from_dict(row.to_dict())):
            self.assertTrue(result.needs_audition)
            self.assertFalse(result.recommended_text)
            self.assertIn("建议保留旧文", result.status_note)
            self.assertEqual(result.whisper_text, cut.text)
        unrelated = replace(cut, text="窓を閉めてください")
        self.assertFalse(apply_multipass_context_ranking(replace(row, candidates=[unrelated, old])).needs_audition)
        others = [replace(cut, text=f"候補{i}") for i in range(4)]
        selected = replace(row, candidates=[*others, cut, old]).texts_for_context()
        self.assertEqual(len(selected), 5)
        self.assertIn(old.text, selected)
        self.assertIn(cut.text, selected)

    def test_unresolved_region_follows_children_and_respects_member_gaps(self):
        decisions = [
            dict(start_ms=1000, end_ms=7000, decision="kept", reason="suspicious_known_phrase_retry_failed"),
            dict(start_ms=9000, end_ms=10000, decision="retranscribed", repair_candidate=True),
        ]
        spans = unresolved_verification_spans(decisions)
        self.assertEqual(spans, ((1000, 7000),))
        c = MultiPassCandidate("この前から", ["Whisper"], fit="possible")
        row = MultiPassRowResult(0, "1", 1000, 4000, "旧文", [c], recommended_text=c.text)
        for start, end in ((1000, 4000), (4000, 7000)):
            result = with_verification_spans(replace(row, start_ms=start, end_ms=end), spans)
            restored = MultiPassRowResult.from_dict(result.to_dict())
            self.assertTrue(restored.needs_audition)
            self.assertEqual(restored.recommended_text, c.text)
            self.assertFalse(with_verification_spans(restored, ()).needs_audition)
        for alternative in (replace(c, fit="good"), replace(c, sources=["Whisper", "Qwen"])):
            self.assertFalse(with_verification_spans(replace(row, candidates=[alternative]), spans).needs_audition)
        for other in (replace(row, start_ms=6800, end_ms=8000),
                      replace(row, is_merged=True, member_spans=((0, 900), (7100, 8000)))):
            self.assertFalse(with_verification_spans(other, spans).unresolved_verification)
        single = RowRetranscribeResult(0, "1", 4000, 7000, "旧文", whisper_text=c.text)
        saved = with_verification_spans(single, spans).to_dict()
        self.assertTrue(RowRetranscribeResult.from_dict(saved).to_multipass_result().needs_audition)

    def test_queue_promotes_double_signals_with_actionable_row_bounds(self):
        def row(start, end, text):
            return dict(start_time=start, end_time=end, original_subtitle=text, translated_subtitle="译")
        data = {"1": row(0, 1500, "前"), "2": row(54000, 57000, "短い返事"),
                "3": row(58000, 72300, "ほら、めぐみ。")}
        weak = ASRVerificationEvidence("weak", start_ms=54000, end_ms=57000, primary_text="短い返事",
            error_category="recognition_error", suspect_type="weak_speech", reason_codes=["low_mean_word_probability"])
        stretch = ASRVerificationEvidence("stretch", start_ms=58600, end_ms=71000, primary_text="ら、",
            error_category="alignment_anomaly", suspect_type="alignment_anomaly", reason_codes=["stretched_short_word"])
        report = SimpleNamespace(evidence=[weak, stretch], audio_hash="")
        def promoted():
            return [(i.row_index, i.start_ms, i.end_ms) for i in build_review_queue(data, shadow_report=report)
                    if i.source == "verifier" and i.priority == PRIORITY_HIGH]
        self.assertEqual(promoted(), [(1, 54000, 57000), (2, 58000, 72300)])
        data["1"]["end_time"] = 53000
        data["4"] = row(60000, 65000, "別の字幕")
        self.assertEqual(promoted(), [])

    def test_unresolved_single_model_good_requires_audition_on_risky_readings(self):
        spans = ((0, 25_000),)
        row = ranked([self.good])
        expanded = replace(self.good, text="ここに座ってください。お茶を飲みましょう。")
        disagreement = MultiPassCandidate("バスが遅れます。", ["Qwen"], fit="possible")
        for sample in (replace(row, end_ms=24_290), replace(row, candidates=[expanded]),
                       replace(row, candidates=[self.good, disagreement])):
            pending = with_verification_spans(sample, spans)
            for result in (pending, MultiPassRowResult.from_dict(pending.to_dict())):
                self.assertTrue(result.needs_audition)
                self.assertTrue(result.recommended_text)
        self.assertFalse(with_verification_spans(row, spans).needs_audition)
        both = replace(self.good, sources=["Whisper", "Qwen"])
        self.assertFalse(with_verification_spans(replace(row, candidates=[both], end_ms=24_290), spans).needs_audition)

    def test_unresolved_interval_preserves_readings_members_and_orphaned_span(self):
        decision = dict(start_ms=1000, end_ms=7000, decision="kept", repair_candidate=True,
                        reason="repetition_retry_not_corroborated", text="旧文",
                        evidence=dict(retry_text="もっと。ぐるぐる回して。", verification_engine="qwen",
                                      verification_text="ぐるぐる回して。すごいね。"))
        regions = unresolved_verification_regions([
            dict(decision, evidence={}), decision, dict(decision, start_ms=9000, end_ms=11000),
        ], "run-1")
        def row(sid, start, end, text, status):
            return dict(segment_id=sid, start_time=start, end_time=end, original_subtitle=text, review_status=status)
        data = {"1": row("a", 1000, 3800, "私", ""), "2": row("b", 3800, 7000, "好き", "frozen"),
                "3": row("c", 6900, 8300, "次", "")}
        items = [i for i in build_review_queue(data, verification_regions=regions) if i.is_verification_region]
        interval, orphan = items
        self.assertEqual((interval.row_index, interval.start_ms, interval.end_ms), (-1, 1000, 7000))
        self.assertEqual(interval.priority, PRIORITY_HIGH)
        self.assertEqual((interval.candidate_a_text, interval.candidate_b_text),
                         (decision["evidence"]["retry_text"], decision["evidence"]["verification_text"]))
        self.assertIn("ぐるぐる回して", interval.plain_reason)
        self.assertEqual(interval.live_region_rows(data), [0])
        self.assertEqual(interval.live_region_rows(data, include_frozen=True), [0, 1])
        self.assertEqual(orphan.live_region_rows(data, include_frozen=True), [])
        data["1"]["original_subtitle"] = "新しい字幕"
        self.assertEqual(interval.live_region_rows(data), [])
        refreshed = build_review_queue(data, verification_regions=regions, dismissed_ids={interval.dismissal_key})
        self.assertFalse(next(i for i in refreshed if i.item_id == interval.item_id).is_dismissed)
        fallback = dict(decision, evidence=dict(decision["evidence"], verification_engine="whisper"))
        self.assertEqual(unresolved_verification_regions([fallback])[0].shared, ())

    def test_display_timing_uses_translation_density_and_normalized_word(self):
        data = {"1": dict(start_time=0, end_time=200, original_subtitle="え", translated_subtitle="你在做什么呢"),
                "2": dict(start_time=1000, end_time=19910, original_subtitle="しません!", translated_subtitle="不会")}
        flag = ASRVerificationEvidence("short", start_ms=0, end_ms=200, primary_text="え",
                                      error_category="recognition_error", reason_codes=["low_mean_word_probability"])
        tail = ASRVerificationEvidence("tail", start_ms=3000, end_ms=19910, primary_text="ん。",
                                      error_category="alignment_anomaly", reason_codes=["stretched_short_word"])
        items = build_review_queue(data, shadow_report=SimpleNamespace(evidence=[flag, tail], audio_hash=""))
        high = {i.row_index: i for i in items if i.priority == PRIORITY_HIGH and i.category == "alignment_anomaly"}
        self.assertIn("6 字", high[0].plain_reason)
        self.assertEqual((high[1].start_ms, high[1].end_ms), (1000, 19910))

    def test_report_counts_only_relistens_in_mixed_cache(self):
        from scripts.report_relisten_quality import summarize
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / "a.srt"
            srt.write_bytes(b"1\n00:00:00,000 --> 00:00:02,000\nOK\n")
            digest = sha256(srt.read_bytes()).hexdigest()
            state = root / "translation_state.json"
            state.write_text(json.dumps({"subtitle_path": str(srt), "segments": {}, "reviewed_subtitle": {
                "source_sha256": digest, "output_sha256": digest, "output_path": str(srt), "segment_ids": [],
            }}), encoding="utf-8")
            cache = root / "relisten_cache"
            cache.mkdir()
            single = RowRetranscribeResult(0, "1", 0, 2000, "旧文", whisper_text=self.good.text)
            (cache / state.name).write_text(json.dumps({"entries": {
                "compare|id": {"kind": "compare", "text": "诊断"},
                "single|id": {"data": single.to_dict()},
                "multipass|id": {"kind": "multipass", "data": ranked([self.good]).to_dict()},
            }}), encoding="utf-8")
            for replay in (False, True):
                output = StringIO()
                with redirect_stdout(output):
                    self.assertTrue(summarize(state, replay))
                self.assertIn("（1 行）", output.getvalue())
                if replay:
                    self.assertIn("回放 2 项重听记录", output.getvalue())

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
