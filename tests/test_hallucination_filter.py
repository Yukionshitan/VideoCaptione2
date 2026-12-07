import io
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application as qt_application

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.faster_whisper import FasterWhisperASR, clean_cjk_inline_spaces
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.hallucination_phrases import load_phrase_catalog
from app.core.utils.faster_whisper_runtime import ProgramInfo


THANKS = "ご視聴ありがとうございました。"
SUBSCRIBE = "チャンネル登録をお願いいたします。"


def evidence(text=THANKS, start=10.0, end=18.0, anomalous=True, **overrides):
    if anomalous:
        # Reproduces the reported clip: a Kanji stretched over seconds, followed
        # by an entire phrase squeezed into 20 ms, despite high token confidence.
        words = [
            {"word": "ご", "start": start, "end": start + 1.4, "probability": 0.0954},
            {"word": "視", "start": start + 1.4, "end": start + 1.52, "probability": 0.9683},
            {"word": "聴", "start": start + 1.52, "end": end - 0.02, "probability": 1.0},
            {"word": "ありがとうございました。", "start": end - 0.02, "end": end, "probability": 0.9688},
        ]
    else:
        duration = (end - start) / 4
        words = [{"word": word, "start": start + i * duration,
                  "end": start + (i + 1) * duration, "probability": 0.98}
                 for i, word in enumerate(("ご", "視", "聴", "ありがとうございました。"))]
    item = {"text": text, "start": start, "end": end, "words": words,
            "no_speech_prob": 0.0773, "avg_logprob": -0.6925}
    item.update(overrides)
    return item


def cue(item):
    return ASRDataSeg(item["text"], round(item["start"] * 1000), round(item["end"] * 1000))


def repeated_phrase(parts, timings):
    phrase = "".join(parts) + "。"
    time_ms = 10000
    cues, words = [], []
    for durations in timings:
        cue_start = time_ms
        for part, duration in zip(parts, durations, strict=True):
            word_end = time_ms + duration
            words.append({"word": part, "start": time_ms / 1000, "end": word_end / 1000,
                          "probability": .99})
            time_ms = word_end
        cues.append(ASRDataSeg(phrase, cue_start, time_ms))
    item = evidence(text=phrase * len(cues), start=10, end=time_ms / 1000,
                    words=words, compression_ratio=4.0)
    return cues, item


class HallucinationFilterTests(unittest.TestCase):
    def test_failed_repeat_decode_is_not_silence_and_looping_repair_is_not_a_replacement(self):
        cues, item = repeated_phrase(("ご視聴", "ありがとうございました"), [[20, 20]] * 7)
        config = {"supplementary_signals": True}
        for reply, reason in ((None, "repetition_retry_failed"), (cues, "repetition_retry_unconfirmed")):
            with self.subTest(reason=reason):
                decisions = []
                kept, removed = filter_hallucinations(
                    cues, [item], config, language="ja", decisions=decisions,
                    retranscribe=lambda *_: reply,
                )
                self.assertEqual((kept, removed), (cues, []))
                self.assertEqual(decisions[-1]["reason"], reason)
        kept, removed = filter_hallucinations(cues, [item], config, language="ja", retranscribe=lambda *_: [])
        self.assertEqual(kept, [])
        self.assertEqual(len(removed), len(cues))
        for other in (None, [], [ASRDataSeg("待って。", cues[0].start_time, cues[-1].end_time)]):
            with self.subTest(other=other):
                kept, _ = filter_hallucinations(
                    cues, [item], config, language="ja",
                    retranscribe=lambda *_: [], verify_repair=lambda *_: other,
                )
                self.assertEqual(kept, [] if other == [] else cues)

    def test_strong_phrase_requires_usable_verification_within_its_interval(self):
        item = evidence()
        seg = cue(item)
        for retry in (None, [ASRDataSeg("あ" * 96, seg.start_time, seg.end_time)]):
            decisions = []
            kept, removed = filter_hallucinations(
                [seg], [item], language="ja", duration=30, decisions=decisions,
                verify_phrase=lambda *_: retry,
            )
            self.assertEqual((kept, removed), ([seg], []))
            self.assertEqual(decisions[0]["reason"], "suspicious_known_phrase_retry_failed")
        neighbor = ASRDataSeg(THANKS, seg.end_time, seg.end_time + 400)
        kept, removed = filter_hallucinations(
            [seg, neighbor], [item], language="ja", duration=30, verify_phrase=lambda *_: [neighbor],
        )
        self.assertEqual(kept, [neighbor])
        self.assertEqual(len(removed), 1)
        decisions = []
        region = (seg.start_time, seg.end_time)
        kept, removed = filter_hallucinations(
            [seg], [item], language="ja", duration=30, decisions=decisions,
            verify_phrase=lambda *_: [seg], verification_sources={region: "whisper"},
        )
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(decisions[0]["reason"], "phrase_repeated_by_whisper")
        self.assertFalse(decisions[0]["evidence"]["verification_confirmed"])

    def test_isolated_greeting_can_be_confirmed_and_end_of_file_is_not_measured_silence(self):
        text = "お疲れ様でした。"
        prev = evidence(text="前の台詞", start=0, end=1, anomalous=False)
        last = evidence(text=text, start=1.1, end=10.1, words=[], avg_logprob=-0.2)
        cues = [cue(prev), cue(last)]
        cfg = {"known_only": True}
        verify = Mock(return_value=[])
        self.assertEqual(filter_hallucinations(cues, [prev, last], cfg, language="ja", duration=10.1,
                                               verify_phrase=verify), (cues, []))
        verify.assert_not_called()
        for reply, expected in (([cues[1]], cues), ([], cues[:1]), (None, cues)):
            kept, _ = filter_hallucinations(cues, [prev, last], cfg, language="ja", duration=25,
                                            verify_phrase=lambda *_: reply)
            self.assertEqual(kept, expected)

    def test_long_outro_sequence_with_dialogue_suffix_is_not_a_catalog_phrase(self):
        catalog = load_phrase_catalog("ja")
        repeated = THANKS * 64
        self.assertTrue(catalog.matches(repeated))
        self.assertFalse(catalog.matches(repeated + "と話した。"))

    def test_outro_introduced_by_repair_is_held_for_review(self):
        cues, item = repeated_phrase(["母", "さん", "です"], [[10, 10, 10]] * 8)
        replacement = ASRDataSeg("気まぐれプリンス ご視聴ありがとうございました。",
                                 cues[0].start_time, cues[-1].end_time)
        decisions = []
        kept, removed = filter_hallucinations(cues, [item], {"supplementary_signals": True},
                                               language="ja", decisions=decisions,
                                               retranscribe=lambda *_: [replacement])
        self.assertEqual(removed, [])
        self.assertEqual(kept, cues)
        self.assertEqual(decisions[-1]["reason"], "repetition_retry_introduced_phrase")
        self.assertEqual(decisions[-1]["evidence"]["retry_text"], replacement.text)

    def test_next_video_outro_with_bad_timing_is_verified(self):
        item = evidence(text="次の動画でお会いしましょう。")
        seg = cue(item)
        self.assertEqual(filter_hallucinations([seg], [item], language="ja"), ([seg], []))
        verify = Mock(return_value=[])
        kept, removed = filter_hallucinations([cue(item)], [item], language="ja", verify_phrase=verify)
        verify.assert_called_once()
        self.assertFalse(kept)
        self.assertEqual(removed[0]["reason"], "known_phrase_unconfirmed_on_retry")

    def test_single_kana_at_impossible_rate_can_be_repaired_or_left_uncovered(self):
        words = [{"word": "ビ", "start": 10 + n * .02, "end": 10 + (n + 1) * .02,
                  "probability": .99} for n in range(30)]
        item = evidence(text="ビ" * 30, start=10, end=10.6, words=words)
        loop, following = cue(item), ASRDataSeg("警告。", 10800, 11200)
        config = {"supplementary_signals": True}
        kept, removed = filter_hallucinations([loop, following], [item], config)
        self.assertEqual(kept, [following])
        self.assertEqual(removed[0]["reason"], "collapsed_kana_alignment")
        verified = ASRDataSeg("ピピ。", 10000, 10500)
        kept, _ = filter_hallucinations([loop, following], [item], config,
                                         retranscribe=lambda *_: [verified, following])
        self.assertEqual([s.text for s in kept], ["ピピ。", "警告。"])
        for restrictive in ({"enabled": False}, {"known_only": True}, {"supplementary_signals": False}):
            self.assertEqual(filter_hallucinations([loop], [item], {**config, **restrictive}), ([loop], []))

    def test_short_or_normally_timed_kana_repetitions_survive(self):
        for syllable, count, step in [("ピ", 2, .02), ("あ", 20, .13)]:
            words = [{"word": syllable, "start": i * step, "end": (i + 1) * step, "probability": .99}
                     for i in range(count)]
            item = evidence(text=syllable * count, start=0, end=count * step, words=words)
            seg = cue(item)
            self.assertEqual(filter_hallucinations([seg], [item], {"supplementary_signals": True}), ([seg], []))

    def test_long_laughter_loop_with_leading_kana_requires_a_usable_repair(self):
        words = [{"word": "え" if i == 0 else "へ", "start": 5 + i * .02, "end": 5 + (i+1) * .02}
                 for i in range(100)]
        item = evidence(text="え" + "へ" * 99, start=5, end=7, words=words, compression_ratio=33.6)
        seg = cue(item)
        decisions = []
        kept, removed = filter_hallucinations([seg], [item], {"supplementary_signals": True},
                                               decisions=decisions, retranscribe=lambda *_: [seg])
        self.assertEqual((kept, removed), ([seg], []))
        self.assertTrue(decisions[-1]["repair_candidate"])
        self.assertEqual(decisions[-1]["reason"], "repetition_retry_unconfirmed")

    def test_high_risk_outro_requires_independent_verification(self):
        item = evidence()
        seg = cue(item)
        for reply in (None, [seg]):
            verify = Mock(return_value=reply)
            self.assertEqual(filter_hallucinations([seg], [item], verify_phrase=verify), ([seg], []))
            verify.assert_called_once_with(seg.start_time, seg.end_time)
        self.assertEqual(filter_hallucinations([seg], [item]), ([seg], []))
        kept, removed = filter_hallucinations([seg], [item], verify_phrase=lambda *_: [])
        self.assertEqual(kept, [])
        self.assertEqual(removed[0]["reason"], "known_phrase_unconfirmed_on_retry")

    def test_genuine_thanks_and_subscription_with_normal_alignment_are_kept(self):
        for text in (THANKS, SUBSCRIBE, "感谢观看", "Thank you for watching!"):
            with self.subTest(text=text):
                item = evidence(text=text, start=3.0, end=5.0, anomalous=False)
                segment = cue(item)
                kept, removed = filter_hallucinations([segment], [item])
                self.assertEqual(kept, [segment])
                self.assertEqual(removed, [])

    def test_real_repeated_phrases_are_not_rejected_for_repetition(self):
        items = [evidence(start=3.0, end=5.0, anomalous=False),
                 evidence(start=9.0, end=11.0, anomalous=False)]
        segments = [cue(item) for item in items]
        self.assertEqual(filter_hallucinations(segments, items), (segments, []))

    def test_quiet_speech_with_normal_timing_is_kept_even_with_weak_words(self):
        for text in (THANKS, "静かな台詞です。"):
            with self.subTest(text=text):
                item = evidence(text=text, start=3.0, end=5.0, anomalous=False)
                for word in item["words"]:
                    word["probability"] = 0.05
                segment = cue(item)
                self.assertEqual(filter_hallucinations([segment], [item]), ([segment], []))

    def test_unlisted_hallucination_needs_both_weak_words_and_bad_timing(self):
        item = evidence(text="別の作り話です。")
        for word in item["words"]:
            word["probability"] = 0.05
        kept, removed = filter_hallucinations([cue(item)], [item])
        self.assertEqual(kept, [])
        self.assertEqual(removed[0]["reason"], "weak_acoustics_with_anomalous_alignment_and_gaps")
        for word in item["words"]:
            word["probability"] = 0.99
        segment = cue(item)
        self.assertEqual(filter_hallucinations([segment], [item]), ([segment], []))

    def test_unlisted_outro_with_high_no_speech_and_bad_timing_is_removed(self):
        item = evidence(text="それでは次の動画でまた会いましょう。", no_speech_prob=0.7, avg_logprob=-0.94)
        kept, removed = filter_hallucinations([cue(item)], [item])
        self.assertEqual(kept, [])
        self.assertEqual(removed[0]["reason"], "weak_acoustics_with_anomalous_alignment_and_gaps")

    def test_phrase_without_word_evidence_is_kept(self):
        for words in (None, [], [{"word": THANKS, "start": 3, "end": 12}]):
            with self.subTest(words=words):
                item = evidence(words=words)
                segment = cue(item)
                self.assertEqual(filter_hallucinations([segment], [item]), ([segment], []))

    def test_anomalous_dialogue_quoting_outro_is_kept(self):
        item = evidence(text="彼は「ご視聴ありがとうございました」と言った。")
        segment = cue(item)
        self.assertEqual(filter_hallucinations([segment], [item]), ([segment], []))

    def test_continuous_dialogue_is_kept_when_outro_has_no_surrounding_gaps(self):
        items = [evidence(text="話の前半", start=8.0, end=10.0, anomalous=False),
                 evidence(), evidence(text="話の後半", start=18.0, end=20.0, anomalous=False)]
        segments = [cue(item) for item in items]
        self.assertEqual(filter_hallucinations(segments, items), (segments, []))

    def test_adjacent_bad_outros_and_normal_neighbors(self):
        items = [evidence(text="今日はいい天気です。", start=1.0, end=3.0, anomalous=False),
                 evidence(start=10.0, end=18.0), evidence(text=SUBSCRIBE, start=18.0, end=26.0),
                 evidence(text="次の場面です。", start=30.0, end=32.0, anomalous=False)]
        segments = [cue(item) for item in items]
        kept, removed = filter_hallucinations(segments, items, verify_phrase=lambda *_: [])
        self.assertEqual(kept, [segments[0], segments[3]])
        self.assertEqual(len(removed), 2)
        self.assertEqual([(s.start_time, s.end_time) for s in kept], [(1000, 3000), (30000, 32000)])

    def test_mixed_real_dialogue_is_not_removed_with_outro(self):
        item = evidence(text="これは本当の台詞です。" + THANKS)
        segment = cue(item)
        self.assertEqual(filter_hallucinations([segment], [item]), ([segment], []))

    def test_two_outros_in_one_raw_segment_match_after_punctuation_normalization(self):
        item = evidence(text=THANKS + "\n" + SUBSCRIBE)
        segments = [ASRDataSeg(THANKS, 10000, 14000), ASRDataSeg(SUBSCRIBE, 14000, 18000)]
        self.assertEqual(filter_hallucinations(segments, [item], verify_phrase=lambda *_: [])[0], [])

    def test_word_cues_are_removed_without_touching_same_word_at_another_time(self):
        item = evidence()
        segments = [ASRDataSeg("ご", 2000, 2200), ASRDataSeg("ご", 10000, 11400),
                    ASRDataSeg("視聴", 11400, 17980), ASRDataSeg("ありがとうございました。", 17980, 18000)]
        kept, removed = filter_hallucinations(segments, [item], verify_phrase=lambda *_: [])
        self.assertEqual(kept, segments[:1])
        self.assertEqual(len(removed), 3)

    def test_no_speech_requires_low_decoding_confidence_as_well(self):
        for confidence, expected_removed in ((-1.2, 1), (-0.2, 0)):
            with self.subTest(confidence=confidence):
                item = evidence(text="別の誤認識", words=None, no_speech_prob=0.95, avg_logprob=confidence)
                kept, removed = filter_hallucinations([cue(item)], [item])
                self.assertEqual(len(removed), expected_removed)
                self.assertEqual(len(kept), 1 - expected_removed)

    def test_repetition_repair_tolerates_minor_neighbor_boundary_graze(self):
        cues, item = repeated_phrase(["貴様", "の", "強さ", "の", "秘密"], [[10, 10, 10, 10, 10]] * 8)
        loop_end = cues[-1].end_time
        # Trailing neighbor starts 300ms before the loop ends (dur 4700ms > 4*300ms) -> minor graze
        neighbor = ASRDataSeg("次の正常な台詞。", loop_end - 300, loop_end + 4400)
        decisions = []
        replacement = ASRDataSeg("復元した台詞。", cues[0].start_time, loop_end)
        kept, removed = filter_hallucinations(
            [*cues, neighbor], [item], {"supplementary_signals": True},
            language="ja", decisions=decisions,
            retranscribe=lambda *_: [replacement],
        )
        self.assertEqual(decisions[-1]["decision"], "retranscribed")
        self.assertEqual([c.text for c in kept], ["復元した台詞。", "次の正常な台詞。"])
        # Replacement must be clamped so it does not overlap the grazing neighbor
        self.assertLessEqual(kept[0].end_time, neighbor.start_time)
        self.assertEqual(len(removed), len(cues))

        # Substantial/interior unmapped overlap (>500ms) must still fail-safe with cue_mapping_mismatch
        interior = ASRDataSeg("内部の別台詞。", cues[0].start_time + 50, cues[0].start_time + 300)
        decisions_bad = []
        kept_bad, removed_bad = filter_hallucinations(
            [*cues, interior], [item], {"supplementary_signals": True},
            language="ja", decisions=decisions_bad,
            retranscribe=lambda *_: [replacement],
        )
        self.assertEqual(decisions_bad[-1]["reason"], "cue_mapping_mismatch")
        self.assertEqual(removed_bad, [])
        self.assertEqual(kept_bad, [*cues, interior])

    def test_repetition_repair_handles_trailing_punctuation_word_timestamp(self):
        words = []
        cues = []
        t = 10000
        for idx in range(5):
            dur = 20 if idx >= 2 else 250
            w_end = t + dur
            words.append({"word": "そして", "start": t / 1000, "end": w_end / 1000, "probability": 0.9})
            p_end = w_end + (540 if idx == 4 else 10)
            words.append({"word": "...", "start": w_end / 1000, "end": p_end / 1000, "probability": 0.0})
            cues.append(ASRDataSeg("そして...", t, p_end))
            t = p_end
        item = evidence(text="そして..." * 5, start=10.0, end=t / 1000, words=words, compression_ratio=3.5)
        decisions = []
        kept, removed = filter_hallucinations(
            cues, [item], {"supplementary_signals": True},
            language="ja", decisions=decisions,
            retranscribe=lambda s, e: [ASRDataSeg("どうして?", s, e)],
        )
        self.assertEqual(decisions[-1]["decision"], "retranscribed")
        self.assertEqual([c.text for c in kept], ["そして...", "そして...", "どうして?"])
        self.assertEqual(len(removed), 3)

    def test_two_char_rapid_loop_detected_and_empty_overlap_not_unresolved(self):
        words = [
            {"word": "OK!", "start": 10.0 + i * 0.4, "end": 10.3 + i * 0.4, "probability": 0.8}
            for i in range(5)
        ] + [
            {"word": "OK!", "start": 14.0, "end": 14.0, "probability": 0.7},
            {"word": "OK!", "start": 16.0, "end": 16.0, "probability": 0.7},
            {"word": "OK!", "start": 16.5, "end": 16.5, "probability": 0.7},
        ]
        item = evidence(text="OK!" * 8, start=10.0, end=16.5, words=words, compression_ratio=2.2)
        intact_cues = [ASRDataSeg("OK!", round(w["start"] * 1000), round(w["end"] * 1000)) for w in words[:5]]
        # When SRT omits 0ms tail words, no cues overlap the loop window -> NOT an unresolved repetition
        decisions_empty = []
        kept, removed = filter_hallucinations(
            intact_cues, [item], {"supplementary_signals": True},
            language="ja", decisions=decisions_empty,
            retranscribe=lambda s, e: [],
        )
        self.assertEqual(kept, intact_cues)
        self.assertEqual(removed, [])
        self.assertFalse(decisions_empty[-1]["repair_candidate"])
        self.assertEqual(decisions_empty[-1]["reason"], "no_overlapping_cues")

        # When SRT contains collapsed tail cues -> repaired while preserving intact OK! prefix
        tail_cues = [ASRDataSeg("OK!", 14000, 14020), ASRDataSeg("OK!", 16000, 16020), ASRDataSeg("OK!", 16480, 16500)]
        decisions_hit = []
        kept2, removed2 = filter_hallucinations(
            [*intact_cues, *tail_cues], [item], {"supplementary_signals": True},
            language="ja", decisions=decisions_hit,
            retranscribe=lambda s, e: [ASRDataSeg("よし!", s, e)],
        )
        self.assertEqual(decisions_hit[-1]["decision"], "retranscribed")
        self.assertEqual([c.text for c in kept2], ["OK!"] * 5 + ["よし!"])
        self.assertEqual(len(removed2), 3)

    def test_ja_catalog_v5_combined_outros_and_isolated_greetings_vs_real_speech(self):
        catalog = load_phrase_catalog("ja")
        self.assertTrue(catalog.matches("お疲れ様でした。ご視聴ありがとうございました。"))
        self.assertTrue(catalog.matches("最後までご覧いただきありがとうございます。次の動画で会いましょう!"))
        self.assertFalse(catalog.matches("お疲れ様でした。"))
        self.assertTrue(catalog.matches_isolated("お疲れ様でした。"))
        self.assertTrue(catalog.matches_isolated("おやすみなさい!おやすみなさい!"))
        self.assertTrue(catalog.matches_isolated("私はあなたを愛しています。"))
        self.assertTrue(catalog.matches_isolated("おやすみ..."))
        self.assertFalse(catalog.matches("はい、お疲れ様でした。初出演で感想を聞かせてください。"))
        self.assertFalse(catalog.matches_isolated("はい、お疲れ様でした。初出演で感想を聞かせてください。"))

        # Combined outro with one-sided long gap + 720ms SRT linger on trailing cue removes BOTH cues cleanly
        words_121 = [
            {"word": "最後まで", "start": 20.0, "end": 21.0, "probability": 0.05},
            {"word": "ご覧", "start": 21.0, "end": 21.5, "probability": 0.7},
            {"word": "いただき", "start": 21.5, "end": 21.5, "probability": 0.7},
            {"word": "ありがとうございます。", "start": 21.5, "end": 22.5, "probability": 0.8},
            {"word": "次", "start": 23.0, "end": 23.8, "probability": 0.2},
            {"word": "の動画", "start": 23.8, "end": 24.4, "probability": 0.8},
            {"word": "で", "start": 24.4, "end": 24.4, "probability": 0.7},
            {"word": "会いましょう!", "start": 24.4, "end": 24.4, "probability": 0.9},
        ]
        meta = [
            evidence(text="前の台詞。", start=1.0, end=3.0, anomalous=False),
            evidence(
                text="最後までご覧いただきありがとうございます。次の動画で会いましょう!",
                start=20.0, end=24.4, words=words_121, avg_logprob=-0.65,
            ),
            evidence(text="次の台詞。", start=25.4, end=27.0, anomalous=False),
        ]
        cues = [
            cue(meta[0]),
            ASRDataSeg("最後までご覧いただきありがとうございます。", 20000, 22500),
            ASRDataSeg("次の動画で会いましょう!", 23000, 25120),  # +720ms SRT linger before next seg at 25400
            cue(meta[2]),
        ]
        decisions = []
        kept, removed = filter_hallucinations(
            cues, meta, {"supplementary_signals": True, "gap_seconds": 1.5},
            language="ja", duration=60.0, decisions=decisions, verify_phrase=lambda *_: [],
        )
        self.assertEqual([c.text for c in kept], ["前の台詞。", "次の台詞。"])
        self.assertEqual(len(removed), 2)
        self.assertEqual(decisions[0]["unmatched_cues"], 0)

        # Normal-timed real interview greeting between close dialogue MUST survive
        real_interview = [
            evidence(text="今日の撮影どうでしたか?", start=10.0, end=12.0, anomalous=False),
            evidence(text="お疲れ様でした。", start=12.3, end=13.5, anomalous=False, avg_logprob=-0.2),
            evidence(text="ありがとうございました。", start=13.8, end=15.0, anomalous=False),
        ]
        real_cues = [cue(x) for x in real_interview]
        kept_real, removed_real = filter_hallucinations(
            real_cues, real_interview, {"supplementary_signals": True, "gap_seconds": 1.5},
            language="ja", duration=60.0, verify_phrase=lambda *_: [],
        )
        self.assertEqual(kept_real, real_cues)
        self.assertEqual(removed_real, [])

    def test_stage2_unlisted_extreme_anomaly_requires_verification(self):
        words = [
            {"word": "あ", "start": 30.0, "end": 31.1, "probability": 0.07},
            {"word": "なた", "start": 31.1, "end": 32.2, "probability": 0.02},
            {"word": "は", "start": 32.2, "end": 32.3, "probability": 0.68},
            {"word": "何", "start": 32.3, "end": 33.2, "probability": 0.08},
            {"word": "を", "start": 33.2, "end": 33.8, "probability": 0.48},
            {"word": "して", "start": 33.8, "end": 34.3, "probability": 0.44},
            {"word": "います", "start": 34.3, "end": 34.3, "probability": 0.48},
            {"word": "か?", "start": 34.3, "end": 51.8, "probability": 0.92},
        ]
        item = evidence(
            text="あなたは何をしていますか?", start=30.0, end=51.8,
            words=words, avg_logprob=-0.99, no_speech_prob=0.1,
        )
        seg = cue(item)
        cfg = {"supplementary_signals": True, "gap_seconds": 1.5}

        # Fail-safe keep without verifier
        decs_none = []
        kept_none, rem_none = filter_hallucinations([seg], [item], cfg, language="ja", decisions=decs_none)
        self.assertEqual((kept_none, rem_none), ([seg], []))
        self.assertEqual(decs_none[0]["reason"], "suspicious_unlisted_unverified")

        # Keep when Stage-2 confirms real speech
        kept_ok, rem_ok = filter_hallucinations(
            [seg], [item], cfg, language="ja",
            verify_phrase=lambda s, e: [ASRDataSeg("あなたは何をしていますか?", s, e)],
        )
        self.assertEqual((kept_ok, rem_ok), ([seg], []))

        # Filter when Stage-2 contradicts
        kept_bad, rem_bad = filter_hallucinations(
            [seg], [item], cfg, language="ja", verify_phrase=lambda s, e: [],
        )
        self.assertEqual(kept_bad, [])
        self.assertEqual(rem_bad[0]["reason"], "unlisted_hallucination_unconfirmed_on_retry")

        # Genuine slow speech with healthy avg_logprob=-0.26 is never flagged
        real_slow = {**item, "avg_logprob": -0.26}
        called = []
        kept_real, rem_real = filter_hallucinations(
            [seg], [real_slow], cfg, language="ja",
            verify_phrase=lambda s, e: called.append((s, e)) or [],
        )
        self.assertEqual((kept_real, rem_real), ([seg], []))
        self.assertEqual(called, [])


class EngineMetadataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        folder = Path(self.directory.name)
        self.audio = folder / "source.wav"
        self.audio.write_bytes(b"audio")
        executable = folder / "engine.exe"
        executable.touch()
        info = ProgramInfo(str(executable), "r245.4", "--batched --vad_method --word_timestamps "
                           "--condition_on_previous_text --output_format [{json,srt} ...]", "test-engine")
        inspection = patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=info)
        inspection.start()
        self.addCleanup(inspection.stop)
        cache = patch("app.core.bk_asr.base.CacheManager")
        self.cache = cache.start().return_value
        self.cache.get_asr_result.return_value = None
        self.addCleanup(cache.stop)
        self.engine = FasterWhisperASR(str(self.audio), str(executable), "large-v3", str(folder),
                                       language="ja", device="cuda", use_cache=True,
                                       audit_dir=folder / "audit")

    def process(self, command, metadata=True, code=0, **kwargs):
        path = Path(command[command.index("-l") - 1])
        item = evidence()
        data = ASRData([ASRDataSeg("実際の台詞", 1000, 3000), cue(item)])
        path.with_suffix(".srt").write_text(data.to_srt(), encoding="utf-8-sig")
        if metadata:
            path.with_suffix(".json").write_text(json.dumps({"segments": [item]}), encoding="utf-8")
        process = Mock()
        process.stdout = io.BytesIO(b"out of memory\n" if code else b"100%\n")
        process.wait.return_value = process.poll.return_value = code
        return process

    def test_cli_requests_both_formats_and_word_metadata_even_for_sentence_output(self):
        command = self.engine._build_command(str(self.audio))
        index = command.index("--output_format")
        self.assertEqual(command[index + 1:index + 3], ["srt", "json"])
        self.assertEqual(command[command.index("--word_timestamps") + 1], "true")
        self.assertIn("--sentence", command)
        self.assertEqual(command[command.index("--one_word") + 1], "0")

    def test_auto_japanese_spacing_with_filter_disabled_preserves_raw_digest(self):
        import hashlib
        self.engine.language = "auto"
        self.engine.hallucination_config = replace(self.engine.hallucination_config, enabled=False)
        path = self.audio.with_suffix(".srt")
        original = ASRData([ASRDataSeg("行 くわよ!", 1000, 2000)]).to_srt()
        path.write_text(original, encoding="utf-8")
        path.with_suffix(".json").write_text('{"language":"ja","segments":[]}', encoding="utf-8")
        output = self.engine._filter_output(path)
        track = self.engine.last_evidence_track
        self.assertEqual(self.engine._make_segments(output)[0].text, "行くわよ!")
        self.assertEqual(track.subtitle_projection.cues[0].text, "行くわよ!")
        self.assertEqual(track.raw_evidence.raw_srt_sha256, hashlib.sha256(original.encode()).hexdigest())

    def test_newly_available_qwen_changes_auto_language_cache_identity(self):
        self.engine.language = "auto"
        key = self.engine._get_key()
        qwen = Path(self.engine.model_dir) / "sherpa-onnx-qwen3-asr-test"
        qwen.mkdir()
        (qwen / "decoder.int8.onnx").touch()
        self.assertNotEqual(key, self.engine._get_key())

    def test_wrapped_decoder_cue_keeps_both_source_lines_after_filtering(self):
        self.engine.repair_model = "large-v3"
        self.engine.shared_split_input = True
        path = self.audio.with_suffix(".srt")
        source = "最初の台詞\n次の台詞"
        wrapped = ASRData([
            ASRDataSeg(source, 1000, 3000),
            ASRDataSeg("ご視聴\nありがとうございました。", 10000, 18000),
        ]).to_srt()
        path.write_text(wrapped, encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps({"language": "ja", "segments": [evidence()]}), encoding="utf-8")
        with patch.object(self.engine, "_verify_phrases_many", return_value={(10000, 18000): []}):
            rows = self.engine._make_segments(self.engine._filter_output(path))
        self.assertEqual([(c.text, c.translated_text or "") for c in rows], [(source, "")])
        self.assertEqual([c.text for c in self.engine.last_evidence_track.subtitle_projection.cues], [source])

    def test_unmapped_surviving_phrase_is_reported_as_pending_and_not_cached(self):
        item = evidence()
        extended = ASRDataSeg(THANKS, 10000, 20000)
        decisions = []
        kept, removed = filter_hallucinations(
            [extended], [item], decisions=decisions, verify_phrase=lambda *_: [],
        )
        self.assertEqual((kept, removed), ([extended], []))
        self.engine._save_filter_report("checked", decisions, removed)
        summary = self.engine.last_run["hallucination_check"]
        self.assertEqual(summary["unmapped_regions"], 1)
        self.assertEqual(summary["unresolved_regions"], 1)
        self.assertFalse(self.engine._can_cache_result())

    def test_run_cleans_before_caching_and_cache_hit_preserves_the_clean_result(self):
        self.engine.repair_model = "large-v3"
        with patch.object(self.engine, "_verify_phrases_many", return_value={(10000, 18000): []}), \
                patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.process) as start:
            with self.assertLogs("faster_whisper", level="WARNING"):
                data = self.engine.run()
            cached_srt = self.cache.set_asr_result.call_args.args[2]
            self.assertNotIn(THANKS, cached_srt)
            self.assertEqual([s.text for s in data.segments], ["実際の台詞"])
            self.assertEqual(self.engine.last_run["hallucination_check"]["removed_cues"], 1)
            self.cache.get_asr_result.return_value = cached_srt
            cached = self.engine.run()
            self.assertEqual([s.text for s in cached.segments], ["実際の台詞"])
            self.assertEqual(start.call_count, 1)

    def test_unconfirmed_repair_keeps_source_and_is_retried_instead_of_cached(self):
        cues, item = repeated_phrase(("ご", "め", "んな", "さい"), [
            (300, 200, 200, 200), (0, 0, 100, 120), (0, 0, 80, 100),
        ])
        self.engine.repair_model = "large-v3"
        self.engine.hallucination_config = replace(self.engine.hallucination_config, supplementary_signals=True)

        def primary(command, **kwargs):
            process = self.process(command, **kwargs)
            path = Path(command[command.index("-l") - 1])
            path.with_suffix(".srt").write_text(ASRData(cues).to_srt(), encoding="utf-8")
            path.with_suffix(".json").write_text(json.dumps({"segments": [item]}), encoding="utf-8")
            return process

        replacement = ASRDataSeg("別の台詞", cues[1].start_time, cues[-1].end_time)
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=primary), \
                patch.object(self.engine, "_retranscribe", side_effect=[None, [replacement]]) as retry:
            result = self.engine.run()
            self.assertEqual([cue.text for cue in result], [cue.text for cue in cues])
            self.cache.set_asr_result.assert_not_called()
            summary = self.engine.last_run["hallucination_check"]
            self.assertEqual(summary["unresolved_repetitions"], 1)
            self.assertTrue(summary["report_path"].endswith("-unresolved.json"))

            result = self.engine.run()
            self.assertEqual([cue.text for cue in result], [cues[0].text, replacement.text])
            self.assertEqual(retry.call_count, 2)
            self.cache.set_asr_result.assert_called_once()
            summary = self.engine.last_run["hallucination_check"]
            self.assertEqual(summary["repaired_regions"], 1)
            self.assertTrue(Path(summary["report_path"]).is_file())

    def test_multi_file_repair_dispatch_preserves_unconfirmed_source_and_cache_policy(self):
        cues, item = repeated_phrase(("ご", "め", "んな", "さい"), [
            (300, 200, 200, 200), (0, 0, 100, 120), (0, 0, 80, 100),
        ])
        self.engine.repair_model = "large-v3"
        self.engine.program_info = replace(self.engine.program_info,
                                           help_text=self.engine.program_info.help_text + " audio [audio ...]")
        self.engine.hallucination_config = replace(self.engine.hallucination_config, supplementary_signals=True)
        replacement = ASRDataSeg("別の台詞", cues[1].start_time, cues[-1].end_time)
        attempts = []

        def primary(command, **kwargs):
            process = self.process(command, **kwargs)
            path = Path(command[command.index("-l") - 1])
            path.with_suffix(".srt").write_text(ASRData(cues).to_srt(), encoding="utf-8")
            path.with_suffix(".json").write_text(json.dumps({"segments": [item]}), encoding="utf-8")
            return process

        def repair(regions, callback):
            attempts.append(regions)
            return {region: None if len(attempts) == 1 else [replacement] for region in regions}

        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=primary), \
                patch.object(self.engine, "_retranscribe_many", side_effect=repair), \
                patch.object(self.engine, "_retranscribe") as single:
            self.assertEqual([cue.text for cue in self.engine.run()], [cue.text for cue in cues])
            self.cache.set_asr_result.assert_not_called()
            self.assertEqual(self.engine.last_run["hallucination_check"]["unresolved_repetitions"], 1)
            self.assertEqual([cue.text for cue in self.engine.run()], [cues[0].text, replacement.text])
            self.cache.set_asr_result.assert_called_once()
            self.assertTrue(all(attempts))
            single.assert_not_called()

    def test_repair_crosschecks_the_entire_replacement_on_its_own_window(self):
        cues, item = repeated_phrase(("ご", "め", "んな", "さい"), [
            (300, 200, 200, 200), (0, 0, 100, 120), (0, 0, 80, 100),
        ])
        path = self.audio.with_suffix(".srt")
        path.write_text(ASRData(cues).to_srt(), encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps({"segments": [item]}), encoding="utf-8")
        self.engine.repair_model = "large-v3"
        self.engine.shared_split_input = True
        self.engine.hallucination_config = replace(self.engine.hallucination_config, supplementary_signals=True)
        span = (cues[1].start_time, cues[-1].end_time)
        repeated = "何してん、何してん!"
        for proposed, family, reading, accepted in (
            (repeated, "whisper", repeated, False),
            (repeated, "qwen", "ああああああああ。", False),
            (repeated, "qwen", repeated, True),
            ("何してん!", "qwen", "ああああああああ。", False),
            ("はい。", "qwen", "はい、すぐに準備します。", False),
            ("実際の台詞。", "qwen", "実際の台詞!", True),
        ):
            with self.subTest(proposed=proposed, family=family, reading=reading):
                retry = ASRDataSeg(proposed, *span)
                def verify(regions, callback, language, *, sources):
                    self.assertIn(span, regions)
                    sources[span] = family
                    return {span: [ASRDataSeg(reading, *span)]}

                with patch.object(self.engine, "_resolve_verify_qwen_dir", return_value=path.parent), \
                        patch.object(self.engine, "_retranscribe", return_value=[retry]), \
                        patch.object(self.engine, "_verify_phrases_many", side_effect=verify):
                    actual = self.engine._make_segments(self.engine._filter_output(path))
                expected = [cues[0], retry] if accepted else cues
                self.assertEqual([c.text for c in actual], [c.text for c in expected])
                self.assertEqual(self.engine._can_cache_result(), accepted)
                summary = self.engine.last_run["hallucination_check"]
                self.assertEqual(summary["unresolved_repetitions"], int(not accepted))

    def test_local_retranscription_uses_sequential_decoding_and_absolute_timestamps(self):
        self.engine.repair_model = "large-v3"
        self.engine.output_dir = self.audio.parent / "primary-output"
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            if len(commands) == 2:
                path = Path(command[command.index("-l") - 1])
                path.with_suffix(".srt").write_text(
                    ASRData([ASRDataSeg("復元した台詞", 8500, 9700)]).to_srt(), encoding="utf-8"
                )
                path.with_suffix(".json").write_text('{"segments": []}', encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "")

        with patch("app.core.bk_asr.faster_whisper.subprocess.run", side_effect=run):
            result = self.engine._retranscribe(15000, 18000, None)
        self.assertEqual(commands[0][commands[0].index("-ss") + 1], "7.000")
        self.assertEqual(commands[1][commands[1].index("-m") + 1], str(self.engine.repair_model))
        self.assertNotIn("--batched", commands[1])
        self.assertEqual(commands[1][commands[1].index("--condition_on_previous_text") + 1], "false")
        self.assertEqual(commands[1][commands[1].index("-o") + 1], "source")
        self.assertEqual([(cue.start_time, cue.end_time) for cue in result], [(15500, 16700)])

    def test_filter_policy_change_invalidates_old_cache_keys(self):
        original = self.engine._get_key()
        with patch("app.core.bk_asr.faster_whisper.FILTER_VERSION", "new-policy"):
            self.assertNotEqual(original, self.engine._get_key())

    def test_repair_requires_complete_silence_and_rejects_truncated_subtitles(self):
        self.engine.repair_model = "large-v3"
        region = (15000, 18000)
        for srt, segments, code, expected in (
            ("1\n", [evidence()], 0, None),
            ("", [evidence()], 0, None),
            ("", [], 1, None),
            ("", [], 0, []),
        ):
            with self.subTest(srt=srt, segments=segments, code=code):
                def run(cmd, **_):
                    if "ffmpeg" in Path(cmd[0]).stem:
                        return subprocess.CompletedProcess(cmd, 0, "")
                    audio = Path(cmd[cmd.index("-l") - 1])
                    audio.with_suffix(".srt").write_text(srt, encoding="utf-8")
                    audio.with_suffix(".json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, code, "")

                with patch("app.core.bk_asr.faster_whisper.run_process", side_effect=run):
                    self.assertEqual(self.engine._retranscribe(*region, None), expected)
                    self.assertEqual(self.engine._retranscribe_many([region], None)[region], expected)

    def test_phrase_verification_distinguishes_silence_from_partial_output(self):
        self.engine.repair_model = "large-v3"
        region = (1000, 2000)
        for rc, segments, expected in ((1, [], None), (0, [{"text": THANKS}], None), (0, [], [])):
            with self.subTest(rc=rc, segments=segments):
                def process(cmd, **kwargs):
                    if "ffmpeg" in Path(cmd[0]).stem:
                        Path(cmd[-1]).touch()
                    else:
                        wav = Path(cmd[cmd.index("-l") - 1])
                        wav.with_suffix(".json").write_text(json.dumps({"segments": segments}), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, rc)
                with patch("app.core.bk_asr.faster_whisper.run_process", side_effect=process):
                    self.assertEqual(self.engine._verify_phrases_many([region], None)[region], expected)

    def test_filter_settings_and_phrase_content_change_cache_keys(self):
        original = self.engine._get_key()
        previous = self.engine.hallucination_config
        self.engine.hallucination_config = replace(previous, gap_seconds=1.5)
        self.assertNotEqual(original, self.engine._get_key())
        self.engine.hallucination_config = previous
        self.engine.phrase_catalog = replace(self.engine.phrase_catalog, fingerprint="changed-content")
        self.assertNotEqual(original, self.engine._get_key())

    def test_report_keeps_evidence_and_cache_hit_can_retrieve_summary(self):
        self.engine.repair_model = "large-v3"
        with patch.object(self.engine, "_verify_phrases_many", return_value={(10000, 18000): []}), \
                patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.process):
            with self.assertLogs("faster_whisper", level="WARNING"):
                self.engine.run()
        summary = self.engine.last_run["hallucination_check"]
        report = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(report["source"], "source.wav")
        self.assertIn("timing_score", report["decisions"][0]["evidence"])
        self.assertIn("phrase_fingerprint", report)
        self.cache.get_asr_result.return_value = self.cache.set_asr_result.call_args.args[2]
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen") as start:
            self.engine.run()
        start.assert_not_called()
        self.assertTrue(self.engine.last_run["cache_hit"])
        self.assertEqual(self.engine.last_run["hallucination_check"]["removed_cues"], 1)

    def test_disabled_filter_preserves_phrase_and_records_disabled_status(self):
        self.engine.hallucination_config = replace(self.engine.hallucination_config, enabled=False)
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.process):
            data = self.engine.run()
        self.assertIn(THANKS, [segment.text for segment in data.segments])
        self.assertEqual(self.engine.last_run["hallucination_check"]["status"], "disabled")

    def test_missing_metadata_does_not_delete_unverified_text(self):
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen",
                   side_effect=lambda cmd, **_: self.process(cmd, metadata=False)):
            with self.assertLogs("faster_whisper", level="WARNING"):
                srt = self.engine._run()
        self.assertIn(THANKS, srt)

    def test_cuda_fallback_cannot_reuse_metadata_from_the_failed_worker(self):
        def start(command, **kwargs):
            if Path(command[2]).name == "whisper_gpu_worker.py":
                config = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                Path(config["output_json"]).write_text(
                    json.dumps({"segments": [evidence()]}), encoding="utf-8",
                )
                process = Mock()
                process.stdout = io.BytesIO(b"out of memory\n")
                process.wait.return_value = process.poll.return_value = 1
                return process
            path = Path(command[command.index("-l") - 1]).with_suffix(".json")
            self.assertFalse(path.exists())
            return self.process(command, metadata=False)

        worker_spec = (Path(sys.executable), self.audio.parent, None)
        with (
            patch.object(self.engine, "_resolve_ct2_worker_spec", return_value=worker_spec),
            patch("app.core.bk_asr.faster_whisper.start_process", side_effect=start) as launch,
            self.assertLogs("faster_whisper", level="WARNING"),
        ):
            srt = self.engine._run()
        self.assertEqual(launch.call_count, 2)
        self.assertIn(THANKS, srt)

    def test_stage2_known_phrase_verification_requires_counter_evidence(self):
        # Normal-alignment isolated known outro with low first-word prob and avg_logprob < -0.45
        item = evidence(text=THANKS, start=86.8, end=88.54, anomalous=False, avg_logprob=-0.57)
        item["words"][0]["probability"] = 0.03
        seg = cue(item)
        balanced = {"supplementary_signals": True, "gap_seconds": 1.5}

        # 1) Without Stage 2 callback -> must NOT delete blindly
        decisions = []
        kept, removed = filter_hallucinations([seg], [item], balanced, decisions=decisions)
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(decisions[0]["reason"], "suspicious_known_phrase_unverified")

        # 2) Stage 2 callback fails/timeouts (returns None) -> fail-safe keep
        decisions = []
        kept, removed = filter_hallucinations([seg], [item], balanced, decisions=decisions,
                                              verify_phrase=lambda s, e: None)
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(decisions[0]["reason"], "suspicious_known_phrase_retry_failed")

        # 3) Stage 2 confirms real spoken outro -> keep!
        decisions = []
        kept, removed = filter_hallucinations(
            [seg], [item], balanced, decisions=decisions,
            verify_phrase=lambda s, e: [ASRDataSeg(THANKS, s, e)],
        )
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(decisions[0]["reason"], "known_phrase_verified_real")

        # 4) Stage 2 contradicts (empty or unrelated short sound like 'お!') -> filter!
        for retry_cues in ([], [ASRDataSeg("お!", 86510, 87410)], [ASRDataSeg(SUBSCRIBE, 86800, 88540)]):
            with self.subTest(retry=retry_cues):
                decisions = []
                kept, removed = filter_hallucinations(
                    [seg], [item], balanced, decisions=decisions,
                    verify_phrase=lambda s, e, rc=retry_cues: rc,
                )
                self.assertEqual(kept, [])
                self.assertEqual(len(removed), 1)
                self.assertEqual(removed[0]["reason"], "known_phrase_unconfirmed_on_retry")

        # 5) Conservative preset (supplementary_signals=False) never triggers Stage 2 verification
        called = []
        kept, removed = filter_hallucinations(
            [seg], [item], {"supplementary_signals": False, "gap_seconds": 1.5},
            verify_phrase=lambda s, e: called.append((s, e)) or [],
        )
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(called, [])

    def test_repair_command_skips_redundant_mdx_cold_start(self):
        self.engine.ff_mdx_kim2 = True
        self.engine.program_info = replace(self.engine.program_info,
                                           help_text=self.engine.program_info.help_text + " --ff_vocal_extract")
        primary = self.engine._build_command(str(self.audio))
        repair = self.engine._build_command(str(self.audio), repair_model="large-v3")
        self.assertIn("--ff_vocal_extract", primary)
        self.assertNotIn("--ff_vocal_extract", repair)

    def test_phrase_verification_prefers_qwen_cross_check_and_falls_back_to_whisper(self):
        self.engine.repair_model = "large-v3"
        qwen_dir = Path(self.engine.model_dir) / "sherpa-onnx-qwen3-asr-test"
        qwen_dir.mkdir(parents=True, exist_ok=True)
        (qwen_dir / "decoder.int8.onnx").write_bytes(b"onnx")

        regions = [(1000, 3000), (5000, 7000), (9000, 11000)]
        whisper_cmds = []
        extracted = []

        def fake_run_process(cmd, **kwargs):
            if "ffmpeg" in Path(cmd[0]).stem:
                extracted.append((float(cmd[cmd.index("-ss") + 1]), float(cmd[cmd.index("-t") + 1])))
                Path(cmd[-1]).write_bytes(b"RIFF")
            else:
                whisper_cmds.append(cmd)
                wav = Path(cmd[cmd.index("-l") - 1])
                wav.with_suffix(".json").write_text(json.dumps({"segments": []}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        # Qwen answers clip 0 (silence) & clip 1 (confirmed outro), omits clip 2 -> Whisper fallback for clip 2 only
        fake_qwen_results = {
            0: {"index": 0, "text": ""},
            1: {"index": 1, "text": THANKS},
        }
        with patch("app.core.bk_asr.faster_whisper.run_process", side_effect=fake_run_process), \
                patch("app.core.bk_asr.faster_whisper.QwenLocalRunner.run_manifest", return_value=fake_qwen_results) as q_mock:
            sources = {}
            answers = self.engine._verify_phrases_many(regions, None, language="ja", sources=sources)

        q_mock.assert_called_once()
        self.assertEqual(extracted, [(1, 2), (5, 2), (9, 2)])
        self.assertEqual(sources, dict(zip(regions, ["qwen", "qwen", "whisper"])))
        self.assertEqual(len(whisper_cmds), 1)
        self.assertEqual(answers[(1000, 3000)], [])
        self.assertEqual([c.text for c in answers[(5000, 7000)]], [THANKS])
        self.assertEqual(answers[(9000, 11000)], [])
        pv = self.engine.last_run["phrase_verification"]
        self.assertEqual(pv["engine"], "qwen+whisper")
        self.assertEqual(pv["qwen_verified"], 2)
        self.assertEqual(pv["whisper_verified"], 1)

    def test_cjk_inline_space_cleanup_removes_stray_spaces_and_preserves_ascii(self):
        self.assertEqual(clean_cjk_inline_spaces("もの かしら?"), "ものかしら?")
        self.assertEqual(clean_cjk_inline_spaces("お 疲れ様でした。"), "お疲れ様でした。")
        self.assertEqual(clean_cjk_inline_spaces("オ ーロラルネス"), "オーロラルネス")
        self.assertEqual(clean_cjk_inline_spaces("や、 やめ..."), "や、やめ...")
        self.assertEqual(clean_cjk_inline_spaces("GIGA 公式の"), "GIGA 公式の")
        self.assertEqual(clean_cjk_inline_spaces("OK! OK!"), "OK! OK!")
        srt = ASRData([
            ASRDataSeg("行 くわよ!", 1000, 2000),
            ASRDataSeg("OK! OK!", 2500, 3500),
        ]).to_srt()
        segs = self.engine._make_segments(srt)
        self.assertEqual([s.text for s in segs], ["行くわよ!", "OK! OK!"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
