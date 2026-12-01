import unittest

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.bk_asr.japanese_segment_refiner import JapaneseSegmentRefiner


def _words(specs, seg_index=0):
    return [{"word": w, "start": st, "end": en, "probability": 0.95} for w, st, en in specs]


class JapaneseSegmentRefinerTests(unittest.TestCase):
    def setUp(self):
        self.refiner = JapaneseSegmentRefiner(max_chars=30)

    def test_heals_chopped_suru_verb_and_rebalances_at_clause_pause(self):
        cues = [
            ASRDataSeg("実は君たちのホテルに導入予定の新規顧客管理タブレットをテスト", 109230, 116730),
            ASRDataSeg("し ようと思ってて。", 116730, 117630),
        ]
        meta = [{
            "start": 109.23, "end": 117.63,
            "words": _words([
                ("実は", 109.23, 109.81), ("君たちの", 109.81, 111.31), ("ホテルに", 111.31, 111.87),
                ("導入予定", 111.87, 113.09), ("の", 113.09, 113.29),
                ("新", 113.29, 114.45), ("規顧客管理", 114.45, 115.71),
                ("タブレット", 115.71, 116.19), ("を", 116.19, 116.37),
                ("テスト", 116.37, 116.73), ("し", 116.73, 116.95),
                ("よう", 116.95, 117.05), ("と思ってて。", 117.05, 117.63),
            ]),
        }]
        refined, events = self.refiner.refine(cues, meta)
        self.assertEqual(
            [c.text for c in refined],
            ["実は君たちのホテルに導入予定の", "新規顧客管理タブレットをテストし ようと思ってて。"],
        )
        self.assertEqual("".join(c.text for c in refined), "".join(c.text for c in cues))
        self.assertEqual(events[0]["action"], "rebalance_fragment")

    def test_heals_orphaned_particle_and_splits_speaker_change_pause(self):
        cues = [
            ASRDataSeg("上からは何も聞いておりませんが...極秘プロジェクトだから", 122250, 128430),
            ASRDataSeg("ね。", 128430, 128710),
        ]
        meta = [{
            "start": 122.25, "end": 128.71,
            "words": _words([
                ("上からは", 122.25, 123.13), ("何も", 123.13, 123.83),
                ("聞いておりませんが", 123.83, 124.99), ("...", 124.99, 125.15),
                ("極", 125.15, 127.51), ("秘", 127.51, 127.67),
                ("プロジェクト", 127.67, 128.19), ("だから", 128.19, 128.43),
                ("ね。", 128.43, 128.71),
            ]),
        }]
        refined, events = self.refiner.refine(cues, meta)
        self.assertEqual(
            [c.text for c in refined],
            ["上からは何も聞いておりませんが...", "極秘プロジェクトだからね。"],
        )
        # Absorbed 2.36s pause before 極 should trim onset closer to actual speech (~127.16s)
        self.assertGreaterEqual(refined[1].start_time, 127000)
        self.assertEqual("".join(c.text for c in refined), "".join(c.text for c in cues))
        self.assertEqual(len(events), 1)

    def test_splits_overlong_unpunctuated_cues_without_splitting_before_particles(self):
        cues = [
            ASRDataSeg("ピッピピッ強制執行コマンド脳内映像を生成流し込みます脳内麻薬", 515380, 530020),
            ASRDataSeg("に 調整し全脳を進行させます", 530020, 537200),
        ]
        meta = [{
            "start": 515.38, "end": 537.20,
            "words": _words([
                ("ピッピピッ", 515.38, 516.88), ("強", 516.88, 519.10),
                ("制執行", 519.10, 519.82), ("コマンド", 519.82, 520.42),
                ("脳", 520.42, 523.24), ("内映像を生成", 523.24, 524.42),
                ("流", 524.42, 526.30), ("し込み", 526.30, 526.74), ("ます", 526.74, 527.02),
                ("脳", 527.02, 529.46), ("内麻薬", 529.46, 530.02), ("に", 530.02, 530.20),
                ("調", 530.20, 531.88), ("整し", 531.88, 532.76),
                ("全", 532.76, 534.16), ("脳", 534.16, 534.46), ("を", 534.46, 536.20),
                ("進行させます", 536.20, 537.20),
            ]),
        }]
        refined, _ = self.refiner.refine(cues, meta)
        self.assertEqual(
            [c.text for c in refined],
            ["ピッピピッ強制執行コマンド", "脳内映像を生成流し込みます", "脳内麻薬に 調整し全脳を進行させます"],
        )
        self.assertTrue(all(c.end_time - c.start_time < 10000 for c in refined))
        self.assertEqual("".join(c.text for c in refined), "".join(c.text for c in cues))

    def test_does_not_split_normal_cue_with_dramatic_particle_pause(self):
        cues = [ASRDataSeg("いや、私は天神羽衣、一流のコンシェルジュよ。", 453460, 459580)]
        meta = [{
            "start": 453.46, "end": 459.58,
            "words": _words([
                ("いや、", 453.46, 453.94), ("私", 454.04, 454.28), ("は", 454.28, 456.14),
                ("天神羽衣、", 456.14, 456.88), ("一流の", 456.88, 458.48), ("コンシェルジュよ。", 458.48, 459.58),
            ]),
        }]
        refined, events = self.refiner.refine(cues, meta)
        self.assertEqual(refined, cues)
        self.assertEqual(events, [])

    def test_does_not_merge_distinct_clauses_starting_with_hai_or_demo(self):
        cues = [
            ASRDataSeg("いい表情だな", 1000, 3000),
            ASRDataSeg("はい、わかりました。", 3050, 5000),
            ASRDataSeg("でもそれは違う。", 5100, 7000),
        ]
        meta = [{
            "start": 1.0, "end": 7.0,
            "words": _words([
                ("いい表情だな", 1.0, 3.0),
                ("はい、", 3.05, 3.6), ("わかりました。", 3.6, 5.0),
                ("でも", 5.1, 5.5), ("それは違う。", 5.5, 7.0),
            ]),
        }]
        refined, events = self.refiner.refine(cues, meta)
        self.assertEqual([c.text for c in refined], [c.text for c in cues])
        self.assertEqual(events, [])

    def test_overlong_cue_without_valid_split_is_kept_and_flagged(self):
        # Continuous 11s katakana stream with no pauses or punctuation -> must NOT force bad chop
        text = "ア" * 32
        cues = [ASRDataSeg(text, 1000, 12000)]
        meta = [{
            "start": 1.0, "end": 12.0,
            "words": _words([("ア" * 4, 1.0 + i * 1.3, 1.0 + (i + 1) * 1.3) for i in range(8)]),
        }]
        refined, events = self.refiner.refine(cues, meta)
        self.assertEqual([c.text for c in refined], [text])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["action"], "flagged_overlong_unsplit")

    def test_missing_word_metadata_passes_through_untouched(self):
        cues = [ASRDataSeg("タブレットをテスト", 1000, 3000), ASRDataSeg("しようと思ってて。", 3000, 4000)]
        refined, events = self.refiner.refine(cues, [{"start": 1.0, "end": 4.0, "words": []}])
        self.assertEqual(refined, cues)
        self.assertEqual(events, [])

    def test_contained_cues_keep_text_without_a_second_overlaid_flash(self):
        cues = [ASRDataSeg("出そうと思った、今。", 1912720, 1914070),
                ASRDataSeg("危ない。", 1912720, 1912760)]
        result, events = self.refiner.refine(cues, [{"words": _words([("別", 0, 1)])}])
        self.assertEqual([(c.text, c.start_time, c.end_time) for c in result],
                         [("出そうと思った、今。危ない。", 1912720, 1914070)])
        self.assertEqual(events[-1]["action"], "resolve_overlap")

    def test_long_pause_does_not_cut_a_prefix_or_verb_stem(self):
        for left, right in [("お尻、お尻、お", "尻の穴を..."), ("やばい、行", "く、行く、行く。")]:
            text = left + right
            cues = [ASRDataSeg(text, 0, 12000)]
            result, _ = self.refiner.refine(cues, [{"words": _words([(left, 0, 5), (right, 9, 12)])}])
            self.assertEqual([c.text for c in result], [text])

    def test_repeated_kana_fragments_do_not_merge_beyond_width(self):
        texts = ["え" + "へ" * 29] + ["へ" * 30] * 6 + ["へ" * 21]
        cues = [ASRDataSeg(s, n * 1000, (n + 1) * 1000) for n, s in enumerate(texts)]
        result, _ = self.refiner.refine(cues, [{"words": _words([(s, n, n+1) for n,s in enumerate(texts)])}])
        self.assertEqual([c.text for c in result], texts)

    def test_word_spelling_does_not_replace_original_unicode_or_punctuation(self):
        cues = [ASRDataSeg("ＡＩ、テスト", 1000, 3000), ASRDataSeg("しよう。", 3000, 3700)]
        meta = [{"words": _words([("AIテスト", 1, 3), ("しよう", 3, 3.7)])}]
        result, events = self.refiner.refine(cues, meta)
        self.assertEqual([s.text for s in result], ["ＡＩ、テストしよう。"])
        self.assertEqual(events[0]["action"], "merge_fragment")


if __name__ == "__main__":
    unittest.main()
