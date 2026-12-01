"""Unit tests for Phase 2 Global DP segmenter (app/core/bk_asr/dp_segmenter.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import (
    ASRDataSeg,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_UNKNOWN,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawSegmentEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    UnreliableWordTimingError,
    build_from_segments,
)
from app.core.bk_asr.dp_segmenter import (
    DPSegmenterConfig,
    segment_evidence_dp,
)
from app.core.bk_asr.hallucination_phrases import normalize as normalize_asr_text


def _make_real_word_track(
    word_specs: list[tuple[str, int, int, int, float]],
    *,
    cues: list[tuple[str, int, int, str, list[int]]] | None = None,
    language: str = "ja",
    run_id: str = "asr-dp-test",
) -> ASREvidenceTrack:
    """Build a reliable ASREvidenceTrack from (text, start_ms, end_ms, raw_seg_index, prob)."""
    raw_words = tuple(
        RawWordEvidence(
            word_id=f"{run_id}:w:{i:06d}",
            raw_seg_index=seg_idx,
            text=txt,
            start_ms=s,
            end_ms=e,
            probability=prob,
            timing_origin=TIMING_ORIGIN_REAL_WORD,
        )
        for i, (txt, s, e, seg_idx, prob) in enumerate(word_specs)
    )
    raw_segs = (
        RawSegmentEvidence(
            raw_seg_index=0,
            text="".join(w.text for w in raw_words),
            start_ms=raw_words[0].start_ms if raw_words else 0,
            end_ms=raw_words[-1].end_ms if raw_words else 0,
            word_ids=tuple(w.word_id for w in raw_words),
        ),
    )
    raw_layer = RawASREvidence(words=raw_words, raw_segments=raw_segs)
    proj_cues = []
    if cues:
        for idx, (text, s, e, seg_id, w_indices) in enumerate(cues, 1):
            proj_cues.append(
                SubtitleCueProjection(
                    cue_index=idx,
                    segment_id=seg_id,
                    start_ms=s,
                    end_ms=e,
                    text=text,
                    timing_origin=TIMING_ORIGIN_REAL_WORD,
                    alignment_status="exact_word_mapped",
                    source_word_ids=[raw_words[k].word_id for k in w_indices],
                )
            )
    return ASREvidenceTrack(
        asr_run_id=run_id,
        language=language,
        detected_language=language,
        timing_origin=TIMING_ORIGIN_REAL_WORD,
        raw_evidence=raw_layer,
        derived_verification=DerivedVerificationEvidence(
            effective_word_ids=[w.word_id for w in raw_words],
        ),
        subtitle_projection=SubtitleProjectionEvidence(cues=proj_cues),
    )


class TestDPSegmenter(unittest.TestCase):
    def test_rejects_estimated_and_unknown_timing_origins(self):
        segs = [ASRDataSeg("テストです。", 0, 2000)]
        est_track = build_from_segments(segments=segs, timing_origin=TIMING_ORIGIN_ESTIMATED)
        unk_track = build_from_segments(segments=segs, timing_origin=TIMING_ORIGIN_UNKNOWN)
        with self.assertRaises(UnreliableWordTimingError):
            segment_evidence_dp(est_track)
        with self.assertRaises(UnreliableWordTimingError):
            segment_evidence_dp(unk_track)

    def test_heals_katakana_width_chop_using_real_pause(self):
        # Modeled directly on START-606-C 108-118s: 実は、...導入予定の | 新(1120ms)規顧客管理タブレットをテストしようと思ってて。
        specs = [
            ("実", 108940, 109340, 4, 0.98),
            ("は、", 109340, 109640, 4, 1.0),
            ("君", 109800, 110760, 4, 0.95),
            ("た", 110760, 111020, 4, 0.92),
            ("ち", 111020, 111220, 4, 1.0),
            ("の", 111220, 111240, 4, 0.99),
            ("ホ", 111240, 111360, 4, 0.99),
            ("テ", 111360, 111480, 4, 1.0),
            ("ル", 111480, 111560, 4, 1.0),
            ("に", 111560, 111740, 4, 0.99),
            ("導", 111740, 112340, 4, 0.97),
            ("入", 112340, 112660, 4, 1.0),
            ("予", 112660, 112860, 4, 0.99),
            ("定", 112860, 113020, 4, 1.0),
            ("の", 113020, 113180, 4, 0.99),
            ("新", 113180, 114300, 4, 0.73),  # stretched pause before 新規
            ("規", 114300, 114680, 4, 1.0),
            ("顧", 114680, 114860, 4, 0.99),
            ("客", 114860, 115060, 4, 1.0),
            ("管", 115060, 115420, 4, 0.99),
            ("理", 115420, 115640, 4, 1.0),
            ("タ", 115640, 115740, 4, 0.99),
            ("ブ", 115740, 115860, 4, 1.0),
            ("レ", 115860, 115960, 4, 1.0),
            ("ット", 115960, 116140, 4, 1.0),
            ("を", 116140, 116260, 4, 0.94),
            ("テ", 116260, 116460, 4, 0.90),
            ("スト", 116460, 116660, 4, 1.0),
            ("し", 116660, 116840, 4, 0.95),
            ("よう", 116840, 117000, 4, 0.99),
            ("と思", 117000, 117180, 4, 0.99),
            ("って", 117180, 117380, 4, 0.99),
            ("て。", 117380, 117500, 4, 0.70),
        ]
        track = _make_real_word_track(specs)
        orig_digest = track.raw_evidence.raw_evidence_digest

        res = segment_evidence_dp(track)
        self.assertFalse(res.used_fallback)
        self.assertEqual("".join(s.text for s in res.segments), "".join(x[0] for x in specs))
        # Katakana words ホテル, タブレット, テスト must remain intact inside a single cue
        joined_cues = [s.text for s in res.segments]
        self.assertTrue(any("ホテル" in t for t in joined_cues), joined_cues)
        self.assertTrue(any("タブレット" in t for t in joined_cues), joined_cues)
        self.assertTrue(any("テスト" in t for t in joined_cues), joined_cues)
        self.assertGreaterEqual(len(res.segments), 2)
        self.assertEqual(track.raw_evidence.raw_evidence_digest, orig_digest)

    def test_heals_compound_verb_and_avoids_kanji_compound_split(self):
        # Modeled on exact MIMK-138-C 121-138s timings (including double-stretched 僕 5.7s + は 3.74s!)
        specs = [
            ("僕", 121900, 127600, 4, 0.99),  # 5.70s stretched utterance-initial token
            ("は", 127600, 131340, 4, 0.99),  # 3.74s stretched particle は — must NOT cut 僕 | は!
            ("こう", 131340, 131500, 4, 0.89),
            ("して", 131500, 131760, 4, 1.0),
            ("彼", 131760, 132720, 4, 0.73),
            ("女", 132720, 132860, 4, 1.0),
            ("が", 132860, 133060, 4, 0.99),
            ("入", 133060, 133320, 4, 0.72),
            ("り", 133320, 133400, 4, 0.93),
            ("浸", 133400, 133560, 4, 0.98),
            ("る", 133560, 133680, 4, 0.99),
            ("よう", 133680, 133800, 4, 0.89),
            ("にな", 133800, 133960, 4, 0.99),
            ("った", 133960, 134100, 4, 0.99),
            ("こと", 134100, 134280, 4, 0.81),
            ("に", 134280, 134400, 4, 0.99),
            ("関", 134400, 134680, 4, 0.98),
            ("して", 134680, 134840, 4, 0.99),
            ("全", 134840, 136100, 4, 0.58),  # stretched clause-opening word 全
            ("く", 136100, 136400, 4, 1.0),
            ("迷", 136400, 136560, 4, 0.99),
            ("惑", 136560, 136700, 4, 1.0),
            ("だ", 136700, 136780, 4, 0.99),
            ("と", 136780, 136900, 4, 0.99),
            ("は", 136900, 136980, 4, 0.99),
            ("思", 136980, 137100, 4, 0.99),
            ("って", 137100, 137260, 4, 0.99),
            ("い", 137260, 137340, 4, 0.98),
            ("ない。", 137340, 137520, 4, 0.99),
        ]
        track = _make_real_word_track(specs)
        res = segment_evidence_dp(track)
        texts = [s.text for s in res.segments]
        self.assertEqual("".join(texts), "".join(x[0] for x in specs))
        self.assertTrue(any("僕は" in t for t in texts), texts)
        self.assertTrue(any("入り浸る" in t for t in texts), texts)
        self.assertTrue(any("全く迷惑だとは思っていない。" in t for t in texts), texts)

    def test_protected_frozen_island_hard_constraint(self):
        # Frozen cue in the middle must NEVER be split or merged across its boundaries
        specs = [
            ("今", 0, 300, 0, 0.99),
            ("日", 300, 600, 0, 0.99),
            ("は", 600, 900, 0, 0.99),
            ("特", 1000, 1300, 0, 0.99),
            ("別", 1300, 1600, 0, 0.99),
            ("な", 1600, 1900, 0, 0.99),
            ("日", 1900, 2200, 0, 0.99),
            ("で", 2200, 2500, 0, 0.99),
            ("す。", 2500, 2800, 0, 0.99),
            ("あ", 3000, 3300, 0, 0.99),
            ("り", 3300, 3600, 0, 0.99),
            ("が", 3600, 3900, 0, 0.99),
            ("と", 3900, 4200, 0, 0.99),
            ("う。", 4200, 4500, 0, 0.99),
        ]
        cues = [
            ("今日は", 0, 900, "seg-open", [0, 1, 2]),
            ("特別な日です（人工修正）。", 1000, 2800, "seg-frozen", [3, 4, 5, 6, 7, 8]),
            ("ありがとう。", 3000, 4500, "seg-tail", [9, 10, 11, 12, 13]),
        ]
        track = _make_real_word_track(specs, cues=cues)
        res = segment_evidence_dp(track, protected_segment_ids=["seg-frozen"])
        self.assertFalse(res.used_fallback)
        self.assertEqual(res.protected_island_count, 1)

        frozen_segs = [s for s in res.segments if s.segment_id == "seg-frozen"]
        self.assertEqual(len(frozen_segs), 1)
        self.assertEqual(frozen_segs[0].text, "特別な日です（人工修正）。")
        self.assertEqual(frozen_segs[0].start_time, 1000)
        self.assertEqual(frozen_segs[0].end_time, 2800)
        self.assertEqual(
            frozen_segs[0].source_word_ids,
            [track.raw_evidence.words[k].word_id for k in range(3, 9)],
        )

    def test_soft_penalty_still_splits_unpunctuated_wall_without_failing(self):
        # 50 consecutive katakana tokens (zero punctuation, zero pauses): soft penalty yields to length cap!
        specs = [("カ", i * 200, (i + 1) * 200, 0, 0.95) for i in range(50)]
        track = _make_real_word_track(specs)
        res = segment_evidence_dp(track, config=DPSegmenterConfig(soft_max_chars=26))
        self.assertFalse(res.used_fallback)
        self.assertGreaterEqual(len(res.segments), 2)
        self.assertEqual("".join(s.text for s in res.segments), "カ" * 50)
        for idx, seg in enumerate(res.segments):
            self.assertGreater(seg.end_time, seg.start_time)
            if idx > 0:
                self.assertGreaterEqual(seg.start_time, res.segments[idx - 1].end_time)

    def test_layer1_immutability_and_lineage_roundtrip(self):
        specs = [
            ("強", 518000, 518420, 19, 0.99),
            ("制", 518420, 519280, 19, 0.99),
            ("執", 519280, 519560, 19, 0.70),
            ("行", 519560, 519780, 19, 1.0),
            ("コ", 519780, 519920, 19, 0.98),
            ("マ", 519920, 520120, 19, 1.0),
            ("ンド", 520120, 520340, 19, 1.0),
            ("脳", 520340, 523200, 19, 0.93),  # stretched 2860ms!
            ("内", 523200, 523360, 19, 1.0),
            ("映", 523360, 523640, 19, 0.99),
            ("像", 523640, 523860, 19, 1.0),
            ("を", 523860, 523880, 19, 0.66),
            ("生", 523880, 524020, 19, 0.99),
            ("成", 524020, 524300, 19, 1.0),
        ]
        track = _make_real_word_track(specs)
        before_digest = track.raw_evidence.raw_evidence_digest
        before_w7_start = track.raw_evidence.words[7].start_ms

        res = segment_evidence_dp(track, config=DPSegmenterConfig(clamp_stretched_onset=True))
        projected_track = res.build_projected_track(track)

        # Layer 1 must remain byte-for-byte identical even when Layer 3 clamps leading pause
        self.assertEqual(projected_track.raw_evidence.raw_evidence_digest, before_digest)
        self.assertTrue(projected_track.raw_evidence.verify_integrity())
        self.assertEqual(projected_track.raw_evidence.words[7].start_ms, before_w7_start)
        self.assertEqual(
            [wid for c in projected_track.subtitle_projection.cues for wid in c.source_word_ids],
            [w.word_id for w in track.raw_evidence.words],
        )
        # Verify optional onset clamping adjusts Layer 3 start while keeping raw word untouched
        self.assertGreaterEqual(len(res.segments), 1)
        if len(res.segments) >= 2:
            self.assertGreater(res.segments[1].start_time, before_w7_start)

    def test_preserves_kanji_compound_even_with_stretched_second_kanji(self):
        # Modeled on MIMK-138-C 202-209s: 失 (800ms) + 礼 (4680ms stretched!) + します。(220ms)
        specs = [
            ("失", 202970, 203770, 7, 0.842),
            ("礼", 203770, 208450, 7, 0.999),
            ("します。", 208450, 208670, 7, 0.947),
        ]
        track = _make_real_word_track(specs)
        res = segment_evidence_dp(track)
        self.assertEqual(len(res.segments), 1)
        self.assertEqual(res.segments[0].text, "失礼します。")


if __name__ == "__main__":
    unittest.main()
