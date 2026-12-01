from array import array
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.gap_review import (
    assign_gap_ids,
    load_gap_store,
    merge_track_gaps,
    restore_segment_links,
    save_gap_store,
    sync_gap_records,
)
from app.core.bk_asr.gap_verifier import (
    HALLUCINATION_REASON,
    READINGS_AGREE,
    RISKY_AGREED_REASON,
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LOW_CONFIDENCE,
    WEAK_AGREED_REASON,
    compare_readings,
    review_japanese_gaps,
)


def _write_tone_wav(path: Path, seconds: float, amplitude: int = 0):
    samples = int(16000 * seconds)
    if amplitude <= 0:
        pcm = array("h", [0] * samples)
    else:
        pcm = array("h", (int(amplitude * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(samples)))
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(pcm.tobytes())


class GapVerifierTests(unittest.TestCase):
    def test_matching_readings_allow_homophones_in_kana_but_decline_mismatched_content(self):
        result = dict(text="ていこうを確認。", whisper_kana="ていこうをかくにん",
                      qwen_kana="ていこうをかくにん", whisper_terms=["ていこう", "かくにん"],
                      qwen_terms=["かくにん"])
        self.assertEqual(compare_readings("抵抗を確認。", result), (1, READINGS_AGREE))
        identical = dict(text="素晴らしい。", whisper_kana="すばらしい", qwen_kana="すばらしい",
                         whisper_terms=["そせい"], qwen_terms=["そせい"])
        self.assertEqual(compare_readings("素晴らしい。", identical), (1, READINGS_AGREE))
        beep = dict(text="ピピ、ピピ。", whisper_kana="ぴぴっぴぴっ", qwen_kana="ぴぴぴぴ",
                    whisper_terms=[], qwen_terms=[])
        self.assertEqual(compare_readings("ピピッ、ピピッ", beep)[1], READINGS_AGREE)
        result.update(text="戦闘開始します。", whisper_kana="ぜんのうをかいしします", qwen_kana="せんとうかいしします",
                      whisper_terms=["ぜんのう", "かいし"], qwen_terms=["せんとうかいし"])
        self.assertEqual(compare_readings("全能を開始します。", result)[1], "实词读音有分歧")

    def test_stock_phrases_numbers_and_very_short_answers_are_manual(self):
        for raw, reading in (("おやすみなさい", "おやすみなさい"), ("1、2、3", "123"),
                             ("ご視聴ありがとうございました", "ごしちょうありがとうございました"),
                             ("はい", "はい")):
            with self.subTest(raw=raw):
                result = dict(text=raw, language="ja", qwen_kana=reading, whisper_kana=reading)
                self.assertNotEqual(compare_readings(raw, result)[1], READINGS_AGREE)

    def test_agreement_uses_its_own_timing_and_unverified_words_are_only_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "mono.wav"
            _write_tone_wav(wav, 4.0, amplitude=5000)
            def whisper(_, clips, __):
                for clip in clips:
                    clip.update(whisper="聞こえます", bounds=(500, 1050))
            second = {0: dict(text="聞こえます。", qwen_kana="きこえます", whisper_kana="きこえます")}
            engine = SimpleNamespace(audio_path=wav)
            with patch("app.core.bk_asr.gap_verifier._whisper_clips", side_effect=whisper), \
                 patch("app.core.bk_asr.gap_verifier._qwen_clips", return_value=second):
                rows = review_japanese_gaps(engine, [(0, 1600), (1800, 3200), (3300, 3800)], None)
                again = review_japanese_gaps(engine, [(0, 1600), (1800, 3200), (3300, 3800)], None,
                                             previous_records=[row.to_record() for row in rows])
                self.assertEqual([row.gap_id for row in rows], [row.gap_id for row in again])
        self.assertEqual([(x.start_time, x.end_time, x.text) for x in rows],
                         [(0, 500, ""), (500, 1050, "聞こえます"), (1050, 1600, ""),
                          (1800, 3200, ""), (3300, 3800, "")])
        self.assertEqual(rows[1].tier, TIER_AGREED)
        self.assertEqual(rows[3].whisper_text, "聞こえます")
        self.assertEqual(rows[3].review_reason, "第二模型不可用")
        self.assertEqual(rows[3].tier, TIER_DISPUTED)
        self.assertEqual(rows[4].tier, TIER_LOW_CONFIDENCE)
        self.assertEqual(len({r.gap_id for r in rows}), len(rows))
        self.assertIn("whisper_seconds", engine.last_gap_review_stats)
        self.assertIn("qwen_seconds", engine.last_gap_review_stats)

    def test_gap_ids_persist_across_vad_boundary_shifts_and_respect_audio_hash(self):
        first = assign_gap_ids([(10000, 12000), (25000, 27000)], audio_hash="hash-a")
        self.assertTrue(all(r.gap_id.startswith("gap-") for r in first))
        first[0].resolution = "accepted"
        first[0].linked_segment_id = "seg-keep"
        prev_records = [r.to_dict() for r in first]

        second = assign_gap_ids(
            [(10250, 12400), (40000, 42000)],
            audio_hash="hash-a",
            previous_records=prev_records,
        )
        self.assertEqual(second[0].gap_id, first[0].gap_id)
        self.assertEqual(second[0].match_status, "exact_1to1")
        self.assertEqual(second[0].resolution, "accepted")
        self.assertEqual(second[0].linked_segment_id, "seg-keep")
        self.assertNotIn(second[1].gap_id, {r.gap_id for r in first})

        other_audio = assign_gap_ids([(10000, 12000)], audio_hash="hash-b", previous_records=prev_records)
        self.assertNotEqual(other_audio[0].gap_id, first[0].gap_id)

    def test_digital_silence_blocks_matching_system_hallucination(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "silent.wav"
            _write_tone_wav(wav, 2.0)
            def whisper(engine, clips, progress):
                clips[0].update(whisper="システム。", bounds=(0, 2000))
            result = {0: dict(text="システム。", language="ja", qwen_kana="しすてむ", whisper_kana="しすてむ")}
            with patch("app.core.bk_asr.gap_verifier._whisper_clips", side_effect=whisper), \
                    patch("app.core.bk_asr.gap_verifier._qwen_clips", return_value=result):
                row, = review_japanese_gaps(SimpleNamespace(audio_path=wav), [(0, 2000)], None)
        self.assertTrue(row.signals["very_low_audio_energy"])
        self.assertEqual((row.tier, row.text, row.qwen_text), (TIER_LOW_CONFIDENCE, "", "システム。"))

    def test_gap_id_split_and_merge_enforce_one_to_one_and_track_conflicts(self):
        # 1) MERGE: accepted gap A (shorter) + pending gap B (longer) merge into 1 gap.
        # Accepted state MUST NOT be silently dropped in favor of longer pending gap B!
        prev_merge = [
            dict(gap_id="gap-A", start_ms=10000, end_ms=11800, audio_hash="h1",
                 resolution="accepted", linked_segment_id="seg-A"),
            dict(gap_id="gap-B", start_ms=12000, end_ms=14400, audio_hash="h1",
                 resolution="pending", linked_segment_id=""),
        ]
        merged = assign_gap_ids([(10000, 14400)], audio_hash="h1", previous_records=prev_merge)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].gap_id, "gap-A")
        self.assertEqual(merged[0].resolution, "accepted")
        self.assertEqual(merged[0].linked_segment_id, "seg-A")
        self.assertEqual(merged[0].match_status, "merged")
        self.assertEqual(set(merged[0].merged_from_gap_ids), {"gap-A", "gap-B"})

        # 2) MERGE CONFLICT: two accepted gaps merge into one -> flagged explicitly as merge_conflict.
        prev_conflict = [
            dict(gap_id="gap-A", start_ms=10000, end_ms=11800, audio_hash="h1",
                 resolution="accepted", linked_segment_id="seg-A"),
            dict(gap_id="gap-B", start_ms=12000, end_ms=14400, audio_hash="h1",
                 resolution="accepted", linked_segment_id="seg-B"),
        ]
        conflicted = assign_gap_ids([(10000, 14400)], audio_hash="h1", previous_records=prev_conflict)
        self.assertEqual(conflicted[0].match_status, "merge_conflict")
        self.assertEqual(set(conflicted[0].merged_from_gap_ids), {"gap-A", "gap-B"})

        # 3) SPLIT: one accepted gap splits into two children -> strictly 1-to-1 ID ownership;
        # sibling gets a fresh UUID, parent_gap_id lineage, and pending state (no false accepted!).
        prev_split = [
            dict(gap_id="gap-P", start_ms=20000, end_ms=25000, audio_hash="h1",
                 resolution="accepted", linked_segment_id="seg-P"),
        ]
        split = assign_gap_ids([(20000, 22800), (23200, 25000)], audio_hash="h1", previous_records=prev_split)
        self.assertEqual(len(split), 2)
        self.assertNotEqual(split[0].gap_id, split[1].gap_id)
        self.assertEqual(split[0].gap_id, "gap-P")
        self.assertEqual(split[0].match_status, "split_primary")
        self.assertEqual(split[0].resolution, "accepted")
        self.assertEqual(split[0].linked_segment_id, "seg-P")
        self.assertEqual(split[1].parent_gap_id, "gap-P")
        self.assertEqual(split[1].match_status, "split_sibling")
        self.assertEqual(split[1].resolution, "pending")
        self.assertEqual(split[1].linked_segment_id, "")

    def test_gap_store_persists_gap_ids_and_srt_links_across_software_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            srt_path = Path(folder) / "episode.srt"
            # Session 1: accept a gap cue, save SRT + sidecar gap store.
            initial_regions = assign_gap_ids([(4000, 5600), (9000, 10800)], audio_hash="hash-ep1")
            accepted_gap_id = initial_regions[0].gap_id
            pending_gap_id = initial_regions[1].gap_id
            session1_subs = ASRData([
                ASRDataSeg("最初の行", 1000, 2500, segment_id="seg-1"),
                ASRDataSeg("洗脳を開始します。", 4000, 5600, segment_id="seg-gap-1", source_gap_id=accepted_gap_id),
                ASRDataSeg("最後の行", 12000, 14000, segment_id="seg-2"),
            ])
            session1_subs.to_srt(save_path=str(srt_path))
            save_gap_store(srt_path, [r.to_dict() for r in initial_regions], subtitles=session1_subs.segments)

            # Simulate full software restart: reload plain SRT from disk (no IDs in SRT text).
            reloaded = ASRData.from_subtitle_file(str(srt_path))
            self.assertTrue(all(not s.source_gap_id for s in reloaded.segments))
            store = load_gap_store(srt_path)
            restored_count = restore_segment_links(reloaded.segments, store)
            self.assertEqual(restored_count, 3)

            # Re-run VAD detection after restart (with slight boundary shift on pending gap).
            session2_regions = assign_gap_ids(
                [(4050, 5650), (9150, 10950)],
                audio_hash="hash-ep1",
                previous_records=store["records"],
            )
            synced = sync_gap_records([r.to_dict() for r in session2_regions], reloaded.segments)
            self.assertEqual(session2_regions[0].gap_id, accepted_gap_id)
            self.assertEqual(session2_regions[1].gap_id, pending_gap_id)
            self.assertEqual(synced[0]["resolution"], "accepted")
            self.assertEqual(synced[0]["linked_segment_id"], "seg-gap-1")
            self.assertEqual(synced[1]["resolution"], "pending")

    def test_merge_track_gaps_deduplicates_overlaps_and_respects_subtitles(self):
        orig = [(43700, 51140), (100000, 102000)]
        mdx = [(44180, 49820), (102200, 104000), (166200, 169200)]
        subtitles = [ASRDataSeg("existing", 102020, 102180)]
        merged = merge_track_gaps(orig, mdx, gap_tolerance_ms=250, subtitles=subtitles)
        self.assertEqual(
            [(m.start_ms, m.end_ms, m.audio_track) for m in merged],
            [
                (43700, 51140, "both"),
                (100000, 102000, "original"),
                (102200, 104000, "mdx"),
                (166200, 169200, "mdx"),
            ],
        )

    def test_multi_evidence_hallucination_and_weak_agreement_demotion(self):
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "quiet.wav"
            _write_tone_wav(wav, 20.0, amplitude=260)  # ~-42 dBFS weak acoustic energy

            whisper_map = {
                0: "",
                1: "はい、どうぞ。",
                2: "ご視聴ありがとうございました。",
                3: "よし、おしまいだ。",       # real speech vs Qwen システム。
                4: "はい、おしまい。",         # real speech vs Qwen おやすみなさい。
                5: "システム",                # agreed on quiet audio + batch repeat -> MUST demote!
                6: "そうだ...",               # short agreed on quiet audio -> MUST demote!
            }
            def fake_whisper(_, clips, __):
                for clip in clips:
                    idx = clip["index"]
                    clip["whisper"] = whisper_map[idx]
                    if clip["whisper"]:
                        clip["bounds"] = (100, 1400)

            second = {
                0: dict(text="システム。", language="ja", whisper_kana="", qwen_kana="しすてむ"),
                1: dict(text="システム。", language="ja", whisper_kana="はいどうぞ", qwen_kana="しすてむ"),
                2: dict(text="システム。", language="ja", whisper_kana="ごしちょうありがとうございました", qwen_kana="しすてむ"),
                3: dict(text="システム。", language="ja", whisper_kana="よしおしまいだ", qwen_kana="しすてむ"),
                4: dict(text="おやすみなさい。", language="ja", whisper_kana="はいおしまい", qwen_kana="おやすみなさい"),
                5: dict(text="システム。", language="ja", whisper_kana="しすてむ", qwen_kana="しすてむ"),
                6: dict(text="そうだ。", language="ja", whisper_kana="そうだ", qwen_kana="そうだ"),
            }
            regions = [(i * 2500, i * 2500 + 1800) for i in range(7)]
            engine = SimpleNamespace(audio_path=wav)
            with patch("app.core.bk_asr.gap_verifier._whisper_clips", side_effect=fake_whisper), \
                 patch("app.core.bk_asr.gap_verifier._qwen_clips", return_value=second):
                rows = review_japanese_gaps(engine, regions, None, vad_seconds=0.03)

        by_start = {r.start_time: r for r in rows}
        for idx in (0, 1, 2):
            cue = by_start[idx * 2500]
            self.assertEqual(cue.tier, TIER_LOW_CONFIDENCE)
            self.assertEqual(cue.qwen_text, "システム。")
            self.assertGreaterEqual(cue.signals["qwen_batch_count"], 3)
        self.assertEqual(by_start[0].review_reason, HALLUCINATION_REASON)

        # Real Whisper dialogue stays in TIER_DISPUTED even when Qwen hallucinates.
        self.assertEqual(by_start[3 * 2500].tier, TIER_DISPUTED)
        self.assertEqual(by_start[4 * 2500].tier, TIER_DISPUTED)

        # Agreement CANNOT override weak acoustic evidence / batch-repeat hallucination risk!
        self.assertEqual(by_start[5 * 2500].tier, TIER_LOW_CONFIDENCE)
        self.assertEqual(by_start[5 * 2500].text, "")
        self.assertEqual(by_start[5 * 2500].review_reason, RISKY_AGREED_REASON)
        self.assertEqual(by_start[6 * 2500].tier, TIER_LOW_CONFIDENCE)
        self.assertEqual(by_start[6 * 2500].text, "")
        self.assertEqual(by_start[6 * 2500].review_reason, WEAK_AGREED_REASON)

    def test_loud_clear_agreement_on_system_allowed_while_sound_effect_stays_disputed(self):
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "loud.wav"
            _write_tone_wav(wav, 8.0, amplitude=6000)  # ~-18 dBFS loud speech
            whisper_map = {0: "システム", 1: "ははははは", 2: ""}
            def fake_whisper(_, clips, __):
                for clip in clips:
                    idx = clip["index"]
                    clip["whisper"] = whisper_map[idx]
                    if clip["whisper"]:
                        clip["bounds"] = (100, 1400)
            second = {
                0: dict(text="システム。", language="ja", whisper_kana="しすてむ", qwen_kana="しすてむ"),
                1: dict(text="はははは。", language="ja", whisper_kana="ははははは", qwen_kana="はははは"),
                2: dict(text="システム。", language="ja", whisper_kana="", qwen_kana="しすてむ"),
            }
            regions = [(0, 2000), (2500, 4500), (5000, 7000)]
            engine = SimpleNamespace(audio_path=wav)
            with patch("app.core.bk_asr.gap_verifier._whisper_clips", side_effect=fake_whisper), \
                 patch("app.core.bk_asr.gap_verifier._qwen_clips", return_value=second):
                rows = review_japanese_gaps(engine, regions, None)
        # Clip 0: loud non-repeated agreement on システム -> TIER_AGREED (not blindly blacklisted!).
        agreed = [r for r in rows if r.tier == TIER_AGREED]
        self.assertEqual(len(agreed), 1)
        self.assertEqual(agreed[0].text, "システム")
        # Clip 1: loud laughter sound effect -> downgraded to TIER_DISPUTED (no auto-prefill!).
        laugh = [r for r in rows if r.start_time == 2500][0]
        self.assertEqual(laugh.tier, TIER_DISPUTED)
        self.assertEqual(laugh.text, "")
        self.assertTrue(laugh.signals["sound_effect_hint"])
        # Clip 2: single isolated システム on loud speech with empty Whisper -> TIER_DISPUTED for listening.
        isolated = [r for r in rows if r.start_time == 5000][0]
        self.assertEqual(isolated.tier, TIER_DISPUTED)
