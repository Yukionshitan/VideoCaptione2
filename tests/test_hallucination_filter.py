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
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.hallucination_filter import filter_hallucinations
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


class EngineMetadataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT / "_staging")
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
                                       language="ja", device="cuda", batch_size=4, use_cache=True,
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

    def test_oom_retry_cannot_reuse_metadata_from_the_failed_attempt(self):
        calls = []
        def start(command, **kwargs):
            path = Path(command[command.index("-l") - 1]).with_suffix(".json")
            self.assertFalse(path.exists())
            calls.append(command)
            return self.process(command, metadata=len(calls) == 1, code=1 if len(calls) == 1 else 0)
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=start):
            with self.assertLogs("faster_whisper", level="WARNING"):
                srt = self.engine._run()
        self.assertEqual(len(calls), 2)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
