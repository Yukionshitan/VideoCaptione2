"""Regression tests for all 6 prioritized fix groups from the DSOD-155 full-pipeline audit."""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application as _qt_app  # noqa: F401

from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_diagnostics import compute_word_coverage_gaps
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    RawASREvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    _map_cues_to_raw_words,
)
from app.core.bk_asr.hallucination_audit import unresolved_verification_regions
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.japanese_segment_refiner import JapaneseSegmentRefiner
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    apply_multipass_context_ranking,
)
from app.core.subtitle_processor import auto_glossary as ag
from app.core.subtitle_processor import translation_alignment as ta
from app.core.subtitle_processor.rate_limit import FatalAPIError, RateLimitRegistry
from app.core.subtitle_processor.review_assistant import gloss_candidates_batch_in_chinese
from app.core.subtitle_processor.term_rules import (
    compute_glossary_stats,
    glossary_entry_matches_text,
    match_glossary_for_texts,
)
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_context import GlossaryEntry
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.utils.cancellation import CancellationToken, cancellation_scope, current_cancel_event


def _write_test_wav(path: Path, duration_sec: float, active_spans_sec: list[tuple[float, float]]) -> None:
    sr = 16000
    total = int(duration_sec * sr)
    samples = [0] * total
    for a, b in active_spans_sec:
        ia, ib = max(0, int(a * sr)), min(total, int(b * sr))
        for i in range(ia, ib):
            # 220 Hz voiced-like tone around -18 dBFS
            samples[i] = int(4200 * math.sin(2.0 * math.pi * 220.0 * (i / sr)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{total}h", *samples))


class Group1HttpFatalFailFastTests(unittest.TestCase):
    def setUp(self):
        RateLimitRegistry.reset()

    def test_auto_glossary_fatal_400_and_401_raise_without_cancelling_shared_token(self):
        for status, msg in (
            (400, "Error code: 400 - [{'error': {'code': 400, 'message': 'User location is not supported for the API use.', 'status': 'FAILED_PRECONDITION'}}]"),
            (401, "Error code: 401 - invalid api key"),
        ):
            for shared in (False, True):
                with self.subTest(status=status, shared=shared):
                    client = MagicMock()
                    err = RuntimeError(msg)
                    err.status_code = status
                    client.chat.completions.create.side_effect = err
                    token = CancellationToken()
                    with (
                        patch.object(ag, "OpenAI", return_value=client),
                        (cancellation_scope(token) if shared else nullcontext()),
                    ):
                        with self.assertRaises(FatalAPIError) as ctx:
                            ag.build_auto_glossary(
                                ["タンナちゃんが来た", "タンナちゃんです"],
                                base_url="https://unit.invalid/v1",
                                api_key="mock-key",
                                use_cache=False,
                                stop_event=current_cancel_event(),
                            )
                    self.assertEqual(ctx.exception.status_code, status)
                    self.assertFalse(token.event.is_set(), "FatalAPIError must not flip caller CancellationToken")
                    self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_batch_translate_global_400_aborts_after_first_batch(self):
        t = OpenAITranslator(
            thread_num=1,
            batch_num=2,
            target_language="简体中文",
            model="test-model",
            use_cache=False,
            skip_failed=True,
            base_url="https://unit.invalid/v1",
            api_key="mock-key",
        )
        err = RuntimeError("User location is not supported for the API use. FAILED_PRECONDITION")
        err.status_code = 400
        segs = [ASRDataSeg(f"テスト{i}", i * 1000, (i + 1) * 1000) for i in range(10)]
        with patch.object(t, "_call_api", side_effect=err) as mock_call:
            with self.assertRaises(FatalAPIError) as ctx:
                t.translate_subtitle(ASRData(segs))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(mock_call.call_count, 1)

    def test_format_downgrade_400_still_succeeds_and_single_input_400_stays_local(self):
        t = OpenAITranslator(
            thread_num=1,
            batch_num=2,
            target_language="简体中文",
            model="test-model",
            use_cache=False,
            skip_failed=True,
            base_url="https://unit.invalid/v1",
            api_key="mock-key",
        )
        calls = {"n": 0}

        def fake_create(**kwargs):
            calls["n"] += 1
            if "response_format" in kwargs and kwargs["response_format"].get("type") == "json_schema":
                err = RuntimeError("json_schema structured output not supported")
                err.status_code = 400
                raise err
            # Inspect only payload["targets"] (not neighbor before/after context lines)
            payload = json.loads(kwargs["messages"][-1]["content"])
            targets = payload.get("targets", [])
            if any("BAD_ROW" in str(item.get("src", "")) for item in targets):
                err = RuntimeError("content_filter triggered on invalid prompt")
                err.status_code = 400
                raise err
            items = [
                {"id": item["id"], "corrected_text": None, "translation": f"译文{item['id']}"}
                for item in targets
            ]
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content=json.dumps({"items": items}, ensure_ascii=False)))]
            resp.usage = None
            return resp

        segs = [
            ASRDataSeg("おはよう", 0, 1000),
            ASRDataSeg("こんにちは", 1000, 2000),
            ASRDataSeg("BAD_ROW", 2000, 3000),
            ASRDataSeg("BAD_ROW2", 3000, 4000),
            ASRDataSeg("ありがとう", 4000, 5000),
        ]
        with patch.object(t.client.chat.completions, "create", side_effect=fake_create):
            out = t.translate_subtitle(ASRData(segs))
        # Healthy batches translated after format downgrade; only BAD_ROW batch skipped
        self.assertTrue(out.segments[0].translated_text.startswith("译文"))
        self.assertTrue(out.segments[4].translated_text.startswith("译文"))
        self.assertEqual(out.segments[2].translated_text, "")
        self.assertGreaterEqual(calls["n"], 3)


class Group2R5CorrectionStateAndRelistenTests(unittest.TestCase):
    def test_r5_catches_dsod155_bad_rewrites_and_allows_legitimate_fixes(self):
        bad_pairs = [
            ("こんにちは、出す戦国のくるみかんなです", "こんにちは、VTuberの来栖環奈です"),
            ("AVで体調良いってすごく良いことだから", "汗かいて体調良いってすごく良いことだから"),
            ("私逆に体調悪くて汗欲しいってみんなで言われるから", "私逆に体調悪くて汗かきたいってよく言われるから"),
            ("これは、ちくりこうやって挟んで、", "これは、こうやって挟んで"),
            ("あー、衣装を汚して悪いチンポだ。", "あー、衣装を汚して悪い、本当だ"),
            ("それともさ、こうやって人に多く加えさせられるの好き?", "それともさ、こうやって人に奉仕させられるの好き?"),
            ("チンシンもカチカチになってきちゃった", "阴茎もカチカチになってきちゃった"),
        ]
        for src, corr in bad_pairs:
            with self.subTest(bad=(src, corr)):
                risk = ta._classify_proposed_correction_risk(src, corr, is_japanese=True)
                self.assertIsNotNone(risk)

        good_pairs = [
            ("はいえっと今日はですねなんとダス専属のニューハースさんとのコ", "はいえっと今日はですねなんとダス専属のニューハーフさんとのコ"),
            ("気持ちよなくなっちゃった", "気持ちよくなっちゃった"),
            ("開けっぱなちはちょっとね", "開けっ放しはちょっとね"),
            ("下からの方の方がいいOK", "下からの方がいい、OK"),
            ("ぬる\ufffdぬる?", "ぬるぬる？"),
            ("当ホテルの永久出勤とさせていただきます。", "当ホテルの永久出禁とさせていただきます"),
            ("お前を洗脳した素晴らしいいエッセイに連れて行け", "お前を洗脳した素晴らしいエステに連れて行け"),
            ("忠知心", "忠誠心"),
        ]
        for src, corr in good_pairs:
            with self.subTest(good=(src, corr)):
                risk = ta._classify_proposed_correction_risk(src, corr, is_japanese=True)
                self.assertIsNone(risk)

    def test_correction_decision_and_deleted_segments_persist_roundtrip(self):
        data = {
            "1": dict(segment_id="p-1", original_subtitle="原文1", corrected_text="修正1", translated_subtitle="译文1", translation_language="简体中文", start_time=0, end_time=1000),
            "2": dict(segment_id="p-2", original_subtitle="原文2", corrected_text="修正2", translated_subtitle="译文2", translation_language="简体中文", start_time=1000, end_time=2000),
            "3": dict(segment_id="p-3", original_subtitle="原文3", corrected_text="", translated_subtitle="译文3", translation_language="简体中文", start_time=2000, end_time=3000),
        }
        model = SubtitleTableModel(data)
        model.adopt_corrected_text([0])
        model.reject_corrected_text([1])
        asr = ASRData.from_json(data)
        self.assertEqual([s.correction_decision for s in asr.segments[:2]], ["accepted", "rejected"])

        state = ProjectTranslationState(project_id="dsod-test", target_language="简体中文")
        state.sync_from_segments(asr.segments, action="manual_save")
        self.assertEqual(state.segments["p-1"]["correction_decision"], "accepted")
        self.assertEqual(state.segments["p-2"]["correction_decision"], "rejected")

        # Prune row 3 and verify deletion audit record is kept
        state.sync_from_segments(asr.segments[:2], action="confirm_freeze", freeze_all=True, prune_missing=True)
        self.assertNotIn("p-3", state.segments)
        self.assertEqual(len(state.deleted_segments), 1)
        self.assertEqual(state.deleted_segments[0]["segment_id"], "p-3")

        # Round-trip serialization & restoration via apply_to_segments AND prepare_language
        reloaded = ProjectTranslationState.from_dict(state.to_dict())
        reopened_segs = [
            ASRDataSeg("修正1", 0, 1000, segment_id="p-1"),
            ASRDataSeg("原文2", 1000, 2000, segment_id="p-2"),
        ]
        reloaded.restore_into_segments(reopened_segs)
        self.assertEqual([s.correction_decision for s in reopened_segs], ["accepted", "rejected"])

        fresh_segs = [
            ASRDataSeg("修正1", 0, 1000, segment_id="p-1"),
            ASRDataSeg("原文2", 1000, 2000, segment_id="p-2"),
        ]
        reloaded.prepare_language(fresh_segs, "简体中文")
        self.assertEqual([s.correction_decision for s in fresh_segs], ["accepted", "rejected"])
        self.assertEqual(len(reloaded.deleted_segments), 1)

    def test_relisten_choice_record_keeps_high_risk_when_keeping_current_and_unverified_source_isolated(self):
        mp = MultiPassRowResult(
            row_index=0,
            row_key="1",
            start_ms=29160,
            end_ms=33380,
            current_text="こんにちは、VTuberの来栖環奈です",
            candidates=[
                MultiPassCandidate(text="こんにちは、ダス専属のクルミカンナです。", sources=["常规原声·Qwen"], fit="unlikely"),
            ],
            needs_audition=True,
            decode_succeeded=True,
        )
        rec = mp.choice_record("こんにちは、VTuberの来栖環奈です", explicit=True)
        self.assertEqual(
            rec,
            {"text": "こんにちは、VTuberの来栖環奈です", "explicit": True, "high_risk": True},
        )

        captured = {}

        def fake_create(**kwargs):
            captured["user"] = kwargs["messages"][-1]["content"]
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content=json.dumps({"items": []})))]
            return resp

        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = fake_create
        gloss_candidates_batch_in_chinese(
            [
                {
                    "id": "0",
                    "before": [],
                    "after": [("はいえっと今日はですね", "好的那个今天呢")],
                    "current_text": "こんにちは、VTuberの来栖環奈です",
                    "current_translation": "大家好，我是VTuber来栖环奈",
                    "original_asr_text": "こんにちは、出す戦国のくるみかんなです",
                    "source_confirmed": False,
                    "source_unverified": True,
                    "candidates": ["こんにちは、ダス専属のクルミカンナです。"],
                }
            ],
            client=fake_client,
        )
        sent = json.loads(captured["user"])["items"][0]
        self.assertEqual(sent["original_asr_text"], "こんにちは、出す戦国のくるみかんなです")
        self.assertEqual(sent["unverified_edited_text"], "こんにちは、VTuberの来栖環奈です")
        self.assertNotIn("current_translation", sent)


class Group3HallucinationAndVadBlindGapTests(unittest.TestCase):
    def test_strong_word_confidence_dialogue_is_held_for_review_not_hard_deleted(self):
        for txt, nsp, lp in (
            ("私も脱いじゃおう。", 0.627, -0.365),
            ("コメントメイク行くよ。", 0.651, -0.350),
        ):
            words = [
                {"word": ch, "start": 3205.78 + i * 0.02, "end": 3205.78 + i * 0.02, "probability": 0.95}
                for i, ch in enumerate(txt[:7])
            ]
            meta = [{
                "start": 3205.78, "end": 3206.76, "text": txt,
                "no_speech_prob": nsp, "avg_logprob": lp, "compression_ratio": 1.8, "words": words,
            }]
            decs = []
            kept, removed = filter_hallucinations([ASRDataSeg(txt, 3205780, 3206760)], meta, decisions=decs, duration=9027.9)
            self.assertEqual(len(kept), 1)
            self.assertEqual(removed, [])
            self.assertEqual(decs[0]["reason"], "anomalous_with_word_support_kept_for_review")
            regions = unresolved_verification_regions(decs)
            self.assertEqual(len(regions), 1)

    def test_vad_blind_long_gap_detects_vocal_energy_and_ignores_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "dialogue.wav"
            # 30s audio: cue1 at 1..3s, cue2 at 27..29s; real speech at 14..18s outside VAD spans
            _write_test_wav(wav_path, 30.0, [(1.0, 3.0), (14.0, 18.0), (27.0, 29.0)])
            words = (
                RawWordEvidence("w1", 0, "おはよう", 1000, 3000, 0.95, TIMING_ORIGIN_REAL_WORD),
                RawWordEvidence("w2", 1, "おやすみ", 27000, 29000, 0.95, TIMING_ORIGIN_REAL_WORD),
            )
            cues = (
                SubtitleCueProjection(1, 1000, 3000, "おはよう", "s1", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", ["w1"]),
                SubtitleCueProjection(2, 27000, 29000, "おやすみ", "s2", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", ["w2"]),
            )
            track = ASREvidenceTrack(
                asr_run_id="run-1",
                audio_duration_ms=30000,
                timing_origin=TIMING_ORIGIN_REAL_WORD,
                raw_evidence=RawASREvidence(words=words),
                subtitle_projection=SubtitleProjectionEvidence(cues=cues),
            )
            # VAD only covered the two cues, missing the 14..18s speech completely
            vad = [{"start_ms": 1000, "end_ms": 3000}, {"start_ms": 27000, "end_ms": 29000}]
            cov = compute_word_coverage_gaps(track, vad, wav_path=wav_path)
            self.assertGreaterEqual(cov["vad_blind_gap_count"], 1)
            blind = [g for g in cov["suspect_gaps"] if g.get("kind") == "gap_vad_blind_acoustic"]
            self.assertEqual(len(blind), 1)
            self.assertLessEqual(blind[0]["start_ms"], 15000)
            self.assertGreaterEqual(blind[0]["end_ms"], 17000)


class Group4AutoGlossaryAndHiraganaMatchTests(unittest.TestCase):
    def test_no_double_count_stem_filtering_and_phonetic_person_clustering(self):
        tanna_only = ag.extract_recurring_terms(["タンナちゃんが来た", "タンナちゃんです"])
        self.assertEqual(len(tanna_only), 1)
        self.assertEqual(tanna_only[0].count, 2)

        corpus = [
            "かんなちゃんおはよう", "かんなちゃん2本目ってことで", "かんなちゃんの体",
            "ここかんなちゃんすごい", "次はかんなちゃん", "かんなちゃん頑張ろう",
            "タンナちゃんこんなになってるよ", "タンナちゃんにも舐めてほしい",
            "花菜ちゃんはなめられるのが大好き?", "花菜ちゃんを",
            "1本目どうだった?", "2本目どうだった?", "3本目どうだった?", "4本目どうだった?",
            "大好きだよ", "大好きだよね", "大好きです", "大好きなの",
            "頑張ろう", "頑張る", "頑張って", "頑張った",
            "可愛いね", "可愛いくて", "可愛かった", "可愛いよ",
            "準備満タンだよね", "準備満タンじゃん", "準備満タンです",
        ]
        terms = ag.extract_recurring_terms(corpus)
        forms = {f for t in terms for f in t.forms}
        for junk in ("大好", "頑張", "可愛", "本目", "タン"):
            self.assertNotIn(junk, forms)
        by_form = {t.forms[0]: t for t in terms if t.forms}
        self.assertEqual(by_form["タンナ"].count, 2)
        self.assertTrue(any(rv.get("form") == "かんな" for rv in by_form["タンナ"].related_variants))
        self.assertTrue(any(rv.get("form") == "かんな" for rv in by_form["花菜"].related_variants))

        entries, _ = ag._filter_and_validate_entries(
            [
                {"source": "かんな", "target": "环奈", "note": "人名"},
                {"source": "タンナ", "target": "丹娜", "note": "人名"},
            ],
            terms,
            corpus,
            "简体中文",
        )
        tanna_entry = next(e for e in entries if e[0] == "タンナ")
        self.assertIn("疑似", tanna_entry[2])

    def test_hiragana_name_does_not_false_match_wakannai(self):
        gl = [GlossaryEntry("かんな", "环奈")]
        for line in ("わかんないね", "分かんないから、二つ同時に触ってみたい。"):
            self.assertFalse(glossary_entry_matches_text(gl[0], line))
            self.assertEqual(match_glossary_for_texts([line], gl), [])
            risks = ta.assess_content_risks(
                [line],
                {0: ta.make_translation_row(line, None, "不知道呢")},
                "简体中文",
                source_language="ja",
                verified_glossary=gl,
            )
            self.assertEqual(risks, {})
        for line in ("かんなちゃん2本目ってことで", "ここかんなちゃんすごい", "こんにちは、くるみかんなです"):
            self.assertTrue(glossary_entry_matches_text(gl[0], line))
        stats = compute_glossary_stats(
            [
                {"original_subtitle": "かんなちゃん", "translated_subtitle": "环奈酱"},
                {"original_subtitle": "わかんないね", "translated_subtitle": "不知道呢"},
                {"original_subtitle": "分かんないから", "translated_subtitle": "因为不知道"},
            ],
            gl,
        )
        self.assertEqual(stats[0].hit_rows, (0,))
        self.assertEqual(stats[0].unfollowed_rows, ())


class Group5EvidenceMappingZeroDurAndRefinerTests(unittest.TestCase):
    def test_reanchored_cue_does_not_steal_next_cue_words_and_zero_dur_flagged(self):
        raw_words = [
            RawWordEvidence("w0", 1, "ヤ", 8454600, 8454870, 0.32, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w1", 1, "バ", 8467680, 8468220, 0.61, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w2", 1, "い?", 8468220, 8468680, 0.98, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w3", 2, "ヤ", 8468700, 8468880, 0.82, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w4", 2, "バ", 8468880, 8469100, 0.99, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w5", 2, "い", 8469100, 8469460, 0.99, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w6", 3, "うん", 8470000, 8470000, 0.90, TIMING_ORIGIN_REAL_WORD),
        ]
        cues = [
            ASRDataSeg("ヤバい?", 8467460, 8468695, segment_id="c1"),
            ASRDataSeg("ヤバい", 8468695, 8469460, segment_id="c2"),
            ASRDataSeg("うん", 8470000, 8470020, segment_id="c3"),
        ]
        proj, _ = _map_cues_to_raw_words(cues, raw_words, default_origin=TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(proj[0].source_word_ids, ["w0", "w1", "w2"])
        self.assertEqual(proj[1].source_word_ids, ["w3", "w4", "w5"])
        self.assertEqual(proj[1].timing_origin, TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(proj[1].alignment_status, "exact_word_mapped")
        self.assertEqual(proj[2].alignment_status, "zero_duration_words")

    def test_refiner_heals_katakana_midword_chop(self):
        left_txt = "はいえっと今日はですねなんとダス専属のニューハースさんとのコ"
        right_txt = "ラボ"
        tokens = [
            ("はい", 81.06, 81.30), ("えっと", 81.30, 81.80), ("今日は", 81.80, 82.40),
            ("ですね", 82.40, 83.28), ("なんと", 83.28, 83.90), ("ダス", 83.90, 84.40),
            ("専属の", 84.40, 85.20), ("ニュー", 85.20, 85.90), ("ハース", 85.90, 86.70),
            ("さんとの", 86.70, 87.70), ("コ", 87.70, 88.24),
            ("ラ", 88.24, 88.38), ("ボ", 88.38, 88.48),
        ]
        meta = [{
            "start": 81.06, "end": 88.48, "text": left_txt + right_txt,
            "words": [{"word": w, "start": s, "end": e, "probability": 0.95} for w, s, e in tokens],
        }]
        segs, _ = JapaneseSegmentRefiner().refine(
            [ASRDataSeg(left_txt, 81060, 88240), ASRDataSeg(right_txt, 88240, 88480)],
            meta,
        )
        self.assertTrue(any("コラボ" in s.text for s in segs))
        self.assertFalse(any(s.text.endswith("コ") for s in segs))


class Group6RelistenRankingAndRuntimeTests(unittest.TestCase):
    def test_wide_window_only_single_model_candidate_always_requires_audition(self):
        mp = MultiPassRowResult(
            row_index=10,
            row_key="11",
            start_ms=3391400,
            end_ms=3392220,
            current_text="ジェイクチー!",
            candidates=[
                MultiPassCandidate(
                    text="そして、次のテーマです。",
                    sources=["扩窗±1s·Whisper"],
                    fit="good",
                    chinese_gloss="那么是下一个主题",
                ),
            ],
            decode_succeeded=True,
        )
        ranked = apply_multipass_context_ranking(mp)
        self.assertTrue(ranked.needs_audition)
        self.assertIn("扩窗", ranked.status_note)


if __name__ == "__main__":
    unittest.main()
