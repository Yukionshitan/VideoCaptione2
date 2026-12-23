"""Regression tests for the nine issues found by the DSOD-155 re-check (2026-12-15)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application as _qt_app  # noqa: F401

from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_evidence import RawWordEvidence, _map_cues_to_raw_words, build_from_faster_whisper
from app.core.bk_asr import asr_verifier
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.hallucination_filter import FILTER_VERSION
from app.core.bk_asr.japanese_segment_refiner import REFINER_VERSION
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    RowRetranscribeResult,
    relisten_scoring_signature,
)
from app.core.bk_asr.segmentation_router import SEGMENTATION_BACKEND_LEGACY
from app.core.subtitle_processor import auto_glossary as ag
from app.core.subtitle_processor import translation_alignment as ta
from app.core.subtitle_processor.rate_limit import FatalAPIError, classify_fatal_api_error
from app.core.subtitle_processor.review_assistant import relisten_context_for_rows
from app.core.subtitle_processor.term_rules import glossary_entry_matches_text
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_alignment import make_translation_row
from app.core.subtitle_processor.translation_context import GlossaryEntry, ProjectTranslationContext
from app.core.subtitle_processor.translation_state import ProjectTranslationState


INTRO_ASR = "こんにちは、出す戦国のくるみかんなです"
INTRO_BAD = "こんにちは、VTuberの来栖環奈です"
INTRO_BAD_TR = "大家好，我是VTuber来栖环奈。"
LOCKED_TR = "按原文复核的测试译文"


def _translator(*, use_cache=False, l3=True):
    return OpenAITranslator(
        thread_num=1,
        batch_num=5,
        target_language="简体中文",
        source_language="ja",
        model="unit",
        use_cache=use_cache,
        skip_failed=False,
        base_url="https://unit.invalid/v1",
        api_key="offline",
        enable_l3_review=l3,
    )


def _fake_llm(proposal, translation, calls, *, fail_l3=False):
    def create(**kwargs):
        payload = json.loads(kwargs["messages"][-1]["content"])
        targets = payload["targets"]
        locked = [bool(t.get("lock_source")) for t in targets]
        calls.append(locked)
        if fail_l3 and any(locked):
            raise RuntimeError("l3 unavailable")
        items = [
            {
                "id": t["id"],
                "corrected_text": None if t.get("lock_source") else proposal,
                "translation": LOCKED_TR if t.get("lock_source") else translation,
            }
            for t in targets
        ]
        resp = MagicMock()
        resp.choices = [
            MagicMock(message=MagicMock(content=json.dumps({"items": items}, ensure_ascii=False)), finish_reason="stop")
        ]
        resp.usage = None
        return resp

    return create


def _translate_one(src, proposal, translation, *, cached=False, fail_l3=False):
    translator = _translator(use_cache=cached)
    calls = []
    seg = ASRDataSeg(src, 1000, 4000, segment_id="row", translation_language="简体中文")
    hit = {"source_text": src, "corrected_text": proposal, "translated_text": translation} if cached else None
    with patch.object(
        translator.client.chat.completions, "create", side_effect=_fake_llm(proposal, translation, calls, fail_l3=fail_l3)
    ), patch.object(translator.cache_manager, "get_segment_translation", return_value=hit):
        result = translator.translate_subtitle(ASRData([seg]))
    out = result.segments[0]
    model = SubtitleTableModel(result.to_json())
    return out, calls, model


class CacheVersionTests(unittest.TestCase):
    def test_versions_moved_past_the_pre_fix_values(self):
        self.assertNotEqual(asr_verifier.DETECTOR_POLICY_VERSION, "v4")
        self.assertNotEqual(FILTER_VERSION, "whisper-evidence-v15")
        self.assertNotEqual(REFINER_VERSION, "ja-refiner-v6")

    def test_saved_v4_shadow_report_no_longer_matches_inputs(self):
        report = asr_verifier.ASRVerifierReport.__new__(asr_verifier.ASRVerifierReport)
        report.asr_run_id = "run"
        report.audio_hash = "a"
        report.verifier_version = asr_verifier.ASR_VERIFIER_VERSION
        track = SimpleNamespace(asr_run_id="run", audio_sha256="a")
        with patch.object(asr_verifier.ASRVerifierReport, "input_digest", return_value="d"):
            report.telemetry = {"detector_policy_version": "v4", "input_digest": "d"}
            self.assertFalse(report._matches_inputs(track))
            report.telemetry = {"detector_policy_version": asr_verifier.DETECTOR_POLICY_VERSION, "input_digest": "d"}
            self.assertTrue(report._matches_inputs(track))

    def _engine_with_cache(self, filter_version, refiner_version):
        segs = [ASRDataSeg("こんにちは", 1000, 2000), ASRDataSeg("さようなら", 3000, 4000)]
        meta = [
            {"start": 1.0, "end": 2.0, "text": "こんにちは",
             "words": [{"word": "こんにちは", "start": 1.0, "end": 2.0, "probability": 0.9}]},
            {"start": 3.0, "end": 4.0, "text": "さようなら",
             "words": [{"word": "さようなら", "start": 3.0, "end": 4.0, "probability": 0.9}]},
        ]
        srt = ASRData(segs).to_srt()
        track = build_from_faster_whisper(
            metadata_segments=meta,
            kept_segments=segs,
            raw_srt=srt,
            filter_status="checked",
            hallucination_filter_version=filter_version,
            refiner_version=refiner_version,
            audio_sha256="sha",
            config_hash="cfg",
            cache_key="key",
            language="ja",
        )
        engine = FasterWhisperASR.__new__(FasterWhisperASR)
        engine.language = "ja"
        engine.audio_sha256 = "sha"
        engine.crc32_hex = "00000000"
        engine.segmentation_backend = SEGMENTATION_BACKEND_LEGACY
        engine.need_word_time_stamp = False
        engine.shared_split_input = False
        engine.max_line_width = 30
        engine.cache_manager = SimpleNamespace(
            get_asr_result=lambda key, kind: srt,
            get_asr_evidence=lambda key, kind: track.to_dict(),
        )
        return engine

    def test_old_filter_or_refiner_cache_entry_is_rejected(self):
        current = self._engine_with_cache(FILTER_VERSION, REFINER_VERSION)
        self.assertIsNotNone(current._read_cache_entry("key", "cfg", require_word_evidence=True))
        for versions in (("whisper-evidence-v15", REFINER_VERSION), (FILTER_VERSION, "ja-refiner-v6")):
            with self.subTest(versions=versions):
                stale = self._engine_with_cache(*versions)
                self.assertIsNone(stale._read_cache_entry("key", "cfg", require_word_evidence=True))


class R5InsertionAndEntityTests(unittest.TestCase):
    BAD = [
        ("本日は皆さんお集まりいただき本当にありがとうございます",
         "本日は皆さん東京大学の教授としてお集まりいただき本当にありがとうございます"),
        ("これは私が昨日駅の前で買った本ですよ", "これは私が昨日駅の前で百万円で買った本ですよ"),
        ("お客様が予約したのは東京駅のホテルです", "お客様が予約したのは京都駅のホテルです"),
    ]

    def test_inserted_identity_amount_and_swapped_place_are_high_risk(self):
        for src, corr in self.BAD:
            with self.subTest(corr=corr):
                risk = ta._classify_proposed_correction_risk(src, corr, is_japanese=True)
                self.assertIsNotNone(risk)
                self.assertEqual(risk[1], "high")
                self.assertTrue(ta.is_high_risk_correction_note(risk[2]))

    def test_grammar_fixes_homophones_and_numeral_spelling_pass(self):
        for src, corr in (
            ("3人で行こう", "三人で行こう"),
            ("十分だよ", "充分だよ"),
            ("私行く", "私が行く"),
            ("回線を見て", "解説を見て"),
            ("出す戦国の", "ダス専属の"),
            ("気持ちよなくなっちゃった", "気持ちよくなっちゃった"),
        ):
            with self.subTest(corr=corr):
                self.assertIsNone(ta._classify_proposed_correction_risk(src, corr, is_japanese=True))

    def test_kanji_numerals_compare_by_value(self):
        self.assertEqual(ta._number_tokens("百万円"), ["1000000"])
        self.assertEqual(ta._number_tokens("二十五歳と3人"), ["25", "3"])
        self.assertEqual(ta._number_tokens("一緒に十分"), [])

    def test_batch_translation_locks_source_and_bulk_adopt_skips(self):
        for src, corr in self.BAD:
            with self.subTest(corr=corr):
                seg, calls, model = _translate_one(src, corr, "测试译文")
                self.assertEqual(calls, [[False], [True]])
                self.assertEqual(seg.corrected_text, "")
                self.assertEqual(seg.translation_basis, "source")
                self.assertEqual(model.adopt_corrected_text([0], skip_high_risk=True), 0)

    def test_shared_kanji_entity_swaps_and_extra_counters_are_high_risk(self):
        for src, corr in (
            ("お客様が予約したのは東京大学のホテルです", "お客様が予約したのは東北大学のホテルです"),
            ("お客様が予約したのは新宿駅のホテルです", "お客様が予約したのは原宿駅のホテルです"),
            ("本日担当するのは佐藤さんのチームです", "本日担当するのは加藤さんのチームです"),
            ("これは私が一週間前に買った本ですよ", "これは私が二週間前に買った本ですよ"),
        ):
            with self.subTest(corr=corr):
                risk = ta._classify_proposed_correction_risk(src, corr, is_japanese=True)
                self.assertIsNotNone(risk)
                self.assertEqual(risk[1], "high")
                self.assertTrue(ta.is_high_risk_correction_note(risk[2]))

    def test_homophone_kanji_with_numeral_character_is_not_flagged_as_number_change(self):
        for src, corr in (
            ("お客様が予約したのはちば駅のホテルです", "お客様が予約したのは千葉駅のホテルです"),
            ("ひとりで行こう", "一人で行こう"),
        ):
            with self.subTest(corr=corr):
                self.assertIsNone(ta._classify_proposed_correction_risk(src, corr, is_japanese=True))


class CachedRowL3Tests(unittest.TestCase):
    def test_cache_hit_with_bad_correction_goes_through_source_locked_l3(self):
        fresh, fresh_calls, _ = _translate_one(INTRO_ASR, INTRO_BAD, INTRO_BAD_TR)
        cached, cached_calls, _ = _translate_one(INTRO_ASR, INTRO_BAD, INTRO_BAD_TR, cached=True)
        self.assertEqual(fresh_calls, [[False], [True]])
        self.assertEqual(cached_calls, [[True]])
        for seg in (fresh, cached):
            self.assertEqual(seg.corrected_text, "")
            self.assertEqual(seg.translation_basis, "source")
            self.assertEqual(seg.translated_text, LOCKED_TR)
            self.assertIn(ta.SOURCE_LOCKED_REVIEW_PREFIX, seg.translation_note)

    def test_l3_outage_on_cache_hit_keeps_row_pending_and_skipped_by_bulk_adopt(self):
        seg, calls, model = _translate_one(INTRO_ASR, INTRO_BAD, INTRO_BAD_TR, cached=True, fail_l3=True)
        self.assertEqual(calls, [[True]])
        self.assertEqual(seg.corrected_text, INTRO_BAD)
        self.assertIn(ta.L3_PENDING_REVIEW_NOTE, seg.translation_note)
        self.assertEqual(model.adopt_corrected_text([0], skip_high_risk=True), 0)

    def test_healthy_cache_hit_makes_no_request(self):
        seg, calls, _ = _translate_one("おはよう", None, "早上好", cached=True)
        self.assertEqual(calls, [])
        self.assertEqual(seg.translated_text, "早上好")

    def test_l3_transport_outage_on_mixed_cache_hit_keeps_healthy_row_and_marks_pending(self):
        for skip_failed in (False, True):
            with self.subTest(skip_failed=skip_failed):
                translator = _translator(use_cache=True)
                translator.skip_failed = skip_failed
                translator.max_transient_retries = 0
                segs = [
                    ASRDataSeg(INTRO_ASR, 1000, 4000, segment_id="r1", translation_language="简体中文"),
                    ASRDataSeg("おはよう", 5000, 6000, segment_id="r2", translation_language="简体中文"),
                ]

                def fail_502(**_kwargs):
                    err = RuntimeError("Bad Gateway")
                    err.status_code = 502
                    raise err

                hits = [
                    {"source_text": INTRO_ASR, "corrected_text": INTRO_BAD, "translated_text": INTRO_BAD_TR},
                    {"source_text": "おはよう", "corrected_text": None, "translated_text": "早上好"},
                ]

                with patch.object(translator.client.chat.completions, "create", side_effect=fail_502), patch.object(
                    translator.cache_manager, "get_segment_translation", side_effect=hits
                ):
                    result = translator.translate_subtitle(ASRData(segs))
                row_bad, row_ok = result.segments
                self.assertEqual(row_ok.translated_text, "早上好")
                self.assertEqual(row_ok.translation_note, "")
                self.assertEqual(row_bad.corrected_text, INTRO_BAD)
                self.assertEqual(row_bad.translated_text, INTRO_BAD_TR)
                self.assertIn(ta.L3_PENDING_REVIEW_NOTE, row_bad.translation_note)
                model = SubtitleTableModel(result.to_json())
                self.assertEqual(model.adopt_corrected_text([0], skip_high_risk=True), 0)

    def test_l3_transport_outage_on_fresh_batch_keeps_draft_and_marks_pending(self):
        for skip_failed in (False, True):
            with self.subTest(skip_failed=skip_failed):
                translator = _translator(use_cache=False)
                translator.skip_failed = skip_failed
                translator.max_transient_retries = 0
                segs = [
                    ASRDataSeg(INTRO_ASR, 1000, 4000, segment_id="r1", translation_language="简体中文"),
                    ASRDataSeg("おはよう", 5000, 6000, segment_id="r2", translation_language="简体中文"),
                ]

                def create(**kwargs):
                    payload = json.loads(kwargs["messages"][-1]["content"])
                    targets = payload["targets"]
                    if any(t.get("lock_source") for t in targets):
                        err = RuntimeError("Service Unavailable")
                        err.status_code = 502
                        raise err
                    items = [
                        {
                            "id": t["id"],
                            "corrected_text": INTRO_BAD if t["src"] == INTRO_ASR else None,
                            "translation": INTRO_BAD_TR if t["src"] == INTRO_ASR else "早上好",
                        }
                        for t in targets
                    ]
                    resp = MagicMock()
                    resp.choices = [
                        MagicMock(message=MagicMock(content=json.dumps({"items": items}, ensure_ascii=False)), finish_reason="stop")
                    ]
                    resp.usage = None
                    return resp

                with patch.object(translator.client.chat.completions, "create", side_effect=create):
                    result = translator.translate_subtitle(ASRData(segs))
                row_bad, row_ok = result.segments
                self.assertEqual(row_ok.translated_text, "早上好")
                self.assertEqual(row_bad.corrected_text, INTRO_BAD)
                self.assertIn(ta.L3_PENDING_REVIEW_NOTE, row_bad.translation_note)
                model = SubtitleTableModel(result.to_json())
                self.assertEqual(model.adopt_corrected_text([0], skip_high_risk=True), 0)


class RelistenScoringTests(unittest.TestCase):
    def _saved(self, signature=None):
        data = MultiPassRowResult(
            row_index=0,
            row_key="1",
            start_ms=29160,
            end_ms=33380,
            current_text=INTRO_ASR,
            candidates=[
                MultiPassCandidate(text="こんにちは、ダス専属のクルミカンナです。", sources=["常规原声·Qwen", "常规原声·Whisper"],
                                   fit="unlikely", chinese_gloss="大家好，我是专属艺人来栖环奈"),
            ],
            scoring_signature=signature or "",
        ).to_dict()
        if signature is None:
            # Records saved before scoring signatures existed carry no such key.
            data.pop("scoring_signature")
            data.pop("stale_scoring")
        return data

    def test_legacy_scores_are_dropped_but_readings_kept(self):
        restored = MultiPassRowResult.from_dict(self._saved())
        self.assertEqual([c.text for c in restored.candidates], ["こんにちは、ダス専属のクルミカンナです。"])
        self.assertEqual(restored.candidates[0].context_fit, "")
        self.assertEqual(restored.candidates[0].chinese_gloss, "")
        self.assertTrue(restored.stale_scoring)
        self.assertTrue(restored.needs_audition)
        self.assertEqual(restored.recommended_text, "")
        # Survives the dialog's to_dict/from_dict rebinding.
        self.assertTrue(MultiPassRowResult.from_dict(restored.to_dict()).stale_scoring)

    def test_current_signature_keeps_scores_and_old_version_does_not(self):
        signature = relisten_scoring_signature({"current_text": INTRO_ASR}, "简体中文")
        restored = MultiPassRowResult.from_dict(self._saved(signature))
        self.assertEqual(restored.candidates[0].context_fit, "unlikely")
        self.assertFalse(restored.stale_scoring)
        old = MultiPassRowResult.from_dict(self._saved("relisten-scoring-v1:abc"))
        self.assertEqual(old.candidates[0].context_fit, "")
        self.assertTrue(old.stale_scoring)

    def test_row_result_legacy_gloss_map_is_dropped(self):
        data = RowRetranscribeResult(
            row_index=0, row_key="1", start_ms=0, end_ms=1000, current_text="a",
            whisper_text="b", qwen_text="b", chinese_gloss_map={"b": {"chinese": "乙", "fit": "good"}},
        ).to_dict()
        self.assertIsNotNone(RowRetranscribeResult.from_dict(data).chinese_gloss_map)
        legacy = {k: v for k, v in data.items() if k not in ("scoring_signature", "stale_scoring")}
        restored = RowRetranscribeResult.from_dict(legacy)
        self.assertIsNone(restored.chinese_gloss_map)
        self.assertTrue(restored.stale_scoring)
        self.assertTrue(restored.to_multipass_result().needs_audition)


class RelistenDialogRescoreTests(unittest.TestCase):
    ROWS = {"1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "雨の刃", "translated_subtitle": "雨之刃"}}

    def _entry(self, signature=None):
        data = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=1000, end_ms=2000, current_text="雨の刃",
            candidates=[MultiPassCandidate("破滅の刃", ["常规原声·Whisper"], fit="unlikely", chinese_gloss="旧评分")],
            source_rows=(0,), scoring_signature=signature or "",
        ).to_dict()
        if signature is None:
            data.pop("scoring_signature")
            data.pop("stale_scoring")
        return MultiPassRowResult.from_dict(data)

    def _open(self, entry, *, rows=None, custom_prompt="", config=None, score_fn=None):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        from app.core.bk_asr.row_retranscriber import relisten_span_key
        from app.core.entities import SubtitleConfig

        def gloss(requests, **_kwargs):
            seen.extend(requests)
            if score_fn is not None:
                return score_fn(requests)
            return {req["id"]: {"破滅の刃": {"chinese": "破灭之刃", "fit": "good", "note": ""}} for req in requests}

        seen = []
        active_rows = self.ROWS if rows is None else rows
        first = active_rows["1"]
        key = "qwen_fast_v1|" + relisten_span_key(first["start_time"], first["end_time"], first["original_subtitle"])
        with patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows") as decode, patch(
            "app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", side_effect=gloss,
        ):
            dlg = RowRetranscribeDialog(
                "dummy.mp4", [(0, "1", first["start_time"], first["end_time"], first["original_subtitle"])], None,
                subtitle_rows=active_rows, subtitle_config=config or SubtitleConfig(), custom_prompt=custom_prompt,
                multipass_mode=True, auto_chinese_gloss=True, cached_results={key: entry},
            )
            worker = dlg.worker
            if worker is not None:
                self.assertTrue(worker.wait(3000))
                _qt_app.processEvents()
        return dlg, worker, decode, seen

    def test_stale_cached_scores_are_rescored_without_decoding(self):
        dlg, worker, decode, seen = self._open(self._entry())
        try:
            self.assertEqual(type(worker).__name__, "RelistenRescoreThread")
            decode.assert_not_called()
            self.assertEqual(len(seen), 1)
            detail = dlg._multipass_details[0]
            self.assertEqual(detail.candidate_for("破滅の刃").context_fit, "good")
            self.assertTrue(detail.scoring_signature)
            self.assertFalse(detail.stale_scoring)
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_signature_for_another_context_is_rescored_and_matching_one_is_reused(self):
        dlg, worker, decode, seen = self._open(self._entry("relisten-scoring-v2:not-this-context"))
        try:
            self.assertEqual(type(worker).__name__, "RelistenRescoreThread")
            decode.assert_not_called()
            good_signature = dlg._multipass_details[0].scoring_signature
        finally:
            dlg.close()
            dlg.deleteLater()
        dlg, worker, decode, seen = self._open(self._entry(good_signature))
        try:
            self.assertIsNone(worker)
            self.assertEqual(seen, [])
            self.assertTrue(dlg.restored_from_cache)
            self.assertEqual(dlg._multipass_details[0].candidate_for("破滅の刃").context_fit, "unlikely")
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_unsigned_unscored_entry_after_timeout_is_rescored_on_reopen(self):
        from app.core.entities import SubtitleConfig
        from app.thread.review_threads import score_relisten_results

        unscored = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=1000, end_ms=2000, current_text="雨の刃",
            candidates=[MultiPassCandidate("破滅の刃", ["常规原声·Whisper"])], source_rows=(0,),
        )
        timed_out = score_relisten_results(
            [unscored], self.ROWS, subtitle_config=SubtitleConfig(), gloss_fn=lambda _reqs, **_kw: {},
        )[0]
        persisted = MultiPassRowResult.from_dict(timed_out.to_dict())
        dlg, worker, decode, seen = self._open(persisted)
        try:
            self.assertEqual(type(worker).__name__, "RelistenRescoreThread")
            decode.assert_not_called()
            self.assertEqual(len(seen), 1)
            self.assertEqual(dlg._multipass_details[0].candidate_for("破滅の刃").context_fit, "good")
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_custom_prompt_change_invalidates_relisten_scoring_signature(self):
        dlg, _worker, _decode, _seen = self._open(self._entry(), custom_prompt="破滅 -> 破灭")
        try:
            sig_a = dlg._multipass_details[0].scoring_signature
        finally:
            dlg.close()
            dlg.deleteLater()
        dlg, worker, decode, seen = self._open(self._entry(sig_a), custom_prompt="破滅 -> 破灭\n刃 -> 之刃")
        try:
            self.assertEqual(type(worker).__name__, "RelistenRescoreThread")
            decode.assert_not_called()
            self.assertEqual(len(seen), 1)
            self.assertNotEqual(dlg._multipass_details[0].scoring_signature, sig_a)
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_model_or_endpoint_change_rescores_but_matching_config_reuses_scores(self):
        from app.core.entities import SubtitleConfig

        cfg = SubtitleConfig(llm_model="model-a", base_url="https://one.invalid/v1", api_key="dummy")
        first, _, _, _ = self._open(self._entry(), config=cfg)
        saved = first._multipass_details[0]
        first.close()
        first.deleteLater()
        for model, endpoint, expect_refresh in (
            ("model-a", "https://one.invalid/v1/", False),
            ("model-b", "https://one.invalid/v1", True),
            ("model-a", "https://two.invalid/v1", True),
        ):
            with self.subTest(model=model, endpoint=endpoint):
                active = SubtitleConfig(llm_model=model, base_url=endpoint, api_key="rotated-dummy")
                dlg, worker, decode, seen = self._open(saved, config=active)
                try:
                    self.assertEqual(worker is not None, expect_refresh)
                    self.assertEqual(len(seen), int(expect_refresh))
                    decode.assert_not_called()
                    if expect_refresh:
                        self.assertNotEqual(dlg._multipass_details[0].scoring_signature, saved.scoring_signature)
                finally:
                    dlg.close()
                    dlg.deleteLater()

    def test_partial_result_is_completed_without_reasking_or_decoding(self):
        from app.core.entities import SubtitleConfig
        from app.thread.review_threads import score_relisten_results

        a, b = "破滅の刃", "次の人です"
        row = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=1000, end_ms=2000, current_text="雨の刃", source_rows=(0,),
            candidates=[MultiPassCandidate(a, ["Whisper"]), MultiPassCandidate(b, ["Qwen"])],
        )
        config = SubtitleConfig(llm_model="model-a", base_url="https://one.invalid/v1")
        partial = score_relisten_results(
            [row], self.ROWS, subtitle_config=config, target_language="简体中文",
            gloss_fn=lambda _reqs, **_kw: {"0": {a: {"chinese": "已有释义", "fit": "good"}}},
        )[0]
        self.assertEqual(row.candidate_for(a).chinese_gloss, "")
        self.assertEqual(partial.candidate_for(b).chinese_gloss, "")
        dlg, worker, decode, seen = self._open(
            MultiPassRowResult.from_dict(partial.to_dict()), config=config,
            score_fn=lambda requests: {req["id"]: {b: {"chinese": "下一位", "fit": "good"}} for req in requests},
        )
        try:
            self.assertEqual(type(worker).__name__, "RelistenRescoreThread")
            self.assertEqual([req["candidates"] for req in seen], [[b]])
            decode.assert_not_called()
            detail = dlg._multipass_details[0]
            self.assertEqual(detail.candidate_for(a).chinese_gloss, "已有释义")
            self.assertEqual(detail.candidate_for(b).chinese_gloss, "下一位")
        finally:
            dlg.close()
            dlg.deleteLater()
        dlg, worker, decode, seen = self._open(detail, config=config)
        try:
            self.assertIsNone(worker)
            self.assertEqual(seen, [])
            decode.assert_not_called()
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_compare_dialog_context_hides_untrusted_translations(self):
        rows = {
            "1": {
                "start_time": 1000,
                "end_time": 2000,
                "original_asr_text": INTRO_ASR,
                "original_subtitle": INTRO_ASR,
                "corrected_text": INTRO_BAD,
                "translated_subtitle": INTRO_BAD_TR,
                "translation_basis": "proposed_correction",
                "review_status": "pending",
            },
            "2": {
                "start_time": 2500,
                "end_time": 3500,
                "original_subtitle": "次の人です",
                "translated_subtitle": "下一位",
                "translation_basis": "source",
            },
        }
        entry = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=1000, end_ms=2000, current_text=INTRO_ASR,
            candidates=[MultiPassCandidate("こんにちは、ダス専属のクルミカンナです。", ["常规原声·Qwen"], fit="good", chinese_gloss="测试")],
            source_rows=(0,),
            scoring_signature=relisten_scoring_signature({"current_text": INTRO_ASR}, ""),
        )
        dlg, _worker, _decode, _seen = self._open(entry, rows=rows)
        try:
            _b1, _a1, cur_tr1 = dlg._surrounding_context_for_item(dlg.results[0])
            self.assertEqual(cur_tr1, "")
            row2_item = RowRetranscribeResult(
                row_index=1, row_key="2", start_ms=2500, end_ms=3500, current_text="次の人です", source_rows=(1,),
            )
            before2, _a2, cur_tr2 = dlg._surrounding_context_for_item(row2_item)
            self.assertEqual(before2, [(INTRO_ASR, "")])
            self.assertEqual(cur_tr2, "下一位")
        finally:
            dlg.close()
            dlg.deleteLater()


class RelistenContextTrustTests(unittest.TestCase):
    PENDING = {
        "original_asr_text": INTRO_ASR,
        "original_subtitle": INTRO_ASR,
        "corrected_text": INTRO_BAD,
        "translated_subtitle": "大家好，我是VTuber来栖环奈",
        "translation_basis": "proposed_correction",
        "review_status": "pending",
    }
    NEXT = {"original_subtitle": "次の人です", "translated_subtitle": "下一位", "translation_basis": "source"}

    def test_translation_of_pending_proposal_is_hidden_from_row_and_neighbours(self):
        rows = {"1": dict(self.PENDING), "2": dict(self.NEXT)}
        own = relisten_context_for_rows(rows, [0])
        self.assertEqual(own["current_translation"], "")
        self.assertFalse(own["source_unverified"])
        nxt = relisten_context_for_rows(rows, [1])
        self.assertEqual(nxt["before"], [(INTRO_ASR, "")])
        self.assertEqual(nxt["current_translation"], "下一位")

    def test_batch_frozen_adopted_rewrite_stays_unverified(self):
        row = {
            "original_asr_text": INTRO_ASR,
            "original_subtitle": INTRO_BAD,
            "translated_subtitle": "大家好，我是VTuber来栖环奈",
            "translation_basis": "source",
            "review_status": "frozen",
            "edit_origin": "user_edited",
            "correction_decision": "accepted",
            "correction_decision_text": INTRO_BAD,
        }
        ctx = relisten_context_for_rows({"1": row, "2": dict(self.NEXT)}, [0])
        self.assertTrue(ctx["source_unverified"])
        self.assertEqual(ctx["current_translation"], "")
        nxt = relisten_context_for_rows({"1": row, "2": dict(self.NEXT)}, [1])
        self.assertEqual(nxt["before"], [(INTRO_ASR, "")])

    def test_manual_edit_or_explicit_relisten_choice_confirms_rewrite(self):
        typed = {
            "original_asr_text": INTRO_ASR, "original_subtitle": "こんにちは、ダス専属のくるみかんなです",
            "translated_subtitle": "大家好，我是DAS专属的胡桃环奈", "translation_basis": "source",
            "edit_origin": "user_edited",
        }
        heard = dict(typed, edit_origin="llm", relisten_choice={
            "text": "こんにちは、ダス専属のくるみかんなです", "explicit": True, "high_risk": False,
        })
        for row in (typed, heard):
            ctx = relisten_context_for_rows({"1": row}, [0])
            self.assertTrue(ctx["source_confirmed"])
            self.assertFalse(ctx["source_unverified"])
            self.assertEqual(ctx["current_translation"], "大家好，我是DAS专属的胡桃环奈")

    def test_legacy_adopted_high_risk_rewrite_with_pending_decision_stays_unverified(self):
        legacy_row = {
            "original_asr_text": "AVで体調良いってすごく良いことだから",
            "original_subtitle": "汗かいて体調良いってすごく良いことだから",
            "translated_subtitle": "出出汗身体感觉舒服这可是件极好的事",
            "translation_basis": "source",
            "review_status": "frozen",
            "edit_origin": "user_edited",
            "correction_decision": "pending",
        }
        ctx = relisten_context_for_rows({"1": legacy_row, "2": dict(self.NEXT)}, [0])
        self.assertTrue(ctx["source_unverified"])
        self.assertEqual(ctx["current_translation"], "")
        nxt = relisten_context_for_rows({"1": legacy_row, "2": dict(self.NEXT)}, [1])
        self.assertEqual(nxt["before"], [("AVで体調良いってすごく良いことだから", "")])


class CorrectionDecisionBindingTests(unittest.TestCase):
    SRC = "この言葉を教えて"
    OLD = "この言葉を教えてね"
    NEW = "この言葉を教えてください"

    def _decide(self, decision):
        data = {"1": dict(original_subtitle=self.SRC, translated_subtitle="请告诉我这个词", translation_language="简体中文",
                          start_time=0, end_time=1000, corrected_text=self.OLD, segment_id="row1")}
        model = SubtitleTableModel(data)
        (model.adopt_corrected_text if decision == "accepted" else model.reject_corrected_text)([0])
        state = ProjectTranslationState(project_id="local", target_language="简体中文")
        seg = ASRData.from_json(data).segments[0]
        state.sync_from_segments([seg], action="manual_save")
        return state, seg

    def test_other_language_proposal_does_not_inherit_decision(self):
        for decision in ("accepted", "rejected"):
            with self.subTest(decision=decision):
                state, seg = self._decide(decision)
                state.prepare_language([seg], "英语")
                OpenAITranslator._create_segments([seg], {"1": make_translation_row(seg.text, self.NEW, "Please.")})
                state.target_language = "英语"
                state.sync_from_segments([seg], action="translate")
                state = ProjectTranslationState.from_dict(state.to_dict())
                self.assertEqual(state.segments["row1"]["correction_decision"], "pending")
                reopened = ASRDataSeg(seg.text, 0, 1000, segment_id="row1")
                state.prepare_language([reopened], "英语")
                self.assertEqual(reopened.correction_decision, "pending")
                fresh = SubtitleTableModel(ASRData([reopened]).to_json())
                self.assertEqual(fresh.count_bulk_adopt_skipped([0]), 0)
                # The original track keeps its own decision.
                back = ASRDataSeg(seg.text, 0, 1000, segment_id="row1")
                state.prepare_language([back], "简体中文")
                self.assertEqual(back.correction_decision, decision)

    def test_same_language_reproposal_of_rejected_wording_stays_rejected(self):
        state, seg = self._decide("rejected")
        self.assertEqual(seg.correction_decision_text, self.OLD)
        OpenAITranslator._create_segments([seg], {"1": make_translation_row(seg.text, self.OLD, "请告诉我这个词吧")})
        self.assertEqual(seg.correction_decision, "rejected")
        OpenAITranslator._create_segments([seg], {"1": make_translation_row(seg.text, self.NEW, "请告诉我")})
        self.assertEqual(seg.correction_decision, "pending")

    def test_rejected_proposal_survives_remove_punctuation_on_retranslate(self):
        seg = ASRDataSeg(self.SRC, 0, 1000, segment_id="p1", translation_language="简体中文")
        OpenAITranslator._create_segments([seg], {"1": make_translation_row(seg.text, self.OLD + "。", "请告诉我这个词。")})
        ASRData([seg]).remove_punctuation()
        model = SubtitleTableModel(ASRData([seg]).to_json())
        model.reject_corrected_text([0])
        rejected_seg = ASRData.from_json(model._data).segments[0]
        OpenAITranslator._create_segments(
            [rejected_seg], {"1": make_translation_row(rejected_seg.text, self.OLD + "。", "请告诉我这个词。")}
        )
        ASRData([rejected_seg]).remove_punctuation()
        self.assertEqual(rejected_seg.correction_decision, "rejected")
        self.assertEqual(SubtitleTableModel(ASRData([rejected_seg]).to_json()).count_bulk_adopt_skipped([0]), 1)

    def test_manual_source_edit_clears_stale_accepted_decision(self):
        data = {
            "1": {
                "original_asr_text": INTRO_ASR,
                "original_subtitle": INTRO_BAD,
                "translated_subtitle": INTRO_BAD_TR,
                "translation_basis": "source",
                "edit_origin": "user_edited",
                "review_status": "frozen",
                "correction_decision": "accepted",
                "start_time": 0,
                "end_time": 1000,
            }
        }
        model = SubtitleTableModel(data)
        model.setData(model.index(0, 2), "こんにちは、ダス専属のくるみかんなです")
        model.setData(model.index(0, 3), "大家好，我是DAS专属的胡桃环奈")
        ctx = relisten_context_for_rows(model._data, [0])
        self.assertTrue(ctx["source_confirmed"])
        self.assertFalse(ctx["source_unverified"])
        self.assertEqual(ctx["current_translation"], "大家好，我是DAS专属的胡桃环奈")


class WordMappingDriftTests(unittest.TestCase):
    WORDS = [
        RawWordEvidence("w0", 1, "ヤ", 8454600, 8454870, 0.32, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence("w1", 1, "バ", 8467680, 8468220, 0.61, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence("w2", 1, "い?", 8468220, 8468680, 0.98, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence("w3", 2, "ヤ", 8468700, 8468880, 0.82, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence("w4", 2, "バ", 8468880, 8469100, 0.99, TIMING_ORIGIN_REAL_WORD),
        RawWordEvidence("w5", 2, "い", 8469100, 8469460, 0.99, TIMING_ORIGIN_REAL_WORD),
    ]

    def test_shared_boundary_drift_does_not_hand_next_cue_words_to_previous(self):
        for drift in (0, 5, 6, 10, 50, 150):
            with self.subTest(drift=drift):
                edge = 8468695 + drift
                cues = [ASRDataSeg("ヤバい?", 8467460, edge), ASRDataSeg("ヤバい", edge, 8469460)]
                proj, _ = _map_cues_to_raw_words(cues, self.WORDS, default_origin=TIMING_ORIGIN_REAL_WORD)
                self.assertEqual(proj[0].source_word_ids, ["w0", "w1", "w2"])
                self.assertEqual(proj[1].source_word_ids, ["w3", "w4", "w5"])

    def test_repeated_word_keeps_its_own_run_when_next_cue_has_one(self):
        words = [
            RawWordEvidence("a", 0, "うん", 1450, 1700, 0.9, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("b", 1, "うん", 2000, 2200, 0.9, TIMING_ORIGIN_REAL_WORD),
        ]
        cues = [ASRDataSeg("うん", 1000, 1500), ASRDataSeg("うん", 1500, 3000)]
        proj, _ = _map_cues_to_raw_words(cues, words, default_origin=TIMING_ORIGIN_REAL_WORD)
        self.assertEqual([p.source_word_ids for p in proj], [["a"], ["b"]])

    def test_three_consecutive_repeated_cues_with_shared_boundary_drift(self):
        words = [
            *self.WORDS,
            RawWordEvidence("w6", 3, "ヤ", 8469465, 8469650, 0.85, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w7", 3, "バ", 8469650, 8469900, 0.99, TIMING_ORIGIN_REAL_WORD),
            RawWordEvidence("w8", 3, "い", 8469900, 8470200, 0.99, TIMING_ORIGIN_REAL_WORD),
        ]
        cues = [
            ASRDataSeg("ヤバい?", 8467460, 8468701),
            ASRDataSeg("ヤバい", 8468701, 8469466),
            ASRDataSeg("ヤバい", 8469466, 8470200),
        ]
        proj, _ = _map_cues_to_raw_words(cues, words, default_origin=TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(
            [p.source_word_ids for p in proj],
            [["w0", "w1", "w2"], ["w3", "w4", "w5"], ["w6", "w7", "w8"]],
        )

    def test_non_prefix_next_cue_is_not_stolen_on_boundary_drift(self):
        words = [
            *self.WORDS[:3],
            RawWordEvidence("w_eh", 2, "え", 8468696, 8468700, 0.90, TIMING_ORIGIN_REAL_WORD),
            *self.WORDS[3:],
            RawWordEvidence("w_q", 2, "?", 8469460, 8469465, 0.95, TIMING_ORIGIN_REAL_WORD),
        ]
        cues = [
            ASRDataSeg("ヤバい?", 8467460, 8468701),
            ASRDataSeg("え、ヤバい?", 8468701, 8469470),
        ]
        proj, _ = _map_cues_to_raw_words(cues, words, default_origin=TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(
            [p.source_word_ids for p in proj],
            [["w0", "w1", "w2"], ["w_eh", "w3", "w4", "w5", "w_q"]],
        )


class ConfirmedNameAnchorTests(unittest.TestCase):
    CORPUS = [
        "かんなちゃんおはよう", "かんなちゃん2本目ってことで", "かんなちゃんの体",
        "ここかんなちゃんすごい", "次はかんなちゃん", "かんなちゃん頑張ろう",
        "タンナちゃんこんなになってるよ", "タンナちゃんにも舐めてほしい",
        "花菜ちゃんはなめられるのが大好き?", "花菜ちゃんを",
    ]

    def _context(self, confirmed):
        glossary = [dict(source="かんな", target="环奈", category="人名", status="user_verified")] if confirmed else []
        return ProjectTranslationContext.from_dict({"glossary_by_language": {"简体中文": glossary}, "glossary": []})

    def test_confirmed_name_still_anchors_homophone_variants(self):
        ctx = self._context(True)
        terms = ag.extract_recurring_terms(self.CORPUS, existing_prompt=ctx.compile_prompt_text("简体中文"))
        by_form = {t.forms[0]: t for t in terms}
        self.assertNotIn("かんな", by_form)
        tanna_links = [rv for rv in by_form["タンナ"].related_variants if rv.get("kind") == "possible_same_person_as"]
        self.assertEqual(tanna_links[0]["form"], "かんな")
        self.assertTrue(tanna_links[0]["confirmed"])
        hana_links = [rv["form"] for rv in by_form["花菜"].related_variants if rv.get("kind") == "possible_same_person_as"]
        self.assertEqual(hana_links[0], "かんな")
        entries, _ = ag._filter_and_validate_entries(
            [{"source": "タンナ", "target": "丹娜", "note": "人名"}], terms, self.CORPUS, "简体中文",
        )
        self.assertIn("疑似「かんな」", entries[0][2])

    def test_reply_with_only_the_variant_is_still_flagged(self):
        terms = ag.extract_recurring_terms(self.CORPUS)
        entries, _ = ag._filter_and_validate_entries(
            [{"source": "タンナ", "target": "丹娜", "note": "人名"}], terms, self.CORPUS, "简体中文",
        )
        self.assertIn("疑似「かんな」", entries[0][2])
        merged, _ = ag._filter_and_validate_entries(
            [{"source": "かんな", "target": "环奈", "note": "人名"}, {"source": "タンナ", "target": "环奈", "note": "人名"}],
            terms, self.CORPUS, "简体中文",
        )
        self.assertNotIn("疑似", dict((s, n) for s, _t, n in merged)["タンナ"])

    def test_cache_version_bumped_and_low_count_confirmed_name_still_anchors(self):
        self.assertNotEqual(ag.AUTO_GLOSSARY_CACHE_VERSION, "auto-glossary-v3")
        low_corpus = [
            "こんにちは、くるみかんなです",
            "かんなちゃんおはよう",
            "タンナちゃんこんなになってるよ",
            "タンナちゃんにも舐めてほしい",
        ]
        ctx = self._context(True)
        terms = ag.extract_recurring_terms(low_corpus, existing_prompt=ctx.compile_prompt_text("简体中文"))
        by_form = {t.forms[0]: t for t in terms}
        links = [rv for rv in by_form["タンナ"].related_variants if rv.get("kind") == "possible_same_person_as"]
        self.assertTrue(links)
        self.assertEqual(links[0]["form"], "かんな")
        self.assertTrue(links[0]["confirmed"])


class HiraganaNameMatchTests(unittest.TestCase):
    def test_names_and_nouns_after_kanji_match(self):
        for term, text in (
            ("かんな", "橋本かんなです"),
            ("かんな", "山田かんなが来ました"),
            ("かんな", "橋本かんなから電話が来た"),
            ("かんな", "橋本かんなでも分かる"),
            ("かんな", "橋本かんなじゃない"),
            ("ねこ", "黒ねこが寝てる"),
            ("ねこ", "黒ねこで遊ぶ"),
            ("かんな", "かんな先生"),
            ("かんな", "こんにちは、くるみかんなです"),
            ("かんな", "うちのかんないる？"),
            ("かんな", "くるみかんないる？"),
            ("かんな", "山田かんないたよ"),
            ("かんな", "山田かんないつ来る？"),
            ("かんな", "かんないない？"),
            ("みな", "みな行こう"),
        ):
            with self.subTest(text=text):
                self.assertTrue(glossary_entry_matches_text(GlossaryEntry(term, "X"), text))

    def test_verb_conjugations_do_not_match(self):
        for term, text in (
            ("かんな", "わかんないよ"),
            ("かんな", "分かんないから"),
            ("かんな", "わかんなかった"),
            ("かんな", "分かんなくて"),
            ("かんな", "わかんないな"),
            ("かんな", "分かんないらしい"),
            ("かんな", "分かんないまま"),
            ("たんな", "たんないよ"),
            ("みな", "みないで"),
            ("まり", "集まりました"),
        ):
            with self.subTest(text=text):
                self.assertFalse(glossary_entry_matches_text(GlossaryEntry(term, "X"), text))


class ExactTermCacheCompatibilityTests(unittest.TestCase):
    def test_only_nonempty_term_spans_change_batch_identity(self):
        from app.core.subtitle_processor.segment_cache import BatchContextSnapshot

        kwargs = dict(
            batch_rows=[{"src": "かんなさん"}], before=(), after=(), source_language="ja",
            target_language="简体中文", base_url="https://test.invalid/v1", model_name="mock",
            temperature=0.1, is_reflect=False, prompt_hash="test", glossary_version="glossary",
        )
        ordinary = BatchContextSnapshot.build(**kwargs)
        empty = BatchContextSnapshot.build(**kwargs, exact_dnt_spans_by_slot=[()])
        protected = BatchContextSnapshot.build(**kwargs, exact_dnt_spans_by_slot=[("かんな",)])
        self.assertEqual(ordinary.segment_cache_key(0, "かんなさん"), empty.segment_cache_key(0, "かんなさん"))
        self.assertNotEqual(ordinary.segment_cache_key(0, "かんなさん"), protected.segment_cache_key(0, "かんなさん"))


class Http400PriorityTests(unittest.TestCase):
    @staticmethod
    def _error(message):
        err = RuntimeError(message)
        err.status_code = 400
        return err

    def test_specific_cause_wins_over_generic_status(self):
        cases = {
            "User location is not supported for the API use. FAILED_PRECONDITION": True,
            "FAILED_PRECONDITION: invalid input, too many tokens for this request": False,
            "invalid input: API_KEY_INVALID": True,
            "FAILED_PRECONDITION": True,
            "PERMISSION_DENIED: context length exceeded": False,
            "content_filter triggered on invalid prompt": False,
        }
        for message, fatal in cases.items():
            with self.subTest(message=message):
                result = classify_fatal_api_error(self._error(message))
                self.assertEqual(result is not None, fatal)
                if fatal:
                    self.assertIsInstance(result, FatalAPIError)
        self.assertIn("API Key", str(classify_fatal_api_error(self._error("invalid input: API_KEY_INVALID"))))


if __name__ == "__main__":
    unittest.main()
