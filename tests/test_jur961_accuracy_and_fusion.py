# -*- coding: utf-8 -*-
"""Regression tests for accuracy, false-positive suppression, 4-axis review fusion,
relisten guardrails, export safety gate, auto-glossary, and state/evidence sync
derived from real-world 489155.com@JUR-961 failure modes.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import isolated_app_data  # noqa: F401
from qt_test_support import application as qt_application  # noqa: F401

from app.application.subtitle_edit_service import SubtitleEditService
from app.common.config import cfg
from app.components.subtitle_edit_controls import _unresolved_high_risk_rows
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    ASRVerificationEvidence,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawSegmentEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    build_from_faster_whisper,
)
from app.core.bk_asr.asr_verifier import ASRVerifier, ASRVerifierConfig, ASRVerifierReport
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.hallucination_audit import VerificationRegion
from app.core.bk_asr.hallucination_phrases import load_phrase_catalog, looks_looping
from app.core.bk_asr.hallucination_settings import HallucinationConfig
from app.core.bk_asr.japanese_segment_refiner import JapaneseSegmentRefiner
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    _is_near_silent_metrics,
    _is_spelling_variant_same_reading,
    _rank_multipass_candidates,
    apply_multipass_context_ranking,
)
from app.core.subtitle_processor.auto_glossary import (
    build_auto_glossary_prompt,
    extract_recurring_terms,
)
from app.core.subtitle_processor.review_assistant import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    build_review_queue,
)
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.subtitle_workspace import SubtitleWorkspace


def _words(specs, seg_index=0):
    return [{"word": w, "start": st, "end": en, "probability": 0.92} for w, st, en in specs]


class Jur961AccuracyAndFusionTests(unittest.TestCase):
    def test_looks_looping_precision_and_comma_sentence_loop_recall(self):
        # Natural emphatic prefix should NOT false-positive
        self.assertFalse(looks_looping("そうそうそうそうそう、遠隔ご褒美。"))
        # Pure 2-char loop dominating the utterance MUST trigger
        self.assertTrue(looks_looping("そうそうそうそうそう"))
        # Comma-containing repeated clause MUST trigger
        self.assertTrue(
            looks_looping(
                "あなたは、私のために、あなたの体を動かしてください。" * 3
            )
        )

    def test_refiner_v4_prevents_cross_speaker_merges_moan_chaining_and_moraic_n_split(self):
        refiner = JapaneseSegmentRefiner(max_chars=30)

        # 1. Cross-speaker backchannels, questions, and complete-clause replies must NOT merge
        pairs = [
            ("じゃあ俺帰るわ", "え"),
            ("ちょっと待ってください", "行くな"),
            ("落書きのオムレツ入ってるから", "え?"),
            ("向こう", "はい"),
            ("大丈夫あれは下手黄色", "맬"),
        ]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                cues = [ASRDataSeg(left, 1000, 2200), ASRDataSeg(right, 2250, 2550)]
                meta = [{"words": _words([(left, 1.0, 2.2), (right, 2.25, 2.55)])}]
                out, _ = refiner.refine(cues, meta)
                self.assertEqual([c.text for c in out], [left, right])

        # 2. Repeated short moans must NOT chain into えええええ / いいいい
        moan_cues = [ASRDataSeg("え", 1000 + i * 300, 1250 + i * 300) for i in range(6)]
        moan_meta = [{"words": _words([("え", 1.0 + i * 0.3, 1.25 + i * 0.3) for i in range(6)])}]
        moan_out, _ = refiner.refine(moan_cues, moan_meta)
        self.assertEqual([c.text for c in moan_out], ["え"] * 6)

        # 3. Moraic nasal `ん` must never open the right half of a split
        cues = [ASRDataSeg("うわうんうんうんうんうんうんうんうんうんうんうんうんうんうんうん", 0, 12000)]
        meta = [{
            "words": _words([
                ("うわうんう", 0.0, 4.0),
                ("ん", 6.0, 6.2),
                ("うんうんうんうんうんうんうん", 6.2, 12.0),
            ])
        }]
        out, _ = refiner.refine(cues, meta)
        for seg in out[1:]:
            self.assertFalse(seg.text.startswith("ん"))

    def test_deterministic_repetition_retry_unconfirmed_does_not_block_asr_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = object.__new__(FasterWhisperASR)
            engine.audit_dir = Path(tmp) / "audit"
            engine.source_name = "demo.wav"
            engine.model_path = "large-v3"
            engine.crc32_hex = "12345678"
            engine.phrase_catalog = load_phrase_catalog("ja")
            engine.hallucination_config = HallucinationConfig()
            engine._get_key = lambda: "12345678-key"
            engine.last_run = {}

            unconfirmed = [{
                "start_ms": 1000, "end_ms": 4000, "text": "あーあーあー",
                "decision": "kept", "reason": "repetition_retry_unconfirmed",
                "repair_candidate": True, "matched_cues": 0, "evidence": {},
            }]
            engine._save_filter_report("checked", unconfirmed, [])
            self.assertEqual(engine.last_run["hallucination_check"]["unresolved_regions"], 1)
            self.assertEqual(engine.last_run["hallucination_check"]["cache_blocking_regions"], 0)
            self.assertTrue(engine._can_cache_result())

            failed = [{**unconfirmed[0], "reason": "repetition_retry_failed"}]
            engine._save_filter_report("checked", failed, [])
            self.assertEqual(engine.last_run["hallucination_check"]["cache_blocking_regions"], 1)
            self.assertFalse(engine._can_cache_result())

    def test_build_from_faster_whisper_preserves_vad_speech_spans(self):
        meta = [{
            "start": 1.0, "end": 2.0, "text": "テスト。",
            "words": [{"word": "テスト。", "start": 1.0, "end": 2.0, "probability": 0.95}],
        }]
        spans = [{"start_ms": 800, "end_ms": 2200, "duration_ms": 1400, "detector": "silero_v4"}]
        track = build_from_faster_whisper(
            metadata_segments=meta,
            kept_segments=[ASRDataSeg("テスト。", 1000, 2000)],
            vad_speech_spans=spans,
            language="ja",
        )
        self.assertEqual(len(track.raw_evidence.vad_speech_spans), 1)
        self.assertEqual(track.raw_evidence.vad_speech_spans[0]["detector"], "silero_v4")
        self.assertTrue(track.raw_evidence.verify_integrity())

    def test_verifier_catches_foreign_script_leaks_suppresses_backchannels_and_rebinds_segment_ids(self):
        run_id = "asr-jur961-check"
        raw_cues = [
            ("大丈夫あれは下手黄色맬", 1000, 2500, 0.85),
            ("あすいものרים", 3000, 4200, 0.80),
            ("あぼつかized", 5000, 6200, 0.78),
            ("4me", 7000, 7800, 0.75),
            ("lascdjん", 8000, 9200, 0.72),
            ("SNSで見たよ", 10000, 11200, 0.90),  # Valid uppercase acronym -> NOT foreign
            ("はい。", 12000, 12400, 0.30),  # Routine short backchannel -> NOT weak_speech
            ("こっちこっちこっちこっち", 13000, 15000, 0.82),  # Healthy emphatic repeat -> NOT repetition
        ]
        words = []
        raw_segs = []
        cues = []
        for idx, (txt, s_ms, e_ms, prob) in enumerate(raw_cues):
            wid = f"{run_id}:w:{idx:06d}"
            words.append(RawWordEvidence(wid, idx, txt, s_ms, e_ms, prob, TIMING_ORIGIN_REAL_WORD))
            raw_segs.append(RawSegmentEvidence(idx, txt, s_ms, e_ms, (wid,), 0.05, -0.25, 1.1))
            cues.append(SubtitleCueProjection(idx + 1, s_ms, e_ms, txt, "", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", [wid]))

        track = ASREvidenceTrack(
            asr_run_id=run_id,
            language="ja",
            detected_language="ja",
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            raw_evidence=RawASREvidence(words=tuple(words), raw_segments=tuple(raw_segs)),
            derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
            subtitle_projection=SubtitleProjectionEvidence(cues=cues),
        )
        verifier = ASRVerifier(config=ASRVerifierConfig(), secondary_fn=lambda c, w, cfg: {})
        report = verifier.run_shadow(track, run_secondary=False)

        lang_texts = {ev.primary_text for ev in report.evidence if ev.suspect_type == "language"}
        self.assertEqual(
            lang_texts,
            {"大丈夫あれは下手黄色맬", "あすいものרים", "あぼつかized", "4me", "lascdjん"},
        )
        self.assertFalse(any(ev.primary_text == "はい。" for ev in report.evidence))
        self.assertFalse(any(ev.primary_text == "こっちこっちこっちこっち" for ev in report.evidence))
        self.assertTrue(all(ev.segment_id is None for ev in report.evidence))

        # Bind segment_ids on track and rebind report without re-running VAD
        for idx, cue in enumerate(track.subtitle_projection.cues, 1):
            cue.segment_id = f"seg-{idx}"
        rebound = report.rebind_segment_ids_from_track(track)
        self.assertEqual(rebound, 5)
        self.assertEqual({ev.segment_id for ev in report.evidence}, {"seg-1", "seg-2", "seg-3", "seg-4", "seg-5"})

    def test_four_axis_fusion_deduplicates_correlated_echoes_and_escalates_orthogonal_signals(self):
        model_data = {
            # Row 1: correlated same-axis echo (weak_speech + low_conf_cluster + drift) -> ONE card, stays MEDIUM
            "1": {
                "start_time": 1000, "end_time": 2600, "segment_id": "s1",
                "original_subtitle": "ちょっと難しい表現だね", "translated_subtitle": "有点难的表达呢",
            },
            # Row 2: orthogonal corroboration (weak_speech [acoustic] + tr-corr [semantic]) -> ASR card promoted to HIGH
            "2": {
                "start_time": 4000, "end_time": 5800, "segment_id": "s2",
                "original_subtitle": "痛もうよ", "corrected_text": "頼もうよ",
                "translated_subtitle": "拜托了啦",
            },
            # Row 3: ignored nonverbal row -> overlapping unverified gap must be suppressed
            "3": {
                "start_time": 8000, "end_time": 9500, "segment_id": "s3",
                "original_subtitle": "あああああ", "translated_subtitle": "", "review_status": "ignored",
            },
            # Row 4: residual overlong greeting (>= 7s) + foreign leak
            "4": {
                "start_time": 20000, "end_time": 42000, "segment_id": "s4",
                "original_subtitle": "おやすみなさい。", "translated_subtitle": "晚安。",
            },
            "5": {
                "start_time": 45000, "end_time": 46500, "segment_id": "s5",
                "original_subtitle": "大丈夫あれは下手黄色맬", "translated_subtitle": "没关系那是黄色",
            },
        }
        report = ASRVerifierReport(
            verifier_version="asr-verifier-v1-shadow",
            mode="shadow",
            evidence=[
                # Same-axis echo on Row 1
                ASRVerificationEvidence(
                    evidence_id="ev-w1", segment_id="s1", start_ms=1000, end_ms=2600,
                    suspect_type="weak_speech", error_category="recognition_error",
                    primary_text="ちょっと難しい表現だね", reason_codes=["low_mean_word_probability"],
                ),
                ASRVerificationEvidence(
                    evidence_id="ev-c1", segment_id="s1", start_ms=1100, end_ms=2400,
                    suspect_type="alignment_anomaly", error_category="alignment_anomaly",
                    primary_text="難しい表現", reason_codes=["low_confidence_word_cluster"],
                ),
                ASRVerificationEvidence(
                    evidence_id="ev-d1", segment_id="s1", start_ms=1000, end_ms=2600,
                    suspect_type="alignment_anomaly", error_category="alignment_anomaly",
                    primary_text="ちょっと難しい表現だね", reason_codes=["projection_boundary_drift"],
                ),
                # Row 2 acoustic signal paired with tr-corr
                ASRVerificationEvidence(
                    evidence_id="ev-w2", segment_id="s2", start_ms=4000, end_ms=5800,
                    suspect_type="weak_speech", error_category="recognition_error",
                    primary_text="痛もうよ", reason_codes=["low_mean_word_probability"],
                ),
                # Short unverified gap (1.2s) -> LOW
                ASRVerificationEvidence(
                    evidence_id="ev-gap-short", start_ms=14000, end_ms=15200,
                    suspect_type="gap", error_category="missing_speech",
                    reason_codes=["gap_inter_cue", "secondary_not_run"],
                ),
                # Long unverified gap (3.2s) -> MEDIUM
                ASRVerificationEvidence(
                    evidence_id="ev-gap-long", start_ms=50000, end_ms=53200,
                    suspect_type="gap", error_category="missing_speech",
                    reason_codes=["gap_inter_cue", "secondary_not_run"],
                ),
                # Unverified gap overlapping ignored row 3 -> suppressed
                ASRVerificationEvidence(
                    evidence_id="ev-gap-ign", start_ms=8200, end_ms=9400,
                    suspect_type="gap", error_category="missing_speech",
                    reason_codes=["gap_inter_cue", "secondary_not_run"],
                ),
            ],
            telemetry={}, summary={}, elapsed_ms=1.0, secondary_decode_count=0, secondary_elapsed_ms=0.0,
        )
        queue = build_review_queue(model_data, shadow_report=report)
        by_id = {it.item_id: it for it in queue}

        # Row 1 collapsed to 1 ASR card and stays MEDIUM (not falsely escalated)
        row1_asr = [it for it in queue if it.row_index == 0 and it.category != "translation_review"]
        self.assertEqual(len(row1_asr), 1)
        self.assertEqual(row1_asr[0].priority, PRIORITY_MEDIUM)

        # Row 2 ASR card escalated to HIGH by orthogonal acoustic + semantic corroboration
        row2_asr = [it for it in queue if it.row_index == 1 and it.category != "translation_review"]
        self.assertEqual(len(row2_asr), 1)
        self.assertEqual(row2_asr[0].priority, PRIORITY_HIGH)
        self.assertTrue(any("多维确认" in b for b in row2_asr[0].meta_badges))

        # Gap gating & ignored suppression
        self.assertEqual(by_id["verifier:ev-gap-short"].priority, PRIORITY_LOW)
        self.assertEqual(by_id["verifier:ev-gap-long"].priority, PRIORITY_MEDIUM)
        self.assertNotIn("verifier:ev-gap-ign", by_id)

        # Overlong おやすみなさい and Hangul leak both caught as HIGH
        self.assertEqual(by_id["heur-halluc:s4"].priority, PRIORITY_HIGH)
        self.assertEqual(by_id["heur-lang:s5"].priority, PRIORITY_HIGH)

    def test_relisten_guardrails_spelling_dedup_and_nonverbal_writeback(self):
        # 1. Near-silent energy gate
        self.assertTrue(_is_near_silent_metrics({"rms_db": -52.0, "voiced_frame_ratio": 0.05}))
        self.assertFalse(_is_near_silent_metrics({"rms_db": -35.0, "voiced_frame_ratio": 0.45}))

        # 2. Kana/kanji spelling variant dedup protects homophones & negations
        self.assertTrue(_is_spelling_variant_same_reading("みなさん。", "皆さん!"))
        self.assertTrue(_is_spelling_variant_same_reading("おかえりなさいませ。", "お帰りなさいませ。"))
        self.assertFalse(_is_spelling_variant_same_reading("これ呼んで", "これ読んで"))
        self.assertFalse(_is_spelling_variant_same_reading("はいれます", "はいれません"))

        cands, best, _ = _rank_multipass_candidates([("常规原声·Whisper", "皆さん!")], "みなさん。")
        self.assertEqual(best, "")
        self.assertTrue(cands[0].matches_rejected)

        # 3. Universal safety guardrails block risky auto-checks even when unresolved_verification=False
        # (a) Nonverbal collapse (パパパパ当たってるね -> あ)
        collapse_row = MultiPassRowResult(
            0, "1", 1000, 3000, "パパパパ当たってるね",
            [MultiPassCandidate("あ", ["常规原声·Whisper", "常规原声·Qwen"], fit="good")],
            recommended_text="あ",
        )
        self.assertTrue(apply_multipass_context_ranking(collapse_row).needs_audition)

        # (b) >= 10s single-model span
        long_row = MultiPassRowResult(
            0, "1", 0, 22_400, "ちょっと待って",
            [MultiPassCandidate("わかりました。", ["常规原声·Whisper"], fit="good")],
            recommended_text="わかりました。",
        )
        self.assertTrue(apply_multipass_context_ranking(long_row).needs_audition)

        # (c) Cross-model disagreement on normal row (51.16s JUR-961 case)
        disagree_row = MultiPassRowResult(
            0, "1", 51160, 54800, "そうそうそうそう、遠隔ご褒美。",
            [
                MultiPassCandidate("そして、ここに入ります。", ["轻声增强·Whisper"], fit="possible"),
                MultiPassCandidate("そうそうそうそう、遠隔ご褒美。", ["常规原声·Qwen"], matches_rejected=True, fit="good"),
            ],
            recommended_text="そして、ここに入ります。",
        )
        self.assertTrue(apply_multipass_context_ranking(disagree_row).needs_audition)

        # (d) Wide-pass-only without fit="good"
        wide_row = MultiPassRowResult(
            0, "1", 1000, 3000, "旧文",
            [MultiPassCandidate("隣の台詞が入る。", ["扩窗±1s·Whisper"], fit="possible")],
            recommended_text="隣の台詞が入る。",
        )
        self.assertTrue(apply_multipass_context_ranking(wide_row).needs_audition)

        # 4. Nonverbal relisten writeback with SkipNonverbalTranslation=True marks ignored instead of freezing 啊
        model = SubtitleTableModel(
            ASRData([ASRDataSeg("パパパパ当たってるね", 1000, 3000, "啪啪啪打到了呢", segment_id="s1")]).to_json()
        )
        ws = SubtitleWorkspace(model=model)
        edit = SubtitleEditService(ws)
        with patch.object(cfg, "skip_nonverbal_translation", SimpleNamespace(value=True)):
            applied = edit.apply_retranscribed_rows([{
                "row_index": 0, "segment_id": "s1", "text": "あ", "translated_text": "啊",
                "relisten_choice": {"text": "あ", "explicit": False, "high_risk": False},
            }])
        self.assertEqual(applied, [0])
        self.assertEqual(model._data["1"]["review_status"], "ignored")
        self.assertEqual(model._data["1"]["translated_subtitle"], "")

    def test_export_safety_gate_detects_unresolved_regions_and_overlong_hallucinations(self):
        region = VerificationRegion(
            start_ms=10000, end_ms=32000, original="おやすみなさい。", retry=None,
            verification="あー気持ちいい", engine="qwen", reason="qwen_retry_diverged",
            issue="", shared=(), run_id="r1",
        )
        model = SubtitleTableModel({
            "1": {"start_time": 1000, "end_time": 3000, "original_subtitle": "おはよう。", "translated_subtitle": "早安。", "review_status": "pending"},
            "2": {"start_time": 10000, "end_time": 32000, "original_subtitle": "おやすみなさい。", "translated_subtitle": "晚安。", "review_status": "pending"},
            "3": {"start_time": 40000, "end_time": 65000, "original_subtitle": "おやすみなさい。", "translated_subtitle": "晚安。", "review_status": "frozen"},
            "4": {"start_time": 70000, "end_time": 72000, "original_subtitle": "ご視聴ありがとうございました。", "translated_subtitle": "感谢观看。", "review_status": "pending"},
        })
        ws = SimpleNamespace(
            project_service=SimpleNamespace(verification_regions=lambda: (region,)),
            dismissed_review_ids=set(),
        )
        view = SimpleNamespace(model=model, workspace=ws)
        self.assertEqual(_unresolved_high_risk_rows(view), [1, 2, 3])

    def test_auto_glossary_extraction_and_state_orphan_pruning(self):
        sample_lines = [
            "ユナちゃん、こっち来て！",
            "ゆなちゃん、今日も可愛いね。",
            "ユナのお給仕最高だよ。",
            "オリシャン入れちゃう？",
            "オリシャンありがとうございます！",
            "オリシャン美味しいね。",
            "チェキ撮ろうよ。",
            "チェキお願いします。",
            "チェキできたよ。",
            "お給仕お疲れ様。",
            "お給仕頑張るね。",
            "お客さんありがとう。",  # generic -> filtered
        ]
        terms = extract_recurring_terms(sample_lines)
        by_key = {t.reading_key: t for t in terms}
        self.assertIn("ゆな", by_key)
        self.assertEqual(by_key["ゆな"].category, "person_name")
        self.assertIn("おりしゃん", by_key)
        self.assertIn("ちぇき", by_key)
        self.assertIn("お給仕", by_key)
        self.assertNotIn("おきゃく", by_key)

        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "terms": [
                    {"source": "ユナ / ゆな", "target": "尤娜", "note": "人名"},
                    {"source": "オリシャン", "target": "定制香槟", "note": "店务术语"},
                    {"source": "お給仕", "target": "店务侍奉", "note": "女仆咖啡厅用语"},
                ]
            }, ensure_ascii=False)))]
        )
        entries, block = build_auto_glossary_prompt(
            sample_lines, target_language="简体中文", client=fake_client, use_cache=False
        )
        self.assertEqual(len(entries), 3)
        self.assertIn("ユナ / ゆな -> 尤娜", block)

        # State sync prunes orphaned pending rows on prune_missing=True and preserves auto_glossary_prompt
        state = ProjectTranslationState(project_id="p1", auto_glossary_prompt=block)
        seg_a = ASRDataSeg("行1", 0, 1000, "译1", segment_id="seg-a", timing_origin=TIMING_ORIGIN_REAL_WORD, source_word_ids=["w1"])
        seg_b = ASRDataSeg("行2", 1000, 2000, "译2", segment_id="seg-b")
        state.sync_from_segments([seg_a, seg_b], action="translate")
        self.assertEqual(set(state.segments), {"seg-a", "seg-b"})

        # After merging/deleting seg-b, sync with prune_missing=True removes orphaned pending seg-b
        seg_a_reloaded = ASRDataSeg("行1", 0, 1000, "译1改", segment_id="seg-a")
        state.sync_from_segments([seg_a_reloaded], action="manual_save", prune_missing=True)
        self.assertEqual(set(state.segments), {"seg-a"})
        self.assertEqual(state.segments["seg-a"]["timing_origin"], TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(state.segments["seg-a"]["source_word_ids"], ["w1"])

        restored = ProjectTranslationState.from_dict(state.to_dict())
        self.assertEqual(restored.auto_glossary_prompt, block)

    def test_benchmark_verified_edge_cases(self):
        # 1. whisper_gpu_worker.split_segment_cues never emits zero-duration SRT cues
        from app.core.bk_asr.whisper_gpu_worker import WORKER_VERSION, split_segment_cues

        self.assertEqual(WORKER_VERSION, "ct2-blackwell-worker-v4")
        seg = {
            "start": 10.0,
            "end": 10.0,
            "text": "テスト。",
            "words": [{"word": "テスト。", "start": 10.0, "end": 10.0, "probability": 0.9}],
        }
        cues = split_segment_cues(seg, sentence=True)
        self.assertEqual(len(cues), 1)
        self.assertGreater(cues[0][1], cues[0][0])

        # 2. auto_glossary preserves katakana prolonged-sound `ー` & avoids clipping honorific prefixes
        lines = [
            "プロデューサーさん、ありがとうございます。",
            "プロデューサーさん、すごいですね。",
            "プロデューサーさん、よろしくお願いします。",
            "たくさん食べたよ。",
            "すごくたくさん来たね。",
            "お疲れ様でした。",
            "お疲れ様です。",
            "サンライトブルーに変身！",
            "サンライトブルーの力！",
            "サンライトブルー行きます！",
            "ラブリーパワー全開！",
            "ラブリーパワーで倒す！",
            "ラブリーパワー！",
        ]
        terms = extract_recurring_terms(lines)
        all_forms = {f for t in terms for f in t.forms}
        self.assertIn("サンライトブルー", all_forms)
        self.assertIn("ラブリーパワー", all_forms)
        self.assertNotIn("ロデューサ", all_forms)
        self.assertNotIn("プロデューサ", all_forms)
        self.assertNotIn("たく", all_forms)
        self.assertNotIn("疲れ", all_forms)

        # 3. relisten collapse gate does NOT block collapsing already-corrupted/hallucinated originals
        for bad_orig, cand_txt in (
            ("はーあはーあはーあはーあ", "あ..."),
            ("お疲れ様でした", "あ、"),
            ("40404040", "あ。"),
            ("I don't know what to do", "私は..."),
        ):
            with self.subTest(bad_orig=bad_orig):
                row = MultiPassRowResult(
                    0, "1", 1000, 3000, bad_orig,
                    [MultiPassCandidate(cand_txt, ["常规原声·Whisper", "常规原声·Qwen"], fit="good")],
                    recommended_text=cand_txt,
                )
                ranked = apply_multipass_context_ranking(row)
                self.assertFalse(ranked.needs_audition)

        # 4. asr_verifier catches >=4-char clause loops & digit loops without flagging normal counting
        run_id = "asr-bench-edge"
        sample_cues = [
            ("お尻が無い...お尻が無い...お尻が無い...お尻が無い", 1000, 4000, 0.85),
            ("40404040", 5000, 6200, 0.82),
            ("2728", 7000, 7800, 0.82),
        ]
        words, raw_segs, proj_cues = [], [], []
        for idx, (txt, s_ms, e_ms, prob) in enumerate(sample_cues):
            wid = f"{run_id}:w:{idx:06d}"
            words.append(RawWordEvidence(wid, idx, txt, s_ms, e_ms, prob, TIMING_ORIGIN_REAL_WORD))
            raw_segs.append(RawSegmentEvidence(idx, txt, s_ms, e_ms, (wid,), 0.05, -0.25, 1.1))
            proj_cues.append(SubtitleCueProjection(idx + 1, s_ms, e_ms, txt, f"seg-{idx+1}", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", [wid]))
        track = ASREvidenceTrack(
            asr_run_id=run_id, language="ja", detected_language="ja", timing_origin=TIMING_ORIGIN_REAL_WORD,
            raw_evidence=RawASREvidence(words=tuple(words), raw_segments=tuple(raw_segs)),
            derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
            subtitle_projection=SubtitleProjectionEvidence(cues=proj_cues),
        )
        rep = ASRVerifier(config=ASRVerifierConfig(), secondary_fn=lambda c, w, cfg: {}).run_shadow(track, run_secondary=False)
        flagged = {(ev.primary_text, ev.suspect_type) for ev in rep.evidence}
        self.assertIn(("お尻が無い...お尻が無い...お尻が無い...お尻が無い", "repetition"), flagged)
        self.assertIn(("40404040", "language"), flagged)
        self.assertFalse(any(ev.primary_text == "2728" for ev in rep.evidence))


if __name__ == "__main__":
    unittest.main()
