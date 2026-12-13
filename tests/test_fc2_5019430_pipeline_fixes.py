# -*- coding: utf-8 -*-
"""Regression tests for all P0 and P1 fixes identified from the 4k688.com@FC2-PPV-5019430 full-pipeline audit."""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import isolated_app_data  # noqa: F401
from qt_test_support import application as qt_application  # noqa: F401

from app.application.project_service import ProjectService
from app.application.subtitle_edit_service import SubtitleEditService
from app.common.config import cfg
from app.components.review_dialog_coordinator import ReviewDialogCoordinator
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.asr_diagnostics import detect_alignment_anomalies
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
    build_from_segments,
    project_evidence_path,
)
from app.core.bk_asr.asr_verifier import ASRVerifier, ASRVerifierConfig, ASRVerifierReport
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.hallucination_phrases import has_garbled_unicode, load_phrase_catalog
from app.core.bk_asr.hallucination_settings import HallucinationConfig
from app.core.bk_asr.japanese_segment_refiner import REFINER_VERSION, JapaneseSegmentRefiner
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    apply_multipass_context_ranking,
    extract_glossary_source_terms,
)
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.rate_limit import RateLimitBucket, RateLimitRegistry
from app.core.subtitle_processor.review_assistant import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    build_review_queue,
    gloss_candidates_batch_in_chinese,
)
from app.core.subtitle_processor.translation_alignment import (
    TranslationRow,
    assess_content_risks,
    high_confidence_l3_candidates,
)
from app.core.subtitle_workspace import SubtitleWorkspace


def _words(specs):
    return [{"word": w, "start": st, "end": en, "probability": prob} for w, st, en, prob in specs]


def _write_synthetic_speech_wav(path: Path, total_ms: int, active_spans_ms: list[tuple[int, int]]) -> None:
    sample_rate = 16000
    total_samples = int(total_ms * sample_rate / 1000)
    samples = array("h", [0] * total_samples)
    for start_ms, end_ms in active_spans_ms:
        a = max(0, int(start_ms * sample_rate / 1000))
        b = min(total_samples, int(end_ms * sample_rate / 1000))
        for n in range(a, b):
            t = n / sample_rate
            val = (
                0.45 * math.sin(2.0 * math.pi * 180.0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 360.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 720.0 * t)
            )
            samples[n] = int(max(-30000, min(30000, val * 14000)))
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wf.writeframes(samples.tobytes())


class FC25019430PipelineFixesTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0 #1: Relisten bias, glossary protection, gloss trimming, retranslate skip
    # ------------------------------------------------------------------
    def test_relisten_gloss_prompt_is_neutral_and_requests_simplified_chinese_without_trailing_period(self):
        captured = {}

        class _FakeClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        captured["messages"] = kwargs["messages"]
                        content = json.dumps(
                            {
                                "items": [
                                    {
                                        "id": "row-0",
                                        "glosses": [
                                            {"text": "お父様、こんにちは。", "chinese": "父亲大人你好", "fit": "unlikely", "note": "疑似误改专名"}
                                        ],
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        )
                        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

        config = SubtitleConfig(
            translator_service=TranslatorServiceEnum.OPENAI,
            base_url="https://api.example/v1",
            api_key="sk-test",
            llm_model="test-model",
            target_language="简体中文",
            custom_prompt_text="おとは様 -> 乙羽大人",
            use_cache=False,
        )
        with patch("app.core.subtitle_processor.review_assistant.OpenAI", return_value=_FakeClient()):
            res = gloss_candidates_batch_in_chinese(
                [
                    {
                        "id": "row-0",
                        "current_text": "おとは様こんにちは",
                        "current_translation": "乙羽大人你好",
                        "candidates": ["お父様、こんにちは。"],
                    }
                ],
                subtitle_config=config,
                custom_prompt="おとは様 -> 乙羽大人",
                target_language="简体中文",
            )

        self.assertIn("row-0", res)
        sys_prompt = captured["messages"][0]["content"]
        user_msg = captured["messages"][1]["content"]
        self.assertIn('"current_text"', user_msg)
        self.assertIn('"current_translation"', user_msg)
        self.assertNotIn('"rejected_current"', user_msg)
        self.assertNotIn('"rejected_chinese"', user_msg)
        self.assertIn("专名", sys_prompt)
        self.assertIn("简体中文", sys_prompt)
        self.assertIn("句末不要加中文句号或逗号", sys_prompt)

    def test_relisten_glossary_protection_forces_audition_on_dropped_proper_name(self):
        terms = extract_glossary_source_terms(
            "请遵循词表：\nおとは様 -> 乙羽大人\nおとは / 乙羽 -> 乙羽\n"
        )
        self.assertIn("おとは様", terms)
        self.assertIn("おとは", terms)

        # Dual-model consensus trying to turn おとは様 into homophone お父様 MUST require manual audition
        row = MultiPassRowResult(
            0,
            "1",
            1000,
            3000,
            "おとは様こんにちは",
            [
                MultiPassCandidate(
                    "お父様、こんにちは。",
                    ["常规原声·Whisper", "常规原声·Qwen"],
                    fit="good",
                    chinese_gloss="父亲大人你好",
                )
            ],
            recommended_text="お父様、こんにちは。",
        )
        ranked = apply_multipass_context_ranking(row, protected_terms=terms)
        self.assertTrue(ranked.needs_audition)
        self.assertIn("专名", ranked.status_note)

        # If candidate genuinely fixes a typo while preserving the glossary term, dual-support auto-check still works
        safe_row = MultiPassRowResult(
            0,
            "1",
            1000,
            3000,
            "おとは様こんちは",
            [
                MultiPassCandidate(
                    "おとは様、こんにちは。",
                    ["常规原声·Whisper", "常规原声·Qwen"],
                    fit="good",
                    chinese_gloss="乙羽大人你好",
                )
            ],
            recommended_text="おとは様、こんにちは。",
        )
        ranked_safe = apply_multipass_context_ranking(safe_row, protected_terms=terms)
        self.assertFalse(ranked_safe.needs_audition)

    def test_relisten_writeback_trims_trailing_period_and_skips_unchanged_aligned_retranslate(self):
        model = SubtitleTableModel(
            ASRData(
                [
                    ASRDataSeg("おとは様こんにちは", 1000, 2500, "乙羽大人你好", segment_id="s1"),
                    ASRDataSeg("旧文2", 3000, 4500, "旧译2", segment_id="s2"),
                    ASRDataSeg("旧文3a", 5000, 6000, "旧译3a", segment_id="s3"),
                    ASRDataSeg("旧文3b", 6000, 7000, "旧译3b", segment_id="s4"),
                ]
            ).to_json()
        )
        ws = SubtitleWorkspace(model=model)
        edit = SubtitleEditService(ws)

        # 1. Single writeback trims trailing period when needs_remove_punctuation=True
        with patch.object(cfg, "needs_remove_punctuation", SimpleNamespace(value=True)):
            model.set_row_source_and_translation(1, "見て!", "快看。")
        self.assertEqual(model._data["2"]["translated_subtitle"], "快看")

        # 2. Merged writeback trims trailing period when needs_remove_punctuation=True
        with patch.object(cfg, "needs_remove_punctuation", SimpleNamespace(value=True)):
            edit.apply_retranscribed_rows(
                [{"is_merged": True, "source_rows": (2, 3), "text": "まとめたよ", "translated_text": "合并好了。"}]
            )
        self.assertEqual(model._data["3"]["translated_subtitle"], "合并好了")

        # 3. Coordinator trims reused gloss BEFORE reused_pairs check & skips unchanged-source aligned rows
        model2 = SubtitleTableModel(
            ASRData(
                [
                    ASRDataSeg("おとは様こんにちは", 1000, 2500, "乙羽大人你好", segment_id="s1"),
                    ASRDataSeg("旧文2", 3000, 4500, "旧译2", segment_id="s2"),
                    ASRDataSeg("旧文3", 5000, 6500, "旧译3", segment_id="s3"),
                ]
            ).to_json()
        )
        ws2 = SubtitleWorkspace(model=model2)
        ws2.edit_service._sync_gap_records_if_present = Mock()
        ws2._project_service = SimpleNamespace(
            relisten_audio_signature=lambda *_a, **_kw: "sig",
            relisten_verification_spans=lambda *_a, **_kw: (),
            load_relisten_cache=lambda **_kw: {},
            save_relisten_results=lambda *_a, **_kw: None,
        )
        audition = SimpleNamespace(
            resolve_media=lambda: "demo.mp4",
            stop=lambda: None,
            missing_audio=SimpleNamespace(emit=lambda: None),
        )
        parent = SimpleNamespace(tr=lambda s: s)
        coord = ReviewDialogCoordinator(parent, ws2, audition)

        class _FakeDialog:
            retranslate_after_accept = True

            def __init__(self, *_a, **_kw):
                pass

            def exec_(self):
                return 1

            def selected_replacements(self):
                return [
                    # Row 0: source unchanged, aligned translation already valid -> MUST NOT retranslate
                    {"row_index": 0, "segment_id": "s1", "text": "おとは様こんにちは", "translated_text": ""},
                    # Row 1: source changed + reusable gloss with trailing 。 -> trimmed & reused, MUST NOT retranslate
                    {"row_index": 1, "segment_id": "s2", "text": "新文2", "translated_text": "新译2。"},
                    # Row 2: source changed + no gloss -> MUST retranslate
                    {"row_index": 2, "segment_id": "s3", "text": "新文3", "translated_text": ""},
                ]

            def deleteLater(self):
                pass

        with (
            patch.object(cfg, "needs_remove_punctuation", SimpleNamespace(value=True)),
            patch("app.components.row_retranscribe_dialog.RowRetranscribeDialog", _FakeDialog),
            patch("app.components.review_dialog_coordinator.resolve_project_audio", return_value=None),
            patch("app.components.review_dialog_coordinator.InfoBar.success"),
            patch("app.components.review_dialog_coordinator.InfoBar.info"),
        ):
            outcome = coord.open_row_retranscribe_dialog([0, 1, 2])
        self.assertEqual(model2._data["1"]["translated_subtitle"], "乙羽大人你好")
        self.assertEqual(model2._data["2"]["translated_subtitle"], "新译2")
        self.assertEqual(outcome.reused_translation_rows, [1])
        self.assertEqual(outcome.rows_to_retranslate, [2])

    # ------------------------------------------------------------------
    # P0 #2: Garbled / unassigned Unicode detection & triage protection
    # ------------------------------------------------------------------
    def test_garbled_unicode_detection_verifier_and_review_queue_never_demote(self):
        self.assertTrue(has_garbled_unicode("ギリ゛ギリ゙゛゛゛"))
        self.assertTrue(has_garbled_unicode("ギリ\u3098゛゛リ゛リ゙゜"))
        self.assertFalse(has_garbled_unicode("あ゛っ!"))
        self.assertFalse(has_garbled_unicode("おとは様こんにちは"))

        # filter_hallucinations removes garbled cue with bad word timing when known_only=False
        segs = [ASRDataSeg("ギリ\u3098゛゛リ゛リ゙゜", 1000, 1200)]
        meta = [
            {
                "start": 1.0,
                "end": 1.2,
                "text": "ギリ\u3098゛゛リ゛リ゙゜",
                "no_speech_prob": 0.1,
                "avg_logprob": -0.4,
                "words": [
                    {"word": "ギリ", "start": 1.0, "end": 1.0, "probability": 0.5},
                    {"word": "\u3098", "start": 1.0, "end": 1.0, "probability": 0.5},
                    {"word": "゛゛", "start": 1.0, "end": 1.0, "probability": 0.5},
                    {"word": "リ゛リ゙゜", "start": 1.0, "end": 1.0, "probability": 0.5},
                ],
            }
        ]
        kept, decisions = filter_hallucinations(
            segs,
            meta,
            config=HallucinationConfig(enabled=True, known_only=False),
            language="ja",
            catalog=load_phrase_catalog("ja"),
        )
        self.assertEqual(kept, [])
        self.assertEqual(decisions[0]["reason"], "garbled_unicode_hallucination")

        # Shadow ASRVerifier flags both garbled cues as `language` (NEVER `repetition`)
        run_id = "asr-fc2-garbled"
        samples = [
            ("ギリ゛ギリ゙゛゛゛", 1000, 2600),
            ("ギリ\u3098゛゛リ゛リ゙゜", 3000, 4200),
        ]
        words, raw_segs, cues = [], [], []
        for idx, (txt, s_ms, e_ms) in enumerate(samples):
            wid = f"{run_id}:w:{idx:06d}"
            words.append(RawWordEvidence(wid, idx, txt, s_ms, e_ms, 0.45, TIMING_ORIGIN_REAL_WORD))
            raw_segs.append(RawSegmentEvidence(idx, txt, s_ms, e_ms, (wid,), 0.1, -0.4, 1.2))
            cues.append(
                SubtitleCueProjection(
                    idx + 1, s_ms, e_ms, txt, f"seg-{idx + 1}", TIMING_ORIGIN_REAL_WORD, "exact_word_mapped", [wid]
                )
            )
        track = ASREvidenceTrack(
            asr_run_id=run_id,
            language="ja",
            detected_language="ja",
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            raw_evidence=RawASREvidence(words=tuple(words), raw_segments=tuple(raw_segs)),
            derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
            subtitle_projection=SubtitleProjectionEvidence(cues=cues),
        )
        rep = ASRVerifier(config=ASRVerifierConfig(), secondary_fn=lambda c, w, cfg: {}).run_shadow(
            track, run_secondary=False
        )
        by_text = {ev.primary_text: ev for ev in rep.evidence}
        for txt, _, _ in samples:
            self.assertEqual(by_text[txt].suspect_type, "language")
            self.assertIn("unexpected_non_japanese_script", by_text[txt].reason_codes)

        # Review queue keeps both at PRIORITY_HIGH with or without Shadow report,
        # and NEVER demotes even if an old cached report misclassified as `repetition`.
        model_data = {
            "1": {"start_time": 1000, "end_time": 2600, "segment_id": "seg-1", "original_subtitle": "ギリ゛ギリ゙゛゛゛", "translated_subtitle": "差点"},
            "2": {"start_time": 3000, "end_time": 4200, "segment_id": "seg-2", "original_subtitle": "ギリ\u3098゛゛リ゛リ゙゜", "translated_subtitle": "差点"},
        }
        q_with = build_review_queue(model_data, shadow_report=rep)
        self.assertTrue(all(it.priority == PRIORITY_HIGH for it in q_with))

        q_heur = build_review_queue(model_data, shadow_report=None)
        self.assertEqual(len(q_heur), 2)
        self.assertTrue(all(it.priority == PRIORITY_HIGH for it in q_heur))

        stale_rep = ASRVerifierReport(
            verifier_version="asr-verifier-v1-shadow",
            mode="shadow",
            evidence=[
                ASRVerificationEvidence(
                    evidence_id="ev-old-rep",
                    segment_id="seg-1",
                    start_ms=1000,
                    end_ms=2600,
                    suspect_type="repetition",
                    error_category="recognition_error",
                    primary_text="ギリ゛ギリ゙゛゛゛",
                    reason_codes=["phrase_repetition_loop"],
                )
            ],
            telemetry={},
            summary={},
            elapsed_ms=1.0,
            secondary_decode_count=0,
            secondary_elapsed_ms=0.0,
        )
        q_stale = build_review_queue({"1": model_data["1"]}, shadow_report=stale_rep)
        self.assertEqual(q_stale[0].priority, PRIORITY_HIGH)

    # ------------------------------------------------------------------
    # P0 #3: DTW intra-cue silence re-anchoring, intra_cue_word_gap, fusion
    # ------------------------------------------------------------------
    def test_refiner_reanchors_overlong_dtw_cues_and_preserves_exact_word_mapping(self):
        self.assertEqual(REFINER_VERSION, "ja-refiner-v5")
        refiner = JapaneseSegmentRefiner(max_chars=30)

        # Concrete overlong DTW failure cases from 4k688.com@FC2-PPV-5019430
        cues = [
            ASRDataSeg("あーやばい", 969200, 1013720),
            ASRDataSeg("いっちゃった", 1358240, 1398580),
            ASRDataSeg("- お前、もう立ってきたかも。", 1595170, 1632090),
            ASRDataSeg("あ、中すごい", 4102850, 4133930),
            ASRDataSeg("気持ちいい", 4139100, 4169890),
        ]
        meta = [
            {
                "start": 969.20,
                "end": 1013.72,
                "text": "あーやばい",
                "words": _words([
                    ("あー", 969.20, 970.32, 0.70),
                    ("や", 1007.24, 1013.42, 0.50),
                    ("ばい", 1013.42, 1013.72, 0.85),
                ]),
            },
            {
                "start": 1358.24,
                "end": 1398.58,
                "text": "いっちゃった",
                "words": _words([
                    ("い", 1358.24, 1358.42, 0.80),
                    ("っちゃ", 1358.42, 1360.68, 0.75),
                    ("った", 1398.26, 1398.58, 0.30),
                ]),
            },
            {
                "start": 1595.17,
                "end": 1632.09,
                "text": "- お前、もう立ってきたかも。",
                "words": _words([
                    ("-", 1595.19, 1595.51, 0.40),
                    ("お", 1595.51, 1596.81, 0.50),
                    ("前、", 1630.07, 1630.35, 0.90),
                    ("もう", 1630.35, 1630.65, 0.92),
                    ("立って", 1630.65, 1631.05, 0.91),
                    ("きた", 1631.05, 1631.30, 0.90),
                    ("かも。", 1631.30, 1631.55, 0.93),
                ]),
            },
            {
                "start": 4102.85,
                "end": 4133.93,
                "text": "あ、中すごい",
                "words": _words([
                    ("あ、", 4102.85, 4103.69, 0.60),
                    ("中", 4120.59, 4125.11, 0.40),
                    ("すごい", 4132.93, 4133.93, 0.88),
                ]),
            },
            {
                "start": 4139.10,
                "end": 4169.89,
                "text": "気持ちいい",
                "words": _words([
                    ("気", 4139.10, 4140.08, 0.50),
                    ("持", 4148.96, 4153.26, 0.45),
                    ("ち", 4169.53, 4169.65, 0.90),
                    ("いい", 4169.65, 4169.89, 0.92),
                ]),
            },
        ]

        refined, events = refiner.refine(cues, meta)
        self.assertEqual([c.text for c in refined], [c.text for c in cues])
        self.assertEqual(len(events), 5)
        self.assertTrue(all(ev["action"] == "reanchor_overlong" for ev in events))
        for cue in refined:
            self.assertLess(cue.end_time - cue.start_time, 5000, f"Cue still overlong: {cue}")

        # Build ASREvidenceTrack from re-anchored cues: mapping MUST remain exact_word_mapped
        # and already-repaired cues MUST NOT emit intra_cue_word_gap or projection_boundary_drift.
        track = build_from_faster_whisper(
            metadata_segments=meta,
            kept_segments=refined,
            refinement_events=events,
            language="ja",
        )
        self.assertTrue(all(c.alignment_status == "exact_word_mapped" for c in track.subtitle_projection.cues))
        diag = detect_alignment_anomalies(track)
        self.assertNotIn("intra_cue_word_gap", diag["by_reason_code"])
        self.assertNotIn("projection_boundary_drift", diag["by_reason_code"])

    def test_diagnostics_flags_unrepaired_intra_cue_word_gap_and_review_fuses_weak_with_overlong(self):
        meta = [
            {
                "start": 1358.24,
                "end": 1398.58,
                "text": "いっちゃった",
                "words": _words([
                    ("い", 1358.24, 1358.42, 0.80),
                    ("っちゃ", 1358.42, 1360.68, 0.75),
                    ("った", 1398.26, 1398.58, 0.30),
                ]),
            }
        ]
        raw_cues = [ASRDataSeg("いっちゃった", 1358240, 1398580, segment_id="s-over")]
        track = build_from_faster_whisper(metadata_segments=meta, kept_segments=raw_cues, language="ja")
        diag = detect_alignment_anomalies(track)
        self.assertEqual(diag["by_reason_code"].get("intra_cue_word_gap"), 1)

        # In review_assistant, weak_speech (acoustic) + 40.34s row (timing heur-sparse) MUST fuse to HIGH!
        model_data = {
            "1": {
                "start_time": 1358240,
                "end_time": 1398580,
                "segment_id": "s1",
                "original_subtitle": "いっちゃった",
                "translated_subtitle": "高潮了",
            },
            "2": {
                "start_time": 1500000,
                "end_time": 1521990,
                "segment_id": "s2",
                "original_subtitle": "我慢できなくなったんで",
                "translated_subtitle": "因为已经忍不住了",
            },
        }
        rep = ASRVerifierReport(
            verifier_version="asr-verifier-v1-shadow",
            mode="shadow",
            evidence=[
                ASRVerificationEvidence(
                    evidence_id="ev-weak-s1",
                    segment_id="s1",
                    start_ms=1358240,
                    end_ms=1398580,
                    suspect_type="weak_speech",
                    error_category="recognition_error",
                    primary_text="いっちゃった",
                    reason_codes=["low_mean_word_probability"],
                )
            ],
            telemetry={},
            summary={},
            elapsed_ms=1.0,
            secondary_decode_count=0,
            secondary_elapsed_ms=0.0,
        )
        queue = build_review_queue(model_data, shadow_report=rep)
        by_row = {it.row_index: it for it in queue}
        self.assertEqual(by_row[0].priority, PRIORITY_HIGH)
        self.assertTrue(any("多维确认" in b for b in by_row[0].meta_badges))
        # Row 2 (21.99s >= 20s, 10 chars, no verifier item) escalated to PRIORITY_HIGH by extreme overlong rule
        self.assertEqual(by_row[1].priority, PRIORITY_HIGH)

    # ------------------------------------------------------------------
    # P0 #4: ja-refiner-v5 false merges & destructive splits
    # ------------------------------------------------------------------
    def test_refiner_v5_prevents_fc2_5019430_false_merges(self):
        refiner = JapaneseSegmentRefiner(max_chars=30)
        pairs = [
            ("はい、四十八ておじさーん", "はいはい、四十8ておじさん"),
            ("男の人はその状態がない", "はじめ木錠で入れる"),
            ("ひもパンだ", "してみた、ひもパン好き"),
            ("やばい", "はい行く"),
            ("あー", "はぁ、はぁ、はあ、んんん"),
            ("じゃあ合成に", "はぁー"),
            ("あーすごい奥まで", "あー"),
            ("えいっ", "あー"),
            ("やばいなぁ", "僕も"),
        ]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                cues = [ASRDataSeg(left, 1000, 2200), ASRDataSeg(right, 2240, 2600)]
                meta = [{"words": _words([(left, 1.0, 2.2, 0.9), (right, 2.24, 2.6, 0.9)])}]
                out, _ = refiner.refine(cues, meta)
                self.assertEqual([c.text for c in out], [left, right])

    def test_refiner_v5_prevents_fc2_5019430_destructive_splits(self):
        refiner = JapaneseSegmentRefiner(max_chars=30)

        # 1. Katakana sokuon / mid-word split: must NEVER split `エッ | チ`
        text_ecchi = "白いドロドロのエッチだけど、ちょっと色がわかる感じのスライムで。"
        cues_ecchi = [
            ASRDataSeg("白いドロドロのエッチだけど、ちょっと色がわかる感じのスライム", 1000, 6000),
            ASRDataSeg("で。", 6020, 6300),
        ]
        meta_ecchi = [
            {
                "words": _words([
                    ("白いドロドロの", 1.0, 2.0, 0.9),
                    ("エッ", 2.0, 2.3, 0.9),
                    ("チ", 2.3, 4.2, 0.9),  # stretched single katakana char!
                    ("だけど、", 4.2, 4.6, 0.9),
                    ("ちょっと色がわかる感じの", 4.6, 5.4, 0.9),
                    ("スライム", 5.4, 6.0, 0.9),
                    ("で。", 6.02, 6.3, 0.9),
                ])
            }
        ]
        out_ecchi, _ = refiner.refine(cues_ecchi, meta_ecchi)
        self.assertEqual("".join(c.text for c in out_ecchi), text_ecchi)
        for seg in out_ecchi:
            self.assertFalse(seg.text.endswith("エッ"), f"Split inside エッチ: {out_ecchi}")
            self.assertFalse(seg.text.startswith("チ"), f"Split inside エッチ: {out_ecchi}")

        # 2. Determiner `この`, honorific suffix `さま`, bare degree adverb `めっちゃ` must NOT be split
        no_split_cases = [
            (
                "すごいこのおっぱい",
                [("すごい", 1.0, 1.5, 0.9), ("この", 1.5, 1.8, 0.9), ("おっ", 1.8, 10.6, 0.9), ("ぱい", 10.6, 11.0, 0.9)],
            ),
            (
                "ごちそうさまでした",
                [("ごちそう", 1.0, 1.8, 0.9), ("さま", 1.8, 10.5, 0.9), ("でした", 10.5, 11.0, 0.9)],
            ),
            (
                "めっちゃびっくりしたな",
                [("めっちゃ", 1.0, 1.6, 0.9), ("び", 1.6, 10.8, 0.9), ("っくりしたな", 10.8, 11.6, 0.9)],
            ),
        ]
        for text, wspecs in no_split_cases:
            with self.subTest(text=text):
                cues = [ASRDataSeg(text, int(wspecs[0][1] * 1000), int(wspecs[-1][2] * 1000))]
                out, _ = refiner.refine(cues, [{"words": _words(wspecs)}])
                self.assertEqual([c.text for c in out], [text])

    # ------------------------------------------------------------------
    # P1 #5: Katakana prolonged mark `ー` detection & L3 review activation
    # ------------------------------------------------------------------
    def test_katakana_prolonged_mark_triggers_kana_leak_and_l3_candidate(self):
        risks = assess_content_risks(["来たよ。"], {0: TranslationRow("来たよ。", "来啦ー")}, "简体中文")
        self.assertIn(0, risks)
        self.assertTrue(any(f.code == "kana_in_chinese_translation" for f in risks[0]))
        self.assertEqual(high_confidence_l3_candidates(risks), [0])

        # Approved glossary containing ー must still be exempted
        exempt = assess_content_risks(
            ["ケーキを食べる。"],
            {0: TranslationRow("ケーキを食べる。", "吃ケー啦")},
            "简体中文",
            verified_glossary=[("ケーキ", "ケー")],
        )
        self.assertNotIn(0, exempt)

    def test_pipeline_runner_enables_l3_review_for_llm_translation(self):
        captured_kwargs = {}

        class _OkTranslator:
            skipped_rows = ()

            def translate_subtitle(self, data):
                for seg in data.segments:
                    seg.translated_text = "你好"
                return data

        def _fake_create_translator(**kwargs):
            captured_kwargs.update(kwargs)
            return _OkTranslator()

        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "clip.srt"
            ASRData([ASRDataSeg("こんにちは。", 0, 1500)]).to_srt(save_path=str(srt))
            cfg_sub = SubtitleConfig(
                translator_service=TranslatorServiceEnum.OPENAI,
                base_url="https://api.example/v1",
                api_key="sk-test",
                llm_model="test-model",
                target_language="简体中文",
                need_translate=True,
                need_split=False,
                need_optimize=False,
                need_remove_punctuation=False,
                use_cache=False,
            )
            task = SubtitleTask(
                subtitle_path=str(srt),
                output_path=str(Path(tmp) / "out.srt"),
                subtitle_config=cfg_sub,
                need_next_task=False,
            )
            deps = PipelineDeps(
                translator_factory=SimpleNamespace(create_translator=_fake_create_translator),
            )
            runner = SubtitlePipelineRunner(deps=deps)
            runner.run(task)

        self.assertTrue(captured_kwargs.get("enable_l3_review"))

    # ------------------------------------------------------------------
    # P1 #6: Rate limiter isolated 503 preserves consecutive_successes
    # ------------------------------------------------------------------
    def test_isolated_503_without_retry_after_preserves_consecutive_successes_for_aimd_recovery(self):
        RateLimitRegistry.reset()
        self.addCleanup(RateLimitRegistry.reset)
        clock = SimpleNamespace(now=100.0)
        bucket = RateLimitBucket("fc2-503-aimd", max_concurrency=4, recovery_threshold=12)

        with patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock.now):
            # 429 drops limit 4 -> 2 with 180s recovery wait (110 + 180 = 290)
            self.assertEqual(bucket.on_rate_limit(10.0, status_code=429, has_retry_after=True), 2)
            clock.now = 300.0
            for _ in range(11):
                bucket.on_success()
            self.assertEqual(bucket.consecutive_successes, 11)
            self.assertEqual(bucket.effective_limit, 2)

            # Isolated 1st 503 without Retry-After MUST NOT reset consecutive_successes!
            shared, lim = bucket.on_transient_503(2.0, has_retry_after=False)
            self.assertFalse(shared)
            self.assertEqual(lim, 2)
            self.assertEqual(bucket.consecutive_successes, 11)

            # Next success reaches threshold 12 and recovers limit 2 -> 3 immediately
            bucket.on_success()
            self.assertEqual(bucket.effective_limit, 3)

            # Explicit Retry-After or 2nd consecutive 503 STILL resets consecutive_successes
            bucket.on_success()
            self.assertGreater(bucket.consecutive_successes, 0)
            shared_ra, _ = bucket.on_transient_503(5.0, has_retry_after=True)
            self.assertTrue(shared_ra)
            self.assertEqual(bucket.consecutive_successes, 0)

    # ------------------------------------------------------------------
    # P1 #7: Shadow Verifier BS-RoFormer vocal WAV & optimize_timing drift exemption
    # ------------------------------------------------------------------
    def test_shadow_verifier_vocal_only_mode_and_project_service_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocal_wav = root / "dialogue_16k.wav"
            _write_synthetic_speech_wav(vocal_wav, total_ms=6000, active_spans_ms=[(0, 1200), (2000, 3600)])

            segs = [ASRDataSeg("おはよう。", 0, 1200, segment_id="s1")]
            track = build_from_segments(
                segments=segs,
                raw_words_input=[{"text": "おはよう。", "start_ms": 0, "end_ms": 1200}],
                timing_origin=TIMING_ORIGIN_REAL_WORD,
                audio_sha256="b" * 64,
                audio_crc32="12345678",
                config_hash="cfg",
                cache_key="k",
                asr_engine="FasterWhisperASR",
                model_name="large-v3",
                language="ja",
            )
            vad_spans = [{"start_ms": 0, "end_ms": 1200}, {"start_ms": 2000, "end_ms": 3600}]
            report = ASRVerifier(config=ASRVerifierConfig()).run_shadow(
                track,
                vocal_wav_path=vocal_wav,
                vad_speech_spans=vad_spans,
                run_secondary=False,
            )
            self.assertTrue(report.telemetry.get("used_vocal_corroboration"))
            gaps = [ev for ev in report.evidence if ev.error_category == "missing_speech"]
            self.assertEqual(len(gaps), 1)
            self.assertEqual(gaps[0].audio_source, "vocal_only")
            self.assertNotIn("orig_flat_energy_bgm_like", gaps[0].reason_codes)
            self.assertNotIn("orig_voiced_ratio_low", gaps[0].reason_codes)

            # Verify ProjectService.compute_shadow_verifier wires bs_roformer dialogue to vocal_wav_path
            srt = root / "clip.raw.srt"
            media = root / "clip.mp4"
            media.write_bytes(b"mp4")
            ASRData(segs).to_srt(save_path=str(srt))
            ev_path, *_ = project_evidence_path(str(srt), str(media))
            track.save(ev_path)

            fake_source = SimpleNamespace(
                audio_track="bs_roformer",
                path=vocal_wav,
                signature=lambda: "bs-sig",
            )
            with (
                patch("app.application.project_service.resolve_project_audio", return_value=fake_source),
                patch.object(ASRVerifier, "run_shadow", return_value=report) as mock_run,
            ):
                ProjectService.compute_shadow_verifier(str(srt), str(media), [])
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args.kwargs.get("vocal_wav_path"), vocal_wav)
            self.assertIsNone(mock_run.call_args.kwargs.get("wav_path"))

    def test_projection_boundary_drift_exempts_optimize_timing_shifts_but_catches_real_drift(self):
        meta = [
            {
                "start": 1.0,
                "end": 2.0,
                "text": "こんにちは。",
                "words": _words([("こんにちは。", 1.0, 2.0, 0.95)]),
            },
            {
                "start": 2.94,
                "end": 4.0,
                "text": "お元気ですか。",
                "words": _words([("お元気ですか。", 2.94, 4.0, 0.95)]),
            },
        ]
        segs = [
            ASRDataSeg("こんにちは。", 1000, 2000),
            ASRDataSeg("お元気ですか。", 2940, 4000),
        ]
        track = build_from_faster_whisper(metadata_segments=meta, kept_segments=segs, language="ja")
        asr_data = ASRData(segs, evidence_track=track)
        # Gap = 940ms < 1000ms -> optimize_timing moves boundary by +705ms / -235ms
        asr_data.optimize_timing(threshold_ms=1000)
        self.assertEqual(track.subtitle_projection.timing_adjusted_by, "optimize_timing")

        diag = detect_alignment_anomalies(track)
        self.assertNotIn("projection_boundary_drift", diag["by_reason_code"])

        # Genuine drift beyond optimize_timing bounds (+1100ms) MUST still be caught
        track.subtitle_projection.cues[1].end_ms = 5100
        diag2 = detect_alignment_anomalies(track)
        self.assertEqual(diag2["by_reason_code"].get("projection_boundary_drift"), 1)


if __name__ == "__main__":
    unittest.main()
