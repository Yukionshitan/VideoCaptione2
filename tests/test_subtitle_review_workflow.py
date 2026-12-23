# -*- coding: utf-8 -*-
"""Regression & feature tests for the 5-step workflow split:
1 创建任务 -> 2 语音转录 -> 3 字幕翻译 -> 4 字幕核查 -> 5 视频合成
and non-Japanese-friendly review triage + read-only Chinese context comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from qfluentwidgets import PrimaryPushButton, Theme, TransparentPushButton, setTheme
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.components.page_style import DesignTokens
from app.components.row_retranscribe_dialog import RowRetranscribeDialog
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.asr_verifier import ASRVerifierReport
from app.core.bk_asr.gap_verifier import (
    GapReviewCue,
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LOW_CONFIDENCE,
)
from app.core.bk_asr.qwen_runner import QWEN_MODEL_FOLDER
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    RowRetranscribeResult,
    _rank_multipass_candidates,
    multipass_retranscribe_rows,
)
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.review_assistant import (
    CandidateComparisonResult,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    build_review_queue,
    compare_candidates_in_chinese,
    effective_char_count,
    gloss_candidates_batch_in_chinese,
    humanize_verifier_evidence,
)
from app.core.subtitle_processor.subtitle_cleaner import classify_for_translation
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.thread.review_threads import MultiPassRetranscribeThread
from app.view.home_interface import HomeInterface
from app.view.subtitle_interface import RetranslateRowsThread, SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface


class _IsolatedCase(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        self._original_cfg = [
            (item, item.value)
            for item in items
            if hasattr(item, "serialize") and hasattr(item, "value")
        ]
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self._widgets = []

    def tearDown(self):
        for w in reversed(self._widgets):
            if not sip.isdeleted(w):
                w.close()
        self.app.processEvents()
        for item, val in self._original_cfg:
            if item.value != val:
                cfg.set(item, val, save=False)
        self._save_patch.stop()


class ReviewAssistantUnitTests(unittest.TestCase):
    def test_humanizer_folds_low_risk_and_surfaces_high_priority_in_plain_chinese(self):
        # 1. Same text written using different kana scripts is folded.
        kana_only = ASRVerificationEvidence(
            evidence_id="ev-kana",
            start_ms=1000,
            end_ms=2500,
            suspect_type="disagreement",
            error_category="recognition_error",
            primary_text="ありがとう",
            secondary_text="アリガトウ",
            decision="shadow_candidate_recognition_error",
            reason_codes=["disagreement"],
            mode="shadow",
        )
        prio, title, advice = humanize_verifier_evidence(kana_only, translated_text="谢谢")
        self.assertEqual(prio, PRIORITY_LOW)
        self.assertIn("文本一致", title)
        self.assertIn("无需修改", advice)

        # 2. Real semantic disagreement -> high priority
        divergent = ASRVerificationEvidence(
            evidence_id="ev-div",
            start_ms=3000,
            end_ms=5000,
            suspect_type="disagreement",
            error_category="recognition_error",
            primary_text="黒田さん、これ呼んで",
            secondary_text="黒田さん、これ読んで",
            decision="shadow_candidate_recognition_error",
            reason_codes=["disagreement"],
            mode="shadow",
        )
        # Note: 呼んで / 読んで share the same hiragana reading よんで; use clearly different reading:
        divergent_real = ASRVerificationEvidence(
            evidence_id="ev-div2",
            start_ms=3000,
            end_ms=5000,
            suspect_type="disagreement",
            error_category="recognition_error",
            primary_text="破滅の刃",
            secondary_text="雨の部屋",
            decision="shadow_candidate_recognition_error",
            reason_codes=["disagreement"],
            mode="shadow",
        )
        prio2, title2, advice2 = humanize_verifier_evidence(divergent_real)
        self.assertEqual(prio2, PRIORITY_HIGH)
        self.assertIn("分歧", title2)
        self.assertIn("中文", advice2)

        # 3. Normal-length alignment anomaly -> low risk; overlong >=7s -> medium risk
        short_align = ASRVerificationEvidence(
            evidence_id="ev-a1",
            start_ms=1000,
            end_ms=3500,
            suspect_type="alignment_anomaly",
            error_category="alignment_anomaly",
            primary_text="テスト",
            decision="shadow_logged",
            reason_codes=["stretched_short_word"],
            mode="shadow",
        )
        long_align = ASRVerificationEvidence(
            evidence_id="ev-a2",
            start_ms=10000,
            end_ms=19500,
            suspect_type="alignment_anomaly",
            error_category="alignment_anomaly",
            primary_text="長い字幕",
            decision="shadow_logged",
            reason_codes=["overlong_word_duration"],
            mode="shadow",
        )
        self.assertEqual(humanize_verifier_evidence(short_align)[0], PRIORITY_LOW)
        p_long, t_long, _ = humanize_verifier_evidence(long_align)
        self.assertEqual(p_long, PRIORITY_MEDIUM)
        self.assertIn("9.5秒", t_long)

    def test_compare_candidates_in_chinese_uses_llm_and_falls_back_cleanly(self):
        fake_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "meaning_a": "请看《雨之刃》",
                                "meaning_b": "请看《破灭之刃》",
                                "difference_summary": "A 把漫画名听成了同音词“雨之刃”，B 是正确的《破灭之刃》。",
                                "recommendation": "B",
                                "reason": "前一句刚提到两人正在聊漫画《破灭之刃》，B 更符合上下文。",
                                "confidence": "high",
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ]
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = fake_response

        res = compare_candidates_in_chinese(
            label_a="当前原文",
            text_a="雨の刃を見て",
            label_b="Qwen 复听",
            text_b="破滅の刃を見て",
            before_context=[("この漫画知ってる？", "你知道这部漫画吗？")],
            after_context=[("面白いよね", "很好看对吧")],
            client=fake_client,
        )
        self.assertTrue(res.used_llm)
        self.assertEqual(res.recommendation, "B")
        self.assertEqual(res.confidence, "high")
        rendered = res.format_display("当前原文", "Qwen 复听")
        self.assertIn("破灭之刃", rendered)
        self.assertIn("倾向「Qwen 复听」", rendered)

        # Fallback without LLM config still gives deterministic local kana guidance
        fallback = compare_candidates_in_chinese(
            label_a="Whisper",
            text_a="ありがとう",
            label_b="Qwen",
            text_b="アリガトウ",
            subtitle_config=None,
        )
        self.assertFalse(fallback.used_llm)
        self.assertEqual(fallback.recommendation, "same")

    def test_similar_pronunciation_does_not_hide_a_negation(self):
        affirmative = "あしたのあさ、せんせいがくるまでこのへやにはいれます"
        negative = "あしたのあさ、せんせいがくるまでこのへやにはいれません"
        evidence = ASRVerificationEvidence(
            evidence_id="negation", start_ms=1000, end_ms=4500,
            error_category="recognition_error", suspect_type="disagreement",
            primary_text=affirmative, secondary_text=negative,
        )
        self.assertEqual(humanize_verifier_evidence(evidence)[0], PRIORITY_HIGH)
        fallback = compare_candidates_in_chinese(label_a="A", text_a=affirmative, label_b="B", text_b=negative)
        self.assertEqual(fallback.recommendation, "uncertain")
        queue = build_review_queue({"1": {
            "start_time": 1000, "end_time": 4500, "original_subtitle": affirmative,
            "corrected_text": negative, "translated_subtitle": "明早可以进房间",
        }})
        self.assertEqual(queue[0].priority, PRIORITY_MEDIUM)

    def test_shadow_row_binding_requires_an_id_or_unique_text_and_span(self):
        row = {"start_time": 1000, "end_time": 2000, "original_subtitle": "本文", "segment_id": "current"}
        evidence = ASRVerificationEvidence(
            evidence_id="link", start_ms=1999, end_ms=3200, segment_id="removed",
            error_category="recognition_error", suspect_type="repetition", primary_text="旧字幕",
        )
        report = SimpleNamespace(evidence=[evidence])

        self.assertEqual(build_review_queue({"1": row}, shadow_report=report)[0].row_index, -1)
        evidence.start_ms, evidence.end_ms, evidence.primary_text = 1000, 2000, "本文"
        self.assertEqual(build_review_queue({"1": row}, shadow_report=report)[0].row_index, -1)
        evidence.segment_id = "current"
        self.assertEqual(build_review_queue({"1": row}, shadow_report=report)[0].row_index, 0)
        corrected = dict(row, original_subtitle="聞き直した台詞")
        self.assertEqual(build_review_queue({"1": corrected}, shadow_report=report), [])
        self.assertEqual(evidence.primary_text, "本文")
        evidence.segment_id = None
        self.assertEqual(build_review_queue({"1": row}, shadow_report=report)[0].row_index, 0)
        duplicate = dict(row, segment_id="duplicate")
        self.assertEqual(build_review_queue({"1": row, "2": duplicate}, shadow_report=report)[0].row_index, -1)
        evidence.segment_id = "current"
        evidence.error_category = "missing_speech"
        self.assertEqual(build_review_queue({"1": row}, shadow_report=report)[0].row_index, -1)

    def test_build_review_queue_unifies_translation_gaps_and_shadow_with_dedup(self):
        model_data = {
            "1": {
                "start_time": 1000,
                "end_time": 2500,
                "original_subtitle": "前回持ってたの？",
                "corrected_text": "全巻持ってるの？",
                "translated_subtitle": "失礼了",
                "translation_note": "译文疑似串句",
                "segment_id": "seg-1",
            },
            "2": {
                "start_time": 10000,
                "end_time": 12000,
                "original_subtitle": "あああああああああ",
                "translated_subtitle": "啊啊啊啊啊啊啊啊啊",
                "segment_id": "seg-2",
            },
        }
        gap_cues = [
            GapReviewCue(4000, 6000, "ちょっと待って", "ちょっと待って", reason="两模型读音相符", suggested="ちょっと待って", tier=TIER_AGREED, gap_id="gap-1"),
            GapReviewCue(7000, 7800, "ノイズ", "", reason="疑似静音幻觉（可展开复核）", suggested="", tier=TIER_LOW_CONFIDENCE, gap_id="gap-2"),
        ]
        report = ASRVerifierReport(
            verifier_version="asr-verifier-v1-shadow",
            mode="shadow",
            evidence=[
                # Overlaps gap-1 -> must be deduplicated out of unified queue
                ASRVerificationEvidence(
                    evidence_id="ev-dup-gap",
                    start_ms=4100,
                    end_ms=5900,
                    suspect_type="gap",
                    error_category="missing_speech",
                    secondary_text="ちょっと待って",
                    decision="shadow_candidate_missing",
                    mode="shadow",
                ),
                # Distinct repetition hallucination -> kept as high priority
                ASRVerificationEvidence(
                    evidence_id="ev-rep",
                    segment_id="seg-2",
                    start_ms=10000,
                    end_ms=12000,
                    suspect_type="repetition",
                    error_category="recognition_error",
                    primary_text="あああああああああ",
                    decision="shadow_candidate_recognition_error",
                    reason_codes=["single_kana_loop"],
                    mode="shadow",
                ),
            ],
            telemetry={},
            summary={},
            elapsed_ms=1.0,
            secondary_decode_count=0,
            secondary_elapsed_ms=0.0,
        )
        queue = build_review_queue(model_data, shadow_report=report, gap_scan_rows=gap_cues)
        ids = [it.item_id for it in queue]
        self.assertNotIn("verifier:ev-dup-gap", ids)
        self.assertIn("tr-note:seg-1", ids)
        self.assertIn("gap:gap-1", ids)
        self.assertIn("verifier:ev-rep", ids)
        # Low-confidence gap sorts after high-priority items
        high_items = [it for it in queue if it.priority == PRIORITY_HIGH]
        low_items = [it for it in queue if it.priority == PRIORITY_LOW]
        self.assertEqual(len(high_items), 3)
        self.assertEqual(len(low_items), 1)
        self.assertEqual(low_items[0].item_id, "gap:gap-2")

    def test_zero_cost_mismatch_and_hallucination_heuristics_in_review_queue(self):
        model_data = {
            # Short duration (0.9s) with >=18 effective chars -> dense mismatch
            "1": {
                "start_time": 1000,
                "end_time": 1900,
                "original_subtitle": "これは非常に長すぎる謎の幻覚テキストですよ本当に",
                "translated_subtitle": "这是一段极长的奇怪幻觉文本",
                "segment_id": "seg-dense",
            },
            # Long duration (7.2s) with <=3 effective chars -> sparse mismatch
            "2": {
                "start_time": 3000,
                "end_time": 10200,
                "original_subtitle": "うん。",
                "translated_subtitle": "嗯。",
                "segment_id": "seg-sparse",
            },
            # Residual Whisper outro -> hallucination
            "3": {
                "start_time": 12000,
                "end_time": 14000,
                "original_subtitle": "ご視聴ありがとうございました",
                "translated_subtitle": "感谢观看",
                "segment_id": "seg-outro",
            },
            # Ignored row should NOT trigger heuristic alert
            "4": {
                "start_time": 15000,
                "end_time": 23000,
                "original_subtitle": "あっ",
                "translated_subtitle": "",
                "review_status": "ignored",
                "segment_id": "seg-ign",
            },
            # Normal row should NOT trigger heuristic alert
            "5": {
                "start_time": 25000,
                "end_time": 27500,
                "original_subtitle": "おはよう、元気？",
                "translated_subtitle": "早安，还好吗？",
                "segment_id": "seg-ok",
            },
        }
        queue = build_review_queue(model_data)
        ids = {it.item_id: it for it in queue}
        self.assertIn("heur-dense:seg-dense", ids)
        self.assertIn("heur-sparse:seg-sparse", ids)
        self.assertIn("heur-halluc:seg-outro", ids)
        self.assertNotIn("heur-sparse:seg-ign", ids)
        self.assertEqual(len(ids), 3)
        self.assertTrue(all(it.priority == PRIORITY_HIGH for it in ids.values()))
        self.assertEqual(effective_char_count("うん。"), 2)

    def test_multipass_rank_demotes_rejected_and_batches_models_once(self):
        cands, best, note = _rank_multipass_candidates(
            [
                ("Whisper(常规原声)", "雨の刃"),
                ("Qwen(常规原声)", "雨の刃"),
                ("Whisper(轻声增强)", "破滅の刃"),
                ("Qwen(扩窗重听)", "破滅の刃"),
            ],
            current_text="雨の刃",
        )
        self.assertEqual(best, "破滅の刃")
        self.assertEqual(len(cands), 2)
        self.assertFalse(cands[0].matches_rejected)
        self.assertEqual(cands[0].text, "破滅の刃")
        self.assertEqual(len(cands[0].sources), 2)
        self.assertTrue(cands[1].matches_rejected)
        self.assertIn("新候选", note)

        # Single Whisper load + single Qwen load across multiple rows & 3 passes
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "clip.mp4"
            media.write_bytes(b"video")
            fake_engine = SimpleNamespace(repair_model="medium", model_dir=tmp)

            def fake_whisper(_eng, clips, _prog=None):
                for c in clips:
                    c["whisper"] = "破滅の刃" if "-std." not in c["path"] else "雨の刃"

            def fake_qwen(_eng, clips, _folder, _prog=None):
                return {c["index"]: {"text": "破滅の刃"} for c in clips}

            with (
                patch("app.core.bk_asr.row_retranscriber._build_whisper_engine", return_value=fake_engine),
                patch("app.core.bk_asr.row_retranscriber._extract_row_clip", return_value={"rms_db": -22.0}),
                patch("app.core.bk_asr.row_retranscriber._whisper_clips", side_effect=fake_whisper) as w_mock,
                patch("app.core.bk_asr.row_retranscriber._qwen_clips", side_effect=fake_qwen) as q_mock,
                patch.object(Path, "is_file", return_value=True),
            ):
                results = multipass_retranscribe_rows(
                    str(media),
                    [(0, "1", 1000, 2500, "雨の刃"), (2, "3", 5000, 6500, "旧文")],
                    include_merged=False,
                    include_wide=True, qwen_only=False,
                )
            self.assertEqual(w_mock.call_count, 1)
            self.assertEqual(q_mock.call_count, 1)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0].recommended_text, "破滅の刃")
            self.assertTrue(any(c.matches_rejected for c in results[0].candidates))

    def test_gloss_candidates_batch_in_chinese_parses_and_falls_back(self):
        fake_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "items": [
                                    {
                                        "id": "0",
                                        "glosses": [
                                            {
                                                "text": "破滅の刃",
                                                "chinese": "破灭之刃",
                                                "fit": "good",
                                                "note": "契合前文漫画名",
                                            },
                                            {
                                                "text": "雨の刃",
                                                "chinese": "雨之刃",
                                                "fit": "unlikely",
                                                "note": "疑似同音错听",
                                            },
                                        ],
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ]
        )
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = fake_response
        glosses = gloss_candidates_batch_in_chinese(
            [
                {
                    "id": "0",
                    "before": [("この漫画知ってる？", "你知道这部漫画吗？")],
                    "after": [],
                    "current_text": "雨の刃",
                    "current_translation": "雨之刃",
                    "candidates": ["破滅の刃", "雨の刃"],
                }
            ],
            client=fake_client,
        )
        self.assertEqual(glosses["0"]["破滅の刃"]["chinese"], "破灭之刃")
        self.assertEqual(glosses["0"]["破滅の刃"]["fit"], "good")
        # Graceful offline fallback with no config/client
        self.assertEqual(gloss_candidates_batch_in_chinese([{"id": "0", "candidates": ["テスト"]}]), {})
        config = SubtitleConfig(base_url="http://localhost:8000/v1", api_key="test-key", llm_model="test")
        with patch("app.core.subtitle_processor.review_assistant.OpenAI", side_effect=ValueError("bad endpoint")):
            self.assertEqual(gloss_candidates_batch_in_chinese(
                [{"id": "0", "candidates": ["テスト"]}], subtitle_config=config,
            ), {})

    def test_multipass_discards_adjacent_speech_and_distinguishes_failed_decodes(self):
        from app.core.bk_asr import gap_verifier, row_retranscriber

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media = root / "source.wav"
            media.write_bytes(b"audio")
            qwen_dir = root / QWEN_MODEL_FOLDER
            qwen_dir.mkdir()
            (qwen_dir / "decoder.int8.onnx").touch()
            current, next_line = "ここで待ちます。", "次の台詞です。"
            rows = [(0, "1", 2000, 3000, current)]
            engine = SimpleNamespace(
                repair_model="medium", model_dir=tmp, program_info=SimpleNamespace(help_text=""),
                _build_command=lambda path, **_: ["whisper", path],
                _make_segments=lambda text: ASRData.from_srt(text).segments,
            )

            def write_asr_output(cmd, **_):
                clip = Path(cmd[1])
                if clip.stem.endswith("-wide"):
                    srt = (
                        f"1\n00:00:01,000 --> 00:00:02,000\n{current}\n\n"
                        f"2\n00:00:02,400 --> 00:00:02,900\n{next_line}\n"
                    )
                else:
                    srt = f"1\n00:00:00,300 --> 00:00:01,300\n{current}\n"
                clip.with_suffix(".srt").write_text(srt, encoding="utf-8")

            with (
                patch.object(row_retranscriber, "MODEL_PATH", root),
                patch.object(row_retranscriber, "_build_whisper_engine", return_value=engine),
                patch.object(row_retranscriber, "_extract_row_clip", return_value={}),
                patch.object(row_retranscriber, "_qwen_clips") as qwen,
                patch.object(gap_verifier, "run_process") as process,
            ):
                process.side_effect = subprocess.CalledProcessError(1, "whisper")
                qwen.return_value = {}
                with self.assertRaisesRegex(RuntimeError, "未完成重听"):
                    multipass_retranscribe_rows(str(media), rows, qwen_only=False)

                qwen.return_value = {2: {"text": next_line}}
                with self.assertRaisesRegex(RuntimeError, "未完成重听"):
                    multipass_retranscribe_rows(str(media), rows, qwen_only=False)

                qwen.return_value = {0: {"text": ""}}
                no_candidate = multipass_retranscribe_rows(str(media), rows, qwen_only=False)[0]
                self.assertEqual(no_candidate.candidates, [])
                self.assertIn("试听", no_candidate.status_note)

                process.side_effect = write_asr_output
                qwen.return_value = {0: {"text": current}, 1: {"text": current}, 2: {"text": current + next_line}}
                result = multipass_retranscribe_rows(str(media), rows, qwen_only=False)[0]
                self.assertEqual(result.recommended_text, "")
                self.assertEqual([candidate.text for candidate in result.candidates], [current])
                self.assertIn("扩窗±1s·Whisper", result.candidates[0].sources)

                def crossing_srt(cmd, **_):
                    clip = Path(cmd[1])
                    if not clip.stem.endswith("-wide"):
                        raise subprocess.CalledProcessError(1, cmd)
                    clip.with_suffix(".srt").write_text(
                        f"1\n00:00:00,700 --> 00:00:02,400\n{next_line}{current}\n", encoding="utf-8"
                    )
                    segment = {"text": next_line + current, "start": 0.7, "end": 2.4, "words": [
                        {"word": next_line, "start": 0.7, "end": 1.0},
                        {"word": current, "start": 1.1, "end": 1.8},
                    ]}
                    clip.with_suffix(".json").write_text(json.dumps({"segments": [segment]}), encoding="utf-8")

                process.side_effect = crossing_srt
                qwen.return_value = {}
                result = multipass_retranscribe_rows(str(media), rows, qwen_only=False)[0]
                self.assertTrue(result.decode_succeeded)
                self.assertEqual([candidate.text for candidate in result.candidates], [current])


class FiveStepWorkflowUITests(_IsolatedCase):
    def test_home_has_five_steps_shared_workspace_and_moves_gap_and_anomaly_out_of_translation(self):
        home = HomeInterface()
        self._widgets.append(home)

        self.assertEqual(home.stackedWidget.count(), 6)
        self.assertIs(home.stackedWidget.widget(0), home.task_creation_interface)
        self.assertIs(home.stackedWidget.widget(1), home.transcription_interface)
        self.assertIs(home.stackedWidget.widget(2), home.asr_review_interface)
        self.assertIs(home.stackedWidget.widget(3), home.subtitle_optimization_interface)
        self.assertIs(home.stackedWidget.widget(4), home.subtitle_review_interface)
        self.assertIs(home.stackedWidget.widget(5), home.video_synthesis_interface)

        # Shared workspace & shared SubtitleTableModel across steps 3, 4, and 5
        self.assertIs(home.asr_review_interface.workspace, home.subtitle_optimization_interface.workspace)
        self.assertIs(home.asr_review_interface.model, home.subtitle_optimization_interface.model)
        self.assertIs(home.subtitle_optimization_interface.workspace, home.subtitle_review_interface.workspace)
        self.assertIs(home.subtitle_optimization_interface.model, home.subtitle_review_interface.model)

        # Gap review & Shadow anomaly buttons removed from step 3, present on step 4
        self.assertFalse(hasattr(home.subtitle_optimization_interface, "gap_review_button"))
        self.assertFalse(hasattr(home.subtitle_optimization_interface, "shadow_audit_button"))
        self.assertTrue(hasattr(home.subtitle_review_interface, "gap_scan_button"))
        self.assertTrue(hasattr(home.subtitle_review_interface, "shadow_audit_button"))

        # Single PrimaryPushButton invariant preserved on BOTH pages
        tr_primaries = home.subtitle_optimization_interface.findChildren(PrimaryPushButton)
        rv_primaries = home.subtitle_review_interface.findChildren(PrimaryPushButton)
        self.assertEqual(tr_primaries, [home.subtitle_optimization_interface.start_button])
        self.assertEqual(rv_primaries, [home.subtitle_review_interface.confirm_synthesis_btn])

    def test_translation_completion_auto_enters_subtitle_review_and_confirm_enters_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = base / "demo.mp4"
            raw_srt = base / "demo.raw.srt"
            ass_out = base / "demo.ass"
            video.write_bytes(b"video")
            ASRData([
                ASRDataSeg("おはよう", 0, 1500, "早安"),
                ASRDataSeg("黒田です", 2000, 3500, "我是黑田"),
            ]).to_srt(save_path=str(raw_srt))

            cfg.review_before_synthesis.value = True
            cfg.soft_subtitle.value = False
            cfg.need_video.value = False

            home = HomeInterface()
            self._widgets.append(home)
            tr_page = home.subtitle_optimization_interface
            rv_page = home.subtitle_review_interface

            task = SubtitleTask(
                subtitle_path=str(raw_srt),
                video_path=str(video),
                output_path=str(ass_out),
                subtitle_config=SubtitleConfig(need_translate=True, subtitle_layout="译文在上"),
                need_next_task=True,
            )
            with (
                patch("app.view.subtitle_interface.InfoBar.success"),
                patch("app.application.project_service.remember_media"),
                patch.object(SubtitleInterface, "_prepare_audition"),
            ):
                tr_page.set_task(task)
                tr_page.model.update_all({
                    "1": {
                        "start_time": 0,
                        "end_time": 1500,
                        "original_subtitle": "おはよう",
                        "translated_subtitle": "早安",
                        "segment_id": "seg-1",
                    },
                    "2": {
                        "start_time": 2000,
                        "end_time": 3500,
                        "original_subtitle": "前回持ってたの？",
                        "corrected_text": "全巻持ってるの？",
                        "translated_subtitle": "失礼了",
                        "translation_note": "请核对语气",
                        "segment_id": "seg-2",
                    },
                })
                tr_page.on_subtitle_optimization_finished(str(video), str(ass_out))

            # Must automatically advance to `4 字幕核查` with shared live rows & triage queue populated
            self.assertIs(home.stackedWidget.currentWidget(), rv_page)
            self.assertEqual(rv_page.model.rowCount(), 2)
            self.assertGreaterEqual(rv_page.queue_table.rowCount(), 1)
            self.assertIn("请核对语气", rv_page.detail_reason_label.text())

            # Edit in step 4 immediately reflects in shared model, then confirm -> enters step 5
            rv_page.model.setData(rv_page.model.index(1, 3), "你有全套吗？")
            self.assertEqual(tr_page.model._data["2"]["translated_subtitle"], "你有全套吗？")

            with patch.object(home.video_synthesis_interface, "process") as mock_synth:
                rv_page.confirm_and_proceed_to_synthesis()
                mock_synth.assert_not_called()  # need_video=False
            self.assertIs(home.stackedWidget.currentWidget(), home.video_synthesis_interface)
            self.assertTrue(ass_out.is_file())
            self.assertIn("你有全套吗？", ass_out.read_text(encoding="utf-8"))

    def test_pending_translation_dialog_ignores_only_repeated_vocals(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        review.workspace.task = SimpleNamespace(subtitle_config=SubtitleConfig(need_translate=True))
        cfg.set(cfg.subtitle_layout, "原文在上", save=False)
        review.model.update_all(ASRData([
            ASRDataSeg("ああ ああああ", 0, 1000, segment_id="vocal"),
            ASRDataSeg("ああ、本当ですか？", 1100, 2100, segment_id="dialogue"),
        ]).to_json())

        with patch("app.components.subtitle_edit_controls.QMessageBox") as prompt_type:
            prompt = prompt_type.return_value
            translate, ignore, proceed, cancel = [object() for _ in range(4)]
            prompt.addButton.side_effect = [translate, ignore, proceed, object(), cancel]
            prompt.clickedButton.return_value = ignore
            self.assertFalse(review._confirm_untranslated_rows())

        self.assertEqual(review.model._data["1"]["review_status"], "ignored")
        self.assertNotEqual(review.model._data["2"].get("review_status"), "ignored")
        self.assertTrue(review.workspace.dirty)

    def test_review_page_inline_gap_accept_dismiss_and_low_risk_fold(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        review.model.update_all({
            "1": {
                "start_time": 1000,
                "end_time": 2000,
                "original_subtitle": "おはよう",
                "translated_subtitle": "早安",
                "segment_id": "seg-1",
            },
            "2": {
                "start_time": 8000,
                "end_time": 9500,
                "original_subtitle": "ありがとう",
                "translated_subtitle": "谢谢",
                "segment_id": "seg-2",
            },
        })
        cues = [
            GapReviewCue(4000, 5500, "ちょっと待って", "ちょっと待ってください", reason="模型分歧", suggested="ちょっと待って", tier=TIER_DISPUTED, gap_id="gap-a"),
            GapReviewCue(6000, 6800, "ノイズ", "", reason="低可信", suggested="", tier=TIER_LOW_CONFIDENCE, gap_id="gap-low"),
        ]
        evidence = ASRVerificationEvidence(
            evidence_id="shadow-gap", start_ms=4100, end_ms=5400, error_category="missing_speech",
            suspect_type="gap", secondary_text="ちょっと待ってください", decision="shadow_candidate_missing",
        )
        shadow = SimpleNamespace(evidence=[evidence], audio_hash="", gap_dedup_summary={})
        review.workspace.set_shadow_report(shadow)
        review.workspace.set_gap_scan_rows(cues)

        # Low-risk cue folded by default -> only disputed gap visible
        self.assertEqual(review.queue_table.rowCount(), 1)
        self.assertFalse(review.gap_editor_row.isHidden())
        self.assertIn("早安", review.context_prev_label.text())
        self.assertIn("谢谢", review.context_next_label.text())

        # Unfolding low-risk reveals both
        review.hide_low_risk_checkbox.setChecked(False)
        self.assertEqual(review.queue_table.rowCount(), 2)

        # Adopt Qwen text and insert gap without auto-translate
        review.queue_table.setCurrentCell(0, 0)
        review._on_queue_row_selected(0)
        review._fill_gap_candidate("qwen")
        self.assertEqual(review.gap_text_edit.text(), "ちょっと待ってください")
        with patch("app.view.subtitle_review_interface.InfoBar.success"):
            review._accept_selected_gap(translate_after=False)
        self.assertEqual(review.model.rowCount(), 3)
        self.assertEqual(review.model._data["2"]["original_subtitle"], "ちょっと待ってください")
        # Accepting a gap without auto-translate immediately surfaces a high-priority "补漏行待翻译" item
        self.assertEqual(review.queue_table.rowCount(), 2)
        self.assertIn("补漏行待翻译", review._visible_items[0].title)
        self.assertEqual(evidence.linked_gap_id, "gap-a")
        self.assertEqual(shadow.gap_dedup_summary["covered_by_gap_review"], 1)

        # Dismiss both remaining items -> queue empties when hide_dismissed is checked
        review.queue_table.setCurrentCell(0, 0)
        review._on_queue_row_selected(0)
        review._dismiss_selected_item()
        self.assertEqual(review.queue_table.rowCount(), 1)
        review.queue_table.setCurrentCell(0, 0)
        review._on_queue_row_selected(0)
        review._dismiss_selected_item()
        self.assertEqual(review.queue_table.rowCount(), 0)

    def test_review_retranslation_blocks_project_switch_and_discards_stale_rows(self):
        home = HomeInterface()
        self._widgets.append(home)
        translate = home.subtitle_optimization_interface
        review = home.subtitle_review_interface
        with tempfile.TemporaryDirectory() as tmp, patch.object(RetranslateRowsThread, "start"):
            first, second = Path(tmp) / "a.srt", Path(tmp) / "b.srt"
            first.write_text("1\n00:00:01,000 --> 00:00:02,000\n原文甲\n", encoding="utf-8")
            second.write_text("1\n00:00:01,000 --> 00:00:02,000\n原文乙\n", encoding="utf-8")
            self.assertTrue(translate.load_subtitle_file(str(first)))
            review.retranslate_selected_rows([0])
            old_worker = review._local_worker
            self.assertTrue(review.is_processing)
            self.assertTrue(translate.is_processing)
            self.assertFalse(translate.load_subtitle_file(str(second)))
            old_worker.row_updated.emit("1", "项目甲的译文")
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "项目甲的译文")
            self.assertTrue(review._queue_refresh_pending)

            review.cancel_active_operation()
            old_worker.cancelled.emit()
            self.assertFalse(translate.is_processing)
            self.assertFalse(review._queue_refresh_pending)
            self.assertTrue(translate.load_subtitle_file(str(second)))
            review.retranslate_selected_rows([0])
            active_worker = review._local_worker
            old_worker.row_updated.emit("1", "迟到的甲译文")
            old_worker.finished.emit(1)
            self.assertTrue(translate.is_processing)
            self.assertTrue(review.model.set_row_timing(0, 1200, 2500))
            active_worker.row_updated.emit("1", "改动前的乙译文")
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "")
            review.cancel_active_operation()
            active_worker.cancelled.emit()

    def test_adding_gap_keeps_failure_and_skip_on_original_row(self):
        home = HomeInterface()
        self._widgets.append(home)
        review = home.subtitle_review_interface
        translation = home.subtitle_optimization_interface
        model = review.model
        model.update_all(ASRData([
            ASRDataSeg("前の行", 1000, 2000, "前一句", segment_id="before"),
            ASRDataSeg("後ろの行", 5000, 6000, segment_id="after"),
        ]).to_json())
        translation._skip_translate_keys = {"2"}
        model.set_row_errors([{"row_key": "2", "stage": "translate", "reason": "后一句失败"}])
        cue = GapReviewCue(
            3000, 3900, "補足の行", "補足の行", reason="双模型一致",
            suggested="補足の行", tier=TIER_AGREED, gap_id="gap-new",
        )
        review.workspace.set_gap_scan_rows([cue])
        row = next(i for i, item in enumerate(review._visible_items) if item.source == "gap")
        review.queue_table.setCurrentCell(row, 0)
        with patch("app.view.subtitle_review_interface.InfoBar.success"):
            review.gap_add_only_btn.click()

        self.assertEqual(model._data["2"]["source_gap_id"], "gap-new")
        self.assertIsNone(model.row_error(1))
        self.assertEqual(model._data["3"]["segment_id"], "after")
        self.assertEqual(model.row_error(2)["row_key"], "3")
        self.assertEqual(translation._skip_translate_keys, {"3"})
        failed = next(item for item in review._all_items if item.item_id == "tr-fail:after")
        self.assertEqual(failed.row_index, 2)

    def test_manually_ignored_dialogue_stays_hidden_after_reopening_and_language_switch(self):
        home = HomeInterface()
        self._widgets.append(home)
        review = home.subtitle_review_interface
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ignore.srt"
            text = "今日はここで待っていてください。"
            path.write_text(
                f"1\n00:00:01,000 --> 00:00:02,000\n{text}\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nわかりました。\n", encoding="utf-8",
            )
            self.assertTrue(review.load_subtitle_file(str(path)))
            review.model._data["1"]["translation_language"] = "简体中文"
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertEqual(review.mark_rows_ignored([0]), 1)
            self.assertEqual(review.save_current_subtitle(notify=False), str(path))
            self.assertTrue(review.load_subtitle_file(str(path)))
            self.assertEqual(review.model._data["1"]["review_status"], "ignored")
            data = ASRData.from_json(review.model._data)
            state, _ = ProjectTranslationState.load(str(path), None)
            state.prepare_language(data.segments, "English")
            classify_for_translation(data.segments, False, "English")
            self.assertTrue(data.segments[0].is_manually_ignored)
            self.assertEqual(review.save_current_subtitle(notify=False), str(path))
            self.assertNotIn(text, path.read_text(encoding="utf-8-sig"))

    def test_export_to_project_path_commits_state_and_rejects_stale_editor(self):
        fresh, stale = SubtitleInterface(), SubtitleInterface()
        self._widgets.extend((fresh, stale))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "export-conflict.srt"
            path.write_text("1\n00:00:01,000 --> 00:00:02,000\n最初の台詞\n", encoding="utf-8")
            self.assertTrue(fresh.load_subtitle_file(str(path)))
            self.assertTrue(stale.load_subtitle_file(str(path)))
            before, _ = ProjectTranslationState.load(str(path), None)
            fresh.model.setData(fresh.model.index(0, 2), "先に保存した原文")
            fresh.model.setData(fresh.model.index(0, 3), "新版译文")
            stale.model.setData(stale.model.index(0, 2), "古い側の編集")
            with (
                patch("app.view.subtitle_interface.QFileDialog.getSaveFileName", return_value=(str(path), "")),
                patch("app.view.subtitle_interface.InfoBar.success"),
                patch("app.view.subtitle_interface.InfoBar.error") as error,
            ):
                fresh.on_save_format_clicked("srt")
                saved, _ = ProjectTranslationState.load(str(path), None)
                self.assertGreater(saved.state_revision, before.state_revision)
                self.assertTrue(any(row["translated_text"] == "新版译文" for row in saved.segments.values()))
                latest = path.read_bytes()
                self.assertIn("先に保存した原文".encode(), latest)
                stale.on_save_format_clicked("srt")
                error.assert_called_once()
                self.assertEqual(path.read_bytes(), latest)

    def test_existing_queue_priority_colors_follow_theme_switches(self):
        previous_theme = cfg.themeMode.value
        try:
            setTheme(Theme.LIGHT, save=False)
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.model.update_all(ASRData([
                ASRDataSeg("確認する台詞", 1000, 2200, "译文", translation_note="待核对", segment_id="one"),
            ]).to_json())
            cell = review.queue_table.item(0, 0)
            for theme in (Theme.DARK, Theme.LIGHT):
                setTheme(theme, save=False)
                colors = DesignTokens.semantic("danger")
                self.assertIs(cell, review.queue_table.item(0, 0))
                self.assertEqual(cell.foreground().color(), colors["text"])
                self.assertEqual(cell.background().color(), colors["bg"])
        finally:
            setTheme(previous_theme, save=False)

    def test_comparison_refreshes_when_timing_or_surrounding_translation_changes(self):
        review = SubtitleReviewInterface()
        self._widgets.append(review)
        review.model.update_all({
            "1": {"start_time": 1000, "end_time": 2000, "segment_id": "selected",
                  "original_subtitle": "元の文", "translated_subtitle": "当前译文", "translation_note": "请复核"},
            "2": {"start_time": 6000, "end_time": 7000,
                  "original_subtitle": "次の文", "translated_subtitle": "后文"},
        })
        result = CandidateComparisonResult(difference_summary="第一次对比结果")
        compare_function = "app.core.subtitle_processor.review_assistant.compare_candidates_in_chinese"
        with patch(compare_function, return_value=result):
            review.compare_selected_item_in_chinese()
            self.assertTrue(review._compare_worker.wait(3000))
            self.app.processEvents()
        self.assertIn("第一次对比结果", review.compare_result_label.text())
        self.assertTrue(review.model.set_row_timing(0, 4000, 5000))
        self.assertEqual((review._selected_item.start_ms, review._selected_item.end_ms), (4000, 5000))
        self.assertNotIn("第一次对比结果", review.compare_result_label.text())

        release = threading.Event()

        def compare_with_old_context(**kwargs):
            release.wait(3)
            return CandidateComparisonResult(difference_summary="过期语境的对比结果")

        with patch(compare_function, side_effect=compare_with_old_context):
            review.compare_selected_item_in_chinese()
            worker = review._compare_worker
            try:
                self.assertTrue(review.model.setData(review.model.index(1, 3), "修改后的后文"))
            finally:
                release.set()
            self.assertTrue(worker.wait(3000))
            self.app.processEvents()
        self.assertNotIn("过期语境的对比结果", review.compare_result_label.text())
        self.assertTrue(review.compare_chinese_btn.isEnabled())

    def test_row_retranscribe_dialog_has_chinese_compare_and_single_primary(self):
        results = [
            RowRetranscribeResult(0, "1", 1000, 2000, "雨の刃", "雨の刃", "破滅の刃", "破滅の刃", "模型分歧", 0.4, False, (0,)),
        ]
        with patch("app.components.row_retranscribe_dialog.retranscribe_subtitle_rows", return_value=results):
            dlg = RowRetranscribeDialog(
                "dummy.mp4",
                [(0, "1", 1000, 2000, "雨の刃")],
                None,
                subtitle_rows={
                    "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "雨の刃", "translated_subtitle": "雨之刃"},
                    "2": {"start_time": 2500, "end_time": 3500, "original_subtitle": "面白い漫画", "translated_subtitle": "好看的漫画"},
                },
            )
            self._widgets.append(dlg)
            self.assertTrue(dlg.worker.wait(3000))
            self.app.processEvents()
            self.assertEqual(len(dlg.findChildren(PrimaryPushButton)), 1)
            self.assertTrue(dlg.compare_chinese_btn.isEnabled())
        result = CandidateComparisonResult(difference_summary="破灭之刃与雨之刃")
        with patch("app.core.subtitle_processor.review_assistant.compare_candidates_in_chinese", return_value=result):
            dlg.compare_chinese_btn.click()
            self.assertTrue(dlg._compare_worker.wait(3000))
            self.app.processEvents()
        self.assertIn("破灭之刃与雨之刃", dlg.compare_result_label.text())

    def test_review_page_top_table_sync_quick_exits_inline_multipass_and_batch_relisten(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "demo.mp4"
            media.write_bytes(b"video")
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.workspace.audition_media_path = str(media)
            review.model.update_all({
                "1": {
                    "start_time": 1000,
                    "end_time": 2500,
                    "original_subtitle": "おはよう",
                    "translated_subtitle": "早安",
                    "segment_id": "seg-1",
                },
                "2": {
                    "start_time": 3000,
                    "end_time": 4500,
                    "original_subtitle": "雨の刃",
                    "translated_subtitle": "雨之刃",
                    "segment_id": "seg-2",
                },
                "3": {
                    "start_time": 5000,
                    "end_time": 6500,
                    "original_subtitle": "面白いよね",
                    "translated_subtitle": "很好看对吧",
                    "segment_id": "seg-3",
                },
            })
            # All 3 rows are normal -> queue is empty
            self.assertEqual(review.queue_table.rowCount(), 0)

            # 1. Selecting unflagged row 1 in top subtitle table live-syncs right inspector
            idx1 = review.model.index(1, 2)
            review.subtitle_table.setCurrentIndex(idx1)
            self.app.processEvents()
            self.assertIsNotNone(review._selected_item)
            self.assertEqual(review._selected_item.source, "manual")
            self.assertEqual(review._selected_item.row_index, 1)
            self.assertIn("早安", review.context_prev_label.text())
            self.assertIn("很好看对吧", review.context_next_label.text())
            self.assertFalse(review.detail_multipass_btn.isHidden())
            self.assertTrue(review.detail_dismiss_btn.isHidden())

            # 2. Inline multi-pass re-listen renders Chinese gloss cards & supports 1-click adopt
            mp_result = MultiPassRowResult(
                row_index=1,
                row_key="2",
                start_ms=3000,
                end_ms=4500,
                current_text="雨の刃",
                candidates=[
                    MultiPassCandidate(
                        text="破滅の刃",
                        sources=["Whisper(轻声增强)", "Qwen(扩窗重听)"],
                        matches_rejected=False,
                        chinese_gloss="破灭之刃",
                        fit_note="契合剧情 · 漫画名",
                    ),
                    MultiPassCandidate(
                        text="雨の刃",
                        sources=["Whisper(常规原声)"],
                        matches_rejected=True,
                        chinese_gloss="雨之刃",
                    ),
                ],
                whisper_text="破滅の刃",
                qwen_text="破滅の刃",
                recommended_text="破滅の刃",
                status_note="多路重听找到 1 个新候选",
                source_rows=(1,),
            )
            with (
                patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", return_value=[mp_result]),
                patch("app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", return_value={}),
                patch("app.view.subtitle_review_interface.InfoBar.success"),
            ):
                review.start_inline_multipass_relisten()
                self.assertIsNotNone(review._local_worker)
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()

            self.assertFalse(review.multipass_panel.isHidden())
            # Single PrimaryPushButton invariant must still hold even with dynamic candidate cards!
            self.assertEqual(review.findChildren(PrimaryPushButton), [review.confirm_synthesis_btn])
            panel_texts = " ".join(lbl.text() for lbl in review.multipass_panel.findChildren(type(review.detail_title_label)))
            self.assertIn("破灭之刃", panel_texts)

            old_button = next(b for b in review.multipass_panel.findChildren(TransparentPushButton) if b.text() == "仅换原文")
            self.assertTrue(review.model.set_row_timing(1, 8000, 9500))
            self.assertTrue(review.multipass_panel.isHidden())
            with patch("app.view.subtitle_review_interface.InfoBar.warning"):
                old_button.click()
            self.assertEqual(review.model._data["2"]["original_subtitle"], "雨の刃")
            self.assertTrue(review.model.set_row_timing(1, 3000, 4500))
            adopt_button = next(b for b in review.multipass_panel.findChildren(TransparentPushButton) if b.text() == "仅换原文")
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                adopt_button.click()
            self.assertEqual(review.model._data["2"]["original_subtitle"], "破滅の刃")

            # 3. Quick exit: 标为待核对 -> pins row into 高优先必看 queue
            with patch("app.view.subtitle_review_interface.InfoBar.info"):
                review._flag_selected_item_row()
            self.assertEqual(review.queue_table.rowCount(), 1)
            self.assertEqual(review._visible_items[0].priority, PRIORITY_HIGH)

            # 4. A manual review flag alone does not trigger automatic audio decoding.
            with patch.object(review, "retranscribe_selected_rows") as mock_retrans:
                review.batch_retranscribe_rows()
                mock_retrans.assert_not_called()

            # 5. Marking a row ignored keeps the translation for undo and excludes it from output.
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review._ignore_selected_item_row()
            self.assertEqual(review.model._data["2"]["review_status"], "ignored")
            self.assertEqual(review.model._data["2"]["translated_subtitle"], "雨之刃")
            self.assertEqual(review.queue_table.rowCount(), 0)
            self.assertNotIn("雨之刃", ASRData.from_json(review.model._data).to_srt())
            self.assertTrue(review.edit_service.undo_last_edit())
            self.assertEqual(review.queue_table.rowCount(), 1)

    def test_row_retranscribe_dialog_multipass_mode_shows_auto_chinese_column(self):
        mp_result = MultiPassRowResult(
            row_index=0,
            row_key="1",
            start_ms=1000,
            end_ms=2000,
            current_text="雨の刃",
            candidates=[
                MultiPassCandidate(
                    text="破滅の刃",
                    sources=["Qwen(轻声增强)"],
                    matches_rejected=False,
                    chinese_gloss="破灭之刃",
                    fit_note="契合剧情",
                ),
            ],
            whisper_text="破滅の刃",
            qwen_text="破滅の刃",
            recommended_text="破滅の刃",
            status_note="多路重听找到 1 个新候选",
            source_rows=(0,),
        )
        with (
            patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows", return_value=[mp_result]),
            patch("app.core.subtitle_processor.review_assistant.gloss_candidates_batch_in_chinese", return_value={}),
        ):
            dlg = RowRetranscribeDialog(
                "dummy.mp4",
                [(0, "1", 1000, 2000, "雨の刃")],
                None,
                subtitle_rows={
                    "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "雨の刃", "translated_subtitle": "雨之刃"},
                },
                subtitle_config=SubtitleConfig(),
                multipass_mode=True,
                auto_chinese_gloss=True,
            )
            self._widgets.append(dlg)
            self.assertTrue(dlg.worker.wait(3000))
            self.app.processEvents()
            self.assertEqual(dlg.table.columnCount(), 7)
            self.assertIn("破灭之刃", dlg.table.item(0, 6).text())
            self.assertEqual(len(dlg.findChildren(PrimaryPushButton)), 1)

    def test_relisten_ranking_catches_short_loops_demotes_single_model_hallucinations_and_collapses_kana(self):
        # 1) 1-2 char Whisper loops (e.g. 335-char はい、はい、...) must be flagged and lose to clean Qwen output
        loop_335 = "はい、" * 110 + "はい。"
        cands, best, _ = _rank_multipass_candidates(
            [
                ("常规原声·Whisper", loop_335),
                ("轻声增强·Whisper", loop_335),
                ("常规原声·Qwen", "はい。"),
            ],
            current_text="OK!",
        )
        # A short Qwen-only silence template remains visible for audition.
        self.assertEqual(best, "")
        self.assertEqual(cands[0].text, "はい。")
        self.assertFalse(cands[0].is_looping)
        self.assertTrue(cands[1].is_looping)

        # 2) Single-model Whisper hallucination loses to Qwen real speech, AND 90x trailing kana collapses cleanly
        cands2, best2, _ = _rank_multipass_candidates(
            [
                ("常规原声·Whisper", "私はあなたを愛しています。"),
                ("轻声增强·Whisper", "私はあなたを愛しています。"),
                ("常规原声·Qwen", "気持ち、気持ちいい。" + "あ" * 90),
            ],
            current_text="行く!",
        )
        self.assertEqual(best2, "気持ち、気持ちいい。あああ…")
        self.assertFalse(cands2[0].is_looping)

        # 3) Single-model Whisper outro alone is NOT auto-recommended blindly
        cands3, best3, note3 = _rank_multipass_candidates(
            [("常规原声·Whisper", "お疲れ様でした。")],
            current_text="お!",
        )
        self.assertEqual(best3, "")
        self.assertIn("套话/幻觉", note3)
        self.assertEqual(len(cands3), 1)

        # 4) Cross-model agreement on real greeting (Whisper + Qwen both hear it) IS recommended
        _, best4, _ = _rank_multipass_candidates(
            [
                ("常规原声·Whisper", "お疲れ様でした。"),
                ("常规原声·Qwen", "お疲れ様でした。"),
            ],
            current_text="お!",
        )
        self.assertEqual(best4, "お疲れ様でした。")

    def test_update_data_preserves_user_edited_origin_after_relisten_and_retranslate(self):
        from app.components.subtitle_table_model import SubtitleTableModel

        model = SubtitleTableModel(
            {
                "1": {
                    "start_time": 1000,
                    "end_time": 2500,
                    "original_subtitle": "旧の誤認識",
                    "translated_subtitle": "旧误译",
                    "edit_origin": "llm",
                    "review_status": "pending",
                }
            }
        )
        # Simulates accepting relisten source edit (sets edit_origin="user_edited")
        model.setData(model.index(0, 2), "気持ち、気持ちいい。")
        self.assertEqual(model._data["1"]["edit_origin"], "user_edited")

        # Retranslating that row must NOT downgrade edit_origin back to "llm"
        model.update_data({"1": "好舒服，太舒服了。"})
        self.assertEqual(model._data["1"]["translated_subtitle"], "好舒服，太舒服了。")
        self.assertEqual(model._data["1"]["edit_origin"], "user_edited")

    def test_legacy_relisten_results_recompute_selection_and_keep_only_matching_glosses(self):
        loop = "はい、" * 110 + "はい。"
        tail = "気持ちいい。" + "あ" * 90
        payload = dict(current_text="旧文", whisper_text=loop, qwen_text=tail, recommended_text=loop,
                       candidates=[dict(text=loop, sources=["Whisper"], is_looping=False),
                                   dict(text=tail, sources=["Qwen"], chinese_gloss="旧的长尾译文")])
        # Records saved before scoring signatures existed keep their readings only.
        legacy = MultiPassRowResult.from_dict(json.loads(json.dumps(payload)))
        self.assertEqual(legacy.qwen_text, "気持ちいい。あああ…")
        self.assertTrue(legacy.candidates[1].is_looping)
        self.assertFalse(any(c.chinese_gloss for c in legacy.candidates))
        self.assertTrue(legacy.stale_scoring)
        self.assertTrue(legacy.needs_audition)
        self.assertEqual(legacy.recommended_text, "")
        # Records written by the current version keep scores that still match their reading.
        payload["scoring_signature"] = ""
        mp = MultiPassRowResult.from_dict(payload)
        self.assertEqual(mp.recommended_text, "気持ちいい。あああ…")
        self.assertEqual(mp.to_row_result().qwen_text, mp.recommended_text)
        self.assertFalse(mp.candidates[0].chinese_gloss)
        self.assertTrue(mp.candidates[1].is_looping)
        payload["qwen_text"] = "はい。"
        payload["candidates"][1].update(text="はい。", chinese_gloss="是。")
        restored = MultiPassRowResult.from_dict(payload)
        self.assertEqual((restored.recommended_text, restored.candidates[0].chinese_gloss), ("", "是。"))
        self.assertTrue(restored.needs_audition)
        self.assertEqual(RowRetranscribeResult.from_dict(payload).recommended_text, "")
        payload.update(qwen_text="", candidates=payload["candidates"][:1])
        single = RowRetranscribeResult.from_dict(payload)
        self.assertEqual(single.recommended_text, "")
        self.assertEqual(single.to_multipass_result().recommended_text, "")
        self.assertEqual(MultiPassRowResult.from_dict(payload).recommended_text, "")

    def test_review_flags_flash_and_long_display_even_for_ordinary_character_counts(self):
        rows = {
            "1": dict(start_time=100, end_time=300, original_subtitle="行こう。"),
            "2": dict(start_time=1000, end_time=18_800, original_subtitle="かわいそうね。"),
            "3": dict(start_time=19_000, end_time=19_300, original_subtitle="うん。"),
        }
        items = build_review_queue(rows)
        self.assertEqual([(it.row_index, it.category) for it in items],
                         [(0, "alignment_anomaly"), (1, "alignment_anomaly")])


if __name__ == "__main__":
    unittest.main()
