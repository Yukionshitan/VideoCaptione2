"""Tests for fast Qwen-only relisten, refiner v9 mid-word healing, glossary v6 noise guards,
cue auto-splitting, row-alert deduplication, protected batch unlock, and the 3-step review guide."""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import tests.isolated_app_data  # noqa: F401 - isolate APPDATA_PATH/CACHE_PATH
from tests.qt_test_support import application  # noqa: F401 - initialize Qt

from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.audio_clips import boost_pcm16_in_memory, pcm16_metrics, write_pcm16
from app.core.bk_asr.cue_splitter import detect_speech_islands, split_overlong_cue_audio
from app.core.bk_asr.japanese_segment_refiner import JapaneseSegmentRefiner, REFINER_VERSION
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    multipass_retranscribe_rows,
    retranscribe_subtitle_rows,
)
from app.core.entities import SubtitleConfig, TranscribeConfig
from app.core.subtitle_processor import auto_glossary as ag
from app.core.subtitle_processor.agent_review.models import AgentDecision, AgentDecisionBundle
from app.core.subtitle_processor.agent_review.packer import export_agent_review_pack
from app.core.subtitle_processor.review_policy import (
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    PRIORITY_HIGH,
    PRIORITY_MEDIUM,
    ReviewQueueItem,
    deduplicate_row_alerts,
)
from app.core.subtitle_processor.translation_context import review_context_hash
from app.core.subtitle_workspace import SubtitleWorkspace
from app.thread.review_threads import score_relisten_results
from app.view.subtitle_review_interface import SubtitleReviewInterface


def _sine_pcm(duration_ms: int, amplitude: int, sample_rate: int = 16000, freq: float = 440.0) -> array:
    n = int(sample_rate * duration_ms / 1000)
    return array("h", (int(amplitude * math.sin(2.0 * math.pi * freq * i / sample_rate)) for i in range(n)))


def _silence_pcm(duration_ms: int, sample_rate: int = 16000) -> array:
    return array("h", [0] * int(sample_rate * duration_ms / 1000))


class FastQwenRelistenTests(unittest.TestCase):
    def test_qwen_only_multipass_uses_single_in_memory_clip_and_skips_whisper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_path = root / "dialogue_16k.wav"
            # 4 seconds of quiet audio (-38 dB-ish amplitude ~400) so auto in-memory boost activates
            write_pcm16(wav_path, _sine_pcm(4000, amplitude=450))
            qwen_dir = root / "qwen-model"
            qwen_dir.mkdir()

            seen_clips = []

            def fake_qwen(_engine, clips, _folder, _progress):
                seen_clips.extend(clips)
                return {c["index"]: {"text": "保健室行こっか"} for c in clips}

            with (
                patch("app.core.bk_asr.row_retranscriber.resolve_qwen_model_dir", return_value=qwen_dir),
                patch("app.core.bk_asr.row_retranscriber._whisper_clips") as w_mock,
                patch("app.core.bk_asr.row_retranscriber._qwen_clips", side_effect=fake_qwen) as q_mock,
                patch("app.core.bk_asr.row_retranscriber.run_process") as ff_mock,
            ):
                results = multipass_retranscribe_rows(
                    str(wav_path),
                    [(0, "1", 500, 2000, "検室行こうか"), (1, "2", 2200, 3500, "保健室行こっか")],
                    TranscribeConfig(transcribe_language="ja"),
                    include_merged=False,
                    include_wide=True,
                    qwen_only=True,
                )

            w_mock.assert_not_called()
            ff_mock.assert_not_called()
            q_mock.assert_called_once()
            # Exactly 1 clip per target (2 clips total, not 6!)
            self.assertEqual(len(seen_clips), 2)
            self.assertEqual(results[0].recommended_text, "保健室行こっか")
            self.assertIn("轻声增强·Qwen", results[0].candidates[0].sources)
            # Row 1 agreed with original Whisper text -> clear agreement message
            self.assertEqual(results[1].recommended_text, "")
            self.assertIn("当前字幕一致", results[1].status_note)

    def test_fast_mode_never_falls_back_but_whisper_can_be_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "en.wav"
            write_pcm16(wav, _sine_pcm(3000, amplitude=6000))
            rows = [(0, "1", 500, 2000, "I like looking")]
            config = TranscribeConfig(transcribe_language="en")
            base = "app.core.bk_asr.row_retranscriber."
            engine = SimpleNamespace(repair_model="large-v3", model_dir=tmp)

            def fake_whisper(_engine, clips, _progress):
                clips[0].update(whisper="I like cooking", whisper_decoded=True)

            with (
                patch(base + "resolve_qwen_model_dir", return_value=Path(tmp)) as model,
                patch(base + "_build_whisper_engine", return_value=engine) as build,
                patch(base + "_whisper_clips", side_effect=fake_whisper) as whisper,
                patch(base + "_qwen_clips") as qwen,
            ):
                for decode in (retranscribe_subtitle_rows, multipass_retranscribe_rows):
                    with self.assertRaisesRegex(RuntimeError, "日语"):
                        decode(str(wav), rows, config)
                    model.return_value = None
                    with self.assertRaisesRegex(RuntimeError, "Qwen3-ASR"):
                        decode(str(wav), rows, TranscribeConfig(transcribe_language="ja"))
                build.assert_not_called()
                whisper.assert_not_called()
                model.return_value = Path(tmp)
                result = retranscribe_subtitle_rows(
                    str(wav), rows, config, qwen_only=False, whisper_only=True,
                )
                whisper.assert_called_once()
                qwen.assert_not_called()
                self.assertEqual(result[0].whisper_text, "I like cooking")

    def test_boost_pcm16_in_memory_raises_quiet_rms_without_clipping(self):
        quiet = _sine_pcm(1000, amplitude=300)
        before = pcm16_metrics(quiet)
        boosted = boost_pcm16_in_memory(quiet)
        after = pcm16_metrics(boosted)
        self.assertGreater(after["rms_db"], before["rms_db"] + 12.0)
        self.assertLessEqual(max(abs(x) for x in boosted), 28000)

    def test_score_relisten_results_skips_agreed_rows_when_requested(self):
        rows = {
            "1": {"start_time": 0, "end_time": 1000, "original_subtitle": "大丈夫", "translated_subtitle": "没事"},
            "2": {"start_time": 1200, "end_time": 2200, "original_subtitle": "御本蔵師", "translated_subtitle": "御本藏师"},
        }
        agreed = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=0, end_ms=1000, current_text="大丈夫",
            candidates=[MultiPassCandidate(text="大丈夫", sources=["千问快听·Qwen"], matches_rejected=True)],
        )
        novel = MultiPassRowResult(
            row_index=1, row_key="2", start_ms=1200, end_ms=2200, current_text="御本蔵師",
            candidates=[MultiPassCandidate(text="御曹司", sources=["千问快听·Qwen"], matches_rejected=False)],
        )
        seen_ids = []

        def fake_gloss(reqs, **_kw):
            seen_ids.extend(r["id"] for r in reqs)
            return {r["id"]: {"御曹司": {"chinese": "豪门少爷", "fit": "good", "note": ""}} for r in reqs}

        scored = score_relisten_results(
            [agreed, novel], rows, subtitle_config=SubtitleConfig(), target_language="简体中文",
            gloss_fn=fake_gloss, skip_agreed=True,
        )
        self.assertEqual(seen_ids, ["1"])
        self.assertEqual(scored[1].candidates[0].chinese_gloss, "豪门少爷")


    def test_fast_grouping_does_not_decode_normal_neighbours_twice(self):
        from app.core.bk_asr.relisten_groups import relisten_targets
        rows = [(0, "1", 100, 1100, "行こう"), (1, "2", 1220, 2500, "はい"),
                (2, "3", 3100, 4400, "すごい反"), (3, "4", 4440, 6000, "応ですね")]
        plan = relisten_targets(rows, True, selective=True)
        self.assertCountEqual([t["source_rows"] for t in plan], [(0,), (1,), (2, 3)])
        self.assertEqual(len(relisten_targets(rows, True)), 6)

    def test_agreement_never_calls_gloss_even_on_cache_restore(self):
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        from app.core.bk_asr.row_retranscriber import QWEN_FAST_MODE, relisten_span_key
        entry = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=0, end_ms=1000, current_text="大丈夫",
            candidates=[MultiPassCandidate(text="大丈夫", sources=["千问快听·Qwen"], matches_rejected=True)],
        )
        key = relisten_span_key(0, 1000, entry.current_text)
        cached = {"multipass|" + key: entry}
        with patch.object(RowRetranscribeDialog, "_start_worker"):
            dialog = RowRetranscribeDialog("test.wav", [(0, "1", 0, 1000, "大丈夫")], None,
                                           subtitle_config=SubtitleConfig(), multipass_mode=True, cached_results=cached)
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.auto_chinese_checkbox.isChecked())
        self.assertEqual(dialog._current_cache_mode(), QWEN_FAST_MODE)
        self.assertEqual(len(dialog._match_cached_payload(QWEN_FAST_MODE)[1]), 1)
        dialog._cached_results[QWEN_FAST_MODE + "|" + key] = entry
        hits, missing = dialog._match_cached_payload(QWEN_FAST_MODE)
        self.assertEqual((len(hits), missing), (1, []))
        dialog.auto_chinese_checkbox.setChecked(True)
        self.assertFalse(dialog._needs_rescoring(hits[0]))
        self.assertFalse(dialog._needs_rescoring(hits[0], manual=True))
        dialog.mode_selector.setCurrentIndex(1)
        self.assertEqual(dialog._current_cache_mode(), "whisper_only")
        dialog.mode_selector.setCurrentIndex(2)
        self.assertEqual(dialog._current_cache_mode(), "multipass_dual")

    def test_automatic_skip_does_not_discard_audio_conflicts(self):
        from app.core.subtitle_processor.review_policy import has_relisten_evidence, relisten_skip_reason
        item = ReviewQueueItem("tr-note:s", "translation", CATEGORY_TRANSLATION, PRIORITY_HIGH,
                               "需复核", "纯翻译问题", 0, 900, official_text="雨の刃")
        self.assertFalse(has_relisten_evidence(item))
        item.candidate_b_text = "破滅の刃"
        self.assertTrue(has_relisten_evidence(item))
        row = dict(start_time=0, end_time=900, original_subtitle="雨の刃")
        self.assertFalse(relisten_skip_reason(row, has_evidence=True))
        item.candidate_b_text = ""
        blocked = {**row, "translation_note": "已拦截高风险校正「別の名前」"}
        self.assertTrue(has_relisten_evidence(item, blocked))
        item.is_dismissed = True
        self.assertFalse(has_relisten_evidence(item, blocked))
        self.assertTrue(relisten_skip_reason(
            {**row, "translation_note": "中文译文中含日文假名"}, has_evidence=False,
        ))
        for updates in (dict(review_status="reviewed"), dict(edit_origin="agent_reviewed"),
                        dict(end_time=60), dict(end_time=13000), dict(original_subtitle="あああ")):
            self.assertTrue(relisten_skip_reason({**row, **updates}, has_evidence=True))


class RefinerAndGlossaryNoiseTests(unittest.TestCase):
    def test_refiner_v9_heals_midword_kanji_compound_and_geminate_adverb_chops(self):
        self.assertEqual(REFINER_VERSION, "ja-refiner-v9")
        refiner = JapaneseSegmentRefiner(max_chars=30)
        cues = [
            ASRDataSeg("すごい反", 1000, 1600),
            ASRDataSeg("応ですね", 1600, 2400),
            ASRDataSeg("ちょっと、ゆっく", 4000, 4800),
            ASRDataSeg("り動かして", 4800, 5600),
        ]
        meta = [
            {
                "start": 1.0, "end": 2.4, "text": "すごい反応ですね",
                "words": [
                    {"word": "すごい", "start": 1.0, "end": 1.35, "probability": 0.95},
                    {"word": "反", "start": 1.35, "end": 1.60, "probability": 0.9},
                    {"word": "応", "start": 1.60, "end": 1.85, "probability": 0.9},
                    {"word": "ですね", "start": 1.85, "end": 2.40, "probability": 0.95},
                ],
            },
            {
                "start": 4.0, "end": 5.6, "text": "ちょっと、ゆっくり動かして",
                "words": [
                    {"word": "ちょっと、", "start": 4.0, "end": 4.4, "probability": 0.95},
                    {"word": "ゆっく", "start": 4.4, "end": 4.8, "probability": 0.9},
                    {"word": "り", "start": 4.8, "end": 4.95, "probability": 0.9},
                    {"word": "動かして", "start": 4.95, "end": 5.6, "probability": 0.95},
                ],
            },
        ]
        refined, _events = refiner.refine(cues, meta)
        self.assertEqual([c.text for c in refined], ["すごい反応ですね", "ちょっと、ゆっくり動かして"])

    def test_auto_glossary_v7_rejects_okurigana_surname_alias_and_isolated_moan_names(self):
        self.assertEqual(ag.AUTO_GLOSSARY_CACHE_VERSION, "auto-glossary-v8")
        corpus = [
            "高橋くん、ごめん!",
            "た、高橋くん!",
            "高橋遅えよお前",
            "アイ君",
            "アイ君",
            "アイ君",
            "あいちゃん",
            "あいちゃん",
            "あいちゃん",
            "はいくん",
            "はいくん",
            "はいくん",
            "ユナちゃん、おはよう!",
            "ユナちゃんこっち来てよ",
            "ユナちゃんすごいね",
        ]
        terms = ag.extract_recurring_terms(corpus)
        by_key = {t.reading_key: t for t in terms}
        # Valid names stay
        self.assertIn("高橋", by_key)
        self.assertIn("ゆな", by_key)
        # Bogus truncated okurigana variant 高橋遅 is NOT collected
        tk_variants = [rv["form"] for rv in by_key["高橋"].related_variants]
        self.assertNotIn("高橋遅", tk_variants)
        # Bare moan artifacts アイ君/あいちゃん and はいくん are rejected
        self.assertNotIn("あい", by_key)
        self.assertNotIn("はい", by_key)

        # Even if LLM emits "高橋 / 高橋遅", _filter_and_validate_entries strips the truncated alias
        entries, stats = ag._filter_and_validate_entries(
            [{"source": "高橋 / 高橋遅", "target": "高桥", "note": "人名"}],
            terms,
            corpus,
            "简体中文",
        )
        self.assertEqual(entries, [("高橋", "高桥", "人名")])
        self.assertEqual(stats.get("truncated_alias_stripped"), 1)


class CueSplitterAndReviewIntegrationTests(unittest.TestCase):
    def test_detect_speech_islands_and_split_overlong_cue_audio(self):
        pcm = array("h")
        pcm.extend(_silence_pcm(400))
        pcm.extend(_sine_pcm(1200, amplitude=9000))
        pcm.extend(_silence_pcm(900))
        pcm.extend(_sine_pcm(1400, amplitude=8500))
        pcm.extend(_silence_pcm(800))
        pcm.extend(_sine_pcm(1100, amplitude=9500))
        pcm.extend(_silence_pcm(300))

        islands = detect_speech_islands(pcm)
        self.assertEqual(len(islands), 3)
        self.assertLess(islands[0][1], islands[1][0] + 10)
        self.assertLess(islands[1][1], islands[2][0] + 10)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "long.wav"
            write_pcm16(wav_path, pcm)
            qwen_dir = Path(tmp) / "qwen"
            qwen_dir.mkdir()

            def fake_qwen(_engine, clips, _folder, _progress):
                texts = ["気持ちよかった？", "うん", "明日からもさ"]
                return {c["index"]: {"text": texts[i]} for i, c in enumerate(clips)}

            with (
                patch("app.core.bk_asr.cue_splitter.resolve_qwen_model_dir", return_value=qwen_dir),
                patch("app.core.bk_asr.cue_splitter._qwen_clips", side_effect=fake_qwen),
            ):
                cues = split_overlong_cue_audio(str(wav_path), 0, len(pcm) * 1000 // 16000)

        self.assertEqual([t for _, _, t in cues], ["気持ちよかった？", "うん", "明日からもさ"])

    def test_split_does_not_drop_an_unanswered_middle_span(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.wav"
            write_pcm16(path, (_sine_pcm(1200, 8000) + _silence_pcm(900)) * 3)
            base = "app.core.bk_asr.cue_splitter."
            with (
                patch(base + "resolve_qwen_model_dir", return_value=Path(tmp)),
                patch(base + "_qwen_clips", return_value={0: {"text": "晴れ"}, 2: {"text": "明日"}}),
            ):
                with self.assertRaisesRegex(RuntimeError, "已保留"):
                    split_overlong_cue_audio(str(path), 0, 6300)

    def test_split_requires_current_guard_nonoverlapping_spans_and_unfrozen_row(self):
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.model.update_all({"1": dict(start_time=0, end_time=8000, original_subtitle="そのまま", segment_id="s")})
        split = ws.edit_service.replace_row_with_split_cues
        good = [(0, 2000, "その"), (4000, 7900, "まま")]
        guards = ws.capture_write_guards([0])
        self.assertFalse(split(0, good, write_guards={}))
        self.assertFalse(split(0, [(0, 5000, "A"), (4900, 7000, "B")], write_guards=guards))
        self.assertFalse(split(0, [*good, (8000, 8100, "C")], write_guards=guards))
        ws.model._data["1"]["original_subtitle"] = "編集後"
        self.assertFalse(split(0, good, write_guards=guards))
        ws.model._data["1"]["review_status"] = "frozen"
        self.assertFalse(split(0, good, write_guards=ws.capture_write_guards([0])))
        self.assertEqual(ws.model.rowCount(), 1)

    def test_pretranslation_split_preserves_all_text_and_protected_rows(self):
        from app.core.bk_asr.cue_splitter import split_before_translation
        from app.core.utils.cancellation import TaskCancelled
        cue = ASRDataSeg("こんにちはまた明日", 0, 12000, segment_id="s")
        pieces = [(0, 4000, "こんにちは"), (6500, 11700, "また明日")]
        with patch("app.core.bk_asr.cue_splitter.split_overlong_cue_audio", return_value=pieces) as split:
            def run(*protected):
                return split_before_translation([cue], "test.wav", set(protected), logger=Mock())

            self.assertEqual(run("s"), [cue])
            cue.translated_text = "旧译"
            self.assertEqual(run(), [cue])
            cue.translated_text = ""
            split.assert_not_called()
            self.assertEqual([s.text for s in run()], ["こんにちは", "また明日"])
            split.return_value = [(0, 4000, "こんにちは"), (6500, 11700, "明日")]
            self.assertEqual(run(), [cue])
            split.side_effect = RuntimeError("missing")
            self.assertEqual(run(), [cue])
            split.side_effect = TaskCancelled()
            with self.assertRaises(TaskCancelled):
                run()

    def test_edit_service_replace_row_with_split_cues_supports_undo(self):
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.model.update_all({
            "1": {"start_time": 1000, "end_time": 8000, "original_subtitle": "明日からもさ", "translated_subtitle": "从明天开始", "segment_id": "s1"},
            "2": {"start_time": 9000, "end_time": 10000, "original_subtitle": "はい", "translated_subtitle": "好", "segment_id": "s2"},
        })
        new_rows = ws.edit_service.replace_row_with_split_cues(
            0,
            [(1000, 2500, "気持ちよかった？"), (4000, 4800, "うん"), (6000, 7900, "じゃあさ、明日からもさ")],
            write_guards=ws.capture_write_guards([0]),
        )
        self.assertEqual(new_rows, [0, 1, 2])
        self.assertEqual(ws.model.rowCount(), 4)
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "気持ちよかった？")
        self.assertEqual(ws.model._data["4"]["original_subtitle"], "はい")
        # Undo restores exact pre-split table
        self.assertTrue(ws.edit_service.undo_last_edit())
        self.assertEqual(ws.model.rowCount(), 2)
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "明日からもさ")

    def test_deduplicate_row_alerts_folds_same_row_and_collects_all_dismissals(self):
        model_data = {"1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "御本蔵師", "translated_subtitle": "御本藏师"}}
        sem = ReviewQueueItem(
            item_id="semantic:s1", source="semantic", category=CATEGORY_TRANSLATION, priority=PRIORITY_HIGH,
            title="第 1 行 · 疑似近音错听", plain_reason="御本蔵師疑为御曹司", start_ms=1000, end_ms=2000,
            row_index=0, segment_id="s1", dismissal_key="semantic:s1@h1",
        )
        ver = ReviewQueueItem(
            item_id="ver:ev1", source="verifier", category=CATEGORY_RECOGNITION, priority=PRIORITY_MEDIUM,
            title="第 1 行 · 轻声", plain_reason="置信度偏低", start_ms=1000, end_ms=2000,
            row_index=0, segment_id="s1", candidate_b_label="Qwen", candidate_b_text="御曹司",
            dismissal_key="ver:ev1@h2",
        )
        merged, extra = deduplicate_row_alerts([ver, sem], model_data)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].item_id, "semantic:s1")
        self.assertEqual(merged[0].priority, PRIORITY_HIGH)
        self.assertEqual(merged[0].candidate_b_text, "御曹司")
        self.assertIn("ver:ev1@h2", extra["semantic:s1"])
        ui = SubtitleReviewInterface()
        self.addCleanup(ui.deleteLater)
        ui._merged_repetition_dismissals = extra
        ui._selected_item = merged[0]
        with patch.object(ui.review_service, "dismiss_review_items") as dismiss:
            ui._dismiss_selected_item()
            dismiss.assert_called_once_with(("semantic:s1@h1",))
        with (
            patch.object(ui, "_selected_queue_items", return_value=merged),
            patch.object(ui.review_service, "dismiss_review_items", return_value=0) as dismiss,
        ):
            ui.dismiss_selected_queue_items()
            dismiss.assert_called_once_with(["semantic:s1@h1"], gaps=[])
        sem.priority, ver.priority = PRIORITY_MEDIUM, PRIORITY_HIGH
        self.assertEqual(deduplicate_row_alerts([ver, sem], model_data)[0][0].item_id, ver.item_id)

    def test_two_audio_packs_unlock_as_one_or_leave_everything_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media, srt = root / "two.wav", root / "two.srt"
            write_pcm16(media, _sine_pcm(20000, 8000))
            srt.write_text("1\\n00:00:00,500 --> 00:00:02,000\\n御本蔵師\\n\\n", encoding="utf-8")
            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.subtitle_path, ws.audition_media_path = str(srt), str(media)
            ws.model.update_all({
                str(i): dict(segment_id=f"s{i}", start_time=2000 * i - 1500, end_time=2000 * i,
                             original_subtitle="御本蔵師", translated_subtitle="御本藏师",
                             review_status="frozen", edit_origin="user_edited") for i in range(1, 10)
            })
            ui = SubtitleReviewInterface(workspace=ws)
            self.addCleanup(ui.deleteLater)
            queue = []
            with (
                patch.object(ui.review_service, "build_queue", return_value=queue),
                patch("app.view.subtitle_review_interface.InfoBar.success"),
                patch("app.view.subtitle_review_interface.InfoBar.warning"),
            ):
                for i in (1, 9):
                    key = f"semantic:s{i}"
                    item = ReviewQueueItem(
                        key, "semantic", CATEGORY_TRANSLATION, PRIORITY_HIGH, "近音错听", "核对原声",
                        2000 * i - 1500, 2000 * i, row_index=i - 1, segment_id=f"s{i}",
                        official_text="御本蔵師", translated_text="御本藏师", review_with_audio=True,
                        review_context_hash=review_context_hash(ws.active_project_context), dismissal_key=f"{key}@k1",
                    )
                    queue.append(item)
                    pack = export_agent_review_pack(
                        ws.model._data, [item], subtitle_path=str(srt), media_path=str(media),
                        pack_dir=root / f"pack{i}", selected_item_ids=[key],
                        session_id=ws.agent_session_id, target_language="简体中文",
                    )
                    path = pack.pack_dir / "decisions.json"
                    path.write_text(json.dumps(dict(
                        schema_version=2, batch_id=pack.batch_id, agent_name="test", audio_listened=True,
                        decisions=[dict(item_id=key, action="replace", new_original="御曹司",
                                        new_translation="豪门少爷", confidence="high", reason="听清原声")],
                    )), encoding="utf-8")
                    self.assertTrue(ui.import_agent_decisions(str(path)))

                def values():
                    return [ws.model._data[key]["original_subtitle"] for key in ("1", "9")]

                last = queue.pop()
                self.assertEqual(ui.adopt_unlockable_agent_advisories(), 0)
                self.assertEqual(values(), ["御本蔵師"] * 2)
                queue.append(last)
                self.assertEqual(ui.adopt_unlockable_agent_advisories(), 2)
                self.assertEqual(values(), ["御曹司"] * 2)
                self.assertTrue(ui.undo_last_agent_review())
                self.assertEqual(values(), ["御本蔵師"] * 2)
                self.assertEqual(len(ui._unlockable_agent_advisory_ids()), 2)

    def test_batch_unlock_protected_advisories_and_workflow_guide_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media = root / "clip.wav"
            write_pcm16(media, _sine_pcm(4000, amplitude=8000))
            srt = root / "demo.srt"
            srt.write_text("1\n00:00:00,500 --> 00:00:02,000\n御本蔵師\n\n", encoding="utf-8")

            ws = SubtitleWorkspace(model=SubtitleTableModel(""))
            ws.subtitle_path = str(srt)
            ws.audition_media_path = str(media)
            ws.model.update_all({
                "1": {
                    "segment_id": "s1", "start_time": 500, "end_time": 2000,
                    "original_subtitle": "御本蔵師", "translated_subtitle": "御本藏师",
                    "review_status": "frozen", "edit_origin": "user_edited",
                },
            })
            ui = SubtitleReviewInterface(workspace=ws)
            self.addCleanup(ui.deleteLater)
            sem_item = ReviewQueueItem(
                item_id="semantic:s1", source="semantic", category=CATEGORY_TRANSLATION, priority=PRIORITY_HIGH,
                title="第 1 行 · 疑似近音错听", plain_reason="御本蔵師应为御曹司（受保护行，裁决仅供参考）",
                start_ms=500, end_ms=2000, row_index=0, segment_id="s1",
                official_text="御本蔵師", translated_text="御本藏师",
                review_with_audio=True,
                review_context_hash=review_context_hash(ws.active_project_context),
                dismissal_key="semantic:s1@k1",
            )
            pack = export_agent_review_pack(
                ws.model._data, [sem_item], subtitle_path=str(srt), media_path=str(media),
                pack_dir=root / "pack", selected_item_ids=["semantic:s1"],
                session_id=ws.agent_session_id, target_language="简体中文",
            )
            dec_path = pack.pack_dir / "decisions.json"
            dec_path.write_text(json.dumps({
                "schema_version": 2,
                "batch_id": pack.batch_id,
                "agent_name": "antigravity",
                "audio_listened": True,
                "decisions": [{
                    "item_id": "semantic:s1", "action": "replace",
                    "new_original": "御曹司", "new_translation": "豪门少爷",
                    "confidence": "high", "reason": "音频清晰说出御曹司",
                }],
            }, ensure_ascii=False), encoding="utf-8")

            with patch.object(ui.review_service, "build_queue", return_value=[sem_item]), \
                 patch("app.view.subtitle_review_interface.InfoBar.success"), \
                 patch("app.view.subtitle_review_interface.InfoBar.warning"):
                self.assertTrue(ui.import_agent_decisions(str(dec_path)))
                # Protected row is deferred initially and 1-click unlock button lights up
                self.assertEqual(ui.model._data["1"]["original_subtitle"], "御本蔵師")
                self.assertEqual(len(ui._unlockable_agent_advisory_ids()), 1)
                self.assertFalse(ui.unlock_protected_advisories_btn.isHidden())
                self.assertIn("受保护行高把握建议", ui.guide_step2_label.text())

                # Clicking 1-click unlock applies it atomically and supports undo
                self.assertEqual(ui.adopt_unlockable_agent_advisories(), 1)
                self.assertEqual(ui.model._data["1"]["original_subtitle"], "御曹司")
                self.assertEqual(ui.model._data["1"]["translated_subtitle"], "豪门少爷")
                self.assertTrue(ui.undo_last_agent_review())
                self.assertEqual(ui.model._data["1"]["original_subtitle"], "御本蔵師")

    def test_frontend_polish_cache_alignment_unlock_summary_repetition_dismiss_and_relisten_dialog(self):
        from PyQt5.QtCore import Qt
        from app.components.row_retranscribe_dialog import (
            BatchRelistenScopeDialog,
            RELISTEN_BUCKET_ASR,
            RelistenCandidateRow,
            RowRetranscribeDialog,
        )
        from app.core.bk_asr.row_retranscriber import QWEN_FAST_MODE, RowRetranscribeResult, relisten_span_key

        # 1. Legacy multipass cache vs qwen_fast_v1 cache alignment in SubtitleReviewInterface + BatchRelistenScopeDialog
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.model.update_all({
            "1": {"segment_id": "s1", "start_time": 1000, "end_time": 2500, "original_subtitle": "古い行", "translated_subtitle": "旧行"},
            "2": {"segment_id": "s2", "start_time": 3000, "end_time": 4500, "original_subtitle": "新しい行", "translated_subtitle": "新行"},
            "3": {"segment_id": "s3", "start_time": 5000, "end_time": 14000, "original_subtitle": "長い字幕です", "translated_subtitle": "很长的字幕"},
        })
        ui = SubtitleReviewInterface(workspace=ws)
        self.addCleanup(ui.deleteLater)
        sig = ui.project_service.relisten_audio_signature(ws.audition_media_path)
        ui._persisted_relisten_audio = sig
        ui._persisted_relisten_cache = {
            f"multipass|{relisten_span_key(1000, 2500, '古い行')}": MultiPassRowResult(
                0, "1", 1000, 2500, "古い行", decode_succeeded=True, whisper_text="古い行", qwen_text="古い行"
            ),
            f"{QWEN_FAST_MODE}|{relisten_span_key(3000, 4500, '新しい行')}": MultiPassRowResult(
                1, "2", 3000, 4500, "新しい行", decode_succeeded=True, qwen_text="新しい行"
            ),
        }
        self.assertEqual(ui._cache_status_for_row(0, sig), (False, True))
        self.assertEqual(ui._cache_status_for_row(1, sig), (True, False))
        self.assertTrue(ui._has_multipass_cache(0, sig))

        scope_dlg = BatchRelistenScopeDialog(
            [
                RelistenCandidateRow(0, "1", 1000, 2500, "古い行", is_cached=False, has_legacy_cache=True, category_priorities={RELISTEN_BUCKET_ASR: PRIORITY_HIGH}),
                RelistenCandidateRow(1, "2", 3000, 4500, "新しい行", is_cached=True, category_priorities={RELISTEN_BUCKET_ASR: PRIORITY_HIGH}),
                RelistenCandidateRow(2, "3", 5000, 14000, "長い字幕です", skip_reason="超长行，优先拆句", category_priorities={RELISTEN_BUCKET_ASR: PRIORITY_HIGH}),
            ],
            initial_filter="asr",
            initial_high_only=True,
        )
        self.addCleanup(scope_dlg.deleteLater)
        self.assertEqual(scope_dlg.table.item(0, 5).text(), "有旧记录")
        self.assertEqual(scope_dlg.table.item(1, 5).text(), "千问已缓存")
        self.assertEqual(scope_dlg.table.item(2, 5).text(), "默认跳过")
        self.assertEqual(scope_dlg.selected_rows(), [0])
        self.assertIn("已默认跳过 1 行", scope_dlg.summary_label.text())
        self.assertIn("含 1 行旧记录", scope_dlg.summary_label.text())

        # 2. Workflow guide bar overlong jump button locates >=7s row
        ui._refresh_queue()
        self.assertFalse(ui.guide_jump_overlong_btn.isHidden())
        self.assertIn("1", ui.guide_jump_overlong_btn.text())
        ui._jump_to_next_overlong_row()
        self.assertIsNotNone(ui._selected_item)
        self.assertEqual(ui._selected_item.row_index, 2)
        self.assertFalse(ui.detail_split_cue_btn.isHidden())

        # 3. Unlock confirmation headline explicitly breaks down manual vs auto-frozen counts
        ws.model._data["1"]["edit_origin"] = "user_edited"
        ws.model._data["1"]["review_status"] = "frozen"
        ws.model._data["2"]["edit_origin"] = "asr"
        ws.model._data["2"]["review_status"] = "frozen"
        ui.workspace.agent_advisories = {
            "semantic:s1": {"manifest_item": {"segment_id": "s1"}, "action_label": "替换", "new_original": "新文一"},
            "semantic:s2": {"manifest_item": {"segment_id": "s2"}, "action_label": "替换", "new_original": "新文二"},
        }
        headline, detail = ui._build_unlock_confirmation_summary(["semantic:s1", "semantic:s2"])
        self.assertIn("其中 1 条为你手动修改过", headline)
        self.assertIn("1 条为自动冻结行", headline)
        self.assertIn("古い行 → 新文一", detail)
        self.assertIn("自动冻结", detail)

        # 4. Same-cause repetition clone closes together while cross-source alerts stay independent + badge shows
        ui.workspace.agent_advisories.clear()
        rep_ver = ReviewQueueItem(
            item_id="verifier:rep1", source="verifier", category=CATEGORY_RECOGNITION, priority=PRIORITY_HIGH,
            title="第 1 行 · 连续重复", plain_reason="复读片段", start_ms=1000, end_ms=2500,
            row_index=0, segment_id="s1", dismissal_key="verifier:rep1@a",
            raw_ref=SimpleNamespace(suspect_type="repetition", reason_codes=("phrase_repetition_loop",)),
        )
        rep_note = ReviewQueueItem(
            item_id="tr-note:s1", source="translation", category=CATEGORY_TRANSLATION, priority=PRIORITY_MEDIUM,
            title="第 1 行 · 译文提示", plain_reason="连续重复", start_ms=1000, end_ms=2500,
            row_index=0, segment_id="s1", dismissal_key="tr-note:s1@b",
        )
        sem_other = ReviewQueueItem(
            item_id="semantic:s1", source="semantic", category=CATEGORY_TRANSLATION, priority=PRIORITY_HIGH,
            title="第 1 行 · 语义疑点", plain_reason="近音疑点", start_ms=1000, end_ms=2500,
            row_index=0, segment_id="s1", dismissal_key="semantic:s1@c",
        )
        ws.model._data["1"]["translation_note"] = "连续重复 3 次"
        ui._all_items = [rep_ver, rep_note, sem_other]
        ui._queue_filter = "all"
        ui._populate_queue_table()
        # Same-cause repetition clone recorded ONLY for rep_ver -> rep_note
        self.assertEqual(ui._same_cause_repetition_dismissals.get("verifier:rep1"), "tr-note:s1@b")
        # Inspector headline flags that there is 1 other independent alert on row 0 (rep_ver + sem_other)
        ui._selected_item = sem_other
        ui._update_inspector(sem_other)
        self.assertIn("同行另有 1 项独立提示", ui.detail_title_label.text())
        # Dismissing rep_ver closes its same-cause rep_note clone too, but NOT sem_other
        ui._selected_item = rep_ver
        with patch.object(ui.review_service, "dismiss_review_items") as dismiss_mock:
            ui._dismiss_selected_item()
            dismiss_mock.assert_called_once_with(("verifier:rep1@a", "tr-note:s1@b"))

        # 5. RowRetranscribeDialog hides empty Whisper column in Qwen-fast mode, updates header, and filters only_diff
        with patch.object(RowRetranscribeDialog, "_start_worker"):
            res_dlg = RowRetranscribeDialog(
                "dummy.wav",
                [(0, "1", 1000, 2000, "同じ"), (1, "2", 2500, 3500, "誤字")],
                None,
                multipass_mode=True,
                auto_chinese_gloss=False,
            )
        self.addCleanup(res_dlg.deleteLater)
        res_dlg._active_run_mode = QWEN_FAST_MODE
        res_dlg._on_finished([
            RowRetranscribeResult(0, "1", 1000, 2000, "同じ", "", "同じ", "", "与原字幕一致", 1.0, False, (0,)),
            RowRetranscribeResult(1, "2", 2500, 3500, "誤字", "", "正字", "正字", "仅 Qwen3-ASR 有重听结果", 0.5, False, (1,)),
        ])
        self.assertEqual(res_dlg.table.columnCount(), 7)
        self.assertTrue(res_dlg.table.isColumnHidden(3))
        self.assertFalse(res_dlg.table.isColumnHidden(4))
        self.assertTrue(res_dlg.adopt_whisper_btn.isHidden())
        self.assertFalse(res_dlg.adopt_qwen_btn.isHidden())
        self.assertEqual(res_dlg.table.horizontalHeaderItem(6).text(), "中文参考（按需）")
        self.assertIn("有差异 1 项", res_dlg.selection_count_label.text())
        # Toggling "仅看有差异" hides identical row 0 and keeps differing row 1
        res_dlg.only_diff_checkbox.setChecked(True)
        self.assertTrue(res_dlg.table.isRowHidden(0))
        self.assertFalse(res_dlg.table.isRowHidden(1))
        # Mode change hints user to click rerun
        res_dlg.mode_selector.setCurrentIndex(1)
        self.assertIn("Whisper 补听", res_dlg.status_label.text())
        self.assertIn("重新识别", res_dlg.status_label.text())


if __name__ == "__main__":
    unittest.main()
