import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.components.FasterWhisperSettingWidget import FasterWhisperSettingWidget
from app.components.gap_review_dialog import GapReviewDialog
from app.components.hallucination_setting_group import HallucinationRecordsDialog
from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.gap_verifier import (
    GapReviewCue,
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LOW_CONFIDENCE,
)
from app.core.entities import (
    FasterWhisperModelEnum,
    LLMServiceEnum,
    SubtitleConfig,
    SubtitleTask,
    TranslatorServiceEnum,
)
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.task_factory import TaskFactory
from app.core.utils.faster_whisper_runtime import ProgramInfo
from app.view.subtitle_interface import (
    PromptDialog,
    SubtitleInterface,
    format_structured_prompt,
    parse_structured_prompt,
)


def _program_info(flags: str) -> ProgramInfo:
    return ProgramInfo(
        path="faster-whisper-xxl.exe",
        release="r245.4",
        fingerprint="test-fp",
        help_text=flags,
    )


class FasterWhisperSpeechnormTests(unittest.TestCase):
    def _make_asr(self, audio_path: str, help_text: str, *, ff_speechnorm: bool):
        info = _program_info(help_text)
        with (
            patch("app.core.bk_asr.faster_whisper.resolve_program", return_value="faster-whisper-xxl.exe"),
            patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=info),
        ):
            return FasterWhisperASR(
                audio_path=audio_path,
                faster_whisper_program="faster-whisper-xxl.exe",
                whisper_model="large-v3-turbo",
                model_dir="",
                language="ja",
                device="cuda",
                ff_speechnorm=ff_speechnorm,
            )

    def test_speechnorm_flag_and_cache_key_behavior(self):
        flags = "--vad_method --word_timestamps --output_format [{srt,json}] --ff_speechnorm --ff_vocal_extract --condition_on_previous_text"
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "sample.wav"
            audio.write_bytes(b"RIFF0000WAVEfmt ")
            asr_off = self._make_asr(str(audio), flags, ff_speechnorm=False)
            asr_on = self._make_asr(str(audio), flags, ff_speechnorm=True)

            cmd_off = asr_off._build_command(str(audio))
            cmd_on = asr_on._build_command(str(audio))
            self.assertNotIn("--ff_speechnorm", cmd_off)
            self.assertIn("--ff_speechnorm", cmd_on)
            self.assertNotIn("--ff_speechnorm", asr_on._build_command(str(audio), gap_review=True))
            self.assertNotIn("--ff_speechnorm", asr_on._build_command(str(audio), repair_model="large-v3"))
            self.assertNotEqual(asr_off._get_key(), asr_on._get_key())

    def test_speechnorm_raises_when_program_does_not_support_flag(self):
        flags = "--vad_method --output_format srt"
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "sample.wav"
            audio.write_bytes(b"RIFF0000WAVEfmt ")
            asr = self._make_asr(str(audio), flags, ff_speechnorm=True)
            with self.assertRaisesRegex(ValueError, "轻声对白增强"):
                asr._build_command(str(audio))

    def test_task_factory_wires_ff_speechnorm_config(self):
        old_val = cfg.faster_whisper_ff_speechnorm.value
        with patch.object(QConfig, "save"):
            try:
                cfg.set(cfg.faster_whisper_ff_speechnorm, True, save=False)
                task = TaskFactory.create_transcribe_task("demo.mp4")
                self.assertTrue(task.transcribe_config.faster_whisper_ff_speechnorm)
            finally:
                cfg.set(cfg.faster_whisper_ff_speechnorm, old_val, save=False)


class _CfgIsolatedTestCase(unittest.TestCase):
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
        for widget in reversed(self._widgets):
            if not sip.isdeleted(widget):
                widget.close()
        self.app.processEvents()
        for item, value in self._original_cfg:
            if item.value != value:
                cfg.set(item, value, save=False)
        self._save_patch.stop()


class FasterWhisperSettingsUITests(_CfgIsolatedTestCase):
    def test_vocal_separation_mode_syncs_bidirectionally(self):
        widget = FasterWhisperSettingWidget()
        self._widgets.append(widget)

        widget.vocal_separation_card.setCurrentIndex(0)
        self.assertFalse(cfg.faster_whisper_ff_mdx_kim2.value)

        widget.vocal_separation_card.setCurrentIndex(1)
        self.assertTrue(cfg.faster_whisper_ff_mdx_kim2.value)
        self.assertTrue(cfg.faster_whisper_preserve_source_audio.value)

        widget.vocal_separation_card.setCurrentIndex(2)
        self.assertTrue(cfg.faster_whisper_ff_mdx_kim2.value)
        self.assertFalse(cfg.faster_whisper_preserve_source_audio.value)

        # Reverse sync from config changes
        cfg.set(cfg.faster_whisper_ff_mdx_kim2, False, save=False)
        self.assertEqual(widget.vocal_separation_card.comboBox.currentIndex(), 0)
        cfg.set(cfg.faster_whisper_preserve_source_audio, True, save=False)
        cfg.set(cfg.faster_whisper_ff_mdx_kim2, True, save=False)
        self.assertEqual(widget.vocal_separation_card.comboBox.currentIndex(), 1)

    def test_quiet_dialogue_preset_applies_settings_and_resets_to_custom_on_edit(self):
        with tempfile.TemporaryDirectory() as model_dir:
            model_bin = Path(model_dir) / "faster-whisper-large-v3-turbo" / "model.bin"
            model_bin.parent.mkdir(parents=True, exist_ok=True)
            model_bin.write_bytes(b"ok")

            with patch("app.components.FasterWhisperSettingWidget.MODEL_PATH", Path(model_dir)):
                widget = FasterWhisperSettingWidget()
                self._widgets.append(widget)

                cfg.set(cfg.faster_whisper_ff_mdx_kim2, True, save=False)
                cfg.set(cfg.faster_whisper_ff_speechnorm, False, save=False)
                cfg.set(cfg.faster_whisper_preset, "轻声对白", save=False)

                self.assertEqual(cfg.faster_whisper_model.value, FasterWhisperModelEnum.LARGE_V3_TURBO)
                self.assertAlmostEqual(cfg.faster_whisper_vad_threshold.value, 0.25)
                self.assertFalse(cfg.faster_whisper_ff_mdx_kim2.value)
                self.assertTrue(cfg.faster_whisper_ff_speechnorm.value)
                self.assertEqual(widget.vocal_separation_card.comboBox.currentIndex(), 0)

                # Modifying speechnorm switches preset back to 自定义
                cfg.set(cfg.faster_whisper_ff_speechnorm, False, save=False)
                self.assertEqual(cfg.faster_whisper_preset.value, "自定义")

                # Re-apply then switch vocal separation mode -> 自定义
                cfg.set(cfg.faster_whisper_preset, "轻声对白", save=False)
                self.assertEqual(cfg.faster_whisper_preset.value, "轻声对白")
                widget.vocal_separation_card.setCurrentIndex(1)
                self.assertEqual(cfg.faster_whisper_preset.value, "自定义")


class HallucinationAuditUITests(_CfgIsolatedTestCase):
    def test_records_dialog_displays_new_reasons_verification_and_refined_boundaries(self):
        parent = QWidget()
        parent.resize(1000, 700)
        self._widgets.append(parent)
        reports = [
            {
                "created_at": "2026-11-24T01:00:00+08:00",
                "source": "demo.mp4",
                "strength": "均衡",
                "status": "checked",
                "removed_cues": 2,
                "repaired_regions": 1,
                "unresolved_repetitions": 0,
                "refined_boundaries": 5,
                "rule_version": "v4",
                "refiner_version": "ja-boundary-v1",
                "phrase_versions": {"ja": "2026-11"},
                "settings": {"diagnostics": True, "anomaly_threshold": 4.0, "low_probability": 0.4},
                "decisions": [
                    {
                        "decision": "filtered",
                        "start_ms": 12000,
                        "end_ms": 14500,
                        "text": "ご視聴ありがとうございました",
                        "reason": "known_phrase_unconfirmed_on_retry",
                        "matched_cues": 1,
                        "unmatched_cues": 0,
                        "replacement_cues": 0,
                        "evidence": {
                            "known_phrase": True,
                            "verification_confirmed": False,
                            "verification_text": "",
                            "timing_score": 3.5,
                            "total_score": 4.7,
                        },
                    },
                    {
                        "decision": "filtered",
                        "start_ms": 20000,
                        "end_ms": 25000,
                        "text": "ああああああ",
                        "reason": "collapsed_kana_alignment",
                        "matched_cues": 1,
                        "unmatched_cues": 0,
                        "replacement_cues": 0,
                        "evidence": {},
                    },
                ],
            }
        ]
        dialog = HallucinationRecordsDialog(parent, reports=reports)
        self._widgets.append(dialog)

        self.assertIn("断句边界重整 5 处", dialog.summary.text())
        self.assertEqual(dialog.table.item(0, 3).text(), "可疑套话经二次复查未证实，已过滤")
        self.assertEqual(dialog.table.item(1, 3).text(), "日语单假名坍缩重复且词级时间异常")
        details = dialog.details.toPlainText()
        self.assertIn("二次复查结果：未证实", details)
        self.assertIn("断句重整：ja-boundary-v1", details)


class GapReviewDialogUpgradeTests(_CfgIsolatedTestCase):
    def _create_dialog(self, subtitles, cues):
        parent = QWidget()
        parent.resize(1000, 700)
        self._widgets.append(parent)
        with patch("app.components.gap_review_dialog.GapReviewThread.start", lambda self: None):
            dialog = GapReviewDialog("dummy.mp4", subtitles, None, parent)
        self._widgets.append(dialog)
        dialog._show_rows(cues)
        return dialog

    def test_context_panel_and_one_click_decoder_adopt_and_clear(self):
        subtitles = [
            ASRDataSeg("今日はありがとう", 10000, 12000, translated_text="今天谢谢你"),
            ASRDataSeg("もうすぐ始まるよ", 20000, 22000, translated_text="马上就开始了"),
        ]
        cues = [
            GapReviewCue(
                14000,
                16500,
                whisper="ちょっと待って",
                qwen="ちょっとだけ待って",
                reason="两模型文本不一致",
                suggested="",
                tier=TIER_DISPUTED,
                signals={"rms_db": -26.5, "quality_score": 0.9},
            ),
            GapReviewCue(
                25000,
                27000,
                whisper="本当？",
                qwen="本当？",
                reason="两模型读音相符",
                suggested="本当？",
                tier=TIER_AGREED,
            ),
        ]
        dialog = self._create_dialog(subtitles, cues)
        self.addCleanup(lambda: dialog.done(0))

        self.assertEqual(dialog.table.currentRow(), 0)
        self.assertIn("今日はありがとう", dialog.context_prev_label.text())
        self.assertIn("今天谢谢你", dialog.context_prev_label.text())
        self.assertIn("もうすぐ始まるよ", dialog.context_next_label.text())
        self.assertIn("音量 -26.5 dB", dialog.table.item(0, 3).text())
        self.assertTrue(dialog.adopt_whisper_btn.isEnabled())
        self.assertTrue(dialog.adopt_qwen_btn.isEnabled())

        # Click adopt Qwen -> populates text, checks row, updates apply button counts
        dialog.adopt_qwen_btn.click()
        self.assertEqual(dialog.table.item(0, 2).text(), "ちょっとだけ待って")
        self.assertEqual(dialog.table.item(0, 0).checkState(), Qt.Checked)
        self.assertIn("(1)", dialog.apply.text())
        self.assertIn("(1)", dialog.apply_and_translate.text())

        # Click adopt Whisper -> replaces text and stays checked
        dialog.adopt_whisper_btn.click()
        self.assertEqual(dialog.table.item(0, 2).text(), "ちょっと待って")
        self.assertEqual(dialog.table.item(0, 0).checkState(), Qt.Checked)

        # Clear row -> empties text and unchecks row
        dialog.clear_row_btn.click()
        self.assertEqual(dialog.table.item(0, 2).text(), "")
        self.assertEqual(dialog.table.item(0, 0).checkState(), Qt.Unchecked)
        self.assertNotIn("(1)", dialog.apply.text())

    def test_preview_args_boost_and_context_padding_and_accept_flags(self):
        cue = GapReviewCue(10000, 12000, whisper="テスト", reason="两模型读音相符", suggested="テスト", tier=TIER_AGREED)
        dialog = self._create_dialog([], [cue])
        self.addCleanup(lambda: dialog.done(0))

        args_default = dialog._build_preview_args(cue)
        self.assertIn("-af", args_default)
        self.assertIn("speechnorm=e=6:r=0.0001:l=1", args_default)
        self.assertEqual(args_default[args_default.index("-ss") + 1], "9.650")

        dialog.boost_audio.setChecked(False)
        dialog.context_preview.setChecked(True)
        args_ctx = dialog._build_preview_args(cue)
        self.assertNotIn("-af", args_ctx)
        self.assertEqual(args_ctx[args_ctx.index("-ss") + 1], "8.500")
        self.assertEqual(args_ctx[args_ctx.index("-t") + 1], "5.000")

        with patch.object(dialog, "accept"):
            dialog._accept_only()
            self.assertFalse(dialog.translate_after_accept)
            dialog._accept_and_translate()
            self.assertTrue(dialog.translate_after_accept)


class PromptDialogTests(_CfgIsolatedTestCase):
    def test_structured_prompt_parse_format_and_dialog_round_trip(self):
        # The global quick editor now persists a structured template as well as QConfig.
        template_dir = tempfile.TemporaryDirectory()
        self.addCleanup(template_dir.cleanup)
        patcher = patch("app.core.subtitle_processor.translation_context.APPDATA_PATH", Path(template_dir.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        formatted = format_structured_prompt("背景描述", "黒田 -> 黑田同学", "保持口语")
        self.assertEqual(
            parse_structured_prompt(formatted),
            ("背景描述", "黒田 -> 黑田同学", "保持口语"),
        )
        # Legacy unstructured prose goes to background
        self.assertEqual(parse_structured_prompt("这是一段旧版纯文本提示"), ("这是一段旧版纯文本提示", "", ""))
        # Legacy glossary-only mapping lines go to glossary
        self.assertEqual(
            parse_structured_prompt("破滅の刃 -> 破灭之刃\n全巻 = 全套"),
            ("", "破滅の刃 -> 破灭之刃\n全巻 = 全套", ""),
        )

        cfg.set(cfg.custom_prompt_text, formatted, save=False)
        parent = QWidget()
        self._widgets.append(parent)
        dialog = PromptDialog(parent)
        self._widgets.append(dialog)
        self.assertEqual(dialog.background_edit.toPlainText(), "背景描述")
        self.assertEqual(dialog.glossary_edit.toPlainText(), "黒田 -> 黑田同学")
        self.assertEqual(dialog.style_edit.toPlainText(), "保持口语")

        dialog.glossary_edit.setPlainText("黒田 -> 黑田\n全巻 -> 全套")
        dialog.save_prompt()
        self.assertIn("全巻 -> 全套", cfg.custom_prompt_text.value)

        dialog._clear_all()
        dialog.save_prompt()
        self.assertEqual(cfg.custom_prompt_text.value, "")


class SubtitleInterfaceUpgradeTests(_CfgIsolatedTestCase):
    def _make_interface_with_sample_rows(self):
        widget = SubtitleInterface()
        self._widgets.append(widget)
        widget.subtitle_path = "sample.srt"
        widget.model._data = {
            "1": {
                "start_time": 1000,
                "end_time": 2500,
                "original_subtitle": "おはよう",
                "translated_subtitle": "早安",
                "segment_id": "seg-1",
            },
            "2": {
                "start_time": 3000,
                "end_time": 5000,
                "original_subtitle": "前回持ってたの？",
                "corrected_text": "全巻持ってるの？",
                "translated_subtitle": "失礼了",
                "translation_note": "译文疑似串句",
                "segment_id": "seg-2",
            },
            "3": {
                "start_time": 6000,
                "end_time": 8000,
                "original_subtitle": "ちょっと待って",
                "translated_subtitle": "",
                "source_gap_id": "gap-3",
                "segment_id": "seg-3",
            },
            "4": {
                "start_time": 9000,
                "end_time": 11000,
                "original_subtitle": "ありがとう",
                "translated_subtitle": "谢谢",
                "segment_id": "seg-4",
            },
        }
        widget.model.layoutChanged.emit()
        return widget

    def test_review_bar_filtering_highlights_and_row_detail_card(self):
        widget = self._make_interface_with_sample_rows()
        self.assertIs(widget.subtitle_table.model(), widget.model)
        self.assertFalse(widget.review_bar.isHidden())

        # Check BackgroundRole highlights
        self.assertIsNotNone(widget.model.data(widget.model.index(1, 2), Qt.BackgroundRole))
        self.assertIsNotNone(widget.model.data(widget.model.index(1, 3), Qt.BackgroundRole))
        self.assertIsNotNone(widget.model.data(widget.model.index(2, 3), Qt.BackgroundRole))
        self.assertIsNone(widget.model.data(widget.model.index(0, 2), Qt.BackgroundRole))

        # Filter to flagged rows only
        widget._set_review_filter("flagged")
        self.assertTrue(widget.subtitle_table.isRowHidden(0))
        self.assertFalse(widget.subtitle_table.isRowHidden(1))
        self.assertTrue(widget.subtitle_table.isRowHidden(2))

        # Filter to untranslated rows only
        widget._set_review_filter("untranslated")
        self.assertTrue(widget.subtitle_table.isRowHidden(1))
        self.assertFalse(widget.subtitle_table.isRowHidden(2))

        # Back to all & select row 1 -> detail card displays both correction and note
        widget._set_review_filter("all")
        widget.subtitle_table.setCurrentIndex(widget.model.index(1, 3))
        self.assertFalse(widget.row_detail_card.isHidden())
        self.assertIn("全巻持ってるの？", widget.row_detail_label.text())
        self.assertIn("译文疑似串句", widget.row_detail_label.text())

    def test_adopt_clear_insert_delete_and_merge_preserve_ids(self):
        widget = self._make_interface_with_sample_rows()

        widget.adopt_all_corrected_rows()
        self.assertEqual(widget.model._data["2"]["original_subtitle"], "全巻持ってるの？")
        self.assertNotIn("corrected_text", widget.model._data["2"])

        widget.clear_review_notes_rows([1])
        self.assertNotIn("translation_note", widget.model._data["2"])

        widget.insert_row_below(0)
        self.assertEqual(widget.model.rowCount(), 5)
        self.assertEqual(widget.model._data["2"]["original_subtitle"], "")
        self.assertEqual(widget.model._data["2"]["start_time"], 2500)
        self.assertEqual(widget.model._data["2"]["end_time"], 3000)

        widget.delete_selected_rows([1])
        self.assertEqual(widget.model.rowCount(), 4)

        widget.merge_selected_rows([2, 3])
        self.assertEqual(widget.model.rowCount(), 3)
        self.assertEqual(widget.model._data["3"].get("source_gap_id"), "gap-3")
        merged_sid = widget.model._data["3"].get("segment_id", "")
        self.assertTrue(merged_sid.startswith("seg-"))
        self.assertNotIn(merged_sid, ("seg-3", "seg-4"))
        self.assertEqual(widget.model._data["3"].get("review_status"), "pending")

    def test_retranslate_selected_rows_passes_context_and_updates_only_selected(self):
        cfg.set(cfg.needs_remove_punctuation, False, save=False)
        widget = self._make_interface_with_sample_rows()
        cfg.set(cfg.translator_service, TranslatorServiceEnum.OPENAI, save=False)
        cfg.set(cfg.llm_service, LLMServiceEnum.OPENAI, save=False)
        cfg.set(cfg.openai_api_base, "http://localhost:8000/v1", save=False)
        cfg.set(cfg.openai_api_key, "test-key", save=False)
        cfg.set(cfg.openai_model, "sakura-14b", save=False)

        calls = []

        def fake_single(self_tr, source, before, after):
            calls.append((source, list(before), list(after)))
            return "你有全套吗？"

        with (
            patch.object(OpenAITranslator, "_init_client"),
            patch.object(OpenAITranslator, "_translate_single", fake_single),
        ):
            widget.retranslate_selected_rows([1])
            self.assertIsNotNone(widget.retranslate_thread)
            self.assertTrue(widget.retranslate_thread.wait(5000))
            self.app.processEvents()

        self.assertEqual(len(calls), 1)
        source, before, after = calls[0]
        # Uses corrected_text as source and 2-line surrounding context
        self.assertEqual(source, "全巻持ってるの？")
        self.assertEqual(before, ["おはよう"])
        self.assertEqual(after, ["ちょっと待って", "ありがとう"])
        self.assertEqual(widget.model._data["2"]["translated_subtitle"], "你有全套吗？")
        self.assertNotIn("translation_note", widget.model._data["2"])
        # Other rows untouched
        self.assertEqual(widget.model._data["1"]["translated_subtitle"], "早安")
        self.assertEqual(widget.model._data["3"]["translated_subtitle"], "")
        self.assertFalse(widget.is_processing)

    def test_review_speech_gaps_triggers_retranslate_only_when_translate_after_accept_is_true(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "clip.mp4"
            media.write_bytes(b"video")
            srt = Path(tmp) / "clip.srt"
            srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nおはよう\n", encoding="utf-8")

            for translate_flag, expected_called in ((False, False), (True, True)):
                with self.subTest(translate_after_accept=translate_flag):
                    widget = SubtitleInterface()
                    self._widgets.append(widget)
                    widget.load_subtitle_file(str(srt))
                    widget.task = SubtitleTask(
                        subtitle_path=str(srt),
                        video_path=str(media),
                        subtitle_config=SubtitleConfig(),
                    )
                    added = ASRDataSeg("追加の台詞", 3000, 4500, segment_id="seg-new", source_gap_id="gap-new")
                    fake_dialog = MagicMock()
                    fake_dialog.exec_.return_value = 1
                    fake_dialog.selected_cues.return_value = [added]
                    fake_dialog.gap_records.return_value = []
                    fake_dialog.translate_after_accept = translate_flag

                    with (
                        patch("app.components.gap_review_dialog.GapReviewDialog", return_value=fake_dialog),
                        patch.object(widget, "retranslate_selected_rows") as retranslate_mock,
                    ):
                        widget.review_speech_gaps()

                    self.assertEqual(widget.model.rowCount(), 2)
                    if expected_called:
                        retranslate_mock.assert_called_once_with([1])
                    else:
                        retranslate_mock.assert_not_called()

    def test_optimize_tooltip_updates_live_when_translator_service_changes(self):
        cfg.set(cfg.need_translate, False, save=False)
        cfg.set(cfg.translator_service, TranslatorServiceEnum.OPENAI, save=False)
        widget = SubtitleInterface()
        self._widgets.append(widget)
        cfg.set(cfg.need_translate, True, save=False)
        self.assertTrue(widget.translate_button.isChecked())
        self.assertTrue(widget.target_language_button.isEnabled())
        self.assertFalse(widget.optimize_button.isEnabled())
        self.assertIn("已内置同音词与专名校对", widget.optimize_button.toolTip())

        cfg.set(cfg.translator_service, TranslatorServiceEnum.GOOGLE, save=False)
        self.assertEqual(widget.optimize_button.toolTip(), "使用大模型单独校正字幕原文")
        cfg.set(cfg.need_translate, False, save=False)
        self.assertFalse(widget.translate_button.isChecked())
        self.assertFalse(widget.target_language_button.isEnabled())
        self.assertTrue(widget.optimize_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
