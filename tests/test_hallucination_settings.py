import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from qt_test_support import application as qt_application
os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(ROOT / "runtime/Lib/site-packages/PyQt5/Qt5/plugins"))

import test_hallucination_filter as fixtures
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.hallucination_phrases import load_phrase_catalog
from app.core.bk_asr.hallucination_settings import FILTER_PRESETS, HallucinationConfig
from app.core.bk_asr.hallucination_audit import load_reports, write_report


class FilterSettingsTests(unittest.TestCase):
    def test_configurable_gap_can_catch_a_previous_boundary_case(self):
        items = [fixtures.evidence(text="前の台詞", start=1, end=2.4, anomalous=False),
                 fixtures.evidence(start=4, end=12),
                 fixtures.evidence(text="後の台詞", start=13.6, end=15.6, anomalous=False)]
        segments = [fixtures.cue(item) for item in items]
        self.assertEqual(filter_hallucinations(segments, items)[0], segments)
        kept, _ = filter_hallucinations(segments, items, {"gap_seconds": 1.5}, verify_phrase=lambda *_: [])
        self.assertEqual(kept, [segments[0], segments[2]])

    def test_tail_relaxation_uses_file_duration_and_still_requires_evidence(self):
        items = [fixtures.evidence(text="前の台詞", start=8, end=10, anomalous=False),
                 fixtures.evidence(start=10.5, end=18.5),
                 fixtures.evidence(text="後の台詞", start=20, end=22, anomalous=False)]
        segments = [fixtures.cue(item) for item in items]
        config = HallucinationConfig(tail_relaxation=True)
        for duration, removed_count in ((None, 0), (300, 0), (60, 1)):
            with self.subTest(duration=duration):
                kept, removed = filter_hallucinations(segments, items, config, duration=duration, verify_phrase=lambda *_: [])
                self.assertEqual(len(removed), removed_count)
        normal = fixtures.evidence(start=10.5, end=12.5, anomalous=False)
        items[1] = normal
        segments[1] = fixtures.cue(normal)
        self.assertEqual(filter_hallucinations(segments, items, config, duration=60)[0], segments)

    def test_known_only_applies_to_all_rejection_paths(self):
        unknown = fixtures.evidence(text="未知の作り話", no_speech_prob=.99, avg_logprob=-1.5)
        segment = fixtures.cue(unknown)
        self.assertEqual(filter_hallucinations([segment], [unknown], {"known_only": True}), ([segment], []))
        self.assertEqual(filter_hallucinations([segment], [unknown])[0], [])

    def test_low_probability_and_score_thresholds_actually_change_decisions(self):
        item = fixtures.evidence(text="未登録の文章")
        for word in item["words"]:
            word["probability"] = .18
        segment = fixtures.cue(item)
        self.assertEqual(filter_hallucinations([segment], [item])[0], [segment])
        self.assertEqual(filter_hallucinations([segment], [item], {"low_probability": .2})[0], [])
        self.assertEqual(filter_hallucinations([segment], [item], {
            "low_probability": .2, "anomaly_threshold": 20})[0], [segment])

    def test_diagnostics_explain_both_removed_and_preserved_candidates(self):
        items = [fixtures.evidence(start=3, end=5, anomalous=False), fixtures.evidence(start=10, end=18)]
        decisions = []
        filter_hallucinations([fixtures.cue(item) for item in items], items,
                             {"diagnostics": True}, duration=100, decisions=decisions, verify_phrase=lambda *_: [])
        self.assertEqual([item["decision"] for item in decisions], ["kept", "filtered"])
        self.assertEqual(decisions[0]["reason"], "normal_alignment")
        for key in ("timing_score", "low_probability_fraction", "gap_before_seconds", "gap_after_seconds",
                    "no_speech_probability", "in_tail", "previous_candidate", "known_phrase"):
            self.assertIn(key, decisions[1]["evidence"])

    def test_unmatched_cue_is_reported_as_preserved(self):
        item = fixtures.evidence()
        shifted = fixtures.cue(item)
        shifted.start_time = 5000
        decisions = []
        kept, removed = filter_hallucinations([shifted], [item], decisions=decisions, verify_phrase=lambda *_: [])
        self.assertEqual(kept, [shifted])
        self.assertFalse(removed)
        self.assertEqual(decisions[0]["reason"], "cue_mapping_mismatch")

    def test_cue_mapping_accepts_small_padding_and_reports_partial_filtering(self):
        item = fixtures.evidence(text=fixtures.THANKS * 2)
        padded = ASRDataSeg(fixtures.THANKS, 9920, 14000)
        mismatched = ASRDataSeg(fixtures.THANKS, 14000, 18200)
        decisions = []
        kept, removed = filter_hallucinations([padded, mismatched], [item], decisions=decisions, verify_phrase=lambda *_: [])
        self.assertEqual(kept, [mismatched])
        self.assertEqual([row["start_ms"] for row in removed], [9920])
        self.assertEqual(decisions[0]["decision"], "partially_filtered")
        self.assertEqual(decisions[0]["unmatched_cues"], 1)

    def test_repetition_and_compression_do_not_delete_normally_aligned_speech(self):
        items = [fixtures.evidence(start=3 + i * 3, end=5 + i * 3, anomalous=False,
                                   compression_ratio=8) for i in range(3)]
        segments = [fixtures.cue(item) for item in items]
        self.assertEqual(filter_hallucinations(segments, items, {"supplementary_signals": True}), (segments, []))

    def test_weighted_repeat_preserves_spoken_prefix_and_filters_collapsed_tail(self):
        normal = (420, 360, 120, 100, 80)
        cues, item = fixtures.repeated_phrase(("お", "ね", "が", "い", "します"), [normal] * 3 + [
            (200, 180, 0, 0, 0), (0, 20, 280, 260, 0), (0, 0, 0, 0, 0), (420, 0, 1180, 6100, 0),
        ])
        self.assertEqual(filter_hallucinations(cues, [item], FILTER_PRESETS["保守"]), (cues, []))
        recovered = ASRDataSeg("復元した台詞", cues[3].start_time, cues[-1].end_time)
        for name in ("均衡", "积极"):
            with self.subTest(profile=name):
                decisions = []
                kept, removed = filter_hallucinations(
                    cues, [item], FILTER_PRESETS[name], decisions=decisions,
                    retranscribe=lambda start, end: [recovered],
                )
                visible = [cue for cue in kept if cue.start_time < cue.end_time]
                self.assertEqual(visible[:3], cues[:3])
                self.assertEqual([cue.text for cue in visible[3:]], [recovered.text])
                self.assertEqual(len(removed), 3)
                self.assertEqual(decisions[0]["matched_cues"], len(removed))
                evidence = decisions[0]["evidence"]
                self.assertGreaterEqual(evidence["anomalous_repetitions"], 2)
                self.assertGreater(evidence["repetition_score"], 0.5)
        for restriction in ({"known_only": True}, {"repeat_min_count": 8}):
            config = {**FILTER_PRESETS["均衡"], **restriction}
            self.assertEqual(filter_hallucinations(cues, [item], config), (cues, []))

    def test_weighted_repeat_filters_a_loop_split_across_subtitle_cues(self):
        repetitions, item = fixtures.repeated_phrase(("ご", "め", "んな", "さい"), [
            (0, 60, 80, 0), (480, 260, 140, 220), (860, 380, 240, 0),
            (1140, 1760, 100, 240), (1440, 440, 20, 780), (1020, 13000, 0, 0),
        ])
        cues = [ASRDataSeg("ごめんなさい…" * 3 + "ごめ", 10000, 16020),
                ASRDataSeg("んなさい…" + "ごめんなさい…" * 2, 16020, repetitions[-1].end_time)]
        kept, removed = filter_hallucinations(
            cues, [item], FILTER_PRESETS["均衡"],
            retranscribe=lambda start, end: [ASRDataSeg("復元した台詞", start + 120, end - 120)],
        )
        self.assertEqual([cue.text for cue in kept], ["復元した台詞"])
        self.assertEqual([row["text"] for row in removed], [cue.text for cue in cues])
        self.assertEqual(removed[0]["reason"], "repetition_with_anomalous_alignment")

    def test_weighted_repeat_keeps_dialogue_with_one_alignment_error(self):
        normal = (300, 200, 200, 200)
        cues, item = fixtures.repeated_phrase(("ご", "め", "んな", "さい"), [normal] * 6 + [(0, 0, 100, 120)])
        self.assertEqual(filter_hallucinations(cues, [item], FILTER_PRESETS["积极"]), (cues, []))

    def test_repair_splits_mixed_cue_and_handles_a_truncated_last_repetition(self):
        _, item = fixtures.repeated_phrase(("ご", "め", "んな", "さい"), [
            (0, 0, 100, 120), (300, 200, 200, 200), (0, 0, 100, 120),
        ])
        prefix = {"word": "前の台詞。", "start": 9, "end": 10, "probability": .99}
        for tail, expected in (("後の台詞。", ["前の台詞。", "復元した台詞", "後の台詞。"]),
                               ("ごめ", ["前の台詞。", "復元した台詞"])):
            with self.subTest(tail=tail):
                suffix = {"word": tail, "start": item["end"], "end": item["end"] + 1, "probability": .99}
                mixed = {**item, "start": 9, "end": suffix["end"], "compression_ratio": 1.2,
                         "text": prefix["word"] + item["text"] + tail,
                         "words": [prefix, *item["words"], suffix]}
                kept, _ = filter_hallucinations(
                    [fixtures.cue(mixed)], [mixed], FILTER_PRESETS["均衡"],
                    retranscribe=lambda start, end: [ASRDataSeg("復元した台詞", start, end)],
                )
                self.assertEqual([cue.text for cue in kept], expected)
                self.assertEqual((kept[0].start_time, kept[0].end_time), (9000, 10000))

    def test_repair_preserves_uncovered_intact_repetitions(self):
        normal, broken = (300, 200, 200, 200), (0, 0, 100, 120)
        cues, item = fixtures.repeated_phrase(("ご", "め", "んな", "さい"),
                                              [normal, broken, normal, broken, normal])
        recovered = [ASRDataSeg("復元した台詞", cues[i].start_time, cues[i].end_time) for i in (1, 3)]
        kept, removed = filter_hallucinations(
            cues, [item], FILTER_PRESETS["均衡"], retranscribe=lambda start, end: recovered,
        )
        self.assertEqual(kept[::2], cues[::2])
        self.assertEqual(len(removed), 2)

    def test_compression_is_an_additional_score_not_a_standalone_rejection(self):
        item = fixtures.evidence(text="未登録の文章", start=5, end=10.6, compression_ratio=5)
        item["words"] = [{"word": "あ", "start": 5, "end": 9.6, "probability": .05},
                         {"word": "い", "start": 9.6, "end": 10.1, "probability": .05},
                         {"word": "う", "start": 10.1, "end": 10.6, "probability": .05}]
        segment = fixtures.cue(item)
        self.assertEqual(filter_hallucinations([segment], [item])[0], [segment])
        self.assertEqual(filter_hallucinations([segment], [item], {"supplementary_signals": True})[0], [])

    def test_japanese_weight_is_limited_to_japanese(self):
        item = fixtures.evidence(text="未登録の文章", start=5, end=12)
        item["words"] = [{"word": "あ", "start": 5, "end": 11, "probability": .05},
                         {"word": "い", "start": 11, "end": 11.5, "probability": .05},
                         {"word": "う", "start": 11.5, "end": 12, "probability": .05}]
        segment = fixtures.cue(item)
        config = {"japanese_timing_boost": True, "anomaly_threshold": 4.5}
        self.assertEqual(filter_hallucinations([segment], [item], config, language="ja")[0], [])
        self.assertEqual(filter_hallucinations([segment], [item], config, language="en")[0], [segment])

    def test_conservative_profile_retains_recorded_regression_results(self):
        for folder, filename, expected in (("before", "reported-11m-13m.srt", 2), ("large-v1", "audio.srt", 1)):
            with self.subTest(model=folder):
                path = ROOT / "benchmarks/hallucination-fix" / folder / filename
                if not path.exists():
                    self.skipTest("Recorded local sample not present")
                data = ASRData.from_subtitle_file(str(path))
                metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
                kept, _ = filter_hallucinations(data.segments, metadata["segments"], FILTER_PRESETS["保守"],
                                               language="ja", duration=120, verify_phrase=lambda *_: [])
                self.assertEqual(sum(s.end_time > s.start_time for s in kept), expected)

    def test_catalog_is_language_specific_and_content_edits_invalidate_its_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ja.json"
            path.write_text(json.dumps({"version": 1, "phrases": ["追加の套話"]}), encoding="utf-8")
            (Path(directory) / "en.json").write_text(json.dumps({"version": 1, "phrases": ["other phrase"]}), encoding="utf-8")
            old = load_phrase_catalog("ja", directory)
            self.assertTrue(old.matches("追加の套話。"))
            self.assertFalse(old.matches("other phrase"))
            path.write_text(json.dumps({"version": 1, "phrases": ["追加の套話", "別の文章"]}), encoding="utf-8")
            new = load_phrase_catalog("ja", directory)
            self.assertNotEqual(old.fingerprint, new.fingerprint)
            self.assertFalse(old.matches("別の文章"))
            self.assertTrue(new.matches("別の文章"))

    def test_audit_is_persisted_and_bad_neighbor_file_does_not_break_viewer(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "_staging") as directory:
            report = {"source": "日语视频.mp4", "decisions": [], "removed_cues": 2}
            write_report(Path(directory) / "valid.json", report)
            (Path(directory) / "bad.json").write_text("incomplete", encoding="utf-8")
            self.assertEqual(load_reports(directory), [report])
            self.assertFalse(list(Path(directory).glob("*.tmp")))


class SettingsUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        from qfluentwidgets.common.config import QConfig
        from app.common.config import cfg
        self.cfg = cfg
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        self.original = [(item, item.value) for item in items if hasattr(item, "serialize") and hasattr(item, "value")]
        self.save = patch.object(QConfig, "save")
        self.save.start()
        self.widgets = []

    def tearDown(self):
        from PyQt5 import sip
        for widget in reversed(self.widgets):
            sip.delete(widget)
        for item, value in self.original:
            item.value = value
        self.save.stop()

    def group(self):
        from app.components.hallucination_setting_group import HallucinationSettingGroup
        widget = HallucinationSettingGroup()
        self.widgets.append(widget)
        return widget

    def test_profiles_custom_values_and_reset_do_not_change_the_model(self):
        widget = self.group()
        cfg = self.cfg
        model = cfg.faster_whisper_model.value
        cfg.set(cfg.hallucination_strength, "积极")
        self.assertEqual(cfg.hallucination_gap_seconds.value, 1.0)
        self.assertTrue(cfg.hallucination_tail_relaxation.value)
        cfg.set(cfg.hallucination_gap_seconds, 1.7)
        self.assertEqual(cfg.hallucination_strength.value, "自定义")
        widget._reset()
        self.assertEqual(cfg.hallucination_filter_values(), HallucinationConfig().to_dict())
        self.assertEqual(cfg.hallucination_strength.value, "保守")
        self.assertEqual(cfg.faster_whisper_model.value, model)

    def test_enable_and_optional_controls_are_linked(self):
        widget = self.group()
        cfg = self.cfg
        widget._reset()
        self.assertFalse(widget.controls["tail_gap_seconds"].isEnabled())
        cfg.set(cfg.hallucination_tail_relaxation, True)
        self.assertTrue(widget.controls["tail_gap_seconds"].isEnabled())
        cfg.set(cfg.hallucination_enabled, False)
        self.assertFalse(widget.strength_card.isEnabled())
        self.assertFalse(widget.advanced.isEnabled())
        self.assertTrue(widget.records_card.isEnabled())

    def test_multiple_setting_pages_keep_the_selected_strength_in_sync(self):
        first, second = self.group(), self.group()
        cfg = self.cfg
        cfg.set(cfg.hallucination_strength, "均衡")
        self.assertEqual(cfg.hallucination_strength.value, "均衡")
        self.assertEqual(first.controls["gap_seconds"].spinBox.value(), 1.5)
        self.assertEqual(second.controls["gap_seconds"].spinBox.value(), 1.5)
        first.controls["gap_seconds"].spinBox.setValue(1.8)
        self.assertEqual(cfg.hallucination_strength.value, "自定义")
        self.assertEqual(second.controls["gap_seconds"].spinBox.value(), 1.8)

    def test_task_factory_snapshots_settings_and_transcribe_forwards_them(self):
        from app.core.task_factory import TaskFactory
        from app.core.entities import TranscribeModelEnum
        from app.core.bk_asr.transcribe import transcribe
        cfg = self.cfg
        cfg.set(cfg.transcribe_model, TranscribeModelEnum.FASTER_WHISPER)
        cfg.set(cfg.hallucination_gap_seconds, 1.7)
        task = TaskFactory.create_transcribe_task(str(ROOT / "example.mp4"))
        cfg.set(cfg.hallucination_gap_seconds, 2.8)
        self.assertEqual(task.transcribe_config.hallucination_filter["gap_seconds"], 1.7)
        with patch("app.core.bk_asr.transcribe.FasterWhisperASR") as engine:
            engine.return_value.run.return_value = ASRData([])
            transcribe("audio.wav", task.transcribe_config, source_name="example.mp4")
        self.assertEqual(engine.call_args.kwargs["hallucination_filter"]["gap_seconds"], 1.7)
        self.assertEqual(engine.call_args.kwargs["source_name"], "example.mp4")

    def test_narrow_settings_keep_controls_inside_their_cards(self):
        from PyQt5.QtCore import Qt, QEventLoop, QTimer
        widget = self.group()
        widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        widget.resize(640, 1800)
        widget.show()
        widget.advanced.setExpand(True)
        loop = QEventLoop()
        QTimer.singleShot(300, loop.quit)
        loop.exec_()
        for card in widget.controls.values():
            control = getattr(card, "spinBox", getattr(card, "switchButton", None))
            if control is not None:
                self.assertLessEqual(control.geometry().right(), card.width())
                self.assertGreaterEqual(control.geometry().left(), 0)

    def test_render_settings_and_record_details(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QWidget
        from PyQt5.QtWidgets import QVBoxLayout
        from PyQt5.QtCore import QEventLoop, QTimer
        from qfluentwidgets import setTheme, Theme
        from app.components.hallucination_setting_group import HallucinationRecordsDialog
        output = ROOT / "benchmarks/hallucination-settings/ui"
        def settle_ui():
            loop = QEventLoop()
            QTimer.singleShot(300, loop.quit)
            loop.exec_()
        output.mkdir(parents=True, exist_ok=True)
        group = self.group()
        group._reset()
        preview = QWidget()
        preview.setObjectName("hallucinationPreview")
        preview.setAttribute(Qt.WA_DontShowOnScreen, True)
        preview_layout = QVBoxLayout(preview)
        preview_layout.addWidget(group)
        self.widgets.remove(group)
        self.widgets.append(preview)
        preview.resize(1000, 550)
        preview.show()
        for theme in (Theme.LIGHT, Theme.DARK):
            setTheme(theme, save=False)
            background = "#f7f7f7" if theme == Theme.LIGHT else "#202020"
            preview.setStyleSheet(f"#hallucinationPreview {{ background-color: {background}; }}")
            settle_ui()
            self.application.processEvents()
            preview.grab().save(str(output / f"settings-{theme.value}.png"))
        group.advanced.setExpand(True)
        settle_ui()
        group.adjustSize()
        preview.resize(1000, group.height() + 24)
        self.application.processEvents()
        self.assertTrue(group.advanced.isExpand)
        self.assertGreater(group.advanced.height(), 500)
        preview.grab().save(str(output / "advanced.png"))
        items = [fixtures.evidence(start=3, end=5, anomalous=False), fixtures.evidence(start=10, end=18)]
        decisions = []
        filter_hallucinations([fixtures.cue(item) for item in items], items,
                             {"diagnostics": True}, duration=120, decisions=decisions)
        report = {"source": "日语视频.mp4", "removed_cues": 1, "status": "checked",
                  "settings": HallucinationConfig(diagnostics=True).to_dict(), "decisions": decisions,
                  "rule_version": "test", "phrase_versions": {"ja": 1}}
        parent = QWidget()
        parent.setAttribute(Qt.WA_DontShowOnScreen, True)
        parent.resize(1200, 850)
        self.widgets.append(parent)
        dialog = HallucinationRecordsDialog(parent, [report])
        self.widgets.append(dialog)
        dialog.show()
        self.application.processEvents()
        dialog.table.selectRow(1)
        dialog._select_decision(1)
        self.assertIn("异常分", dialog.details.toPlainText())
        self.assertIn("低概率词", dialog.details.toPlainText())
        self.assertEqual(dialog.table.rowCount(), 2)
        dialog.widget.grab().save(str(output / "records.png"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
