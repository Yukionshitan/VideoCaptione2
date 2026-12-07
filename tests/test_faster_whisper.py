import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application as qt_application
os.environ.setdefault("QT_QPA_PLATFORM", "windows")
os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(ROOT / "runtime/Lib/site-packages/PyQt5/Qt5/plugins"))

from app.core.bk_asr.faster_whisper import FasterWhisperASR, _parse_progress, _read_output
from app.core.utils.faster_whisper_runtime import ProgramInfo, resolve_program


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="日语 测试-")
        self.root = Path(self.directory.name)
        self.audio = self.root / "音频.wav"
        self.audio.write_bytes(b"test wav")
        self.executable = self.root / "独立引擎.exe"
        self.executable.touch()
        self.info = ProgramInfo(str(self.executable), "r245.4", "--vad_method --ff_vocal_extract", "r245.4:123:1")
        self.inspection = patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=self.info)
        self.inspection.start()
        self.cache = patch("app.core.bk_asr.base.CacheManager")
        self.cache.start()

    def tearDown(self):
        self.cache.stop()
        self.inspection.stop()
        self.directory.cleanup()

    def engine(self, **kwargs):
        args = {"audio_path": str(self.audio), "faster_whisper_program": str(self.executable),
                "whisper_model": "large-v1", "model_dir": str(self.root),
                "language": "ja", "device": "cuda", "vad_method": "silero_v4",
                "audit_dir": self.root / "audit"}
        args.update(kwargs)
        return FasterWhisperASR(**args)

    def fake_process(self, code=0, text="", output=True):
        def start(cmd, **kwargs):
            audio = Path(cmd[cmd.index("-l") - 1])
            if output:
                audio.with_suffix(".srt").write_text("1\n00:00:00,100 --> 00:00:01,200\nテスト\n", encoding="utf-8-sig")
            process = Mock()
            process.stdout = io.BytesIO(text.encode("utf-8"))
            process.wait.return_value = code
            process.poll.return_value = code
            return process
        return start

    def test_explicit_path_wins_and_invalid_path_never_falls_back(self):
        with patch("shutil.which", return_value="other.exe"):
            self.assertEqual(resolve_program(str(self.executable), "cuda"), str(self.executable.resolve()))
            self.assertEqual(resolve_program(f'"{self.executable}"', "cuda"), str(self.executable.resolve()))
        with self.assertRaises(EnvironmentError):
            resolve_program(str(self.root / "missing.exe"), "cuda")

    def test_cpu_and_cuda_commands_use_sequential_decoding(self):
        cpu = self.engine(device="cpu")._build_command(str(self.audio))
        cuda = self.engine()._build_command(str(self.audio))
        self.assertNotIn("--compute_type", cpu)
        self.assertEqual(cuda[cuda.index("--compute_type") + 1], "float16")
        for command in (cpu, cuda):
            self.assertNotIn("--batched", command)
            self.assertNotIn("--batch_size", command)

    def test_both_mdx_interfaces(self):
        engine = self.engine(ff_mdx_kim2=True)
        command = engine._build_command(str(self.audio))
        self.assertIn("--ff_vocal_extract", command)
        self.assertIn("mdx_kim2", command)
        engine.program_info = replace(self.info, help_text="--ff_mdx_kim2")
        self.assertIn("--ff_mdx_kim2", engine._build_command(str(self.audio)))

    def test_success_without_completion_banner_and_eof_is_drained(self):
        engine = self.engine()
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.fake_process(text="last line\n")):
            self.assertIn("テスト", engine._run())
        self.assertTrue(engine.last_run["success"])

    def test_recognition_progress_is_not_offset_and_download_percent_is_ignored(self):
        engine = self.engine()
        events = []
        output = (
            "100% | model download | 2 GB/s\n"
            "Starting sequential faster-whisper inference.\n"
            "4% | 430/10698 | 00:19<<07:53 | 21.70 audio seconds/s\r"
            "37.5% | 4000/10698 | 01:30<<02:40 | 40.0 audio seconds/s\r"
            "100% | 10698/10698 | 03:49<<00:00 | 46.65 audio seconds/s\r"
        )
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.fake_process(text=output)):
            engine._run(lambda value, message: events.append(value))
        self.assertEqual([value for value in events if value > 0], [4, 37, 99, 100])
        self.assertEqual(events[0], 0)

    def test_carriage_return_progress_arrives_before_the_next_output(self):
        engine = self.engine()
        acknowledgement = self.root / "progress-received"
        script = r'''
import sys, time
from pathlib import Path
sys.stdout.write("\r4% | 430/10698 | 00:19<<07:53 | 21.70 audio seconds/s")
sys.stdout.flush()
deadline = time.monotonic() + 3
while not Path(sys.argv[2]).exists():
    if time.monotonic() > deadline:
        raise SystemExit(9)
    time.sleep(0.01)
Path(sys.argv[1]).with_suffix('.srt').write_text('1\n00:00:00,100 --> 00:00:01,200\nready\n', encoding='utf-8')
sys.stdout.write("\r100% | 10698/10698 | 03:49<<00:00 | 46.65 audio seconds/s\n")
sys.stdout.flush()
'''
        def command(wav, *, native_words=False):
            return [sys.executable, "-u", "-c", script, str(wav), str(acknowledgement)]
        def receive(value, message):
            if value == 4:
                acknowledgement.touch()
        with patch.object(engine, "_build_command", side_effect=command):
            self.assertIn("ready", engine._run(receive))
        self.assertTrue(acknowledgement.exists())

    def test_invalid_recognition_timestamps_are_not_used(self):
        segments = self.engine()._make_segments(
            "1\n00:00:00,100 --> 00:00:01,200\nvalid\n\n"
            "2\n00:00:02,000 --> 00:00:02,000\nzero\n\n"
            "3\n00:00:03,000 --> 00:00:02,500\nreversed\n"
        )
        self.assertEqual([segment.text for segment in segments], ["valid"])

    def test_nonzero_exit_not_accepted_even_with_100_percent_and_output(self):
        engine = self.engine()
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.fake_process(code=7, text="100%\nfailure\n")):
            with self.assertRaisesRegex(RuntimeError, "退出码 7"):
                engine._run()

    def test_missing_output_rejected(self):
        engine = self.engine()
        with patch("app.core.bk_asr.faster_whisper.subprocess.Popen", side_effect=self.fake_process(output=False)):
            with self.assertRaises(RuntimeError):
                engine._run()

    def test_sequential_oom_is_reported_as_an_error(self):
        engine = self.engine()
        with patch(
            "app.core.bk_asr.faster_whisper.subprocess.Popen",
            side_effect=self.fake_process(code=1, text="CUDA out of memory"),
        ) as start:
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                engine._run()
        self.assertEqual(start.call_count, 1)
        self.assertFalse(engine.last_run["success"])
        self.assertTrue(engine.last_run["attempts"][0]["oom"])

    def test_word_timestamp_mode_preserved(self):
        command = self.engine(need_word_time_stamp=True)._build_command(str(self.audio))
        self.assertEqual(command[command.index("--one_word") + 1], "1")
        self.assertNotIn("--sentence", command)

    def test_cache_changes_for_engine_vad_and_model(self):
        engine = self.engine()
        original = engine._get_key()
        for field, value in [("vad_threshold", 0.35), ("model_path", "large-v3")]:
            previous = getattr(engine, field)
            setattr(engine, field, value)
            self.assertNotEqual(original, engine._get_key())
            setattr(engine, field, previous)
        engine.program_info = replace(self.info, fingerprint="r245.2:122:0")
        self.assertNotEqual(original, engine._get_key())

    def test_legacy_profile_loads_model_and_vad_without_retired_options(self):
        from app.common.config import Config, load_config_with_backup
        from app.core.entities import FasterWhisperModelEnum

        config = Config()
        items = (config.faster_whisper_preset, config.faster_whisper_model, config.faster_whisper_vad_threshold)
        original = [item.value for item in items]
        settings = self.root / "settings.json"
        settings.write_text(json.dumps({"FasterWhisper": {
            "Preset": "均衡候选",
            "Model": "large-v3",
            "VadThreshold": 0.35,
            "Batched": True,
            "BatchSize": 16,
            "AutoReduceBatch": True,
        }}), encoding="utf-8")
        try:
            load_config_with_backup(settings, config)
            self.assertEqual(config.faster_whisper_preset.value, "自定义")
            self.assertEqual(config.faster_whisper_model.value, FasterWhisperModelEnum.LARGE_V3)
            self.assertEqual(config.faster_whisper_vad_threshold.value, 0.35)
            self.assertTrue({"Batched", "BatchSize", "AutoReduceBatch"}.isdisjoint(config.toDict()["FasterWhisper"]))
        finally:
            for item, value in zip(items, original):
                item.value = value


class OutputParserTests(unittest.TestCase):
    def test_decimal_percent_and_unrelated_percentages(self):
        self.assertEqual(_parse_progress("12.5% | 125/1000 | 01:00<<02:00 | 2.0 audio seconds/s"), 12.5)
        self.assertEqual(_parse_progress("42%"), 42)
        self.assertIsNone(_parse_progress("Downloading model: 100%"))
        self.assertIsNone(_parse_progress("100% | model.bin | 10MB/s"))

    def test_binary_chunks_preserve_utf8_and_final_lines(self):
        raw = "初始化模型\r4% | 430/10698 | 00:19<<07:53 | 21.70 audio seconds/s\r最后一行".encode("utf-8")
        chunks = iter([raw[:2], raw[2:7], raw[7:20], raw[20:], b""])
        stream = Mock()
        stream.read1.side_effect = lambda size: next(chunks)
        complete = [text for text, final in _read_output(stream) if final]
        self.assertEqual(complete[0], "初始化模型")
        self.assertEqual(complete[-1], "最后一行")
        self.assertIn("4% |", complete[1])


class UITests(unittest.TestCase):
    def test_two_settings_pages_reject_missing_preset_once(self):
        from PyQt5 import sip
        from qfluentwidgets.common.config import QConfig
        from app.common.config import cfg
        from app.components.FasterWhisperSettingWidget import FasterWhisperSettingWidget
        with (tempfile.TemporaryDirectory() as directory, patch.object(QConfig, "save"),
              patch("app.components.FasterWhisperSettingWidget.MODEL_PATH", Path(directory)),
              patch.object(FasterWhisperSettingWidget, "show_error_info") as error):
            previous = cfg.faster_whisper_preset.value
            pages = [FasterWhisperSettingWidget(), FasterWhisperSettingWidget()]
            try:
                cfg.set(cfg.faster_whisper_preset, "自定义")
                error.reset_mock()
                pages[0].preset_card.setCurrentText("兼容")
                self.assertEqual(cfg.faster_whisper_preset.value, "自定义")
                self.assertTrue(all(p.preset_card.comboBox.currentText() == "自定义" for p in pages))
                error.assert_called_once()
            finally:
                for page in pages:
                    sip.delete(page)
                cfg.set(cfg.faster_whisper_preset, previous)

    def test_sequential_presets_and_task_configuration(self):
        from PyQt5.QtWidgets import QApplication
        from PyQt5 import sip
        from qfluentwidgets.common.config import QConfig
        from app.common.config import cfg
        from app.components.FasterWhisperSettingWidget import FasterWhisperSettingWidget
        from app.core.task_factory import TaskFactory
        from app.core.entities import TranscribeModelEnum, FasterWhisperModelEnum
        app = QApplication.instance() or QApplication([])
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        items = [item for item in items if hasattr(item, "serialize") and hasattr(item, "value")]
        original = [(item, item.value) for item in items]
        model_root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("large-v1", "large-v3-turbo", "large-v3"):
            model = model_root / f"faster-whisper-{name}"
            model.mkdir()
            (model / "model.bin").touch()
        with patch.object(QConfig, "save"), patch("app.components.FasterWhisperSettingWidget.MODEL_PATH", model_root):
            widget = FasterWhisperSettingWidget()
            try:
                for card in ("batched_card", "batch_size_card", "auto_reduce_card"):
                    self.assertFalse(hasattr(widget, card))
                cfg.set(cfg.faster_whisper_preset, "自定义")
                cfg.set(cfg.faster_whisper_preset, "兼容")
                self.assertEqual(cfg.faster_whisper_model.value, FasterWhisperModelEnum.LARGE_V1)
                cfg.set(cfg.faster_whisper_preset, "快速候选")
                self.assertEqual(cfg.faster_whisper_model.value, FasterWhisperModelEnum.LARGE_V3_TURBO)
                cfg.set(cfg.faster_whisper_preset, "精度候选")
                self.assertEqual(cfg.faster_whisper_model.value, FasterWhisperModelEnum.LARGE_V3)
                cfg.set(cfg.faster_whisper_vad_threshold, 0.35)
                self.assertEqual(cfg.faster_whisper_preset.value, "自定义")
                cfg.set(cfg.faster_whisper_device, "cpu")
                cfg.set(cfg.transcribe_model, TranscribeModelEnum.FASTER_WHISPER)
                task = TaskFactory.create_transcribe_task(str(ROOT / "example.mp4"))
                self.assertEqual(task.transcribe_config.faster_whisper_model, FasterWhisperModelEnum.LARGE_V3.value)
                self.assertEqual(task.transcribe_config.faster_whisper_device, "cpu")
                self.assertEqual(task.transcribe_config.faster_whisper_vad_threshold, 0.35)
                self.assertEqual(widget.vad_threshold_card.spinBox.singleStep(), 0.05)
                self.assertEqual(widget.vad_threshold_card.spinBox.decimals(), 2)
                from PyQt5.QtCore import Qt
                widget.setAttribute(Qt.WA_DontShowOnScreen, True)
                widget.setStyleSheet("FasterWhisperSettingWidget { background-color: #202020; }")
                widget.resize(1100, 1500)
                widget.show()
                app.processEvents()
                self.assertTrue(widget.grab().save(str(model_root / "ui-settings.png")))
            finally:
                sip.delete(widget)
                for item, value in original:
                    item.value = value
        app.processEvents()


class BenchmarkMetricTests(unittest.TestCase):
    def test_japanese_cer_with_insertions_deletions_and_normalization(self):
        from scripts.asr_benchmark import character_error_rate
        self.assertAlmostEqual(character_error_rate("これはテスト", "これはテス"), 1 / 6)
        self.assertAlmostEqual(character_error_rate("これはテスト", "これはテストです"), 2 / 6)
        self.assertEqual(character_error_rate("Ａ、Ｂ。", "AB"), 0)

    def test_empty_reference_cannot_report_zero_error(self):
        from scripts.asr_benchmark import character_error_rate
        with self.assertRaises(ValueError):
            character_error_rate("　。", "テスト")


class WorkflowTests(unittest.TestCase):
    def test_local_mocked_optimization_translation_preserves_numbering_and_times(self):
        import ast
        import re
        from types import SimpleNamespace
        from PyQt5.QtCore import QCoreApplication
        from app.core.bk_asr.asr_data import ASRData
        from app.core.task_factory import TaskFactory
        from app.thread.subtitle_thread import SubtitleThread
        app = QCoreApplication.instance() or QCoreApplication([])
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.srt"
            source.write_text("1\n00:00:01,000 --> 00:00:03,000\nおはようございます\n\n2\n00:00:04,000 --> 00:00:06,000\n今日はいい天気です\n", encoding="utf-8")
            task = TaskFactory.create_subtitle_task(str(source), need_next_task=False)
            from app.core.entities import TranslatorServiceEnum
            task.subtitle_config.need_split = False
            task.subtitle_config.need_optimize = task.subtitle_config.need_translate = True
            task.subtitle_config.translator_service = TranslatorServiceEnum.OPENAI
            task.subtitle_config.base_url = "http://offline.invalid/v1"
            task.subtitle_config.api_key = "test"
            task.subtitle_config.llm_model = "mock-model"
            task.output_path = str(Path(folder) / "output.srt")
            def optimize_reply(**kwargs):
                content = kwargs["messages"][-1]["content"]
                data = ast.literal_eval(re.search(r"<input_subtitle>(.*?)</input_subtitle>", content, re.S).group(1))
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data, ensure_ascii=False)))])
            def translate_reply(**kwargs):
                data = json.loads(kwargs["messages"][-1]["content"])
                items = [
                    {"id": row["id"], "corrected_text": None, "translation": f"中文翻译{idx}"}
                    for idx, row in enumerate(data["targets"], 1)
                ]
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"items": items}, ensure_ascii=False)))])
            errors, updates, finished = [], [], []
            with patch("app.thread.subtitle_thread.test_openai", return_value=(True, "ok")), \
                 patch("app.core.subtitle_processor.optimize.OpenAI") as optimization_client, \
                 patch("app.core.subtitle_processor.translate.OpenAI") as translation_client:
                optimization_client.return_value.chat.completions.create.side_effect = optimize_reply
                translation_client.return_value.chat.completions.create.side_effect = translate_reply
                with patch("app.core.subtitle_processor.optimize.CacheManager") as optimization_cache, \
                     patch("app.core.subtitle_processor.translate.CacheManager") as translation_cache:
                    optimization_cache.return_value.get_llm_result.return_value = None
                    translation_cache.return_value.get_llm_result.return_value = None
                    worker = SubtitleThread(task)
                    worker.error.connect(errors.append)
                    worker.update_all.connect(updates.append)
                    worker.finished.connect(lambda *_: finished.append(True))
                    worker.run()
                    app.processEvents()
            self.assertFalse(errors, errors)
            self.assertTrue(finished)
            self.assertTrue(Path(task.output_path).is_file())
            final = ASRData.from_json(updates[-1])
            self.assertEqual([(s.start_time, s.end_time) for s in final.segments], [(1000, 3000), (4000, 6000)])
            self.assertEqual([s.translated_text for s in final.segments], ["中文翻译1", "中文翻译2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
