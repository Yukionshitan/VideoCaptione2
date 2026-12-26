"""Portable layout, preview, GPU guard and per-task isolation tests."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import isolated_app_data
import qt_test_support
from PyQt5.QtCore import QProcess

from app.common.config import cfg
from app.core.entities import TranscribeTask
from app.view.transcription_interface import TranscriptionInterface
from scripts import ocr_worker
from scripts.ocr_app import OcrJob
from scripts.ocr_export import export
from scripts.ocr_layout import OcrOptions, working_size


class LayoutTests(unittest.TestCase):
    def test_scale_preserves_aspect(self):
        for w, h in ((854, 480), (960, 540), (1280, 720), (1920, 1080), (2560, 1440),
                     (3840, 2160), (720, 1280), (1080, 1920), (3440, 1440), (640, 480)):
            with self.subTest(w=w, h=h):
                width, height = working_size(w, h)
                self.assertLessEqual(width, 1280)
                self.assertLessEqual(height, 1600)
                self.assertAlmostEqual(width/height, w/h, delta=.005)
                self.assertEqual(OcrOptions().bounds(w, h), (0, 0, w, h))

    def test_normalized_bounds(self):
        self.assertEqual(OcrOptions(region="legacy").bounds(1280, 720), (70, 590, 1230, 670))
        self.assertEqual(OcrOptions(region="legacy").bounds(3840, 2160), (210, 1770, 3690, 2010))
        self.assertEqual(OcrOptions(region="top").bounds(720, 1280), (0, 0, 720, 512))
        self.assertEqual(OcrOptions(region="bottom").bounds(1920, 1080), (0, 648, 1920, 1080))
        value = OcrOptions(region="custom", box=(.1, .8, .9, .95), style="light", lines=1)
        self.assertEqual(OcrOptions(**json.loads(value.encode())).bounds(1920, 1080), (192, 864, 1728, 1026))

    def test_invalid_settings(self):
        for values in (dict(region="unknown"), dict(style="unknown"), dict(lines=0), dict(preview_ms=-1),
                       dict(region="custom", box=(.5, .1, .501, .9)), dict(box=(0, 1, 1, 0)),
                       dict(box=(-.1, .5, .9, .8)), dict(box=(0, 0, float("nan"), 1))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                OcrOptions(**values)

    def test_settings_recorded_with_output(self):
        with tempfile.TemporaryDirectory() as folder:
            requested = Path(folder) / "a.ocr.srt"
            settings = OcrOptions(region="center", style="light")
            path, _, _ = export([dict(start=0, end=1000, text="字幕", confidence=.99)],
                                requested, gpu="test", options=settings)
            data = json.loads(Path(str(path) + ".ocr.json").read_text(encoding="utf8"))
            self.assertEqual(data["settings"], json.loads(settings.encode()))
            self.assertEqual(data["decoder"], "NVDEC")

    def test_no_software_decoding(self):
        frame = SimpleNamespace(format=SimpleNamespace(name="yuv420p"))
        with self.assertRaisesRegex(RuntimeError, "NVDEC"):
            ocr_worker._gpu_crop(frame, None, OcrOptions(region="top"))

    def test_trial_cap_and_sampling(self):
        frames = [(n, 100, object()) for n in range(1000, 10001, 100)]
        with patch.dict("sys.modules", {"torch": object()}), \
                patch.object(ocr_worker, "_frames", return_value=iter(frames)), \
                patch.object(ocr_worker, "_gpu_crop", return_value=([], [])) as crop:
            samples = list(ocr_worker._samples("test", OcrOptions(preview_ms=1000)))
            self.assertEqual(crop.call_count, 40)
            self.assertEqual(samples[0][0], 1000)
            self.assertEqual(samples[-1], (9000, [], []))

    def test_preview_never_exports_or_changes_destination(self):
        task = TranscribeTask(file_path="input.mp4", output_path="protected.srt")
        job = OcrJob(task, "model", options=OcrOptions(preview_ms=0))
        job.device = "Test GPU"
        job.rows = [dict(start=0, end=800, text="日本語", confidence=.99)]
        result = []
        job.previewed.connect(result.append)
        with patch("scripts.ocr_app.export") as publish:
            job.finish(0, QProcess.NormalExit)
            publish.assert_not_called()
        self.assertEqual(result, [job.rows])
        self.assertEqual(task.output_path, "protected.srt")

    def test_missing_runtime_is_an_inline_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            for name in ("config.json", "vocab.txt", "model.safetensors"):
                (model / name).touch()
            with patch("scripts.ocr_app.ROOT", model):
                job = OcrJob(TranscribeTask(file_path="input.mp4"), model)
                messages = []
                job.error.connect(messages.append)
                job.start()
                self.assertIn("GPU", messages[0])
                self.assertEqual(job.process.state(), QProcess.NotRunning)


class InlinePanelTests(unittest.TestCase):
    def setUp(self):
        self.page = TranscriptionInterface()
        self.addCleanup(self.page.close)
        self.default_model = cfg.transcribe_model.value
        self.page.ocr_action.trigger()
        self.card = self.page.video_info_card
        self.panel = self.page.ocr_card

    def media(self, w=1920, h=1080):
        info = SimpleNamespace(file_path="输入.mp4", width=w, height=h, duration_seconds=60)
        self.card.video_info = info
        self.panel.set_media(info)

    def test_non_720p_jobs_and_cancel(self):
        for w, h in ((854, 480), (1920, 1080), (3840, 2160), (720, 1280)):
            with self.subTest(w=w, h=h), patch.object(OcrJob, "start") as start:
                self.media(w, h)
                self.card.on_start_button_clicked()
                start.assert_called_once()
                self.assertFalse(self.panel.isEnabled())
                self.card.cancel_transcription()
                self.assertTrue(self.panel.isEnabled())
                self.assertFalse(self.page.is_processing)
                self.assertEqual(cfg.transcribe_model.value, self.default_model)

    def test_audio_cannot_launch_ocr(self):
        self.media(0, 0)
        with patch.object(OcrJob, "start") as start:
            self.card.on_start_button_clicked()
            start.assert_not_called()
            self.assertIn("音频", self.card.progress_status.toolTip())
            self.assertFalse(self.page.is_processing)

    def test_preview_is_local_to_media_and_never_auto_advances(self):
        self.media()
        original = TranscribeTask(file_path="输入.mp4", output_path="keep.srt")
        self.page.task = self.card.task = original
        advanced = []
        self.page.finished.connect(lambda *args: advanced.append(args))
        self.panel._selected((.15, .2, .8, .35))
        self.panel.style.setCurrentIndex(1)
        self.panel.lines.setCurrentIndex(1)
        with patch.object(OcrJob, "start"):
            self.panel.try_button.click()
            job = self.card.ocr_job
            self.assertEqual(job.options, OcrOptions(region="custom", style="light", lines=1,
                                                    box=(.15, .2, .8, .35), preview_ms=18000))
            job.finish(0, QProcess.NormalExit)
            self.assertFalse(self.page.is_processing)
            self.assertIs(self.card.task, original)
            self.assertIs(self.page.task, original)
            self.assertEqual(advanced, [])
            self.assertIn("未读出字幕", self.panel.result.text())
            self.card.on_start_button_clicked()
            self.assertIsNone(self.card.ocr_job.options.preview_ms)
            self.card.cancel_transcription()
        self.media(1280, 720)
        self.assertEqual(self.panel.settings(), OcrOptions())
        self.page._set_value()
        self.assertFalse(self.page.use_ocr)
        self.assertTrue(self.panel.isHidden())
        self.assertEqual(cfg.transcribe_model.value, self.default_model)

    def test_legacy_and_invalid_custom_region(self):
        self.media()
        self.panel.region.setCurrentIndex(self.panel.REGIONS.index("legacy"))
        self.assertFalse(self.panel.style.isEnabled())
        self.assertEqual(self.panel.settings().style, "dark")
        self.panel.region.setCurrentIndex(self.panel.REGIONS.index("custom"))
        self.assertTrue(self.panel.style.isEnabled())
        with patch.object(OcrJob, "start") as start:
            self.card.on_start_button_clicked()
            start.assert_not_called()
            self.assertFalse(self.page.is_processing)
            self.assertIn("框选", self.card.progress_status.toolTip())
