import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application as qt_application
os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(ROOT / "runtime/Lib/site-packages/PyQt5/Qt5/plugins"))

from PyQt5 import sip
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.components.page_style import TaskProgressWidget
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import (BatchTaskStatus, BatchTaskType, SubtitleConfig, SubtitleTask,
                               SynthesisConfig, SynthesisTask, TranscribeTask, TranslatorServiceEnum, VideoInfo)
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.thread.subtitle_thread import SubtitleThread
from app.view.batch_process_interface import BatchProcessInterface
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_style_interface import PreviewThread, SubtitleStyleInterface
from app.view.transcription_interface import TranscriptionInterface
from app.view.video_synthesis_interface import VideoSynthesisInterface


class WorkflowRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source = Path(self.directory.name) / "source.srt"
        self.source.write_text("1\n00:00:01,000 --> 00:00:03,000\nFirst sentence.\n\n"
                               "2\n00:00:04,000 --> 00:00:06,000\nSecond sentence.\n\n"
                               "3\n00:00:07,000 --> 00:00:09,000\nThird sentence.\n", encoding="utf-8")
        self.widgets = []
        self.save = patch.object(QConfig, "save")
        self.save.start()

    def tearDown(self):
        for widget in self.widgets:
            if hasattr(widget, "task_progress"):
                widget.task_progress.reset()
            if isinstance(widget, TaskProgressWidget):
                widget.reset()
            if hasattr(widget, "_preview_timer"):
                widget._preview_timer.stop()
            sip.delete(widget)
        self.save.stop()
        self.directory.cleanup()

    def widget(self, cls):
        widget = cls()
        widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.widgets.append(widget)
        return widget

    def subtitle_task(self, **options):
        return SubtitleTask(subtitle_path=str(self.source), output_path=str(self.source.with_name("result.srt")),
                            need_next_task=False, subtitle_config=SubtitleConfig(need_split=False, **options))

    def worker(self, task):
        with patch("app.thread.subtitle_thread.DatabaseManager"), patch("app.thread.subtitle_thread.ServiceUsageManager"):
            return SubtitleThread(task)

    def test_translation_recounts_rows_after_optimization_changes_row_count(self):
        task = self.subtitle_task(need_optimize=True, need_translate=True, translator_service=TranslatorServiceEnum.GOOGLE,
                                  deeplx_endpoint="")
        worker = self.worker(task)
        progress, errors = [], []
        worker.progress.connect(lambda value, status: progress.append((value, status)))
        worker.error.connect(errors.append)

        def optimize(data):
            worker.callback({"1": "first", "2": "second", "3": "third"})
            return ASRData(data.segments[:2])

        def translate(data):
            self.assertEqual(worker.subtitle_length, 2)
            worker.callback({"1": "first translation"})
            worker.callback({"2": "second translation"})
            return data

        with patch.object(worker, "_setup_api_config", return_value=task.subtitle_config), \
                patch.object(ASRData, "is_word_timestamp", return_value=False), \
                patch("app.thread.subtitle_thread.SubtitleOptimizer") as optimizer, \
                patch("app.thread.subtitle_thread.TranslatorFactory.create_translator") as translator:
            optimizer.return_value.optimize_subtitle.side_effect = optimize
            translator.return_value.translate_subtitle.side_effect = translate
            # The API configuration is mocked; no request is made.
            task.subtitle_config.base_url = "mock"
            task.subtitle_config.api_key = "mock"
            with patch.dict(os.environ):
                worker.run()
        self.assertFalse(errors, errors)
        translation = [value for value, status in progress if "正在翻译" in status]
        self.assertEqual(translation, [50, 75, 99])
        values = [value for value, _ in progress]
        self.assertEqual(values, sorted(values))
        self.assertEqual([value for value, _ in progress].count(100), 1)
        self.assertTrue(Path(task.output_path).is_file())

    def test_parallel_or_duplicate_callbacks_do_not_double_count_rows(self):
        worker = self.worker(self.subtitle_task())
        data = ASRData([ASRDataSeg("sentence", n * 1000, n * 1000 + 800) for n in range(100)])
        worker._begin_stage(data, "processing")
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker.callback, [{str(n): "done"} for n in range(100)] * 2))
        self.assertEqual(worker.finished_subtitle_length, 100)
        self.assertEqual(worker._last_progress, 99)
        worker._begin_stage(ASRData(data.segments[:2]), "translation")
        worker.callback({"1": "done"})
        self.assertEqual(worker._last_progress, 50)

    def test_save_failure_and_empty_input_never_report_completion(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                task = self.subtitle_task()
                if empty:
                    self.source.write_text("", encoding="utf-8")
                worker = self.worker(task)
                progress, errors, finished = [], [], []
                worker.progress.connect(lambda value, _: progress.append(value))
                worker.error.connect(errors.append)
                worker.finished.connect(lambda *_: finished.append(True))
                with patch.object(ASRData, "is_word_timestamp", return_value=False), \
                        patch.object(ASRData, "save", side_effect=OSError("disk full")):
                    worker.run()
                self.assertTrue(errors)
                self.assertNotIn(100, progress)
                self.assertFalse(finished)

    def test_subtitle_startup_failure_restores_controls_and_retry_state(self):
        widget = self.widget(SubtitleInterface)
        widget.subtitle_path = str(self.source)
        with patch("app.view.subtitle_interface.TaskFactory.create_subtitle_task", side_effect=ValueError("invalid config")), \
                patch("app.view.subtitle_interface.InfoBar.error"):
            widget.start_subtitle_optimization()
        self.assertFalse(widget.is_processing)
        self.assertTrue(widget.start_button.isEnabled())
        self.assertTrue(widget.command_bar.isEnabled())
        self.assertFalse(widget.task_progress.timer.isActive())
        self.assertEqual(widget.status_label.text(), "处理失败")

    def test_subtitle_does_not_replace_input_or_start_a_second_worker(self):
        widget = self.widget(SubtitleInterface)
        widget.subtitle_path = str(self.source)
        widget.task = self.subtitle_task()
        with patch("app.view.subtitle_interface.SubtitleThread") as thread:
            widget.start_subtitle_optimization(need_create_task=False)
            widget.start_subtitle_optimization(need_create_task=False)
            self.assertFalse(widget.set_task(self.subtitle_task()))
            widget.load_subtitle_file("other.srt")
        self.assertEqual(thread.call_count, 1)
        self.assertEqual(widget.subtitle_path, str(self.source))
        widget.set_processing(False)

    def test_invalid_subtitle_does_not_discard_loaded_data(self):
        widget = self.widget(SubtitleInterface)
        widget.load_subtitle_file(str(self.source))
        before = dict(widget.model._data)
        invalid = self.source.with_name("empty.srt")
        invalid.touch()
        with patch("app.view.subtitle_interface.InfoBar.error"):
            self.assertFalse(widget.load_subtitle_file(str(invalid)))
        self.assertEqual(widget.model._data, before)
        self.assertEqual(widget.subtitle_path, str(self.source))

    def test_synthesis_duplicate_start_and_worker_start_failure(self):
        widget = self.widget(VideoSynthesisInterface)
        widget.task = SynthesisTask(synthesis_config=SynthesisConfig())
        with patch("app.view.video_synthesis_interface.VideoSynthesisThread") as thread:
            widget.start_video_synthesis(False)
            widget.start_video_synthesis(False)
        self.assertEqual(thread.call_count, 1)
        self.assertTrue(widget.is_processing)
        self.assertFalse(widget.config_card.isEnabled())
        with patch("app.view.video_synthesis_interface.InfoBar.error"):
            widget.on_video_synthesis_error("failed")
            with patch("app.view.video_synthesis_interface.VideoSynthesisThread", side_effect=RuntimeError("startup failed")):
                widget.start_video_synthesis(False)
        self.assertFalse(widget.is_processing)
        self.assertTrue(widget.synthesize_button.isEnabled())
        self.assertTrue(widget.options_card.isEnabled())
        self.assertFalse(widget.task_progress.timer.isActive())

    def test_transcription_factory_failure_restores_controls(self):
        widget = self.widget(TranscriptionInterface)
        widget.video_info_card.video_info = SimpleNamespace(file_path=str(self.source))
        with patch("app.view.transcription_interface.TaskFactory.create_transcribe_task", side_effect=ValueError("invalid config")), \
                patch("app.view.transcription_interface.InfoBar.error"):
            widget.video_info_card.start_transcription()
        self.assertFalse(widget.is_processing)
        self.assertTrue(widget.open_file_action.isEnabled())
        self.assertTrue(widget.video_info_card.start_button.isEnabled())
        self.assertFalse(widget.video_info_card.progress_timer.isActive())

    def test_old_metadata_result_cannot_replace_the_newly_selected_file(self):
        widget = self.widget(TranscriptionInterface)
        with patch("app.view.transcription_interface.VideoInfoThread.start"):
            widget.update_info("old.mp4")
            old_thread = widget.video_info_thread
            widget.update_info("new.mp4")
            new_thread = widget.video_info_thread
        self.assertEqual(len(widget._info_threads), 2)
        def info(name):
            path = self.source.with_name(f"{name}.mp4")
            path.touch()
            return VideoInfo(file_name=name, file_path=str(path), width=1280, height=720, fps=30,
                             duration_seconds=120, bitrate_kbps=2000, video_codec="hevc", audio_codec="aac",
                             audio_sampling_rate=48000, thumbnail_path="")
        new_thread.info_ready.emit(info("new"))
        old_thread.info_ready.emit(info("old"))
        self.assertEqual(widget.video_info_card.video_info.file_path, str(self.source.with_name("new.mp4")))
        widget.set_processing(True)
        with patch("app.view.transcription_interface.InfoBar.error"):
            widget._on_video_info_error("thumbnail failed")
        self.assertTrue(widget.is_processing)
        widget.set_processing(False)
        old_thread.finished.emit()
        new_thread.finished.emit()

    def test_task_status_distinguishes_preparation_failure_and_success(self):
        widget = self.widget(TaskProgressWidget)
        widget.begin("preparing")
        self.assertEqual(widget.percent_label.text(), "—")
        self.assertFalse(widget.busy_bar.isHidden())
        widget.update_progress(37, "encoding")
        widget.resize(680, 36)
        widget.show()
        self.application.processEvents()
        self.assertGreater(widget.progress_bar.x(), widget.status_label.geometry().right())
        self.assertLessEqual(widget.elapsed_label.geometry().right(), widget.width())
        widget.fail("failed")
        self.assertEqual(widget.percent_label.text(), "37%")
        self.assertFalse(widget.timer.isActive())
        widget.begin("retrying")
        self.assertEqual(widget.progress_bar.value(), 0)
        widget.finish("complete")
        self.assertEqual(widget.percent_label.text(), "100%")
        self.assertFalse(widget.timer.isActive())

    def test_batch_file_dialog_filters_match_each_task_type(self):
        widget = self.widget(BatchProcessInterface)
        for task_type in BatchTaskType:
            with self.subTest(task_type=task_type), patch("app.view.batch_process_interface.QFileDialog.getOpenFileNames", return_value=([], "")) as dialog:
                widget.task_type_combo.setCurrentText(str(task_type))
                widget.on_add_file_clicked()
                self.assertIn("*.srt" if task_type == BatchTaskType.SUBTITLE else "*.mp4", dialog.call_args.args[3])

    def test_batch_duplicate_queue_and_cancel_preserve_other_waiting_tasks(self):
        worker = BatchProcessThread()
        first = BatchTask("first.mp4", BatchTaskType.TRANSCRIBE)
        second = BatchTask("second.mp4", BatchTaskType.TRANSCRIBE)
        with patch.object(worker, "isRunning", return_value=True):
            self.assertTrue(worker.add_task(first))
            self.assertFalse(worker.add_task(BatchTask("first.mp4", BatchTaskType.TRANSCRIBE)))
            self.assertTrue(worker.add_task(second))
        worker.stop_task("first.mp4")
        self.assertEqual(worker.task_queue.qsize(), 1)
        self.assertIs(worker.task_queue.get_nowait(), second)
        completed = []
        worker.task_completed.connect(completed.append)
        worker._on_finished_wrapper(second, "video.mp4", "subtitle.srt")
        self.assertEqual(completed, ["second.mp4"])
        self.assertEqual(second.status, BatchTaskStatus.COMPLETED)

    def test_quick_style_edits_keep_one_preview_worker_and_ignore_old_images(self):
        first, second = Mock(), Mock()
        first.isRunning.return_value = True
        second.isRunning.return_value = False
        with patch("app.view.subtitle_style_interface.PreviewThread", side_effect=[first, second]) as factory:
            widget = self.widget(SubtitleStyleInterface)
            widget._preview_timer.stop()
            widget._start_preview()
            for _ in range(3):
                widget.updatePreview()
                widget._start_preview()
            self.assertEqual(factory.call_count, 1)
            with patch.object(widget.previewImage, "setImage") as image:
                widget.onPreviewReady("old.png")
            image.assert_not_called()
            widget._on_preview_finished(first)
            widget._preview_timer.stop()
            widget._start_preview()
            self.assertEqual(factory.call_count, 2)
            self.assertIs(widget.preview_thread, second)

    def test_preview_error_is_reported_instead_of_emitting_a_stale_image(self):
        worker = PreviewThread("styles", ("original", "translation"), "background.png", 640, 360)
        errors, images = [], []
        worker.previewError.connect(errors.append)
        worker.previewReady.connect(images.append)
        with patch("app.view.subtitle_style_interface.generate_preview", side_effect=RuntimeError("bad filter")):
            worker.run()
        self.assertEqual(errors, ["bad filter"])
        self.assertFalse(images)


if __name__ == "__main__":
    unittest.main(verbosity=2)
