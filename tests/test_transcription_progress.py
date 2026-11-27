import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application as qt_application
os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(ROOT / "runtime/Lib/site-packages/PyQt5/Qt5/plugins"))

from PyQt5 import sip
from PyQt5.QtCore import QPoint, QRect, Qt
from PyQt5.QtWidgets import QApplication, QVBoxLayout, QWidget

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import TranscribeConfig, TranscribeTask
from app.thread.transcript_thread import TranscriptThread
from app.view.transcription_interface import VideoInfoCard


class CardProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.parent = QWidget()
        self.parent.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.parent.is_processing = False
        self.card = VideoInfoCard(self.parent)
        QVBoxLayout(self.parent).addWidget(self.card)
        self.card.task = TranscribeTask()
        with patch("app.view.transcription_interface.TranscriptThread"), patch(
            "app.view.transcription_interface.time.monotonic", return_value=1000
        ):
            self.card.start_transcription(need_create_task=False)

    def tearDown(self):
        self.card._stop_progress_tracking()
        sip.delete(self.parent)

    def test_preparation_uses_waiting_indicator_and_elapsed_time_without_fake_percent(self):
        self.assertEqual(self.card.progress_label.text(), "—")
        self.assertFalse(self.card.busy_ring.isHidden())
        self.assertTrue(self.card.progress_ring.isHidden())
        self.assertTrue(self.card.progress_timer.isActive())
        with patch("app.view.transcription_interface.time.monotonic", return_value=1063):
            self.card.progress_timer.timeout.emit()
        self.assertIn("00:01:03", self.card.progress_elapsed.text())
        self.assertEqual(self.card.progress_label.text(), "—")

    def test_real_percent_and_completion_stop_the_waiting_animation(self):
        self.card.on_transcript_progress(4, "语音识别（批量 16）")
        self.assertEqual(self.card.progress_label.text(), "4%")
        self.assertEqual(self.card.progress_ring.value(), 4)
        self.assertTrue(self.card.busy_ring.isHidden())
        with patch("app.view.transcription_interface.time.monotonic", return_value=1100):
            self.card.on_transcript_finished(self.card.task)
        self.assertEqual(self.card.progress_label.text(), "100%")
        self.assertFalse(self.card.progress_timer.isActive())
        self.assertIn("00:01:40", self.card.progress_elapsed.text())

    def test_failure_and_reset_stop_elapsed_updates(self):
        with patch("app.view.transcription_interface.InfoBar.error"), patch(
            "app.view.transcription_interface.time.monotonic", return_value=1063
        ):
            self.card.on_transcript_error("engine failed")
        self.assertFalse(self.card.progress_timer.isActive())
        self.assertTrue(self.card.busy_ring.isHidden())
        self.assertFalse(self.parent.is_processing)
        self.card.reset_ui()
        self.assertTrue(self.card.progress_widget.isHidden())
        self.assertEqual(self.card.progress_elapsed.text(), "")

    def test_narrow_card_keeps_loaded_details_and_progress_readable(self):
        self.card.video_title.setText("长视频示例：语音转录与双语字幕处理")
        self.card.resolution_info.setText("画质: 1280x720")
        self.card.file_size_info.setText("大小: 1980.3 MB")
        self.card.duration_info.setText("时长: 2:58:18")
        self.card.on_transcript_progress(37, "正在识别（批量 16）")
        self.parent.resize(660, 220)
        self.parent.show()
        self.application.processEvents()
        self.assertTrue(self.card.video_thumbnail.isHidden())
        for control in (self.card.progress_label, self.card.progress_status, self.card.progress_elapsed, self.card.start_button):
            rectangle = QRect(control.mapTo(self.card, QPoint(0, 0)), control.size())
            self.assertTrue(self.card.rect().contains(rectangle), rectangle)
        self.assertGreaterEqual(self.card.progress_status.width(), self.card.progress_status.fontMetrics().horizontalAdvance("正在识别"))
        self.parent.resize(1050, 220)
        self.application.processEvents()
        self.assertFalse(self.card.video_thumbnail.isHidden())


class ThreadProgressTests(unittest.TestCase):
    def test_actual_percent_is_forwarded_and_100_requires_saved_subtitles(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            source.touch()
            output = Path(directory) / "output.srt"
            task = TranscribeTask(file_path=str(source), output_path=str(output), transcribe_config=TranscribeConfig())
            data = ASRData([ASRDataSeg("valid", 100, 1200)])
            def transcribe(*args, callback, **kwargs):
                callback(0, "preparing")
                callback(4, "recognizing")
                callback(100, "recognized")
                return data
            with patch("app.thread.transcript_thread.DatabaseManager"), patch(
                "app.thread.transcript_thread.ServiceUsageManager"
            ), patch("app.thread.transcript_thread.video2audio", return_value=True), patch(
                "app.thread.transcript_thread.transcribe", side_effect=transcribe
            ):
                worker = TranscriptThread(task)
                events, errors = [], []
                worker.progress.connect(lambda value, _: events.append((value, output.is_file())))
                worker.error.connect(errors.append)
                worker.run()
                self.assertFalse(errors)
                self.assertEqual([value for value, _ in events], [0, 0, 0, 4, 99, 99, 100])
                self.assertEqual(events[-1], (100, True))
                output.unlink()
                events.clear()
                with patch.object(data, "to_srt", side_effect=OSError("disk full")):
                    worker.run()
                self.assertEqual(errors, ["disk full"])
                self.assertTrue(all(value < 100 for value, _ in events))


class TimestampTests(unittest.TestCase):
    def test_timing_optimization_preserves_valid_overlapping_segments(self):
        data = ASRData([
            ASRDataSeg("long phrase one", 1000, 2000),
            ASRDataSeg("nested phrase two", 1500, 1600),
        ])
        data.optimize_timing()
        self.assertEqual([(s.start_time, s.end_time) for s in data.segments], [(1000, 2000), (1500, 1600)])

    def test_export_omits_nonpositive_durations_and_renumbers_srt(self):
        data = ASRData([
            ASRDataSeg("first", 0, 1000), ASRDataSeg("zero", 1200, 1200),
            ASRDataSeg("reversed", 1400, 1300), ASRDataSeg("last", 2000, 3000),
        ])
        srt, ass = data.to_srt(), data.to_ass()
        self.assertIn("2\n00:00:02,000 --> 00:00:03,000", srt)
        self.assertEqual(ass.count("Dialogue:"), 2)
        for text in (srt, ass):
            self.assertNotIn("zero", text)
            self.assertNotIn("reversed", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
