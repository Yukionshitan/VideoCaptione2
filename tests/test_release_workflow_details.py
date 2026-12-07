import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qt_test_support import application

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QLineEdit, QMessageBox

from app.common.config import cfg
from app.components.subtitle_table_model import SubtitleTableModel
from app.components.WhisperAPISettingWidget import WhisperAPISettingWidget
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import BatchTaskStatus, BatchTaskType, SynthesisConfig, SynthesisTask, TranscribeTask
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.utils.get_subtitle_style import valid_style_name
from app.core.utils.video_utils import _prepare_hard_subtitle, _publish_video
from app.thread.batch_process_thread import BatchTask
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from app.view.batch_process_interface import BatchProcessInterface
from app.view.log_window import LogWindow
from app.view.subtitle_review_interface import SubtitleReviewInterface
from app.view.transcription_interface import VideoInfoCard
from app.view.video_synthesis_interface import VideoSynthesisInterface


class ReleaseWorkflowDetailsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_translation_only_exports_omit_untranslated_cues_and_reopen_keeps_editor_rows(self):
        data = ASRData([
            ASRDataSeg("第一行原文", 20, 1200, translated_text="first translation"),
            ASRDataSeg("第二行原文", 1300, 2000),
        ])
        for ext in ("srt", "ass", "vtt", "txt"):
            with self.subTest(ext=ext):
                path = self.root / f"output.{ext}"
                data.save(str(path), layout="仅译文")
                content = path.read_text(encoding="utf-8")
                self.assertIn("first translation", content)
                self.assertNotIn("第一行原文", content)
                self.assertNotIn("第二行原文", content)
                if ext != "txt":
                    restored = ASRData.from_subtitle_file(str(path), include_ignored=True)
                    self.assertEqual([row.text for row in restored], ["第一行原文", "第二行原文"])

    def test_detached_subtitle_export_has_no_gap_sidecar(self):
        source = self.root / "project.srt"
        data = ASRData([ASRDataSeg("example", 0, 200)])
        data.save(str(source))
        ws = SubtitleWorkspace(SubtitleTableModel(""))
        ws.project_service.load_subtitle_project(str(source))
        ws.gap_records = [{"gap_id": "sample", "start_ms": 210, "end_ms": 400}]
        delivery = self.root / "delivery"
        ws.project_service.export_subtitle_to_path(str(delivery / "delivery.srt"))
        self.assertEqual([p.name for p in delivery.iterdir()], ["delivery.srt"])

    def test_undo_restores_text_then_structural_operations_by_stable_row_identity(self):
        ws = SubtitleWorkspace(SubtitleTableModel(""))
        data = ASRData([ASRDataSeg("one", 0, 200), ASRDataSeg("two", 300, 600), ASRDataSeg("three", 700, 1000)])
        ws.model.update_all(data.to_json())
        first_id = ws.model._data["1"]["segment_id"]
        self.assertTrue(ws.edit_service.update_original(0, "changed"))
        self.assertEqual(ws.edit_service.shift_rows([0], 500), 1)
        self.assertEqual(ws.edit_service.delete_rows([0, 2]), 2)
        self.assertTrue(ws.edit_service.undo_last_edit())
        self.assertEqual(ws.model._data["1"]["segment_id"], first_id)
        self.assertEqual(ws.model._data["1"]["start_time"], 500)
        self.assertTrue(ws.edit_service.undo_last_edit())
        self.assertEqual(ws.model._data["1"]["start_time"], 0)
        self.assertTrue(ws.edit_service.undo_last_edit())
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "one")
        self.assertTrue(ws.has_unsaved_changes)

    def test_synthesis_publish_keeps_old_result_without_explicit_overwrite(self):
        previous = self.root / "movie.mp4"
        previous.write_bytes(b"old")
        staged = self.root / ".rendered"
        staged.write_bytes(b"new")
        new = _publish_video(staged, previous, overwrite=False)
        self.assertEqual(previous.read_bytes(), b"old")
        self.assertEqual(new.read_bytes(), b"new")
        self.assertEqual(new.name, "movie (2).mp4")

    def test_hard_srt_uses_selected_style_on_portrait_canvas(self):
        source = self.root / "movie.srt"
        source.write_text("1\n00:00:00,000 --> 00:00:01,000\n" + "纵向比较长的字幕" * 18 + "\n", encoding="utf-8")
        temp = _prepare_hard_subtitle(source, self.root, 360, 640)
        script = temp.read_text(encoding="utf-8")
        self.assertIn("PlayResX: 360\n", script)
        self.assertIn("PlayResY: 640\n", script)
        self.assertIn("Style: Default,", script)
        self.assertIn(r"\N", script)

        ASRData([ASRDataSeg("original", 100, 1200, translated_text="translated")]).save(
            str(source), layout="译文在上",
        )
        styles = _prepare_hard_subtitle(source, self.root, 360, 640).read_text(encoding="utf-8")
        self.assertIn(",Secondary,,0,0,0,,original", styles)
        self.assertIn(",Default,,0,0,0,,translated", styles)

    def test_batch_queue_restores_pending_review_and_stops_without_losing_rows(self):
        path = str(self.root / "sample.mp4")
        with patch("app.view.batch_process_interface.APPDATA_PATH", self.root):
            page = BatchProcessInterface()
            self.addCleanup(page.deleteLater)
            page.add_task_to_table(path, BatchTaskType.FULL_PROCESS)
            task = BatchTask(path, BatchTaskType.FULL_PROCESS)
            task.status = BatchTaskStatus.NEEDS_REVIEW
            task.synthesis_only = True
            task.untranslated_rows = ["12"]
            page.batch_thread.current_tasks[path] = task
            page.close()
            restored = BatchProcessInterface()
            self.addCleanup(restored.deleteLater)
            saved = restored.batch_thread.current_tasks[path]
            self.assertEqual(saved.untranslated_rows, ["12"])
            self.assertTrue(saved.synthesis_only)
            restored.stop_all_tasks()
            self.assertEqual(restored.task_table.rowCount(), 1)
            with patch("app.view.batch_process_interface.QMessageBox.question", return_value=QMessageBox.No):
                restored.clear_tasks()
            self.assertEqual(restored.task_table.rowCount(), 1)
            restored.close()

    def test_cancel_buttons_wait_for_worker_and_reset_status(self):
        class WaitingWorker(CancellableThread):
            progress = pyqtSignal(int, str)
            finished = pyqtSignal(object)
            error = pyqtSignal(str)

            def __init__(self, _task):
                super().__init__()

            @cancellable_run
            def run(self):
                self.cancel_token.event.wait(5)
                self.cancel_token.check()

        card = VideoInfoCard()
        self.addCleanup(card.deleteLater)
        card.transcription_interface = SimpleNamespace(is_processing=False)
        card.set_task(TranscribeTask(file_path="sample.wav"))
        with patch("app.view.transcription_interface.TranscriptThread", WaitingWorker):
            card.start_transcription(need_create_task=False)
            self.assertFalse(card.cancel_button.isHidden())
            card.cancel_button.click()
            self.assertTrue(card.transcript_thread.wait(3000))
            application.processEvents()
        self.assertFalse(card.transcription_interface.is_processing)
        self.assertTrue(card.cancel_button.isHidden())
        self.assertEqual(card.progress_status.text(), "已取消转录")

        synthesis = VideoSynthesisInterface()
        self.addCleanup(synthesis.deleteLater)
        synthesis.set_task(SynthesisTask(video_path="sample.mp4", subtitle_path="sample.srt",
                                         synthesis_config=SynthesisConfig()))
        with patch("app.view.video_synthesis_interface.VideoSynthesisThread", WaitingWorker):
            synthesis.start_video_synthesis(need_create_task=False)
            self.assertFalse(synthesis.cancel_button.isHidden())
            synthesis.cancel_button.click()
            self.assertTrue(synthesis.video_synthesis_thread.wait(3000))
            application.processEvents()
        self.assertFalse(synthesis.is_processing)
        self.assertTrue(synthesis.cancel_button.isHidden())
        self.assertEqual(synthesis.status_label.text(), "已取消合成")

    def test_log_viewer_handles_missing_file_and_stops_polling_after_close(self):
        with patch("app.view.log_window.LOG_PATH", self.root):
            window = LogWindow()
            self.addCleanup(window.deleteLater)
            window.setAttribute(Qt.WA_DontShowOnScreen, True)
            window.show()
            self.assertIn("暂无日志", window.log_text.toPlainText())
            path = self.root / "app.log"
            path.write_text("test log\n", encoding="utf-8")
            window.update_log()
            self.assertIn("test log", window.log_text.toPlainText())
            window.close()
            self.assertFalse(window.timer.isActive())

    def test_subtitle_only_review_and_sensitive_fields(self):
        with patch.object(cfg, "save"):
            source = self.root / "script.srt"
            data = ASRData([ASRDataSeg("subtitle", 0, 100)])
            data.save(str(source))
            review = SubtitleReviewInterface()
            self.addCleanup(review.deleteLater)
            review.load_subtitle_file(str(source))
            self.assertEqual(review.confirm_synthesis_btn.text(), "保存字幕")
            api = WhisperAPISettingWidget()
            self.addCleanup(api.deleteLater)
            self.assertEqual(api.api_key_card.lineEdit.echoMode(), QLineEdit.Password)
            review.close()
        for name in ("../test", "test:bad", "CON", "invalid."):
            self.assertFalse(valid_style_name(name))
