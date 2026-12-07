import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application
from PyQt5 import sip
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLineEdit
from qfluentwidgets import InfoBar
from qfluentwidgets.common.config import QConfig
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.entities import BatchTaskType, SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.translate import BaseTranslator
from app.core.utils.cancellation import CancellationToken, TaskCancelled, cancellation_scope, run_process
from app.core.utils.faster_whisper_runtime import ProgramInfo
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.thread.cancellable_thread import _running_threads
from app.thread.subtitle_thread import SubtitleThread
from app.thread.transcript_thread import TranscriptThread
from app.view.subtitle_interface import SubtitleInterface
from app.view.transcription_interface import VideoInfoCard


def settle(predicate=lambda: False, timeout=.1):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        application.processEvents()
        if predicate():
            return True
        time.sleep(.005)
    return bool(predicate())


class ReviewFixTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        for target in ("app.thread.subtitle_thread.DatabaseManager", "app.thread.subtitle_thread.ServiceUsageManager",
                       "app.thread.transcript_thread.DatabaseManager", "app.thread.transcript_thread.ServiceUsageManager",
                       "app.core.subtitle_processor.translate.CacheManager"):
            self.stack.enter_context(patch(target))
        self.stack.enter_context(patch.object(QConfig, "save"))
        for method in ("success", "error", "info", "warning"):
            self.stack.enter_context(patch.object(InfoBar, method))
        self.source = self.root / "source.srt"
        ASRData([ASRDataSeg(f"Original sentence {n}", n*1000, n*1000+800)
                 for n in range(1, 5)]).to_srt(save_path=str(self.source))
        self.widgets = []

    def tearDown(self):
        for widget in self.widgets:
            if hasattr(widget, "task_progress"):
                widget.task_progress.reset()
            sip.delete(widget)
        self.stack.close()

    def editor(self):
        widget = SubtitleInterface()
        widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.widgets.append(widget)
        widget.load_subtitle_file(str(self.source))
        return widget

    def task(self, **options):
        return SubtitleTask(subtitle_path=str(self.source), output_path=str(self.root / "result.srt"),
                            need_next_task=False, subtitle_config=SubtitleConfig(
                                need_split=False, subtitle_layout="原文在上", **options))

    def test_noncontiguous_merge_keeps_unselected_rows_and_translation(self):
        widget = self.editor()
        widget.model.setData(widget.model.index(1, 3), "KEEP TRANSLATION")
        widget.merge_selected_rows([2, 0, 2])
        rows = list(widget.model._data.values())
        self.assertEqual([row["original_subtitle"] for row in rows],
                         ["Original sentence 1 Original sentence 3", "Original sentence 2", "Original sentence 4"])
        self.assertEqual(rows[1]["translated_subtitle"], "KEEP TRANSLATION")
        widget.set_processing(True)
        widget.merge_selected_rows([0, 1])
        self.assertEqual(widget.model.rowCount(), 3)
        widget.set_processing(False)

    def test_edit_then_process_uses_snapshot_and_leaves_original_file_intact(self):
        widget = self.editor()
        widget.model.setData(widget.model.index(0, 2), "USER CORRECTION")
        task = self.task()
        with patch("app.view.subtitle_interface.TaskFactory.create_subtitle_task", return_value=task), \
                patch.object(SubtitleThread, "start", lambda worker: worker.run()):
            widget.start_subtitle_optimization()
        self.assertIn("USER CORRECTION", Path(task.output_path).read_text(encoding="utf-8"))
        self.assertNotIn("USER CORRECTION", self.source.read_text(encoding="utf-8"))
        widget.model.setData(widget.model.index(0, 2), "LATER EDIT")
        self.assertEqual(task.subtitle_data["1"]["original_subtitle"], "USER CORRECTION")

    def test_live_cell_editor_is_committed_before_start(self):
        widget = self.editor()
        widget.resize(900, 600)
        widget.show()
        settle()
        index = widget.model.index(0, 2)
        widget.subtitle_table.setCurrentIndex(index)
        widget.subtitle_table.edit(index)
        settle()
        editors = widget.subtitle_table.findChildren(QLineEdit)
        self.assertTrue(editors)
        editors[0].setText("UNCOMMITTED EDIT")
        editors[0].setFocus()
        task = self.task()
        with patch("app.view.subtitle_interface.TaskFactory.create_subtitle_task", return_value=task), \
                patch.object(SubtitleThread, "start", lambda worker: worker.run()):
            widget.start_subtitle_optimization()
        self.assertIn("UNCOMMITTED EDIT", Path(task.output_path).read_text(encoding="utf-8"))

    def test_split_disabled_never_requests_llm_for_short_cues(self):
        ASRData([ASRDataSeg("Yes", 0, 500), ASRDataSeg("No", 1000, 1500)]).to_srt(save_path=str(self.source))
        task = self.task()
        worker = SubtitleThread(task)
        errors = []
        worker.error.connect(errors.append)
        with patch.object(worker, "_setup_api_config") as setup, patch("app.thread.subtitle_thread.SubtitleSplitter") as splitter:
            worker.run()
        setup.assert_not_called()
        splitter.assert_not_called()
        self.assertFalse(errors)
        self.assertEqual(len(ASRData.from_subtitle_file(task.output_path)), 2)

    def test_failed_or_incomplete_translation_never_publishes_completion(self):
        for response in (RuntimeError("HTTP 503"), {"1": "only one"}, {"1": "ERROR"}):
            with self.subTest(response=response):
                class Translator(BaseTranslator):
                    def _translate_chunk(self, chunk):
                        if isinstance(response, Exception):
                            raise response
                        return response
                translator = Translator(thread_num=1)
                task = self.task(need_translate=True, translator_service=TranslatorServiceEnum.GOOGLE)
                Path(task.output_path).write_text("EXISTING RESULT", encoding="utf-8")
                worker = SubtitleThread(task)
                errors, done, progress = [], [], []
                worker.error.connect(errors.append)
                worker.finished.connect(lambda *args: done.append(args))
                worker.progress.connect(lambda value, message: progress.append(value))
                try:
                    with patch("app.thread.subtitle_thread.TranslatorFactory.create_translator", return_value=translator):
                        worker.run()
                    self.assertTrue(errors)
                    self.assertFalse(done)
                    self.assertNotIn(100, progress)
                    self.assertEqual(Path(task.output_path).read_text(encoding="utf-8"), "EXISTING RESULT")
                finally:
                    translator.stop()

    def test_vtt_export_preserves_layout_timestamps_and_first_cue_on_reload(self):
        data = ASRData([ASRDataSeg("A < B & C", 1234, 2345, "译文一"),
                        ASRDataSeg("second", 3600001, 3601002, "译文二"), ASRDataSeg("invalid", 3, 3)])
        for layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
            with self.subTest(layout=layout):
                output = self.root / "字幕.vtt"
                data.save(str(output), layout=layout)
                text = output.read_text(encoding="utf-8")
                self.assertTrue(text.startswith("WEBVTT\n\n"))
                recovered = ASRData.from_subtitle_file(str(output))
                self.assertEqual(len(recovered), 2)
                self.assertEqual((recovered.segments[0].start_time, recovered.segments[0].end_time), (1234, 2345))
                first = next(segment for segment in data if segment.end_time > segment.start_time)
                self.assertEqual(recovered.segments[0].text, ASRData([first]).to_txt(layout=layout))
        without_ids = ASRData.from_vtt("WEBVTT\n\n00:01.200 --> 00:02.300\nfirst\n\n00:03.000 --> 00:04.000\nsecond\n")
        self.assertEqual([s.text for s in without_ids], ["first", "second"])

    def test_cancel_running_transcription_cannot_write_or_finish_or_chain(self):
        entered, release = threading.Event(), threading.Event()
        def recognize(*args, **kwargs):
            entered.set()
            release.wait(3)
            return ASRData([ASRDataSeg("late output", 0, 1000)])
        media = self.root / "media.wav"
        media.touch()
        batch = BatchProcessThread()
        item = BatchTask(str(media), BatchTaskType.TRANSCRIBE)
        completed = []
        batch.task_completed.connect(completed.append)
        with patch("app.thread.transcript_thread.video2audio", return_value=True), \
                patch("app.thread.transcript_thread.transcribe", side_effect=recognize):
            try:
                batch.add_task(item)
                self.assertTrue(settle(entered.is_set, 2))
                worker = item.current_thread
                batch.stop_task(str(media))
                release.set()
                self.assertTrue(settle(lambda: not worker.isRunning(), 2))
                self.assertTrue(settle(lambda: worker not in _running_threads, 2))
                batch.on_full_process_finished(item, worker.task)
                self.assertNotIn(str(media), batch.current_tasks)
                self.assertFalse(media.with_suffix(".srt").exists())
                self.assertFalse(completed)
            finally:
                release.set()
                batch.stop_all()
                if item.current_thread:
                    item.current_thread.wait(2000)
                settle()

    def test_clear_queue_does_not_wait_for_a_blocked_worker(self):
        batch = BatchProcessThread()
        worker = Mock()
        worker.isRunning.return_value = True
        batch.threads.append(worker)
        batch.stop_all()
        worker.stop.assert_called_once()
        worker.wait.assert_not_called()

    def test_cancel_during_stage_creation_does_not_restore_removed_task(self):
        batch = BatchProcessThread()
        item = BatchTask(str(self.source), BatchTaskType.TRANS_SUB)
        batch.current_tasks[item.file_path] = item
        worker = Mock()
        def create(*args, **kwargs):
            batch.stop_task(item.file_path)
            return Mock()
        with patch.object(batch.factory, "create_transcript_and_subtitle_task"), \
                patch.object(batch.factory, "create_transcribe_task", side_effect=create), \
                patch("app.thread.batch_process_thread.TranscriptThread", return_value=worker):
            batch._handle_trans_sub_task(item)
        self.assertNotIn(item.file_path, batch.current_tasks)
        worker.stop.assert_called_once()
        self.assertIn(worker, batch._retiring_threads)

    def test_translation_cancellation_prevents_retries_and_late_updates(self):
        attempts, updates = [], []
        class Translator(BaseTranslator):
            def _translate_chunk(self, chunk):
                attempts.append(chunk)
                self.stop()
                raise RuntimeError("slow request failed after cancellation")
        translator = Translator(thread_num=1, retry_times=3, update_callback=updates.append)
        try:
            with self.assertRaisesRegex(RuntimeError, "翻译已取消"):
                translator._safe_translate_chunk({"1": "source"})
            self.assertEqual(len(attempts), 1)
            self.assertFalse(updates)
        finally:
            translator.stop()

    def test_review_progress_displays_stage_instead_of_stuck_99_percent(self):
        widget = VideoInfoCard()
        self.widgets.append(widget)
        widget.on_transcript_progress(99, "复查异常片段 2/4（已用 12 秒）")
        self.assertEqual(widget.progress_label.text(), "复查中")
        self.assertFalse(widget.busy_ring.isHidden())
        widget.on_transcript_progress(100, "转录完成")
        self.assertEqual(widget.progress_label.text(), "100%")

    def test_cancel_kills_owned_real_subprocess_and_prevents_output(self):
        token = CancellationToken()
        marker = self.root / "should-not-exist.txt"
        ready = self.root / "ready.txt"
        code = "import pathlib,time,sys;pathlib.Path(sys.argv[1]).touch();time.sleep(10);pathlib.Path(sys.argv[2]).touch()"
        errors = []
        def work():
            try:
                with cancellation_scope(token):
                    run_process([sys.executable, "-c", code, str(ready), str(marker)], capture_output=True,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            except TaskCancelled:
                errors.append("cancelled")
        thread = threading.Thread(target=work)
        thread.start()
        try:
            self.assertTrue(settle(ready.exists, 2))
            token.cancel()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, ["cancelled"])
            self.assertFalse(marker.exists())
        finally:
            token.cancel()
            thread.join(2)

    def test_multiple_repair_clips_share_one_model_process_and_keep_offsets(self):
        engine = object.__new__(FasterWhisperASR)
        engine.audio_path = str(self.root / "original.wav")
        engine.repair_model = "large-v3"
        engine.language = "en"
        engine.last_run = {}
        engine.hallucination_config = {}
        engine.phrase_catalog = None
        commands = []
        def command(audio, **kwargs):
            return ["engine.exe", "-m", "large-v3", str(audio), "-l", "en", "-o", "source"]
        def execute(cmd, **kwargs):
            commands.append(cmd)
            if cmd[0] == "engine.exe":
                if kwargs.get("heartbeat"):
                    kwargs["heartbeat"](1)
                for path in [Path(value) for value in cmd if value.endswith(".wav")]:
                    path.with_suffix(".srt").write_text(ASRData([ASRDataSeg("repaired speech", 8200, 9000)]).to_srt(), encoding="utf-8")
                    path.with_suffix(".json").write_text('{"segments": []}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "")
        progress = []
        with patch.object(engine, "_build_command", side_effect=command), \
                patch("app.core.bk_asr.faster_whisper.run_process", side_effect=execute):
            results = engine._retranscribe_many([(15000, 18000), (30000, 33000)], lambda n, msg: progress.append(msg))
        self.assertEqual(sum(cmd[0] == "engine.exe" for cmd in commands), 1)
        self.assertEqual(results[(15000, 18000)][0].start_time, 15200)
        self.assertEqual(results[(30000, 33000)][0].start_time, 30200)
        self.assertTrue(any("0/2" in message for message in progress))
        self.assertIn("2/2", progress[-1])
        self.assertEqual(engine.last_run["repair"]["model_loads"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
