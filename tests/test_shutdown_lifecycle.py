"""Run the real Qt event loop in a child so quit() cannot end the test runner."""
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def exercise_shutdown(direct):
    sys.path.insert(0, str(ROOT / "tests"))
    import isolated_app_data  # noqa: F401
    from qt_test_support import application
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from app.core.task_scheduler import ResourceLane
    from app.thread.batch_process_thread import BatchTask, BatchTaskType
    from app.thread.cancellable_thread import CancellableThread, _running_threads
    from app.view.main_window import MainWindow

    release = threading.Event()
    preparing = threading.Event()
    results = []

    class Worker(CancellableThread):
        finished = pyqtSignal(str)

        def run(self):
            self.finished.emit("result")
            if direct:
                self.cancel_token.event.wait(5)
            else:
                release.wait(5)

    def prepare(task):
        preparing.set()
        release.wait(5)
        return ResourceLane.GPU, "transcription"

    with patch.object(MainWindow, "show", lambda w: w.setAttribute(Qt.WA_DontShowOnScreen)):
        window = MainWindow()
    page = window.batchProcessInterface
    scheduler = page.batch_thread
    worker = Worker()
    worker.finished.connect(results.append)
    worker.start()
    request = BatchTask("example.mp4", BatchTaskType.TRANSCRIBE)
    request.subtitle_output_path = "preserve.srt"
    page.add_task_to_table(request.file_path, request.task_type)
    state = []
    try:
        with patch.object(scheduler, "_prepare_entry_stage", side_effect=prepare), \
                patch.object(window, "_confirm_subtitle_close", side_effect=[False, True]) as confirm:
            if not direct:
                scheduler.add_task(request)
                assert preparing.wait(3)
            application.processEvents()
            assert results == ["result"] and worker in _running_threads
            if direct:
                QTimer.singleShot(0, application.quit)
            else:
                assert not window.close()  # decline the first prompt
                assert not worker.cancel_token.event.is_set() and not request.cancelled
                assert not window.close()  # confirmed, worker and scheduler still busy
                assert worker.cancel_token.event.is_set() and request.cancelled
                assert not window.close()  # repeated close must not prompt again
                page.batch_thread.task_checkpoint.emit()
                QTimer.singleShot(180, release.set)
                application.aboutToQuit.connect(
                    lambda: state.append((worker.isRunning(), scheduler.isRunning(), release.is_set()))
                )
            QTimer.singleShot(7000, lambda: application.exit(2))
            assert application.exec_() == 0
            assert worker.cancel_token.event.is_set() and worker.wait(0)
            if not direct:
                assert confirm.call_count == 2
                assert state == [(False, False, True)], state
                assert not scheduler.scheduler.pending_count()
                saved = json.loads(page._queue_path.read_text(encoding="utf-8"))
                assert saved["tasks"][0]["subtitle_output"] == "preserve.srt"
    finally:
        release.set()
        worker.stop()
        worker.wait(3000)
        scheduler.stop_all()
        scheduler.wait(3000)


class ShutdownLifecycleTests(unittest.TestCase):
    def run_probe(self, mode):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", __file__, mode],
            cwd=ROOT, capture_output=True, timeout=35, encoding="utf-8", errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Destroyed while thread is still running", result.stderr)

    def test_cancel_then_close_joins_workers_and_keeps_batch_snapshot(self):
        self.run_probe("close")

    def test_programmatic_quit_stops_detached_worker(self):
        self.run_probe("direct")


if __name__ == "__main__":
    if sys.argv[1:] in (["close"], ["direct"]):
        exercise_shutdown(sys.argv[1] == "direct")
    else:
        unittest.main()
