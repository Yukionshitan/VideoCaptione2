"""One download/install job per dialog type, released on native thread exit."""
from qfluentwidgets import MessageBoxBase


class DownloadDialogBase(MessageBoxBase):
    is_downloading = False
    _active_worker = None
    _closing = False

    def _start_worker(self, worker, progress, success, failure):
        cls = type(self)
        cls.is_downloading = True
        self._active_worker = worker
        self._progress_callback = progress

        self._success_callback = success
        self._failure_callback = failure
        worker.progress.connect(self._show_worker_progress)
        # Release the type-wide lock even if the dialog is destroyed during cancellation.
        worker.finished.connect(lambda: setattr(cls, "is_downloading", False))
        worker.finished.connect(self._worker_finished)
        worker.finished.connect(worker.deleteLater)
        self.destroyed.connect(worker.stop)
        try:
            worker.start()
        except Exception as exc:
            cls.is_downloading = False
            worker.failure = str(exc)
            worker.deleteLater()
            self._worker_finished()

    def _worker_finished(self):
        worker, self._active_worker = self._active_worker, None
        success, self._success_callback = self._success_callback, None
        failure, self._failure_callback = self._failure_callback, None
        self._progress_callback = None
        if self._closing or worker.cancel_token.event.is_set():
            return
        if worker.completed:
            success()
        else:
            failure(worker.failure or self.tr("任务未完成"))

    def _show_worker_progress(self, value, message):
        if not self._closing and self.sender() is self._active_worker and self._progress_callback:
            self._progress_callback(int(value), message)

    def _on_dialog_reject(self):
        self._closing = True
        if self._active_worker is not None:
            self._active_worker.stop()

    def done(self, result):
        # MaskDialogBase delays the rejected signal until its fade-out completes.
        self._on_dialog_reject()
        super().done(result)

    def closeEvent(self, event):
        self._on_dialog_reject()
        super().closeEvent(event)
