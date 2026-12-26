"""Keep cancelled workers alive until their native QThread actually finishes."""
from functools import wraps

from PyQt5 import sip
from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot

from app.core.utils.cancellation import CancellationToken, TaskCancelled, cancellation_scope
from app.core.utils.logger import setup_logger

logger = setup_logger("cancellable_thread")
_running_threads = set()


class _ThreadRegistry(QObject):
    @pyqtSlot()
    def release(self):
        worker = self.sender()
        # A queued notification can belong to a previous run of this object.
        if worker is not None and not worker.isRunning():
            _running_threads.discard(worker)


# Imported on the application thread. Batch workers are constructed inside a
# scheduler without a Qt event loop, so cleanup must be delivered here.
_thread_registry = _ThreadRegistry()


def cancellable_run(method):
    @wraps(method)
    def run(self):
        try:
            with cancellation_scope(self.cancel_token):
                return method(self)
        except TaskCancelled:
            self.cancelled.emit()
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            logger.exception("工作线程捕获未处理异常: %s", exc)
            error_signal = getattr(self, "error", None)
            if error_signal is not None:
                try:
                    error_signal.emit(str(exc) or type(exc).__name__)
                except Exception:
                    pass
    return run


class CancellableThread(QThread):
    cancelled = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.cancel_token = CancellationToken()
        # Subclasses use a result-bearing 'finished' signal. This is the native
        # no-argument signal, emitted only when run() has actually returned.
        QThread.finished.__get__(self).connect(_thread_registry.release, Qt.QueuedConnection)

    def start(self, *args, **kwargs):
        _running_threads.add(self)
        try:
            super().start(*args, **kwargs)
        except BaseException:
            _running_threads.discard(self)
            raise

    # A native slot disconnects from the owner's destroyed signal on Qt deletion,
    # even if a Python reference to the finished worker is still held.
    @pyqtSlot()
    def stop(self):
        self.cancel_token.cancel(async_kill=True)
        self.requestInterruption()

    @classmethod
    def stop_pending(cls, *, wait=False):
        """Cancel the entire snapshot before joining any one worker.

        Poll with wait(0) during normal close. Only block if Qt is already
        leaving its event loop and another timer tick is impossible.
        """
        workers = []
        for worker in tuple(_running_threads):
            if not isinstance(worker, cls):
                continue
            if sip.isdeleted(worker):
                _running_threads.discard(worker)
                continue
            if worker.isRunning() and not worker.cancel_token.event.is_set():
                worker.stop()
            workers.append(worker)
        if wait:
            for worker in workers:
                worker.wait()
            return False
        return any(not worker.wait(0) for worker in workers)


class AuxiliaryThread(CancellableThread):
    """Short-lived UI workers registered alongside the main task workers."""
