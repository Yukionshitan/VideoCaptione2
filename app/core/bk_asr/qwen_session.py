"""One process-local GPU decoder. The parent owns its entire lifetime."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

from app.core.utils.cancellation import check_cancelled, kill_process, register_task_process


def _signature(command):
    # Replacing weights, tokenizer, runtime or worker invalidates the loaded model.
    folder = Path(command[-1])
    paths = [Path(command[0]), Path(command[-2]), *sorted(folder.iterdir())]
    stamps = []
    for path in paths:
        if path.is_file():
            stat = path.stat()
            stamps.append((path.name, stat.st_size, stat.st_mtime_ns, stat.st_ino))
    return tuple(command), tuple(stamps)


class QwenGpuSession:
    def __init__(self, idle_seconds=90):
        self.idle_seconds = idle_seconds
        self._lock = threading.Lock()
        self._process = self._timer = self._log = self._signature = None

    def _stop(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        proc = self._process
        if proc is not None:
            if proc.poll() is None:
                kill_process(proc)
                proc.wait(timeout=5)
            try:
                proc.stdin.close()
            except OSError:
                pass  # The worker may already have closed the pipe.
            self._process = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def close(self):
        with self._lock:
            self._stop()

    def _expire(self):
        with self._lock:
            # A late callback must never evict a more recent job.
            if self._timer is threading.current_thread():
                self._stop()

    def run(self, command, manifest, output, *, timeout, heartbeat, env):
        """Return False only if startup failed before a request was sent."""
        with self._lock:
            check_cancelled()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            marker = output.with_name(f".qwen-{uuid4().hex}.done")
            try:
                signature = _signature(command)
                if (self._process is None or self._process.poll() is not None
                        or signature != self._signature):
                    self._stop()
                    try:
                        self._log = tempfile.TemporaryFile(dir=env.get("TEMP"))
                        self._process = subprocess.Popen(
                            [*command, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=self._log, env=env,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                        )
                    except OSError:
                        self._stop()
                        return False
                    # Do not attach a shared worker to the first task's cancellation token.
                    register_task_process(self._process)
                    self._signature = signature

                proc = self._process
                started = time.monotonic()
                message = json.dumps([str(p.resolve()) for p in (manifest, output, marker)], ensure_ascii=False)
                proc.stdin.write((message + "\n").encode("utf-8"))
                proc.stdin.flush()
                next_update = 0
                while not marker.exists():
                    check_cancelled()
                    if proc.poll() is not None:
                        self._log.seek(max(0, self._log.tell() - 2048))
                        raise subprocess.CalledProcessError(proc.returncode, command, stderr=self._log.read(2048))
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if heartbeat and elapsed >= next_update:
                        heartbeat(elapsed)
                        next_update = elapsed + 1
                    time.sleep(.05)
                check_cancelled()
                self._timer = threading.Timer(self.idle_seconds, self._expire)
                self._timer.daemon = True
                self._timer.start()
                return True
            except BaseException:
                self._stop()
                raise
            finally:
                marker.unlink(missing_ok=True)


gpu_session = QwenGpuSession()
atexit.register(gpu_session.close)
