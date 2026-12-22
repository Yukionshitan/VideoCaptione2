"""One process-local GPU decoder. The parent owns its entire lifetime."""
import atexit
from contextlib import suppress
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
        proc, log = self._process, self._log
        self._process = self._log = self._signature = None
        try:
            if proc is not None and proc.poll() is None:
                kill_process(proc)
                proc.wait(timeout=5)
        finally:
            if proc is not None and proc.stdin is not None:
                with suppress(OSError):
                    proc.stdin.close()
            if log is not None:
                with suppress(OSError):
                    log.close()

    def _stderr_tail(self):
        if self._log is not None:
            with suppress(OSError, ValueError):
                size = self._log.seek(0, os.SEEK_END)
                self._log.seek(max(0, size - 2048))
                return self._log.read(2048)
        return b""

    def _start(self, command, env, signature):
        self._log = tempfile.TemporaryFile(dir=env.get("TEMP"))
        self._process = subprocess.Popen(
            [*command, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=self._log, env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        register_task_process(self._process)
        self._signature = signature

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
                reused = (self._process is not None and self._process.poll() is None
                          and signature == self._signature)
                if not reused:
                    self._stop()
                    try:
                        self._start(command, env, signature)
                    except OSError:
                        self._stop()
                        return False

                started = time.monotonic()
                message = json.dumps([str(p.resolve()) for p in (manifest, output, marker)], ensure_ascii=False)
                request = (message + "\n").encode("utf-8")
                prior_tail = b""
                for attempt in range(2):
                    check_cancelled()
                    proc = self._process
                    try:
                        proc.stdin.write(request)
                        proc.stdin.flush()
                        break
                    except BrokenPipeError as exc:
                        tail = self._stderr_tail() or prior_tail
                        if attempt or not reused or marker.exists() or output.exists():
                            exc.stderr = tail
                            raise
                        # Only a broken initial send to an idle worker is safe to retry.
                        prior_tail = tail
                        self._stop()
                        check_cancelled()
                        try:
                            self._start(command, env, signature)
                        except OSError as restart_error:
                            restart_error.stderr = prior_tail
                            raise
                next_update = 0
                while not marker.exists():
                    check_cancelled()
                    if proc.poll() is not None:
                        raise subprocess.CalledProcessError(
                            proc.returncode, command, stderr=self._stderr_tail() or prior_tail)
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        raise subprocess.TimeoutExpired(command, timeout, stderr=self._stderr_tail() or prior_tail)
                    if heartbeat and elapsed >= next_update:
                        heartbeat(elapsed)
                        next_update = elapsed + 1
                    time.sleep(.05)
                check_cancelled()
                # The completion marker ends the worker's writes for this batch.
                self._log.seek(0)
                self._log.truncate()
                self._timer = threading.Timer(self.idle_seconds, self._expire)
                self._timer.daemon = True
                self._timer.start()
                return True
            except BaseException:
                with suppress(OSError, subprocess.TimeoutExpired):
                    self._stop()
                raise
            finally:
                marker.unlink(missing_ok=True)


gpu_session = QwenGpuSession()
atexit.register(gpu_session.close)
