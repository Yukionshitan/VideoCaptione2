"""Cooperative task cancellation and ownership of task subprocesses."""
import subprocess
import threading
import time
from contextlib import contextmanager

import psutil
import requests


class TaskCancelled(Exception):
    pass


_state = threading.local()
_registry_lock = threading.Lock()
_tracked_processes: list[subprocess.Popen] = []


def register_task_process(process) -> None:
    """Register a task-owned subprocess so exit cleanup only terminates app workers."""
    with _registry_lock:
        _tracked_processes[:] = [p for p in _tracked_processes if p.poll() is None]
        if process not in _tracked_processes:
            _tracked_processes.append(process)


def terminate_tracked_processes(timeout: float = 2.0) -> int:
    """Terminate all registered task subprocess trees without killing unrelated children (e.g. browsers)."""
    with _registry_lock:
        processes = list(_tracked_processes)
        _tracked_processes.clear()
    ps_targets = []
    killed = 0
    for proc in processes:
        if proc.poll() is not None:
            continue
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int):
            try:
                parent = psutil.Process(pid)
                for child in parent.children(recursive=True):
                    ps_targets.append(child)
                    try:
                        child.kill()
                        killed += 1
                    except psutil.Error:
                        pass
                ps_targets.append(parent)
            except psutil.Error:
                pass
        try:
            proc.kill()
            killed += 1
        except OSError:
            pass
    if ps_targets:
        try:
            psutil.wait_procs(ps_targets, timeout=timeout)
        except psutil.Error:
            pass
    return killed


def kill_process(process):
    if process.poll() is not None:
        return
    # Only terminate children of this registered task process.
    if isinstance(process.pid, int):
        try:
            for child in psutil.Process(process.pid).children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
    try:
        process.kill()
    except OSError:
        pass


class CancellationToken:
    def __init__(self):
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._processes = []

    def check(self):
        if self.event.is_set():
            raise TaskCancelled("任务已取消")

    def track(self, process):
        register_task_process(process)
        with self._lock:
            self._processes = [p for p in self._processes if p.poll() is None]
            self._processes.append(process)
        if self.event.is_set():
            kill_process(process)

    def cancel(self, *, async_kill: bool = False):
        self.event.set()
        with self._lock:
            processes = tuple(self._processes)
        if not processes:
            return
        if async_kill:
            def _terminate_all():
                for proc in processes:
                    kill_process(proc)

            threading.Thread(
                target=_terminate_all,
                name="cancel-process-reaper",
                daemon=True,
            ).start()
            return
        for process in processes:
            kill_process(process)


@contextmanager
def cancellation_scope(token):
    previous = getattr(_state, "token", None)
    _state.token = token
    try:
        token.check()
        yield
    finally:
        _state.token = previous


def current_cancel_event():
    """Return the event for this thread's active task, if any."""
    token = getattr(_state, "token", None)
    return token.event if token is not None else None


def check_cancelled():
    token = getattr(_state, "token", None)
    if token is not None:
        token.check()


def request(method, url, **kwargs):
    """Stop between service requests and bound any in-flight network wait."""
    check_cancelled()
    kwargs.setdefault("timeout", (10, 60))
    response = requests.request(method, url, **kwargs)
    check_cancelled()
    return response


def start_process(*args, **kwargs):
    check_cancelled()
    process = subprocess.Popen(*args, **kwargs)
    register_task_process(process)
    token = getattr(_state, "token", None)
    if token is not None:
        token.track(process)
    return process


def run_process(*args, timeout=None, check=False, capture_output=False, heartbeat=None, **kwargs):
    """subprocess.run with cancellation and optional elapsed-time updates."""
    if getattr(_state, "token", None) is None and heartbeat is None:
        return subprocess.run(*args, timeout=timeout, check=check, capture_output=capture_output, **kwargs)
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process = start_process(*args, **kwargs)
    started = time.monotonic()
    next_update = 0
    try:
        while True:
            check_cancelled()
            elapsed = time.monotonic() - started
            if timeout is not None and elapsed >= timeout:
                raise subprocess.TimeoutExpired(process.args, timeout)
            if heartbeat is not None and elapsed >= next_update:
                heartbeat(elapsed)
                next_update = elapsed + 1
            try:
                stdout, stderr = process.communicate(timeout=min(.2, max(.001, timeout - elapsed)) if timeout else .2)
                break
            except subprocess.TimeoutExpired:
                continue
        check_cancelled()
        if check and process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args, stdout, stderr)
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
    except BaseException:
        kill_process(process)
        try:
            process.communicate(timeout=2.0)
        except (subprocess.TimeoutExpired, OSError, ValueError):
            kill_process(process)
        raise
    finally:
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()
