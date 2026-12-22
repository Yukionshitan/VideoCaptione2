import errno
import hashlib
import os
import re
import subprocess
import tempfile
from collections import deque
from contextlib import suppress

from PyQt5.QtCore import pyqtSignal

from app.config import CACHE_PATH
from app.core.utils.cancellation import check_cancelled, kill_process, start_process
from app.thread.cancellable_thread import AuxiliaryThread, cancellable_run


def _verify_file_digest(path, expected_sha: str) -> bool:
    expected = str(expected_sha or "").strip().lower()
    if not expected:
        return True
    algo = "sha256" if len(expected) == 64 else ("sha1" if len(expected) == 40 else "")
    if not algo:
        raise ValueError(f"Unsupported checksum length: {len(expected)}")
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            check_cancelled()
            h.update(chunk)
    return h.hexdigest().lower() == expected


def _build_aria2c_command(url: str, temp_dir, filename: str) -> list[str]:
    cmd = [
        'aria2c',
        '--show-console-readout=false',
        '--summary-interval=1',
        '-x2',
        '-s2',
        '--connect-timeout=10',  # 连接超时时间10秒
        '--timeout=10',          # 数据传输超时时间10秒
        '--max-tries=2',         # 最大重试次数2次
        '--retry-wait=1',        # 重试等待时间1秒
        '--continue=true',       # 开启断点续传
        '--auto-file-renaming=false',
        '--allow-overwrite=true',
    ]
    try:
        import certifi

        ca_bundle = certifi.where()
        if ca_bundle and os.path.isfile(ca_bundle):
            cmd.append(f'--ca-certificate={ca_bundle}')
    except Exception:
        pass
    cmd.extend([f'--dir={temp_dir}', f'--out={filename}', url])
    return cmd


class DownloadWorker(AuxiliaryThread):
    progress = pyqtSignal(float, str)
    error = pyqtSignal(str)
    completed = False
    failure = ""

    @cancellable_run
    def run(self):
        try:
            self.execute()
            check_cancelled()
            self.completed = True
        except Exception as exc:
            check_cancelled()
            self.failure = str(exc) or type(exc).__name__
            self.error.emit(self.failure)

    def stream(self, command, on_line=None, *, failure_label="下载失败"):
        """Drain both streams, retaining only a bounded diagnostic tail."""
        tail = deque(maxlen=6)
        process = start_process(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            for line in iter(process.stdout.readline, ""):
                check_cancelled()
                if line.strip():
                    tail.append(line.strip()[-300:])
                    if on_line is not None:
                        on_line(line)
            code = process.poll()
            if code is None:
                code = process.wait()
            check_cancelled()
            if code:
                raise RuntimeError(f"{failure_label}（退出码 {code}）\n" + "\n".join(tail))
        finally:
            try:
                if process.poll() is None:
                    kill_process(process)
                    with suppress(subprocess.TimeoutExpired, OSError):
                        process.wait(timeout=5)
            finally:
                if hasattr(process.stdout, "close"):
                    with suppress(OSError, ValueError):
                        process.stdout.close()


class FileDownloadThread(DownloadWorker):
    def __init__(self, url, save_path, *, expected_sha: str = ""):
        super().__init__()
        self.url = url
        self.save_path = save_path
        self.expected_sha = str(expected_sha or "").strip()

    def _progress(self, line):
        match = re.search(r"\[#.*?\((\d+(?:\.\d+)?)%\)", line)
        if not match:
            return
        speed = re.search(r"DL:([^\s\]]+)", line)
        eta = re.search(r"ETA:([^\s\]]+)", line)
        self.progress.emit(float(match[1]), f"速度: {speed[1] if speed else '0'}/s, 剩余时间: {eta[1] if eta else '—'}")

    def execute(self):
        temp_dir = CACHE_PATH / "aria2c_download_cache"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_file = temp_dir / os.path.basename(self.save_path)
        self.progress.emit(0, self.tr("正在连接..."))
        self.stream(_build_aria2c_command(self.url, temp_dir, temp_file.name), self._progress)
        if not temp_file.is_file() or not temp_file.stat().st_size:
            raise ValueError(self.tr("下载未生成有效文件，请重试"))
        if self.expected_sha and not _verify_file_digest(temp_file, self.expected_sha):
            temp_file.unlink(missing_ok=True)
            raise ValueError(self.tr("下载文件校验失败，已清理损坏文件，请重试"))
        check_cancelled()
        os.makedirs(os.path.dirname(os.path.abspath(self.save_path)), exist_ok=True)
        try:
            os.replace(temp_file, self.save_path)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # A portable data root can be on a different drive from the executable.
            self._publish_across_volumes(temp_file)

    def _publish_across_volumes(self, source):
        staged = tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(self.save_path)), delete=False)
        try:
            with staged, source.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    check_cancelled()
                    staged.write(chunk)
            check_cancelled()
            os.replace(staged.name, self.save_path)
            source.unlink(missing_ok=True)
        finally:
            if os.path.exists(staged.name):
                os.unlink(staged.name)
