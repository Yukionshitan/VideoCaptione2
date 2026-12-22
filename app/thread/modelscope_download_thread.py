"""Keep ModelScope's stdout, stderr and download threads in a child process."""
import re
import sys
from pathlib import Path

from app.config import ROOT_PATH
from app.thread.file_download_thread import DownloadWorker


class ModelscopeDownloadThread(DownloadWorker):
    def __init__(self, model_id, save_path):
        super().__init__()
        self.model_id = model_id
        self.save_path = save_path

    def _progress(self, line):
        match = re.search(r"(\d+)%\|", line)
        if match:
            filename = re.search(r"\[(.*?)\]:", line)
            name = filename[1] if filename else self.model_id
            self.progress.emit(int(match[1]), f"正在下载 {name}: {match[1]}%")

    def execute(self):
        bundled = ROOT_PATH.parent / "runtime" / "python.exe"
        python = str(bundled) if bundled.is_file() else sys.executable
        self.progress.emit(0, "开始下载...")
        self.stream([
            python, "-B", "-X", "utf8", "-u", "-c",
            "import sys; from modelscope.hub.snapshot_download import snapshot_download; "
            "snapshot_download(sys.argv[1], local_dir=sys.argv[2])",
            self.model_id, str(self.save_path),
        ], self._progress)
        model = Path(self.save_path) / "model.bin"
        if not model.is_file() or not model.stat().st_size:
            raise RuntimeError("模型下载不完整，未找到 model.bin")
        self.progress.emit(100, "下载完成")
