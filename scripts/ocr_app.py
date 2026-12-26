"""Non-modal GPU OCR job. Loaded only from the transcription page."""
import json
import os
from pathlib import Path

from PyQt5.QtCore import QObject, QProcess, pyqtSignal

from app.config import MODEL_PATH
from app.core.subtitle_media import remember_media
from app.core.task_factory import TaskFactory
from app.core.utils.logger import setup_logger
from scripts.ocr_export import export

ROOT = Path(__file__).resolve().parents[1]
logger = setup_logger(__name__)


def default_model():
    override = os.environ.get("VIDEOCAPTIONER_MANGA_OCR_MODEL")
    local = MODEL_PATH / "manga_ocr"
    if override or local.is_dir():
        return Path(override or local)
    # Optional external weights, machine-specific and excluded from Git.
    try:
        location = (ROOT / ".ocr-model.local").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return local
    return Path(location) if location else local


class OcrJob(QObject):
    progress = pyqtSignal(int, str)
    detail = pyqtSignal(str)
    completed = pyqtSignal(object)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, task, model, parent=None):
        super().__init__(parent)
        self.task = task
        self.model = Path(model)
        self.duration = 0
        self.rows = []
        self.device = ""
        self.pending = bytearray()
        self.errors = bytearray()
        self.aborted = False
        self.invalid = ""
        self.done = False
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self.collect)
        self.process.readyReadStandardError.connect(self.diagnostics)
        self.process.finished.connect(self.finish)
        self.process.errorOccurred.connect(self.process_error)

    def start(self):
        if not (all((self.model / f).is_file() for f in ("config.json", "vocab.txt"))
                and any((self.model / f).is_file() for f in ("pytorch_model.bin", "model.safetensors"))):
            self.fail("模型目录缺少 MangaOCR 权重、配置或字典，请在转录页修改路径")
            return
        self.progress.emit(0, "正在初始化 NVDEC")
        self.process.start(str(ROOT / "runtime/python.exe"), [
            "-B", "-X", "utf8", str(ROOT / "scripts/ocr_worker.py"),
            str(self.task.file_path), str(self.model), "manga"])

    def stop(self):
        if not self.done:
            self.aborted = True
            if self.process.state() == QProcess.NotRunning:
                self.finish(0, QProcess.NormalExit)
            else:
                self.process.kill()

    def process_error(self, code):
        if code == QProcess.FailedToStart:
            self.fail("无法启动 OCR 进程：" + self.process.errorString())

    def fail(self, message):
        if not self.done:
            self.done = True
            self.error.emit(message)
            self.deleteLater()

    def collect(self):
        while self.process.canReadLine():
            try:
                row = json.loads(bytes(self.process.readLine()))
                if not isinstance(row, dict) or not {"start", "end", "text", "confidence"} <= row.keys():
                    raise ValueError("OCR 返回数据不完整")
                self.rows.append(row)
            except (ValueError, TypeError) as exc:
                self.invalid = str(exc)
                self.process.kill()
                return

    def diagnostics(self):
        self.pending.extend(bytes(self.process.readAllStandardError()))
        while b"\n" in self.pending:
            raw, _, tail = self.pending.partition(b"\n")
            self.pending[:] = tail
            line = raw.decode("utf8", "replace").strip()
            if line.startswith("MangaOCR CUDA FP16: "):
                self.device = line.partition(": ")[2]
                self.detail.emit(self.device + " · CUDA FP16 + NVDEC")
                logger.info("MangaOCR CUDA FP16 + NVDEC · %s", self.device)
            elif line.startswith("NVDEC ") and line[6:].isdigit():
                sec = int(line[6:]) // 1000
                pct = min(99, int(100 * sec / self.duration)) if self.duration else 0
                self.progress.emit(pct, f"硬字幕 OCR · {sec // 60:02d}:{sec % 60:02d} · {len(self.rows)} 条")
            else:
                self.errors.extend(raw + b"\n")
                del self.errors[:-4096]

    def finish(self, code, status):
        if self.done:
            return
        if self.aborted:
            self.done = True
            self.cancelled.emit()
            self.deleteLater()
            return
        try:
            self.diagnostics()
            self.collect()
            if self.invalid or self.process.bytesAvailable():
                raise ValueError(self.invalid or "OCR 结果不完整")
            if status != QProcess.NormalExit or code:
                error = (self.errors + self.pending).decode("utf8", "replace").strip()
                logger.error("GPU OCR 进程失败：%s", error)
                detail = error.splitlines()[-1] if error else self.process.errorString()
                raise RuntimeError("GPU OCR 失败，未回退 CPU。\n" + detail[:400])
            if self.rows and not self.device:
                raise RuntimeError("未收到 MangaOCR CUDA 设备信息，已停止导出")
            video = Path(self.task.file_path)
            dest = TaskFactory.work_project_dir(str(video)) / "subtitle" / (video.stem + ".ocr.srt")
            output, count, review = export(self.rows, dest, gpu=self.device)
            self.task.output_path = str(output)
            remember_media(output, video)
            self.detail.emit(f"{self.device} · 共 {count} 条，低分 {review} 条")
            logger.info("MangaOCR 完成 %s · %d 条，低分 %d 条", self.device, count, review)
        except Exception as exc:
            self.fail(str(exc))
            return
        self.done = True
        self.completed.emit(self.task)
        self.deleteLater()
