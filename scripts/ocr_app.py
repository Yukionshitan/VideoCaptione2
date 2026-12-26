"""Non-modal GPU OCR job. Loaded only from the transcription page."""
import json
from pathlib import Path

from PyQt5.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal

from app.config import MODEL_PATH
from app.core.subtitle_media import remember_media
from app.core.task_factory import TaskFactory
from app.core.utils.logger import setup_logger
from scripts.ocr_export import consolidate, export
from scripts.ocr_layout import OcrOptions
from scripts.ocr_runtime import model_path, package_path

ROOT = Path(__file__).resolve().parents[1]
logger = setup_logger(__name__)


def default_model():
    return model_path(ROOT, MODEL_PATH)


class OcrJob(QObject):
    progress = pyqtSignal(int, str)
    detail = pyqtSignal(str)
    completed = pyqtSignal(object)
    previewed = pyqtSignal(object)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, task, model, parent=None, *, options=None):
        super().__init__(parent)
        self.task = task
        self.options = options or OcrOptions()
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
        packages = package_path(ROOT)
        missing = [pkg for pkg in ("torch", "av", "PIL", "scipy", "numpy", "transformers")
                   if not (packages / pkg).is_dir()]
        if missing:
            self.fail(f"OCR GPU 组件缺少 {', '.join(missing)}，请检查 {packages}。语音转录仍可单独使用")
            return
        env = QProcessEnvironment.systemEnvironment()
        for key in ("PYTHONHOME", "PYTHONPATH"):
            env.remove(key)
        env.insert("HF_HUB_OFFLINE", "1")
        env.insert("HF_HUB_DISABLE_TELEMETRY", "1")
        self.process.setProcessEnvironment(env)
        self.progress.emit(0, "正在初始化 NVDEC")
        self.process.start(str(ROOT / "runtime/python.exe"), [
            "-B", "-X", "utf8", "-X", "faulthandler", str(ROOT / "scripts/ocr_worker.py"),
            str(self.task.file_path), str(self.model), "manga", self.options.encode()])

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
                if self.options.preview_ms is not None:
                    pct = max(0, min(99, (int(line[6:]) - self.options.preview_ms) // 80))
                else:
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
                logger.error("GPU OCR 进程失败 (exit=0x%08X)：%s", code & 0xffffffff, error)
                detail = error.splitlines()[-1] if error else self.process.errorString()
                if "out of memory" in detail.lower():
                    detail = "显存不足，请关闭占用显存的程序后重试。"
                elif any(key in detail.lower() for key in (
                        "no stream is compatible", "avcodec_send_packet", "cuda_error",
                        "nvcuda", "cuda driver", "no cuda", "av_hwdevice_ctx_create")):
                    detail = "NVDEC 无法解码此视频，请检查显卡、驱动和视频编码。"
                raise RuntimeError("GPU OCR 失败，未回退 CPU。\n" + detail[:400])
            if self.rows and not self.device:
                raise RuntimeError("未收到 MangaOCR CUDA 设备信息，已停止导出")
            if self.options.preview_ms is not None:
                rows = consolidate(self.rows) if self.rows else []
                self.done = True
                self.previewed.emit(rows)
                self.deleteLater()
                return
            video = Path(self.task.file_path)
            dest = TaskFactory.work_project_dir(str(video)) / "subtitle" / (video.stem + ".ocr.srt")
            output, count, review = export(self.rows, dest, gpu=self.device, options=self.options)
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
