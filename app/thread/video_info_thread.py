import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

from PyQt5.QtCore import pyqtSignal

from app.config import CACHE_PATH
from app.core.entities import VideoInfo
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger
from app.thread.cancellable_thread import AuxiliaryThread, cancellable_run

logger = setup_logger("video_info_thread")


def _thumbnail_path(file_path):
    source = Path(file_path).resolve()
    info = source.stat()
    key = f"{os.path.normcase(str(source))}\n{info.st_size}\n{info.st_mtime_ns}"
    return Path(CACHE_PATH) / "thumbnails" / (hashlib.sha256(os.fsencode(key)).hexdigest() + ".jpg")


def _ffmpeg(*args):
    return run_process(
        ["ffmpeg", "-nostdin", *args], capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class VideoInfoThread(AuxiliaryThread):
    info_ready = pyqtSignal(VideoInfo)
    error = pyqtSignal(str)

    def __init__(self, file_path):
        super().__init__()
        self.file_path = str(file_path)

    @cancellable_run
    def run(self):
        info = self._get_video_info(str(_thumbnail_path(self.file_path)))
        check_cancelled()
        self.info_ready.emit(info)

    def _get_video_info(self, thumbnail_path: str) -> VideoInfo:
        # ffmpeg -i reports metadata on stderr even when no output was specified.
        text = _ffmpeg("-i", self.file_path).stderr
        info = VideoInfo(
            file_name=Path(self.file_path).stem, file_path=self.file_path,
            duration_seconds=0, bitrate_kbps=0, video_codec="", width=0, height=0,
            fps=0, audio_codec="", audio_sampling_rate=0, thumbnail_path="",
        )
        duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text)
        if duration:
            hours, minutes, seconds = map(float, duration.groups())
            info.duration_seconds = hours * 3600 + minutes * 60 + seconds
        bitrate = re.search(r"bitrate: (\d+) kb/s", text)
        if bitrate:
            info.bitrate_kbps = int(bitrate[1])

        for line in text.splitlines():
            stream = re.match(r"\s*Stream #(\d+:\d+)[^:]*:\s*(Audio|Video):\s*([\w.-]+)", line)
            if not stream:
                continue
            if stream[2] == "Audio":
                if not info.audio_codec:
                    info.audio_codec = stream[3]
                    rate = re.search(r"(\d+) Hz", line)
                    if rate:
                        info.audio_sampling_rate = int(rate[1])
                continue
            if info.video_codec or "attached pic" in line.lower():
                continue
            size = re.search(r",\s*(\d+)x(\d+)\b", line)
            if not size:
                continue
            info.video_codec = stream[3]
            info.width, info.height = map(int, size.groups())
            fps = re.search(r"(\d+(?:\.\d+)?) fps\b", line)
            if fps:
                info.fps = float(fps[1])
            if thumbnail_path and self._extract_thumbnail(info.duration_seconds * 0.3, thumbnail_path, stream[1]):
                info.thumbnail_path = thumbnail_path
        if not info.video_codec and not info.audio_codec:
            raise ValueError("未找到可读取的音频或视频流")
        return info

    def _extract_thumbnail(self, seek_time: float, thumbnail_path: str, stream: str = "0:V:0") -> bool:
        target = Path(thumbnail_path)
        temporary = None
        try:
            if target.is_file() and target.stat().st_size:
                return True
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.stem + "-",
                                             suffix=".jpg", delete=False) as output:
                temporary = Path(output.name)
            result = _ffmpeg("-ss", f"{seek_time:.3f}", "-i", self.file_path, "-map", stream,
                             "-frames:v", "1", "-q:v", "2", "-y", str(temporary))
            check_cancelled()
            if result.returncode or not temporary.stat().st_size:
                return False
            os.replace(temporary, target)
            return True
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("提取缩略图失败：%s", exc)
            return False
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
