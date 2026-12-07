"""Shared, cancellable playback of short FFmpeg-decoded audio segments."""

import ctypes
import sys
import tempfile
import wave
from pathlib import Path

from PyQt5.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, pyqtSignal

from app.config import BIN_PATH
from app.core.bk_asr.audio_clips import build_clip_args, read_mono16_clip, write_pcm16
from app.core.bk_asr.gpu_runtime import app_temp_dir, worker_env


class AudioSegmentPlayer(QObject):
    state_changed = pyqtSignal(str)
    playback_error = pyqtSignal(str)

    def __init__(self, parent=None, prefix="caption-audition-"):
        super().__init__(parent)
        self.state = "idle"
        self._prefix = prefix
        self._temp_dir = None
        self._cache_key = None
        self._request_key = None
        self._closed = False
        self._alias = f"captionaudio{id(self):x}"
        self._device_open = False
        self._process = QProcess(self)
        self._process.finished.connect(self._on_extracted)
        self._process.errorOccurred.connect(self._on_process_error)
        self._preload = QProcess(self)
        self._preload.finished.connect(self._on_preloaded)
        env = QProcessEnvironment()
        for key, value in worker_env().items():
            env.insert(key, value)
        self._process.setProcessEnvironment(env)
        self._preload.setProcessEnvironment(env)
        self._preload_generation = 0
        self._window_source = None
        self._window_start = 0
        self._pcm = b""
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._check_playback)
        if parent is not None:
            parent.destroyed.connect(self.cleanup)

    @property
    def preview_file(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix=self._prefix, dir=app_temp_dir(), ignore_cleanup_errors=True)
        return Path(self._temp_dir.name) / "preview.wav"

    def _set_state(self, state):
        self.state = state
        self.state_changed.emit(state)

    @staticmethod
    def _source_key(media):
        source = Path(media).resolve()
        stat = source.stat()
        return source, stat.st_size, stat.st_mtime_ns

    def prepare(self, media, start_ms=0):
        """Warm one minute of nearby dialogue in memory while the editor stays usable."""
        if self._closed or sys.platform != "win32":
            return
        try:
            source = self._source_key(media) if media else None
        except OSError:
            source = None
        if (source and source == self._window_source
                and self._window_start <= max(0, start_ms - 250) < self._window_start + 55000):
            return
        self._window_source = None
        self._pcm = b""
        self._preload_generation += 1
        if self._preload.state() != QProcess.NotRunning:
            self._preload.kill()
            if not self._preload.waitForFinished(50):
                return
        if source:
            self._window_source = source
            self._window_start = max(0, start_ms - 5000)
            if source[0].name == "dialogue_16k.wav":
                pcm = read_mono16_clip(source[0], self._window_start, self._window_start + 60000)
                if pcm is not None:
                    self._pcm = pcm.tobytes()
                    return
            self._preload.setProperty("_gen", self._preload_generation)
            args = ["-v", "error", "-nostdin", "-ss", f"{self._window_start / 1000:.3f}",
                    "-i", str(source[0]), "-t", "60", "-map", "0:a:0", "-ac", "1",
                    "-ar", "16000", "-f", "s16le", "pipe:1"]
            self._preload.start(str(BIN_PATH / "ffmpeg.exe"), args)

    def _on_preloaded(self, code, status):
        pcm = bytes(self._preload.readAllStandardOutput())
        if (
            self._window_source
            and self._preload.property("_gen") == self._preload_generation
            and not code
            and status == QProcess.NormalExit
        ):
            self._pcm = pcm

    @staticmethod
    def build_ffmpeg_args(
        media,
        start_ms: int,
        end_ms: int,
        output_file: Path,
        *,
        pad_ms: int = 350,
        boost_audio: bool = False,
    ) -> list[str]:
        start = max(0, int(start_ms) - pad_ms)
        end = max(start + 200, int(end_ms) + pad_ms)
        return build_clip_args(media, start, end, output_file, boost_audio=boost_audio)

    def play_segment(self, media, start_ms, end_ms, *, pad_ms=350, boost_audio=False) -> bool:
        if self._closed or not media:
            return False
        self._release()
        try:
            if sys.platform != "win32":
                raise OSError("当前平台暂不支持内置原声试听")
            if self._process.state() != QProcess.NotRunning:
                raise OSError("上一段音频仍在停止，请重试")
            source_key = self._source_key(media)
            key = (*source_key, start_ms, end_ms, pad_ms, boost_audio)
            first = (max(0, start_ms - pad_ms) - self._window_start) * 32
            last = max(first + 6400, (end_ms + pad_ms - self._window_start) * 32)
            if key == self._cache_key and self.preview_file.is_file():
                self._play_wav()
            elif (not boost_audio and source_key == self._window_source
                  and 0 <= first < last <= len(self._pcm)):
                self._cache_key = None
                with wave.open(str(self.preview_file), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", ""))
                    wav.writeframes(memoryview(self._pcm)[first:last])
                self._cache_key = key
                self._play_wav()
            else:
                self._cache_key = None
                if not boost_audio and source_key[0].name == "dialogue_16k.wav":
                    start = max(0, start_ms - pad_ms)
                    pcm = read_mono16_clip(source_key[0], start, max(start + 200, end_ms + pad_ms))
                    if pcm:
                        write_pcm16(self.preview_file, pcm)
                        self._cache_key = key
                        self._play_wav()
                        return self.state != "idle"
                self._request_key = key
                args = self.build_ffmpeg_args(source_key[0], start_ms, end_ms, self.preview_file,
                                              pad_ms=pad_ms, boost_audio=boost_audio)
                self._process.start(str(BIN_PATH / "ffmpeg.exe"), args)
                if self._request_key is not None:
                    self._set_state("preparing")
            return self.state != "idle"
        except OSError as error:
            self._fail(str(error))
            return False

    def _on_process_error(self, error):
        if error == QProcess.FailedToStart and self._request_key is not None:
            self._fail("无法启动试听，请检查 FFmpeg")

    def _on_extracted(self, code, status):
        if self._request_key is None:
            return
        if code or status != QProcess.NormalExit:
            self._fail("无法提取所选片段的原声")
            return
        self._cache_key = self._request_key
        self._request_key = None
        try:
            self._play_wav()
        except OSError as error:
            self._fail(str(error))

    @staticmethod
    def _mci(command):
        reply = ctypes.create_unicode_buffer(256)
        winmm = ctypes.windll.winmm
        error = winmm.mciSendStringW(command, reply, len(reply), None)
        if error:
            winmm.mciGetErrorStringW(error, reply, len(reply))
            raise OSError(f"音频设备错误 {error}：{reply.value}")
        return reply.value

    def _play_wav(self):
        self._mci(f'open "{self.preview_file}" type waveaudio alias {self._alias}')
        self._device_open = True
        # Compare with the driver's own idle mode after playback.
        self._resting_mode = self._mci(f"status {self._alias} mode")
        self._mci(f"play {self._alias}")
        self._poll.start()
        self._set_state("playing")

    def _check_playback(self):
        if not self._device_open:
            return
        try:
            if self._mci(f"status {self._alias} mode") == self._resting_mode:
                self.stop()
        except OSError as error:
            self._fail(str(error))

    def _release(self):
        self._request_key = None
        if self._process.state() != QProcess.NotRunning:
            self._process.kill()
            self._process.waitForFinished(120)
        self._poll.stop()
        if self._device_open:
            ctypes.windll.winmm.mciSendStringW(f"close {self._alias}", None, 0, None)
            self._device_open = False

    def _fail(self, message):
        self._cache_key = None
        self._release()
        self._set_state("idle")
        self.playback_error.emit(message)

    def stop(self):
        if self.state != "idle":
            self._release()
            self._set_state("idle")

    def cleanup(self):
        if self._closed:
            return
        self._closed = True
        self._release()
        self._window_source = None
        self._pcm = b""
        if self._preload.state() != QProcess.NotRunning:
            self._preload.kill()
            self._preload.waitForFinished(500)
        self.state = "idle"
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

