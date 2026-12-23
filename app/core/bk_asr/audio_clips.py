"""Project audio selection and sample-aligned PCM16 clips for local review."""

from array import array
from bisect import bisect_left
from dataclasses import dataclass
import math
from operator import mul
from pathlib import Path
import sys
import wave

PCM16_MONO_FORMAT = (16000, 1, 2)
SPEECHNORM_FILTER = "speechnorm=e=6:r=0.0001:l=1"


@dataclass(frozen=True)
class AudioSource:
    path: str
    audio_track: str

    def signature(self) -> list:
        stat = Path(self.path).stat()
        return [self.audio_track, str(Path(self.path).resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino]


def resolve_project_audio(subtitle_path, media_path, *, prefer_dialogue=True) -> AudioSource | None:
    from .vocal_separator import resolve_dialogue_track

    if not media_path or not Path(media_path).is_file():
        return None
    if prefer_dialogue and (track := resolve_dialogue_track(subtitle_path, media_path)):
        return AudioSource(str(track), "bs_roformer")
    return AudioSource(str(media_path), "original")


def audio_source_signature(subtitle_path, media_path) -> list | None:
    source = resolve_project_audio(subtitle_path, media_path)
    try:
        return source.signature() if source else None
    except OSError:
        return None


def is_pcm16_mono(audio) -> bool:
    return (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == PCM16_MONO_FORMAT


def read_pcm16(audio, start_ms: int = 0, end_ms: int | None = None) -> array:
    if audio.getsampwidth() != 2:
        raise ValueError("需要 16-bit PCM WAV")
    rate, total = audio.getframerate(), audio.getnframes()
    start = max(0, min(total, int(start_ms * rate / 1000)))
    end = total if end_ms is None else max(start, min(total, int(end_ms * rate / 1000)))
    audio.setpos(start)
    samples = array("h")
    samples.frombytes(audio.readframes(end - start))
    if sys.byteorder != "little":
        samples.byteswap()
    channels = audio.getnchannels()
    if channels > 1:
        return array("h", (int(sum(samples[i:i + channels]) / channels)
                           for i in range(0, len(samples) - channels + 1, channels)))
    return samples


def write_pcm16(path, samples: array, *, sample_rate=16000) -> None:
    if sys.byteorder != "little":
        samples = array("h", samples)
        samples.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())


def read_mono16_clip(media, start_ms, end_ms) -> array | None:
    try:
        with wave.open(str(media), "rb") as source:
            return read_pcm16(source, start_ms, end_ms) if is_pcm16_mono(source) else None
    except (OSError, EOFError, wave.Error):
        return None


def normalize_pcm16_bounded(
    pcm: array, *, target_peak: int = 26000, max_gain: float = 6.0, min_gain_to_apply: float = 1.05,
) -> array:
    peak = max((abs(x) for x in pcm), default=0)
    gain = min(max_gain, target_peak / peak) if 0 < peak < target_peak else 1.0
    if gain > min_gain_to_apply:
        return array("h", (max(-32768, min(32767, round(x * gain))) for x in pcm))
    return pcm


def boost_pcm16_in_memory(
    pcm: array,
    *,
    target_rms_db: float = -20.0,
    max_gain: float = 10.0,
    peak_ceiling: int = 28000,
    min_gain_to_apply: float = 1.15,
) -> array:
    """Fast in-memory loudness boost for quiet PCM16 clips without spawning FFmpeg."""
    if not pcm:
        return pcm
    energy = sum(map(mul, pcm, pcm))
    if energy <= 0:
        return pcm
    rms = math.sqrt(energy / len(pcm))
    target_rms = 32768.0 * (10.0 ** (target_rms_db / 20.0))
    peak = max(map(abs, pcm))
    if peak <= 0 or rms <= 0:
        return pcm
    gain = min(max_gain, target_rms / rms, peak_ceiling / peak)
    if gain <= min_gain_to_apply:
        return pcm
    return array("h", (max(-32768, min(32767, round(x * gain))) for x in pcm))


def voiced_frame_ratio(sorted_energies, sample_rate=16000, *, floor_db=None):
    if not sorted_energies:
        return 0.0
    # Keep the historical integer cutoff for ordinary ASR measurements.
    power = 33956 if floor_db is None else 32768 ** 2 * 10 ** (floor_db / 10)
    cutoff = power * max(1, int(sample_rate * .03))
    n = len(sorted_energies)
    return round((n - bisect_left(sorted_energies, cutoff)) / n, 3)


def pcm16_metrics(pcm: array, sample_rate: int = 16000, *, voiced_floor_db: float | None = None) -> dict:
    return pcm16_metrics_with_frames(pcm, sample_rate, voiced_floor_db=voiced_floor_db)[0]


def pcm16_metrics_with_frames(pcm: array, sample_rate: int = 16000, *, voiced_floor_db=None):
    """Return the ordinary metrics and sorted integer energies for threshold rechecks."""
    def db(value):
        return 20 * math.log10(value / 32768) if value > 0 else -99.0

    frame = max(1, int(sample_rate * 0.03))
    frames = len(pcm) // frame
    boundary = frames * frame
    # Sum with integer precision. Only the global RMS includes the partial frame.
    frame_sums = []
    # Separated dialogue frequently has entire zero frames. Only skip exact digital silence.
    zero = bytes(frame * pcm.itemsize) if frames and isinstance(pcm, array) else None
    for i in range(0, boundary, frame):
        chunk = pcm[i:i + frame]
        if zero is not None and chunk.tobytes() == zero:
            frame_sums.append(0)
        else:
            frame_sums.append(sum(map(mul, chunk, chunk)))
    tail = pcm[boundary:]
    energy = sum(frame_sums) + sum(map(mul, tail, tail))
    rms = math.sqrt(energy / len(pcm)) if pcm else 0.0
    frame_sums.sort()
    dynamic_range = (
        db(math.sqrt(frame_sums[int(.9 * (frames - 1))] / frame))
        - db(math.sqrt(frame_sums[int(.1 * (frames - 1))] / frame))
        if frames >= 4 else 0.0
    )
    return {
        "raw_rms": round(rms, 2),
        "rms_db": round(db(rms), 1),
        "peak_db": round(db(max(map(abs, pcm)) if energy else 0), 1),
        "voiced_frame_ratio": voiced_frame_ratio(frame_sums, sample_rate, floor_db=voiced_floor_db),
        "dynamic_range_db": round(dynamic_range, 1),
    }, frame_sums


def _clip_batch_args(media, clips, *, boost_audio, fine_seek):
    # Each output has its own input seek and filter state, just like single extraction.
    inputs, outputs = ["-v", "error", "-nostdin", "-y"], []
    for i, (start_ms, end_ms, destination) in enumerate(clips):
        seek = max(0, start_ms - 2000) if fine_seek else start_ms
        inputs.extend(["-ss", f"{seek / 1000:.3f}", "-i", str(media)])
        if fine_seek:
            outputs.extend(["-ss", f"{(start_ms - seek) / 1000:.3f}"])
        outputs.extend(["-t", f"{(end_ms - start_ms) / 1000:.3f}", "-map", f"{i}:a:0"])
        if boost_audio:
            outputs.extend(["-af", SPEECHNORM_FILTER])
        outputs.extend(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination)])
    return inputs + outputs


def build_clip_args(media, start_ms, end_ms, destination, *, boost_audio=False, fine_seek=False) -> list[str]:
    return _clip_batch_args(media, [(start_ms, end_ms, destination)], boost_audio=boost_audio, fine_seek=fine_seek)


def extract_pcm16_batch(media, clips, *, boost_audio=False, fine_seek=False, runner=None):
    """Decode several independent ranges in one FFmpeg process."""
    import os
    import subprocess

    from app.config import BIN_PATH
    from app.core.utils.cancellation import check_cancelled, run_process
    from .gpu_runtime import worker_env

    check_cancelled()
    if not clips:
        return
    args = _clip_batch_args(media, clips, boost_audio=boost_audio, fine_seek=fine_seek)
    (runner or run_process)(
        [str(BIN_PATH / "ffmpeg.exe"), *args], check=True, capture_output=True,
        timeout=30 * len(clips), env=worker_env(), creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def extract_pcm16_clip(media, start_ms, end_ms, destination, *, boost_audio=False, fine_seek=False, runner=None):
    """Cut PCM16 directly, using FFmpeg for media decoding or the legacy enhancement mode."""
    from app.core.utils.cancellation import check_cancelled

    check_cancelled()
    if not boost_audio:
        pcm = read_mono16_clip(media, start_ms, end_ms)
        if pcm is not None:
            write_pcm16(destination, pcm)
            return
    extract_pcm16_batch(media, [(start_ms, end_ms, destination)], boost_audio=boost_audio,
                        fine_seek=fine_seek, runner=runner)
