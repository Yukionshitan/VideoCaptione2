"""Produce and validate a reusable project dialogue track."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

from app.config import BIN_PATH, CACHE_PATH, MODEL_PATH
from app.core.subtitle_processor.translation_state import (
    StateConflictError,
    atomic_write_json,
    compute_media_fingerprint,
    compute_project_identity,
    project_file_lock,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger
from app.core.utils.performance import measure_stage
from .gpu_runtime import app_temp_dir, gpu_worker_slot, resolve_cuda_python, worker_env
from .vocal_separator_worker import MODEL_CONFIG, MODEL_FILENAME

SEPARATOR_VERSION = "bs_roformer_ep_368_ov2"
COMPATIBLE_SEPARATOR_VERSIONS = frozenset({SEPARATOR_VERSION, "bs_roformer_ep_368"})
_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
logger = setup_logger("vocal_separator")


def _project_audio(subtitle_path, media_path) -> tuple[Path, str]:
    source = resolve_project_source(subtitle_path, media_path)
    project_id, _, fingerprint = compute_project_identity(source, media_path)
    folder = resolve_project_store_dir(source, media_path, subdir_name="project_audio")
    if folder == Path(CACHE_PATH) / "project_audio":
        folder /= project_id
    return folder / "audio", fingerprint


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _cached_track(folder: Path, fingerprint: str) -> Path | None:
    if not fingerprint:
        return None
    track = folder / "dialogue_16k.wav"
    try:
        record = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))
        if (record.get("media_fingerprint") == fingerprint
                and record.get("separator") in COMPATIBLE_SEPARATOR_VERSIONS
                and record.get("dialogue_stamp") == _stamp(track)):
            return track
    except (OSError, ValueError, AttributeError):
        pass
    return None


def resolve_dialogue_track(subtitle_path, media_path) -> Path | None:
    if not media_path:
        return None
    return _cached_track(*_project_audio(subtitle_path, media_path))


def _convert_audio(source, destination, *options) -> None:
    run_process(
        [str(BIN_PATH / "ffmpeg.exe"), "-nostdin", "-v", "error", "-y", "-i", str(source),
         "-map", "0:a:0", *options, "-c:a", "pcm_s16le", str(destination)],
        check=True, capture_output=True, env=worker_env(), timeout=1800, creationflags=_HIDDEN,
    )


def prepare_dialogue_track(subtitle_path, media_path, progress=None) -> Path | None:
    """Use a validated cached track, or atomically publish a new GPU separation."""
    check_cancelled()
    folder, fingerprint = _project_audio(subtitle_path, media_path)
    if cached := _cached_track(folder, fingerprint):
        logger.info("复用已验证的 BS-RoFormer 人声轨")
        return cached
    model_dir = Path(MODEL_PATH) / "vocal-separator"
    if not fingerprint or not all((model_dir / name).is_file() for name in (MODEL_FILENAME, MODEL_CONFIG)):
        logger.info("BS-RoFormer 媒体或本地权重不可用，使用 XXL MDX")
        return None

    try:
        source = Path(media_path)
        source_stamp = _stamp(source)
        with gpu_worker_slot():
            if cached := _cached_track(folder, fingerprint):
                return cached
            if progress:
                progress("正在准备 BS-RoFormer 人声分离…")
            python = resolve_cuda_python()
            if python is None:
                logger.info("BS-RoFormer GPU 运行时或 CUDA 不可用，使用 XXL MDX")
                return None
            with tempfile.TemporaryDirectory(prefix="caption-separation-", dir=app_temp_dir()) as directory:
                stereo = Path(directory) / "source.wav"
                vocals = Path(directory) / "vocals.wav"
                with measure_stage(logger, "dialogue_convert_stereo"):
                    _convert_audio(source, stereo, "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", "44100")
                with measure_stage(logger, "dialogue_separation_worker"):
                    run_process(
                        [str(python), "-s", str(Path(__file__).with_name("vocal_separator_worker.py")),
                         str(model_dir), str(stereo), str(vocals)],
                        env=worker_env(cpu_threads=2), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        timeout=4 * 60 * 60, creationflags=_HIDDEN,
                        heartbeat=(lambda seconds: progress(f"BS-RoFormer 人声分离中（已耗时 {int(seconds)} 秒）"))
                        if progress is not None else None,
                    )
                with measure_stage(logger, "dialogue_convert_validate_publish"):
                    return _publish_track(folder, source, source_stamp, fingerprint, stereo, vocals)
    except (OSError, ValueError, wave.Error, EOFError, subprocess.SubprocessError, StateConflictError) as exc:
        stderr = getattr(exc, "stderr", b"") or b""
        detail = stderr[-1000:].decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr)[-1000:]
        logger.warning("BS-RoFormer 分离失败，使用 XXL MDX：%s %s", exc, detail)
        return None


def _publish_track(folder, source, source_stamp, fingerprint, stereo, vocals):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".dialogue-", suffix=".wav", dir=folder, delete=False) as file:
        pending = Path(file.name)
    try:
        _convert_audio(vocals, pending, "-ac", "1", "-ar", "16000")
        with wave.open(str(stereo), "rb") as original, wave.open(str(pending), "rb") as result:
            expected = original.getnframes() * 16000 / original.getframerate()
            if not result.getnframes() or abs(result.getnframes() - expected) > 320:
                raise ValueError("分离音轨与原声时长不一致")
        manifest = folder / "tracks.json"
        with project_file_lock(manifest):
            check_cancelled()
            if _stamp(source) != source_stamp or compute_media_fingerprint(str(source)) != fingerprint:
                raise ValueError("媒体在分离期间已修改")
            track = folder / "dialogue_16k.wav"
            pending.replace(track)
            atomic_write_json(manifest, {
                "media_fingerprint": fingerprint,
                "separator": SEPARATOR_VERSION,
                "dialogue_stamp": _stamp(track),
            }, keep_backup=False)
            return track
    finally:
        pending.unlink(missing_ok=True)
