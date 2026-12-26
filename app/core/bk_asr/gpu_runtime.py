"""Locate the optional GPU worker and keep its scratch files in AppData."""

from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from threading import RLock
import time

from app.config import APPDATA_PATH, BIN_PATH, CACHE_PATH, ROOT_PATH
from app.core.utils.cancellation import check_cancelled, run_process
from .qwen_session import gpu_session

_GPU_SLOT = RLock()


@contextmanager
def gpu_worker_slot(enabled: bool = True, *, keep_qwen: bool = False):
    """Serialize local GPU work, including nested verification on the same task thread."""
    if not enabled:
        yield
        return
    while not _GPU_SLOT.acquire(timeout=0.2):
        check_cancelled()
    try:
        check_cancelled()
        if not keep_qwen:
            # Hand VRAM back before Whisper or the vocal separator allocates a model.
            gpu_session.close()
        yield
    finally:
        _GPU_SLOT.release()


def app_temp_dir() -> Path:
    directory = Path(CACHE_PATH).resolve() / "tmp"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def worker_env(*, cpu_threads: int | None = None) -> dict[str, str]:
    cache = Path(CACHE_PATH).resolve()
    temporary = str(app_temp_dir())
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONFAULTHANDLER="1",
        KMP_BLOCKTIME="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HOME=str(cache / "huggingface"),
        HF_HUB_CACHE=str(cache / "huggingface" / "hub"),
        HUGGINGFACE_HUB_CACHE=str(cache / "huggingface" / "hub"),
        TRANSFORMERS_CACHE=str(cache / "huggingface" / "hub"),
        TORCH_HOME=str(cache / "torch"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
        NUMBA_CACHE_DIR=str(cache / "numba"),
        MPLCONFIGDIR=str(cache / "matplotlib"),
        XDG_CACHE_HOME=str(cache),
        TMP=temporary,
        TEMP=temporary,
        TMPDIR=temporary,
        PATH=str(Path(BIN_PATH).resolve()) + os.pathsep + env.get("PATH", ""),
    )
    if cpu_threads is not None and int(cpu_threads) > 0:
        threads = str(int(cpu_threads))
        env.update(
            OMP_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS=threads,
            NUMEXPR_NUM_THREADS=threads,
        )
    return env


def _runtime_candidates():
    yield Path(ROOT_PATH).parent / "runtime-gpu" / "python.exe"
    yield Path(APPDATA_PATH) / "gpu-worker-runtime" / "python.exe"


def resolve_gpu_python() -> Path | None:
    """Cheap installation check for UI and configuration callers."""
    return next((path.resolve() for path in _runtime_candidates() if path.is_file()), None)


_CUDA_FAILURE_TTL_SECONDS = 60.0
_CUDA_FAILURES: dict[tuple[Path, int], float] = {}
_CT2_CUDA_FAILURES: dict[tuple[Path, int], float] = {}

_CT2_PROBE_CODE = (
    "import os, sys; from pathlib import Path; "
    "tl = Path(sys.executable).resolve().parent / 'Lib' / 'site-packages' / 'torch' / 'lib'; "
    "os.add_dll_directory(str(tl)) if tl.is_dir() and hasattr(os, 'add_dll_directory') else None; "
    "import ctranslate2, faster_whisper; "
    "ver = tuple(int(p) for p in ctranslate2.__version__.split('.')[:2]); "
    "sys.exit(0 if (ver >= (4, 9) and ctranslate2.get_cuda_device_count() > 0) else 1)"
)


@lru_cache(maxsize=8)
def _probe_cuda_ok(python: Path, executable_stamp: int) -> None:
    run_process(
        [str(python), "-s", "-B", "-c", "import torch, sys; sys.exit(not torch.cuda.is_available())"],
        check=True,
        capture_output=True,
        env=worker_env(),
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


@lru_cache(maxsize=8)
def _probe_ct2_cuda_ok(python: Path, executable_stamp: int) -> None:
    run_process(
        [str(python), "-s", "-B", "-c", _CT2_PROBE_CODE],
        check=True,
        capture_output=True,
        env=worker_env(cpu_threads=2),
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def _require_cuda(python: Path, executable_stamp: int) -> None:
    # Cache probe failures briefly so non-CUDA machines do not re-import torch on every call,
    # while still allowing recovery after a transient driver/GPU reset.
    key = (python, executable_stamp)
    failed_at = _CUDA_FAILURES.get(key)
    if failed_at is not None and (time.monotonic() - failed_at) < _CUDA_FAILURE_TTL_SECONDS:
        raise subprocess.CalledProcessError(1, [str(python)])
    try:
        _probe_cuda_ok(python, executable_stamp)
        _CUDA_FAILURES.pop(key, None)
    except (OSError, subprocess.SubprocessError):
        _CUDA_FAILURES[key] = time.monotonic()
        raise


def _require_ct2_cuda(python: Path, executable_stamp: int) -> None:
    key = (python, executable_stamp)
    failed_at = _CT2_CUDA_FAILURES.get(key)
    if failed_at is not None and (time.monotonic() - failed_at) < _CUDA_FAILURE_TTL_SECONDS:
        raise subprocess.CalledProcessError(1, [str(python)])
    try:
        _probe_ct2_cuda_ok(python, executable_stamp)
        _CT2_CUDA_FAILURES.pop(key, None)
    except (OSError, subprocess.SubprocessError):
        _CT2_CUDA_FAILURES[key] = time.monotonic()
        raise


def _clear_cuda_probe_cache() -> None:
    _probe_cuda_ok.cache_clear()
    _CUDA_FAILURES.clear()
    _probe_ct2_cuda_ok.cache_clear()
    _CT2_CUDA_FAILURES.clear()


_require_cuda.cache_clear = _clear_cuda_probe_cache
_require_ct2_cuda.cache_clear = _clear_cuda_probe_cache


def resolve_cuda_python() -> Path | None:
    """Find a usable CUDA runtime in a background task; a missing GPU is optional."""
    for path in _runtime_candidates():
        check_cancelled()
        try:
            if not path.is_file():
                continue
            _require_cuda(path.resolve(), path.stat().st_mtime_ns)
            return path.resolve()
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def resolve_ct2_cuda_python() -> Path | None:
    """Find a portable GPU runtime with CTranslate2 >= 4.9 (Blackwell CUDA 12.8) + faster-whisper."""
    for path in _runtime_candidates():
        check_cancelled()
        try:
            if not path.is_file():
                continue
            _require_ct2_cuda(path.resolve(), path.stat().st_mtime_ns)
            return path.resolve()
        except (OSError, subprocess.SubprocessError):
            continue
    return None
