# -*- coding: utf-8 -*-
"""Unified local Qwen3-ASR subprocess runner with cooperative cancellation.

Resolves the local GPU and CPU models and runs them in cancellable subprocesses.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Dict, Optional, Sequence

from app.config import APPDATA_PATH, MODEL_PATH, ROOT_PATH
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger
from .gpu_runtime import gpu_worker_slot, resolve_cuda_python, resolve_gpu_python, worker_env
from .qwen_session import gpu_session

logger = setup_logger("qwen_runner")

QWEN_MODEL_FOLDER = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
QWEN_GPU_MODEL_FOLDER = "Qwen3-ASR-1.7B"
QWEN_MODEL_FOLDER_ALIASES = (
    QWEN_MODEL_FOLDER,
    "qwen3-asr-0.6b-int8",
)
_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def resolve_qwen_model_dir(
    model_dir: Optional[str | Path] = None,
    *,
    extra_roots: Sequence[str | Path] = (),
    include_defaults: bool = True,
) -> Optional[Path]:
    """Locate the local Qwen3-ASR ONNX model directory containing `decoder.int8.onnx`."""
    candidates: list[Path] = []

    def _add_root(root: Path, *, include_direct: bool = False) -> None:
        if include_direct:
            candidates.append(root)
        for alias in QWEN_MODEL_FOLDER_ALIASES:
            candidates.append(root / alias)
        try:
            if root.is_dir():
                for child in sorted(root.glob("sherpa-onnx-qwen3-asr*")):
                    if child.is_dir():
                        candidates.append(child)
        except OSError:
            pass

    if model_dir is not None and str(model_dir).strip():
        _add_root(Path(model_dir), include_direct=True)
    for root in extra_roots:
        if root is not None and str(root).strip():
            _add_root(Path(root), include_direct=True)
    if include_defaults:
        _add_root(Path(MODEL_PATH))
        _add_root(Path(APPDATA_PATH) / "models")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if (cand / "decoder.int8.onnx").is_file():
            return cand
    return None


def custom_model_root(model_dir) -> Path | None:
    if not model_dir:
        return None
    folder = Path(model_dir).resolve()
    return None if folder == Path(MODEL_PATH).resolve() else folder


def resolve_gpu_qwen_dir() -> Path | None:
    folder = Path(MODEL_PATH) / QWEN_GPU_MODEL_FOLDER
    if not (folder / "config.json").is_file() or resolve_gpu_python() is None:
        return None
    if (folder / "model.safetensors").is_file():
        return folder
    try:
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
        if shards and all((folder / name).is_file() for name in shards):
            return folder
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def preferred_qwen_dir(model_dir=None) -> Path | None:
    custom = custom_model_root(model_dir)
    if custom is not None:
        return resolve_qwen_model_dir(custom, include_defaults=False)
    return resolve_gpu_qwen_dir() or resolve_qwen_model_dir()


def resolve_runtime_python() -> str:
    """Resolve the bundled embedded Python executable if present, else `sys.executable`."""
    for candidate in (
        ROOT_PATH / "runtime" / "python.exe",
        ROOT_PATH.parent / "runtime" / "python.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


class QwenLocalRunner:
    """Prefer a GPU worker and retry unfinished clips in a compatible CPU worker."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        extra_roots: Sequence[str | Path] = (),
        worker_script: Optional[Path] = None,
    ):
        custom = custom_model_root(model_dir)
        use_installed_models = custom is None or custom == (Path(MODEL_PATH) / QWEN_GPU_MODEL_FOLDER).resolve()
        self.gpu_model_dir = resolve_gpu_qwen_dir() if use_installed_models and worker_script is None else None
        self.model_dir = resolve_qwen_model_dir(custom, extra_roots=extra_roots, include_defaults=use_installed_models)
        self.worker_script = worker_script or Path(__file__).with_name("qwen_gap_worker.py")

    @property
    def available(self) -> bool:
        return self.gpu_model_dir is not None or self.model_dir is not None

    def run_manifest(
        self,
        clips: Sequence[Dict[str, Any]],
        work_dir: Path,
        *,
        timeout_base: int = 90,
        timeout_per_clip: int = 45,
        max_timeout: int = 1800,
        heartbeat: Optional[Callable[[float], None]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Run the selected local backend without carrying results across attempts."""
        check_cancelled()
        if not self.available or not clips:
            return {}

        manifest_payload = [
            {
                "index": int(clip["index"]),
                "path": str(clip["path"]),
                "whisper": str(clip.get("whisper", "")),
                "context": clip.get("context", ""),
            }
            for clip in clips
        ]
        timeout = int(timeout_base) + len(manifest_payload) * int(timeout_per_clip)
        if max_timeout and max_timeout > 0:
            timeout = min(int(max_timeout), timeout)
        work_dir = Path(work_dir)
        results = {}
        if self.gpu_model_dir is not None:
            with gpu_worker_slot(keep_qwen=True):
                python = resolve_cuda_python()
                if python is not None:
                    results = self._run_worker(
                        [str(python), "-s", str(Path(__file__).with_name("qwen_gpu_worker.py")), str(self.gpu_model_dir)],
                        manifest_payload, work_dir, "gpu", timeout, heartbeat,
                    )
            remaining = [clip for clip in manifest_payload if clip["index"] not in results]
        else:
            remaining = manifest_payload
        if remaining and self.model_dir is not None:
            results.update(self._run_worker(
                [resolve_runtime_python(), str(self.worker_script), str(self.model_dir)],
                remaining, work_dir, "cpu", timeout, heartbeat,
            ))
        return results

    def _run_worker(self, command, clips, directory, backend, timeout, heartbeat):
        suffix = "-gpu" if backend == "gpu" else ""
        manifest_path = directory / f"clips{suffix}.json"
        output_path = directory / f"results{suffix}.jsonl"
        output_path.unlink(missing_ok=True)
        manifest_path.write_text(json.dumps(clips, ensure_ascii=False), encoding="utf-8")
        try:
            env = worker_env(cpu_threads=2 if backend == "gpu" else None)
            if backend != "gpu" or not gpu_session.run(
                command, manifest_path, output_path, timeout=timeout, heartbeat=heartbeat, env=env,
            ):
                run_process(
                    [*command, str(manifest_path), str(output_path)], check=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout,
                    creationflags=_HIDDEN, env=env, heartbeat=heartbeat,
                )
        except (OSError, subprocess.SubprocessError) as exc:
            err_tail = (getattr(exc, "stderr", b"") or b"")[-350:]
            if isinstance(err_tail, bytes):
                err_tail = err_tail.decode("utf-8", errors="ignore")
            logger.warning("QwenLocalRunner %s 复听未完成：%s %s", backend, exc, err_tail)

        check_cancelled()
        parsed = self._parse_results(output_path)
        return {clip["index"]: parsed[clip["index"]] for clip in clips
                if clip["index"] in parsed and isinstance(parsed[clip["index"]].get("text"), str)}

    @staticmethod
    def _parse_results(output_path: Path) -> Dict[int, Dict[str, Any]]:
        results: Dict[int, Dict[str, Any]] = {}
        if not output_path.is_file():
            return results
        with output_path.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line.decode("utf-8"))
                    idx = int(row["index"])
                except (ValueError, KeyError, TypeError, OverflowError):
                    continue
                results[idx] = row
        return results
