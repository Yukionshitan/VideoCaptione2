# -*- coding: utf-8 -*-
"""Unified local Qwen3-ASR subprocess runner with cooperative cancellation.

Shared by both `gap_verifier.py` and `asr_verifier.py` so local Qwen3-ASR
verification always shares:
- Model directory resolution,
- Bounded PCM-16 gain normalization (<= 6x gain),
- Subprocess lifecycle via `app.core.utils.cancellation.run_process` (guaranteeing
  cancellation kills the worker process tree with zero orphan processes).
"""

from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

from app.config import APPDATA_PATH, MODEL_PATH, ROOT_PATH
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("qwen_runner")

QWEN_MODEL_FOLDER = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
QWEN_MODEL_FOLDER_ALIASES = (
    QWEN_MODEL_FOLDER,
    "qwen3-asr-0.6b-int8",
)
_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def resolve_qwen_model_dir(
    model_dir: Optional[str | Path] = None,
    *,
    extra_roots: Sequence[str | Path] = (),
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


def resolve_runtime_python() -> str:
    """Resolve the bundled embedded Python executable if present, else `sys.executable`."""
    for candidate in (
        ROOT_PATH / "runtime" / "python.exe",
        ROOT_PATH.parent / "runtime" / "python.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def normalize_pcm16_bounded(
    pcm: array,
    *,
    target_peak: int = 26000,
    max_gain: float = 6.0,
    min_gain_to_apply: float = 1.05,
) -> array:
    """Apply bounded linear gain normalization to 16-bit PCM samples (<= `max_gain`)."""
    if not pcm:
        return pcm
    peak = max((abs(x) for x in pcm), default=0)
    if 0 < peak < target_peak:
        gain = min(float(max_gain), float(target_peak) / float(peak))
        if gain > min_gain_to_apply:
            return array("h", (max(-32768, min(32767, int(round(x * gain)))) for x in pcm))
    return pcm


class QwenLocalRunner:
    """Cooperative-cancellation runner invoking `qwen_gap_worker.py` in a managed subprocess."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        extra_roots: Sequence[str | Path] = (),
        worker_script: Optional[Path] = None,
    ):
        self.model_dir = resolve_qwen_model_dir(model_dir, extra_roots=extra_roots)
        self.worker_script = worker_script or Path(__file__).with_name("qwen_gap_worker.py")

    @property
    def available(self) -> bool:
        return self.model_dir is not None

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
        """Write manifest JSON, run `qwen_gap_worker.py` via `run_process`, and parse JSONL results."""
        check_cancelled()
        if not self.available or not clips:
            return {}

        work_dir = Path(work_dir)
        manifest_path = work_dir / "clips.json"
        output_path = work_dir / "results.jsonl"
        manifest_payload = [
            {
                "index": int(clip["index"]),
                "path": str(clip["path"]),
                "whisper": str(clip.get("whisper", "")),
            }
            for clip in clips
        ]
        manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False), encoding="utf-8")

        cmd = [
            resolve_runtime_python(),
            str(self.worker_script),
            str(self.model_dir),
            str(manifest_path),
            str(output_path),
        ]
        try:
            computed_timeout = int(timeout_base) + len(manifest_payload) * int(timeout_per_clip)
            if max_timeout and max_timeout > 0:
                computed_timeout = min(int(max_timeout), computed_timeout)
            run_process(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=computed_timeout,
                creationflags=_HIDDEN,
                heartbeat=heartbeat,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            err_tail = (getattr(exc, "stderr", b"") or b"")[-350:]
            if isinstance(err_tail, bytes):
                err_tail = err_tail.decode("utf-8", errors="ignore")
            logger.warning("QwenLocalRunner 复听未完成：%s %s", exc, err_tail)

        check_cancelled()
        return self._parse_results(output_path)

    @staticmethod
    def _parse_results(output_path: Path) -> Dict[int, Dict[str, Any]]:
        results: Dict[int, Dict[str, Any]] = {}
        if not output_path.is_file():
            return results
        for line in output_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                idx = int(row["index"])
            except (ValueError, KeyError, TypeError):
                continue
            results[idx] = row
        return results
