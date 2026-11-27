"""Resolve and inspect standalone engines without changing the system environment."""

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


BATCH_SIZES = (1, 2, 4, 8, 16, 32)
PRESETS = {
    "兼容": {"model": "large-v1", "batched": True, "batch_size": 4},
    "快速候选": {"model": "large-v3-turbo", "batched": True, "batch_size": 4},
    "均衡候选": {"model": "large-v3", "batched": True, "batch_size": 16},
    "精度候选": {"model": "large-v3", "batched": False, "batch_size": 4},
    "轻声对白": {
        "model": "large-v3-turbo",
        "batched": False,
        "batch_size": 4,
        "vad_threshold": 0.25,
        "ff_mdx_kim2": False,
        "ff_speechnorm": True,
    },
}


def resolve_program(program: str, device: str) -> str:
    """An explicitly configured path must never silently select another engine."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"不支持的运行设备: {device}")
    if program:
        expanded = os.path.expandvars(os.path.expanduser(str(program).strip().strip('"')))
        candidate = Path(expanded)
        if candidate.is_file():
            return str(candidate.resolve())
        found = shutil.which(expanded)
        if found:
            return str(Path(found).resolve())
        raise EnvironmentError(f"Faster Whisper 程序不存在: {program}")
    names = ("faster-whisper-xxl",) if device == "cuda" else (
        "faster-whisper-xxl", "faster-whisper"
    )
    for name in names:
        found = shutil.which(name)
        if found:
            return str(Path(found).resolve())
    raise EnvironmentError("Faster Whisper 程序未找到，请先安装或设置程序路径。")


@dataclass(frozen=True)
class ProgramInfo:
    path: str
    release: str
    help_text: str
    fingerprint: str

    def supports(self, option: str) -> bool:
        return option in self.help_text


def inspect_program(program: str) -> ProgramInfo:
    path = Path(program).resolve()
    stat = path.stat()
    manifest = path.with_name("engine.json")
    manifest_stamp = manifest.stat().st_mtime_ns if manifest.exists() else 0
    return _inspect(str(path), stat.st_size, stat.st_mtime_ns, manifest_stamp)


@lru_cache(maxsize=8)
def _inspect(path: str, size: int, modified: int, manifest_stamp: int) -> ProgramInfo:
    result = subprocess.run(
        [path, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    if result.returncode:
        raise RuntimeError(f"无法读取 Faster Whisper 参数 ({result.returncode}):\n{result.stdout[-2000:]}")
    release = "unknown"
    manifest = Path(path).with_name("engine.json")
    if manifest.exists():
        release = str(json.loads(manifest.read_text(encoding="utf-8-sig")).get("release", release))
    return ProgramInfo(path, release, result.stdout, f"{release}:{size}:{modified}")
