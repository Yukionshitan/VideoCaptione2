"""Crash-safe atomic file persistence with transient Windows lock retry."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Optional, Union


def replace_file_with_retry(
    src: Union[str, Path],
    dst: Union[str, Path],
    *,
    attempts: int = 5,
    base_delay: float = 0.05,
) -> None:
    """Replace ``dst`` with ``src``, retrying briefly on Windows sharing/AV locks."""
    tries = max(1, int(attempts))
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= tries:
                raise
            time.sleep(base_delay * (2 ** attempt))


def atomic_write_bytes(path: Union[str, Path], content: bytes) -> None:
    """Atomically replace ``path`` with ``content`` using temp file + fsync + retry replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        replace_file_with_retry(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def snapshot_file(path: Path) -> tuple[bytes, tuple[int, int]] | None:
    try:
        with path.open("rb") as source:
            stamp = os.fstat(source.fileno())
            return source.read(), (stamp.st_atime_ns, stamp.st_mtime_ns)
    except FileNotFoundError:
        return None


def restore_file(path: Path, snapshot: tuple[bytes, tuple[int, int]] | None) -> None:
    if snapshot is None:
        path.unlink(missing_ok=True)
        return
    content, times = snapshot
    try:
        unchanged = path.read_bytes() == content
    except FileNotFoundError:
        unchanged = False
    if not unchanged:
        atomic_write_bytes(path, content)
    # Ignored rows are bound to both the subtitle digest and its original mtime.
    if path.stat().st_mtime_ns != times[1]:
        os.utime(path, ns=times)


def atomic_write_text(path: Union[str, Path], content: str, *, encoding: str = "utf-8") -> None:
    """Atomically replace ``path`` with UTF-8 text."""
    atomic_write_bytes(path, content.encode(encoding))


def atomic_write_json(
    path: Union[str, Path],
    payload: Any,
    *,
    indent: int = 2,
    keep_backup: bool = True,
    logger: Optional[Any] = None,
) -> None:
    """Crash-safe JSON write: temp file -> flush + fsync -> rotate .bak -> retry os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        if keep_backup and target.is_file():
            bak_path = Path(str(target) + ".bak")
            try:
                atomic_write_bytes(bak_path, target.read_bytes())
            except OSError as exc:
                if logger is not None:
                    logger.warning("创建备份失败 %s: %s", bak_path, exc)
        replace_file_with_retry(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
