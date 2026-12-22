"""Retention for generated review artifacts only, independent of the SQLite cache."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

from app.core.storage.constants import CACHE_CONFIG


_CHECKPOINT = re.compile(r"([a-f0-9]{64})\.json")
_AUDIT = re.compile(r"([a-f0-9]{8}-[a-f0-9]{32})(?:-unresolved|\.evidence)?\.json")


def _is_reparse_point(info):
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _prune(directory, pattern, *, cutoff, max_bytes, max_groups=200):
    # Only immediate, regular files. Keep report and legacy evidence together.
    groups = {}
    for path, info in _entries(directory, pattern):
        key = re.fullmatch(pattern, path.name)[1]
        groups.setdefault(key, []).append((path, info))
    _prune_groups(groups.values(), cutoff=cutoff, max_bytes=max_bytes, max_groups=max_groups)


def _prune_groups(groups, *, cutoff, max_bytes, max_groups=float("inf"), finished_at=None):
    def newest(group):
        latest = max(info.st_mtime for _, info in group)
        return max(latest, finished_at[group[0][0]]) if finished_at else latest

    used = 0
    for index, group in enumerate(sorted(groups, key=newest, reverse=True)):
        # Chunked CLI exports hard-link master clips when the volume allows it.
        size = sum({(info.st_dev, info.st_ino or path): info.st_size for path, info in group}.values())
        if index < max_groups and newest(group) >= cutoff and used + size <= max_bytes:
            used += size
            continue
        for path, info in group:
            try:
                # Skip a checkpoint replaced since the directory was scanned.
                current = path.lstat()
                if (current.st_ino, current.st_mtime_ns, current.st_size) == (
                        info.st_ino, info.st_mtime_ns, info.st_size):
                    path.unlink()
            except OSError:
                continue


def managed_agent_root():
    local_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache")
    return local_data / "VideoCaptioner" / "agent_review"


def _entries(directory, pattern, *, folders=False):
    """Never follow a symlink or a Windows junction while scanning managed trees."""
    try:
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or _is_reparse_point(info):
            return
        for path in directory.iterdir():
            if not re.fullmatch(pattern, path.name):
                continue
            try:
                info = path.lstat()
            except OSError:
                continue
            expected = stat.S_ISDIR if folders else stat.S_ISREG
            if expected(info.st_mode) and not _is_reparse_point(info):
                yield path, info
    except OSError:
        return


def _prune_agent_audio(root, *, cutoff, max_bytes):
    """Evict completed managed audio across projects, preserving decisions and exports."""
    if os.name == "nt" and root.is_absolute() and not root.drive.startswith("\\\\"):
        # Chunk paths can exceed MAX_PATH even when the profile path is short.
        root = Path("\\\\?\\" + os.path.abspath(root))
    groups = []
    finished_at = {}
    for project, _ in _entries(root, r"[a-f0-9]{64}", folders=True):
        batches = _entries(project, r"batch-\d{8}-\d{6}-\d{6}-[a-f0-9]{32}", folders=True)
        for batch, _ in batches:
            metadata = {p.name: info for p, info in _entries(batch, r"\.finished|manifest\.json")}
            if len(metadata) != 2:
                continue
            try:
                manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (not isinstance(manifest, dict) or manifest.get("cli_run") is not True
                    or manifest.get("project_id") != project.name
                    or manifest.get("batch_id") != batch.name.rsplit("-", 1)[1]):
                continue
            folders = [batch] + [p for p, _ in _entries(batch, r"chunk_\d+_of_\d+", folders=True)]
            clips = [pair for folder in folders
                     for pair in _entries(folder / "clips", r"\d{3,}_[\w.-]{1,48}\.wav")]
            if clips:
                groups.append(clips)
                finished_at[clips[0][0]] = metadata[".finished"].st_mtime
    _prune_groups(groups, cutoff=cutoff, max_bytes=max_bytes, finished_at=finished_at)


def missing_local_file(path):
    """Offline drives, remote shares and permission errors do not prove deletion."""
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        return False
    if os.name == "nt":
        import ctypes
        # Win32 can report ERROR_PATH_NOT_FOUND for an existing long filename.
        if len(str(path).encode("utf-16-le", errors="surrogatepass")) >= 260 * 2:
            return False
        if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:  # DRIVE_FIXED
            return False
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        pass
    return False


def _prune_orphan_drafts(cache, now):
    states = cache / "translation_states"
    try:
        state_info = states.lstat()
        if not stat.S_ISDIR(state_info.st_mode) or _is_reparse_point(state_info):
            return
    except OSError:
        return
    orphans = []
    for path, info in _entries(states / "review_drafts", r"[a-f0-9]{20}-[a-f0-9]{20}\.json"):
        if info.st_mtime > now - 30 * 86400:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != 1:
                continue
            # Older drafts do not identify their source. Never guess from their age.
            source = Path(data["source_path"])
            state = Path(data["state_file"])
            key = hashlib.sha256(os.fsencode(os.path.normcase(str(source)))).hexdigest()[:20]
            if (path.name.startswith(key + "-") and state.name == data["state_file"]
                    and state.suffix == ".json" and missing_local_file(source)
                    and missing_local_file(states / state)):
                orphans.append([(path, info)])
        except (KeyError, TypeError, ValueError, OSError):
            continue
    _prune_groups(orphans, cutoff=now - 90 * 86400, max_bytes=64 * 1024**2)


def cleanup_review_files(cache_dir, log_dir=None, *, agent_root=None):
    now = time.time()
    cutoff = now - CACHE_CONFIG["max_age"].total_seconds()
    cache = Path(cache_dir)
    _prune(cache / "semantic_review", _CHECKPOINT, cutoff=cutoff, max_bytes=128 * 1024**2)
    _prune(cache / "thumbnails", r"([a-f0-9]{64})(?:-[\w-]{8})?\.jpg",
           cutoff=cutoff, max_bytes=128 * 1024**2, max_groups=1000)
    _prune_orphan_drafts(cache, now)
    if log_dir is not None:
        _prune(Path(log_dir) / "hallucination", _AUDIT, cutoff=cutoff, max_bytes=256 * 1024**2)
    if agent_root is not None:
        _prune_agent_audio(Path(agent_root), cutoff=cutoff, max_bytes=1024**3)
