"""Locate original media for live tasks and reopened subtitle files."""

import hashlib
import os
import re
import threading
import time
from pathlib import Path

from PyQt5.QtCore import QSettings

from app.config import APPDATA_PATH
from app.core.entities import SupportedAudioFormats, SupportedVideoFormats


MEDIA_LINKS_PATH = APPDATA_PATH / "subtitle-media.ini"
MEDIA_SUFFIXES = {"." + fmt.value for fmt in (*SupportedVideoFormats, *SupportedAudioFormats)}


_link_lock = threading.Lock()


def remember_path_link(store, key, target):
    with _link_lock:
        store.setValue(key, str(target))
        store.remove("missing_since/" + key)
        store.sync()


def prune_stale_links(app_data, *, now=None):
    """Require two observations at least 30 days apart on an available fixed disk."""
    from app.core.storage.review_cleanup import missing_local_file

    now = int(time.time() if now is None else now)
    for filename in ("subtitle-media.ini", "translation-projects.ini"):
        path = Path(app_data) / filename
        if not path.is_file() or path.is_symlink():
            continue
        with _link_lock:
            store = QSettings(str(path), QSettings.IniFormat)
            store.sync()
            if store.status() != QSettings.NoError:
                continue
            targets = {key: store.value(key) for key in store.childKeys()
                       if re.fullmatch(r"[a-f0-9]{64}", key)}
        # Disk probes can be slow. Revalidate the snapshot before applying any changes.
        missing_keys = {key for key, target in targets.items()
                        if isinstance(target, str) and target and missing_local_file(Path(target))}
        with _link_lock:
            store.sync()
            if store.status() != QSettings.NoError:
                continue
            for key, target in targets.items():
                if not isinstance(target, str) or not target:
                    continue
                if store.value(key) != target:
                    continue
                marker = "missing_since/" + key
                try:
                    first = int(store.value(marker, 0))
                except (ValueError, TypeError, OverflowError):
                    first = 0
                if key not in missing_keys:
                    if store.contains(marker):
                        store.remove(marker)
                elif not 0 < first <= now:
                    store.setValue(marker, now)
                elif first <= now - 30 * 86400:
                    store.remove(key)
                    store.remove(marker)
            for marker in store.allKeys():
                match = re.fullmatch(r"missing_since/([a-f0-9]{64})", marker)
                if match and not store.contains(match[1]):
                    store.remove(marker)
            store.sync()


def _link_key(subtitle):
    path = os.path.normcase(os.path.abspath(subtitle))
    return hashlib.sha256(os.fsencode(path)).hexdigest()


def remember_media(subtitle, media):
    if subtitle and media and Path(media).is_file():
        store = QSettings(str(MEDIA_LINKS_PATH), QSettings.IniFormat)
        remember_path_link(store, _link_key(subtitle), Path(media).absolute())


def find_media(subtitle, recent_tasks):
    if not subtitle:
        return None
    sub = Path(subtitle).absolute()
    saved = QSettings(str(MEDIA_LINKS_PATH), QSettings.IniFormat).value(_link_key(sub))
    if saved and Path(saved).is_file():
        return str(saved)

    stem = re.sub(r"^(?:【[^】]+】)+", "", sub.stem)
    folders = [sub.parent]
    stems = {sub.stem.casefold(), stem.casefold()}
    clean_stem = re.sub(r"(?:\.(?:raw|split)|-字幕|-(?:原文在上|译文在上|仅原文|仅译文))$", "", stem)
    stems.add(clean_stem.casefold())
    if sub.parent.name.casefold() == "subtitle":
        project = sub.parent.parent
        if stem.casefold() == project.name.casefold() or stem.casefold().startswith(project.name.casefold() + "-"):
            stems.add(project.name.casefold())
            folders.extend((project, project.parent, project.parent.parent))

    def matches(path):
        return path.suffix.lower() in MEDIA_SUFFIXES and path.stem.casefold() in stems and path.is_file()

    for folder in dict.fromkeys(folders):
        try:
            candidates = [p for p in folder.iterdir() if matches(p)]
        except OSError:
            continue
        if candidates:
            return str(candidates[0]) if len(candidates) == 1 else None
    recent = [Path(item["path"]) for item in recent_tasks()
              if item.get("kind") != "url" and item.get("path")]
    candidates = {p for p in recent if matches(p)}
    return str(candidates.pop()) if len(candidates) == 1 else None
