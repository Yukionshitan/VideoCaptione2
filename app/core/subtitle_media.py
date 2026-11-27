"""Locate original media for live tasks and reopened subtitle files."""

import hashlib
import os
import re
from pathlib import Path

from PyQt5.QtCore import QSettings

from app.config import APPDATA_PATH
from app.core.entities import SupportedAudioFormats, SupportedVideoFormats


MEDIA_LINKS_PATH = APPDATA_PATH / "subtitle-media.ini"
MEDIA_SUFFIXES = {"." + fmt.value for fmt in (*SupportedVideoFormats, *SupportedAudioFormats)}


def _link_key(subtitle):
    path = os.path.normcase(os.path.abspath(subtitle))
    return hashlib.sha256(os.fsencode(path)).hexdigest()


def remember_media(subtitle, media):
    if subtitle and media and Path(media).is_file():
        store = QSettings(str(MEDIA_LINKS_PATH), QSettings.IniFormat)
        store.setValue(_link_key(subtitle), str(Path(media).absolute()))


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
