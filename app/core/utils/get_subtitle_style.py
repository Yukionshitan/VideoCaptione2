"""Resolve shipped and user-editable subtitle styles."""

from pathlib import Path, PureWindowsPath
import re

from app.config import APPDATA_PATH, SUBTITLE_STYLE_PATH

USER_SUBTITLE_STYLE_PATH = APPDATA_PATH / "subtitle_styles"


def valid_style_name(name: str) -> bool:
    if not isinstance(name, str):
        return False
    stem = name.strip()
    return bool(
        stem and stem == name and not stem.endswith(".") and len(stem) <= 100
        and not re.search(r'[<>:"/\\|?*\x00-\x1f]', stem)
        and not PureWindowsPath(stem + ".txt").is_reserved()
    )


def get_subtitle_style_path(style_name: str) -> Path | None:
    if not valid_style_name(style_name):
        return None
    filename = f"{style_name}.txt"
    if style_name.casefold() != "default":
        user_style = USER_SUBTITLE_STYLE_PATH / filename
        if user_style.is_file():
            return user_style
    path = SUBTITLE_STYLE_PATH / filename
    return path if path.is_file() else None


def get_subtitle_style(style_name: str) -> str | None:
    path = get_subtitle_style_path(style_name)
    return path.read_text(encoding="utf-8-sig") if path is not None else None


def list_subtitle_styles() -> list[str]:
    names = {"default": "default"}
    for directory in (SUBTITLE_STYLE_PATH, USER_SUBTITLE_STYLE_PATH):
        for path in directory.glob("*.txt"):
            if valid_style_name(path.stem) and path.stem.casefold() != "default":
                names[path.stem.casefold()] = path.stem
    return list(names.values())
