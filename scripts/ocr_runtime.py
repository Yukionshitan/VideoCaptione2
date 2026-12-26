"""Portable OCR paths only. Avoid loading Qt and CUDA in the same process."""
import os
from pathlib import Path


def package_path(root):
    dedicated = root / "runtime-ocr/Lib/site-packages"
    return dedicated if dedicated.is_dir() else root / "runtime-gpu/Lib/site-packages"


def model_path(root, models):
    override = os.environ.get("VIDEOCAPTIONER_MANGA_OCR_MODEL")
    local = models / "manga_ocr"
    if override or local.is_dir():
        return Path(override or local)
    try:
        location = (root / ".ocr-model.local").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return local
    return Path(location) if location else local
