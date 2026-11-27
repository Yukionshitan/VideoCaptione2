"""Editable language-specific phrase data, fingerprinted by actual content."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from app.config import RESOURCE_PATH

PHRASE_DIRECTORY = RESOURCE_PATH / "hallucination_phrases"


def normalize(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold()
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


@dataclass(frozen=True)
class PhraseCatalog:
    pattern: re.Pattern
    fingerprint: str
    versions: dict
    isolated_phrases: frozenset = frozenset()

    def matches(self, text: str) -> bool:
        return bool(self.pattern.fullmatch(normalize(text)))


def load_phrase_catalog(language="", directory=None) -> PhraseCatalog:
    directory = Path(directory) if directory is not None else PHRASE_DIRECTORY
    language = (language or "").split("-")[0].lower()
    paths = sorted(directory.glob("*.json")) if language in ("", "auto") else [
        path for path in (directory / "common.json", directory / f"{language}.json") if path.is_file()]
    patterns, versions = [], {}
    isolated = set()
    digest = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        versions[path.stem] = data["version"]
        isolated.update(normalize(text) for text in data.get("isolated_phrases", []))
        patterns.extend(re.escape(normalize(text)) for text in data.get("phrases", []) if normalize(text))
        patterns.extend(data.get("patterns", []))
        digest.update(path.name.encode("utf-8") + b"\0" + raw)
    pattern = re.compile("(?:" + "|".join(patterns) + ")+" if patterns else r"(?!)")
    return PhraseCatalog(pattern, digest.hexdigest(), versions, frozenset(isolated))
