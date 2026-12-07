"""Editable language-specific phrase data, fingerprinted by actual content."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from app.config import RESOURCE_PATH

PHRASE_DIRECTORY = RESOURCE_PATH / "hallucination_phrases"

_LOOP_PATTERNS = (
    re.compile(r"([^\s、。,.!?！？]{3,30})(?:[\s、。,.!?！？]*\1){2,}"),
    re.compile(r"([^\s、。,.!?！？]{1,2})(?:[\s、。,.!?！？]+\1){3,}"),
    re.compile(r"([^\s、。,.!?！？]{2})(?:[\s、。,.!?！？]*\1){5,}"),
    re.compile(r"([^\s\d、。,.!?！？…ー〜~])\1{5,}"),
)
_TWO_CHAR_REPEAT_RE = re.compile(r"([^\s、。,.!?！？]{2})(?:[\s、。,.!?！？]*\1){4,}")
_NORM_SENTENCE_LOOP_RE = re.compile(r"(.{4,40}?)\1{2,}")


def looks_looping(text: str) -> bool:
    if any(pattern.search(text) for pattern in _LOOP_PATTERNS):
        return True
    norm = normalize(text)
    if not norm:
        return False
    # Catch 5x two-char loops only when the loop dominates the utterance (avoids natural
    # emphatic prefixes like `そうそうそうそうそう、遠隔ご褒美。`).
    two_match = _TWO_CHAR_REPEAT_RE.search(text)
    if two_match:
        span_norm = normalize(two_match.group(0))
        if len(span_norm) * 4 >= len(norm) * 3:
            return True
    # Catch comma-containing repeated sentences (e.g. `あなたは、私のために、…` x3+).
    sent_match = _NORM_SENTENCE_LOOP_RE.search(norm)
    if sent_match and len(set(sent_match.group(1))) >= 2:
        return True
    return False


def normalize(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold()
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


@dataclass(frozen=True)
class PhraseCatalog:
    pattern: re.Pattern
    fingerprint: str
    versions: dict
    isolated_phrases: frozenset = frozenset()

    def classify(self, text: str) -> tuple[bool, bool]:
        """Recognize complete sequences and distinguish greeting-only readings."""
        norm = normalize(text)
        if not norm:
            return False, False
        # Literals and editable regexes can recognize the same token. Track each
        # reachable boundary once so long loops followed by dialogue stay cheap.
        isolated_only = {0}
        with_known = set()
        for start in range(len(norm)):
            if start not in isolated_only and start not in with_known:
                continue
            for greeting in self.isolated_phrases:
                if norm.startswith(greeting, start):
                    end = start + len(greeting)
                    if start in isolated_only:
                        isolated_only.add(end)
                    if start in with_known:
                        with_known.add(end)
            if self.pattern.match(norm, start):
                for end in range(start + 1, len(norm) + 1):
                    if self.pattern.fullmatch(norm, start, end):
                        with_known.add(end)
        return len(norm) in with_known, len(norm) in isolated_only

    def matches(self, text: str) -> bool:
        return self.classify(text)[0]

    def matches_isolated(self, text: str) -> bool:
        return self.classify(text)[1]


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
        isolated.update(norm for text in data.get("isolated_phrases", []) if (norm := normalize(text)))
        patterns.extend(re.escape(norm) for text in data.get("phrases", []) if (norm := normalize(text)))
        patterns.extend(data.get("patterns", []))
        digest.update(path.name.encode("utf-8") + b"\0" + raw)
    pattern = re.compile("|".join(dict.fromkeys(patterns)) if patterns else r"(?!)")
    return PhraseCatalog(
        pattern,
        digest.hexdigest(),
        versions,
        frozenset(isolated),
    )
