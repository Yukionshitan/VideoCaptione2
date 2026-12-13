"""Project-scoped translation context & glossary management.

Isolates background notes, style guidance, and verified glossary entries per video
project instead of relying on a single global custom_prompt_text setting.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import CACHE_PATH
from app.core.subtitle_processor.cast_validator import CastPair, parse_cast_pairs_from_text
from app.core.subtitle_processor.translation_state import (
    StateConflictError,
    atomic_write_json,
    compute_project_identity,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("translation_context")

CONTEXT_SCHEMA_VERSION = 1
VALID_GLOSSARY_STATUSES = ("user_verified", "model_suggested", "rejected")
_GLOSSARY_SPLIT_RE = re.compile(r"\s*(?:->|=>|→|＝|=)\s*")


def with_auto_glossary(prompt: str, glossary: str) -> str:
    """Compose the project instructions and its generated glossary once."""
    base = prompt or ""
    block = (glossary or "").strip()
    if not block or block in base:
        return base
    return f"{base.strip()}\n\n{block}" if base.strip() else block


@dataclass
class GlossaryEntry:
    source: str
    target: str
    reading: str = ""
    category: str = ""
    status: str = "user_verified"

    def normalized_status(self) -> str:
        return self.status if self.status in VALID_GLOSSARY_STATUSES else "model_suggested"


def parse_glossary_lines(text: str, *, default_status: str = "user_verified") -> List[GlossaryEntry]:
    """Parse 'source -> target' (or 'source = target') lines into GlossaryEntry objects."""
    entries: List[GlossaryEntry] = []
    seen = set()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip().lstrip("-•*").strip()
        if not line:
            continue
        parts = _GLOSSARY_SPLIT_RE.split(line, maxsplit=1)
        if len(parts) == 2:
            src, tgt = parts[0].strip(), parts[1].strip()
        else:
            src, tgt = line, line
        if not src:
            continue
        key = (src, tgt)
        if key in seen:
            continue
        seen.add(key)
        entries.append(GlossaryEntry(source=src, target=tgt, status=default_status))
    return entries


def format_glossary_lines(entries: List[GlossaryEntry], *, only_verified: bool = False) -> str:
    lines = []
    for item in entries:
        if only_verified and item.normalized_status() != "user_verified":
            continue
        if item.source == item.target or not item.target:
            lines.append(item.source)
        else:
            lines.append(f"{item.source} -> {item.target}")
    return "\n".join(lines)


def project_context_path(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Path, str, str, str]:
    return _context_path_for_source(resolve_project_source(subtitle_path, video_path), video_path)


def _context_path_for_source(subtitle_path, video_path) -> Tuple[Path, str, str, str]:
    project_id, label, media_fp = compute_project_identity(subtitle_path, video_path)
    base_dir = resolve_project_store_dir(
        subtitle_path, video_path, subdir_name="translation_contexts"
    )
    if base_dir.parent == Path(CACHE_PATH):
        path = base_dir / f"{project_id}.json"
    else:
        path = base_dir / f"translation_context.{project_id}.json"
    return path, project_id, label, media_fp


@dataclass
class ProjectTranslationContext:
    """Project-scoped background, style notes, and status-tracked glossary."""

    project_id: str
    project_label: str = ""
    media_fingerprint: str = ""
    source_language: str = ""
    target_language: str = ""
    background: str = ""
    style_notes: str = ""
    glossary: List[GlossaryEntry] = field(default_factory=list)
    cast_pairs: List[CastPair] = field(default_factory=list)
    schema_version: int = CONTEXT_SCHEMA_VERSION
    exists_on_disk: bool = False

    def verified_glossary(self) -> List[GlossaryEntry]:
        """Return ONLY user_verified glossary entries (model_suggested/rejected never auto-inject)."""
        return [e for e in self.glossary if e.normalized_status() == "user_verified"]

    def effective_cast_pairs(self) -> List[CastPair]:
        """Return explicit cast pairs plus Role–VA lines parsed from verified glossary/background."""
        seen = {}
        for pair in self.cast_pairs:
            if isinstance(pair, CastPair):
                seen[(pair.role_ja, pair.va_ja)] = pair
        glossary_text = format_glossary_lines(self.verified_glossary(), only_verified=True)
        for source_text in (glossary_text, self.background):
            for pair in parse_cast_pairs_from_text(source_text):
                seen.setdefault((pair.role_ja, pair.va_ja), pair)
        return list(seen.values())

    def compile_prompt_text(self) -> str:
        """Compile ONLY verified project context into prompt text for LLM batches."""
        parts = []
        bg = (self.background or "").strip()
        if bg:
            parts.append(f"【作品背景与人物关系】\n{bg}")
        verified = self.verified_glossary()
        if verified:
            lines = []
            for e in verified:
                reading = f"（读音：{e.reading}）" if e.reading else ""
                if e.target and e.target != e.source:
                    lines.append(f"{e.source}{reading} -> {e.target}")
                else:
                    lines.append(f"{e.source}{reading}")
            parts.append("【专有名词 / 术语对照表（已人工确认）】\n" + "\n".join(lines))
        style = (self.style_notes or "").strip()
        if style:
            parts.append(f"【翻译风格与要求】\n{style}")
        return "\n\n".join(parts)

    def glossary_version(self) -> str:
        """Deterministic SHA-256 over ONLY verified context fields (for cache invalidation)."""
        canonical = {
            "background": (self.background or "").strip(),
            "style_notes": (self.style_notes or "").strip(),
            "verified_glossary": [
                {"source": e.source.strip(), "target": e.target.strip(), "reading": e.reading.strip()}
                for e in self.verified_glossary()
            ],
            "cast_pairs": [p.to_dict() for p in self.cast_pairs],
        }
        return hashlib.sha256(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def is_empty(self) -> bool:
        return not (
            (self.background or "").strip()
            or (self.style_notes or "").strip()
            or self.verified_glossary()
            or self.cast_pairs
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "project_label": self.project_label,
            "media_fingerprint": self.media_fingerprint,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "background": self.background,
            "style_notes": self.style_notes,
            "glossary": [asdict(e) for e in self.glossary],
            "cast_pairs": [p.to_dict() for p in self.cast_pairs],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, exists_on_disk: bool = True) -> "ProjectTranslationContext":
        raw_glossary = data.get("glossary") or []
        entries: List[GlossaryEntry] = []
        for item in raw_glossary:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source") or item.get("ja") or "").strip()
            tgt = str(item.get("target") or item.get("zh") or "").strip()
            if not src:
                continue
            entries.append(
                GlossaryEntry(
                    source=src,
                    target=tgt or src,
                    reading=str(item.get("reading", "") or "").strip(),
                    category=str(item.get("category", "") or "").strip(),
                    status=str(item.get("status", "model_suggested") or "model_suggested").strip(),
                )
            )
        raw_cast = data.get("cast_pairs") or []
        cast_pairs = [
            p for p in (CastPair.from_dict(item) for item in raw_cast) if p is not None
        ]
        return cls(
            project_id=str(data.get("project_id", "")),
            project_label=str(data.get("project_label", "")),
            media_fingerprint=str(data.get("media_fingerprint", "")),
            source_language=str(data.get("source_language", "")),
            target_language=str(data.get("target_language", "")),
            background=str(data.get("background", "")),
            style_notes=str(data.get("style_notes", "")),
            glossary=entries,
            cast_pairs=cast_pairs,
            schema_version=int(data.get("schema_version", CONTEXT_SCHEMA_VERSION)),
            exists_on_disk=exists_on_disk,
        )

    def save(self, path: Path) -> None:
        atomic_write_json(path, self.to_dict(), keep_backup=True)
        self.exists_on_disk = True

    @classmethod
    def load(
        cls,
        subtitle_path: Optional[str],
        video_path: Optional[str] = None,
    ) -> Tuple["ProjectTranslationContext", Path]:
        source = resolve_project_source(subtitle_path, video_path)
        path, project_id, label, media_fp = _context_path_for_source(source, video_path)
        read_path, expected_id = path, project_id
        if str(source) != str(subtitle_path) and not path.is_file() and not Path(str(path) + ".bak").is_file():
            # Older releases sometimes saved a separate context for the export.
            read_path, expected_id, _, _ = _context_path_for_source(subtitle_path, video_path)
        for candidate in (read_path, Path(str(read_path) + ".bak")):
            if not candidate.is_file():
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    ctx = cls.from_dict(data, exists_on_disk=True)
                    if ((ctx.project_id and ctx.project_id != expected_id)
                            or (media_fp and ctx.media_fingerprint and ctx.media_fingerprint != media_fp)):
                        raise StateConflictError(f"字幕与保存的项目上下文身份不一致，请核对关联媒体：{candidate}")
                    ctx.project_id = project_id
                    ctx.project_label = label if read_path != path else (ctx.project_label or label)
                    if media_fp and not ctx.media_fingerprint:
                        ctx.media_fingerprint = media_fp
                    return ctx, path
            except (OSError, ValueError) as exc:
                logger.warning("读取项目上下文失败 %s: %s", candidate, exc)
        return (
            cls(
                project_id=project_id,
                project_label=label,
                media_fingerprint=media_fp,
                exists_on_disk=False,
            ),
            path,
        )
