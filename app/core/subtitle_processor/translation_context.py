# -*- coding: utf-8 -*-
"""Project-scoped translation context, language-isolated glossary, and do-not-translate management.

Schema v2 capabilities (100% backward compatible with v1 files):
1. Per-project isolation via anti-collision `project_id` + `media_fingerprint`.
2. Target-language-isolated glossary buckets (`glossary_by_language`) + project-wide shared
   Do-Not-Translate (`do_not_translate`) rules.
3. Optimistic concurrency (`context_revision`) + `project_file_lock` reload-and-merge so
   background auto-glossary writes never overwrite concurrent user edits or resurrect rejected terms.
4. Two-layer cache versioning (`global_context_version` vs per-batch matched rules version).
5. Global default template storage + JSON preset export/import + cross-project discovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from app.config import APPDATA_PATH, CACHE_PATH, WORK_PATH
from app.core.subtitle_processor.cast_validator import CastPair, parse_cast_pairs_from_text
from app.core.subtitle_processor.term_rules import (
    find_dnt_spans,
    normalize_match_mode,
    parse_auto_glossary_prompt_block,
    validate_match_pattern,
)
from app.core.subtitle_processor.translation_state import (
    StateConflictError,
    atomic_write_json,
    compute_project_identity,
    project_file_lock,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("translation_context")

CONTEXT_SCHEMA_VERSION = 2
VALID_GLOSSARY_STATUSES = ("user_verified", "model_suggested", "rejected")
_GLOSSARY_SPLIT_RE = re.compile(r"\s*(?:->|=>|→|＝|=)\s*")


def review_context_hash(context) -> str:
    """Bind an offline review to the same context as the semantic scan."""
    if context is None:
        return ""
    payload = context.to_dict()
    payload.pop("updated_at", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalize_glossary_language(language: Any) -> str:
    """Normalize a target language identifier into a stable bucket key."""
    return str(getattr(language, "value", language) or "").strip()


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
    note: str = ""
    match_mode: str = "literal"
    enabled: bool = True

    # Only generated multi-form candidates have aliases. Literal user terms (e.g. AC/DC) stay intact.
    aliases: Tuple[str, ...] = ()

    def normalized_status(self) -> str:
        return self.status if self.status in VALID_GLOSSARY_STATUSES else "model_suggested"

    def normalized_match_mode(self) -> str:
        return normalize_match_mode(self.match_mode)

    def effective_note(self) -> str:
        return (self.note or self.category or "").strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            **({"aliases": list(self.aliases)} if self.aliases else {}),
            "target": self.target,
            "reading": self.reading,
            "category": self.category,
            "note": self.effective_note(),
            "match_mode": self.normalized_match_mode(),
            "enabled": bool(self.enabled),
            "status": self.normalized_status(),
        }

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> Optional["GlossaryEntry"]:
        if not isinstance(item, dict):
            return None
        src = str(item.get("source") or item.get("ja") or "").strip()
        tgt = str(item.get("target") or item.get("zh") or "").strip()
        if not src:
            return None
        cat = str(item.get("category", "") or "").strip()
        note = str(item.get("note", "") or "").strip() or cat
        return cls(
            source=src,
            target=tgt or src,
            aliases=tuple(str(x) for x in item["aliases"] if x)
            if isinstance(item.get("aliases"), list)
            else (_generated_aliases(src) if item.get("status") == "model_suggested" else ()),
            reading=str(item.get("reading", "") or "").strip(),
            category=cat,
            status=str(item.get("status", "model_suggested") or "model_suggested").strip(),
            note=note,
            match_mode=normalize_match_mode(item.get("match_mode", "literal")),
            enabled=bool(item.get("enabled", True)),
        )


@dataclass
class DoNotTranslateEntry:
    pattern: str
    note: str = ""
    match_mode: str = "literal"
    case_sensitive: bool = True
    enabled: bool = True

    def normalized_match_mode(self) -> str:
        return normalize_match_mode(self.match_mode)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern": self.pattern,
            "note": (self.note or "").strip(),
            "match_mode": self.normalized_match_mode(),
            "case_sensitive": bool(self.case_sensitive),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, item: Any) -> Optional["DoNotTranslateEntry"]:
        if isinstance(item, str):
            pat = item.strip()
            return cls(pattern=pat) if pat else None
        if not isinstance(item, dict):
            return None
        pat = str(item.get("pattern") or item.get("text") or item.get("content") or "")
        if not pat.strip():
            return None
        return cls(
            pattern=pat,
            note=str(item.get("note", "") or "").strip(),
            match_mode=normalize_match_mode(item.get("match_mode", "literal")),
            case_sensitive=bool(item.get("case_sensitive", True)),
            enabled=bool(item.get("enabled", True)),
        )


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


def format_glossary_lines(entries: Sequence[GlossaryEntry], *, only_verified: bool = False) -> str:
    lines = []
    for item in entries:
        if only_verified and item.normalized_status() != "user_verified":
            continue
        if not getattr(item, "enabled", True):
            continue
        if item.source == item.target or not item.target:
            lines.append(item.source)
        else:
            lines.append(f"{item.source} -> {item.target}")
    return "\n".join(lines)


def parse_dnt_lines(text: str) -> List[DoNotTranslateEntry]:
    """Parse newline-separated Do-Not-Translate literals (supports optional `# note` suffix only if none needed)."""
    entries: List[DoNotTranslateEntry] = []
    seen: Set[str] = set()
    for raw_line in (text or "").splitlines():
        pat = raw_line.strip()
        if not pat or pat in seen:
            continue
        seen.add(pat)
        entries.append(DoNotTranslateEntry(pattern=pat))
    return entries


def format_dnt_lines(entries: Sequence[DoNotTranslateEntry]) -> str:
    return "\n".join(item.pattern for item in entries if item.pattern.strip())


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


def default_context_path() -> Path:
    return Path(APPDATA_PATH) / "default_translation_context.json"


def _generated_aliases(source: str) -> Tuple[str, ...]:
    forms = tuple(dict.fromkeys(x.strip() for x in re.split(r"[/／、,，]", source) if x.strip()))
    return forms if len(forms) > 1 else ()


def _entry_sources(entry: GlossaryEntry) -> Set[str]:
    return {entry.source, *entry.aliases}


@dataclass
class ProjectTranslationContext:
    """Project-scoped background, style notes, language-isolated glossary, and shared DNT rules."""

    project_id: str
    project_label: str = ""
    media_fingerprint: str = ""
    source_language: str = ""
    target_language: str = ""
    background: str = ""
    style_notes: str = ""
    glossary: List[GlossaryEntry] = field(default_factory=list)
    glossary_by_language: Dict[str, List[GlossaryEntry]] = field(default_factory=dict)
    do_not_translate: List[DoNotTranslateEntry] = field(default_factory=list)
    glossary_enabled: bool = True
    auto_glossary_enabled: bool = True
    auto_glossary_prompt_override: str = ""
    do_not_translate_enabled: bool = True
    cast_pairs: List[CastPair] = field(default_factory=list)
    context_revision: int = 0
    last_write_kind: str = "manual"
    last_manual_revision: int = 0
    inherited_default: bool = field(default=False, repr=False, compare=False)
    migrated_legacy_auto_glossary_langs: List[str] = field(default_factory=list)
    schema_version: int = CONTEXT_SCHEMA_VERSION
    exists_on_disk: bool = False

    @property
    def has_context(self) -> bool:
        return self.exists_on_disk or self.inherited_default

    def __post_init__(self) -> None:
        normalized_map: Dict[str, List[GlossaryEntry]] = {}
        for lang_key, items in (self.glossary_by_language or {}).items():
            nk = normalize_glossary_language(lang_key)
            normalized_map[nk] = list(items or ())
        super().__setattr__("glossary_by_language", normalized_map)
        active_lang = normalize_glossary_language(self.target_language)
        if self.glossary and active_lang not in self.glossary_by_language:
            self.glossary_by_language[active_lang] = list(self.glossary)
        elif not self.glossary and self.glossary_by_language:
            bucket = self.glossary_by_language.get(active_lang)
            if bucket is None and active_lang:
                # Only fall back to legacy untagged "" bucket when no named language buckets exist
                named = [k for k in self.glossary_by_language if k]
                if not named:
                    bucket = self.glossary_by_language.get("")
            super().__setattr__("glossary", list(bucket or ()))

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "glossary" and hasattr(self, "glossary_by_language"):
            lang_key = normalize_glossary_language(getattr(self, "target_language", ""))
            self.glossary_by_language[lang_key] = list(value or ())

    # ------------------------------------------------------------------ Language-Isolated Glossary Access

    def glossary_for_language(self, target_language: Optional[str] = None) -> List[GlossaryEntry]:
        """Return all glossary entries (including model_suggested/rejected) for `target_language`."""
        lang_key = normalize_glossary_language(
            self.target_language if target_language is None else target_language
        )
        if lang_key in self.glossary_by_language:
            return list(self.glossary_by_language[lang_key])
        if not lang_key:
            return list(self.glossary_by_language.get("", self.glossary))
        # Legacy v1 migration fallback: if ONLY the untagged "" bucket exists, expose it cleanly.
        named_buckets = [k for k in self.glossary_by_language if k]
        if not named_buckets and "" in self.glossary_by_language:
            return list(self.glossary_by_language[""])
        return []

    def set_glossary_for_language(
        self,
        target_language: Optional[str],
        entries: Sequence[GlossaryEntry],
        *,
        claim_legacy_untagged: bool = True,
    ) -> None:
        lang_key = normalize_glossary_language(
            self.target_language if target_language is None else target_language
        )
        new_list = list(entries or ())
        self.glossary_by_language[lang_key] = new_list
        if claim_legacy_untagged and lang_key and "" in self.glossary_by_language:
            # Once a concrete language claims the legacy untagged bucket, clear "" so other languages stay isolated.
            self.glossary_by_language.pop("", None)
        if lang_key == normalize_glossary_language(self.target_language):
            super().__setattr__("glossary", list(new_list))

    def verified_glossary(self, target_language: Optional[str] = None) -> List[GlossaryEntry]:
        """Return ONLY enabled user_verified entries for `target_language`."""
        if not self.glossary_enabled:
            return []
        return [
            e
            for e in self.glossary_for_language(target_language)
            if e.normalized_status() == "user_verified" and bool(e.enabled)
        ]

    def active_glossary_entries(
        self,
        target_language: Optional[str] = None,
        *,
        include_suggested: bool = True,
    ) -> List[GlossaryEntry]:
        """Return enabled non-rejected glossary entries for `target_language`."""
        if not self.glossary_enabled:
            return []
        out: List[GlossaryEntry] = []
        for e in self.glossary_for_language(target_language):
            if not bool(e.enabled):
                continue
            status = e.normalized_status()
            if status == "user_verified":
                out.append(e)
            elif include_suggested and status == "model_suggested":
                out.append(e)
        return out

    def rejected_glossary_sources(self, target_language: Optional[str] = None) -> Set[str]:
        sources: Set[str] = set()
        for e in self.glossary_for_language(target_language):
            if e.normalized_status() == "rejected":
                sources.update(_entry_sources(e))
        return sources

    def active_do_not_translate(self) -> List[DoNotTranslateEntry]:
        if not self.do_not_translate_enabled:
            return []
        return [
            e
            for e in self.do_not_translate
            if bool(e.enabled)
            and validate_match_pattern(e.pattern, e.normalized_match_mode(), case_sensitive=e.case_sensitive)[0]
        ]

    def effective_cast_pairs(self, target_language: Optional[str] = None) -> List[CastPair]:
        """Return explicit cast pairs plus Role-VA lines parsed from verified glossary/background."""
        seen = {}
        for pair in self.cast_pairs:
            if isinstance(pair, CastPair):
                seen[(pair.role_ja, pair.va_ja)] = pair
        glossary_text = format_glossary_lines(
            self.verified_glossary(target_language), only_verified=True
        )
        for source_text in (glossary_text, self.background):
            for pair in parse_cast_pairs_from_text(source_text):
                seen.setdefault((pair.role_ja, pair.va_ja), pair)
        return list(seen.values())

    # ------------------------------------------------------------------ Prompt & Version Compilation

    def compile_base_prompt_text(self) -> str:
        """Compile global background + style instructions WITHOUT dumping the full glossary.

        Used by per-batch glossary matching so each chunk only receives terms that match it.
        """
        parts = []
        bg = (self.background or "").strip()
        if bg:
            parts.append(f"【作品背景与人物关系】\n{bg}")
        style = (self.style_notes or "").strip()
        if style:
            parts.append(f"【翻译风格与要求】\n{style}")
        return "\n\n".join(parts)

    def compile_prompt_text(
        self,
        target_language: Optional[str] = None,
        *,
        include_suggested: bool = False,
    ) -> str:
        """Compile verified project context into prompt text (backward-compatible full compilation)."""
        parts = []
        bg = (self.background or "").strip()
        if bg:
            parts.append(f"【作品背景与人物关系】\n{bg}")
        verified = self.verified_glossary(target_language)
        if verified:
            lines = []
            for e in verified:
                meta = []
                if e.reading:
                    meta.append(f"读音：{e.reading}")
                note = e.effective_note()
                if note:
                    meta.append(note)
                suffix = f"（{'；'.join(meta)}）" if meta else ""
                if e.target and e.target != e.source:
                    lines.append(f"{e.source}{suffix} -> {e.target}")
                else:
                    lines.append(f"{e.source}{suffix}")
            parts.append("【专有名词 / 术语对照表（已人工确认）】\n" + "\n".join(lines))
        if include_suggested and self.glossary_enabled:
            suggested = [
                e
                for e in self.glossary_for_language(target_language)
                if e.normalized_status() == "model_suggested" and bool(e.enabled)
            ]
            if suggested:
                lines = []
                for e in suggested:
                    note = e.effective_note()
                    suffix = f"（{note}）" if note else ""
                    lines.append(f"{e.source} -> {e.target}{suffix}")
                parts.append("【全片高频人名与术语统一参考】\n" + "\n".join(lines))
        style = (self.style_notes or "").strip()
        if style:
            parts.append(f"【翻译风格与要求】\n{style}")
        return "\n\n".join(parts)

    def global_context_version(self, target_language: Optional[str] = None) -> str:
        """Deterministic SHA-256 over ONLY global non-term context (background, style, cast_pairs).

        Paired with per-batch matched rules hash so editing an unrelated term never invalidates
        unmatched batches.
        """
        lang_key = normalize_glossary_language(
            self.target_language if target_language is None else target_language
        )
        canonical = {
            "background": (self.background or "").strip(),
            "style_notes": (self.style_notes or "").strip(),
            "cast_pairs": [p.to_dict() for p in self.cast_pairs],
            "target_language": lang_key,
        }
        return hashlib.sha256(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def glossary_version(self, target_language: Optional[str] = None) -> str:
        """Full context version hash (kept for backward-compatible callers and full diagnostics)."""
        canonical = {
            "background": (self.background or "").strip(),
            "style_notes": (self.style_notes or "").strip(),
            "glossary_enabled": bool(self.glossary_enabled),
            "verified_glossary": [
                {
                    "source": e.source.strip(),
                    "target": e.target.strip(),
                    "reading": e.reading.strip(),
                    "note": e.effective_note(),
                    "match_mode": e.normalized_match_mode(),
                }
                for e in self.verified_glossary(target_language)
            ],
            "suggested_glossary": [
                {
                    "source": e.source.strip(),
                    "target": e.target.strip(),
                    "note": e.effective_note(),
                    "match_mode": e.normalized_match_mode(),
                }
                for e in self.active_glossary_entries(target_language, include_suggested=True)
                if e.normalized_status() == "model_suggested"
            ],
            "do_not_translate_enabled": bool(self.do_not_translate_enabled),
            "do_not_translate": [e.to_dict() for e in self.active_do_not_translate()],
            "cast_pairs": [p.to_dict() for p in self.cast_pairs],
        }
        return hashlib.sha256(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def is_empty(self, target_language: Optional[str] = None) -> bool:
        return not (
            (self.background or "").strip()
            or (self.style_notes or "").strip()
            or self.active_glossary_entries(target_language, include_suggested=True)
            or self.active_do_not_translate()
            or self.cast_pairs
        )

    # ------------------------------------------------------------------ Auto-Glossary Merge & Migration

    def merge_auto_glossary(
        self,
        target_language: str,
        entries: Sequence[Tuple[str, str, str]],
        *,
        mark_legacy_migrated: bool = False,
    ) -> int:
        """Merge extracted `(source, target, note)` terms into `target_language` bucket safely.

        Precedence invariants:
        - NEVER overwrites or modifies existing `user_verified` entries.
        - NEVER resurrects `rejected` entries.
        - NEVER overwrites existing `model_suggested` entries (preserves user disable/edit).
        - Skips entries whose source is protected by an enabled Do-Not-Translate rule.
        """
        lang_key = normalize_glossary_language(target_language)
        current = self.glossary_for_language(lang_key)
        dnt_rules = self.active_do_not_translate()

        protected_sources: Set[str] = set()
        for existing in current:
            protected_sources.update(_entry_sources(existing))

        added = 0
        for item in entries or ():
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                continue
            src = str(item[0] or "").strip()
            tgt = str(item[1] or "").strip()
            note = str(item[2] or "").strip() if len(item) >= 3 else ""
            if not src or not tgt:
                continue
            aliases = _generated_aliases(src)
            variants = {src, *aliases}
            if variants & protected_sources:
                continue
            if dnt_rules and any(find_dnt_spans(v, dnt_rules) for v in variants):
                continue
            current.append(
                GlossaryEntry(
                    source=src,
                    aliases=aliases,
                    target=tgt,
                    note=note,
                    category=note,
                    status="model_suggested",
                    match_mode="literal",
                    enabled=True,
                )
            )
            protected_sources.update(variants)
            added += 1

        if added > 0 or (lang_key and lang_key not in self.glossary_by_language and current):
            self.set_glossary_for_language(lang_key, current)
        if mark_legacy_migrated and lang_key and lang_key not in self.migrated_legacy_auto_glossary_langs:
            self.migrated_legacy_auto_glossary_langs.append(lang_key)
        return added

    def migrate_legacy_auto_glossary(self, target_language: str, legacy_prompt_block: str) -> int:
        """One-time migration of legacy `translation_state.auto_glossary_prompt` into structured context."""
        lang_key = normalize_glossary_language(target_language)
        if not lang_key or lang_key in self.migrated_legacy_auto_glossary_langs:
            return 0
        parsed = parse_auto_glossary_prompt_block(legacy_prompt_block)
        return self.merge_auto_glossary(lang_key, parsed, mark_legacy_migrated=True)

    # ------------------------------------------------------------------ Preset Export / Import

    def export_rules_payload(self, target_language: Optional[str] = None) -> Dict[str, Any]:
        lang_key = normalize_glossary_language(
            self.target_language if target_language is None else target_language
        )
        return {
            "format": "videocaptioner_term_rules_v1",
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "project_label": self.project_label,
            "target_language": lang_key,
            "glossary_enabled": bool(self.glossary_enabled),
            "auto_glossary_enabled": bool(self.auto_glossary_enabled),
            "auto_glossary_prompt_override": self.auto_glossary_prompt_override,
            "do_not_translate_enabled": bool(self.do_not_translate_enabled),
            "glossary": [
                e.to_dict()
                for e in self.glossary_for_language(lang_key)
                if e.normalized_status() != "rejected"
            ],
            "do_not_translate": [e.to_dict() for e in self.do_not_translate],
            "background": self.background,
            "style_notes": self.style_notes,
        }

    def import_rules_payload(
        self,
        payload: Dict[str, Any],
        target_language: Optional[str] = None,
        *,
        merge: bool = True,
        include_background_style: bool = False,
    ) -> Tuple[int, int]:
        """Import glossary & DNT rules from a preset or another project context JSON.

        Returns `(glossary_imported_count, dnt_imported_count)`.
        """
        if not isinstance(payload, dict):
            raise ValueError("导入文件格式无效，需要 JSON 对象")
        lang_key = normalize_glossary_language(
            self.target_language if target_language is None else target_language
        )

        by_lang = payload.get("glossary_by_language")
        if isinstance(by_lang, dict) and by_lang:
            # v2 project files also contain a compatibility copy for the last edited language.
            raw_glossary = by_lang.get(lang_key)
            if raw_glossary is None and set(by_lang) == {""}:
                raw_glossary = by_lang[""]
            if raw_glossary is None and any(by_lang.values()):
                raise ValueError(f"源项目没有{lang_key}术语，请切换到对应语言再导入")
        else:
            raw_glossary = payload.get("glossary")
            source_lang = normalize_glossary_language(payload.get("target_language"))
            if raw_glossary and lang_key and source_lang and source_lang != lang_key:
                raise ValueError(f"预设语言为{source_lang}，请切换到对应语言再导入")
        raw_dnt = payload.get("do_not_translate") or []

        imported_glossary: List[GlossaryEntry] = []
        for item in raw_glossary or ():
            entry = GlossaryEntry.from_dict(item)
            if entry is None or entry.normalized_status() == "rejected":
                continue
            imported_glossary.append(entry)

        imported_dnt: List[DoNotTranslateEntry] = []
        for item in raw_dnt:
            entry = DoNotTranslateEntry.from_dict(item)
            if entry is not None:
                imported_dnt.append(entry)

        if merge:
            cur_g = self.glossary_for_language(lang_key)
            existing_g_keys = {(e.source, e.normalized_match_mode()) for e in cur_g if e.normalized_status() != "rejected"}
            # Replace rejected with imported only if user explicitly imported it
            cur_g = [
                e for e in cur_g
                if not (
                    e.normalized_status() == "rejected"
                    and (e.source, e.normalized_match_mode()) in {(x.source, x.normalized_match_mode()) for x in imported_glossary}
                )
            ]
            g_added = 0
            for entry in imported_glossary:
                k = (entry.source, entry.normalized_match_mode())
                if k in existing_g_keys:
                    continue
                cur_g.append(entry)
                existing_g_keys.add(k)
                g_added += 1
            self.set_glossary_for_language(lang_key, cur_g)

            existing_d_keys = {(e.pattern, e.normalized_match_mode(), e.case_sensitive) for e in self.do_not_translate}
            d_added = 0
            for entry in imported_dnt:
                k = (entry.pattern, entry.normalized_match_mode(), entry.case_sensitive)
                if k in existing_d_keys:
                    continue
                self.do_not_translate.append(entry)
                existing_d_keys.add(k)
                d_added += 1
        else:
            rejected_keep = [
                e for e in self.glossary_for_language(lang_key) if e.normalized_status() == "rejected"
            ]
            self.set_glossary_for_language(lang_key, imported_glossary + rejected_keep)
            self.do_not_translate = list(imported_dnt)
            g_added = len(imported_glossary)
            d_added = len(imported_dnt)

        if include_background_style:
            if payload.get("background"):
                self.background = str(payload.get("background") or "")
            if payload.get("style_notes"):
                self.style_notes = str(payload.get("style_notes") or "")
        return g_added, d_added

    # ------------------------------------------------------------------ Serialization & Persistence

    def to_dict(self) -> Dict[str, Any]:
        active_lang = normalize_glossary_language(self.target_language)
        by_lang_payload = {
            normalize_glossary_language(lang): [e.to_dict() for e in entries]
            for lang, entries in self.glossary_by_language.items()
            if entries or lang == active_lang
        }
        active_entries = self.glossary_for_language(active_lang)
        return {
            "schema_version": CONTEXT_SCHEMA_VERSION,
            "context_revision": int(self.context_revision),
            "last_write_kind": self.last_write_kind or "manual",
            "last_manual_revision": self.last_manual_revision,
            "project_id": self.project_id,
            "project_label": self.project_label,
            "media_fingerprint": self.media_fingerprint,
            "source_language": self.source_language,
            "target_language": active_lang,
            "background": self.background,
            "style_notes": self.style_notes,
            "glossary_enabled": bool(self.glossary_enabled),
            "auto_glossary_enabled": bool(self.auto_glossary_enabled),
            "auto_glossary_prompt_override": str(self.auto_glossary_prompt_override or ""),
            "do_not_translate_enabled": bool(self.do_not_translate_enabled),
            "glossary": [e.to_dict() for e in active_entries],
            "glossary_by_language": by_lang_payload,
            "do_not_translate": [e.to_dict() for e in self.do_not_translate],
            "cast_pairs": [p.to_dict() for p in self.cast_pairs],
            "migrated_legacy_auto_glossary_langs": sorted(set(self.migrated_legacy_auto_glossary_langs)),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, exists_on_disk: bool = True) -> "ProjectTranslationContext":
        target_lang = normalize_glossary_language(data.get("target_language", ""))
        raw_by_lang = data.get("glossary_by_language")
        by_lang: Dict[str, List[GlossaryEntry]] = {}
        if isinstance(raw_by_lang, dict):
            for lang_key, raw_list in raw_by_lang.items():
                if not isinstance(raw_list, list):
                    continue
                entries = [e for e in (GlossaryEntry.from_dict(item) for item in raw_list) if e is not None]
                by_lang[normalize_glossary_language(lang_key)] = entries

        raw_glossary = data.get("glossary") or []
        legacy_entries = [
            e for e in (GlossaryEntry.from_dict(item) for item in raw_glossary) if e is not None
        ]
        if legacy_entries and target_lang not in by_lang:
            by_lang[target_lang] = legacy_entries

        raw_dnt = data.get("do_not_translate") or []
        dnt_entries = [
            e for e in (DoNotTranslateEntry.from_dict(item) for item in raw_dnt) if e is not None
        ]
        raw_cast = data.get("cast_pairs") or []
        cast_pairs = [
            p for p in (CastPair.from_dict(item) for item in raw_cast) if p is not None
        ]
        raw_migrated = data.get("migrated_legacy_auto_glossary_langs") or []
        migrated_langs = [
            normalize_glossary_language(x) for x in raw_migrated if normalize_glossary_language(x)
        ]

        active_entries = list(by_lang.get(target_lang, legacy_entries))
        return cls(
            project_id=str(data.get("project_id", "")),
            project_label=str(data.get("project_label", "")),
            media_fingerprint=str(data.get("media_fingerprint", "")),
            source_language=str(data.get("source_language", "")),
            target_language=target_lang,
            background=str(data.get("background", "")),
            style_notes=str(data.get("style_notes", "")),
            glossary=active_entries,
            glossary_by_language=by_lang,
            do_not_translate=dnt_entries,
            glossary_enabled=bool(data.get("glossary_enabled", True)),
            auto_glossary_enabled=bool(data.get("auto_glossary_enabled", True)),
            auto_glossary_prompt_override=str(data.get("auto_glossary_prompt_override", "") or ""),
            do_not_translate_enabled=bool(data.get("do_not_translate_enabled", True)),
            cast_pairs=cast_pairs,
            context_revision=int(data.get("context_revision", 0) or 0),
            # Old files have no history before the final write. Treat it as a conflict boundary.
            last_manual_revision=int(data.get("last_manual_revision", data.get("context_revision", 0)) or 0),
            last_write_kind=str(data.get("last_write_kind", "manual") or "manual"),
            migrated_legacy_auto_glossary_langs=migrated_langs,
            schema_version=int(data.get("schema_version", CONTEXT_SCHEMA_VERSION) or 1),
            exists_on_disk=exists_on_disk,
        )

    @classmethod
    def _read_path_unlocked(cls, path: Path) -> Optional["ProjectTranslationContext"]:
        for candidate in (path, Path(str(path) + ".bak")):
            if not candidate.is_file():
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return cls.from_dict(data, exists_on_disk=True)
            except (OSError, ValueError) as exc:
                logger.warning("读取项目上下文失败 %s: %s", candidate, exc)
        return None

    def save(
        self,
        path: Path,
        *,
        expected_revision: Optional[int] = None,
        merge_background_for_language: Optional[str] = None,
        write_kind: str = "manual",
    ) -> None:
        """Persist context atomically under a per-project lock with optimistic revision safety."""
        with project_file_lock(path):
            disk_ctx = self._read_path_unlocked(path)
            disk_rev = disk_ctx.context_revision if disk_ctx is not None else 0
            if disk_ctx:
                self._check_identity(disk_ctx, path)
            if expected_revision is not None and disk_rev != expected_revision:
                # A final auto write alone does not prove every intervening revision was automatic.
                if not (
                    disk_ctx and write_kind == "manual" and disk_ctx.last_write_kind == "auto_glossary"
                    and disk_ctx.last_manual_revision <= expected_revision < disk_rev
                ):
                    raise StateConflictError(
                        f"项目术语与文稿上下文已被其他操作修改（磁盘版本 {disk_rev}，当前 {expected_revision}），请重新打开核对后再保存"
                    )
                for lang, entries in disk_ctx.glossary_by_language.items():
                    self.merge_auto_glossary(lang, [
                        (e.source, e.target, e.effective_note()) for e in entries
                        if e.normalized_status() == "model_suggested" and e.enabled
                    ])
                self.migrated_legacy_auto_glossary_langs = sorted(set(
                    self.migrated_legacy_auto_glossary_langs + disk_ctx.migrated_legacy_auto_glossary_langs
                ))
            next_rev = max(self.context_revision, disk_rev) + 1
            manual_rev = next_rev if write_kind == "manual" else self.last_manual_revision
            payload = self.to_dict()
            payload.update(context_revision=next_rev, last_manual_revision=manual_rev, last_write_kind=write_kind)
            atomic_write_json(path, payload, keep_backup=True)
            self.context_revision = next_rev
            self.last_manual_revision = manual_rev
            self.last_write_kind = write_kind
            self.exists_on_disk = True
            self.inherited_default = False

    def _check_identity(self, disk, path: Path) -> None:
        if ((disk.project_id and disk.project_id != self.project_id) or
                (self.media_fingerprint and disk.media_fingerprint and self.media_fingerprint != disk.media_fingerprint)):
            raise StateConflictError(f"字幕与保存的项目上下文身份不一致，请核对关联媒体：{path}")

    @classmethod
    def _new_project(cls, project_id, label, media_fp):
        # Copy template values, never its identity, revision, or migration history.
        template = cls._read_path_unlocked(default_context_path())
        if template is None:
            return cls(project_id=project_id, project_label=label, media_fingerprint=media_fp)
        return replace(
            template, project_id=project_id, project_label=label, media_fingerprint=media_fp,
            context_revision=0, last_manual_revision=0, last_write_kind="manual",
            exists_on_disk=False, inherited_default=True, migrated_legacy_auto_glossary_langs=[],
        )

    @classmethod
    def merge_auto_glossary_on_disk(
        cls,
        subtitle_path: Optional[str],
        video_path: Optional[str],
        target_language: str,
        entries: Sequence[Tuple[str, str, str]],
        *,
        mark_legacy_migrated: bool = False,
    ) -> Tuple["ProjectTranslationContext", int]:
        """Concurrency-safe background merge: locks, reloads latest disk state, merges, and saves."""
        source = resolve_project_source(subtitle_path, video_path)
        path, _, _, _ = _context_path_for_source(source, video_path)
        with project_file_lock(path):
            # Same identity checks, legacy sidecar selection and template inheritance as foreground loads.
            ctx, resolved_path = cls.load(subtitle_path, video_path)
            if resolved_path != path:
                raise StateConflictError("自动提取时项目路径已变更，请重新加载字幕")
            if not ctx.target_language:
                ctx.target_language = normalize_glossary_language(target_language)
            if not mark_legacy_migrated and (not ctx.glossary_enabled or not ctx.auto_glossary_enabled):
                return ctx, 0
            before_migrated = list(ctx.migrated_legacy_auto_glossary_langs)
            added = ctx.merge_auto_glossary(
                target_language,
                entries,
                mark_legacy_migrated=mark_legacy_migrated,
            )
            migrated_changed = ctx.migrated_legacy_auto_glossary_langs != before_migrated
            if added > 0 or migrated_changed:
                ctx.context_revision = int(ctx.context_revision) + 1
                ctx.last_write_kind = "auto_glossary"
                atomic_write_json(path, ctx.to_dict(), keep_backup=True)
                ctx.exists_on_disk = True
                ctx.inherited_default = False
            return ctx, added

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
                    if read_path != path:
                        # The legacy export revision belongs to another file. Our first write
                        # must still detect a competing writer at the canonical path.
                        ctx.context_revision = ctx.last_manual_revision = 0
                    ctx.project_id = project_id
                    ctx.project_label = label if read_path != path else (ctx.project_label or label)
                    if media_fp and not ctx.media_fingerprint:
                        ctx.media_fingerprint = media_fp
                    return ctx, path
            except (OSError, ValueError) as exc:
                logger.warning("读取项目上下文失败 %s: %s", candidate, exc)
        return cls._new_project(project_id, label, media_fp), path


def load_default_context() -> ProjectTranslationContext:
    """Load global default translation context template (with fallback to cfg.custom_prompt_text)."""
    path = default_context_path()
    ctx = ProjectTranslationContext._read_path_unlocked(path)
    if ctx is not None:
        ctx.project_id = "__global_default__"
        ctx.project_label = "全局默认模板"
        return ctx
    return ProjectTranslationContext(
        project_id="__global_default__",
        project_label="全局默认模板",
        exists_on_disk=False,
    )


def save_default_context(ctx: ProjectTranslationContext) -> None:
    ctx.project_id = "__global_default__"
    ctx.project_label = "全局默认模板"
    ctx.save(default_context_path(), expected_revision=ctx.context_revision)


def list_saved_project_contexts() -> List[Dict[str, Any]]:
    """Discover saved project context files under work-dir and cache for cross-project import."""
    found: List[Dict[str, Any]] = []
    seen_paths: Set[str] = set()
    candidates: List[Path] = []

    cache_ctx_dir = Path(CACHE_PATH) / "translation_contexts"
    if cache_ctx_dir.is_dir():
        candidates.extend(cache_ctx_dir.glob("*.json"))
    work_dir = Path(WORK_PATH)
    if work_dir.is_dir():
        candidates.extend(work_dir.glob("*/translation_context.*.json"))

    for path in candidates:
        if path.name.endswith(".bak"):
            continue
        key = str(path.resolve()).casefold()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            ctx = ProjectTranslationContext.from_dict(data, exists_on_disk=True)
            total_glossary = sum(
                len([e for e in entries if e.normalized_status() != "rejected"])
                for entries in ctx.glossary_by_language.values()
            )
            found.append(
                {
                    "path": str(path),
                    "project_id": ctx.project_id,
                    "project_label": ctx.project_label or path.stem,
                    "languages": sorted(k for k in ctx.glossary_by_language if k),
                    "glossary_count": total_glossary,
                    "dnt_count": len(ctx.do_not_translate),
                    "updated_at": str(data.get("updated_at") or ""),
                }
            )
        except (OSError, ValueError):
            continue
    found.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return found
