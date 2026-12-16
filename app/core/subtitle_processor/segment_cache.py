"""Two-layer per-segment translation cache: BatchContextSnapshot + TranslationRequest.

Separates semantic window identity (locked BEFORE cache lookup) from the runtime
missing-target request (built AFTER cache lookup) so:
1. Any edit inside a batch changes `window_context_hash` -> invalidates that batch
   completely (ZERO stale-context cache hits).
2. Unchanged batches elsewhere in the video keep identical `window_context_hash`
   even when earlier insertions shift global row numbers -> 100% cache hit.
3. Re-running an interrupted/partially-failed batch with the EXACT same source window
   achieves safe Partial Cache Hit: only missing IDs are requested from the LLM while
   cached rows remain as read-only context in the window.
"""

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from app.core.bk_asr.asr_data import normalize_basis_text
from app.core.subtitle_processor.translation_alignment import (
    TranslationRow,
    make_translation_row,
)

SEGMENT_CACHE_PROMPT_VERSION = "v2.3-ordered-window"


def _gap_bucket(row: Any) -> str:
    if not isinstance(row, dict):
        return "0"
    try:
        gap = float(row.get("gap", 0.0) or 0.0)
    except (TypeError, ValueError):
        return "0"
    if gap < 0:
        return "overlap"
    if gap >= 2.0:
        return "scene"
    if gap >= 0.8:
        return "pause"
    return "cont"


def _row_norm_text(row: Any) -> str:
    raw = row.get("src", "") if isinstance(row, dict) else str(row or "")
    return normalize_basis_text(raw)


def normalize_provider_id(base_url: str) -> str:
    raw = (base_url or "").strip().rstrip("/").lower()
    parsed = urlparse(raw)
    return f"{parsed.netloc}{parsed.path}" if parsed.netloc else raw


@dataclass(frozen=True)
class BatchContextSnapshot:
    """Immutable semantic context snapshot frozen BEFORE cache lookup."""

    window_context_hash: str
    source_language: str
    target_language: str
    provider_id: str
    model_name: str
    generation_params: Dict[str, Any]
    prompt_version: str
    glossary_version: str
    mode: str = "batch"
    exact_dnt_spans_by_slot: Tuple[Tuple[str, ...], ...] = ()

    @classmethod
    def build(
        cls,
        *,
        batch_rows: Sequence[Any],
        before: Sequence[Any],
        after: Sequence[Any],
        source_language: str,
        target_language: str,
        base_url: str,
        model_name: str,
        temperature: float,
        is_reflect: bool,
        prompt_hash: str,
        glossary_version: str,
        mode: str = "batch",
        exact_dnt_spans_by_slot: Optional[Sequence[Sequence[str]]] = None,
    ) -> "BatchContextSnapshot":
        # Window fingerprint captures all texts & silence buckets visible to the LLM
        # while remaining decoupled from absolute global row numbers and absolute timestamps.
        dnt_slots = tuple(tuple(str(s) for s in slot) for slot in (exact_dnt_spans_by_slot or ()))
        window_payload: Dict[str, Any] = {
            "mode": mode,
            "before": [_row_norm_text(r) for r in before],
            "batch": [
                {"src": _row_norm_text(r), "gap_bucket": _gap_bucket(r)}
                for r in batch_rows
            ],
            "after": [_row_norm_text(r) for r in after],
        }
        if any(dnt_slots):
            # Include exact un-normalized protected substrings so NFKC/whitespace folding
            # never causes a false cache hit across distinct DNT literals.
            window_payload["exact_dnt_spans"] = [list(slot) for slot in dnt_slots]
        window_hash = hashlib.sha256(
            json.dumps(window_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return cls(
            window_context_hash=window_hash,
            source_language=(source_language or "").strip().lower(),
            target_language=(target_language or "").strip(),
            provider_id=normalize_provider_id(base_url),
            model_name=(model_name or "").strip(),
            generation_params={"temperature": round(float(temperature), 3), "is_reflect": bool(is_reflect)},
            prompt_version=f"{SEGMENT_CACHE_PROMPT_VERSION}:{prompt_hash[:16]}",
            glossary_version=(glossary_version or "").strip(),
            mode=mode,
            exact_dnt_spans_by_slot=dnt_slots if any(dnt_slots) else (),
        )

    def segment_cache_key(self, slot_index: int, source_text: str) -> str:
        payload: Dict[str, Any] = {
            "src": normalize_basis_text(source_text),
            "slot": int(slot_index),
            "window_context_hash": self.window_context_hash,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "provider_id": self.provider_id,
            "model_name": self.model_name,
            "generation_params": self.generation_params,
            "prompt_version": self.prompt_version,
            "glossary_version": self.glossary_version,
            "mode": self.mode,
        }
        if 0 <= int(slot_index) < len(self.exact_dnt_spans_by_slot):
            slot_spans = self.exact_dnt_spans_by_slot[int(slot_index)]
            if slot_spans:
                payload["exact_dnt_spans"] = list(slot_spans)
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass
class TranslationRequest:
    """Runtime generation request computed AFTER checking per-segment cache against a snapshot."""

    snapshot: BatchContextSnapshot
    cached_rows: Dict[str, TranslationRow] = field(default_factory=dict)
    missing_keys: List[str] = field(default_factory=list)
    segment_keys: Dict[str, str] = field(default_factory=dict)


def build_translation_request(
    *,
    subtitle_chunk: Dict[str, Any],
    snapshot: BatchContextSnapshot,
    cache_manager: Any,
    use_cache: bool,
    readonly_keys=(),
) -> TranslationRequest:
    """Query per-segment cache for each slot in the frozen BatchContextSnapshot."""
    req = TranslationRequest(snapshot=snapshot)
    keys = list(subtitle_chunk.keys())
    for slot_idx, key in enumerate(keys):
        if key in readonly_keys:
            continue
        src = _row_norm_text(subtitle_chunk[key])
        raw_src = (
            str(subtitle_chunk[key].get("src", ""))
            if isinstance(subtitle_chunk[key], dict)
            else str(subtitle_chunk[key] or "")
        )
        ckey = snapshot.segment_cache_key(slot_idx, src)
        req.segment_keys[key] = ckey
        if not use_cache:
            req.missing_keys.append(key)
            continue
        hit = cache_manager.get_segment_translation(ckey)
        if isinstance(hit, dict) and str(hit.get("translated_text") or "").strip():
            req.cached_rows[key] = make_translation_row(
                raw_src,
                hit.get("corrected_text"),
                hit["translated_text"],
            )
        else:
            req.missing_keys.append(key)
    return req


def persist_healthy_segment_cache(
    *,
    request: TranslationRequest,
    subtitle_chunk: Dict[str, Any],
    rows: Dict[str, TranslationRow],
    cache_manager: Any,
    excluded_keys: Optional[set[str]] = None,
) -> int:
    """Persist ONLY healthy rows (no L1 failure, no unresolved L2 risk, not skipped)."""
    excluded = excluded_keys or set()
    written = 0
    for key, ckey in request.segment_keys.items():
        if key in excluded or key not in rows:
            continue
        row = rows[key]
        if not (row.translation or "").strip() or (row.review_note or "").strip():
            continue
        raw_src = (
            str(subtitle_chunk[key].get("src", ""))
            if isinstance(subtitle_chunk[key], dict)
            else str(subtitle_chunk[key] or "")
        )
        proposed_corr = (
            row.corrected_text if row.translation_basis == "proposed_correction" else None
        )
        cache_manager.set_segment_translation(
            ckey,
            model_name=request.snapshot.model_name,
            target_language=request.snapshot.target_language,
            source_text=raw_src,
            corrected_text=proposed_corr,
            translated_text=row.translation,
            translation_basis=row.translation_basis or "source",
            basis_text_hash=row.basis_text_hash,
        )
        written += 1
    return written
