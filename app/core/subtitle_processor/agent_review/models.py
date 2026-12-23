# -*- coding: utf-8 -*-
"""Data models, protocol constants, content hashing, and protection rules for Agent Review."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.bk_asr.asr_data import (
    UNCERTAIN_FLAG_MARKER,
    compute_row_content_hash,
    is_manual_review_flag,
)
from app.core.subtitle_processor.translation_state import compute_media_fingerprint

AGENT_PACK_SCHEMA_VERSION = 2
AGENT_CLI_RESULT_RECEIPT = ".agent_cli_result.json"
AGENT_AUDIO_PADDING_MS = 1000
AGENT_CLI_CHUNK_SIZE = 20

AGENT_BACKEND_CODEX = "codex"
AGENT_BACKEND_ANTIGRAVITY = "antigravity"
AGENT_BACKEND_CLAUDE = "claude"
AGENT_BACKEND_CUSTOM = "custom"
AGENT_BACKENDS = (
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_ANTIGRAVITY,
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CUSTOM,
)

AGENT_BACKEND_LABELS = {
    AGENT_BACKEND_CODEX: "Codex CLI (codex exec)",
    AGENT_BACKEND_ANTIGRAVITY: "Antigravity CLI (agy · 支持听原声)",
    AGENT_BACKEND_CLAUDE: "Claude Code (claude -p)",
    AGENT_BACKEND_CUSTOM: "自定义 Agent 命令",
}

VALID_ACTIONS = ("keep", "replace", "delete", "mark_ignored", "insert_gap", "needs_human")
VALID_CONFIDENCES = ("high", "medium", "low")

ACTION_LABELS_ZH = {
    "keep": "保持现状（标记已复核）",
    "replace": "替换原文 / 译文",
    "delete": "删除此行（幻觉 / 无人声）",
    "mark_ignored": "标为免译 / 拟声",
    "insert_gap": "插入漏句并补翻",
    "needs_human": "留待人工确认",
}

CONFIDENCE_LABELS_ZH = {
    "high": "高把握",
    "medium": "中等把握",
    "low": "低把握",
}

HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

AGENT_DECISIONS_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "integer", "enum": [AGENT_PACK_SCHEMA_VERSION]},
        "batch_id": {"type": "string"},
        "agent_name": {"type": "string"},
        "audio_listened": {"type": "boolean"},
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "item_id": {"type": "string"},
                    "action": {"type": "string", "enum": list(VALID_ACTIONS)},
                    "new_original": {"type": "string"},
                    "new_translation": {"type": "string"},
                    "confidence": {"type": "string", "enum": list(VALID_CONFIDENCES)},
                    "reason": {"type": "string"},
                },
                "required": [
                    "item_id",
                    "action",
                    "new_original",
                    "new_translation",
                    "confidence",
                    "reason",
                ],
            },
        },
    },
    "required": ["schema_version", "batch_id", "agent_name", "audio_listened", "decisions"],
}


def row_content_hash_from_dict(seg: dict, *, legacy: bool = False) -> str:
    return compute_row_content_hash(
        text=str(seg.get("original_subtitle") or ""),
        corrected_text=str(seg.get("corrected_text") or ""),
        translated_text=str(seg.get("translated_subtitle") or ""),
        review_status=str(seg.get("review_status") or ("" if legacy else "pending")),
        translation_language=str(seg.get("translation_language") or ""),
    )


def _gap_content_hash(record: dict) -> str:
    fields = (
        "start_ms",
        "end_ms",
        "suggested_text",
        "whisper_text",
        "qwen_text",
        "audio_hash",
        "audio_track",
        "tier",
    )
    evidence = [record.get(key, "") for key in fields]
    return hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode("utf-8")).hexdigest()


def agent_gap_matches(item: dict, record: dict) -> bool:
    return bool(
        record
        and record.get("resolution", "pending") == "pending"
        and not record.get("linked_segment_id")
        and (record.get("start_ms"), record.get("end_ms")) == (item["start_ms"], item["end_ms"])
        and _gap_content_hash(record) == item.get("gap_content_hash")
    )


def agent_project_id(subtitle_path: Optional[str], media_path: Optional[str], session_id: str = "") -> str:
    subtitle = os.path.normcase(os.path.realpath(subtitle_path)) if subtitle_path else ""
    media = compute_media_fingerprint(media_path)
    if media_path and not media:
        media = os.path.normcase(os.path.realpath(media_path))
    identity = (subtitle, media, session_id if not subtitle else "")
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def agent_dismissal_key(item_id: str, batch_id: str) -> str:
    """A clean row manually submitted twice is a separate review in each batch."""
    if batch_id and item_id.startswith("manual-row:"):
        return f"{item_id}@{batch_id}"
    return item_id


def is_user_edited_uncertain_row(seg: Optional[dict]) -> bool:
    """Return True if a row was edited by the user and later explicitly flagged as uncertain."""
    if not seg:
        return False
    if str(seg.get("review_status") or "").strip() == "frozen":
        return False
    origin = str(seg.get("edit_origin") or "").strip()
    if origin not in ("user_edited", "user_requested"):
        return False
    lines = str(seg.get("translation_note") or "").splitlines()
    return any(is_manual_review_flag(line) for line in lines)


def is_row_protected_from_agent(
    seg: Optional[dict],
    *,
    explicitly_selected: bool = False,
) -> bool:
    """Return True if a row must NOT be automatically overwritten by an Agent."""
    if not seg:
        return False
    status = str(seg.get("review_status") or "").strip()
    if status == "frozen":
        return True
    origin = str(seg.get("edit_origin") or "").strip()
    if origin in ("user_edited", "user_requested"):
        return not is_user_edited_uncertain_row(seg)
    return False


def agent_row_keys(model_data: dict) -> Dict[str, Optional[str]]:
    by_id: Dict[str, Optional[str]] = {}
    for key, row in model_data.items():
        sid = row.get("segment_id")
        if sid:
            by_id[sid] = None if sid in by_id else key
    return by_id


def agent_live_row_key(model_data: dict, by_id: dict, item: dict) -> Optional[str]:
    """Match the actual exported row, including its time span when the clip was made."""
    key = by_id.get(item.get("segment_id"))
    row = model_data.get(key)
    if not row or not item.get("row_content_hash"):
        return None
    if (row.get("start_time"), row.get("end_time")) != (item.get("row_start_ms"), item.get("row_end_ms")):
        return None
    text_fields = (
        ("original_subtitle", "current_original"),
        ("translated_subtitle", "current_translation"),
        ("corrected_text", "corrected_text"),
        ("translation_note", "translation_note"),
    )
    if any(str(row.get(field) or "").strip() != item.get(exported, "") for field, exported in text_fields):
        return None
    expected_hash = item["row_content_hash"]
    if row_content_hash_from_dict(row) != expected_hash:
        if row.get("review_status") not in (None, "", "pending"):
            return None
        if row_content_hash_from_dict({**row, "review_status": ""}, legacy=True) != expected_hash:
            return None
    if item.get("audio_clip"):
        audio_start = item.get("audio_start_ms", item.get("start_ms"))
        audio_end = item.get("audio_end_ms", item.get("end_ms"))
        if (
            type(audio_start) is not int
            or type(audio_end) is not int
            or audio_end <= audio_start
            or audio_start - AGENT_AUDIO_PADDING_MS > row["start_time"]
            or audio_end + AGENT_AUDIO_PADDING_MS < row["end_time"]
        ):
            return None
    return key


def requires_review_audio(item: dict) -> bool:
    return bool(item.get("review_with_audio") or item.get("source") == "semantic"
                or any(iid.startswith("semantic:") for iid in item.get("alert_ids") or [item["item_id"]]))


def agent_alerts_match(item: dict, current_keys: Dict[str, str]) -> bool:
    expected = item.get("alert_keys", {})
    require_live = requires_review_audio(item)
    for iid in item.get("alert_ids") or [item["item_id"]]:
        if require_live or iid.startswith("tr-fail:"):
            if iid not in expected or iid not in current_keys or expected[iid] != current_keys[iid]:
                return False
        elif iid in expected and iid in current_keys and expected[iid] != current_keys[iid]:
            return False
    return True


@dataclass
class AgentPackItem:
    item_id: str
    source: str  # "translation" | "gap" | "verifier" | "heuristic" | "manual"
    category: str
    priority: str
    title: str
    plain_reason: str
    start_ms: int
    end_ms: int
    row_index: int = -1
    row_key: str = ""
    segment_id: str = ""
    gap_id: str = ""
    row_content_hash: str = ""
    row_start_ms: Optional[int] = None
    row_end_ms: Optional[int] = None
    gap_content_hash: str = ""
    alert_ids: List[str] = field(default_factory=list)
    alert_keys: Dict[str, str] = field(default_factory=dict)
    alert_spans: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    current_original: str = ""
    current_translation: str = ""
    corrected_text: str = ""
    translation_note: str = ""
    candidates: List[Dict[str, str]] = field(default_factory=list)
    before_context: List[Dict[str, str]] = field(default_factory=list)
    after_context: List[Dict[str, str]] = field(default_factory=list)
    audio_clip: str = ""
    audio_metrics: Dict[str, Any] = field(default_factory=dict)
    audio_error: str = ""
    explicitly_selected: bool = False
    review_with_audio: bool = False
    review_context_hash: Optional[str] = None
    audio_sha256: str = ""

    @property
    def audio_span(self) -> Tuple[int, int]:
        if self.row_start_ms is not None and self.row_end_ms is not None:
            return self.row_start_ms, self.row_end_ms
        return self.start_ms, self.end_ms

    def to_manifest_dict(self) -> dict:
        audio_start, audio_end = self.audio_span
        return {
            "item_id": self.item_id,
            "source": self.source,
            "category": self.category,
            "priority": self.priority,
            "title": self.title,
            "plain_reason": self.plain_reason,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_s": round(max(0, self.end_ms - self.start_ms) / 1000.0, 2),
            "row_index": self.row_index,
            "row_key": self.row_key,
            "segment_id": self.segment_id,
            "gap_id": self.gap_id,
            "row_content_hash": self.row_content_hash,
            "row_start_ms": self.row_start_ms,
            "row_end_ms": self.row_end_ms,
            "gap_content_hash": self.gap_content_hash,
            "alert_ids": list(self.alert_ids),
            "alert_keys": self.alert_keys,
            "alert_spans": self.alert_spans,
            "current_original": self.current_original,
            "current_translation": self.current_translation,
            "corrected_text": self.corrected_text,
            "translation_note": self.translation_note,
            "candidates": self.candidates,
            "before_context": self.before_context,
            "after_context": self.after_context,
            "audio_clip": self.audio_clip,
            "audio_start_ms": audio_start,
            "audio_end_ms": audio_end,
            "audio_metrics": self.audio_metrics,
            **({"audio_error": self.audio_error} if self.audio_error else {}),
            "explicitly_selected": self.explicitly_selected,
            "review_with_audio": self.review_with_audio,
            "review_context_hash": self.review_context_hash,
            "audio_sha256": self.audio_sha256,
        }


@dataclass
class AgentReviewPackInfo:
    pack_dir: Any  # Path
    manifest_path: Any  # Path
    prompt_path: Any  # Path
    decisions_path: Any  # Path
    item_count: int
    audio_clip_count: int
    clipboard_prompt: str
    batch_id: str
    project_id: str
    target_language: str
    items: List[AgentPackItem] = field(default_factory=list)
    skipped_protected_count: int = 0


@dataclass
class AgentDecision:
    item_id: str
    action: str
    confidence: str = "medium"
    new_original: str = ""
    new_translation: str = ""
    reason: str = ""
    suggestion: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "action": self.action,
            **({"suggestion": self.suggestion} if self.suggestion else {}),
            "confidence": self.confidence,
            "new_original": self.new_original,
            "new_translation": self.new_translation,
            "reason": self.reason,
        }


@dataclass
class AgentDecisionBundle:
    decisions: List[AgentDecision] = field(default_factory=list)
    agent_name: str = ""
    audio_listened: bool = False
    raw_source: str = ""
    batch_id: str = ""


@dataclass
class AgentApplySummary:
    applied_keep: int = 0
    applied_replace: int = 0
    applied_delete: int = 0
    applied_ignored: int = 0
    applied_insert_gap: int = 0
    deferred_for_human: int = 0
    skipped_protected: int = 0
    skipped_stale: int = 0
    skipped_invalid: int = 0
    rows_needing_retranslate: List[int] = field(default_factory=list)
    dismissed_item_ids: Set[str] = field(default_factory=set)
    dismissal_keys: Set[str] = field(default_factory=set)
    resolved_error_keys: Set[str] = field(default_factory=set)
    row_key_map: Dict[str, str] = field(default_factory=dict)
    advisories: Dict[str, dict] = field(default_factory=dict)
    details: List[str] = field(default_factory=list)
    audio_reviewed_segments: Set[str] = field(default_factory=set)
    reviewed_verifiers: Dict[str, str] = field(default_factory=dict)
    already_handled: int = 0
    changed_export_rows: List[int] = field(default_factory=list)

    @property
    def changed_count(self) -> int:
        return self.skipped_stale - self.already_handled

    @property
    def total_applied(self) -> int:
        return (
            self.applied_keep
            + self.applied_replace
            + self.applied_delete
            + self.applied_ignored
            + self.applied_insert_gap
        )

    def format_brief(self) -> str:
        parts = []
        if self.applied_replace:
            parts.append(f"替换 {self.applied_replace} 行")
        if self.applied_delete:
            parts.append(f"删除 {self.applied_delete} 行")
        if self.applied_ignored:
            parts.append(f"标免译 {self.applied_ignored} 行")
        if self.applied_insert_gap:
            parts.append(f"补漏 {self.applied_insert_gap} 行")
        if self.applied_keep:
            parts.append(f"确认保留 {self.applied_keep} 行")
        applied_str = "、".join(parts) if parts else "未自动改动"
        tail = []
        human = sum(adv.get("action") == "needs_human" for adv in self.advisories.values())
        if human:
            tail.append(f"明确需人工核查 {human} 项")
        if self.deferred_for_human > human:
            tail.append(f"待确认建议 {self.deferred_for_human - human} 项")
        if self.skipped_protected:
            tail.append(f"保护跳过 {self.skipped_protected} 项")
        if self.already_handled:
            tail.append(f"原提示已处理 {self.already_handled} 项")
        if self.changed_count:
            rows = "、".join(str(n) for n in self.changed_export_rows[:5])
            suffix = "等" if len(self.changed_export_rows) > 5 else ""
            example = f"（导出时第 {rows} 行{suffix}）" if rows else ""
            tail.append(f"核查依据已变，跳过 {self.changed_count} 项{example}")
        if self.skipped_invalid:
            tail.append(f"无效裁决 {self.skipped_invalid} 项")
        return f"高置信自动处理：{applied_str}" + (f"；{'，'.join(tail)}" if tail else "")
