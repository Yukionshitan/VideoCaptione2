"""Agent-assisted subtitle adjudication interface (FineSub-inspired CLI & chat workflow).

Provides a single structured file contract (`agent_review_pack` -> `decisions.json`) that
supports both:
1. Automated local CLI agent backends (`codex exec`, `agy -p`, `claude -p`, or custom command),
2. Interactive chat-based agents (e.g., Antigravity desktop directly listening to `clips/*.wav`).

Safety invariants:
- Never modifies Layer 1 `raw_evidence` or immutable `original_asr_text`.
- Protects `review_status == "frozen"` and finalized `user_edited` / `user_requested` rows
  (while explicitly allowing rows the user flagged as uncertain via "人工试听存疑").
- Validates `segment_id` + `row_content_hash` before writing back to prevent stale overwrites.
- High-confidence decisions auto-apply; medium/low or `needs_human` decisions stay in the
  review queue as read-only advisories with 1-click adoption; full pre-apply snapshot enables
  instant 1-click undo.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from uuid import uuid4

from app.config import CACHE_PATH
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_SOURCE_CHANGED,
    UNCERTAIN_FLAG_MARKER,
    compute_basis_text_hash,
    compute_row_content_hash,
    is_manual_review_flag,
)
from app.core.bk_asr.gap_review import sync_gap_records
from app.core.bk_asr.row_retranscriber import MultiPassRowResult, _extract_row_clip
from app.core.subtitle_processor.review_assistant import (
    CATEGORY_RECOGNITION,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    ReviewQueueItem,
    effective_char_count,
)
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.translation_state import atomic_write_json, compute_media_fingerprint
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("agent_reviewer")

AGENT_PACK_SCHEMA_VERSION = 2
AGENT_CLI_RESULT_RECEIPT = ".agent_cli_result.json"
AGENT_AUDIO_PADDING_MS = 1000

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


def _candidate_cli_paths(exe_name: str) -> List[Path]:
    """Well-known install locations checked when a CLI is not yet on the current process PATH."""
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    roaming_app = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
    if exe_name == "agy":
        return [
            local_app / "agy" / "bin" / "agy.exe",
            local_app / "agy" / "bin" / "agy.cmd",
            home / ".local" / "bin" / "agy.exe",
            home / ".local" / "bin" / "agy",
        ]
    if exe_name == "codex":
        found: List[Path] = []
        codex_bin_root = local_app / "OpenAI" / "Codex" / "bin"
        try:
            if codex_bin_root.is_dir():
                bins = sorted(
                    codex_bin_root.glob("*/codex.exe"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0,
                    reverse=True,
                )
                found.extend(bins)
        except OSError:
            pass
        found.extend([
            roaming_app / "npm" / "codex.cmd",
            home / ".local" / "bin" / "codex.exe",
            home / ".local" / "bin" / "codex",
        ])
        return found
    if exe_name == "claude":
        return [
            home / ".local" / "bin" / "claude.exe",
            home / ".local" / "bin" / "claude",
            roaming_app / "npm" / "claude.cmd",
        ]
    return []


def _run_cli_process(argv: Sequence[str], **kwargs):
    if os.name != "nt" or not argv[0].lower().endswith((".cmd", ".bat")):
        return run_process(argv, **kwargs)

    # CMD consumes its own outer quotes. Pass values via one round of environment
    # expansion so a literal percent or shell punctuation in a path stays data.
    env = dict(os.environ)
    arg_refs = []
    for idx, arg in enumerate(argv):
        if any(char in arg for char in ('"', '\r', '\n')):
            raise ValueError("Windows 批处理命令的单个参数不能包含引号或换行，请改用可执行文件。")
        name = f"VIDEOCAPTIONER_CLI_ARG_{idx}"
        env[name] = arg
        arg_refs.append(f'"%{name}%"')
    command = " ".join(arg_refs)
    interpreter = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
    return run_process(f'cmd.exe /d /s /v:off /c "{command}"', executable=interpreter, env=env, **kwargs)


def resolve_agent_cli_executable(exe_name: str) -> Optional[str]:
    """Find a working CLI, including a native executable shadowed by a broken wrapper."""
    paths = [shutil.which(exe_name)]
    if os.name == "nt":
        paths.append(shutil.which(f"{exe_name}.exe"))
    for p in _candidate_cli_paths(exe_name):
        try:
            if p.is_file():
                paths.append(str(p))
        except OSError:
            continue
    for executable in dict.fromkeys(p for p in paths if p):
        try:
            result = _run_cli_process(
                [executable, "--version"], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4, creationflags=HIDDEN,
            )
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return executable
    return None


def _split_cli_template(template: str) -> List[str]:
    if os.name != "nt":
        return shlex.split(template)
    # Parse the template before expanding placeholders. A path or prompt is one argument.
    import ctypes
    from ctypes import wintypes

    split = ctypes.windll.shell32.CommandLineToArgvW
    split.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    split.restype = ctypes.POINTER(wintypes.LPWSTR)
    count = ctypes.c_int()
    argv = split(template.strip(), ctypes.byref(count))
    if not argv:
        raise ValueError("无法解析自定义命令")
    try:
        return list(argv[:count.value])
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = [wintypes.HLOCAL]
        free.restype = wintypes.HLOCAL
        free(ctypes.cast(argv, ctypes.c_void_p))


def detect_available_agent_clis() -> Dict[str, Optional[str]]:
    """Detect installed local coding/multimodal agent CLIs on PATH and standard install dirs."""
    return {
        AGENT_BACKEND_CODEX: resolve_agent_cli_executable("codex"),
        AGENT_BACKEND_ANTIGRAVITY: resolve_agent_cli_executable("agy"),
        AGENT_BACKEND_CLAUDE: resolve_agent_cli_executable("claude"),
    }


def probe_agent_cli(backend: str, *, custom_template: str = "") -> Tuple[bool, str]:
    """Quick non-mutating health check (`--version`) for a configured Agent CLI backend."""
    exe_map = {
        AGENT_BACKEND_CODEX: "codex",
        AGENT_BACKEND_ANTIGRAVITY: "agy",
        AGENT_BACKEND_CLAUDE: "claude",
    }
    if backend == AGENT_BACKEND_CUSTOM:
        tmpl = (custom_template or "").strip()
        if not tmpl:
            return False, "请先填写自定义命令模板"
        tokens = _split_cli_template(tmpl)
        if not tokens:
            return False, "自定义命令模板为空"
        found = shutil.which(tokens[0]) or (tokens[0] if Path(tokens[0]).is_file() else None)
        return (True, f"命令已找到：{found}") if found else (False, f"未找到命令：{tokens[0]}")
    exe_name = exe_map.get(backend)
    if not exe_name:
        return False, f"未知后端：{backend}"
    resolved = resolve_agent_cli_executable(exe_name)
    if not resolved:
        return False, f"未检测到 `{exe_name}`，请先安装对应 CLI"
    try:
        proc = _run_cli_process(
            [resolved, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=HIDDEN,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        first_line = out[0].strip() if out else ""
        if proc.returncode == 0:
            return True, f"可用：{first_line or resolved}"
        return False, f"执行失败（退出码 {proc.returncode}）：{first_line}"
    except Exception as exc:
        return False, f"检测失败：{exc}"


def row_content_hash_from_dict(seg: dict, *, legacy: bool = False) -> str:
    return compute_row_content_hash(
        text=str(seg.get("original_subtitle") or ""),
        corrected_text=str(seg.get("corrected_text") or ""),
        translated_text=str(seg.get("translated_subtitle") or ""),
        review_status=str(seg.get("review_status") or ("" if legacy else "pending")),
        translation_language=str(seg.get("translation_language") or ""),
    )


def _gap_content_hash(record: dict) -> str:
    fields = ("start_ms", "end_ms", "suggested_text", "whisper_text", "qwen_text", "audio_hash", "audio_track", "tier")
    evidence = [record.get(key, "") for key in fields]
    return hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode("utf-8")).hexdigest()


def agent_gap_matches(item: dict, record: dict) -> bool:
    return bool(record and record.get("resolution", "pending") == "pending"
                and not record.get("linked_segment_id")
                and (record.get("start_ms"), record.get("end_ms")) == (item["start_ms"], item["end_ms"])
                and _gap_content_hash(record) == item.get("gap_content_hash"))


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


def is_row_protected_from_agent(
    seg: Optional[dict],
    *,
    explicitly_selected: bool = False,
) -> bool:
    """Return True if a row must NOT be automatically overwritten by an Agent.

    - `review_status == "frozen"` is always protected.
    - `edit_origin in ("user_edited", "user_requested")` is protected unless the user
      explicitly flagged the row as uncertain (`人工试听存疑`).
    """
    if not seg:
        return False
    status = str(seg.get("review_status") or "").strip()
    if status == "frozen":
        return True
    origin = str(seg.get("edit_origin") or "").strip()
    if origin in ("user_edited", "user_requested"):
        lines = str(seg.get("translation_note") or "").splitlines()
        return not any(is_manual_review_flag(line) for line in lines)
    return False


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
        }


@dataclass
class AgentReviewPackInfo:
    pack_dir: Path
    manifest_path: Path
    prompt_path: Path
    decisions_path: Path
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

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "action": self.action,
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
        if self.deferred_for_human:
            tail.append(f"留待人工复核 {self.deferred_for_human} 项")
        if self.skipped_protected:
            tail.append(f"保护跳过 {self.skipped_protected} 项")
        if self.skipped_stale:
            tail.append(f"内容已变跳过 {self.skipped_stale} 项")
        if self.skipped_invalid:
            tail.append(f"无效裁决 {self.skipped_invalid} 项")
        return f"高置信自动处理：{applied_str}" + (f"；{'，'.join(tail)}" if tail else "")


def _context_window(
    model_data: dict,
    keys: Sequence[str],
    *,
    row_index: int,
    start_ms: int,
    window: int = 3,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    if not keys:
        return [], []
    if 0 <= row_index < len(keys):
        before_idxs = list(range(max(0, row_index - window), row_index))
        after_idxs = list(range(row_index + 1, min(len(keys), row_index + 1 + window)))
    else:
        before_idxs = []
        after_idxs = []
        for idx, k in enumerate(keys):
            seg = model_data[k]
            if int(seg.get("start_time", 0)) <= start_ms:
                before_idxs.append(idx)
            elif len(after_idxs) < window:
                after_idxs.append(idx)
        before_idxs = before_idxs[-window:]
        after_idxs = after_idxs[:window]

    def _pack(indices: Sequence[int]) -> List[Dict[str, str]]:
        out = []
        for idx in indices:
            seg = model_data[keys[idx]]
            out.append(
                {
                    "row_key": keys[idx],
                    "original": str(seg.get("original_subtitle") or "").strip(),
                    "translation": str(seg.get("translated_subtitle") or "").strip(),
                }
            )
        return out

    return _pack(before_idxs), _pack(after_idxs)


def select_agent_review_items(
    model_data: dict,
    all_items: Sequence[ReviewQueueItem],
    *,
    selected_rows: Sequence[int] = (),
    multipass_cache: Optional[Dict[Tuple[int, int, str], MultiPassRowResult]] = None,
    project_generation: int = 0,
    max_items: Optional[int] = None,
) -> Tuple[List[AgentPackItem], int]:
    """Select items for Agent adjudication.

    Default policy (approved):
    - If `len(selected_rows) >= 2`: adjudicate the explicitly multi-selected subtitle rows.
    - Otherwise: adjudicate ALL unhandled high & medium priority review items (including gaps,
      translation flags/corrections, Shadow ASR anomalies, heuristics, and user-flagged uncertain rows).
    - Deduplicates multiple queue alerts targeting the same row into one pack item.
    - Protects `frozen` and finalized `user_edited` rows.
    """
    keys = list(model_data.keys())
    explicit_rows = sorted(set(int(r) for r in selected_rows if 0 <= int(r) < len(keys)))
    explicit_mode = len(explicit_rows) >= 2
    protected_rows = set()

    raw_queue_items: List[Tuple[ReviewQueueItem, bool]] = []
    if explicit_mode:
        by_row: Dict[int, List[ReviewQueueItem]] = {}
        for it in all_items:
            if not it.is_dismissed and it.row_index >= 0:
                by_row.setdefault(it.row_index, []).append(it)
        for r in explicit_rows:
            seg = model_data[keys[r]]
            if is_row_protected_from_agent(seg, explicitly_selected=True):
                protected_rows.add(r)
                continue
            existing = by_row.get(r)
            if existing:
                raw_queue_items.extend((item, True) for item in existing)
            else:
                orig = str(seg.get("original_subtitle") or "").strip()
                trans = str(seg.get("translated_subtitle") or "").strip()
                start_ms = int(seg.get("start_time", 0))
                end_ms = int(seg.get("end_time", start_ms))
                dur_s = max(0, end_ms - start_ms) / 1000.0
                sid = str(seg.get("segment_id") or "")
                raw_queue_items.append(
                    (
                        ReviewQueueItem(
                            item_id=f"manual-row:{sid or keys[r]}",
                            source="manual",
                            category=CATEGORY_RECOGNITION,
                            priority=PRIORITY_MEDIUM,
                            title=f"第 {r + 1} 行 · 手动选中 ({dur_s:.1f}s / {effective_char_count(orig)}字)",
                            plain_reason="用户手动多选并提交给 Agent 核查。",
                            start_ms=start_ms,
                            end_ms=end_ms,
                            row_index=r,
                            segment_id=sid,
                            official_text=orig,
                            translated_text=trans,
                        ),
                        True,
                    )
                )
    else:
        for it in all_items:
            if it.is_dismissed or it.priority not in (PRIORITY_HIGH, PRIORITY_MEDIUM):
                continue
            if 0 <= it.row_index < len(keys):
                seg = model_data[keys[it.row_index]]
                if is_row_protected_from_agent(seg, explicitly_selected=False):
                    protected_rows.add(it.row_index)
                    continue
            raw_queue_items.append((it, False))

    # Deduplicate non-gap items targeting the same subtitle row
    pack_items: List[AgentPackItem] = []
    seen_row_map: Dict[int, AgentPackItem] = {}
    seen_ids: Set[str] = set()

    def _add_candidate(target_list: List[Dict[str, str]], label: str, text: str, extra: str = "") -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        for existing in target_list:
            if existing.get("text") == cleaned:
                if label and label not in existing.get("label", ""):
                    existing["label"] = f"{existing['label']} / {label}".strip(" /")
                return
        entry = {"label": label or "候选", "text": cleaned}
        if extra:
            entry["note"] = extra
        target_list.append(entry)

    for q_item, is_explicit in raw_queue_items:
        if q_item.item_id in seen_ids:
            continue
        is_row_bound = q_item.source != "gap" and 0 <= q_item.row_index < len(keys)
        if is_row_bound and q_item.row_index in seen_row_map:
            existing_pack = seen_row_map[q_item.row_index]
            seen_ids.add(q_item.item_id)
            existing_pack.alert_ids.append(q_item.item_id)
            existing_pack.alert_keys[q_item.item_id] = q_item.dismissal_key or q_item.item_id
            existing_pack.alert_spans[q_item.item_id] = (q_item.start_ms, q_item.end_ms)
            if q_item.plain_reason and q_item.plain_reason not in existing_pack.plain_reason:
                existing_pack.plain_reason = f"{existing_pack.plain_reason}；{q_item.plain_reason}"
            _add_candidate(existing_pack.candidates, q_item.candidate_a_label, q_item.candidate_a_text)
            _add_candidate(existing_pack.candidates, q_item.candidate_b_label, q_item.candidate_b_text)
            continue

        if max_items is not None and len(pack_items) >= max_items:
            continue

        seg = model_data[keys[q_item.row_index]] if is_row_bound else None
        row_key = keys[q_item.row_index] if is_row_bound else ""
        orig = str(seg.get("original_subtitle") or "").strip() if seg else q_item.official_text
        trans = str(seg.get("translated_subtitle") or "").strip() if seg else q_item.translated_text
        corr = str(seg.get("corrected_text") or "").strip() if seg else ""
        note = str(seg.get("translation_note") or "").strip() if seg else ""
        sid = str(seg.get("segment_id") or "") if seg else ""
        rhash = row_content_hash_from_dict(seg) if seg else ""

        candidates: List[Dict[str, str]] = []
        if corr and corr != orig:
            _add_candidate(candidates, "翻译校正建议", corr)
        _add_candidate(candidates, q_item.candidate_a_label, q_item.candidate_a_text)
        _add_candidate(candidates, q_item.candidate_b_label, q_item.candidate_b_text)

        if is_row_bound and multipass_cache:
            mp = multipass_cache.get((project_generation, q_item.row_index, orig))
            if mp is not None:
                for cand in mp.candidates:
                    extra = cand.chinese_gloss + (f" ({cand.fit_note})" if cand.fit_note else "")
                    _add_candidate(candidates, cand.source_label, cand.text, extra=extra)

        before_ctx, after_ctx = _context_window(
            model_data, keys, row_index=q_item.row_index if is_row_bound else -1, start_ms=q_item.start_ms, window=3
        )

        p_item = AgentPackItem(
            item_id=q_item.item_id,
            source=q_item.source,
            category=q_item.category,
            priority=q_item.priority,
            title=q_item.title,
            plain_reason=q_item.plain_reason,
            start_ms=int(q_item.start_ms),
            end_ms=int(q_item.end_ms),
            row_index=q_item.row_index if is_row_bound else -1,
            row_key=row_key,
            segment_id=sid,
            gap_id=q_item.gap_id,
            row_content_hash=rhash,
            row_start_ms=seg["start_time"] if seg else None,
            row_end_ms=seg["end_time"] if seg else None,
            gap_content_hash=(
                _gap_content_hash(q_item.raw_ref.to_record())
                if q_item.source == "gap" and hasattr(q_item.raw_ref, "to_record") else ""
            ),
            alert_ids=[q_item.item_id],
            alert_keys={q_item.item_id: q_item.dismissal_key or q_item.item_id},
            alert_spans={q_item.item_id: (q_item.start_ms, q_item.end_ms)},
            current_original=orig,
            current_translation=trans,
            corrected_text=corr,
            translation_note=note,
            candidates=candidates,
            before_context=before_ctx,
            after_context=after_ctx,
            explicitly_selected=is_explicit,
        )
        pack_items.append(p_item)
        seen_ids.add(q_item.item_id)
        if is_row_bound:
            seen_row_map[q_item.row_index] = p_item

    return pack_items, len(protected_rows)


def _safe_clip_filename(index: int, item_id: str) -> str:
    stem = _SAFE_FILENAME_RE.sub("_", item_id).strip("_")[:48] or f"item_{index:03d}"
    return f"{index:03d}_{stem}.wav"


def default_agent_pack_dir(subtitle_path: Optional[str]) -> Path:
    if subtitle_path:
        sub = Path(subtitle_path)
        return sub.parent / f"{sub.stem}_agent_review"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(CACHE_PATH) / "agent_review_packs" / f"review_{ts}"


def _build_prompt_markdown(
    pack_dir: Path,
    decisions_path: Path,
    *,
    target_language: str,
    batch_id: str,
    item_count: int,
    audio_clip_count: int,
) -> str:
    audio_rule = (
        f"本包包含 **{audio_clip_count} 段原声音频切片**（位于 `clips/`，每段含前后约 1 秒语境）。"
        "如果你具备音频多模态能力（如 Antigravity），**请务必逐条试听 `audio_clip` 对应的原声**，以原声实际说话内容和前后剧情为准做出裁决。"
        if audio_clip_count > 0
        else "本包未附带音频切片，请严格依据 `manifest.json` 中的前后中文语境、多路 ASR 候选、时长与幻觉特征做出保守裁决；无法确定的条目请标为 `needs_human` 或低把握。"
    )
    return f"""# VideoCaptioner 字幕 Agent 裁判任务说明

你正在协助一位**不懂外语（例如不懂日语）**的用户核查字幕。本目录包含待裁判的 **{item_count}** 条疑难/异常字幕项。

## 1. 请先阅读的文件
- `manifest.json`：包含作品背景提示词（`custom_prompt`）、目标语言（`{target_language}`）及每条待核查项的上下文、双模型候选和音频路径。
- {audio_rule}
- `audio_start_ms` 和 `audio_end_ms` 标出需要裁决的完整时段，音频文件额外含首尾语境。`alert_spans` 保留各条原始告警的时间段。

## 2. 可选裁决动作（`action`）
每条必须对应 `manifest.json` 中的精确 `item_id`，`action` 只能取以下 6 个值之一：
1. `keep`：当前原文与译文基本准确或差异可忽略，保持现状并标记已复核。
2. `replace`：替换当前行原文或译文，至少填写 `new_original` 或 `new_translation` 之一。提供译文时使用目标语言「{target_language}」。
3. `delete`：确认该行属于片尾套话、静音/BGM 幻觉、无意义复读或完全无人声，直接删除此行。
4. `mark_ignored`：纯拟声词/叹词/背景杂声，应标为免译（成品字幕中自动隐去）。
5. `insert_gap`：仅适用于 `source == "gap"` 的漏句候选；确认该空档有真实重要对白，必须提供 `new_original`（强烈建议同时提供 `new_translation`）。若空档实为幻觉或噪音，对 gap 项返回 `keep`（忽略该漏句）即可。
6. `needs_human`：即使结合原声和上下文仍无法把握，留给用户手动确认。

## 3. 置信度分级规则（重要！）
VideoCaptioner 将根据你标注的 `confidence` 决定是否自动落表：
- **`high`（高把握）**：**系统会自动写入正式字幕表**（用户支持一键撤销）。只有在证据充分（例如听清原声、明显幻觉/套话、或前后语境+多模型候选高度吻合）时才标 `high`。
- **`medium` / `low`（中/低把握）**：**绝不自动改写正式字幕**，系统会把你的建议展示在右侧核查栏，由用户一键采纳或忽略。拿不准时宁可标 `medium` / `low` 或 `needs_human`，**严禁脑补或编造不存在的台词**。

## 4. 输出文件要求
仅当你确实听过本批次原声时，才把 `audio_listened` 设为 true。请将最终结果写成合法 UTF-8 JSON 保存到：
`{decisions_path.name}`（完整路径：`{decisions_path}`）

JSON 格式必须严格遵循：
```json
{{
  "schema_version": {AGENT_PACK_SCHEMA_VERSION},
  "batch_id": "{batch_id}",
  "agent_name": "antigravity 或 codex 或 claude",
  "audio_listened": false,
  "decisions": [
    {{
      "item_id": "原样抄录 manifest.json 中的 item_id",
      "action": "keep | replace | delete | mark_ignored | insert_gap | needs_human",
      "new_original": "需要替换原文或补漏时填写，否则空字符串",
      "new_translation": "需要提供{target_language}译文时填写，否则空字符串",
      "confidence": "high | medium | low",
      "reason": "用 1 句直白中文说明判断依据，方便不懂外语的用户一眼看懂"
    }}
  ]
}}
```
"""


def export_agent_review_pack(
    model_data: dict,
    all_items: Sequence[ReviewQueueItem],
    *,
    subtitle_path: Optional[str] = None,
    media_path: Optional[str] = None,
    pack_dir: Optional[Path] = None,
    selected_rows: Sequence[int] = (),
    multipass_cache: Optional[Dict[Tuple[int, int, str], MultiPassRowResult]] = None,
    project_generation: int = 0,
    session_id: str = "",
    custom_prompt: str = "",
    target_language: str = "简体中文",
    slice_audio: bool = True,
    boost_audio: bool = False,
    cli_run: bool = False,
    max_items: Optional[int] = None,
    progress: Optional[Callable[[int, str], None]] = None,
) -> AgentReviewPackInfo:
    """Export a self-contained Agent review pack (`manifest.json`, `PROMPT.md`, `clips/*.wav`)."""
    check_cancelled()
    items, skipped_protected = select_agent_review_items(
        model_data,
        all_items,
        selected_rows=selected_rows,
        multipass_cache=multipass_cache,
        project_generation=project_generation,
        max_items=max_items,
    )
    batch_id = uuid4().hex
    project_id = agent_project_id(subtitle_path, media_path, session_id)
    pack_root = Path(pack_dir) if pack_dir is not None else default_agent_pack_dir(subtitle_path)
    target_dir = pack_root.resolve() / f"batch-{datetime.now():%Y%m%d-%H%M%S-%f}-{batch_id}"
    clips_dir = target_dir / "clips"
    clips_dir.mkdir(parents=True)
    decisions_path = target_dir / "decisions.json"

    has_media = bool(slice_audio and media_path and Path(media_path).is_file())
    clip_count = 0
    total = len(items)
    for idx, item in enumerate(items, 1):
        check_cancelled()
        if progress:
            pct = 5 + int(55 * idx / max(1, total))
            progress(pct, f"正在打包第 {idx}/{total} 项核查素材…")
        audio_start, audio_end = item.audio_span
        if has_media and audio_end > audio_start:
            clip_name = _safe_clip_filename(idx, item.item_id)
            wav_path = clips_dir / clip_name
            try:
                metrics = _extract_row_clip(
                    str(media_path),
                    audio_start,
                    audio_end,
                    wav_path,
                    pad_ms=AGENT_AUDIO_PADDING_MS,
                    boost_audio=boost_audio,
                )
                if wav_path.is_file():
                    clip_duration = (metrics or {}).get("clip_duration_ms")
                    clip_start = max(0, audio_start - AGENT_AUDIO_PADDING_MS)
                    if clip_duration is not None and clip_start + clip_duration + 1 < audio_end:
                        raise ValueError("原声切片在核查时段结束前已到达媒体末尾。")
                    item.audio_clip = f"clips/{clip_name}"
                    item.audio_metrics = metrics or {}
                    clip_count += 1
            except Exception as exc:
                item.audio_error = str(exc)[:160]
                wav_path.unlink(missing_ok=True)
                logger.warning("切分 Agent 音频片段失败 (%s): %s", item.item_id, exc)

    manifest_path = target_dir / "manifest.json"
    manifest_payload = {
        "schema_version": AGENT_PACK_SCHEMA_VERSION,
        "batch_id": batch_id,
        "cli_run": cli_run,
        "project_id": project_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "subtitle_path": str(subtitle_path or ""),
        "media_path": str(media_path or ""),
        "project_generation": int(project_generation),
        "target_language": str(target_language or "简体中文"),
        "custom_prompt": str(custom_prompt or "")[:2000],
        "item_count": len(items),
        "skipped_protected_count": skipped_protected,
        "audio_clips_included": clip_count,
        "items": [it.to_manifest_dict() for it in items],
    }

    prompt_path = target_dir / "PROMPT.md"
    prompt_text = _build_prompt_markdown(
        target_dir,
        decisions_path,
        target_language=target_language,
        batch_id=batch_id,
        item_count=len(items),
        audio_clip_count=clip_count,
    )
    prompt_path.write_text(prompt_text, encoding="utf-8")

    schema_path = target_dir / "decisions.schema.json"
    schema_path.write_text(
        json.dumps(AGENT_DECISIONS_JSON_SCHEMA, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    check_cancelled()
    atomic_write_json(manifest_path, manifest_payload, keep_backup=False)

    audio_hint = "并逐条试听 clips/*.wav 原声片段，" if clip_count > 0 else ""
    clipboard_prompt = (
        f'请审核字幕核查包 "{target_dir}"：先阅读 PROMPT.md 和 manifest.json，'
        f'{audio_hint}按规则将最终裁决 JSON 写入 "{decisions_path}"。'
    )
    return AgentReviewPackInfo(
        pack_dir=target_dir,
        manifest_path=manifest_path,
        prompt_path=prompt_path,
        decisions_path=decisions_path,
        item_count=len(items),
        audio_clip_count=clip_count,
        clipboard_prompt=clipboard_prompt,
        batch_id=batch_id,
        project_id=project_id,
        target_language=manifest_payload["target_language"],
        items=items,
        skipped_protected_count=skipped_protected,
    )


def _resolve_cli_argv(exe_name: str, args: Sequence[str]) -> List[str]:
    resolved = resolve_agent_cli_executable(exe_name)
    if not resolved:
        raise FileNotFoundError(
            f"未在系统 PATH 或默认目录中找到 `{exe_name}` 命令，请先安装配置对应 CLI，或改用「导出核查包」交给当前对话里的 Antigravity 裁判。"
        )
    return [resolved, *args]


def _ensure_decisions_schema(pack_dir: Path) -> Path:
    schema_path = pack_dir / "decisions.schema.json"
    if not schema_path.is_file():
        pack_dir.mkdir(parents=True, exist_ok=True)
        schema_path.write_text(
            json.dumps(AGENT_DECISIONS_JSON_SCHEMA, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return schema_path


def build_agent_cli_command(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
) -> Tuple[List[str], Optional[Path]]:
    """Build subprocess argv (and optional last-message output path) for a CLI agent backend."""
    pack_dir = Path(pack_info.pack_dir).resolve()
    decisions_path = Path(pack_info.decisions_path)
    last_msg_path = pack_dir / f".agent_last_message-{uuid4().hex}.txt"
    schema_path = _ensure_decisions_schema(pack_dir)

    audio_hint = (
        "请务必逐条用读文件工具试听 clips/*.wav 原声片段，"
        if getattr(pack_info, "audio_clip_count", 0) > 0
        else ""
    )
    concise_prompt = (
        f"请阅读目录 {pack_dir} 中的 PROMPT.md 和 manifest.json，{audio_hint}"
        f"完成全部 {pack_info.item_count} 条字幕核查裁判，原样回传 manifest.json 的 batch_id，"
        f"将严格符合 schema 的 JSON 写入 {decisions_path.name}（同时在最终回复中返回该 JSON）。"
    )

    if backend == AGENT_BACKEND_CODEX:
        # Deliver the prompt via stdin (`-`) so Windows `.cmd` wrappers never split or mangle spaces/CJK.
        (pack_dir / ".agent_codex_prompt.txt").write_text(concise_prompt, encoding="utf-8")
        argv = _resolve_cli_argv(
            "codex",
            [
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox",
                "workspace-write",
                "-C",
                str(pack_dir),
                "--output-schema",
                str(schema_path),
                "-o",
                str(last_msg_path),
                "-",
            ],
        )
        return argv, last_msg_path

    if backend == AGENT_BACKEND_ANTIGRAVITY:
        argv = _resolve_cli_argv(
            "agy",
            [
                "-p",
                concise_prompt,
                "--add-dir",
                str(pack_dir),
                "--mode",
                "accept-edits",
                "--output-format",
                "json",
                "--json-schema",
                str(schema_path),
                "--print-timeout",
                f"{max(60, int(timeout))}s",
            ],
        )
        return argv, None

    if backend == AGENT_BACKEND_CLAUDE:
        argv = _resolve_cli_argv(
            "claude",
            [
                "-p",
                concise_prompt,
                "--add-dir",
                str(pack_dir),
            ],
        )
        return argv, None

    if backend == AGENT_BACKEND_CUSTOM:
        tmpl = (custom_template or "").strip()
        if not tmpl:
            raise ValueError("请先在「配置 Agent 后端」中填写自定义命令模板。")
        values = dict(
            pack_dir=str(pack_dir),
            manifest=str(pack_info.manifest_path),
            prompt_file=str(pack_info.prompt_path),
            decisions=str(decisions_path),
            schema=str(schema_path),
            prompt=concise_prompt,
        )
        argv = [token.format(**values) for token in _split_cli_template(tmpl)]
        if not argv:
            raise ValueError("自定义 Agent 命令解析为空。")
        if os.name == "nt":
            resolved = shutil.which(argv[0])
            if resolved and resolved.lower().endswith((".cmd", ".bat")):
                argv[0] = resolved
        return argv, None

    raise ValueError(f"不支持的 Agent 后端：{backend}")


def _unwrap_decisions_object(obj: Any) -> Optional[dict]:
    """Unwrap either a direct decisions payload or an `agy --output-format json` envelope."""
    if isinstance(obj, list):
        return {"decisions": obj}
    if not isinstance(obj, dict):
        return None
    if str(obj.get("status") or "").upper() in ("ERROR", "FAILED", "CANCELLED"):
        raise ValueError(f"Agent CLI 返回错误：{obj.get('error') or obj['status']}")
    if isinstance(obj.get("decisions"), list):
        return obj
    structured = obj.get("structured_output")
    if isinstance(structured, dict) and isinstance(structured.get("decisions"), list):
        return structured
    resp_text = obj.get("response")
    if isinstance(resp_text, str) and resp_text.strip():
        return _extract_decisions_from_text(resp_text)
    return None


def _extract_decisions_from_text(raw_text: str) -> Optional[dict]:
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip().lstrip("\ufeff")
    try:
        return _unwrap_decisions_object(json.loads(text))
    except json.JSONDecodeError:
        pass
    for block in reversed(re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)):
        try:
            payload = _unwrap_decisions_object(json.loads(block))
        except json.JSONDecodeError:
            continue
        if payload is not None:
            return payload
    decoder = json.JSONDecoder()
    # CLI progress may precede the final JSON object. Prefer the last complete reply.
    for match in reversed(list(re.finditer(r"(?m)^\{", text))):
        try:
            obj, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if text[end:].strip():
            continue
        payload = _unwrap_decisions_object(obj)
        if payload is not None:
            return payload
    return None


def parse_agent_decisions_dict(payload: Any, *, raw_source: str = "") -> AgentDecisionBundle:
    if not isinstance(payload, dict) or not isinstance(payload.get("decisions"), list):
        raise ValueError("裁决文件缺少有效的 decisions 列表。")
    if (payload.get("schema_version") != AGENT_PACK_SCHEMA_VERSION
            or not isinstance(payload.get("batch_id"), str) or not payload["batch_id"].strip()):
        raise ValueError("裁决缺少当前协议的批次号。请重新导出核查包并按 PROMPT.md 生成裁决。")
    decisions: List[AgentDecision] = []
    seen_ids: Set[str] = set()
    for entry in payload.get("decisions") or ():
        if not isinstance(entry, dict):
            raise ValueError("裁决列表中的每一项都必须是 JSON 对象。")
        if any(not isinstance(entry.get(key, ""), str)
               for key in ("item_id", "action", "confidence", "new_original", "new_translation", "reason")):
            raise ValueError("裁决的标识、动作、置信度和文本必须为字符串。")
        item_id = str(entry.get("item_id") or "").strip()
        if not item_id or item_id in seen_ids:
            raise ValueError("裁决包含空白或重复的 item_id，请检查后重新导入。")
        action = str(entry.get("action") or "needs_human").strip().lower()
        if action not in VALID_ACTIONS:
            action = "needs_human"
        confidence = str(entry.get("confidence") or "medium").strip().lower()
        if confidence not in VALID_CONFIDENCES:
            confidence = "medium"
        decisions.append(
            AgentDecision(
                item_id=item_id,
                action=action,
                confidence=confidence,
                new_original=str(entry.get("new_original") or "").strip(),
                new_translation=str(entry.get("new_translation") or "").strip(),
                reason=str(entry.get("reason") or "").strip(),
            )
        )
        seen_ids.add(item_id)
    return AgentDecisionBundle(
        decisions=decisions,
        agent_name=str(payload.get("agent_name") or "").strip(),
        audio_listened=payload.get("audio_listened") is True,
        batch_id=payload["batch_id"].strip(),
        raw_source=raw_source,
    )


def _canonical_decisions_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_agent_decisions(path: Path | str, *, require_cli_result: bool = False) -> AgentDecisionBundle:
    p = Path(path)
    receipt = p.parent / AGENT_CLI_RESULT_RECEIPT
    if require_cli_result and not receipt.is_file():
        raise ValueError("此自动裁判批次尚未成功完成，请重新运行 Agent。")
    if not p.is_file():
        raise FileNotFoundError(f"找不到裁决文件：{p}")
    parsed = _unwrap_decisions_object(json.loads(p.read_text(encoding="utf-8-sig")))
    if parsed is None:
        raise ValueError(f"无法解析裁决文件为合法 JSON：{p.name}")
    if require_cli_result and json.loads(receipt.read_text(encoding="utf-8")) != {
        "batch_id": parsed.get("batch_id"), "decisions_sha256": _canonical_decisions_hash(parsed)
    }:
        raise ValueError("此裁决与 CLI 成功完成时的结果不同，请重新运行 Agent。")
    return parse_agent_decisions_dict(parsed, raw_source=str(p))


def _publish_agent_cli_result(pack: AgentReviewPackInfo, bundle: AgentDecisionBundle) -> None:
    if bundle.batch_id != pack.batch_id:
        raise ValueError("裁决的批次号与本轮核查包不一致。")
    payload = {
        "schema_version": AGENT_PACK_SCHEMA_VERSION,
        "batch_id": bundle.batch_id,
        "agent_name": bundle.agent_name,
        "audio_listened": bundle.audio_listened,
        "decisions": [decision.to_dict() for decision in bundle.decisions],
    }
    atomic_write_json(pack.decisions_path, payload, keep_backup=False)
    check_cancelled()
    atomic_write_json(pack.pack_dir / AGENT_CLI_RESULT_RECEIPT, {
        "batch_id": bundle.batch_id,
        "decisions_sha256": _canonical_decisions_hash(payload),
    }, keep_backup=False)


def validate_agent_manifest_items(items: Any) -> None:
    """Validate the exported fields consumed by both the model and the inspector before applying."""
    if not isinstance(items, list):
        raise ValueError("manifest.json 缺少核查条目列表。")
    seen = set()
    for item in items:
        strings = ("item_id", "source", "title", "category", "segment_id", "gap_id", "row_content_hash",
                   "gap_content_hash", "current_original", "current_translation", "translation_note")
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in strings):
            raise ValueError("manifest.json 的核查条目缺少有效标识或文本字段。")
        iid = item["item_id"]
        aliases = item.get("alert_ids")
        if (not iid or iid in seen or not isinstance(aliases, list) or iid not in aliases
                or not all(isinstance(alias, str) and alias for alias in aliases)):
            raise ValueError("manifest.json 中的条目标识重复或告警标识无效。")
        alert_keys = item.get("alert_keys", {})
        if not isinstance(alert_keys, dict) or any(
            alias not in aliases or not isinstance(key, str) or key.split("@", 1)[0] != alias
            for alias, key in alert_keys.items()
        ):
            raise ValueError("manifest.json 中的告警版本标识无效。")
        seen.add(iid)
        if not all(type(item.get(k)) is int for k in ("row_index", "start_ms", "end_ms")):
            raise ValueError("manifest.json 中的行号和证据时间必须为整数。")
        if item["row_index"] >= 0:
            if (not item["segment_id"] or not item["row_content_hash"] or item["source"] == "gap"
                    or not all(type(item.get(k)) is int for k in ("row_start_ms", "row_end_ms"))):
                raise ValueError("manifest.json 中的字幕行缺少身份、内容指纹或原时间段。")
        elif (item["row_index"] != -1 or item["source"] not in ("gap", "verifier")
              or (item["source"] == "gap" and not (item["gap_id"] and item["gap_content_hash"]))):
            raise ValueError("manifest.json 中的漏句或独立诊断条目无效。")


def run_agent_cli(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
    progress: Optional[Callable[[int, str], None]] = None,
) -> AgentDecisionBundle:
    """Invoke a configured local CLI agent on `pack_info` and capture `decisions.json`."""
    check_cancelled()
    argv, last_msg_path = build_agent_cli_command(
        backend, pack_info, custom_template=custom_template, timeout=timeout
    )
    label = AGENT_BACKEND_LABELS.get(backend, backend)
    if progress:
        progress(65, f"正在调用 {label} 裁判 {pack_info.item_count} 条核查项…")
    logger.info("启动 Agent CLI 裁判: backend=%s pack=%s", backend, pack_info.pack_dir)

    def output_stamp():
        try:
            stat = pack_info.decisions_path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    previous_output = output_stamp()
    codex_prompt_file = Path(pack_info.pack_dir) / ".agent_codex_prompt.txt"
    if backend == AGENT_BACKEND_CODEX and codex_prompt_file.is_file():
        with codex_prompt_file.open("rb") as prompt_fh:
            proc = _run_cli_process(
                argv,
                cwd=str(pack_info.pack_dir),
                stdin=prompt_fh,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=HIDDEN,
            )
    else:
        proc = _run_cli_process(
            argv,
            cwd=str(pack_info.pack_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=HIDDEN,
        )
    check_cancelled()

    if proc.returncode:
        tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        raise RuntimeError(f"{label} 运行失败（退出码 {proc.returncode}）。{tail}")

    def check_batch(bundle: AgentDecisionBundle) -> AgentDecisionBundle:
        if bundle.batch_id != pack_info.batch_id:
            raise ValueError("裁决的批次号与本轮核查包不一致。")
        return bundle

    invalid_output = ""
    current_output = output_stamp()
    if current_output is not None and current_output != previous_output:
        try:
            return check_batch(load_agent_decisions(pack_info.decisions_path))
        except (OSError, ValueError) as exc:
            invalid_output = str(exc)
            logger.warning("本轮裁决文件无效，尝试读取 CLI 最终回复：%s", exc)

    for source in (last_msg_path, "stdout"):
        if source is None:
            continue
        try:
            candidate_text = source.read_text(encoding="utf-8-sig") if isinstance(source, Path) else proc.stdout
            parsed = _extract_decisions_from_text(candidate_text)
            if parsed is None:
                continue
            source_label = str(source)
            bundle = check_batch(parse_agent_decisions_dict(parsed, raw_source=source_label))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            invalid_output = str(exc)
            continue
        atomic_write_json(pack_info.decisions_path, parsed, keep_backup=False)
        return bundle

    if invalid_output:
        raise ValueError(f"{label} 未返回本批次的有效裁决：{invalid_output}")
    stderr_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
    raise RuntimeError(
        f"{label} 未生成有效的 decisions.json（退出码 {proc.returncode}）。"
        + (f"\n输出摘要：{stderr_tail}" if stderr_tail else "")
    )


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
    text_fields = (("original_subtitle", "current_original"), ("translated_subtitle", "current_translation"),
                   ("corrected_text", "corrected_text"), ("translation_note", "translation_note"))
    if any(str(row.get(field) or "").strip() != item.get(exported, "") for field, exported in text_fields):
        return None
    expected_hash = item["row_content_hash"]
    if row_content_hash_from_dict(row) != expected_hash:
        if row.get("review_status") not in (None, "", "pending"):
            return None
        if row_content_hash_from_dict({**row, "review_status": ""}, legacy=True) != expected_hash:
            return None
    if item.get("audio_clip"):
        # Older packs used the diagnostic span plus context, even for a bound row.
        audio_start = item.get("audio_start_ms", item.get("start_ms"))
        audio_end = item.get("audio_end_ms", item.get("end_ms"))
        if (type(audio_start) is not int or type(audio_end) is not int
                or audio_end <= audio_start
                or audio_start - AGENT_AUDIO_PADDING_MS > row["start_time"]
                or audio_end + AGENT_AUDIO_PADDING_MS < row["end_time"]):
            return None
    return key


def _align_reviewed_translation(row: dict) -> None:
    source = row["original_subtitle"]
    row.update(translation_basis="source", basis_text=source, basis_text_hash=compute_basis_text_hash(source),
               basis_status=BASIS_STATUS_ALIGNED, review_status="reviewed")


def agent_alerts_match(item: dict, current_keys: Dict[str, str]) -> bool:
    expected = item.get("alert_keys", {})
    for iid in item.get("alert_ids") or [item["item_id"]]:
        if iid.startswith("tr-fail:"):
            if iid not in expected or expected[iid] != current_keys.get(iid):
                return False
        elif iid in expected and iid in current_keys and expected[iid] != current_keys[iid]:
            return False
    return True


def apply_agent_decisions_to_model_data(
    model_data: dict,
    manifest_items: Sequence[dict | AgentPackItem],
    decision_bundle: AgentDecisionBundle,
    *,
    gap_scan_rows: Sequence[Any] = (),
    gap_records: Sequence[dict] = (),
    dismissed_ids: Sequence[str] = (),
    current_alert_keys: Optional[Dict[str, str]] = None,
    target_language: str = "",
    auto_apply_confidences: Sequence[str] = ("high",),
) -> Tuple[dict, List[Any], List[dict], AgentApplySummary]:
    """Apply only decisions whose original evidence still matches the live model."""
    working_data = deepcopy(model_data)
    remaining_gaps = list(gap_scan_rows or ())
    records_by_gap_id = {r["gap_id"]: dict(r) for r in gap_records if r.get("gap_id")}
    cues_by_id = {}
    for idx, cue in enumerate(remaining_gaps):
        gid = cue.gap_id or f"scan-{idx}-{cue.start_time}-{cue.end_time}"
        cues_by_id[gid] = cue if gid not in cues_by_id else None
    occupied_gaps = {row.get("source_gap_id") for row in working_data.values() if row.get("source_gap_id")}
    summary = AgentApplySummary()
    dismissed = set(dismissed_ids)
    auto_conf_set = set(auto_apply_confidences)

    # Normalize manifest lookup
    manifest_by_id: Dict[str, dict] = {}
    for entry in manifest_items or ():
        if isinstance(entry, AgentPackItem):
            manifest_by_id[entry.item_id] = entry.to_manifest_dict()
        elif isinstance(entry, dict) and entry.get("item_id"):
            manifest_by_id[str(entry["item_id"])] = entry

    key_by_sid = agent_row_keys(working_data)
    deleted_keys: Set[str] = set()
    inserted_rows: List[dict] = []
    retranslate_sids: Set[str] = set()
    dismissal_keys = {
        iid: agent_dismissal_key(entry.get("alert_keys", {}).get(iid) or (current_alert_keys or {}).get(iid) or iid,
                                 decision_bundle.batch_id)
        for entry in manifest_by_id.values()
        for iid in {entry["item_id"], *(entry.get("alert_ids") or ())}
    }

    for dec in decision_bundle.decisions:
        m_item = manifest_by_id.get(dec.item_id)
        if m_item is None:
            summary.skipped_invalid += 1
            continue

        if (dismissal_keys[dec.item_id] in dismissed or agent_dismissal_key(dec.item_id, decision_bundle.batch_id) in dismissed
                or dec.item_id in summary.dismissed_item_ids):
            summary.skipped_stale += 1
            continue
        if current_alert_keys is not None and not agent_alerts_match(m_item, current_alert_keys):
            summary.skipped_stale += 1
            continue

        is_gap = m_item.get("source") == "gap"
        # Shadow evidence that the queue could not link to a subtitle is diagnostic only.
        unbound = m_item.get("source") == "verifier" and m_item.get("row_index") == -1
        live_key = None
        cue = None
        if is_gap:
            gid = m_item.get("gap_id", "")
            cue = cues_by_id.get(gid)
            stored = records_by_gap_id.get(gid, {})
            record = cue.to_record() if cue is not None else stored
            if (not gid or gid in occupied_gaps or (gid in cues_by_id and cue is None)
                    or (stored and not agent_gap_matches(m_item, stored))
                    or not agent_gap_matches(m_item, record)):
                summary.skipped_stale += 1
                continue
        elif not unbound:
            live_key = agent_live_row_key(working_data, key_by_sid, m_item)
            if live_key is None or live_key in deleted_keys:
                summary.skipped_stale += 1
                continue
            if is_row_protected_from_agent(working_data[live_key]):
                summary.skipped_protected += 1
                continue

        if unbound or dec.action == "needs_human" or dec.confidence not in auto_conf_set:
            summary.advisories[dec.item_id] = {
                **dec.to_dict(), "action_label": ACTION_LABELS_ZH[dec.action],
                "confidence_label": CONFIDENCE_LABELS_ZH[dec.confidence],
                "agent_name": decision_bundle.agent_name, "audio_listened": decision_bundle.audio_listened,
                "manifest_item": deepcopy(m_item), "batch_id": decision_bundle.batch_id,
                "target_language": target_language, "adoptable": not unbound and dec.action != "needs_human",
            }
            summary.deferred_for_human += 1
            continue

        alert_ids = set(m_item.get("alert_ids") or [dec.item_id])
        if is_gap:
            if dec.action in ("keep", "delete", "mark_ignored"):
                records_by_gap_id[gid] = {**record, "gap_id": gid, "resolution": "dismissed"}
                summary.applied_keep += 1
            elif dec.action in ("insert_gap", "replace") and dec.new_original:
                start, end = record["start_ms"], record["end_ms"]
                if start < 0 or end <= start or any(
                    row["start_time"] < end and start < row["end_time"]
                    for row in chain(working_data.values(), inserted_rows)
                ):
                    summary.skipped_stale += 1
                    continue
                sid = new_segment_id()
                row = dict(start_time=start, end_time=end, original_subtitle=dec.new_original,
                           translated_subtitle=dec.new_translation, segment_id=sid, source_gap_id=gid,
                           edit_origin="agent_reviewed", review_status="pending")
                if dec.new_translation:
                    row["translation_language"] = target_language
                    _align_reviewed_translation(row)
                else:
                    retranslate_sids.add(sid)
                inserted_rows.append(row)
                records_by_gap_id[gid] = {**record, "gap_id": gid, "resolution": "accepted", "linked_segment_id": sid}
                summary.applied_insert_gap += 1
            else:
                summary.skipped_invalid += 1
                continue
            occupied_gaps.add(gid)
            if cue is not None:
                remaining_gaps.remove(cue)
            summary.dismissed_item_ids.update(alert_ids)
            continue

        seg = working_data[live_key]
        if dec.action == "keep":
            seg.pop("translation_note", None)
            seg.pop("corrected_text", None)
            if seg.get("translated_subtitle"):
                _align_reviewed_translation(seg)
            elif seg.get("review_status") != "ignored":
                seg["review_status"] = "reviewed"
            summary.applied_keep += 1
            summary.dismissed_item_ids.add(dec.item_id)
            summary.details.append(f"[#{live_key}] 确认保留：{dec.reason}")
        elif dec.action == "delete":
            deleted_keys.add(live_key)
            summary.applied_delete += 1
            summary.dismissed_item_ids.add(dec.item_id)
            summary.details.append(f"[#{live_key}] 自动删除幻觉/无人声行：{dec.reason}")
        elif dec.action == "mark_ignored":
            seg["review_status"] = "ignored"
            seg["translated_subtitle"] = ""
            for stale_field in ("translation_note", "corrected_text", "translation_basis", "basis_text", "basis_text_hash", "basis_status"):
                seg.pop(stale_field, None)
            seg["edit_origin"] = "agent_reviewed"
            summary.applied_ignored += 1
            summary.dismissed_item_ids.add(dec.item_id)
            summary.details.append(f"[#{live_key}] 自动标为免译/拟声：{dec.reason}")
        elif dec.action == "replace":
            new_orig = dec.new_original.strip()
            new_trans = dec.new_translation.strip()
            if not new_orig and not new_trans:
                summary.skipped_invalid += 1
                continue
            orig_changed = bool(new_orig and new_orig != str(seg.get("original_subtitle") or "").strip())
            if orig_changed:
                if not seg.get("original_asr_text"):
                    seg["original_asr_text"] = seg["original_subtitle"]
                seg["original_subtitle"] = new_orig
            if new_trans:
                seg["translated_subtitle"] = new_trans
                if target_language:
                    seg["translation_language"] = target_language
            seg.pop("corrected_text", None)
            seg["edit_origin"] = "agent_reviewed"
            if new_trans or (not orig_changed and str(seg.get("translated_subtitle") or "").strip()):
                _align_reviewed_translation(seg)
                seg.pop("translation_note", None)
                summary.dismissed_item_ids.add(dec.item_id)
            else:
                # Source changed without new translation -> mark for immediate retranslate
                seg["translated_subtitle"] = ""
                for field_name in ("translation_language", "translation_basis", "basis_text", "basis_text_hash"):
                    seg.pop(field_name, None)
                seg["basis_status"] = BASIS_STATUS_SOURCE_CHANGED
                seg["review_status"] = "pending"
                seg["translation_note"] = "Agent 已替换原文，待补翻"
                sid = str(seg.get("segment_id") or "")
                if not sid:
                    sid = new_segment_id()
                    seg["segment_id"] = sid
                retranslate_sids.add(sid)
            summary.applied_replace += 1
            summary.details.append(
                f"[#{live_key}] 自动替换：{new_trans or new_orig}（{dec.reason}）"
            )
        else:
            summary.skipped_invalid += 1
            continue

        if any(iid.startswith("tr-fail:") for iid in alert_ids):
            summary.resolved_error_keys.add(live_key)
        if dec.item_id in summary.dismissed_item_ids:
            summary.dismissed_item_ids.update(alert_ids)

    summary.dismissal_keys.update(dismissal_keys[iid] for iid in summary.dismissed_item_ids)
    ordered = [(k, row) for k, row in working_data.items() if k not in deleted_keys]
    if deleted_keys or inserted_rows:
        ordered.extend((None, row) for row in inserted_rows)
        ordered.sort(key=lambda entry: entry[1]["start_time"])
        new_model_data = {str(i): row for i, (_, row) in enumerate(ordered, 1)}
        summary.row_key_map = {old: str(i) for i, (old, _) in enumerate(ordered, 1) if old is not None}
    else:
        new_model_data = working_data
        summary.row_key_map = {key: key for key in working_data}

    # Map rows needing retranslate to post-reindex row indices
    if retranslate_sids:
        for idx, seg in enumerate(new_model_data.values()):
            if seg.get("segment_id") in retranslate_sids:
                summary.rows_needing_retranslate.append(idx)

    # Sync gap records against updated segments
    if records_by_gap_id and summary.total_applied:
        current_segs = ASRData.from_json(new_model_data).segments
        updated_gap_records = sync_gap_records(records_by_gap_id.values(), current_segs)
    else:
        updated_gap_records = list(gap_records or ())

    return new_model_data, remaining_gaps, updated_gap_records, summary

