"""Agent-assisted subtitle adjudication facade delegating to `app.core.subtitle_processor.agent_review`.

Maintains full backward compatibility for existing callers and mock patch targets
(`run_process`, `_extract_row_clip`, `_candidate_cli_paths`, `resolve_agent_cli_executable`,
`run_agent_cli`) while delegating implementation cleanly to:
- `agent_review.models`: constants, schemas, hashing, protection rules, and dataclasses
- `agent_review.cli`: CLI discovery, command building, output parsing, and execution
- `agent_review.packer`: review selection, audio slicing, prompt markdown, and manifest export
- `agent_review.applier`: stale-safe decision application and gap synchronization
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from app.core.bk_asr.row_retranscriber import MultiPassRowResult, _extract_row_clip
from app.core.subtitle_processor.agent_review import applier as _applier
from app.core.subtitle_processor.agent_review import cli as _cli
from app.core.subtitle_processor.agent_review import models as _models
from app.core.subtitle_processor.agent_review import packer as _packer
from app.core.subtitle_processor.agent_review.applier import (
    _align_reviewed_translation,
    apply_agent_decisions_to_model_data,
)
from app.core.subtitle_processor.agent_review.cli import (
    _candidate_cli_paths,
    _canonical_decisions_hash,
    _ensure_decisions_schema,
    _extract_decisions_from_text,
    _publish_agent_cli_result,
    _split_cli_template,
    _unwrap_decisions_object,
    load_agent_decisions,
    parse_agent_decisions_dict,
)
from app.core.subtitle_processor.agent_review.models import (
    ACTION_LABELS_ZH,
    AGENT_AUDIO_PADDING_MS,
    AGENT_BACKEND_ANTIGRAVITY,
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_CUSTOM,
    AGENT_BACKEND_LABELS,
    AGENT_BACKENDS,
    AGENT_CLI_RESULT_RECEIPT,
    AGENT_DECISIONS_JSON_SCHEMA,
    AGENT_PACK_SCHEMA_VERSION,
    CONFIDENCE_LABELS_ZH,
    HIDDEN,
    UNCERTAIN_FLAG_MARKER,
    VALID_ACTIONS,
    VALID_CONFIDENCES,
    AgentApplySummary,
    AgentDecision,
    AgentDecisionBundle,
    AgentPackItem,
    AgentReviewPackInfo,
    _SAFE_FILENAME_RE,
    _gap_content_hash,
    agent_alerts_match,
    agent_dismissal_key,
    agent_gap_matches,
    agent_live_row_key,
    agent_project_id,
    agent_row_keys,
    is_row_protected_from_agent,
    row_content_hash_from_dict,
)
from app.core.subtitle_processor.agent_review.packer import (
    _build_prompt_markdown,
    _context_window,
    _safe_clip_filename,
    default_agent_pack_dir,
    select_agent_review_items,
    validate_agent_manifest_items,
)
from app.core.subtitle_processor.review_assistant import ReviewQueueItem
from app.core.utils.cancellation import run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("agent_reviewer")


def _run_cli_process(argv: Sequence[str], **kwargs):
    return _cli._run_cli_process(argv, run_process_fn=run_process, **kwargs)


def resolve_agent_cli_executable(exe_name: str) -> Optional[str]:
    return _cli.resolve_agent_cli_executable(
        exe_name,
        candidate_paths_fn=_candidate_cli_paths,
        run_process_fn=run_process,
    )


def detect_available_agent_clis() -> Dict[str, Optional[str]]:
    return _cli.detect_available_agent_clis(resolve_fn=resolve_agent_cli_executable)


def probe_agent_cli(backend: str, *, custom_template: str = "") -> Tuple[bool, str]:
    return _cli.probe_agent_cli(
        backend,
        custom_template=custom_template,
        resolve_fn=resolve_agent_cli_executable,
        run_process_fn=run_process,
    )


def _resolve_cli_argv(exe_name: str, args: Sequence[str]) -> List[str]:
    return _cli._resolve_cli_argv(exe_name, args, resolve_fn=resolve_agent_cli_executable)


def build_agent_cli_command(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
) -> Tuple[List[str], Optional[Path]]:
    return _cli.build_agent_cli_command(
        backend,
        pack_info,
        custom_template=custom_template,
        timeout=timeout,
        resolve_fn=resolve_agent_cli_executable,
    )


def run_agent_cli(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
    progress: Optional[Callable[[int, str], None]] = None,
) -> AgentDecisionBundle:
    return _cli.run_agent_cli(
        backend,
        pack_info,
        custom_template=custom_template,
        timeout=timeout,
        progress=progress,
        resolve_fn=resolve_agent_cli_executable,
        run_process_fn=run_process,
    )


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
    return _packer.export_agent_review_pack(
        model_data,
        all_items,
        subtitle_path=subtitle_path,
        media_path=media_path,
        pack_dir=pack_dir,
        selected_rows=selected_rows,
        multipass_cache=multipass_cache,
        project_generation=project_generation,
        session_id=session_id,
        custom_prompt=custom_prompt,
        target_language=target_language,
        slice_audio=slice_audio,
        boost_audio=boost_audio,
        cli_run=cli_run,
        max_items=max_items,
        progress=progress,
        extract_clip_fn=_extract_row_clip,
    )


__all__ = [
    *_models.__dict__.get("__all__", ()),
    "ACTION_LABELS_ZH",
    "AGENT_AUDIO_PADDING_MS",
    "AGENT_BACKEND_ANTIGRAVITY",
    "AGENT_BACKEND_CLAUDE",
    "AGENT_BACKEND_CODEX",
    "AGENT_BACKEND_CUSTOM",
    "AGENT_BACKEND_LABELS",
    "AGENT_BACKENDS",
    "AGENT_CLI_RESULT_RECEIPT",
    "AGENT_DECISIONS_JSON_SCHEMA",
    "AGENT_PACK_SCHEMA_VERSION",
    "CONFIDENCE_LABELS_ZH",
    "HIDDEN",
    "VALID_ACTIONS",
    "VALID_CONFIDENCES",
    "AgentApplySummary",
    "AgentDecision",
    "AgentDecisionBundle",
    "AgentPackItem",
    "AgentReviewPackInfo",
    "agent_alerts_match",
    "agent_dismissal_key",
    "agent_gap_matches",
    "agent_live_row_key",
    "agent_project_id",
    "agent_row_keys",
    "apply_agent_decisions_to_model_data",
    "build_agent_cli_command",
    "default_agent_pack_dir",
    "detect_available_agent_clis",
    "export_agent_review_pack",
    "is_row_protected_from_agent",
    "load_agent_decisions",
    "parse_agent_decisions_dict",
    "probe_agent_cli",
    "resolve_agent_cli_executable",
    "row_content_hash_from_dict",
    "run_agent_cli",
    "select_agent_review_items",
    "validate_agent_manifest_items",
]
