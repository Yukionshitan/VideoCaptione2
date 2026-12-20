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
    AGENT_CLI_CHUNK_SIZE,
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
    _item_needs_audio_clip,
    _safe_clip_filename,
    build_chunk_subpack,
    default_agent_pack_dir,
    select_agent_review_items,
    validate_agent_manifest_items,
)
from app.core.subtitle_processor.review_assistant import ReviewQueueItem
from app.core.utils.cancellation import check_cancelled, run_process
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


_DEFAULT_RESOLVE_AGENT_CLI = resolve_agent_cli_executable


def detect_available_agent_clis() -> Dict[str, Optional[str]]:
    return _cli.detect_available_agent_clis(resolve_fn=resolve_agent_cli_executable)


def probe_agent_cli(backend: str, *, custom_template: str = "") -> Tuple[bool, str]:
    custom_resolver = None if resolve_agent_cli_executable is _DEFAULT_RESOLVE_AGENT_CLI else resolve_agent_cli_executable
    return _cli.probe_agent_cli(
        backend,
        custom_template=custom_template,
        resolve_fn=custom_resolver,
        candidate_paths_fn=_candidate_cli_paths,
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


def run_agent_cli_chunked(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
    chunk_size: int = AGENT_CLI_CHUNK_SIZE,
    progress: Optional[Callable[[int, str], None]] = None,
    prepare_audio: Optional[Callable[[Sequence[AgentPackItem]], None]] = None,
) -> AgentDecisionBundle:
    """Run CLI agent directly for small packs or split large packs into bounded chunks."""
    items = list(pack_info.items or ())
    effective_chunk = max(1, int(chunk_size or AGENT_CLI_CHUNK_SIZE))
    if len(items) <= effective_chunk:
        if prepare_audio is not None:
            if progress:
                progress(55, f"正在准备本批 {len(items)} 项原声片段…")
            prepare_audio(items)
        return run_agent_cli(
            backend,
            pack_info,
            custom_template=custom_template,
            timeout=timeout,
            progress=progress,
        )

    chunks = [items[i : i + effective_chunk] for i in range(0, len(items), effective_chunk)]
    total_chunks = len(chunks)
    label = AGENT_BACKEND_LABELS.get(backend, backend)
    chunk_timeout = min(int(timeout), 360)
    merged_decisions: List[AgentDecision] = []
    seen_ids: set[str] = set()
    agent_name = ""
    all_audio_listened = True
    completed_chunks = 0
    partial_error = ""

    logger.info(
        "Agent 核查项共 %d 条，自动拆分为 %d 批（每批最多 %d 条）执行: backend=%s",
        len(items),
        total_chunks,
        effective_chunk,
        backend,
    )

    for idx, chunk_items in enumerate(chunks, 1):
        check_cancelled()
        base_pct = 55 + int(42 * (idx - 1) / total_chunks)
        if progress:
            progress(
                base_pct,
                f"[第 {idx}/{total_chunks} 批] 正在准备 {len(chunk_items)} 条核查素材…",
            )
        def _chunk_progress(_pct: int, msg: str, *, _idx=idx, _base=base_pct):
            if progress:
                progress(_base, f"[第 {_idx}/{total_chunks} 批] {msg}")

        try:
            if prepare_audio is not None:
                prepare_audio(chunk_items)
            subpack = build_chunk_subpack(pack_info, chunk_items, idx, total_chunks)
            bundle = run_agent_cli(
                backend,
                subpack,
                custom_template=custom_template,
                timeout=chunk_timeout,
                progress=_chunk_progress,
            )
        except Exception as exc:
            check_cancelled()
            logger.error("Agent 分批裁判第 %d/%d 批失败：%s", idx, total_chunks, exc)
            if not merged_decisions:
                raise
            partial_error = f"第 {idx}/{total_chunks} 批中断（{exc}），已保留前 {completed_chunks} 批共 {len(merged_decisions)} 条裁决"
            break

        completed_chunks += 1
        if not agent_name and bundle.agent_name:
            agent_name = bundle.agent_name
        # The merged decisions.json has a single listening flag for the entire pack.
        all_audio_listened = all_audio_listened and bundle.audio_listened
        for dec in bundle.decisions:
            if dec.item_id not in seen_ids:
                seen_ids.add(dec.item_id)
                merged_decisions.append(dec)

    logger.info(
        "Agent 分批裁判汇总完成: completed=%d/%d decisions=%d label=%s",
        completed_chunks,
        total_chunks,
        len(merged_decisions),
        label,
    )
    return AgentDecisionBundle(
        decisions=merged_decisions,
        agent_name=agent_name or backend,
        audio_listened=all_audio_listened and completed_chunks > 0,
        batch_id=pack_info.batch_id,
        raw_source=partial_error or f"chunked:{completed_chunks}/{total_chunks}",
    )


def export_agent_review_pack(
    model_data: dict,
    all_items: Sequence[ReviewQueueItem],
    *,
    subtitle_path: Optional[str] = None,
    media_path: Optional[str] = None,
    pack_dir: Optional[Path] = None,
    selected_rows: Sequence[int] = (),
    selected_item_ids: Optional[Sequence[str]] = None,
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
        selected_item_ids=selected_item_ids,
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
    "AGENT_CLI_CHUNK_SIZE",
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
    "build_chunk_subpack",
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
    "run_agent_cli_chunked",
    "select_agent_review_items",
    "validate_agent_manifest_items",
]
