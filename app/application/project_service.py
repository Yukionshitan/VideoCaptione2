# -*- coding: utf-8 -*-
"""Project I/O, state snapshot, media association, sidecar, and export service.

Responsibilities:
- Load subtitle projects, sync ProjectTranslationState snapshots, save/export subtitles and layouts.
- Associate source media safely with state conflict checks.
- Load or run read-only Shadow ASRVerifier diagnostics.

Non-responsibilities:
- Table rendering, QFileDialog prompts, or InfoBar notifications.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, List, Optional, Set

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, reserve_srt_output
from app.core.bk_asr.asr_evidence import ASREvidenceTrack, project_evidence_path
from app.core.bk_asr.audio_clips import audio_source_signature, resolve_project_audio
from app.core.bk_asr.hallucination_audit import unresolved_verification_regions, weak_repetition_regions
from app.core.bk_asr.asr_verifier import (
    ASRVerifier,
    DETECTOR_POLICY_VERSION,
    deduplicate_against_gap_review,
    load_project_shadow_verifier,
    save_project_shadow_verifier,
)
from app.core.bk_asr.gap_review import (
    exported_gap_store_path,
    gap_store_path,
    load_gap_store,
    save_gap_store,
    sync_gap_records,
)
from app.core.bk_asr.row_retranscriber import (
    MultiPassRowResult,
    RowRetranscribeResult,
    relisten_span_key,
    with_verification_spans,
)
from app.core.subtitle_media import find_media, remember_media
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.subtitle_cleaner import ignore_untranslated_vocal_loops, recheck_ignored_cues
from app.core.subtitle_processor.translation_context import (
    ProjectTranslationContext,
    normalize_glossary_language,
)
from app.core.subtitle_processor.semantic_review import restore_semantic_report, serialize_semantic_report
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    atomic_write_json,
    load_review_subtitle,
    project_file_lock,
    project_state_path,
    remember_translation_project,
    resolve_project_source,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import clean_subtitle_stem
from app.core.utils.atomic_io import restore_file, snapshot_file
from app.core.utils.cancellation import check_cancelled
from app.core.utils.get_subtitle_style import get_subtitle_style
from app.core.utils.logger import setup_logger
from app.core.utils.video_utils import is_audio_only_media

logger = setup_logger(__name__)


class ProjectSwitchCancelled(Exception):
    """A pre-switch prompt kept the current project open."""


class DraftSaveError(OSError):
    """Raised when switching projects fails to persist the current workspace's unsaved review draft."""


@dataclass
class LoadedProjectResult:
    file_path: str
    video_path: Optional[str]
    context: ProjectTranslationContext
    row_count: int


@dataclass
class SaveProjectResult:
    target_path: str
    subtitle_written: bool = True
    exported_layouts: int = 0


@dataclass
class LinkedMediaResult:
    media_path: str
    context: ProjectTranslationContext
    project_changed: bool
    restored_rows: bool


@dataclass
class ShadowLoadResult:
    report: Any
    has_reliable_evidence: bool
    evidence_count: int = 0


def _is_raw_subtitle(path) -> bool:
    return bool(path and Path(path).name.casefold().endswith(".raw.srt"))


def _check_translation_basis(data: ASRData) -> None:
    stale_segments = [
        seg for seg in data.segments
        if seg.review_status != "ignored" and seg.has_stale_translation
    ]
    if stale_segments:
        first = stale_segments[0]
        raise ValueError(
            f"共 {len(stale_segments)} 行译文的原文依据已变更。"
            f"首处在 {first.to_srt_ts()}（{first.text[:30]}）。"
            "请按当前原文重译或修订后再确认或导出。"
        )


def _protect_raw_subtitle(path, data: ASRData, layout: str) -> None:
    if _is_raw_subtitle(Path(path).resolve()) and layout != "仅原文" and any(
        (seg.translated_text or "").strip() and seg.review_status != "ignored" for seg in data.segments
    ):
        raise ValueError("原始转录字幕只能保存原文。请将译文保存到正式字幕文件。")


def _file_stamp(path: Path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _evidence_stamp(path: Path):
    return path, _file_stamp(path), _file_stamp(Path(str(path) + ".bak"))


def _subtitle_inputs(file_path: str) -> tuple:
    source = Path(file_path)
    gap_stamp = _file_stamp(gap_store_path(file_path))
    cached_stamp = _file_stamp(exported_gap_store_path(file_path))
    if cached_stamp is not None:
        gap_stamp = (gap_stamp, cached_stamp)
    inputs = source.resolve(), _file_stamp(source), gap_stamp
    if source.suffix.lower() == ".srt":
        layout = _file_stamp(Path(str(source) + ".layout.json"))
        if layout is not None:
            return (*inputs, layout)
    return inputs


def _draft_source_key(source_path: Path) -> str:
    return hashlib.sha256(os.fsencode(os.path.normcase(str(source_path)))).hexdigest()[:20]


def _draft_path(inputs: tuple, state_path: Path, revision: int) -> Path:
    source_key = _draft_source_key(inputs[0])
    base_key = hashlib.sha256(repr((state_path.name, revision, inputs[1:])).encode()).hexdigest()[:20]
    return state_path.parent / "review_drafts" / f"{source_key}-{base_key}.json"


class ProjectService:
    """Single project I/O and persistence coordinator bound to `SubtitleWorkspace`."""

    def __init__(self, workspace: SubtitleWorkspace):
        self.workspace = workspace
        self._loaded_subtitle_inputs: tuple | None = None
        self._reviewed_output_inputs: tuple | None = None
        self._relisten_evidence_stamp = None
        self._verification_regions = None

    def _current_draft_path(self) -> Optional[Path]:
        snapshot = self.workspace.state_snapshot
        if snapshot is None or self._loaded_subtitle_inputs is None:
            return None
        return _draft_path(self._loaded_subtitle_inputs, *snapshot)

    def save_review_draft(self) -> bool:
        """Save editor changes separately from the canonical subtitle and project revision."""
        workspace = self.workspace
        path = self._current_draft_path()
        if path is None or not workspace.has_unsaved_changes or self.model is None:
            return False
        atomic_write_json(path, {
            "version": 1,
            "source_path": str(self._loaded_subtitle_inputs[0]),
            "state_file": self.workspace.state_snapshot[0].name,
            "rows": self.model._data,
            "gaps": workspace.gap_records,
            "dismissed": sorted(workspace.dismissed_review_ids),
            "semantic_review": serialize_semantic_report(workspace.semantic_report),
            "audio_review": workspace.review_service.review_snapshot(),
            "table_dirty": workspace.dirty,
            "review_metadata_dirty": workspace.review_metadata_dirty,
            "editing_source_subtitle": workspace.editing_source_subtitle,
            "target_language": workspace.target_language,
        }, keep_backup=False)
        return True

    def has_current_review_draft(self) -> bool:
        path = self._current_draft_path()
        return path is not None and self._read_review_draft(path) is not None

    def clear_review_drafts(self, *, keep_current: bool = False, state_path: Optional[Path] = None) -> None:
        """Remove review draft files for the currently loaded subtitle source."""
        snapshot = self.workspace.state_snapshot
        resolved_state = state_path or (snapshot[0] if snapshot is not None else None)
        if resolved_state is None:
            return
        if self._loaded_subtitle_inputs is not None:
            source_path = self._loaded_subtitle_inputs[0]
        elif self.workspace.subtitle_path:
            source_path = Path(self.workspace.subtitle_path).resolve()
        else:
            return
        drafts_dir = resolved_state.parent / "review_drafts"
        if not drafts_dir.is_dir():
            return
        source_key = _draft_source_key(source_path)
        current_path = self._current_draft_path() if keep_current else None
        for candidate in drafts_dir.glob(f"{source_key}-*.json"):
            if current_path is not None and candidate == current_path:
                continue
            try:
                candidate.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("无法清除旧字幕草稿 %s：%s", candidate, exc)

    def discard_review_draft(self) -> None:
        path = self._current_draft_path()
        if path is not None:
            path.unlink(missing_ok=True)
        self.clear_review_drafts()

    @staticmethod
    def _read_review_draft(path: Path) -> Optional[dict]:
        try:
            draft = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            logger.warning("无法读取字幕草稿 %s：%s", path, exc)
            return None
        if not isinstance(draft, dict) or draft.get("version") != 1:
            return None
        rows = draft.get("rows")
        if not isinstance(rows, dict) or not all(
            str(i) == key and isinstance(row, dict)
            and {"start_time", "end_time", "original_subtitle", "translated_subtitle"} <= row.keys()
            for i, (key, row) in enumerate(rows.items(), 1)
        ):
            return None
        gaps = draft.get("gaps")
        dismissed = draft.get("dismissed")
        if not isinstance(gaps, list) or not all(isinstance(record, dict) for record in gaps):
            return None
        if not isinstance(dismissed, list) or not all(isinstance(key, str) for key in dismissed):
            return None
        return draft

    # ------------------------------------------------------------------ Relisten Cache Persistence

    def relisten_cache_path(self, *, media_path: Optional[str] = None) -> Optional[Path]:
        """Project-scoped path storing persisted local re-listen results across dialog/app restarts."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            return None
        resolved_media = media_path or self.resolve_media_path(persist_to_workspace=False)
        state_path, _project_id, _label, _media_fp = project_state_path(sub_path, resolved_media)
        return state_path.parent / "relisten_cache" / f"{state_path.stem}.json"

    def verification_regions(self, media_path=None):
        if not self.workspace.subtitle_path:
            return None
        media = media_path or self.resolve_media_path(persist_to_workspace=False)
        path, *_ = project_evidence_path(self.workspace.subtitle_path, media)
        try:
            stamp = _evidence_stamp(path)
        except OSError:
            return None
        if stamp != self._relisten_evidence_stamp:
            track = ASREvidenceTrack.load(path)
            self._verification_regions = (
                unresolved_verification_regions(track.derived_verification.decisions, track.asr_run_id) if track else None
            )
            # Retry transient read failures on the next lookup.
            self._relisten_evidence_stamp = stamp if track or not any(stamp[1:]) else None
        report = getattr(self.workspace, "shadow_report", None)
        if report and self._verification_regions is not None:
            return (*self._verification_regions, *weak_repetition_regions(report))
        return self._verification_regions

    def relisten_verification_spans(self, media_path=None):
        regions = self.verification_regions(media_path)
        return None if regions is None else tuple((r.start_ms, r.end_ms) for r in regions)

    def load_relisten_cache(
        self,
        *,
        media_path: Optional[str] = None,
        verification_spans=None,
    ) -> dict[str, MultiPassRowResult | RowRetranscribeResult]:
        """Load persisted re-listen results keyed by ``<mode>|<span_key>``."""
        path = self.relisten_cache_path(media_path=media_path)
        if path is None or not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("读取重听缓存失败 %s：%s", path, exc)
            return {}
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return {}
        source = self.relisten_audio_signature(media_path)
        if payload.get("audio_source") != source and (
            "audio_source" in payload or (source and source[0] != "original")
        ):
            return {}
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            return {}
        if verification_spans is None:
            verification_spans = self.relisten_verification_spans(media_path)
        loaded: dict[str, MultiPassRowResult | RowRetranscribeResult] = {}
        for cache_key, entry in raw_entries.items():
            if not isinstance(cache_key, str) or not isinstance(entry, dict):
                continue
            data = entry.get("data")
            if not isinstance(data, dict):
                continue
            kind = entry.get("kind") or data.get("kind")
            try:
                if kind == "multipass":
                    result = MultiPassRowResult.from_dict(data)
                elif kind == "row":
                    result = RowRetranscribeResult.from_dict(data)
                else:
                    continue
                if result.decode_succeeded:
                    loaded[cache_key] = with_verification_spans(result, verification_spans)
            except (TypeError, ValueError):
                continue
        return loaded

    def relisten_audio_signature(self, media_path=None):
        media = media_path or self.resolve_media_path(persist_to_workspace=False)
        return audio_source_signature(self.workspace.subtitle_path, media)

    def save_relisten_results(
        self,
        results: List[Any],
        *,
        mode: str = "multipass",
        media_path: Optional[str] = None,
        audio_signature=None,
    ) -> int:
        """Persist completed re-listen results atomically so closing dialog/app never loses them."""
        if not results:
            return 0
        path = self.relisten_cache_path(media_path=media_path)
        if path is None:
            return 0
        source = self.relisten_audio_signature(media_path)
        if audio_signature is not None and audio_signature != source:
            return 0
        existing_entries: dict[str, dict] = {}
        if path.is_file():
            try:
                old_payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(old_payload, dict) and old_payload.get("version") == 1:
                    raw_old = old_payload.get("entries")
                    if isinstance(raw_old, dict):
                        same_audio = old_payload.get("audio_source") == source or (
                            "audio_source" not in old_payload and source and source[0] == "original"
                        )
                        existing_entries = {
                            key: entry for key, entry in raw_old.items()
                            if isinstance(entry, dict) and (same_audio or entry.get("kind") == "compare")
                        }
            except (OSError, ValueError):
                existing_entries = {}

        saved = 0
        for item in results:
            if not isinstance(item, (MultiPassRowResult, RowRetranscribeResult)) or not item.decode_succeeded:
                continue
            span_key = relisten_span_key(
                item.start_ms,
                item.end_ms,
                item.current_text,
                is_merged=bool(item.is_merged),
            )
            cache_key = f"{mode}|{span_key}"
            kind = "multipass" if isinstance(item, MultiPassRowResult) else "row"
            existing_entries[cache_key] = {
                "kind": kind,
                "mode": str(mode),
                "data": item.to_dict(),
            }
            saved += 1

        if not saved:
            return 0
        try:
            atomic_write_json(
                path,
                {
                    "version": 1,
                    "subtitle_path": str(self.workspace.subtitle_path or ""),
                    "audio_source": source,
                    "entries": existing_entries,
                },
                keep_backup=False,
            )
        except OSError as exc:
            logger.warning("保存重听缓存失败 %s：%s", path, exc)
            return 0
        self.workspace.relisten_cache_changed.emit()
        return saved

    def load_compare_cache(self, *, media_path: Optional[str] = None) -> dict[str, str]:
        """Load persisted Chinese comparison displays keyed by stable context hash."""
        path = self.relisten_cache_path(media_path=media_path)
        if path is None or not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return {}
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            return {}
        loaded: dict[str, str] = {}
        for cache_key, entry in raw_entries.items():
            if not isinstance(cache_key, str) or not isinstance(entry, dict):
                continue
            if entry.get("kind") != "compare":
                continue
            formatted = entry.get("formatted")
            if isinstance(formatted, str) and formatted.strip():
                loaded[cache_key] = formatted
        return loaded

    def save_compare_result(
        self,
        compare_key: str,
        formatted_text: str,
        *,
        media_path: Optional[str] = None,
    ) -> bool:
        """Persist one LLM Chinese comparison display into the project's relisten cache."""
        if not compare_key or not (formatted_text or "").strip():
            return False
        path = self.relisten_cache_path(media_path=media_path)
        if path is None:
            return False
        existing_entries: dict[str, dict] = {}
        audio_metadata = {}
        if path.is_file():
            try:
                old_payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(old_payload, dict) and old_payload.get("version") == 1:
                    if "audio_source" in old_payload:
                        audio_metadata["audio_source"] = old_payload["audio_source"]
                    raw_old = old_payload.get("entries")
                    if isinstance(raw_old, dict):
                        existing_entries = dict(raw_old)
            except (OSError, ValueError):
                existing_entries = {}
        existing_entries[compare_key] = {
            "kind": "compare",
            "formatted": str(formatted_text),
        }
        try:
            atomic_write_json(
                path,
                {
                    "version": 1,
                    "subtitle_path": str(self.workspace.subtitle_path or ""),
                    "entries": existing_entries,
                    **audio_metadata,
                },
                keep_backup=False,
            )
            return True
        except OSError as exc:
            logger.warning("保存中文对比缓存失败 %s：%s", path, exc)
            return False

    @property
    def model(self):
        return self.workspace.model

    def resolve_media_path(
        self,
        *,
        subtitle_path: Optional[str] = None,
        task: Any = None,
        persist_to_workspace: bool = True,
    ) -> Optional[str]:
        active_task = task if task is not None else self.workspace.task
        active_sub = subtitle_path if subtitle_path is not None else self.workspace.subtitle_path
        for candidate in (
            self.workspace.audition_media_path,
            getattr(active_task, "video_path", None),
        ):
            if candidate and Path(candidate).is_file():
                return str(candidate)
        from app.view.task_creation_interface import _load_recent_tasks

        media = find_media(active_sub, _load_recent_tasks)
        if persist_to_workspace:
            self.workspace.audition_media_path = media
        return media

    def resolve_save_target(self, *, publish: bool = False) -> Optional[str]:
        task = self.workspace.task
        pending = self.workspace.pending_synthesis
        sub_path = self.workspace.subtitle_path
        task_video = getattr(task, "video_path", None)
        task_output = getattr(task, "output_path", None)
        task_need_next = bool(getattr(task, "need_next_task", False))
        task_staged = bool(getattr(task, "stage_for_review", False))
        video_path = pending[0] if pending else (
            task_video or (self.resolve_media_path(persist_to_workspace=False) if publish else None)
        )
        soft_delivery = bool(cfg.soft_subtitle.value or (video_path and is_audio_only_media(video_path)))
        work_out = self.workspace.work_output_path
        pub_out = self.workspace.publish_output_path

        # Confirming a delivery may have changed both task.output_path and pending[1].
        # A later ordinary save still belongs to the designated working copy.
        if (not publish and work_out and pub_out and not _is_raw_subtitle(work_out)
                and Path(work_out).resolve() != Path(pub_out).resolve()):
            return work_out
        if publish:
            if pub_out and not _is_raw_subtitle(pub_out):
                if soft_delivery and video_path and str(pub_out).lower().endswith(".ass"):
                    base_stem = clean_subtitle_stem(sub_path or video_path, video_path)
                    return str(Path(video_path).parent / f"{base_stem}.srt")
                return pub_out
            if video_path and soft_delivery and (
                pending or task_need_next or task_staged or _is_raw_subtitle(sub_path)
                or (sub_path and Path(sub_path).suffix.lower() == ".vtt")
            ):
                base_stem = clean_subtitle_stem(sub_path or video_path, video_path)
                return str(Path(video_path).parent / f"{base_stem}.srt")

        if pending or (task_need_next and video_path):
            base_stem = clean_subtitle_stem(sub_path or video_path, video_path)
            if soft_delivery:
                if not publish:
                    if task_output and str(task_output).lower().endswith(".srt") and not _is_raw_subtitle(task_output) and task_staged:
                        return task_output
                    if pending and pending[1] and str(pending[1]).lower().endswith(".srt") and not _is_raw_subtitle(pending[1]):
                        return pending[1]
                    if work_out and str(work_out).lower().endswith(".srt") and not _is_raw_subtitle(work_out):
                        return work_out
                    if sub_path and Path(sub_path).resolve().parent != Path(video_path).resolve().parent:
                        return str(Path(sub_path).parent / f"{base_stem}.srt")
                return str(Path(video_path).parent / f"{base_stem}.srt")
            if task_output and str(task_output).lower().endswith(".ass"):
                return task_output
            parent = Path(sub_path).parent if sub_path else Path(video_path).parent
            return str(parent / f"{base_stem}.ass")
        if task_output and not _is_raw_subtitle(task_output):
            return task_output
        if work_out and not _is_raw_subtitle(work_out):
            if soft_delivery and video_path and str(work_out).lower().endswith(".ass"):
                base_stem = clean_subtitle_stem(sub_path or video_path, video_path)
                if Path(work_out).resolve().parent != Path(video_path).resolve().parent:
                    return str(Path(work_out).parent / f"{base_stem}.srt")
            return work_out
        if self._reviewed_output_inputs is not None:
            return str(self._reviewed_output_inputs[0])
        if _is_raw_subtitle(sub_path):
            return str(Path(sub_path).with_name(f"{clean_subtitle_stem(sub_path)}.srt"))
        return sub_path

    def project_subtitle_paths(self) -> Set[Path]:
        pending = self.workspace.pending_synthesis
        paths = (
            self.workspace.subtitle_path,
            self.resolve_save_target(publish=False),
            self.resolve_save_target(publish=True),
            self.workspace.work_output_path,
            self.workspace.publish_output_path,
            getattr(self.workspace.task, "output_path", None),
            pending[1] if pending else None,
        )
        return {Path(p).resolve() for p in paths if p}

    def note_pipeline_output(self, output: str) -> None:
        source = self.workspace.subtitle_path
        if self._loaded_subtitle_inputs is None or not source or not output or not Path(output).is_file():
            return
        if Path(source).resolve() == Path(output).resolve():
            self._loaded_subtitle_inputs = _subtitle_inputs(source)
        else:
            self._reviewed_output_inputs = _subtitle_inputs(output)

    def _media_for_load(self, file_path: str, task: Any, video_path: Optional[str] = None) -> Optional[str]:
        from app.view.task_creation_interface import _load_recent_tasks

        for candidate in (video_path, getattr(task, "video_path", None)):
            if candidate and Path(candidate).is_file():
                return str(candidate)
        return find_media(file_path, _load_recent_tasks)

    def _set_translation_prompt(self, context, state):
        ws = self.workspace
        ws.active_project_context = context
        target_lang = normalize_glossary_language(ws.target_language or state.target_language)
        ws.base_prompt_text = (
            context.compile_prompt_text(target_lang)
            if context.has_context
            else cfg.custom_prompt_text.value
        )
        same_language = not state.target_language or not ws.target_language or state.target_language == ws.target_language
        raw_auto = (state.auto_glossary_prompt or "") if same_language else ""
        if context.has_context:
            # Structured suggestions are handled per batch, including explicit disables.
            raw_auto = ""
        ws.auto_glossary_prompt = raw_auto

    def reuse_loaded_project(self, task: Any) -> bool:
        """Attach a task to the current project after checking the input files and disk revision."""
        workspace = self.workspace
        source = workspace.subtitle_path
        snapshot = workspace.state_snapshot
        if snapshot is None or not source or Path(task.subtitle_path).resolve() != Path(source).resolve():
            return False

        media = self._media_for_load(task.subtitle_path, task)
        if (Path(media).resolve() if media else None) != (
            Path(workspace.audition_media_path).resolve() if workspace.audition_media_path else None
        ):
            if workspace.dirty:
                raise StateConflictError("字幕的关联媒体已改变，请先保存并核对当前项目")
            return False

        with project_file_lock(snapshot[0]):
            state, state_path = ProjectTranslationState.load(task.subtitle_path, media)
            if snapshot != (state_path, state.state_revision):
                raise StateConflictError("项目已被修改，请重新打开字幕并核对后处理")
            if self._loaded_subtitle_inputs != _subtitle_inputs(task.subtitle_path):
                if workspace.dirty:
                    raise StateConflictError("字幕或漏句记录已被修改，请核对当前编辑后重新加载")
                return False

        context, _ = ProjectTranslationContext.load(task.subtitle_path, media)
        workspace.task = task
        workspace.editing_source_subtitle = False
        sub_cfg = getattr(task, "subtitle_config", None)
        if sub_cfg is not None and getattr(sub_cfg, "need_translate", False) and getattr(sub_cfg, "target_language", None):
            lang = sub_cfg.target_language
            workspace.target_language = str(getattr(lang, "value", lang) or "").strip()
        self._set_translation_prompt(context, state)
        workspace.project_context_loaded.emit(context)
        return True

    def check_loaded_subtitle_inputs(self, file_path: str) -> None:
        expected = self._loaded_subtitle_inputs
        if expected is not None and expected != _subtitle_inputs(file_path):
            raise StateConflictError("字幕或漏句记录已被修改，请重新打开字幕并核对后继续")

    def _check_reviewed_output_inputs(self, file_path) -> None:
        expected = self._reviewed_output_inputs
        if expected is not None and Path(file_path).resolve() == expected[0] and _subtitle_inputs(file_path) != expected:
            raise StateConflictError("正式字幕或漏句记录已被修改，请重新打开并核对后保存")

    def _confirm_project_switch(self):
        # Direct UI slots vote before we mutate paths, undo history or context.
        votes = []
        self.workspace.project_switch_requested.emit(votes)
        if not all(votes):
            raise ProjectSwitchCancelled("已取消切换，当前术语表修改仍保留。")

    @property
    def delivery_layout(self):
        return self.workspace.batch_review_layout or cfg.subtitle_layout.value

    def load_subtitle_project(
        self,
        file_path: str,
        *,
        layout: Optional[str] = None,
        task: Any = None,
        video_path: Optional[str] = None,
        restore_reviewed: bool = True,
        target_language: Optional[str] = None,
        work_output_path: Optional[str] = None,
        publish_output_path: Optional[str] = None,
    ) -> LoadedProjectResult:
        """Load subtitle file, gap records, translation state, and context into `SubtitleWorkspace`."""
        self._confirm_project_switch()
        self.workspace.project_about_to_change.emit()
        if self.workspace.has_unsaved_changes:
            try:
                self.save_review_draft()
            except (OSError, ValueError) as exc:
                logger.error("切换项目前保存字幕草稿失败，已保留当前编辑：%s", exc)
                raise DraftSaveError(
                    f"切换项目前无法保存当前字幕草稿（{exc}）。已保留当前编辑，请先重试保存或另存后再切换。"
                ) from exc
        resolved_video = self._media_for_load(file_path, task, video_path)
        subtitle_inputs = _subtitle_inputs(file_path)
        ctx, _ = ProjectTranslationContext.load(str(file_path), resolved_video)
        data, records, state, state_path, source_layout = load_review_subtitle(
            file_path, layout=layout, video_path=resolved_video, include_source_layout=True, restore_reviewed=restore_reviewed,
        )
        if subtitle_inputs != _subtitle_inputs(file_path):
            raise StateConflictError("加载期间字幕或漏句记录已被修改，请重新打开字幕")
        if _is_raw_subtitle(file_path) and cfg.skip_nonverbal_translation.value:
            ignore_untranslated_vocal_loops(data.segments)
        draft_path = _draft_path(subtitle_inputs, state_path, state.state_revision)
        draft = self._read_review_draft(draft_path)
        if not restore_reviewed and draft is not None and draft.get("editing_source_subtitle") is not True:
            draft = None

        self._loaded_subtitle_inputs = subtitle_inputs
        reviewed_output = state.reviewed_output_for(Path(file_path)) if restore_reviewed else None
        self._reviewed_output_inputs = _subtitle_inputs(reviewed_output) if reviewed_output is not None else None
        self.workspace.audition_media_path = resolved_video
        self.workspace.source_subtitle_layout = "仅原文" if _is_raw_subtitle(file_path) else source_layout
        self.workspace.pending_synthesis = None
        self.workspace.batch_review_file_path = None
        self.workspace.batch_review_layout = None
        self.workspace.batch_review_config = None
        self.workspace.batch_layout_changed.emit()
        task_out = getattr(task, "output_path", None)
        resolved_work = (
            str(work_output_path).strip()
            if work_output_path
            else (
                str(task_out)
                if task_out and not _is_raw_subtitle(task_out)
                else (str(reviewed_output) if reviewed_output is not None else None)
            )
        )
        resolved_publish = (
            str(publish_output_path).strip()
            if publish_output_path
            else None
        )
        # The last output may be the delivered file even if a draft exists.
        # Restore roles only for the original input that produced this snapshot.
        opened_role = state.output_status(file_path)
        if restore_reviewed and task is None and opened_role != "published":
            source = Path(resolve_project_source(file_path, resolved_video)) if opened_role == "draft" else Path(file_path)
            destinations = state.review_destinations_for(source)
            if destinations:
                saved_work, saved_publish = destinations
                if not work_output_path or Path(work_output_path).resolve() == saved_publish:
                    resolved_work = str(saved_work)
                if not publish_output_path or Path(publish_output_path).resolve() == saved_work:
                    resolved_publish = str(saved_publish)
            elif not publish_output_path and state.output_status(reviewed_output) == "published":
                resolved_publish = str(reviewed_output)
        self.workspace.output_status = opened_role or state.output_status(reviewed_output or resolved_work)
        self.workspace.work_output_path = resolved_work
        self.workspace.publish_output_path = resolved_publish
        self.workspace.structural_edit_occurred.emit()
        self.workspace.dirty = False
        self.workspace.review_metadata_dirty = False
        self.workspace.subtitle_path = file_path
        self.workspace.editing_source_subtitle = not restore_reviewed or bool(
            draft is not None and draft.get("editing_source_subtitle") is True
        )
        self.workspace.task = task
        self.workspace.state_snapshot = (state_path, state.state_revision)
        draft_lang = str(draft.get("target_language") or "").strip() if isinstance(draft, dict) else ""
        task_cfg = getattr(task, "subtitle_config", None)
        task_lang = ""
        if task_cfg is not None and getattr(task_cfg, "need_translate", False) and getattr(task_cfg, "target_language", None):
            lang_val = task_cfg.target_language
            task_lang = str(getattr(lang_val, "value", lang_val) or "").strip()
        self.workspace.target_language = (
            draft_lang
            or state.resolved_target_language(data.segments)
            or str(target_language or "").strip()
            or task_lang
        )
        self._set_translation_prompt(ctx, state)
        # The diagnostics and model signals still reach their owners. Review views
        # rebuild once on project_loaded, after both the rows and metadata agree.
        self.workspace.replacing_project_rows = True
        try:
            self.workspace.reset_review_ephemera(
                gap_records=draft["gaps"] if draft is not None else records,
                dismissed_ids=draft["dismissed"] if draft is not None else state.agent_review_dismissals,
            )
            self.model.update_all(draft["rows"] if draft is not None else data.to_json())
            self.workspace.semantic_report = restore_semantic_report(
                draft.get("semantic_review", state.semantic_review) if draft is not None else state.semantic_review,
                self.model._data.values(), self.workspace.effective_target_language() or "简体中文", ctx,
            )
            self.workspace.review_service.restore_review_snapshot(
                draft.get("audio_review", state.audio_review) if draft is not None else state.audio_review
            )
        finally:
            self.workspace.replacing_project_rows = False
        if draft is not None:
            self.workspace.dirty = draft.get("table_dirty", True) is True
            self.workspace.review_metadata_dirty = draft.get("review_metadata_dirty") is True
        self.workspace.project_context_loaded.emit(ctx)
        self.workspace.project_loaded.emit(str(file_path))
        if draft is not None:
            self.workspace.review_draft_recovered.emit(str(file_path))
        else:
            source_key = draft_path.stem.split("-", 1)[0]
            old_draft = next(draft_path.parent.glob(f"{source_key}-*.json"), None)
            if old_draft is not None:
                self.workspace.review_draft_stale.emit(str(old_draft))
        return LoadedProjectResult(
            file_path=str(file_path),
            video_path=resolved_video,
            context=ctx,
            row_count=self.model.rowCount(),
        )

    def export_all_layouts_to_dir(
        self,
        asr_data: ASRData,
        directory: Path,
        stem: str,
        *,
        skip_path: Optional[Path] = None,
    ) -> List[Path]:
        _check_translation_basis(asr_data)
        protected_paths = self.project_subtitle_paths()
        if skip_path is not None:
            protected_paths.add(skip_path.resolve())
        protected_keys = {os.path.normcase(os.path.realpath(p)) for p in protected_paths}
        media_path = self.resolve_media_path()
        style_str = get_subtitle_style(cfg.subtitle_style_name.value)
        written: List[Path] = []
        try:
            for layout_name in ("原文在上", "译文在上", "仅原文", "仅译文"):
                requested = directory / f"{stem}-{layout_name}.srt"
                if os.path.normcase(os.path.realpath(requested)) in protected_keys:
                    continue
                out_path = reserve_srt_output(requested, tuple(protected_paths))
                written.append(out_path)
                asr_data.save(str(out_path), ass_style=style_str, layout=layout_name)
        except BaseException:
            for out_path in reversed(written):
                for path in ASRData.output_files(out_path):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise
        for out_path in written:
            remember_media(str(out_path), media_path)
            remember_translation_project(out_path, self.workspace.subtitle_path, media_path)
        return written

    def save_project_subtitle(
        self,
        target_path: Optional[str] = None,
        *,
        freeze_all: bool = False,
        is_main_output: bool = True,
        default_language: Optional[str] = None,
        layout: Optional[str] = None,
        require_unchanged_source: bool = False,
        explicit_export: bool = False,
    ) -> SaveProjectResult:
        """Persist current subtitle table and `ProjectTranslationState` atomically."""
        resolved_target = target_path or self.resolve_save_target()
        if not resolved_target:
            raise ValueError("请先加载字幕文件")

        was_dirty = self.workspace.dirty
        subtitle_written = False
        snapshots = {}
        output_path = Path(resolved_target).resolve()
        old_draft_path = self._current_draft_path()

        def rollback_output() -> None:
            nonlocal subtitle_written
            if not snapshots:
                return
            errors = []
            for path, snapshot in snapshots.items():
                try:
                    restore_file(path, snapshot)
                except OSError as error:
                    errors.append(f"{path}: {error}")
            if errors:
                raise OSError("项目保存失败，部分文件无法恢复：" + "；".join(errors))
            subtitle_written = False
            if saving_source:
                self._loaded_subtitle_inputs = _subtitle_inputs(state_source)
            elif self._reviewed_output_inputs is not None and self._reviewed_output_inputs[0] == output_path:
                self._reviewed_output_inputs = _subtitle_inputs(resolved_target) if output_path.is_file() else None

        try:
            rows_by_id = {}
            for row in self.model._data.values():
                sid = row.get("segment_id")
                if not sid or sid in rows_by_id:
                    sid = row["segment_id"] = new_segment_id()
                rows_by_id[sid] = row
            asr_data = ASRData.from_json(self.model._data)
            resolved_layout = layout or self.delivery_layout
            task = self.workspace.task
            sub_cfg = getattr(task, "subtitle_config", None)
            publish_target = self.resolve_save_target(publish=True) if not require_unchanged_source else None
            publishing = bool(publish_target and Path(publish_target).resolve() == output_path)
            export_all = is_main_output and cfg.export_all_layouts.value and getattr(sub_cfg, "need_translate", False)
            if freeze_all or export_all or (
                not require_unchanged_source and resolved_layout != "仅原文" and output_path.suffix.lower() != ".json"
            ):
                _check_translation_basis(asr_data)
            _protect_raw_subtitle(resolved_target, asr_data, resolved_layout)
            style_str = get_subtitle_style(cfg.subtitle_style_name.value)
            media_path = self.resolve_media_path()
            state_source = self.workspace.subtitle_path or resolved_target
            canonical_source = Path(resolve_project_source(state_source, media_path)).resolve()
            saving_source = output_path == Path(state_source).resolve()
            proj_state, state_path = ProjectTranslationState.load(state_source, media_path)
            if self.workspace.state_snapshot is not None and self.workspace.state_snapshot != (
                state_path,
                proj_state.state_revision,
            ):
                raise StateConflictError("项目已被修改，请重新打开字幕并核对后保存")
            fallback_lang = default_language or self.workspace.effective_target_language()
            for seg in asr_data.segments:
                if freeze_all and seg.translated_text and not seg.translation_language:
                    seg.translation_language = fallback_lang
            proj_state.sync_from_segments(
                asr_data.segments,
                freeze_all=freeze_all,
                action="confirm_freeze" if freeze_all else "manual_save",
                prune_missing=is_main_output,
            )
            if any(seg.translated_text for seg in asr_data.segments):
                resolved_lang = proj_state.resolved_target_language(asr_data.segments) or fallback_lang
                if resolved_lang:
                    proj_state.target_language = resolved_lang
                    self.workspace.target_language = resolved_lang
            proj_state.agent_review_dismissals = self.workspace.persistent_review_dismissals
            proj_state.semantic_review = serialize_semantic_report(self.workspace.semantic_report)
            proj_state.audio_review = self.workspace.review_service.review_snapshot()
            is_working_copy = bool(
                self.workspace.batch_review_file_path
                or (publish_target and not publishing)
                or (not self.workspace.publish_output_path and not freeze_all
                    and is_main_output and getattr(task, "stage_for_review", False))
            )
            requested_path = Path(resolved_target)
            with proj_state.saving(state_path, on_rollback=rollback_output):
                if require_unchanged_source or is_main_output or publishing:
                    self.check_loaded_subtitle_inputs(state_source)
                self._check_reviewed_output_inputs(resolved_target)
                output_path = proj_state.prepare_subtitle_output(
                    requested_path, Path(state_source).resolve(), canonical_source, snapshots,
                    draft=is_working_copy, explicit_export=explicit_export,
                )
                saving_source = output_path == Path(state_source).resolve()
                resolved_target = str(output_path)
                gap_file = gap_store_path(resolved_target)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                snapshots[gap_file] = snapshot_file(gap_file)
                subtitle_written = True
                if resolved_target.lower().endswith(".ass"):
                    asr_data.to_ass(style_str, resolved_layout, resolved_target)
                else:
                    asr_data.save(resolved_target, ass_style=style_str, layout=resolved_layout)
                if not asr_data.segments or self.workspace.gap_records or gap_file.exists():
                    save_gap_store(resolved_target, self.workspace.gap_records, subtitles=asr_data.segments)
                if not saving_source and (require_unchanged_source or is_main_output or publishing):
                    self.check_loaded_subtitle_inputs(state_source)
                if (is_main_output or publishing) and output_path != canonical_source and canonical_source.is_file():
                    incomplete = (
                        (getattr(sub_cfg, "need_translate", False) or any(s.translated_text for s in asr_data.segments))
                        and (resolved_layout != "仅原文" or export_all)
                        and any(s.review_status != "ignored" and not (s.translated_text or "").strip()
                                for s in asr_data.segments)
                    )
                    proj_state.record_reviewed_subtitle(
                        canonical_source, output_path, [seg.segment_id for seg in asr_data.segments],
                        draft=is_working_copy or incomplete,
                    )
                if saving_source:
                    saved_source_inputs = _subtitle_inputs(state_source)

            self.workspace.state_snapshot = (state_path, proj_state.state_revision)
            if output_path != requested_path.absolute():
                if publishing:
                    self.workspace.publish_output_path = resolved_target
                if is_main_output and (not publishing or self.workspace.work_output_path == str(requested_path)):
                    self.workspace.work_output_path = resolved_target
            if saving_source:
                self._loaded_subtitle_inputs = saved_source_inputs
                self.workspace.output_status = ""
            elif output_path != canonical_source and (
                is_main_output or publishing
                or (self._reviewed_output_inputs is not None and self._reviewed_output_inputs[0] == output_path)
            ):
                self._reviewed_output_inputs = _subtitle_inputs(resolved_target)
            if (is_main_output or publishing) and output_path != canonical_source:
                self.workspace.output_status = proj_state.reviewed_subtitle.get("status", "")
            if publishing and not saving_source:
                # An automatically resolved video-side path may not have been
                # supplied on load. Keep it distinct when task.output_path changes.
                outputs = proj_state.recorded_outputs()
                if "draft" in outputs and "published" in outputs and outputs["published"][0] == output_path:
                    self.workspace.publish_output_path = resolved_target
                    if not self.workspace.work_output_path or Path(self.workspace.work_output_path).resolve() == output_path:
                        self.workspace.work_output_path = str(outputs["draft"][0])
            remember_media(resolved_target, media_path)
            remember_translation_project(resolved_target, state_source, media_path)
            for seg in asr_data.segments:
                row = rows_by_id[seg.segment_id]
                row["review_status"] = seg.review_status
                row["basis_text_hash"] = seg.basis_text_hash
                row["basis_status"] = seg.basis_status
                row["row_version"] = seg.row_version
                row["translation_language"] = seg.translation_language

            exported_count = 0
            if is_main_output and task is not None:
                task.output_path = resolved_target
                if sub_cfg is not None:
                    sub_cfg.subtitle_layout = resolved_layout
                    sub_cfg.subtitle_style = style_str
                if export_all:
                    written = self.export_all_layouts_to_dir(
                        asr_data,
                        Path(resolved_target).parent,
                        clean_subtitle_stem(
                            self.workspace.subtitle_path or resolved_target,
                            getattr(task, "video_path", None),
                        ),
                        skip_path=Path(resolved_target),
                    )
                    exported_count = len(written)
            if is_main_output:
                if self.workspace.pending_synthesis is not None:
                    self.workspace.pending_synthesis = (
                        self.workspace.pending_synthesis[0],
                        resolved_target,
                    )
                self.workspace.dirty = False
            if is_main_output or require_unchanged_source:
                self.workspace.review_metadata_dirty = False
                if old_draft_path is not None:
                    try:
                        old_draft_path.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("无法清除已保存的草稿 %s：%s", old_draft_path, exc)
                self.clear_review_drafts(state_path=state_path)
            self.workspace.sync_segment_index()
            return SaveProjectResult(
                target_path=resolved_target,
                subtitle_written=True,
                exported_layouts=exported_count,
            )
        except Exception as exc:
            if was_dirty or subtitle_written:
                self.workspace.dirty = True
            exc._subtitle_written = subtitle_written  # type: ignore[attr-defined]
            raise

    def save_review_state_only(self, target_path: Optional[str] = None) -> None:
        """Persist review dismissals and gap resolutions without rewriting the input subtitle file."""
        state_source = self.workspace.subtitle_path or target_path
        if not state_source:
            raise ValueError("请先加载字幕文件")
        media_path = self.resolve_media_path()
        proj_state, state_path = ProjectTranslationState.load(state_source, media_path)
        if self.workspace.state_snapshot is not None and self.workspace.state_snapshot != (
            state_path,
            proj_state.state_revision,
        ):
            raise StateConflictError("项目已被修改，请重新打开字幕并核对后保存")
        asr_data = ASRData.from_json(self.model._data) if self.model is not None and self.model._data else None
        if asr_data is not None and not proj_state.segments:
            proj_state.sync_from_segments(
                asr_data.segments,
                freeze_all=False,
                action="asr_review",
            )
        proj_state.agent_review_dismissals = self.workspace.persistent_review_dismissals
        proj_state.semantic_review = serialize_semantic_report(self.workspace.semantic_report)
        proj_state.audio_review = self.workspace.review_service.review_snapshot()
        reviewed_output = self._reviewed_output_inputs if not self.workspace.editing_source_subtitle else None
        review_path = reviewed_output[0] if reviewed_output is not None else state_source
        with proj_state.saving(state_path):
            self.check_loaded_subtitle_inputs(state_source)
            self._check_reviewed_output_inputs(review_path)
            if asr_data is not None and (
                self.workspace.gap_records or gap_store_path(review_path).exists()
            ):
                save_gap_store(review_path, self.workspace.gap_records, subtitles=asr_data.segments)
            saved_source_inputs = _subtitle_inputs(state_source)
            if reviewed_output is not None:
                self._reviewed_output_inputs = _subtitle_inputs(review_path)
        self.workspace.state_snapshot = (state_path, proj_state.state_revision)
        self._loaded_subtitle_inputs = saved_source_inputs
        self.workspace.review_metadata_dirty = False
        if self.workspace.dirty:
            try:
                if self.save_review_draft():
                    self.clear_review_drafts(keep_current=True, state_path=state_path)
            except (OSError, ValueError) as exc:
                logger.warning("更新审校状态后迁移草稿失败：%s", exc)
        else:
            self.clear_review_drafts(state_path=state_path)

    def export_subtitle_to_path(self, file_path: str) -> SaveProjectResult:
        """Save to a user-selected path, routing through project save if it matches project outputs."""
        resolved = Path(file_path).resolve()
        if resolved in self.project_subtitle_paths():
            main_path = self.resolve_save_target()
            return self.save_project_subtitle(
                file_path,
                freeze_all=False,
                is_main_output=bool(main_path and resolved == Path(main_path).resolve()),
                explicit_export=True,
            )
        asr_data = ASRData.from_json(self.model._data)
        layout = self.delivery_layout
        if layout != "仅原文" and resolved.suffix.lower() != ".json":
            _check_translation_basis(asr_data)
        _protect_raw_subtitle(file_path, asr_data, layout)
        if file_path.lower().endswith(".ass"):
            style_str = get_subtitle_style(cfg.subtitle_style_name.value)
            asr_data.to_ass(style_str, layout, file_path)
        else:
            asr_data.save(file_path, layout=layout)
        save_gap_store(file_path, self.workspace.gap_records, subtitles=asr_data.segments, detached=True)
        remember_media(file_path, self.resolve_media_path())
        return SaveProjectResult(target_path=file_path, subtitle_written=True)

    def link_media(self, media_path: str) -> LinkedMediaResult:
        """Associate an audio/video file with the active subtitle project and reconcile saved state."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            raise ValueError("请先加载字幕文件")
        if not media_path or not Path(media_path).is_file():
            raise ValueError("所选音视频文件不存在")

        self._confirm_project_switch()
        state, path = ProjectTranslationState.load(sub_path, media_path)
        snapshot = (path, state.state_revision)
        ctx, _ = ProjectTranslationContext.load(sub_path, media_path)
        restored_rows = None
        records = None
        project_changed = snapshot != self.workspace.state_snapshot
        if (
            project_changed
            and self.workspace.dirty
            and self.workspace.state_snapshot
            and path == self.workspace.state_snapshot[0]
        ):
            raise StateConflictError("项目状态已在其他窗口修改，请核对后再关联")
        if project_changed and state.segments:
            data = ASRData.from_json(self.model._data)
            recovery = state.restore_into_segments(data.segments, prefer_project_frozen=True)
            recheck_ignored_cues(data.segments)
            if recovery.ambiguous_indices:
                raise StateConflictError("字幕行与项目记录无法唯一匹配，请核对时间轴后再关联")
            restored_rows = data.to_json()
            if self.workspace.dirty and restored_rows != self.model._data:
                raise StateConflictError("关联此媒体会替换表格中的未保存修改，请先保存当前字幕")
            records = sync_gap_records(self.workspace.gap_records, data.segments)
        remember_media(sub_path, media_path)

        audio_changed = self.workspace.audition_media_path != media_path
        self.workspace.audition_media_path = media_path
        if (audio_changed or project_changed) and self.workspace.shadow_report is not None:
            self.workspace.set_shadow_report(None)
        if project_changed:
            was_dirty = self.workspace.dirty
            self.workspace.structural_edit_occurred.emit()
            self.workspace.dirty = was_dirty
        self.workspace.state_snapshot = snapshot
        if restored_rows is not None:
            self.workspace.gap_records = records or []
            self.model.update_all(restored_rows)
        self._set_translation_prompt(ctx, state)
        self.workspace.project_context_loaded.emit(ctx)
        self.workspace.relisten_cache_changed.emit()
        if audio_changed or project_changed:
            self.workspace.media_link_changed.emit()
        return LinkedMediaResult(
            media_path=media_path,
            context=ctx,
            project_changed=project_changed,
            restored_rows=restored_rows is not None,
        )

    def shadow_input_key(self):
        """Snapshot the project and input identities, including a post-translation ID binding."""
        sub = self.workspace.subtitle_path
        media = self.resolve_media_path(persist_to_workspace=False)
        path, *_ = project_evidence_path(sub, media)
        return (
            self.workspace.project_generation, sub, media, _evidence_stamp(path), audio_source_signature(sub, media),
        )

    @staticmethod
    def compute_shadow_verifier(
        subtitle_path: str,
        media_path: Optional[str],
        gap_records: Optional[List[dict]] = None,
    ) -> ShadowLoadResult:
        """Thread-safe static Shadow ASRVerifier load/compute without touching Qt objects."""
        if not subtitle_path:
            return ShadowLoadResult(report=None, has_reliable_evidence=False)
        evidence_path, *_ = project_evidence_path(subtitle_path, media_path)
        initial_stamp = _evidence_stamp(evidence_path)
        track = ASREvidenceTrack.load(evidence_path)
        if track is None or not track.is_reliable_word_timing():
            return ShadowLoadResult(report=None, has_reliable_evidence=False)
        report, _rep_path = load_project_shadow_verifier(subtitle_path, media_path)
        records = list(gap_records or ())
        if not records and Path(subtitle_path).is_file():
            records = list(load_gap_store(subtitle_path).get("records") or ())

        source = resolve_project_audio(subtitle_path, media_path)
        dialogue = source if source and source.audio_track == "bs_roformer" else None
        audio_signature = dialogue.signature() if dialogue else None
        same_audio = report is not None and report.telemetry.get("audio_source") == audio_signature
        same_policy = report is not None and report.telemetry.get("detector_policy_version") == DETECTOR_POLICY_VERSION
        # A report created before Qwen was installed has no independent readings.
        # Rebuild it once the local verifier becomes available.
        verifier = None
        if same_audio and same_policy and dialogue and not report.telemetry.get("secondary_available"):
            verifier = ASRVerifier()
            if verifier.dual_verifier.available:
                same_policy = False
        reuse = same_audio and same_policy and report.matches_track(track)
        if not reuse and same_audio and same_policy and any(cue.segment_id for cue in track.subtitle_projection.cues):
            report.rebind_segment_ids_from_track(track)
        matched = reuse or (same_audio and same_policy and report.matches_track(track))
        retry = bool(matched and dialogue and report.telemetry.get("secondary_pending"))
        if matched and not retry:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence,
                records,
                audio_hash=report.audio_hash,
            )
        else:
            previous = report
            reuse = False
            report = (verifier or ASRVerifier()).run_shadow(
                track,
                gap_records=records,
                run_secondary=bool(dialogue), targeted_only=True,
                retry_report=previous if retry else None,
                vocal_wav_path=dialogue.path if dialogue else None,
            )
            report.telemetry["audio_source"] = audio_signature
            if same_audio:
                report.preserve_unchanged_ids(previous)

        if not reuse:
            check_cancelled()
            try:
                # Serialize only publication with the translation commit. A late
                # scan must not replace the report already bound by that commit.
                state_path, *_ = project_state_path(subtitle_path, media_path)
                with project_file_lock(state_path):
                    check_cancelled()
                    current_path, *_ = project_evidence_path(subtitle_path, media_path)
                    if _evidence_stamp(current_path) != initial_stamp:
                        return ShadowLoadResult(report=None, has_reliable_evidence=False)
                    if dialogue and dialogue.signature() != audio_signature:
                        return ShadowLoadResult(report=None, has_reliable_evidence=False)
                    save_project_shadow_verifier(report, subtitle_path, media_path)
            except (OSError, StateConflictError) as exc:
                logger.debug("无法保存后台诊断缓存：%s", exc)

        return ShadowLoadResult(
            report=report,
            has_reliable_evidence=True,
            evidence_count=len(report.evidence),
        )

    def load_or_run_shadow_verifier(self) -> ShadowLoadResult:
        """Load persisted Shadow ASRVerifier report or run fast static read-only Shadow check."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            return ShadowLoadResult(report=None, has_reliable_evidence=False)
        media = self.resolve_media_path()
        result = self.compute_shadow_verifier(sub_path, media, list(self.workspace.gap_records or ()))
        if result.has_reliable_evidence and result.report is not None:
            self.workspace.set_shadow_report(result.report)
        return result
