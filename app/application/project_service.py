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
from pathlib import Path
from typing import Any, List, Optional, Set

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.bk_asr.asr_verifier import (
    ASRVerifier,
    deduplicate_against_gap_review,
    load_project_shadow_verifier,
    save_project_shadow_verifier,
)
from app.core.bk_asr.gap_review import (
    gap_store_path,
    load_gap_store,
    save_gap_store,
    sync_gap_records,
)
from app.core.subtitle_media import find_media, remember_media
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.subtitle_cleaner import recheck_ignored_cues
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    load_review_subtitle,
    remember_translation_project,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import clean_subtitle_stem
from app.core.utils.get_subtitle_style import get_subtitle_style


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


class ProjectService:
    """Single project I/O and persistence coordinator bound to `SubtitleWorkspace`."""

    def __init__(self, workspace: SubtitleWorkspace):
        self.workspace = workspace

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

    def resolve_save_target(self) -> Optional[str]:
        task = self.workspace.task
        pending = self.workspace.pending_synthesis
        sub_path = self.workspace.subtitle_path
        task_video = getattr(task, "video_path", None)
        task_output = getattr(task, "output_path", None)
        task_need_next = bool(getattr(task, "need_next_task", False))
        video_path = pending[0] if pending else task_video
        if pending or (task_need_next and video_path):
            base_stem = clean_subtitle_stem(sub_path or video_path, video_path)
            if cfg.soft_subtitle.value:
                return str(Path(video_path).parent / f"{base_stem}.srt")
            if task_output and str(task_output).lower().endswith(".ass"):
                return task_output
            parent = Path(sub_path).parent if sub_path else Path(video_path).parent
            return str(parent / f"{base_stem}.ass")
        if task_output:
            return task_output
        return sub_path

    def project_subtitle_paths(self) -> Set[Path]:
        pending = self.workspace.pending_synthesis
        paths = (
            self.workspace.subtitle_path,
            self.resolve_save_target(),
            getattr(self.workspace.task, "output_path", None),
            pending[1] if pending else None,
        )
        return {Path(p).resolve() for p in paths if p}

    def load_subtitle_project(
        self,
        file_path: str,
        *,
        layout: Optional[str] = None,
        task: Any = None,
        video_path: Optional[str] = None,
    ) -> LoadedProjectResult:
        """Load subtitle file, gap records, translation state, and context into `SubtitleWorkspace`."""
        from app.view.task_creation_interface import _load_recent_tasks

        resolved_video = video_path if (video_path and Path(video_path).is_file()) else getattr(task, "video_path", None)
        if not resolved_video or not Path(resolved_video).is_file():
            resolved_video = find_media(file_path, _load_recent_tasks)
        raw_disk_data = ASRData.from_subtitle_file(file_path, layout=layout, include_ignored=True)
        disk_has_translations = any(
            bool((seg.translated_text or "").strip()) for seg in raw_disk_data.segments
        )
        source_layout = "原文在上" if disk_has_translations else "仅原文"
        ctx, _ = ProjectTranslationContext.load(str(file_path), resolved_video)
        data, records, state, state_path = load_review_subtitle(
            file_path, layout=layout, video_path=resolved_video
        )

        self.workspace.audition_media_path = resolved_video
        self.workspace.source_subtitle_layout = source_layout
        self.workspace.pending_synthesis = None
        self.workspace.structural_edit_occurred.emit()
        self.workspace.dirty = False
        self.workspace.subtitle_path = file_path
        self.workspace.task = task
        self.workspace.state_snapshot = (state_path, state.state_revision)
        self.workspace.custom_prompt_text = (
            ctx.compile_prompt_text() if ctx.exists_on_disk else cfg.custom_prompt_text.value
        )
        self.workspace.reset_review_ephemera(
            gap_records=records, dismissed_ids=state.agent_review_dismissals
        )
        self.model.update_all(data.to_json())
        self.workspace.project_context_loaded.emit(ctx)
        self.workspace.project_loaded.emit(str(file_path))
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
        protected_paths = self.project_subtitle_paths()
        if skip_path is not None:
            protected_paths.add(skip_path.resolve())
        media_path = self.resolve_media_path()
        style_str = get_subtitle_style(cfg.subtitle_style_name.value)
        written: List[Path] = []
        for layout_name in ("原文在上", "译文在上", "仅原文", "仅译文"):
            out_path = directory / f"{stem}-{layout_name}.srt"
            if out_path.resolve() in protected_paths:
                continue
            asr_data.save(str(out_path), ass_style=style_str, layout=layout_name)
            remember_media(str(out_path), media_path)
            remember_translation_project(out_path, self.workspace.subtitle_path, media_path)
            written.append(out_path)
        return written

    def save_project_subtitle(
        self,
        target_path: Optional[str] = None,
        *,
        freeze_all: bool = False,
        is_main_output: bool = True,
        default_language: Optional[str] = None,
        layout: Optional[str] = None,
    ) -> SaveProjectResult:
        """Persist current subtitle table and `ProjectTranslationState` atomically."""
        resolved_target = target_path or self.resolve_save_target()
        if not resolved_target:
            raise ValueError("请先加载字幕文件")

        subtitle_written = False
        try:
            rows_by_id = {}
            for row in self.model._data.values():
                sid = row.get("segment_id")
                if not sid or sid in rows_by_id:
                    sid = row["segment_id"] = new_segment_id()
                rows_by_id[sid] = row
            asr_data = ASRData.from_json(self.model._data)
            resolved_layout = layout or cfg.subtitle_layout.value
            style_str = get_subtitle_style(cfg.subtitle_style_name.value)
            media_path = self.resolve_media_path()
            state_source = self.workspace.subtitle_path or resolved_target
            proj_state, state_path = ProjectTranslationState.load(state_source, media_path)
            if self.workspace.state_snapshot is not None and self.workspace.state_snapshot != (
                state_path,
                proj_state.state_revision,
            ):
                raise StateConflictError("项目已被修改，请重新打开字幕并核对后保存")
            fallback_lang = default_language or cfg.target_language.value.value
            for seg in asr_data.segments:
                if freeze_all and seg.translated_text and not seg.translation_language:
                    seg.translation_language = fallback_lang
            proj_state.sync_from_segments(
                asr_data.segments,
                freeze_all=freeze_all,
                action="confirm_freeze" if freeze_all else "manual_save",
            )
            proj_state.agent_review_dismissals = self.workspace.persistent_review_dismissals
            with proj_state.saving(state_path):
                if resolved_target.lower().endswith(".ass"):
                    asr_data.to_ass(style_str, resolved_layout, resolved_target)
                else:
                    asr_data.save(resolved_target, ass_style=style_str, layout=resolved_layout)
                subtitle_written = True
                if not asr_data.segments or self.workspace.gap_records or gap_store_path(resolved_target).exists():
                    save_gap_store(resolved_target, self.workspace.gap_records, subtitles=asr_data.segments)
                remember_media(resolved_target, media_path)
                remember_translation_project(resolved_target, state_source, media_path)

            self.workspace.state_snapshot = (state_path, proj_state.state_revision)
            for seg in asr_data.segments:
                row = rows_by_id[seg.segment_id]
                row["review_status"] = seg.review_status
                row["basis_text_hash"] = seg.basis_text_hash
                row["basis_status"] = seg.basis_status
                row["row_version"] = seg.row_version
                row["translation_language"] = seg.translation_language

            exported_count = 0
            task = self.workspace.task
            if is_main_output and task is not None:
                task.output_path = resolved_target
                sub_cfg = getattr(task, "subtitle_config", None)
                if sub_cfg is not None:
                    sub_cfg.subtitle_layout = resolved_layout
                    sub_cfg.subtitle_style = style_str
                if cfg.export_all_layouts.value and sub_cfg is not None and getattr(sub_cfg, "need_translate", False):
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
            self.workspace.sync_segment_index()
            return SaveProjectResult(
                target_path=resolved_target,
                subtitle_written=True,
                exported_layouts=exported_count,
            )
        except Exception as exc:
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
        if asr_data is not None:
            proj_state.sync_from_segments(
                asr_data.segments,
                freeze_all=False,
                action="asr_review",
            )
        proj_state.agent_review_dismissals = self.workspace.persistent_review_dismissals
        with proj_state.saving(state_path):
            if asr_data is not None and (
                self.workspace.gap_records or gap_store_path(state_source).exists()
            ):
                save_gap_store(state_source, self.workspace.gap_records, subtitles=asr_data.segments)
        self.workspace.state_snapshot = (state_path, proj_state.state_revision)

    def export_subtitle_to_path(self, file_path: str) -> SaveProjectResult:
        """Save to a user-selected path, routing through project save if it matches project outputs."""
        resolved = Path(file_path).resolve()
        if resolved in self.project_subtitle_paths():
            main_path = self.resolve_save_target()
            return self.save_project_subtitle(
                file_path,
                freeze_all=False,
                is_main_output=bool(main_path and resolved == Path(main_path).resolve()),
            )
        asr_data = ASRData.from_json(self.model._data)
        layout = cfg.subtitle_layout.value
        if file_path.lower().endswith(".ass"):
            style_str = get_subtitle_style(cfg.subtitle_style_name.value)
            asr_data.to_ass(style_str, layout, file_path)
        else:
            asr_data.save(file_path, layout=layout)
        if not asr_data.segments or self.workspace.gap_records or gap_store_path(file_path).exists():
            save_gap_store(file_path, self.workspace.gap_records, subtitles=asr_data.segments)
        remember_media(file_path, self.resolve_media_path())
        return SaveProjectResult(target_path=file_path, subtitle_written=True)

    def link_media(self, media_path: str) -> LinkedMediaResult:
        """Associate an audio/video file with the active subtitle project and reconcile saved state."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            raise ValueError("请先加载字幕文件")
        if not media_path or not Path(media_path).is_file():
            raise ValueError("所选音视频文件不存在")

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

        self.workspace.audition_media_path = media_path
        if project_changed:
            was_dirty = self.workspace.dirty
            self.workspace.structural_edit_occurred.emit()
            self.workspace.dirty = was_dirty
        self.workspace.state_snapshot = snapshot
        if restored_rows is not None:
            self.workspace.gap_records = records or []
            self.model.update_all(restored_rows)
        self.workspace.custom_prompt_text = (
            ctx.compile_prompt_text() if ctx.exists_on_disk else cfg.custom_prompt_text.value
        )
        self.workspace.project_context_loaded.emit(ctx)
        return LinkedMediaResult(
            media_path=media_path,
            context=ctx,
            project_changed=project_changed,
            restored_rows=restored_rows is not None,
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
        report, _rep_path = load_project_shadow_verifier(subtitle_path, media_path)
        records = list(gap_records or ())
        if not records and Path(subtitle_path).is_file():
            records = list(load_gap_store(subtitle_path).get("records") or ())

        track, _ev_path = load_project_evidence(subtitle_path, media_path)
        if track is None or not track.is_reliable_word_timing():
            return ShadowLoadResult(report=None, has_reliable_evidence=False)

        if report is None or not report.matches_track(track):
            report = ASRVerifier().run_shadow(
                track,
                gap_records=records,
                run_secondary=False,
            )
            try:
                if report.telemetry.get("missing_speech_checked"):
                    save_project_shadow_verifier(report, subtitle_path, media_path)
            except OSError:
                pass
        else:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence,
                records,
                audio_hash=report.audio_hash,
            )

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
