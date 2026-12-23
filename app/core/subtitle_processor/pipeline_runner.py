# -*- coding: utf-8 -*-
"""Pure-Python subtitle stage pipeline runner (Split -> Optimize -> Translate -> Evidence bind -> Save).

Responsibilities:
- Orchestrate subtitle processing stages, resume checkpoints, DP-segmented skip protection,
  project state/evidence binding, and output persistence without any Qt / QThread dependency.

Non-responsibilities:
- Qt widgets, QThread lifecycle, InfoBar notifications, or altering frozen Translation Core v2.2.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import datetime
import hashlib
from itertools import groupby
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.core.bk_asr.asr_data import ASRData, reserve_srt_output
from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.bk_asr.asr_verifier import (
    load_project_shadow_verifier,
    save_project_shadow_verifier,
)
from app.core.bk_asr.segmentation_router import should_skip_llm_split_for_dp
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_media import remember_media
from app.core.subtitle_processor.auto_glossary import build_auto_glossary, build_auto_glossary_prompt
from app.core.subtitle_processor.errors import (
    RowFailure,
    SubtitleProcessError,
    stage_display_name,
)
from app.core.subtitle_processor.optimize import SubtitleOptimizer, is_optimize_protected
from app.core.subtitle_processor.segment_identity import ensure_segment_ids
from app.core.subtitle_processor.split import SubtitleSplitter
from app.core.subtitle_processor.subtitle_cleaner import (
    classify_for_translation,
    clean_repeated_cues,
)
from app.core.subtitle_processor.term_rules import (
    filter_auto_glossary_prompt_block,
    parse_auto_glossary_prompt_block,
)
from app.core.subtitle_processor.translate import TranslatorFactory, TranslatorType
from app.core.subtitle_processor.translation_alignment import apply_sequence_risk_notes
from app.core.subtitle_processor.translation_context import (
    ProjectTranslationContext,
    normalize_glossary_language,
    with_auto_glossary,
)
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    remember_translation_project,
    resolve_project_source,
)
from app.core.task_factory import clean_subtitle_stem
from app.core.utils.atomic_io import restore_file
from app.core.utils.cancellation import check_cancelled, current_cancel_event
from app.core.utils.logger import setup_logger
from app.core.utils.performance import measure_stage

logger = setup_logger("subtitle_pipeline_runner")


def _input_digest(path: Path) -> Optional[bytes]:
    try:
        return hashlib.sha256(path.read_bytes()).digest()
    except FileNotFoundError:
        return None


def _norm_resolved_path(path: Any) -> str:
    try:
        return str(Path(path).resolve()).casefold()
    except OSError:
        return str(Path(path)).casefold()


@dataclass
class SubtitleStageCheckpoint:
    stage: str
    path: str
    config: SubtitleConfig
    source_rows: tuple
    skipped: list
    auto_skip: bool
    input_digests: Optional[Dict[Path, Optional[bytes]]] = None

    @staticmethod
    def row_signature(data):
        return tuple(
            (key, row["start_time"], row["end_time"], row["original_subtitle"])
            for key, row in data.items()
        )

    def matches(self, task, config=None):
        return (
            self.path == task.subtitle_path
            and self.config == (config or task.subtitle_config)
            and task.subtitle_data is not None
            and self.source_rows == self.row_signature(task.subtitle_data)
        )


@dataclass
class PipelineDeps:
    """Injectable stage factories so both headless callers and Qt threads stay decoupled & testable."""

    splitter_cls: Any = SubtitleSplitter
    optimizer_cls: Any = SubtitleOptimizer
    translator_factory: Any = TranslatorFactory
    remember_media_fn: Callable[..., Any] = remember_media
    setup_api_config_fn: Optional[Callable[[], SubtitleConfig]] = None
    hallucination_enabled: Optional[bool] = None


@dataclass
class PipelineCallbacks:
    """Pure Python callbacks used by UI threads or CLI runners to observe stage progress."""

    on_progress: Optional[Callable[[int, str], None]] = None
    on_begin_stage: Optional[Callable[[ASRData, str], None]] = None
    on_stage_progress: Optional[Callable[[int, int, str], None]] = None
    on_row_callback: Optional[Callable[..., None]] = None
    on_update_all: Optional[Callable[[dict], None]] = None
    on_processor_created: Optional[Callable[[Any], None]] = None
    on_checkpoint: Optional[Callable[[Optional[SubtitleStageCheckpoint]], None]] = None
    on_stage_count: Optional[Callable[[int], None]] = None
    on_switching_language: Optional[Callable[[bool], None]] = None
    on_state_saved: Optional[Callable[[Tuple[Path, int]], None]] = None


@dataclass
class PipelineRunResult:
    video_path: Optional[str]
    output_path: str
    asr_data: ASRData
    saved_state_snapshot: Optional[Tuple[Path, int]] = None
    skipped_items: List[dict] = field(default_factory=list)
    untranslated_rows: List[str] = field(default_factory=list)
    auto_glossary_prompt: str = ""
    context_updated: bool = False


class SubtitlePipelineRunner:
    """Headless, pure-Python orchestrator for subtitle split/optimize/translate/save stages."""

    def __init__(
        self,
        *,
        deps: Optional[PipelineDeps] = None,
        callbacks: Optional[PipelineCallbacks] = None,
    ):
        self.deps = deps or PipelineDeps()
        self.callbacks = callbacks or PipelineCallbacks()

    def _emit_progress(self, pct: int, msg: str) -> None:
        if self.callbacks.on_progress is not None:
            self.callbacks.on_progress(int(pct), str(msg))

    def _emit_update_all(self, data: dict) -> None:
        if self.callbacks.on_update_all is not None:
            self.callbacks.on_update_all(data)

    def _begin_stage(self, asr_data: ASRData, status: str) -> None:
        if self.callbacks.on_begin_stage is not None:
            self.callbacks.on_begin_stage(asr_data, status)

    def _set_checkpoint(self, checkpoint: Optional[SubtitleStageCheckpoint]) -> None:
        if self.callbacks.on_checkpoint is not None:
            self.callbacks.on_checkpoint(checkpoint)

    def _stage_skips(self, task: SubtitleTask, processor: Any, data: ASRData, stage: str, automatic: bool) -> list:
        rows = [
            item.to_dict() if hasattr(item, "to_dict") else dict(item)
            for item in (getattr(processor, "skipped_rows", ()) or ())
        ]
        failed_keys = {item["row_key"] for item in rows}
        explicit = task.skip_optimize_keys if stage == "optimize" else task.skip_translate_keys
        target_lang = str(getattr(task.subtitle_config, "target_language", "") or "").strip()
        eligible = set()
        for i, seg in enumerate(data, 1):
            if seg.review_status == "ignored":
                continue
            if stage == "optimize" and is_optimize_protected(seg):
                continue
            if stage == "translate" and seg.review_status == "frozen":
                if (seg.translated_text or "").strip() and (
                    not target_lang or not seg.translation_language or seg.translation_language == target_lang
                ):
                    continue
            eligible.add(str(i))
        if automatic and eligible and eligible <= failed_keys and failed_keys.difference(explicit):
            raise SubtitleProcessError(
                f"{stage_display_name(stage)}全部失败：{rows[0]['reason']}",
                stage=stage,
                failed_rows=[RowFailure(**item) for item in rows],
                suggestion="请检查服务后继续，也可选择跳过失败行并继续。",
            )
        return rows

    def run(
        self,
        task: SubtitleTask,
        *,
        checkpoint: Optional[SubtitleStageCheckpoint] = None,
        custom_prompt_text: Optional[str] = None,
        state_snapshot: Optional[Tuple[Path, int]] = None,
        project_media_path: Optional[str] = None,
    ) -> PipelineRunResult:
        """Execute subtitle pipeline synchronously; raises `TaskCancelled` or domain errors on failure."""
        current_stage = "init"
        requested_config = deepcopy(task.subtitle_config)
        if custom_prompt_text is not None:
            requested_config.custom_prompt_text = custom_prompt_text
        resume = checkpoint if checkpoint and checkpoint.matches(task, requested_config) else None
        self._set_checkpoint(resume)
        skipped_items = list(resume.skipped) if resume else []
        created_processors: List[Any] = []
        media_path = project_media_path if project_media_path is not None else task.video_path
        switching_language = False

        try:
            logger.info("\n===========字幕处理任务开始===========")
            logger.info("时间：%s", datetime.datetime.now())

            subtitle_path = task.subtitle_path
            assert subtitle_path is not None, "字幕文件路径为空"
            source = Path(subtitle_path).resolve()
            raw_source = Path(resolve_project_source(subtitle_path, media_path)).resolve()
            inputs = {source, raw_source}
            layout_path = Path(str(source) + ".layout.json")
            if source.suffix.lower() == ".srt":
                inputs.add(layout_path)
            input_digests = {path: _input_digest(path) for path in inputs}
            if resume and resume.input_digests is not None and resume.input_digests != input_digests:
                raise StateConflictError("源字幕已被修改，请重新打开字幕并核对后再处理")

            def check_inputs(*, written: Optional[Path] = None) -> None:
                # An intentional in-place save replaces the input and its layout together.
                replaced = {source, layout_path} if written == source else set()
                if (Path(subtitle_path).resolve() != source
                        or Path(resolve_project_source(subtitle_path, media_path)).resolve() != raw_source
                        or any(_input_digest(path) != input_digests[path] for path in inputs - replaced)):
                    raise StateConflictError("处理期间源字幕已被修改，请重新打开字幕并核对后再处理")

            output_name = clean_subtitle_stem(subtitle_path, task.video_path)

            subtitle_config = task.subtitle_config
            need_split = subtitle_config.need_split and resume is None
            service = subtitle_config.translator_service or TranslatorServiceEnum.OPENAI
            llm_translation = subtitle_config.need_translate and service == TranslatorServiceEnum.OPENAI
            need_optimize = (
                subtitle_config.need_optimize
                and not llm_translation
                and not (resume and resume.stage == "translate")
            )

            asr_data = (
                ASRData.from_json(task.subtitle_data)
                if task.subtitle_data is not None
                else ASRData.from_subtitle_file(subtitle_path, include_ignored=True)
            )
            if not asr_data.segments:
                raise ValueError("字幕文件中没有有效字幕")

            project_evidence_track, _pre_ev_path = load_project_evidence(subtitle_path, media_path)
            if need_split and should_skip_llm_split_for_dp(project_evidence_track, asr_data.segments):
                logger.info(
                    "当前字幕已由 DP 实验后端 (%s) 完成全局分句，自动跳过 LLM split.py 再次自动分句",
                    project_evidence_track.subtitle_projection.projection_version,
                )
                need_split = False

            project_state, state_path = ProjectTranslationState.load(subtitle_path, media_path)
            if state_snapshot is not None and state_snapshot != (state_path, project_state.state_revision):
                raise StateConflictError("项目已更改，请重新打开字幕并核对后处理")
            if task.subtitle_data is None:
                project_state.restore_into_segments(asr_data.segments)
            else:
                ensure_segment_ids(asr_data.segments)

            protected_ids = {
                sid
                for sid, record in project_state.segments.items()
                if any(
                    track.get("review_status") == "frozen"
                    or track.get("edit_origin") in ("user_edited", "user_requested")
                    for track in (record, *(record.get("other_translations") or {}).values())
                )
            }
            if subtitle_config.need_translate:
                previous_language = project_state.resolved_target_language(asr_data.segments)
                target = getattr(subtitle_config.target_language, "value", subtitle_config.target_language)
                if previous_language and target and previous_language != target:
                    project_state.auto_glossary_prompt = ""
                    project_state.auto_glossary_fingerprint = ""
                switching_language = any(
                    seg.translated_text
                    and seg.translation_language
                    and seg.translation_language != subtitle_config.target_language
                    for seg in asr_data.segments
                )
                if self.callbacks.on_switching_language is not None:
                    self.callbacks.on_switching_language(switching_language)
                project_state.prepare_language(asr_data.segments, subtitle_config.target_language)

            target_lang_key = normalize_glossary_language(subtitle_config.target_language) or "简体中文"
            project_ctx, _ctx_path = ProjectTranslationContext.load(subtitle_path, media_path)
            context_updated = False
            # One-time migration of legacy translation_state.auto_glossary_prompt into structured context
            if (
                subtitle_config.need_translate
                and project_state.auto_glossary_prompt
                and target_lang_key not in project_ctx.migrated_legacy_auto_glossary_langs
            ):
                legacy_entries = parse_auto_glossary_prompt_block(project_state.auto_glossary_prompt)
                project_ctx, migrated_added = ProjectTranslationContext.merge_auto_glossary_on_disk(
                    subtitle_path,
                    media_path,
                    target_lang_key,
                    legacy_entries,
                    mark_legacy_migrated=True,
                )
                if migrated_added:
                    context_updated = True
                project_state.auto_glossary_prompt = filter_auto_glossary_prompt_block(
                    project_state.auto_glossary_prompt,
                    rejected_sources=project_ctx.rejected_glossary_sources(target_lang_key),
                    verified_sources={e.source for e in project_ctx.verified_glossary(target_lang_key)},
                    dnt_rules=project_ctx.active_do_not_translate(),
                )

            dnt_rules = project_ctx.active_do_not_translate() if project_ctx.has_context else []
            glossary_version = project_ctx.global_context_version(target_lang_key)

            if self.deps.hallucination_enabled is not None:
                clean_hallucinations = bool(self.deps.hallucination_enabled)
            else:
                from app.common.config import cfg

                clean_hallucinations = bool(cfg.hallucination_enabled.value)
            if not resume and clean_hallucinations:
                asr_data = ASRData(clean_repeated_cues(asr_data.segments, protected_ids))
            if subtitle_config.need_translate:
                classify_for_translation(
                    asr_data.segments,
                    subtitle_config.skip_nonverbal_translation,
                    subtitle_config.target_language,
                    word_timed=need_split and asr_data.is_word_timestamp(),
                )
            elif not subtitle_config.skip_nonverbal_translation:
                classify_for_translation(asr_data.segments, False, None)

            # 1. Word-level split prep
            split_groups = []
            if need_split:
                def preserve_boundary(seg):
                    return (
                        seg.segment_id in protected_ids
                        or seg.review_status in ("ignored", "frozen")
                        or seg.edit_origin in ("user_edited", "user_requested")
                    )

                for preserve, group in groupby(asr_data.segments, key=preserve_boundary):
                    part = ASRData(list(group))
                    if not preserve and not part.is_word_timestamp():
                        part.split_to_word_segments()
                    split_groups.append((not preserve and part.is_word_timestamp(), part))

            need_split = any(should_split for should_split, _part in split_groups)
            has_targets = any(seg.review_status != "ignored" for seg in asr_data)
            need_optimize = need_optimize and has_targets
            need_translate = subtitle_config.need_translate and has_targets
            stage_count = max(1, sum(map(bool, (need_split, need_optimize, need_translate))))
            if self.callbacks.on_stage_count is not None:
                self.callbacks.on_stage_count(stage_count)

            if need_optimize or need_split or (need_translate and llm_translation):
                self._emit_progress(0, "正在检查 API 配置")
                if self.deps.setup_api_config_fn is not None:
                    subtitle_config = self.deps.setup_api_config_fn()
                check_cancelled()

            # 2. Split stage
            if need_split:
                current_stage = "split"
                self._begin_stage(asr_data, "正在断句")
                logger.info("正在字幕断句...")
                splitter = self.deps.splitter_cls(
                    thread_num=subtitle_config.thread_num,
                    model=subtitle_config.llm_model,
                    temperature=0.3,
                    timeout=60,
                    retry_times=1,
                    split_type=subtitle_config.split_type,
                    progress_callback=self.callbacks.on_stage_progress,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                    use_cache=subtitle_config.use_cache,
                    base_url=subtitle_config.base_url,
                    api_key=subtitle_config.api_key,
                )
                if self.callbacks.on_processor_created is not None:
                    self.callbacks.on_processor_created(splitter)
                created_processors.append(splitter)
                check_cancelled()
                with measure_stage(logger, "subtitle_split"):
                    segments = []
                    for should_split, part in split_groups:
                        check_cancelled()
                        result = splitter.split_subtitle(part) if should_split else part
                        segments.extend(result.segments)
                    asr_data = ASRData(segments)
                check_cancelled()
                if clean_hallucinations:
                    asr_data = ASRData(clean_repeated_cues(asr_data.segments, protected_ids))
                if subtitle_config.need_translate:
                    classify_for_translation(
                        asr_data.segments,
                        subtitle_config.skip_nonverbal_translation,
                        subtitle_config.target_language,
                    )
                has_targets = any(seg.review_status != "ignored" for seg in asr_data)
                need_translate = need_translate and has_targets
                need_optimize = need_optimize and has_targets

            if (need_translate and not resume and media_path and not switching_language
                    and any(seg.end_time - seg.start_time >= 10000 for seg in asr_data.segments)):
                from app.core.bk_asr.audio_clips import resolve_project_audio
                from app.core.bk_asr.cue_splitter import split_before_translation
                from app.core.bk_asr.qwen_runner import preferred_qwen_dir
                from app.config import MODEL_PATH

                audio = resolve_project_audio(subtitle_path, media_path)
                if audio and preferred_qwen_dir(MODEL_PATH) is not None:
                    with measure_stage(logger, "subtitle_long_cue_check"):
                        checked = split_before_translation(
                            asr_data.segments, audio.path,
                            protected_ids | set(project_state.segments),
                            logger=logger, progress=self._emit_progress,
                        )
                    if len(checked) != len(asr_data.segments):
                        asr_data = ASRData(checked)
                        classify_for_translation(
                            asr_data.segments, subtitle_config.skip_nonverbal_translation,
                            subtitle_config.target_language,
                        )

            ensure_segment_ids(asr_data.segments)
            evidence_source_texts = {}
            if project_evidence_track is not None:
                evidence_source_texts = {
                    seg.segment_id: (
                        project_state.segments.get(seg.segment_id, {}).get("original_asr_text")
                        or seg.text
                    )
                    for seg in asr_data.segments
                }
            if not switching_language:
                self._emit_update_all(asr_data.to_json())

            # 3. Optimize stage
            if project_ctx.has_context:
                custom_prompt = project_ctx.compile_prompt_text(target_lang_key)
            else:
                custom_prompt = requested_config.custom_prompt_text
            if custom_prompt_text:
                custom_prompt = custom_prompt_text
            automatic = bool(task.need_next_task and task.video_path and not task.skip_failed_rows)
            skip_failed_rows = bool(automatic or task.skip_failed_rows or (resume and resume.auto_skip))

            if need_optimize:
                current_stage = "optimize"
                self._set_checkpoint(
                    SubtitleStageCheckpoint(
                        current_stage,
                        subtitle_path,
                        requested_config,
                        SubtitleStageCheckpoint.row_signature(asr_data.to_json()),
                        [],
                        skip_failed_rows,
                        input_digests,
                    )
                )
                self._begin_stage(asr_data, "正在校正字幕")
                logger.info("正在优化字幕...")
                opt_cb = (
                    (lambda result: self.callbacks.on_row_callback(result, publish=False))
                    if self.callbacks.on_row_callback is not None
                    else None
                )
                opt_kwargs: Dict[str, Any] = dict(
                    custom_prompt=custom_prompt,
                    model=subtitle_config.llm_model,
                    batch_num=subtitle_config.batch_size,
                    thread_num=subtitle_config.thread_num,
                    update_callback=opt_cb,
                    skip_keys=getattr(task, "skip_optimize_keys", ()),
                    skip_failed=skip_failed_rows,
                    use_cache=subtitle_config.use_cache,
                    base_url=subtitle_config.base_url,
                    api_key=subtitle_config.api_key,
                )
                if dnt_rules:
                    opt_kwargs["do_not_translate_rules"] = dnt_rules
                optimizer = self.deps.optimizer_cls(**opt_kwargs)
                if self.callbacks.on_processor_created is not None:
                    self.callbacks.on_processor_created(optimizer)
                created_processors.append(optimizer)
                check_cancelled()
                with measure_stage(logger, "subtitle_optimization") as timing:
                    asr_data = optimizer.optimize_subtitle(asr_data)
                    check_cancelled()
                    timing["skipped_rows"] = len(getattr(optimizer, "skipped_rows", ()) or ())
                    skipped_items.extend(
                        self._stage_skips(task, optimizer, asr_data, current_stage, automatic)
                    )
                if not switching_language:
                    self._emit_update_all(asr_data.to_json())

            # 4. Translate stage (delegates cleanly to frozen Translation Core v2.2)
            translator_map = {
                TranslatorServiceEnum.OPENAI: TranslatorType.OPENAI,
                TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
                TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
            }
            if need_translate:
                current_stage = "translate"
                self._set_checkpoint(
                    SubtitleStageCheckpoint(
                        current_stage,
                        subtitle_path,
                        requested_config,
                        SubtitleStageCheckpoint.row_signature(asr_data.to_json()),
                        list(skipped_items),
                        skip_failed_rows,
                        input_digests,
                    )
                )
                self._begin_stage(asr_data, "正在翻译字幕")
                logger.info("正在翻译字幕...")
                project_hint = "\n".join(
                    p
                    for p in (
                        subtitle_path,
                        media_path or "",
                        project_ctx.project_label if project_ctx.has_context else "",
                    )
                    if p
                )
                glossary_enabled = bool(project_ctx.glossary_enabled) if project_ctx.has_context else True
                auto_glossary_enabled = (
                    bool(project_ctx.auto_glossary_enabled) if project_ctx.has_context else True
                )
                extraction_prompt_override = (
                    project_ctx.auto_glossary_prompt_override if project_ctx.has_context else ""
                )
                rejected_sources = (
                    project_ctx.rejected_glossary_sources(target_lang_key)
                    if project_ctx.has_context
                    else set()
                )
                verified_entries = (
                    project_ctx.verified_glossary(target_lang_key)
                    if project_ctx.has_context
                    else []
                )
                verified_sources = {e.source for e in verified_entries}

                compiled_project_prompts = (
                    {
                        project_ctx.compile_prompt_text(target_lang_key).strip(),
                        project_ctx.compile_prompt_text().strip(),
                        project_ctx.compile_base_prompt_text().strip(),
                    }
                    if project_ctx.has_context
                    else set()
                )
                has_external_prompt_override = bool(
                    (custom_prompt_text or "").strip()
                    and (custom_prompt_text or "").strip() not in compiled_project_prompts
                )
                effective_custom_prompt = (
                    project_ctx.compile_base_prompt_text()
                    if project_ctx.has_context and not has_external_prompt_override else custom_prompt
                )

                if llm_translation and glossary_enabled and auto_glossary_enabled:
                    active_texts = [
                        seg.text for seg in asr_data.segments
                        if seg.review_status != "ignored" and (seg.text or "").strip()
                    ]
                    self._emit_progress(2, "正在预提取全片人名与术语以保持译名一致…")
                    existing_ref = (
                        project_ctx.compile_prompt_text(target_lang_key)
                        if project_ctx.has_context
                        else (custom_prompt or "")
                    )
                    build_kwargs: Dict[str, Any] = dict(
                        target_language=target_lang_key,
                        existing_prompt=existing_ref,
                        model=subtitle_config.llm_model,
                        base_url=subtitle_config.base_url,
                        api_key=subtitle_config.api_key,
                        thread_num=subtitle_config.thread_num,
                        use_cache=subtitle_config.use_cache,
                        stop_event=current_cancel_event(),
                        allow_local_only=len(active_texts) < 40,
                    )
                    if extraction_prompt_override:
                        build_kwargs["extraction_prompt"] = extraction_prompt_override
                    if rejected_sources:
                        build_kwargs["blocked_terms"] = sorted(rejected_sources)
                    if dnt_rules:
                        build_kwargs["do_not_translate_rules"] = dnt_rules
                    glossary_res = build_auto_glossary(active_texts, **build_kwargs)
                    if glossary_res.status in ("ok", "local_only"):
                        if glossary_res.entries:
                            try:
                                project_ctx, merged_added = ProjectTranslationContext.merge_auto_glossary_on_disk(
                                    subtitle_path,
                                    media_path,
                                    target_lang_key,
                                    glossary_res.entries,
                                )
                                if merged_added:
                                    context_updated = True
                                rejected_sources = project_ctx.rejected_glossary_sources(target_lang_key)
                                verified_entries = project_ctx.verified_glossary(target_lang_key)
                                verified_sources = {e.source for e in verified_entries}
                                dnt_rules = project_ctx.active_do_not_translate()
                                glossary_version = project_ctx.global_context_version(target_lang_key)
                                if not has_external_prompt_override and project_ctx.compile_base_prompt_text():
                                    effective_custom_prompt = project_ctx.compile_base_prompt_text()
                            except Exception as exc:
                                logger.warning("写入自动提取术语至项目上下文失败（不影响翻译）：%s", exc)
                        project_state.auto_glossary_prompt = filter_auto_glossary_prompt_block(
                            glossary_res.prompt_block,
                            rejected_sources=rejected_sources,
                            verified_sources=verified_sources,
                            dnt_rules=dnt_rules,
                        )
                        project_state.auto_glossary_fingerprint = glossary_res.fingerprint
                    elif glossary_res.status in ("no_candidates", "empty_result"):
                        project_state.auto_glossary_prompt = ""
                        project_state.auto_glossary_fingerprint = glossary_res.fingerprint
                    else:
                        # status == "failed": only reuse persisted glossary if candidate fingerprint matches
                        if (
                            not project_state.auto_glossary_fingerprint
                            or project_state.auto_glossary_fingerprint != glossary_res.fingerprint
                        ):
                            project_state.auto_glossary_prompt = ""
                        else:
                            project_state.auto_glossary_prompt = filter_auto_glossary_prompt_block(
                                project_state.auto_glossary_prompt,
                                rejected_sources=rejected_sources,
                                verified_sources=verified_sources,
                                dnt_rules=dnt_rules,
                            )
                    if not project_ctx.has_context:
                        effective_custom_prompt = with_auto_glossary(
                            effective_custom_prompt, project_state.auto_glossary_prompt
                        )
                elif llm_translation and not glossary_enabled:
                    project_state.auto_glossary_prompt = ""

                active_glossary_entries = (
                    project_ctx.active_glossary_entries(target_lang_key, include_suggested=True)
                    if project_ctx.has_context
                    else []
                )
                detected_source_language = ""
                if project_evidence_track is not None:
                    detected_source_language = (
                        str(getattr(project_evidence_track, "language", "") or "").strip()
                        or str(getattr(project_evidence_track, "detected_language", "") or "").strip()
                    )
                translator = self.deps.translator_factory.create_translator(
                    translator_type=translator_map[service],
                    thread_num=subtitle_config.thread_num,
                    batch_num=subtitle_config.batch_size,
                    target_language=subtitle_config.target_language,
                    model=subtitle_config.llm_model,
                    custom_prompt=effective_custom_prompt,
                    is_reflect=subtitle_config.need_reflect,
                    update_callback=self.callbacks.on_row_callback,
                    skip_keys=getattr(task, "skip_translate_keys", ()),
                    skip_failed=skip_failed_rows,
                    use_cache=subtitle_config.use_cache,
                    base_url=subtitle_config.base_url,
                    api_key=subtitle_config.api_key,
                    deeplx_endpoint=subtitle_config.deeplx_endpoint,
                    source_language=detected_source_language,
                    glossary_version=glossary_version,
                    verified_glossary=list(verified_entries) if project_ctx.has_context else None,
                    glossary_entries=active_glossary_entries,
                    do_not_translate_rules=dnt_rules,
                    cast_pairs=project_ctx.effective_cast_pairs(target_lang_key) if project_ctx.has_context else None,
                    project_hint=project_hint,
                    enable_l3_review=llm_translation,
                )
                if self.callbacks.on_processor_created is not None:
                    self.callbacks.on_processor_created(translator)
                created_processors.append(translator)
                check_cancelled()
                with measure_stage(logger, "translation") as timing:
                    asr_data = translator.translate_subtitle(asr_data)
                    check_cancelled()
                    timing["skipped_rows"] = len(getattr(translator, "skipped_rows", ()) or ())
                    skipped_items.extend(
                        self._stage_skips(task, translator, asr_data, current_stage, automatic)
                    )
            else:
                apply_sequence_risk_notes(asr_data.segments)

            if subtitle_config.need_remove_punctuation:
                asr_data.remove_punctuation(
                    clean_monolingual_source=not subtitle_config.need_translate,
                    do_not_translate_rules=dnt_rules,
                )
            if not switching_language and (
                subtitle_config.need_translate or subtitle_config.need_remove_punctuation
            ):
                self._emit_update_all(asr_data.to_json())

            # 5. Save primary subtitle + atomic state/evidence binding
            current_stage = "save"
            check_cancelled()
            self._emit_progress(99, "正在保存字幕")
            output_path = Path(task.output_path).resolve()
            staged = bool(getattr(task, "stage_for_review", False))
            extra_layouts = bool(subtitle_config.need_translate and subtitle_config.export_all_layouts)
            will_export_extra = extra_layouts and not staged
            exports_translations = (
                (subtitle_config.subtitle_layout != "仅原文" and output_path.suffix.lower() != ".json")
                or extra_layouts
            )
            stale_rows = [
                i
                for i, seg in enumerate(asr_data.segments, 1)
                if seg.review_status != "ignored" and seg.has_stale_translation
            ]
            if not staged and exports_translations and stale_rows:
                raise ValueError(
                    f"第 {stale_rows[0]} 行等共 {len(stale_rows)} 行译文的原文依据已变更，"
                    "请先重译或修订后再导出字幕"
                )
            if subtitle_config.need_translate and subtitle_config.target_language:
                lang = subtitle_config.target_language
                project_state.target_language = str(getattr(lang, "value", lang) or "").strip()
            if project_evidence_track is not None:
                # Propagate Layer 3 timing_origin & source_word_ids onto segments before persisting state.
                cues = project_evidence_track.subtitle_projection.cues
                cue_by_key: Dict[Tuple[int, int, str], Any] = {}
                key_counts: Dict[Tuple[int, int, str], int] = {}
                for cue in cues:
                    k = (int(cue.start_ms), int(cue.end_ms), (cue.text or "").strip())
                    key_counts[k] = key_counts.get(k, 0) + 1
                    cue_by_key[k] = cue
                for seg in asr_data.segments:
                    orig_txt = evidence_source_texts.get(seg.segment_id, seg.text).strip()
                    k = (int(seg.start_time), int(seg.end_time), orig_txt)
                    matched_cue = cue_by_key.get(k) if key_counts.get(k) == 1 else None
                    if matched_cue is not None:
                        if not seg.timing_origin:
                            seg.timing_origin = matched_cue.timing_origin
                        if not seg.source_word_ids and matched_cue.source_word_ids:
                            seg.source_word_ids = list(matched_cue.source_word_ids)
                    elif not seg.timing_origin:
                        seg.timing_origin = project_evidence_track.timing_origin
            project_state.sync_from_segments(asr_data.segments, action="translate", prune_missing=True)
            bound_evidence = None

            def save_bound_evidence():
                if bound_evidence is None:
                    return
                track, path = bound_evidence
                try:
                    track.save(path)
                except OSError as exc:
                    logger.warning("绑定 ASR 证据轨 segment_id 失败：%s", exc)
                    return
                try:
                    shadow_rep, _s_path = load_project_shadow_verifier(subtitle_path, media_path)
                    if shadow_rep is not None and shadow_rep.asr_run_id == track.asr_run_id:
                        if shadow_rep.rebind_segment_ids_from_track(track):
                            save_project_shadow_verifier(shadow_rep, subtitle_path, media_path)
                except OSError as exc:
                    logger.debug("同步 Shadow Verifier segment_id 失败：%s", exc)

            untranslated_rows = [
                str(i) for i, seg in enumerate(asr_data.segments, 1)
                if subtitle_config.need_translate and exports_translations
                and seg.review_status != "ignored" and (seg.text or "").strip()
                and not (seg.translated_text or "").strip()
            ]
            draft = staged or bool(untranslated_rows)
            Path(task.output_path).parent.mkdir(parents=True, exist_ok=True)
            output_snapshots: Dict[Path, Any] = {}

            def rollback_output():
                if not output_snapshots:
                    return
                errors = []
                for path, snapshot in output_snapshots.items():
                    try:
                        restore_file(path, snapshot)
                    except OSError as exc:
                        errors.append(f"{path}: {exc}")
                if errors:
                    logger.error("自动流水线回滚字幕文件失败：%s", "；".join(errors))

            with project_state.saving(
                state_path,
                on_saved=save_bound_evidence,
                on_rollback=rollback_output,
            ):
                check_inputs()
                output_path = project_state.prepare_subtitle_output(
                    Path(task.output_path), source, raw_source, output_snapshots, draft=draft,
                )
                asr_data.save(
                    save_path=str(output_path),
                    ass_style=subtitle_config.subtitle_style,
                    layout=subtitle_config.subtitle_layout,
                )
                if raw_source != output_path and raw_source.is_file():
                    project_state.record_reviewed_subtitle(
                        raw_source, output_path, [seg.segment_id for seg in asr_data.segments], draft=draft,
                    )
                try:
                    evidence_track, ev_path = load_project_evidence(subtitle_path, media_path)
                    if (
                        evidence_track is not None
                        and project_evidence_track is not None
                        and evidence_track.asr_run_id == project_evidence_track.asr_run_id
                    ):
                        if evidence_track.audio_sha256 and not project_state.audio_sha256:
                            project_state.audio_sha256 = evidence_track.audio_sha256
                        if evidence_track.bind_segment_ids(
                            asr_data.segments, source_texts=evidence_source_texts
                        ):
                            bound_evidence = (evidence_track, ev_path)
                except OSError as exc:
                    logger.warning("绑定 ASR 证据轨 segment_id 失败：%s", exc)
                check_inputs(written=output_path)

            task.output_path = str(output_path)
            saved_snapshot = (state_path, project_state.state_revision)
            if self.callbacks.on_state_saved is not None:
                self.callbacks.on_state_saved(saved_snapshot)
            if switching_language:
                self._emit_update_all(asr_data.to_json())
            logger.info("字幕保存到 %s", task.output_path)
            self.deps.remember_media_fn(task.output_path, media_path)
            remember_translation_project(task.output_path, subtitle_path, media_path)

            if will_export_extra:
                export_dir = Path(task.output_path).parent
                protected_paths = [
                    Path(task.output_path),
                    Path(subtitle_path),
                ]
                canonical_src = resolve_project_source(subtitle_path, media_path)
                if canonical_src:
                    protected_paths.append(Path(canonical_src))
                protected_keys = {_norm_resolved_path(p) for p in protected_paths}
                for subtitle_layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
                    requested_path = export_dir / f"{output_name}-{subtitle_layout}.srt"
                    if _norm_resolved_path(requested_path) in protected_keys:
                        continue
                    extra_path = reserve_srt_output(requested_path, protected_paths)
                    try:
                        asr_data.save(
                            save_path=str(extra_path),
                            ass_style=subtitle_config.subtitle_style,
                            layout=subtitle_layout,
                        )
                    except BaseException:
                        for path in ASRData.output_files(extra_path):
                            try:
                                path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        raise
                    logger.info("字幕保存到 %s", extra_path)
                    self.deps.remember_media_fn(str(extra_path), media_path)
                    remember_translation_project(extra_path, subtitle_path, media_path)

            message = "审校草稿已保存" if draft else "优化完成"
            self._emit_progress(100, message)
            logger.info(message)
            return PipelineRunResult(
                video_path=task.video_path,
                output_path=task.output_path,
                asr_data=asr_data,
                saved_state_snapshot=saved_snapshot,
                skipped_items=skipped_items,
                untranslated_rows=untranslated_rows,
                auto_glossary_prompt=project_state.auto_glossary_prompt,
                context_updated=context_updated,
            )
        except Exception as exc:
            exc._pipeline_stage = current_stage  # type: ignore[attr-defined]
            raise
        finally:
            for proc in created_processors:
                try:
                    proc.stop()
                except Exception:
                    pass
