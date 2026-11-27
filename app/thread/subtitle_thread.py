import datetime
import os
import threading
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Dict

from PyQt5.QtCore import QSettings, QThread, pyqtSignal

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.bk_asr.segmentation_router import is_dp_segmented_track
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.errors import RowFailure, SubtitleProcessError, stage_display_name
from app.core.subtitle_processor.rate_limit import normalize_llm_credentials
from app.core.subtitle_processor.split import SubtitleSplitter
from app.core.subtitle_processor.subtitle_cleaner import classify_for_translation, clean_repeated_cues
from app.core.subtitle_processor.summarization import SubtitleSummarizer
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.translate import TranslatorFactory, TranslatorType
from app.core.subtitle_processor.translation_alignment import apply_sequence_risk_notes
from app.core.subtitle_processor.segment_identity import ensure_segment_ids
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    remember_translation_project,
)
from app.core.task_factory import clean_subtitle_stem
from app.core.utils.logger import setup_logger
from app.core.utils.performance import measure_stage
from app.core.utils.test_opanai import test_openai
from app.core.storage.cache_manager import ServiceUsageManager
from app.core.storage.database import DatabaseManager
from app.core.subtitle_media import remember_media
from app.config import CACHE_PATH
from app.core.utils.cancellation import check_cancelled
from app.thread.cancellable_thread import CancellableThread, cancellable_run

# 配置日志
logger = setup_logger("subtitle_optimization_thread")


@dataclass
class SubtitleStageCheckpoint:
    stage: str
    path: str
    config: SubtitleConfig
    source_rows: tuple
    skipped: list
    auto_skip: bool

    @staticmethod
    def row_signature(data):
        return tuple((key, row["start_time"], row["end_time"], row["original_subtitle"])
                     for key, row in data.items())

    def matches(self, task, config=None):
        return (self.path == task.subtitle_path and self.config == (config or task.subtitle_config)
                and task.subtitle_data is not None
                and self.source_rows == self.row_signature(task.subtitle_data))


class SubtitleThread(CancellableThread):
    finished = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    update = pyqtSignal(dict)
    update_all = pyqtSignal(dict)
    error = pyqtSignal(str)
    error_detail = pyqtSignal(dict)
    skipped_summary = pyqtSignal(list)
    MAX_DAILY_LLM_CALLS = 30

    def __init__(self, task: SubtitleTask):
        super().__init__()
        self.task: SubtitleTask = task
        self.subtitle_length = 0
        self.finished_subtitle_length = 0
        self._progress_lock = threading.Lock()
        self._completed_keys = set()
        self._progress_status = ""
        self._last_progress = 0
        self._stopping = False
        self.processor = None
        self.checkpoint = None
        self.custom_prompt_text = None
        self.state_snapshot = None
        self.saved_state_snapshot = None
        self._switching_language = False
        self.project_media_path = task.video_path
        self._stage_count = 1
        self._stage_index = -1
        # 初始化数据库和服务使用管理器
        self.db_manager = DatabaseManager(CACHE_PATH)
        self.service_manager = ServiceUsageManager(self.db_manager)

    def set_custom_prompt_text(self, text: str):
        self.custom_prompt_text = text

    def _setup_api_config(self) -> SubtitleConfig:
        """校验并准备 LLM API 配置，避免每次任务都发送额外探测请求。"""
        public_base_url = "https://ddg.bkfeng.top/v1"
        requested = self.task.subtitle_config
        base_url, api_key = normalize_llm_credentials(requested.base_url, requested.api_key)
        llm_model = (requested.llm_model or "").strip()
        if not llm_model:
            raise ValueError(self.tr("未配置 LLM 模型名称，请在设置中选择或填写模型"))
        config = replace(requested, base_url=base_url, api_key=api_key, llm_model=llm_model)
        if base_url.rstrip("/") == public_base_url:
            if not self.service_manager.increment_usage(
                "llm", self.MAX_DAILY_LLM_CALLS
            ):
                raise Exception(
                    self.tr(
                        f"公益LLM服务已达到每日使用限制 {self.MAX_DAILY_LLM_CALLS} 次，建议使用自己的API"
                    )
                )
            config.thread_num = 5
            config.batch_size = 10
        return config

    @cancellable_run
    def run(self):
        current_stage = "init"
        requested_config = deepcopy(self.task.subtitle_config)
        if self.custom_prompt_text is not None:
            requested_config.custom_prompt_text = self.custom_prompt_text
        resume = self.checkpoint if self.checkpoint and self.checkpoint.matches(self.task, requested_config) else None
        self.checkpoint = resume
        skipped_items = list(resume.skipped) if resume else []
        self._stage_index = -1
        created_processors = []
        split_created = False
        try:
            logger.info(f"\n===========字幕处理任务开始===========")
            logger.info(f"时间：{datetime.datetime.now()}")

            # 字幕文件路径检查、对断句字幕路径进行定义
            subtitle_path = self.task.subtitle_path
            assert subtitle_path is not None, self.tr("字幕文件路径为空")
            output_name = clean_subtitle_stem(subtitle_path, self.task.video_path)
            split_path = str(
                Path(subtitle_path).parent / f"{output_name}.split.srt"
            )

            subtitle_config = self.task.subtitle_config
            need_split = subtitle_config.need_split and resume is None
            service = subtitle_config.translator_service or TranslatorServiceEnum.OPENAI
            llm_translation = subtitle_config.need_translate and service == TranslatorServiceEnum.OPENAI
            need_optimize = subtitle_config.need_optimize and not llm_translation and not (resume and resume.stage == "translate")

            asr_data = (ASRData.from_json(self.task.subtitle_data)
                        if self.task.subtitle_data is not None
                        else ASRData.from_subtitle_file(subtitle_path, include_ignored=True))
            if not asr_data.segments:
                raise ValueError(self.tr("字幕文件中没有有效字幕"))

            project_evidence_track, _pre_ev_path = load_project_evidence(
                subtitle_path, self.project_media_path
            )
            if (need_split and is_dp_segmented_track(project_evidence_track)
                    and project_evidence_track.subtitle_projection.matches_segments(asr_data.segments)):
                logger.info(
                    "当前字幕已由 DP 实验后端 (%s) 完成全局分句，自动跳过 LLM split.py 再次自动分句",
                    project_evidence_track.subtitle_projection.projection_version,
                )
                need_split = False

            # 加载项目级上下文与状态（恢复跨会话稳定 segment_id 与人工冻结态）
            project_state, state_path = ProjectTranslationState.load(
                subtitle_path, self.project_media_path
            )
            if self.state_snapshot is not None and self.state_snapshot != (state_path, project_state.state_revision):
                raise StateConflictError("项目已更改，请重新打开字幕并核对后处理")
            if self.task.subtitle_data is None:
                project_state.restore_into_segments(asr_data.segments)
            else:
                ensure_segment_ids(asr_data.segments)
            # Preserve cue boundaries for human work on other language tracks as well.
            protected_ids = {
                sid for sid, record in project_state.segments.items()
                if any(track.get("review_status") == "frozen" or track.get("edit_origin") in ("user_edited", "user_requested")
                       for track in (record, *(record.get("other_translations") or {}).values()))
            }
            if subtitle_config.need_translate:
                self._switching_language = any(
                    seg.translated_text
                    and seg.translation_language
                    and seg.translation_language != subtitle_config.target_language
                    for seg in asr_data.segments
                )
                project_state.prepare_language(asr_data.segments, subtitle_config.target_language)
            project_ctx, _ctx_path = ProjectTranslationContext.load(
                subtitle_path, self.project_media_path
            )
            glossary_version = project_ctx.glossary_version() if project_ctx.exists_on_disk else ""

            # Clean whole cues before splitting an imported SRT into words.
            clean_hallucinations = cfg.hallucination_enabled.value
            if not resume and clean_hallucinations:
                asr_data = ASRData(clean_repeated_cues(asr_data.segments, protected_ids))
            if subtitle_config.need_translate:
                classify_for_translation(
                    asr_data.segments, subtitle_config.skip_nonverbal_translation,
                    subtitle_config.target_language, word_timed=need_split and asr_data.is_word_timestamp(),
                )
            elif not subtitle_config.skip_nonverbal_translation:
                classify_for_translation(asr_data.segments, False, None)

            # 1. 分割成字词级时间戳（对于非断句字幕且开启分割选项）
            split_groups = []
            if need_split:
                def preserve_boundary(seg):
                    return (seg.segment_id in protected_ids or seg.review_status in ("ignored", "frozen")
                            or seg.edit_origin in ("user_edited", "user_requested"))
                for preserve, group in groupby(asr_data.segments, key=preserve_boundary):
                    part = ASRData(list(group))
                    if not preserve and not part.is_word_timestamp():
                        part.split_to_word_segments()
                    split_groups.append((not preserve and part.is_word_timestamp(), part))
            need_split = any(should_split for should_split, part in split_groups)
            has_targets = any(seg.review_status != "ignored" for seg in asr_data)
            need_optimize = need_optimize and has_targets
            need_translate = subtitle_config.need_translate and has_targets
            self._stage_count = max(1, sum(map(bool, (need_split, need_optimize, need_translate))))

            # 获取API配置，会先检查可用性（优先使用设置的API，其次使用自带的公益API）
            if need_optimize or need_split or (need_translate and llm_translation):
                self.progress.emit(0, self.tr("正在检查 API 配置"))
                subtitle_config = self._setup_api_config()
                check_cancelled()

            # 2. 重新断句（对于字词级字幕）
            if need_split:
                current_stage = "split"
                self._begin_stage(asr_data, self.tr("正在断句"))
                logger.info("正在字幕断句...")
                splitter = SubtitleSplitter(
                    thread_num=subtitle_config.thread_num,
                    model=subtitle_config.llm_model,
                    temperature=0.3,
                    timeout=60,
                    retry_times=1,
                    split_type=subtitle_config.split_type,
                    progress_callback=self._report_progress,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                    use_cache=subtitle_config.use_cache,
                    base_url=subtitle_config.base_url,
                    api_key=subtitle_config.api_key,
                )
                self.processor = splitter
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
                if Path(split_path).resolve() != Path(subtitle_path).resolve():
                    asr_data.save(save_path=split_path)
                    split_created = True
                    remember_media(split_path, self.task.video_path)
                if clean_hallucinations:
                    asr_data = ASRData(clean_repeated_cues(asr_data.segments, protected_ids))
                if subtitle_config.need_translate:
                    classify_for_translation(asr_data.segments, subtitle_config.skip_nonverbal_translation,
                                             subtitle_config.target_language)
                has_targets = any(seg.review_status != "ignored" for seg in asr_data)
                need_translate = need_translate and has_targets
                need_optimize = need_optimize and has_targets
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
            if not self._switching_language:
                self.update_all.emit(asr_data.to_json())

            # 3. 优化字幕
            if project_ctx.exists_on_disk:
                custom_prompt = project_ctx.compile_prompt_text()
            else:
                custom_prompt = requested_config.custom_prompt_text
            if getattr(self, "custom_prompt_text", None):
                custom_prompt = self.custom_prompt_text
            automatic = bool(self.task.need_next_task and self.task.video_path and not self.task.skip_failed_rows)
            skip_failed_rows = bool(automatic or self.task.skip_failed_rows or (resume and resume.auto_skip))
            if need_optimize:
                current_stage = "optimize"
                self.checkpoint = SubtitleStageCheckpoint(
                    current_stage, subtitle_path, requested_config,
                    SubtitleStageCheckpoint.row_signature(asr_data.to_json()), [], skip_failed_rows,
                )
                self._begin_stage(asr_data, self.tr("正在校正字幕"))
                logger.info("正在优化字幕...")
                optimizer = SubtitleOptimizer(
                    custom_prompt=custom_prompt,
                    model=subtitle_config.llm_model,
                    batch_num=subtitle_config.batch_size,
                    thread_num=subtitle_config.thread_num,
                    update_callback=lambda result: self.callback(result, publish=False),
                    skip_keys=getattr(self.task, "skip_optimize_keys", ()),
                    skip_failed=skip_failed_rows,
                    use_cache=subtitle_config.use_cache,
                    base_url=subtitle_config.base_url,
                    api_key=subtitle_config.api_key,
                )
                self.processor = optimizer
                created_processors.append(optimizer)
                check_cancelled()
                with measure_stage(logger, "subtitle_optimization") as timing:
                    asr_data = optimizer.optimize_subtitle(asr_data)
                    check_cancelled()
                    timing["skipped_rows"] = len(getattr(optimizer, "skipped_rows", ()) or ())
                    skipped_items.extend(self._stage_skips(optimizer, asr_data, current_stage, automatic))
                if not self._switching_language:
                    self.update_all.emit(asr_data.to_json())

            # 4. 翻译字幕
            translator_map = {
                TranslatorServiceEnum.OPENAI: TranslatorType.OPENAI,
                TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
                TranslatorServiceEnum.BING: TranslatorType.BING,
                TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
            }
            if need_translate:
                current_stage = "translate"
                self.checkpoint = SubtitleStageCheckpoint(
                    current_stage, subtitle_path, requested_config,
                    SubtitleStageCheckpoint.row_signature(asr_data.to_json()), list(skipped_items), skip_failed_rows,
                )
                self._begin_stage(asr_data, self.tr("正在翻译字幕"))
                logger.info("正在翻译字幕...")
                os.environ["DEEPLX_ENDPOINT"] = subtitle_config.deeplx_endpoint or ""
                project_hint = "\n".join(
                    p for p in (
                        subtitle_path,
                        self.project_media_path or "",
                        project_ctx.project_label if project_ctx.exists_on_disk else "",
                    )
                    if p
                )
                translator = TranslatorFactory.create_translator(
                    translator_type=translator_map[service],
                    thread_num=subtitle_config.thread_num,
                    batch_num=subtitle_config.batch_size,
                    target_language=subtitle_config.target_language,
                    model=subtitle_config.llm_model,
                    custom_prompt=custom_prompt,
                    is_reflect=subtitle_config.need_reflect,
                    update_callback=self.callback,
                    skip_keys=getattr(self.task, "skip_translate_keys", ()),
                    skip_failed=skip_failed_rows,
                    use_cache=subtitle_config.use_cache,
                    base_url=subtitle_config.base_url,
                    api_key=subtitle_config.api_key,
                    deeplx_endpoint=subtitle_config.deeplx_endpoint,
                    glossary_version=glossary_version,
                    verified_glossary=[
                        (e.source, e.target) for e in project_ctx.verified_glossary()
                    ] if project_ctx.exists_on_disk else None,
                    cast_pairs=project_ctx.effective_cast_pairs() if project_ctx.exists_on_disk else None,
                    project_hint=project_hint,
                )
                self.processor = translator
                created_processors.append(translator)
                check_cancelled()
                with measure_stage(logger, "translation") as timing:
                    asr_data = translator.translate_subtitle(asr_data)
                    check_cancelled()
                    timing["skipped_rows"] = len(getattr(translator, "skipped_rows", ()) or ())
                    skipped_items.extend(self._stage_skips(translator, asr_data, current_stage, automatic))
            else:
                apply_sequence_risk_notes(asr_data.segments)
            if subtitle_config.need_remove_punctuation:
                asr_data.remove_punctuation(clean_monolingual_source=not subtitle_config.need_translate)
            if not self._switching_language and (subtitle_config.need_translate or subtitle_config.need_remove_punctuation):
                self.update_all.emit(asr_data.to_json())

            # 5. 保存主字幕文件（仅按当前选定排布和模式输出 1 份主文件）
            current_stage = "save"
            check_cancelled()
            self.progress.emit(99, self.tr("正在保存字幕"))
            project_state.sync_from_segments(asr_data.segments, action="translate")
            bound_evidence = None

            def save_bound_evidence():
                if bound_evidence is None:
                    return
                track, path = bound_evidence
                try:
                    track.save(path)
                except OSError as exc:
                    logger.warning("绑定 ASR 证据轨 segment_id 失败：%s", exc)

            with project_state.saving(state_path, on_saved=save_bound_evidence):
                asr_data.save(
                    save_path=self.task.output_path,
                    ass_style=subtitle_config.subtitle_style,
                    layout=subtitle_config.subtitle_layout,
                )
                try:
                    evidence_track, ev_path = load_project_evidence(subtitle_path, self.project_media_path)
                    if (evidence_track is not None and project_evidence_track is not None
                            and evidence_track.asr_run_id == project_evidence_track.asr_run_id):
                        if evidence_track.audio_sha256 and not project_state.audio_sha256:
                            project_state.audio_sha256 = evidence_track.audio_sha256
                        if evidence_track.bind_segment_ids(asr_data.segments, source_texts=evidence_source_texts):
                            bound_evidence = (evidence_track, ev_path)
                except OSError as exc:
                    logger.warning("绑定 ASR 证据轨 segment_id 失败：%s", exc)
            self.saved_state_snapshot = (state_path, project_state.state_revision)
            if self._switching_language:
                self.update_all.emit(asr_data.to_json())
            logger.info(f"字幕保存到 {self.task.output_path}")
            remember_media(self.task.output_path, self.project_media_path)
            remember_translation_project(self.task.output_path, subtitle_path, self.project_media_path)

            # 按需额外导出全部 4 种排布的 SRT（默认关闭，避免一次生成大量冗余字幕）
            if subtitle_config.need_translate and subtitle_config.export_all_layouts:
                export_dir = Path(self.task.output_path).parent
                primary_resolved = Path(self.task.output_path).resolve()
                for subtitle_layout in ["原文在上", "译文在上", "仅原文", "仅译文"]:
                    check_cancelled()
                    extra_path = export_dir / f"{output_name}-{subtitle_layout}.srt"
                    if extra_path.resolve() == primary_resolved:
                        continue
                    asr_data.save(
                        save_path=str(extra_path),
                        ass_style=subtitle_config.subtitle_style,
                        layout=subtitle_layout,
                    )
                    logger.info(f"字幕保存到 {extra_path}")
                    remember_media(str(extra_path), self.project_media_path)
                    remember_translation_project(extra_path, subtitle_path, self.project_media_path)

            # 6. 清理本次产生的临时断句中间文件
            check_cancelled()
            if split_created and os.path.exists(split_path):
                try:
                    os.remove(split_path)
                except OSError as exc:
                    logger.warning("清理临时断句文件失败 %s: %s", split_path, exc)

            check_cancelled()
            self.progress.emit(100, self.tr("优化完成"))
            logger.info("优化完成")
            if skipped_items:
                self.skipped_summary.emit(skipped_items)
            self.finished.emit(self.task.video_path, self.task.output_path)
        except Exception as e:
            check_cancelled()
            logger.exception(f"优化失败: {str(e)}")
            if isinstance(e, SubtitleProcessError):
                self.error_detail.emit(e.to_payload())
            else:
                self.error_detail.emit(
                    {
                        "stage": current_stage,
                        "message": str(e),
                        "failed_rows": [],
                        "chunk_range": [],
                        "raw_response": "",
                        "suggestion": "",
                        "skippable": False,
                    }
                )
            self.error.emit(str(e))
        finally:
            for proc in created_processors:
                try:
                    proc.stop()
                except Exception:
                    pass
            try:
                self.db_manager.close()
            except Exception:
                pass

    def _stage_skips(self, processor, data, stage, automatic):
        rows = [item.to_dict() if hasattr(item, "to_dict") else dict(item)
                for item in (getattr(processor, "skipped_rows", ()) or ())]
        failed_keys = {item["row_key"] for item in rows}
        explicit = self.task.skip_optimize_keys if stage == "optimize" else self.task.skip_translate_keys
        eligible = {str(i) for i, seg in enumerate(data, 1) if seg.review_status != "ignored"}
        if automatic and eligible and eligible <= failed_keys and failed_keys.difference(explicit):
            raise SubtitleProcessError(
                f"{stage_display_name(stage)}全部失败：{rows[0]['reason']}",
                stage=stage, failed_rows=[RowFailure(**item) for item in rows],
                suggestion="请检查服务后继续，也可选择跳过失败行并继续。",
            )
        return rows

    def _begin_stage(self, asr_data, status):
        self.cancel_token.check()
        with self._progress_lock:
            self.subtitle_length = len(asr_data.segments)
            self.finished_subtitle_length = 0
            self._completed_keys.clear()
            self._progress_status = status
            self._stage_index = min(self._stage_index + 1, self._stage_count - 1)
            self._report_progress(0, 1, status)

    def _report_progress(self, done, total, status):
        fraction = min(done / max(1, total), 1)
        progress = min(int(100 * (self._stage_index + fraction) / self._stage_count), 99)
        self._last_progress = progress
        self.progress.emit(progress, status)

    def callback(self, result: Dict, *, publish=True):
        with self._progress_lock:
            if self._stopping:
                return
            # Parallel callbacks and retried chunks must not double-count rows.
            self._completed_keys.update(result)
            self.finished_subtitle_length = len(self._completed_keys)
            self._report_progress(self.finished_subtitle_length, self.subtitle_length, self._progress_status)
            if publish and not self._switching_language:
                # A skipped translation keeps any text already edited by the user.
                translated = {key: value for key, value in result.items() if value}
                if translated:
                    self.update.emit(translated)

    def stop(self):
        """停止所有处理"""
        self._stopping = True
        super().stop()
        try:
            # 先停止优化器
            if self.processor is not None:
                try:
                    self.processor.stop()
                except Exception as e:
                    logger.error(f"停止优化器时出错：{str(e)}")

            self.progress.emit(self._last_progress, self.tr("正在取消处理"))

        except Exception as e:
            logger.error(f"停止线程时出错：{str(e)}")
            self.progress.emit(self._last_progress, self.tr("取消失败"))
