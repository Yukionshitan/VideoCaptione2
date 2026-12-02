from dataclasses import replace
import datetime
import hashlib
import os
import re
from pathlib import Path
from typing import Optional

from app.common.config import SubtitleLayoutEnum, cfg
from app.config import MODEL_PATH, SUBTITLE_STYLE_PATH
from app.core.utils.video_utils import is_audio_only_media
from app.core.entities import (
    LANGUAGES,
    FullProcessTask,
    LLMServiceEnum,
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SplitTypeEnum,
    SubtitleConfig,
    SubtitleTask,
    SynthesisConfig,
    SynthesisTask,
    TargetLanguageEnum,
    TranscribeConfig,
    TranscribeTask,
    TranscriptAndSubtitleTask,
)


def clean_subtitle_stem(file_path: str, video_path: Optional[str] = None) -> str:
    """Return a clean base filename without legacy prefixes, emojis, or stage suffixes."""
    if video_path:
        return Path(video_path).stem
    stem = Path(file_path).stem
    stem = re.sub(r"^(?:【[^】]+】)+", "", stem).strip()
    for suffix in (".raw", ".split"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem or Path(file_path).stem


class TaskFactory:
    """任务工厂类，用于创建各种类型的任务"""

    @staticmethod
    def get_subtitle_style(style_name: str) -> str:
        """获取字幕样式内容

        Args:
            style_name: 样式名称

        Returns:
            str: 样式内容字符串，如果样式文件不存在则返回None
        """
        style_path = SUBTITLE_STYLE_PATH / f"{style_name}.txt"
        if style_path.exists():
            return style_path.read_text(encoding="utf-8")
        return None

    @staticmethod
    def _legacy_work_dir_matches_media(legacy_dir: Path, file_path: str, media_fp: str) -> bool:
        """Return True only when an existing legacy `work-dir/<stem>` belongs to this exact media."""
        if not legacy_dir.is_dir() or not media_fp:
            return False
        import json
        from app.core.subtitle_processor.translation_state import (
            compute_fast_media_fingerprint_v2,
            compute_project_identity,
        )

        stem = Path(file_path).stem or "project"
        expected_v2 = compute_fast_media_fingerprint_v2(file_path)
        raw_candidate = legacy_dir / "subtitle" / f"{stem}.raw.srt"
        expected_pid, _, _ = compute_project_identity(str(raw_candidate), file_path)
        candidates = []
        exact = legacy_dir / f"translation_state.{expected_pid}.json"
        if exact.is_file():
            candidates.append(exact)
        for state_file in sorted(legacy_dir.glob("translation_state.*.json")):
            if state_file not in candidates:
                candidates.append(state_file)
        for state_file in candidates:
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            saved_fp = str(data.get("media_fingerprint") or "")
            saved_v2 = str(data.get("fast_media_fingerprint_v2") or "")
            if not saved_fp or saved_fp != media_fp:
                continue
            if saved_v2 and expected_v2 and saved_v2 != expected_v2:
                continue
            return True
        return False

    @staticmethod
    def work_project_dir(file_path: str) -> Path:
        """Build an isolated per-media work directory while reconnecting matching legacy projects."""
        from app.core.subtitle_processor.translation_state import compute_media_fingerprint

        path = Path(file_path)
        stem = path.stem or "project"
        norm_path = os.path.normcase(str(path.resolve() if path.exists() else path))
        media_fp = compute_media_fingerprint(file_path)
        seed = f"{norm_path}|{media_fp}" if media_fp else norm_path
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
        work_root = Path(cfg.work_dir.value)
        isolated = work_root / f"{stem}-{digest}"
        if isolated.exists():
            return isolated
        legacy = work_root / stem
        if TaskFactory._legacy_work_dir_matches_media(legacy, file_path, media_fp):
            return legacy
        return isolated

    @staticmethod
    def create_transcribe_task(
        file_path: str,
        need_next_task: bool = False,
        *,
        downloaded_subtitle_path: Optional[str] = None,
    ) -> TranscribeTask:
        """创建转录任务"""

        # 获取文件名
        file_name = Path(file_path).stem

        # 构建输出路径：原始转录统一写入项目目录，避免覆写媒体旁已发布的同名 .srt
        need_word_time_stamp = bool(
            need_next_task
            and cfg.need_split.value
            and cfg.segmentation_backend.value != SEGMENTATION_BACKEND_DP_EXPERIMENTAL
        )
        output_path = str(
            TaskFactory.work_project_dir(file_path)
            / "subtitle"
            / f"{file_name}.raw.srt"
        )

        config = TranscribeConfig(
            transcribe_model=cfg.transcribe_model.value,
            transcribe_language=LANGUAGES[cfg.transcribe_language.value.value],
            use_asr_cache=cfg.use_asr_cache.value,
            need_word_time_stamp=need_word_time_stamp,
            split_after_transcription=bool(need_next_task and cfg.need_split.value),
            # Whisper Cpp 配置
            whisper_model=cfg.whisper_model.value.value,
            # Whisper API 配置
            whisper_api_key=cfg.whisper_api_key.value,
            whisper_api_base=cfg.whisper_api_base.value,
            whisper_api_model=cfg.whisper_api_model.value,
            whisper_api_prompt=cfg.whisper_api_prompt.value,
            # Faster Whisper 配置
            faster_whisper_program=cfg.faster_whisper_program.value,
            faster_whisper_model=cfg.faster_whisper_model.value.value,
            faster_whisper_model_dir=str(MODEL_PATH),
            faster_whisper_device=cfg.faster_whisper_device.value,
            faster_whisper_vad_filter=cfg.faster_whisper_vad_filter.value,
            faster_whisper_vad_threshold=cfg.faster_whisper_vad_threshold.value,
            faster_whisper_vad_method=cfg.faster_whisper_vad_method.value.value,
            faster_whisper_ff_mdx_kim2=cfg.faster_whisper_ff_mdx_kim2.value,
            faster_whisper_ff_speechnorm=cfg.faster_whisper_ff_speechnorm.value,
            faster_whisper_preserve_source_audio=cfg.faster_whisper_preserve_source_audio.value,
            faster_whisper_one_word=cfg.faster_whisper_one_word.value,
            faster_whisper_prompt=cfg.faster_whisper_prompt.value,
            faster_whisper_batched=cfg.faster_whisper_batched.value,
            faster_whisper_batch_size=cfg.faster_whisper_batch_size.value,
            faster_whisper_auto_reduce_batch=cfg.faster_whisper_auto_reduce_batch.value,
            hallucination_filter=cfg.hallucination_filter_values(),
            segmentation_backend=cfg.segmentation_backend.value,
        )

        return TranscribeTask(
            queued_at=datetime.datetime.now(),
            file_path=file_path,
            output_path=output_path,
            transcribe_config=config,
            need_next_task=need_next_task,
            downloaded_subtitle_path=downloaded_subtitle_path,
        )

    @staticmethod
    def create_subtitle_task(
        file_path: str,
        video_path: Optional[str] = None,
        need_next_task: bool = False,
        *,
        soft_subtitle: Optional[bool] = None,
        stage_for_review: Optional[bool] = None,
    ) -> SubtitleTask:
        """创建字幕任务"""
        source_path = Path(file_path)
        output_name = clean_subtitle_stem(file_path, video_path)
        audio_only = bool(video_path and is_audio_only_media(video_path))
        is_soft = True if audio_only else (cfg.soft_subtitle.value if soft_subtitle is None else bool(soft_subtitle))
        defer_publish = bool(
            stage_for_review
            if stage_for_review is not None
            else (need_next_task and video_path and cfg.review_before_synthesis.value)
        )
        staged = bool(need_next_task and video_path and is_soft and defer_publish)

        def _avoid_source_collision(candidate: Path, suffix: str = "-字幕") -> str:
            try:
                same_file = (
                    candidate.resolve().as_posix().casefold()
                    == source_path.resolve().as_posix().casefold()
                )
            except OSError:
                same_file = (
                    candidate.parent == source_path.parent
                    and candidate.name.casefold() == source_path.name.casefold()
                )
            if same_file:
                return str(candidate.with_name(f"{candidate.stem}{suffix}{candidate.suffix}"))
            return str(candidate)

        if need_next_task and video_path:
            if is_soft:
                if staged:
                    video_dir = Path(video_path).resolve().parent
                    if source_path.resolve().parent != video_dir:
                        output_path = _avoid_source_collision(
                            source_path.parent / f"{output_name}.srt", suffix=".review"
                        )
                    else:
                        output_path = str(
                            TaskFactory.work_project_dir(video_path) / "subtitle" / f"{output_name}.srt"
                        )
                else:
                    output_path = _avoid_source_collision(Path(video_path).parent / f"{output_name}.srt")
            else:
                output_path = _avoid_source_collision(source_path.parent / f"{output_name}.ass")
        elif video_path:
            output_path = _avoid_source_collision(Path(video_path).parent / f"{output_name}.srt")
        else:
            output_path = _avoid_source_collision(source_path.parent / f"{output_name}.srt")

        if cfg.split_type.value == SplitTypeEnum.SENTENCE.value:
            split_type = "sentence"
        else:
            split_type = "semantic"

        # 根据当前选择的LLM服务获取对应的配置
        current_service = cfg.llm_service.value
        if current_service == LLMServiceEnum.OPENAI:
            base_url = cfg.openai_api_base.value
            api_key = cfg.openai_api_key.value
            llm_model = cfg.openai_model.value
        elif current_service == LLMServiceEnum.SILICON_CLOUD:
            base_url = cfg.silicon_cloud_api_base.value
            api_key = cfg.silicon_cloud_api_key.value
            llm_model = cfg.silicon_cloud_model.value
        elif current_service == LLMServiceEnum.DEEPSEEK:
            base_url = cfg.deepseek_api_base.value
            api_key = cfg.deepseek_api_key.value
            llm_model = cfg.deepseek_model.value
        elif current_service == LLMServiceEnum.OLLAMA:
            base_url = cfg.ollama_api_base.value
            api_key = cfg.ollama_api_key.value
            llm_model = cfg.ollama_model.value
        elif current_service == LLMServiceEnum.LM_STUDIO:
            base_url = cfg.lm_studio_api_base.value
            api_key = cfg.lm_studio_api_key.value
            llm_model = cfg.lm_studio_model.value
        elif current_service == LLMServiceEnum.GEMINI:
            base_url = cfg.gemini_api_base.value
            api_key = cfg.gemini_api_key.value
            llm_model = cfg.gemini_model.value
        elif current_service == LLMServiceEnum.CHATGLM:
            base_url = cfg.chatglm_api_base.value
            api_key = cfg.chatglm_api_key.value
            llm_model = cfg.chatglm_model.value
        elif current_service == LLMServiceEnum.PUBLIC:
            base_url = cfg.public_api_base.value
            api_key = cfg.public_api_key.value
            llm_model = cfg.public_model.value
        else:
            base_url = ""
            api_key = ""
            llm_model = ""

        config = SubtitleConfig(
            # 翻译配置
            base_url=base_url,
            api_key=api_key,
            llm_model=llm_model,
            deeplx_endpoint=cfg.deeplx_endpoint.value,
            # 翻译服务
            translator_service=cfg.translator_service.value,
            # 字幕处理
            split_type=split_type,
            need_reflect=cfg.need_reflect_translate.value,
            need_translate=cfg.need_translate.value,
            need_optimize=cfg.need_optimize.value,
            thread_num=cfg.thread_num.value,
            batch_size=cfg.batch_size.value,
            # 字幕布局、样式
            subtitle_layout=cfg.subtitle_layout.value,
            subtitle_style=TaskFactory.get_subtitle_style(
                cfg.subtitle_style_name.value
            ),
            # 字幕分割
            max_word_count_cjk=cfg.max_word_count_cjk.value,
            max_word_count_english=cfg.max_word_count_english.value,
            need_split=cfg.need_split.value,
            # 字幕翻译
            target_language=cfg.target_language.value.value,
            # 字幕优化
            need_remove_punctuation=cfg.needs_remove_punctuation.value,
            skip_nonverbal_translation=cfg.skip_nonverbal_translation.value,
            # 字幕提示
            custom_prompt_text=cfg.custom_prompt_text.value,
            export_all_layouts=cfg.export_all_layouts.value,
            use_cache=cfg.use_translation_cache.value,
            segmentation_backend=cfg.segmentation_backend.value,
        )

        return SubtitleTask(
            queued_at=datetime.datetime.now(),
            subtitle_path=file_path,
            video_path=video_path,
            output_path=output_path,
            subtitle_config=config,
            need_next_task=need_next_task,
            stage_for_review=staged,
            review_before_synthesis=defer_publish,
        )

    @staticmethod
    def create_synthesis_task(
        video_path: str, subtitle_path: str, need_next_task: bool = False, *,
        synthesis_config: Optional[SynthesisConfig] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
    ) -> SynthesisTask:
        """创建视频合成任务"""
        config = synthesis_config or SynthesisConfig(
            need_video=cfg.need_video.value,
            soft_subtitle=cfg.soft_subtitle.value,
            video_bitrate_mbps=cfg.video_bitrate_mbps.value,
            video_codec=cfg.video_codec.value,
            video_encoder=cfg.video_encoder.value,
        )
        if video_path and is_audio_only_media(video_path) and not config.soft_subtitle:
            config = replace(config, soft_subtitle=True)
        video = Path(video_path)
        output_path = None
        if config.should_render_video:
            if subtitle_config is None:
                language = cfg.target_language.value
            elif (subtitle_config.need_translate
                  and subtitle_config.subtitle_layout != SubtitleLayoutEnum.ONLY_ORIGINAL.value):
                language = subtitle_config.target_language
            else:
                language = None
            if isinstance(language, TargetLanguageEnum):
                language = language.value
            if language == TargetLanguageEnum.CHINESE_SIMPLIFIED.value:
                language = "中文"
            output_path = str(video.with_name(f"{video.stem}{language or ''}字幕{config.video_extension}"))
        elif config.soft_subtitle and need_next_task and (not subtitle_path or not Path(subtitle_path).is_file()):
            sidecar = video.with_suffix(".srt")
            if sidecar.is_file():
                subtitle_path = str(sidecar)

        return SynthesisTask(
            queued_at=datetime.datetime.now(),
            video_path=video_path,
            subtitle_path=subtitle_path,
            output_path=output_path,
            synthesis_config=config,
            need_next_task=need_next_task,
        )

    @staticmethod
    def create_transcript_and_subtitle_task(
        file_path: str,
        output_path: Optional[str] = None,
        transcribe_config: Optional[TranscribeConfig] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
    ) -> TranscriptAndSubtitleTask:
        """创建转录和字幕任务"""
        if output_path is None:
            output_path = str(
                Path(file_path).parent / f"{Path(file_path).stem}_processed.srt"
            )

        return TranscriptAndSubtitleTask(
            queued_at=datetime.datetime.now(),
            file_path=file_path,
            output_path=output_path,
        )

    @staticmethod
    def create_full_process_task(
        file_path: str,
        output_path: Optional[str] = None,
        transcribe_config: Optional[TranscribeConfig] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
        synthesis_config: Optional[SynthesisConfig] = None,
    ) -> FullProcessTask:
        """创建完整处理任务（转录+字幕+合成）"""
        if output_path is None:
            output_path = str(
                Path(file_path).parent
                / f"{Path(file_path).stem}_final{Path(file_path).suffix}"
            )

        return FullProcessTask(
            queued_at=datetime.datetime.now(),
            file_path=file_path,
            output_path=output_path,
        )
