import datetime
import os
import tempfile
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from app.core.bk_asr import transcribe
from app.core.bk_asr.asr_evidence import project_evidence_path
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.vocal_separator import prepare_dialogue_track
from app.core.bk_asr.segmentation_router import (
    extract_protected_segment_ids,
    is_dp_segmented_track,
    normalize_segmentation_backend,
)
from app.core.entities import SEGMENTATION_BACKEND_DP_EXPERIMENTAL, TranscribeTask, TranscribeModelEnum
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.utils.logger import setup_logger
from app.core.utils.performance import measure_stage
from app.core.utils.video_utils import video2audio
from app.core.storage.cache_manager import ServiceUsageManager
from app.core.storage.database import DatabaseManager
from app.core.subtitle_media import remember_media
from app.config import CACHE_PATH
from app.core.utils.cancellation import check_cancelled
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("transcript_thread")


class TranscriptThread(CancellableThread):
    finished = pyqtSignal(TranscribeTask)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)
    MAX_DAILY_ASR_CALLS = 40

    def __init__(self, task: TranscribeTask):
        super().__init__()
        self.task = task
        self._db_manager = None
        self._service_manager = None

    @property
    def db_manager(self):
        if self._db_manager is None:
            self._db_manager = DatabaseManager(CACHE_PATH)
        return self._db_manager

    @db_manager.setter
    def db_manager(self, value):
        self._db_manager = value

    @property
    def service_manager(self):
        if self._service_manager is None:
            self._service_manager = ServiceUsageManager(self.db_manager)
        return self._service_manager

    @service_manager.setter
    def service_manager(self, value):
        self._service_manager = value

    def _validate_output_target(
        self,
        output_path: Path,
        video_path: Path,
        config,
        existing_state: ProjectTranslationState,
        *,
        evidence_track=None,
    ) -> None:
        media_sibling_srt = video_path.parent / f"{video_path.stem}.srt"
        if (
            output_path.is_file()
            and os.path.normcase(os.path.abspath(str(output_path)))
            == os.path.normcase(os.path.abspath(str(media_sibling_srt)))
        ):
            raise RuntimeError(
                self.tr("目标路径与媒体旁已有字幕冲突，已阻止覆盖：{0}").format(output_path.name)
            )
        if extract_protected_segment_ids(existing_state):
            requested_dp = normalize_segmentation_backend(
                getattr(config, "segmentation_backend", None)
            ) == SEGMENTATION_BACKEND_DP_EXPERIMENTAL
            if requested_dp or is_dp_segmented_track(evidence_track):
                raise RuntimeError(
                    self.tr("当前项目包含已人工编辑或冻结的字幕，禁止后台 DP 重分句自动覆盖")
                )
            raise RuntimeError(
                self.tr("当前项目包含已人工编辑或冻结的字幕，已阻止重新转录覆盖原始字幕")
            )

    @cancellable_run
    def run(self):
        temp_file = None
        try:
            logger.info(f"\n===========转录任务开始===========")
            logger.info(f"时间：{datetime.datetime.now()}")

            # 检查视频文件是否存在
            video_path = Path(self.task.file_path)
            if not video_path.exists():
                logger.error(f"视频文件不存在：{video_path}")
                raise ValueError(self.tr("视频文件不存在"))

            # 对于BIJIAN和JIANYING模型，检查服务使用限制
            if self.task.transcribe_config.transcribe_model in [
                TranscribeModelEnum.BIJIAN,
                TranscribeModelEnum.JIANYING,
            ]:
                if not self.service_manager.check_service_available(
                    "asr", self.MAX_DAILY_ASR_CALLS
                ):
                    raise Exception(
                        self.tr("公益ASR服务已达到每日使用限制，建议使用本地转录")
                    )

            # 仅沿用本次视频下载步骤明确返回的字幕文件（禁止盲扫目录以免误用别片字幕）
            downloaded_subtitle = getattr(self.task, "downloaded_subtitle_path", None)
            if self.task.need_next_task and downloaded_subtitle:
                subtitle_file = Path(downloaded_subtitle)
                if subtitle_file.is_file():
                    check_cancelled()
                    self.task.output_path = str(subtitle_file)
                    logger.info(
                        f"字幕文件已下载，跳过转录。使用本次下载的字幕文件：{subtitle_file}"
                    )
                    self.progress.emit(100, self.tr("字幕已下载"))
                    remember_media(subtitle_file, video_path)
                    self.finished.emit(self.task)
                    return

            # 开工前先检查输出目标与受保护行，避免耗完音频提取与 ASR 才拒绝落盘
            output_path = Path(self.task.output_path)
            config = self.task.transcribe_config
            pre_state, _pre_state_path = ProjectTranslationState.load(str(output_path), str(video_path))
            self._validate_output_target(output_path, video_path, config, pre_state)

            self.progress.emit(0, self.tr("提取音频中"))
            logger.info(f"开始转换音频")

            use_separation = (config.transcribe_model == TranscribeModelEnum.FASTER_WHISPER
                              and config.faster_whisper_ff_mdx_kim2)
            with measure_stage(logger, "audio_extraction"):
                dialogue = (
                    prepare_dialogue_track(str(output_path), str(video_path),
                                           progress=lambda message: self.progress_callback(0, message))
                    if use_separation and config.faster_whisper_preserve_source_audio else None
                )
                if dialogue is None:
                    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", dir=app_temp_dir(), delete=False)
                    temp_file.close()
                    if not video2audio(str(video_path), output=temp_file.name, preserve_source_audio=(
                        use_separation and config.faster_whisper_preserve_source_audio
                    )):
                        raise RuntimeError(self.tr("音频转换失败"))
            self.progress.emit(0, self.tr("准备识别引擎"))
            logger.info("开始语音转录")

            # 进行转录，并回调进度。 （传入 transcribe_config）
            with measure_stage(logger, "transcription"):
                asr_data = transcribe(
                    str(dialogue) if dialogue else temp_file.name,
                    self.task.transcribe_config,
                    callback=self.progress_callback,
                    source_name=video_path.name,
                    **({"prepared_dialogue": True} if dialogue else {}),
                )

            # 如果是BIJIAN或JIANYING模型，增加使用次数
            check_cancelled()
            if self.task.transcribe_config.transcribe_model in [
                TranscribeModelEnum.BIJIAN,
                TranscribeModelEnum.JIANYING,
            ]:
                self.service_manager.increment_usage("asr", self.MAX_DAILY_ASR_CALLS)

            # 保存字幕文件
            self.progress.emit(99, self.tr("保存字幕中"))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            check_cancelled()
            evidence_track = getattr(asr_data, "evidence_track", None)
            existing_state, state_path = ProjectTranslationState.load(str(output_path), str(video_path))
            with existing_state.saving(state_path):
                self._validate_output_target(
                    output_path, video_path, config, existing_state, evidence_track=evidence_track
                )
                asr_data.to_srt(save_path=str(output_path))
                if evidence_track is not None:
                    try:
                        ev_path, _pid, _label, _fp = project_evidence_path(str(output_path), str(video_path))
                        evidence_track.save(ev_path)
                    except OSError as exc:
                        logger.warning("保存项目 ASR 证据轨失败（不影响字幕输出）：%s", exc)
            remember_media(output_path, video_path)
            logger.info("字幕文件已保存到: %s", str(output_path))

            check_cancelled()
            self.progress.emit(100, self.tr("转录完成"))
            self.finished.emit(self.task)
        except Exception as e:
            check_cancelled()
            logger.exception("转录过程中发生错误: %s", str(e))
            self.error.emit(str(e))
        finally:
            if self._db_manager is not None:
                try:
                    self._db_manager.close()
                except Exception:
                    pass
                self._db_manager = None
                self._service_manager = None
            # 清理临时文件
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except Exception as e:
                    logger.warning(f"清理临时文件失败: {e}")

    def progress_callback(self, value, message):
        self.cancel_token.check()
        # Reserve 100% for the successfully saved subtitle file.
        progress = max(0, min(int(value), 99))
        self.progress.emit(progress, message)
