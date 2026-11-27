import datetime
import os
import tempfile
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from app.core.bk_asr import transcribe
from app.core.bk_asr.asr_evidence import project_evidence_path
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

    @cancellable_run
    def run(self):
        temp_file = None
        try:
            logger.info(f"\n===========转录任务开始===========")
            logger.info(f"时间：{datetime.datetime.now()}")

            # 检查是否已经存在字幕文件
            # if Path(self.task.output_path).exists():
            #     logger.info("字幕文件已存在，跳过转录")
            #     self.progress.emit(100, self.tr("字幕已存在"))
            #     self.finished.emit(self.task)
            #     return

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

            # 检查是否存在下载的字幕文件（对于视频url的任务，前面可能已下载字幕文件）
            if self.task.need_next_task:
                subtitle_dir = Path(self.task.file_path).parent / "subtitle"
                downloaded_subtitles = (
                    list(subtitle_dir.glob("【下载字幕】*"))
                    if subtitle_dir.exists()
                    else []
                )
                if downloaded_subtitles:
                    check_cancelled()
                    subtitle_file = downloaded_subtitles[0]
                    self.task.output_path = str(
                        subtitle_file
                    )  # 设置task输出路径为下载的字幕文件
                    logger.info(
                        f"字幕文件已下载，跳过转录。找到下载的字幕文件：{subtitle_file}"
                    )
                    self.progress.emit(100, self.tr("字幕已下载"))
                    remember_media(subtitle_file, video_path)
                    self.finished.emit(self.task)
                    return

            self.progress.emit(0, self.tr("提取音频中"))
            logger.info(f"开始转换音频")

            # 转换音频文件
            temp_dir = tempfile.gettempdir()
            temp_file = tempfile.NamedTemporaryFile(
                suffix=".wav", dir=temp_dir, delete=False
            )
            temp_file.close()
            with measure_stage(logger, "audio_extraction"):
                config = self.task.transcribe_config
                preserve_audio = (config.transcribe_model == TranscribeModelEnum.FASTER_WHISPER
                                  and config.faster_whisper_ff_mdx_kim2
                                  and config.faster_whisper_preserve_source_audio)
                is_success = video2audio(str(video_path), output=temp_file.name,
                                         preserve_source_audio=preserve_audio)
                if not is_success:
                    raise RuntimeError(self.tr("音频转换失败"))
            self.progress.emit(0, self.tr("准备识别引擎"))
            logger.info("开始语音转录")

            # 进行转录，并回调进度。 （传入 transcribe_config）
            with measure_stage(logger, "transcription"):
                asr_data = transcribe(
                    temp_file.name,
                    self.task.transcribe_config,
                    callback=self.progress_callback,
                    source_name=video_path.name,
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
            output_path = Path(self.task.output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            check_cancelled()
            evidence_track = getattr(asr_data, "evidence_track", None)
            existing_state, state_path = ProjectTranslationState.load(str(output_path), str(video_path))
            requested_dp = normalize_segmentation_backend(
                getattr(config, "segmentation_backend", None)
            ) == SEGMENTATION_BACKEND_DP_EXPERIMENTAL
            with existing_state.saving(state_path):
                if (output_path.is_file() and (requested_dp or is_dp_segmented_track(evidence_track))
                        and extract_protected_segment_ids(existing_state)):
                    raise RuntimeError(self.tr("当前项目包含已人工编辑或冻结的字幕，禁止后台 DP 重分句自动覆盖"))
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
