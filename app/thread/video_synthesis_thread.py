import datetime
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from app.core.entities import SynthesisTask
from app.core.utils.logger import setup_logger
from app.core.utils.video_utils import add_subtitles
from app.core.utils.cancellation import check_cancelled
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("video_synthesis_thread")


class VideoSynthesisThread(CancellableThread):
    finished = pyqtSignal(SynthesisTask)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)

    def __init__(self, task: SynthesisTask):
        super().__init__()
        self.task = task
        logger.debug(f"初始化 VideoSynthesisThread，任务: {self.task}")

    @cancellable_run
    def run(self):
        try:
            logger.info(f"\n===========视频合成任务开始===========")
            logger.info(f"时间：{datetime.datetime.now()}")
            video_file = self.task.video_path
            subtitle_file = self.task.subtitle_path
            output_path = self.task.output_path
            config = self.task.synthesis_config

            if not config.should_render_video:
                check_cancelled()
                self.task.output_path = None
                message = self.tr("已跳过视频合成")
                if config.soft_subtitle and config.need_video:
                    if not subtitle_file or not Path(subtitle_file).is_file():
                        raise FileNotFoundError(self.tr("字幕文件不存在"))
                    message = self.tr("字幕文件已就绪")
                logger.info(message)
                self.progress.emit(100, message)
                self.finished.emit(self.task)
                return

            logger.info(f"开始合成视频: {video_file}")
            self.progress.emit(5, self.tr("正在合成"))

            rendered = add_subtitles(
                video_file,
                subtitle_file,
                output_path,
                vcodec=config.ffmpeg_encoder,
                progress_callback=self.progress_callback,
                video_bitrate_mbps=config.video_bitrate_mbps,
                overwrite=self.task.overwrite_output,
            )
            if isinstance(rendered, (str, Path)):
                self.task.output_path = output_path = str(rendered)

            check_cancelled()
            if not Path(output_path).is_file() or Path(output_path).stat().st_size == 0:
                raise RuntimeError(self.tr("合成未生成有效的视频文件"))

            self.progress.emit(100, self.tr("合成完成"))
            logger.info(f"视频合成完成，保存路径: {output_path}")

            self.finished.emit(self.task)
        except Exception as e:
            check_cancelled()
            logger.exception(f"视频合成失败: {e}")
            self.error.emit(str(e))

    def progress_callback(self, value, message):
        self.cancel_token.check()
        progress = max(5, min(int(5 + float(value) * 0.95), 99))
        logger.debug(f"合成进度: {progress}% - {message}")
        self.progress.emit(progress, str(progress) + "% " + message)
