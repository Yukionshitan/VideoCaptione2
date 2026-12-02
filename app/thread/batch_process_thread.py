from typing import Dict, Optional
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from pathlib import Path
import queue
import shutil
import time
import threading
from functools import partial, wraps

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData
from app.core.subtitle_media import remember_media
from app.core.task_factory import TaskFactory, clean_subtitle_stem
from app.core.entities import (
    SynthesisConfig,
    TranscribeTask,
    SubtitleTask,
    TranscriptAndSubtitleTask,
    FullProcessTask,
)
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    remember_translation_project,
)
from app.core.utils.video_utils import is_audio_only_media
from app.thread.transcript_thread import TranscriptThread
from app.thread.subtitle_thread import SubtitleThread
from app.thread.video_synthesis_thread import VideoSynthesisThread
from app.core.utils.logger import setup_logger
from app.core.entities import BatchTaskType, BatchTaskStatus

logger = setup_logger("batch_process_thread")


def stage_transition(method):
    """Report asynchronous startup failures to the queue scheduler."""
    @wraps(method)
    def guarded(self, task, *args, **kwargs):
        try:
            return method(self, task, *args, **kwargs)
        except Exception as error:
            logger.exception("批处理阶段启动失败")
            self._on_error_wrapper(task, str(error))
    return guarded


class BatchTask:
    def __init__(
        self,
        file_path: str,
        task_type: BatchTaskType,
        *,
        review_before_synthesis: Optional[bool] = None,
    ):
        self.file_path = file_path
        self.task_type = task_type
        self.status = BatchTaskStatus.WAITING
        self.progress = 0
        self.error_message = ""
        self.review_rows = []
        self.untranslated_rows = []
        self.source_subtitle_path = None
        self.subtitle_output_path = None
        self.subtitle_config = None
        self.synthesis_config: Optional[SynthesisConfig] = None
        self.review_before_synthesis: Optional[bool] = review_before_synthesis
        self.synthesis_only = False
        self.force_synthesis = False
        self.current_thread: Optional[QThread] = None
        self.cancelled = False


class BatchProcessThread(QThread):
    # 信号定义
    task_progress = pyqtSignal(str, int, str)  # file_path, progress, status
    task_error = pyqtSignal(str, str)  # file_path, error_message
    task_completed = pyqtSignal(str)  # file_path
    task_needs_review = pyqtSignal(str, int)  # file_path, missing_count

    def __init__(self):
        super().__init__()
        self.task_queue = queue.Queue()
        self.current_tasks: Dict[str, BatchTask] = {}
        self.max_concurrent_tasks = 1
        self.is_running = False
        self.factory = TaskFactory()
        self.threads = []  # 保存所有创建的线程
        self._retiring_threads = set()
        self._thread_lock = threading.RLock()

    @staticmethod
    def _review_before_synthesis(batch_task: BatchTask) -> bool:
        if batch_task.review_before_synthesis is not None:
            return bool(batch_task.review_before_synthesis)
        return bool(cfg.review_before_synthesis.value)

    def add_task(self, task: BatchTask):
        existing = self.current_tasks.get(task.file_path)
        if existing and existing.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING):
            return False
        if task.review_before_synthesis is None:
            task.review_before_synthesis = bool(cfg.review_before_synthesis.value)
        self.current_tasks[task.file_path] = task
        self.task_queue.put(task)
        if not self.isRunning():
            self.is_running = True
            self.start()
        return True

    def run(self):
        while self.is_running:
            # 检查是否有正在运行的任务数量是否达到上限
            running_tasks = sum(
                1
                for task in list(self.current_tasks.values())
                if task.status == BatchTaskStatus.RUNNING
            )
            with self._thread_lock:
                self._retiring_threads = {thread for thread in self._retiring_threads if thread.isRunning()}
                running_tasks += len(self._retiring_threads)

            if running_tasks < self.max_concurrent_tasks:
                try:
                    # 非阻塞方式获取任务
                    task = self.task_queue.get_nowait()
                    if self.current_tasks.get(task.file_path) is task:
                        self._process_task(task)
                except queue.Empty:
                    time.sleep(0.1)  # 避免CPU过度使用
            else:
                time.sleep(0.1)

    def _process_task(self, batch_task: BatchTask):
        try:
            if not self._active(batch_task):
                return
            batch_task.status = BatchTaskStatus.RUNNING
            self.task_progress.emit(
                batch_task.file_path, 0, str(BatchTaskStatus.RUNNING)
            )

            if batch_task.synthesis_only:
                self._handle_synthesis_only_task(batch_task)
            elif batch_task.task_type == BatchTaskType.TRANSCRIBE:
                self._handle_transcribe_task(batch_task)
            elif batch_task.task_type == BatchTaskType.SUBTITLE:
                self._handle_subtitle_task(batch_task)
            elif batch_task.task_type == BatchTaskType.TRANS_SUB:
                self._handle_trans_sub_task(batch_task)
            elif batch_task.task_type == BatchTaskType.FULL_PROCESS:
                self._handle_full_process_task(batch_task)

        except Exception as e:
            if not self._active(batch_task):
                return
            logger.exception(f"处理任务失败: {str(e)}")
            batch_task.status = BatchTaskStatus.FAILED
            batch_task.error_message = str(e)
            self.task_error.emit(batch_task.file_path, str(e))

    def _active(self, task):
        return not task.cancelled and self.current_tasks.get(task.file_path, task) is task

    def _track_thread(self, task, thread):
        with self._thread_lock:
            self.threads = [old for old in self.threads if old.isRunning()]
            self.threads.append(thread)
        # Cancellation may race with stage construction in the queue thread.
        if not self._active(task):
            with self._thread_lock:
                self._retiring_threads.add(thread)
            thread.stop()

    def _on_progress_wrapper(self, batch_task: BatchTask, progress: int, message: str):
        """进度信号包装器"""
        if not self._active(batch_task):
            return
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _on_error_wrapper(self, batch_task: BatchTask, error: str):
        """错误信号包装器"""
        if not self._active(batch_task):
            return
        batch_task.status = BatchTaskStatus.FAILED
        batch_task.error_message = error
        self.task_error.emit(batch_task.file_path, error)

    def _on_finished_wrapper(self, batch_task: BatchTask, *result):
        """完成信号包装器"""
        if not self._active(batch_task):
            return
        if result and isinstance(result[0], TranscribeTask):
            batch_task.subtitle_output_path = result[0].output_path
        batch_task.status = BatchTaskStatus.COMPLETED
        batch_task.synthesis_only = False
        batch_task.progress = 100
        self.task_completed.emit(batch_task.file_path)
        with self._thread_lock:
            if batch_task.current_thread in self.threads:
                self.threads.remove(batch_task.current_thread)

    def _handle_transcribe_task(self, batch_task: BatchTask):
        # self.max_concurrent_tasks = 3
        task = self.factory.create_transcribe_task(batch_task.file_path)
        batch_task.subtitle_output_path = task.output_path
        thread = TranscriptThread(task)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        thread.progress.connect(
            partial(self._on_progress_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self._on_finished_wrapper, batch_task), Qt.QueuedConnection
        )

        thread.start()

    def _handle_subtitle_task(self, batch_task: BatchTask):
        logger.info(f"开始处理字幕任务: {batch_task.file_path}")

        task = self.factory.create_subtitle_task(batch_task.file_path)
        batch_task.subtitle_output_path = task.output_path
        thread = SubtitleThread(task)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        thread.progress.connect(
            partial(self._on_progress_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self._on_finished_wrapper, batch_task), Qt.QueuedConnection
        )

        thread.start()

    def _handle_trans_sub_task(self, batch_task: BatchTask):
        task = self.factory.create_transcript_and_subtitle_task(batch_task.file_path)
        trans_task = self.factory.create_transcribe_task(
            batch_task.file_path, need_next_task=True
        )
        batch_task.subtitle_output_path = trans_task.output_path
        thread = TranscriptThread(trans_task)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        thread.progress.connect(
            partial(self._on_trans_sub_progress_wrapper, batch_task),
            Qt.QueuedConnection,
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self._on_trans_sub_finished_wrapper, batch_task),
            Qt.QueuedConnection,
        )

        thread.start()

    def _on_trans_sub_progress_wrapper(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """转录+字幕任务进度包装器"""
        if not self._active(batch_task):
            return
        progress = progress // 2  # 转录占50%进度
        self.task_progress.emit(batch_task.file_path, progress, message)

    @stage_transition
    def _on_trans_sub_finished_wrapper(
        self, batch_task: BatchTask, task: TranscribeTask
    ):
        """转录+字幕任务转录完成包装器"""
        if not self._active(batch_task):
            return
        with self._thread_lock:
            if batch_task.current_thread in self.threads:
                self.threads.remove(batch_task.current_thread)

        # 创建字幕任务（转录+字幕模式无需合成视频，直接输出外挂 .srt 到视频目录）
        subtitle_task = self.factory.create_subtitle_task(
            task.output_path,
            batch_task.file_path,
            need_next_task=True,
            soft_subtitle=True,
            stage_for_review=False,
        )
        batch_task.subtitle_output_path = subtitle_task.output_path
        thread = SubtitleThread(subtitle_task)
        thread.skipped_summary.connect(batch_task.review_rows.extend, Qt.QueuedConnection)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        from functools import partial

        thread.progress.connect(
            partial(self._on_trans_sub_subtitle_progress_wrapper, batch_task),
            Qt.QueuedConnection,
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self._on_finished_wrapper, batch_task), Qt.QueuedConnection
        )

        thread.start()

    def _on_trans_sub_subtitle_progress_wrapper(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """转录+字幕任务字幕进度包装器"""
        if not self._active(batch_task):
            return
        progress = 50 + progress // 2  # 字幕处理占后50%进度
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _handle_full_process_task(self, batch_task: BatchTask):
        task = self.factory.create_full_process_task(batch_task.file_path)
        # 首先创建转录任务
        trans_task = self.factory.create_transcribe_task(
            batch_task.file_path, need_next_task=True
        )
        batch_task.subtitle_output_path = trans_task.output_path
        thread = TranscriptThread(trans_task)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        thread.progress.connect(
            partial(self.on_full_process_progress, batch_task), Qt.QueuedConnection
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self.on_full_process_finished, batch_task), Qt.QueuedConnection
        )

        thread.start()

    def on_full_process_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务的转录进度"""
        if self._active(batch_task) and batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = progress // 3  # 转录占33%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    @stage_transition
    def on_full_process_finished(self, batch_task: BatchTask, task: TranscribeTask):
        """处理转录完成后开始字幕任务"""
        if not self._active(batch_task):
            return
        with self._thread_lock:
            if batch_task.current_thread in self.threads:
                self.threads.remove(batch_task.current_thread)

        # 转录完成后创建字幕任务，并锁定本次任务启动时的合成输出模式与审校策略
        if batch_task.review_before_synthesis is None:
            batch_task.review_before_synthesis = bool(cfg.review_before_synthesis.value)
        batch_task.source_subtitle_path = task.output_path
        batch_task.synthesis_config = SynthesisConfig(
            need_video=cfg.need_video.value,
            soft_subtitle=cfg.soft_subtitle.value,
            video_bitrate_mbps=cfg.video_bitrate_mbps.value,
            video_codec=cfg.video_codec.value,
            video_encoder=cfg.video_encoder.value,
        )
        subtitle_task = self.factory.create_subtitle_task(
            task.output_path,
            batch_task.file_path,
            need_next_task=True,
            soft_subtitle=batch_task.synthesis_config.soft_subtitle,
            stage_for_review=batch_task.review_before_synthesis,
        )
        batch_task.subtitle_output_path = subtitle_task.output_path
        batch_task.subtitle_config = subtitle_task.subtitle_config
        thread = SubtitleThread(subtitle_task)
        thread.skipped_summary.connect(batch_task.review_rows.extend, Qt.QueuedConnection)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        thread.progress.connect(
            partial(self.on_full_process_subtitle_progress, batch_task),
            Qt.QueuedConnection,
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self.on_full_process_subtitle_finished, batch_task,
                    subtitle_config=subtitle_task.subtitle_config),
            Qt.QueuedConnection,
        )

        thread.start()

    def on_full_process_subtitle_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务中字幕部分的进度"""
        if self._active(batch_task) and batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = 33 + progress // 3  # 字幕处理占中间33%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    @staticmethod
    def _publish_staged_soft_subtitle(
        batch_task: BatchTask,
        video_path: str,
        subtitle_path: str,
        *,
        subtitle_config=None,
    ) -> str:
        """Publish a staged work-dir subtitle (.srt or .ass) as video-beside SRT with full state & layout export."""
        if not video_path or not subtitle_path:
            return subtitle_path
        src = Path(subtitle_path)
        if not src.is_file():
            raise FileNotFoundError(f"找不到待发布的字幕文件：{subtitle_path}")
        dest = Path(video_path).parent / f"{clean_subtitle_stem(subtitle_path, video_path)}.srt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        source_path = batch_task.source_subtitle_path or subtitle_path
        layout = (
            getattr(subtitle_config, "subtitle_layout", None)
            or cfg.subtitle_layout.value
        )
        style_str = (
            getattr(subtitle_config, "subtitle_style", None)
            or TaskFactory.get_subtitle_style(cfg.subtitle_style_name.value)
        )
        need_translate = (
            bool(getattr(subtitle_config, "need_translate", False))
            if subtitle_config is not None
            else bool(cfg.need_translate.value)
        )
        export_all = (
            bool(getattr(subtitle_config, "export_all_layouts", False))
            if subtitle_config is not None
            else bool(cfg.export_all_layouts.value)
        )

        asr_data = ASRData.from_subtitle_file(str(src), include_ignored=True)
        state, state_path = ProjectTranslationState.load(source_path, video_path)
        state.restore_into_segments(asr_data.segments)

        with state.saving(state_path):
            if src.resolve() != dest.resolve():
                if src.suffix.lower() == ".srt":
                    tmp = dest.with_name(f".{dest.name}.tmp")
                    try:
                        shutil.copy2(src, tmp)
                        tmp.replace(dest)
                    finally:
                        if tmp.exists():
                            try:
                                tmp.unlink()
                            except OSError:
                                pass
                else:
                    asr_data.save(save_path=str(dest), ass_style=style_str, layout=layout)
            remember_media(str(dest), video_path)
            remember_translation_project(str(dest), source_path, video_path)
            if Path(source_path).is_file() and Path(source_path).resolve() != dest.resolve():
                state.record_reviewed_subtitle(
                    Path(source_path), dest, [seg.segment_id for seg in asr_data.segments]
                )

        if need_translate and export_all:
            stem = clean_subtitle_stem(source_path, video_path)
            primary_resolved = dest.resolve()
            for extra_layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
                extra_path = dest.parent / f"{stem}-{extra_layout}.srt"
                if extra_path.resolve() == primary_resolved:
                    continue
                asr_data.save(save_path=str(extra_path), ass_style=style_str, layout=extra_layout)
                remember_media(str(extra_path), video_path)
                remember_translation_project(str(extra_path), source_path, video_path)

        if not dest.is_file():
            raise RuntimeError(f"未能生成目标字幕文件：{dest}")
        batch_task.subtitle_output_path = str(dest)
        return str(dest)

    @staticmethod
    def _find_remaining_untranslated_rows(batch_task: BatchTask, subtitle_path: str) -> list[str]:
        """Re-inspect the latest saved subtitle file and project state for remaining missing translations."""
        sub_cfg = batch_task.subtitle_config
        need_translate = (
            bool(getattr(sub_cfg, "need_translate", False))
            if sub_cfg is not None
            else bool(cfg.need_translate.value)
        )
        layout = (
            getattr(sub_cfg, "subtitle_layout", None)
            or cfg.subtitle_layout.value
        )
        if not need_translate or layout == "仅原文":
            return []
        if not subtitle_path or not Path(subtitle_path).is_file():
            return []
        try:
            asr_data = ASRData.from_subtitle_file(subtitle_path, include_ignored=True)
            source = batch_task.source_subtitle_path or subtitle_path
            state, _ = ProjectTranslationState.load(source, batch_task.file_path)
            state.restore_into_segments(asr_data.segments)
        except Exception:
            return []
        return [
            str(i)
            for i, seg in enumerate(asr_data.segments, 1)
            if seg.review_status != "ignored"
            and (seg.text or "").strip()
            and not (seg.translated_text or "").strip()
        ]

    def _resolve_latest_subtitle_for_synthesis(self, batch_task: BatchTask) -> str:
        """Pick up updated reviewed output if the user edited and saved the subtitle in Review."""
        source = batch_task.source_subtitle_path or batch_task.subtitle_output_path
        if source and Path(source).is_file():
            try:
                state, _ = ProjectTranslationState.load(source, batch_task.file_path)
                reviewed = state.reviewed_output_for(Path(source))
                if reviewed is not None and reviewed.is_file():
                    batch_task.subtitle_output_path = str(reviewed)
                    return str(reviewed)
            except Exception:
                pass
        return batch_task.subtitle_output_path or source or ""

    def resume_synthesis(self, file_path: str, *, force: bool = False) -> bool:
        """Resume a paused NEEDS_REVIEW batch item from synthesis only after verifying no missing translations."""
        task = self.current_tasks.get(file_path)
        if task is None or task.status not in (BatchTaskStatus.NEEDS_REVIEW, BatchTaskStatus.FAILED):
            return False
        latest_sub = self._resolve_latest_subtitle_for_synthesis(task)
        if not latest_sub:
            return False
        if not force and self._review_before_synthesis(task) and Path(latest_sub).is_file():
            remaining = self._find_remaining_untranslated_rows(task, latest_sub)
            if remaining:
                task.status = BatchTaskStatus.NEEDS_REVIEW
                task.untranslated_rows = remaining
                task.synthesis_only = True
                self.task_needs_review.emit(task.file_path, len(remaining))
                return False
        task.cancelled = False
        task.error_message = ""
        task.review_rows = []
        task.untranslated_rows = []
        task.synthesis_only = True
        task.force_synthesis = bool(force)
        task.status = BatchTaskStatus.WAITING
        self.task_queue.put(task)
        if not self.isRunning():
            self.is_running = True
            self.start()
        return True

    @stage_transition
    def _handle_synthesis_only_task(self, batch_task: BatchTask):
        """Run only the final synthesis/publish stage for an already-reviewed batch task."""
        if not self._active(batch_task):
            return
        latest_sub = self._resolve_latest_subtitle_for_synthesis(batch_task)
        if not latest_sub or not Path(latest_sub).is_file():
            raise FileNotFoundError(f"找不到可用于合成的字幕文件：{latest_sub}")
        if not batch_task.force_synthesis and self._review_before_synthesis(batch_task):
            remaining = self._find_remaining_untranslated_rows(batch_task, latest_sub)
            if remaining:
                batch_task.status = BatchTaskStatus.NEEDS_REVIEW
                batch_task.progress = 66
                batch_task.untranslated_rows = remaining
                batch_task.synthesis_only = True
                batch_task.current_thread = None
                self.task_needs_review.emit(batch_task.file_path, len(remaining))
                return
        self._start_full_process_synthesis(
            batch_task,
            batch_task.file_path,
            latest_sub,
            subtitle_config=batch_task.subtitle_config,
        )

    def _start_full_process_synthesis(
        self, batch_task: BatchTask, video_path: str, subtitle_path: str, *, subtitle_config=None
    ):
        synthesis_task = self.factory.create_synthesis_task(
            video_path,
            subtitle_path,
            need_next_task=True,
            synthesis_config=batch_task.synthesis_config,
            subtitle_config=subtitle_config,
        )
        if not synthesis_task.synthesis_config.should_render_video:
            if (
                (synthesis_task.synthesis_config.soft_subtitle or is_audio_only_media(video_path))
                and subtitle_path
                and Path(subtitle_path).is_file()
            ):
                self._publish_staged_soft_subtitle(
                    batch_task, video_path, subtitle_path, subtitle_config=subtitle_config
                )
            batch_task.synthesis_only = False
            batch_task.force_synthesis = False
            self._on_finished_wrapper(batch_task)
            return
        thread = VideoSynthesisThread(synthesis_task)
        batch_task.current_thread = thread

        # Register ownership before starting, including cancelled workers.
        self._track_thread(batch_task, thread)

        thread.progress.connect(
            partial(self.on_full_process_synthesis_progress, batch_task),
            Qt.QueuedConnection,
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task), Qt.QueuedConnection
        )
        thread.finished.connect(
            partial(self._on_finished_wrapper, batch_task), Qt.QueuedConnection
        )

        thread.start()

    @stage_transition
    def on_full_process_subtitle_finished(
        self, batch_task: BatchTask, video_path: str, subtitle_path: str, *, subtitle_config=None
    ):
        """处理字幕完成后开始视频合成任务（开启审校且存在缺译时暂停为待补翻，不强行合成）"""
        if not self._active(batch_task):
            return
        prev_thread = batch_task.current_thread
        with self._thread_lock:
            if prev_thread in self.threads:
                self.threads.remove(prev_thread)

        untranslated = list(getattr(prev_thread, "untranslated_rows", ()) or ())
        translate_skips = [
            str(entry.get("row_key", ""))
            for entry in (batch_task.review_rows or ())
            if entry.get("stage") == "translate" and entry.get("row_key")
        ]
        missing_keys = sorted(
            set(untranslated) | set(translate_skips),
            key=lambda k: (int(k) if k.isdigit() else 0, k),
        )
        batch_task.untranslated_rows = missing_keys
        batch_task.subtitle_output_path = subtitle_path
        if subtitle_config is not None:
            batch_task.subtitle_config = subtitle_config

        if self._review_before_synthesis(batch_task) and missing_keys:
            batch_task.status = BatchTaskStatus.NEEDS_REVIEW
            batch_task.progress = 66
            batch_task.synthesis_only = True
            batch_task.current_thread = None
            logger.info(
                "批量任务 %s 存在 %d 行缺译，已暂停于待补翻状态（不启动合成），队列继续处理下一项",
                batch_task.file_path,
                len(missing_keys),
            )
            self.task_needs_review.emit(batch_task.file_path, len(missing_keys))
            return

        self._start_full_process_synthesis(
            batch_task,
            video_path,
            subtitle_path,
            subtitle_config=subtitle_config,
        )

    def on_full_process_synthesis_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务中视频合成部分的进度"""
        if self._active(batch_task) and batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = 66 + progress // 3  # 视频合成占最后34%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    def stop_task(self, file_path: str):
        if file_path in self.current_tasks:
            task = self.current_tasks[file_path]
            task.cancelled = True
            if task.current_thread:
                with self._thread_lock:
                    self._retiring_threads.add(task.current_thread)
                if hasattr(task.current_thread, "stop"):
                    task.current_thread.stop()
            del self.current_tasks[file_path]
            # 从队列中移除任务
            with self.task_queue.mutex:
                for queued_task in list(self.task_queue.queue):
                    if queued_task.file_path == file_path:
                        self.task_queue.queue.remove(queued_task)

    def stop_all(self):
        self.is_running = False
        for task in list(self.current_tasks.values()):
            task.cancelled = True
        # The queue loop sleeps at most 100ms; never wait for media/API work
        # on the GUI thread. CancellableThread retains still-running workers.
        self.wait(500)
        # 停止所有线程
        with self._thread_lock:
            threads = list(self.threads)
            self._retiring_threads.update(threads)
        for thread in threads:
            if hasattr(thread, "stop"):
                thread.stop()
        with self._thread_lock:
            self.threads = [thread for thread in self.threads if thread.isRunning()]
        self.current_tasks.clear()
        # 清空任务队列
        with self.task_queue.mutex:
            self.task_queue.queue.clear()
