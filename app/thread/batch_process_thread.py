from typing import Dict, Optional
from PyQt5.QtCore import QThread, pyqtSignal, Qt
import os
from pathlib import Path
import queue
import time
import threading
from functools import partial, wraps

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, reserve_srt_output
from app.core.subtitle_media import remember_media
from app.core.task_factory import TaskFactory, clean_subtitle_stem
from app.core.task_scheduler import (
    ResourceLane,
    TaskScheduler,
    classify_subtitle_lane,
    classify_synthesis_lane,
    classify_transcribe_lane,
)
from app.core.entities import (
    SynthesisConfig,
    SynthesisTask,
    TranscribeTask,
    SubtitleTask,
    TranscriptAndSubtitleTask,
    FullProcessTask,
)
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    _restore_srt_orientation,
    remember_translation_project,
)
from app.core.utils.video_utils import is_audio_only_media
from app.core.utils.atomic_io import restore_file, snapshot_file
from app.thread.transcript_thread import TranscriptThread
from app.thread.subtitle_thread import SubtitleThread
from app.thread.video_synthesis_thread import VideoSynthesisThread
from app.core.utils.logger import setup_logger
from app.core.entities import BatchTaskType, BatchTaskStatus

logger = setup_logger("batch_process_thread")


def _same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(os.path.realpath(left)) == os.path.normcase(os.path.realpath(right))


def _reserve_srt_output(requested: Path, source: Path) -> Path:
    """Claim a new output exclusively, even for concurrent batches sharing a video stem."""
    return reserve_srt_output(requested, (source,))


def stage_transition(method):
    """Report asynchronous startup failures to the queue scheduler."""
    @wraps(method)
    def guarded(self, task, *args, **kwargs):
        try:
            return method(self, task, *args, **kwargs)
        except Exception as error:
            logger.exception("批处理阶段启动失败")
            # Constructing the next stage can fail after the previous permit was released.
            generation = kwargs.get("generation") if task.active_generation is not None else None
            self._on_error_wrapper(task, str(error), generation=generation)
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
        self.stale_rows = []
        self.source_subtitle_path = None
        self.subtitle_output_path = None
        self.video_output_path = None
        self.subtitle_config = None
        self.synthesis_config: Optional[SynthesisConfig] = None
        self.review_before_synthesis: Optional[bool] = review_before_synthesis
        self.synthesis_only = False
        self.force_synthesis = False
        self.current_thread: Optional[QThread] = None
        self.cancelled = False
        self.active_generation: Optional[int] = None
        self.pending_transcribe_task: Optional[TranscribeTask] = None
        self.pending_subtitle_task: Optional[SubtitleTask] = None


class BatchProcessThread(QThread):
    # 信号定义
    task_progress = pyqtSignal(str, int, str)  # file_path, progress, status
    task_error = pyqtSignal(str, str)  # file_path, error_message
    task_completed = pyqtSignal(str)  # file_path
    task_needs_review = pyqtSignal(str, int)  # file_path, missing_count
    task_checkpoint = pyqtSignal()

    def __init__(self, *, scheduler: Optional[TaskScheduler] = None):
        super().__init__()
        self.scheduler = scheduler or TaskScheduler()
        self.task_queue = queue.Queue()
        self.current_tasks: Dict[str, BatchTask] = {}
        self.max_concurrent_tasks = self.scheduler.effective_capacity(ResourceLane.GPU)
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

    @staticmethod
    def _merge_skipped_rows(batch_task: BatchTask, rows) -> None:
        if not rows:
            return
        for entry in rows:
            if entry not in batch_task.review_rows:
                batch_task.review_rows.append(entry)

    def _owns_callback(
        self, batch_task: BatchTask, generation: Optional[int] = None
    ) -> bool:
        return self._active(batch_task) and (
            generation is None or generation == batch_task.active_generation
        )

    def _accept_stage_end(self, batch_task: BatchTask, generation: Optional[int]) -> bool:
        if not self._owns_callback(batch_task, generation):
            if generation is not None:
                self.scheduler.release(batch_task.file_path, generation=generation)
            return False
        with self._thread_lock:
            if batch_task.current_thread in self.threads:
                self.threads.remove(batch_task.current_thread)
        return True

    def _prepare_entry_stage(self, batch_task: BatchTask) -> tuple[ResourceLane, str]:
        """Snapshot stage config/task once at enqueue time so lane routing and worker execution always match."""
        if batch_task.synthesis_only:
            if batch_task.synthesis_config is None:
                batch_task.synthesis_config = SynthesisConfig(
                    need_video=cfg.need_video.value,
                    soft_subtitle=cfg.soft_subtitle.value,
                    video_bitrate_mbps=cfg.video_bitrate_mbps.value,
                    video_codec=cfg.video_codec.value,
                    video_encoder=cfg.video_encoder.value,
                )
            return (
                classify_synthesis_lane(
                    batch_task.synthesis_config, video_path=batch_task.file_path
                ),
                "synthesis",
            )
        if batch_task.task_type == BatchTaskType.SUBTITLE:
            sub_task = self.factory.create_subtitle_task(batch_task.file_path)
            batch_task.pending_subtitle_task = sub_task
            batch_task.subtitle_config = sub_task.subtitle_config
            batch_task.subtitle_output_path = sub_task.output_path
            lane = classify_subtitle_lane(
                sub_task.subtitle_config,
                subtitle_path=sub_task.subtitle_path,
                video_path=sub_task.video_path,
            )
            return lane, "subtitle"

        trans_task = self.factory.create_transcribe_task(
            batch_task.file_path,
            need_next_task=(batch_task.task_type != BatchTaskType.TRANSCRIBE),
        )
        batch_task.pending_transcribe_task = trans_task
        batch_task.subtitle_output_path = trans_task.output_path
        lane = classify_transcribe_lane(trans_task.transcribe_config)
        return lane, "transcribe"

    def _drain_ingress_queue(self) -> None:
        while True:
            try:
                task = self.task_queue.get_nowait()
            except queue.Empty:
                return
            if not self._active(task):
                continue
            try:
                lane, stage = self._prepare_entry_stage(task)
                if not self._active(task):
                    continue
                logger.debug(
                    "批处理任务入队 file=%s lane=%s stage=%s",
                    task.file_path,
                    lane.value,
                    stage,
                )
                self.scheduler.submit(
                    task.file_path,
                    lane,
                    stage,
                    partial(self._process_task, task),
                    payload=task,
                    pass_generation=True,
                )
            except Exception as error:
                logger.exception("批处理任务分类或入队失败: %s", task.file_path)
                self._on_error_wrapper(task, str(error))

    def _release_task_lane(
        self,
        batch_task: BatchTask,
        *,
        generation: Optional[int] = None,
        retiring_worker=None,
    ) -> Optional[ResourceLane]:
        effective_gen = (
            generation if generation is not None else batch_task.active_generation
        )
        if not self._active(batch_task):
            if effective_gen is None:
                return None
            released = self.scheduler.release(
                batch_task.file_path,
                generation=effective_gen,
                retiring_worker=retiring_worker,
            )
        else:
            released = self.scheduler.release(
                batch_task.file_path,
                generation=effective_gen,
                retiring_worker=retiring_worker,
            )
            if released is not None and (
                effective_gen is None or batch_task.active_generation == effective_gen
            ):
                batch_task.active_generation = None
        if released is not None and not self.isRunning():
            self.scheduler.dispatch(released)
        return released

    def _schedule_next_stage(
        self,
        batch_task: BatchTask,
        lane: ResourceLane,
        stage: str,
        runner,
        *,
        wait_progress: Optional[int] = None,
    ) -> None:
        def _guarded_runner(gen: int):
            if not self._active(batch_task):
                self._release_task_lane(batch_task, generation=gen)
                return
            batch_task.active_generation = gen
            try:
                runner(gen)
            except Exception as error:
                logger.exception("批处理阶段启动失败")
                self._on_error_wrapper(batch_task, str(error), generation=gen)

        self.scheduler.submit(
            batch_task.file_path,
            lane,
            stage,
            _guarded_runner,
            payload=batch_task,
            pass_generation=True,
        )
        dispatched = self.scheduler.dispatch(lane)
        if dispatched == 0 and self._active(batch_task) and wait_progress is not None:
            self.task_progress.emit(
                batch_task.file_path,
                wait_progress,
                f"等待{lane.label}...",
            )

    def add_task(self, task: BatchTask):
        existing = self.current_tasks.get(task.file_path)
        if existing and existing.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING):
            return False
        if task.review_before_synthesis is None:
            task.review_before_synthesis = bool(cfg.review_before_synthesis.value)
        self.current_tasks[task.file_path] = task
        self.task_queue.put(task)
        self.scheduler.notify()
        if not self.isRunning():
            self.is_running = True
            self.start()
        return True

    def run(self):
        while self.is_running:
            self._drain_ingress_queue()
            with self._thread_lock:
                self._retiring_threads = {
                    thread for thread in self._retiring_threads if thread.isRunning()
                }
            self.scheduler.prune_retiring()
            try:
                dispatched = self.scheduler.dispatch()
            except Exception:
                logger.exception("批处理调度派发异常，继续调度剩余任务")
                dispatched = 0
            if dispatched == 0:
                self.scheduler.wait_for_event(timeout=0.05)

    def _process_task(
        self, batch_task: BatchTask, generation: Optional[int] = None
    ):
        gen = generation
        try:
            if not self._active(batch_task):
                self._release_task_lane(batch_task, generation=gen)
                return
            batch_task.active_generation = gen
            batch_task.status = BatchTaskStatus.RUNNING
            self.task_progress.emit(
                batch_task.file_path, 0, str(BatchTaskStatus.RUNNING)
            )

            if batch_task.synthesis_only:
                self._handle_synthesis_only_task(batch_task, generation=gen)
            elif batch_task.task_type == BatchTaskType.TRANSCRIBE:
                self._handle_transcribe_task(batch_task, generation=gen)
            elif batch_task.task_type == BatchTaskType.SUBTITLE:
                self._handle_subtitle_task(batch_task, generation=gen)
            elif batch_task.task_type == BatchTaskType.TRANS_SUB:
                self._handle_trans_sub_task(batch_task, generation=gen)
            elif batch_task.task_type == BatchTaskType.FULL_PROCESS:
                self._handle_full_process_task(batch_task, generation=gen)

        except Exception as e:
            self._release_task_lane(batch_task, generation=gen)
            if not self._active(batch_task):
                return
            logger.exception(f"处理任务失败: {str(e)}")
            batch_task.status = BatchTaskStatus.FAILED
            batch_task.error_message = str(e)
            self.task_error.emit(batch_task.file_path, str(e))

    def _active(self, task):
        return not task.cancelled and self.current_tasks.get(task.file_path, task) is task

    def _track_thread(self, task, thread, *, generation: Optional[int] = None):
        with self._thread_lock:
            self.threads = [old for old in self.threads if old.isRunning()]
            self.threads.append(thread)
        # Cancellation may race with stage construction in the queue thread.
        if not self._active(task):
            with self._thread_lock:
                self._retiring_threads.add(thread)
            effective_gen = (
                generation if generation is not None else task.active_generation
            )
            if effective_gen is not None:
                self.scheduler.cancel(
                    task.file_path, generation=effective_gen, retiring_worker=thread
                )
            elif self.current_tasks.get(task.file_path) is None:
                self.scheduler.cancel(task.file_path, retiring_worker=thread)
            thread.stop()

    def _on_progress_wrapper(self, batch_task: BatchTask, progress: int, message: str):
        """进度信号包装器"""
        if not self._active(batch_task):
            return
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _report_stage_progress(self, batch_task, generation, on_progress, value, message):
        if self._owns_callback(batch_task, generation):
            on_progress(batch_task, value, message)

    def _on_skipped_summary_wrapper(
        self, batch_task: BatchTask, rows, *, generation: Optional[int] = None
    ):
        """在主线程 QObject 上接收字幕跳过明细，避免调度线程无事件循环导致丢消息"""
        if not self._owns_callback(batch_task, generation):
            return
        self._merge_skipped_rows(batch_task, rows)

    def _on_error_wrapper(
        self, batch_task: BatchTask, error: str, *, generation: Optional[int] = None
    ):
        """错误信号包装器"""
        if not self._accept_stage_end(batch_task, generation):
            return
        batch_task.current_thread = None
        effective_gen = (
            generation if generation is not None else batch_task.active_generation
        )
        batch_task.active_generation = None
        if effective_gen is not None:
            self.scheduler.cancel(batch_task.file_path, generation=effective_gen)
        else:
            self.scheduler.cancel(batch_task.file_path)
        if not self.isRunning():
            self.scheduler.dispatch()
        batch_task.status = BatchTaskStatus.FAILED
        batch_task.error_message = error
        self.task_error.emit(batch_task.file_path, error)

    def _on_finished_wrapper(
        self, batch_task: BatchTask, *result, generation: Optional[int] = None
    ):
        """完成信号包装器"""
        if not self._accept_stage_end(batch_task, generation):
            return
        prev_thread = batch_task.current_thread
        batch_task.current_thread = None
        self._merge_skipped_rows(
            batch_task, getattr(prev_thread, "skipped_items", ()) or ()
        )
        self._release_task_lane(batch_task, generation=generation)
        if result and isinstance(result[0], TranscribeTask):
            batch_task.subtitle_output_path = result[0].output_path
        elif batch_task.task_type == BatchTaskType.SUBTITLE and len(result) == 2:
            # SubtitleThread returns the actual path chosen under the project lock.
            batch_task.subtitle_output_path = result[1]
        elif result and isinstance(result[0], SynthesisTask):
            batch_task.video_output_path = result[0].output_path
        batch_task.status = BatchTaskStatus.COMPLETED
        batch_task.synthesis_only = False
        batch_task.progress = 100
        self.task_completed.emit(batch_task.file_path)

    def _start_worker(
        self,
        batch_task: BatchTask,
        thread,
        *,
        on_progress,
        on_finished,
        finished_kwargs: Optional[dict] = None,
        generation: Optional[int] = None,
        connect_skipped_summary: bool = False,
    ) -> None:
        """Register ownership, wire generation-bound signals on GUI QObject, and start a worker."""
        batch_task.current_thread = thread
        self._track_thread(batch_task, thread, generation=generation)
        if not self._active(batch_task):
            return
        if connect_skipped_summary and hasattr(thread, "skipped_summary"):
            thread.skipped_summary.connect(
                partial(
                    self._on_skipped_summary_wrapper,
                    batch_task,
                    generation=generation,
                ),
                Qt.QueuedConnection,
            )
        thread.progress.connect(
            partial(self._report_stage_progress, batch_task, generation, on_progress),
            Qt.QueuedConnection,
        )
        thread.error.connect(
            partial(self._on_error_wrapper, batch_task, generation=generation),
            Qt.QueuedConnection,
        )
        extra = dict(finished_kwargs or {})
        extra["generation"] = generation
        thread.finished.connect(
            partial(on_finished, batch_task, **extra),
            Qt.QueuedConnection,
        )
        thread.start()

    def _handle_transcribe_task(
        self, batch_task: BatchTask, *, generation: Optional[int] = None
    ):
        task = batch_task.pending_transcribe_task
        batch_task.pending_transcribe_task = None
        if task is None:
            task = self.factory.create_transcribe_task(batch_task.file_path)
        batch_task.subtitle_output_path = task.output_path
        self._start_worker(
            batch_task,
            TranscriptThread(task),
            on_progress=self._on_progress_wrapper,
            on_finished=self._on_finished_wrapper,
            generation=generation,
        )

    def _handle_subtitle_task(
        self, batch_task: BatchTask, *, generation: Optional[int] = None
    ):
        logger.info(f"开始处理字幕任务: {batch_task.file_path}")

        task = batch_task.pending_subtitle_task
        batch_task.pending_subtitle_task = None
        if task is None:
            task = self.factory.create_subtitle_task(batch_task.file_path)
        batch_task.subtitle_output_path = task.output_path
        batch_task.subtitle_config = task.subtitle_config
        self._start_worker(
            batch_task,
            SubtitleThread(task),
            on_progress=self._on_progress_wrapper,
            on_finished=self._on_finished_wrapper,
            generation=generation,
            connect_skipped_summary=True,
        )

    def _handle_trans_sub_task(
        self, batch_task: BatchTask, *, generation: Optional[int] = None
    ):
        self.factory.create_transcript_and_subtitle_task(batch_task.file_path)
        trans_task = batch_task.pending_transcribe_task
        batch_task.pending_transcribe_task = None
        if trans_task is None:
            trans_task = self.factory.create_transcribe_task(
                batch_task.file_path, need_next_task=True
            )
        batch_task.subtitle_output_path = trans_task.output_path
        self._start_worker(
            batch_task,
            TranscriptThread(trans_task),
            on_progress=self._on_trans_sub_progress_wrapper,
            on_finished=self._on_trans_sub_finished_wrapper,
            generation=generation,
        )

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
        self,
        batch_task: BatchTask,
        task: TranscribeTask,
        *,
        generation: Optional[int] = None,
    ):
        """转录+字幕任务转录完成包装器"""
        if not self._accept_stage_end(batch_task, generation):
            return
        batch_task.current_thread = None
        self._release_task_lane(batch_task, generation=generation)

        # 转录+字幕也先写工作目录，避免字幕线程提前覆盖视频旁的文件。
        batch_task.source_subtitle_path = task.output_path
        batch_task.synthesis_config = SynthesisConfig(need_video=False, soft_subtitle=True)
        subtitle_task = self.factory.create_subtitle_task(
            task.output_path,
            batch_task.file_path,
            need_next_task=True,
            soft_subtitle=True,
            stage_for_review=True,
        )
        batch_task.subtitle_output_path = subtitle_task.output_path
        batch_task.subtitle_config = subtitle_task.subtitle_config
        subtitle_lane = classify_subtitle_lane(
            subtitle_task.subtitle_config,
            subtitle_path=subtitle_task.subtitle_path,
            video_path=subtitle_task.video_path,
        )

        def _start_subtitle(stage_gen: Optional[int]):
            self._start_worker(
                batch_task,
                SubtitleThread(subtitle_task),
                on_progress=self._on_trans_sub_subtitle_progress_wrapper,
                on_finished=self._on_trans_sub_delivery,
                generation=stage_gen,
                connect_skipped_summary=True,
            )

        self._schedule_next_stage(
            batch_task,
            subtitle_lane,
            "subtitle",
            _start_subtitle,
            wait_progress=50,
        )

    @stage_transition
    def _on_trans_sub_delivery(self, batch_task, video_path, subtitle_path, *, generation=None):
        if not self._owns_callback(batch_task, generation):
            self._release_task_lane(batch_task, generation=generation)
            return
        batch_task.subtitle_output_path = subtitle_path
        remaining = self._find_remaining_untranslated_rows(
            batch_task, subtitle_path, include_missing=self._review_before_synthesis(batch_task),
        )
        if remaining:
            prev_thread = batch_task.current_thread
            if self._accept_stage_end(batch_task, generation):
                self._merge_skipped_rows(batch_task, getattr(prev_thread, "skipped_items", ()) or ())
                self._pause_for_translation_review(batch_task, remaining, generation=generation)
            return
        self._publish_staged_soft_subtitle(
            batch_task, video_path, subtitle_path, subtitle_config=batch_task.subtitle_config,
        )
        self._on_finished_wrapper(batch_task, generation=generation)

    def _on_trans_sub_subtitle_progress_wrapper(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """转录+字幕任务字幕进度包装器"""
        if not self._active(batch_task):
            return
        progress = 50 + progress // 2  # 字幕处理占后50%进度
        self.task_progress.emit(batch_task.file_path, progress, message)

    def _handle_full_process_task(
        self, batch_task: BatchTask, *, generation: Optional[int] = None
    ):
        self.factory.create_full_process_task(batch_task.file_path)
        trans_task = batch_task.pending_transcribe_task
        batch_task.pending_transcribe_task = None
        if trans_task is None:
            trans_task = self.factory.create_transcribe_task(
                batch_task.file_path, need_next_task=True
            )
        batch_task.subtitle_output_path = trans_task.output_path
        self._start_worker(
            batch_task,
            TranscriptThread(trans_task),
            on_progress=self.on_full_process_progress,
            on_finished=self.on_full_process_finished,
            generation=generation,
        )

    def on_full_process_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务的转录进度"""
        if self._active(batch_task) and batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = progress // 3  # 转录占33%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    @stage_transition
    def on_full_process_finished(
        self,
        batch_task: BatchTask,
        task: TranscribeTask,
        *,
        generation: Optional[int] = None,
    ):
        """处理转录完成后释放 GPU 通道并按资源亲和调度字幕任务"""
        if not self._accept_stage_end(batch_task, generation):
            return
        batch_task.current_thread = None
        self._release_task_lane(batch_task, generation=generation)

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
            # Always stage soft subtitles. Only the final delivery step may write beside the video.
            stage_for_review=True,
        )
        batch_task.subtitle_output_path = subtitle_task.output_path
        batch_task.subtitle_config = subtitle_task.subtitle_config
        subtitle_lane = classify_subtitle_lane(
            subtitle_task.subtitle_config,
            subtitle_path=subtitle_task.subtitle_path,
            video_path=subtitle_task.video_path,
        )

        def _start_subtitle(stage_gen: Optional[int]):
            self._start_worker(
                batch_task,
                SubtitleThread(subtitle_task),
                on_progress=self.on_full_process_subtitle_progress,
                on_finished=self.on_full_process_subtitle_finished,
                finished_kwargs={"subtitle_config": subtitle_task.subtitle_config},
                generation=stage_gen,
                connect_skipped_summary=True,
            )

        self._schedule_next_stage(
            batch_task,
            subtitle_lane,
            "subtitle",
            _start_subtitle,
            wait_progress=33,
        )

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
        include_primary: bool = True,
    ) -> str:
        """Publish a staged work-dir subtitle (.srt or .ass) as video-beside SRT with full state & layout export."""
        if not video_path or not subtitle_path:
            return subtitle_path
        src = Path(subtitle_path)
        if not src.is_file():
            raise FileNotFoundError(f"找不到待发布的字幕文件：{subtitle_path}")
        stem = clean_subtitle_stem(subtitle_path, video_path)
        dest = Path(video_path).parent / f"{stem}.srt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        source_path = batch_task.source_subtitle_path or subtitle_path
        source = Path(source_path).resolve()
        if batch_task.source_subtitle_path and _same_path(dest, source):
            dest = dest.with_name(f"{stem}-字幕.srt")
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

        outputs = {dest: layout} if include_primary else {}
        if need_translate and export_all:
            for extra_layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
                extra = dest.parent / f"{stem}-{extra_layout}.srt"
                outputs[extra] = extra_layout
        if not outputs:
            return subtitle_path

        state, state_path = ProjectTranslationState.load(source_path, video_path)
        snapshots = {}
        published = []

        def rollback_outputs():
            for path, snapshot in reversed(snapshots.items()):
                try:
                    restore_file(path, snapshot)
                except OSError:
                    logger.exception("恢复已发布字幕文件失败：%s", path)

        def write_outputs():
            state.check_reviewed_source(source, src)
            asr_data = ASRData.from_subtitle_file(str(src), include_ignored=True)
            if src.suffix.lower() == ".srt" and asr_data.file_layout is None:
                _restore_srt_orientation(asr_data, state)
            state.restore_into_segments(asr_data.segments)
            if any(mode != "仅原文" for mode in outputs.values()) and any(
                seg.review_status != "ignored" and seg.has_stale_translation for seg in asr_data.segments
            ):
                raise ValueError("字幕中仍有原文依据已变更的译文，请重译或修订后再发布。")
            for requested, output_layout in outputs.items():
                output = _reserve_srt_output(requested, source)
                snapshots[output] = None  # The reservation did not exist before this transaction.
                for path in ASRData.output_files(output):
                    if path != output:
                        snapshots[path] = snapshot_file(path)
                asr_data.save(save_path=str(output), ass_style=style_str, layout=output_layout)
                published.append(output)
            state.check_reviewed_source(source, src)
            return asr_data

        if include_primary:
            with state.saving(state_path, on_rollback=rollback_outputs):
                asr_data = write_outputs()
                dest = published[0]
                if source.is_file() and not _same_path(source, dest):
                    state.record_reviewed_subtitle(
                        source, dest, [seg.segment_id for seg in asr_data.segments]
                    )
        else:
            try:
                write_outputs()
            except BaseException:
                rollback_outputs()
                raise

        for output in published:
            remember_media(str(output), video_path)
            remember_translation_project(str(output), source_path, video_path)

        if include_primary:
            if not dest.is_file():
                raise RuntimeError(f"未能生成目标字幕文件：{dest}")
            batch_task.subtitle_output_path = str(dest)
            return str(dest)
        return subtitle_path

    @staticmethod
    def _exports_translated_output(batch_task: BatchTask, subtitle_config=None) -> bool:
        sub_cfg = subtitle_config or batch_task.subtitle_config
        layout = getattr(sub_cfg, "subtitle_layout", None) or cfg.subtitle_layout.value
        if layout != "仅原文":
            return True
        need_translate = (
            bool(getattr(sub_cfg, "need_translate", False))
            if sub_cfg is not None
            else bool(cfg.need_translate.value)
        )
        export_all = (
            bool(getattr(sub_cfg, "export_all_layouts", False))
            if sub_cfg is not None
            else bool(cfg.export_all_layouts.value)
        )
        return bool(need_translate and export_all)

    @staticmethod
    def _find_remaining_untranslated_rows(
        batch_task: BatchTask, subtitle_path: str, *, include_missing: bool = True
    ) -> list[str]:
        """Force and review settings may waive missing rows, never stale translations."""
        sub_cfg = batch_task.subtitle_config
        need_translate = (
            bool(getattr(sub_cfg, "need_translate", False))
            if sub_cfg is not None
            else bool(cfg.need_translate.value)
        )
        batch_task.stale_rows = []
        source = batch_task.source_subtitle_path or subtitle_path
        state, _ = ProjectTranslationState.load(source, batch_task.file_path)
        state.check_reviewed_source(Path(source), Path(subtitle_path))
        if not BatchProcessThread._exports_translated_output(batch_task, sub_cfg):
            return []
        asr_data = ASRData.from_subtitle_file(subtitle_path, include_ignored=True)
        if not asr_data.segments and batch_task.untranslated_rows:
            raise ValueError(f"待补翻字幕中没有可识别的字幕行：{subtitle_path}")
        if Path(subtitle_path).suffix.lower() == ".srt" and asr_data.file_layout is None:
            _restore_srt_orientation(asr_data, state)
        state.restore_into_segments(asr_data.segments)
        batch_task.stale_rows = [str(i) for i, seg in enumerate(asr_data.segments, 1)
                                 if seg.review_status != "ignored" and seg.has_stale_translation]
        return [
            str(i)
            for i, seg in enumerate(asr_data.segments, 1)
            if seg.review_status != "ignored"
            and (
                seg.has_stale_translation
                or (include_missing and need_translate and (seg.text or "").strip()
                    and not (seg.translated_text or "").strip())
            )
        ]

    def _pause_for_translation_review(self, task, rows, *, generation=None):
        task.status = BatchTaskStatus.NEEDS_REVIEW
        task.progress = 66
        task.untranslated_rows = rows
        task.synthesis_only = True
        task.current_thread = None
        if generation is not None or task.active_generation is not None:
            self._release_task_lane(task, generation=generation)
        self.task_needs_review.emit(task.file_path, len(rows))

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
        try:
            latest_sub = self._resolve_latest_subtitle_for_synthesis(task)
            if not latest_sub or not Path(latest_sub).is_file():
                raise FileNotFoundError(f"找不到可用于合成的字幕文件：{latest_sub}")
            remaining = self._find_remaining_untranslated_rows(
                task, latest_sub, include_missing=self._review_before_synthesis(task) and not force,
            )
        except Exception as error:
            logger.exception("继续合成时无法核验字幕")
            task.status = BatchTaskStatus.FAILED
            task.error_message = f"无法核验待合成字幕：{error}"
            self.task_error.emit(task.file_path, task.error_message)
            return False
        task.error_message = ""
        if remaining:
            self._pause_for_translation_review(task, remaining)
            return False
        task.cancelled = False
        task.synthesis_only = True
        task.force_synthesis = bool(force)
        task.status = BatchTaskStatus.WAITING
        self.task_queue.put(task)
        self.scheduler.notify()
        if not self.isRunning():
            self.is_running = True
            self.start()
        return True

    @stage_transition
    def _handle_synthesis_only_task(
        self, batch_task: BatchTask, *, generation: Optional[int] = None
    ):
        """Run only the final synthesis/publish stage for an already-reviewed batch task."""
        if not self._owns_callback(batch_task, generation):
            self._release_task_lane(batch_task, generation=generation)
            return
        latest_sub = self._resolve_latest_subtitle_for_synthesis(batch_task)
        if not latest_sub or not Path(latest_sub).is_file():
            raise FileNotFoundError(f"找不到可用于合成的字幕文件：{latest_sub}")
        remaining = self._find_remaining_untranslated_rows(
            batch_task, latest_sub,
            include_missing=self._review_before_synthesis(batch_task) and not batch_task.force_synthesis,
        )
        if remaining:
            self._pause_for_translation_review(batch_task, remaining, generation=generation)
            return
        batch_task.review_rows = []
        batch_task.untranslated_rows = []
        self._start_full_process_synthesis(
            batch_task,
            batch_task.file_path,
            latest_sub,
            subtitle_config=batch_task.subtitle_config,
            generation=generation,
        )

    def _start_full_process_synthesis(
        self,
        batch_task: BatchTask,
        video_path: str,
        subtitle_path: str,
        *,
        subtitle_config=None,
        generation: Optional[int] = None,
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
            self._on_finished_wrapper(batch_task, generation=generation)
            return
        batch_task.synthesis_only = True
        self.task_checkpoint.emit()
        self._start_worker(
            batch_task,
            VideoSynthesisThread(synthesis_task),
            on_progress=self.on_full_process_synthesis_progress,
            on_finished=self._on_full_process_synthesis_finished,
            finished_kwargs={"subtitle_path": subtitle_path, "subtitle_config": subtitle_config},
            generation=generation,
        )

    @stage_transition
    def _on_full_process_synthesis_finished(
        self,
        batch_task: BatchTask,
        synthesis_task: SynthesisTask,
        *,
        subtitle_path: Optional[str] = None,
        subtitle_config=None,
        generation: Optional[int] = None,
    ):
        if not self._owns_callback(batch_task, generation):
            self._release_task_lane(batch_task, generation=generation)
            return
        sub_cfg = subtitle_config or batch_task.subtitle_config
        need_translate = (
            bool(getattr(sub_cfg, "need_translate", False))
            if sub_cfg is not None
            else bool(cfg.need_translate.value)
        )
        export_all = (
            bool(getattr(sub_cfg, "export_all_layouts", False))
            if sub_cfg is not None
            else bool(cfg.export_all_layouts.value)
        )
        effective_sub = subtitle_path or batch_task.subtitle_output_path
        if need_translate and export_all and effective_sub and Path(effective_sub).is_file():
            self._publish_staged_soft_subtitle(
                batch_task,
                batch_task.file_path,
                effective_sub,
                subtitle_config=sub_cfg,
                include_primary=False,
            )
        self._on_finished_wrapper(batch_task, synthesis_task, generation=generation)

    @stage_transition
    def on_full_process_subtitle_finished(
        self,
        batch_task: BatchTask,
        video_path: str,
        subtitle_path: str,
        *,
        subtitle_config=None,
        generation: Optional[int] = None,
    ):
        """处理字幕完成后释放翻译通道，按合成资源亲和调度合成或暂停审校"""
        if not self._accept_stage_end(batch_task, generation):
            return
        prev_thread = batch_task.current_thread
        batch_task.current_thread = None
        self._merge_skipped_rows(
            batch_task, getattr(prev_thread, "skipped_items", ()) or ()
        )
        self._release_task_lane(batch_task, generation=generation)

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

        exports_translated = self._exports_translated_output(batch_task, subtitle_config)
        review_missing = self._review_before_synthesis(batch_task) and exports_translated
        remaining = (
            self._find_remaining_untranslated_rows(batch_task, subtitle_path, include_missing=review_missing)
            if subtitle_path and Path(subtitle_path).is_file()
            else []
        )
        blocking_missing = missing_keys if review_missing else []
        blocking_rows = sorted(
            set(blocking_missing) | set(remaining),
            key=lambda k: (int(k) if k.isdigit() else 0, k),
        )
        if blocking_rows:
            logger.info(
                "批量任务 %s 存在 %d 行缺译或过期译文，已暂停于待补翻状态（不启动合成），队列继续处理下一项",
                batch_task.file_path,
                len(blocking_rows),
            )
            self._pause_for_translation_review(batch_task, blocking_rows)
            return

        if batch_task.synthesis_config is None:
            batch_task.synthesis_config = SynthesisConfig(
                need_video=cfg.need_video.value,
                soft_subtitle=cfg.soft_subtitle.value,
                video_bitrate_mbps=cfg.video_bitrate_mbps.value,
                video_codec=cfg.video_codec.value,
                video_encoder=cfg.video_encoder.value,
            )
        synthesis_lane = classify_synthesis_lane(
            batch_task.synthesis_config, video_path=video_path
        )

        def _start_synthesis(stage_gen: Optional[int]):
            stale = self._find_remaining_untranslated_rows(batch_task, subtitle_path, include_missing=False)
            if stale:
                self._pause_for_translation_review(batch_task, stale, generation=stage_gen)
                return
            self._start_full_process_synthesis(
                batch_task,
                video_path,
                subtitle_path,
                subtitle_config=subtitle_config,
                generation=stage_gen,
            )

        self._schedule_next_stage(
            batch_task,
            synthesis_lane,
            "synthesis",
            _start_synthesis,
            wait_progress=66,
        )

    def on_full_process_synthesis_progress(
        self, batch_task: BatchTask, progress: int, message: str
    ):
        """处理全流程任务中视频合成部分的进度"""
        if self._active(batch_task) and batch_task.status == BatchTaskStatus.RUNNING:
            progress_value = 66 + progress // 3  # 视频合成占最后34%进度
            self.task_progress.emit(batch_task.file_path, progress_value, message)

    def stop_task(self, file_path: str):
        retiring = None
        if file_path in self.current_tasks:
            task = self.current_tasks[file_path]
            task.cancelled = True
            retiring = task.current_thread
            if retiring:
                with self._thread_lock:
                    self._retiring_threads.add(retiring)
                if hasattr(retiring, "stop"):
                    retiring.stop()
            del self.current_tasks[file_path]
            # 从队列中移除任务
            with self.task_queue.mutex:
                for queued_task in list(self.task_queue.queue):
                    if queued_task.file_path == file_path:
                        self.task_queue.queue.remove(queued_task)
        self.scheduler.cancel(file_path, retiring_worker=retiring)

    def stop_all(self, *, wait_for_scheduler=True):
        self.is_running = False
        retiring_by_lane: Dict[ResourceLane, list] = {}
        for task in list(self.current_tasks.values()):
            task.cancelled = True
            lane = self.scheduler.active_lane_of(task.file_path)
            if lane is not None and task.current_thread is not None:
                retiring_by_lane.setdefault(lane, []).append(task.current_thread)
        self.scheduler.cancel_all(retiring_workers=retiring_by_lane)
        # The normal "clear queue" operation still waits briefly for the loop.
        # Application shutdown polls the scheduler separately until it has exited.
        if wait_for_scheduler:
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
