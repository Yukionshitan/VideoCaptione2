from typing import Dict, Optional
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from pathlib import Path
import queue
import time
import threading
from functools import partial, wraps


from app.core.task_factory import TaskFactory
from app.core.entities import (
    TranscribeTask,
    SubtitleTask,
    TranscriptAndSubtitleTask,
    FullProcessTask,
)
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
    def __init__(self, file_path: str, task_type: BatchTaskType):
        self.file_path = file_path
        self.task_type = task_type
        self.status = BatchTaskStatus.WAITING
        self.progress = 0
        self.error_message = ""
        self.review_rows = []
        self.subtitle_output_path = None
        self.current_thread: Optional[QThread] = None
        self.cancelled = False


class BatchProcessThread(QThread):
    # 信号定义
    task_progress = pyqtSignal(str, int, str)  # file_path, progress, status
    task_error = pyqtSignal(str, str)  # file_path, error_message
    task_completed = pyqtSignal(str)  # file_path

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

    def add_task(self, task: BatchTask):
        existing = self.current_tasks.get(task.file_path)
        if existing and existing.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING):
            return False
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

            if batch_task.task_type == BatchTaskType.TRANSCRIBE:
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
            task.output_path, batch_task.file_path, need_next_task=True, soft_subtitle=True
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

        # 转录完成后创建字幕任务
        subtitle_task = self.factory.create_subtitle_task(
            task.output_path,
            batch_task.file_path,
            need_next_task=True,
        )
        batch_task.subtitle_output_path = subtitle_task.output_path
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

    @stage_transition
    def on_full_process_subtitle_finished(
        self, batch_task: BatchTask, video_path: str, subtitle_path: str, *, subtitle_config=None
    ):
        """处理字幕完成后开始视频合成任务"""
        if not self._active(batch_task):
            return
        with self._thread_lock:
            if batch_task.current_thread in self.threads:
                self.threads.remove(batch_task.current_thread)

        # 字幕完成后创建视频合成任务
        synthesis_task = self.factory.create_synthesis_task(
            video_path, subtitle_path, need_next_task=True, subtitle_config=subtitle_config,
        )
        if not synthesis_task.synthesis_config.should_render_video:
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
