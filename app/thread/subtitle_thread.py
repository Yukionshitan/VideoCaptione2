"""Qt worker thread adapter wrapping pure-Python `SubtitlePipelineRunner`."""

import threading
from dataclasses import replace
from typing import Dict

from PyQt5.QtCore import pyqtSignal

from app.common.config import cfg
from app.config import CACHE_PATH
from app.core.entities import SubtitleConfig, SubtitleTask
from app.core.storage.cache_manager import ServiceUsageManager
from app.core.storage.database import DatabaseManager
from app.core.subtitle_media import remember_media
from app.core.subtitle_processor.errors import SubtitleProcessError
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.pipeline_runner import (
    PipelineCallbacks,
    PipelineDeps,
    SubtitlePipelineRunner,
    SubtitleStageCheckpoint,
)
from app.core.subtitle_processor.rate_limit import BatchTransportError, FatalAPIError, normalize_llm_credentials
from app.core.subtitle_processor.split import SubtitleSplitter
from app.core.subtitle_processor.translate import TranslatorFactory
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.core.utils.test_opanai import test_openai  # noqa: F401 (kept for test patch compat)
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("subtitle_optimization_thread")


class SubtitleThread(CancellableThread):
    """Thin Qt thread executing `SubtitlePipelineRunner` with signal bridging & cancellation."""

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
        self.auto_glossary_prompt = None
        self.context_updated = False
        self.state_snapshot = None
        self.saved_state_snapshot = None
        self.untranslated_rows: list[str] = []
        self.skipped_items: list = []
        self._switching_language = False
        self.project_media_path = task.video_path
        self._stage_count = 1
        self._stage_index = -1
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

    def set_custom_prompt_text(self, text: str):
        self.custom_prompt_text = text

    def _setup_api_config(self) -> SubtitleConfig:
        """校验并准备 LLM API 配置，避免每次任务都发送额外探测请求。"""
        requested = self.task.subtitle_config
        base_url, api_key = normalize_llm_credentials(requested.base_url, requested.api_key)
        llm_model = (requested.llm_model or "").strip()
        if not llm_model:
            raise ValueError(self.tr("未配置 LLM 模型名称，请在设置中选择或填写模型"))
        return replace(requested, base_url=base_url, api_key=api_key, llm_model=llm_model)

    def _set_stage_count(self, count: int) -> None:
        self._stage_count = max(1, int(count))

    def _set_checkpoint(self, checkpoint) -> None:
        self.checkpoint = checkpoint

    def _set_processor(self, processor) -> None:
        self.processor = processor
        if hasattr(processor, "set_retry_callback"):
            processor.set_retry_callback(self._report_retry)

    def _report_retry(self, message: str) -> None:
        with self._progress_lock:
            if not self._stopping:
                self.progress.emit(self._last_progress, message)

    def _set_switching_language(self, switching: bool) -> None:
        self._switching_language = bool(switching)

    def _set_saved_state_snapshot(self, snapshot) -> None:
        self.saved_state_snapshot = snapshot

    @cancellable_run
    def run(self):
        self._stage_index = -1
        deps = PipelineDeps(
            splitter_cls=SubtitleSplitter,
            optimizer_cls=SubtitleOptimizer,
            translator_factory=TranslatorFactory,
            remember_media_fn=remember_media,
            setup_api_config_fn=self._setup_api_config,
            hallucination_enabled=bool(cfg.hallucination_enabled.value),
        )
        callbacks = PipelineCallbacks(
            on_progress=self.progress.emit,
            on_begin_stage=self._begin_stage,
            on_stage_progress=self._report_progress,
            on_row_callback=self.callback,
            on_update_all=self.update_all.emit,
            on_processor_created=self._set_processor,
            on_checkpoint=self._set_checkpoint,
            on_stage_count=self._set_stage_count,
            on_switching_language=self._set_switching_language,
            on_state_saved=self._set_saved_state_snapshot,
        )
        runner = SubtitlePipelineRunner(deps=deps, callbacks=callbacks)
        try:
            result = runner.run(
                self.task,
                checkpoint=self.checkpoint,
                custom_prompt_text=self.custom_prompt_text,
                state_snapshot=self.state_snapshot,
                project_media_path=self.project_media_path,
            )
            self.saved_state_snapshot = result.saved_state_snapshot
            self.auto_glossary_prompt = result.auto_glossary_prompt
            self.context_updated = bool(getattr(result, "context_updated", False))
            self.untranslated_rows = list(result.untranslated_rows)
            self.skipped_items = list(result.skipped_items or ())
            if self.skipped_items:
                self.skipped_summary.emit(self.skipped_items)
            self.finished.emit(result.video_path, result.output_path)
        except Exception as e:
            check_cancelled()
            if isinstance(e, (FatalAPIError, BatchTransportError)):
                logger.error("优化失败: %s", e)
            else:
                logger.exception("优化失败: %s", e)
            current_stage = getattr(e, "_pipeline_stage", "init")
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
            if self._db_manager is not None:
                try:
                    self._db_manager.close()
                except Exception:
                    pass
                self._db_manager = None
                self._service_manager = None

    def _begin_stage(self, asr_data, status):
        self.cancel_token.check()
        with self._progress_lock:
            # Ignored rows never reach the translation/optimization callbacks.
            self.subtitle_length = sum(seg.review_status != "ignored" for seg in asr_data.segments)
            self.finished_subtitle_length = 0
            self._completed_keys.clear()
            self._progress_status = status
            self._stage_index = min(self._stage_index + 1, self._stage_count - 1)
            self._report_progress(0, 1, status)

    def _report_progress(self, done, total, status):
        fraction = min(done / max(1, total), 1)
        progress = min(int(100 * (self._stage_index + fraction) / max(1, self._stage_count)), 99)
        self._last_progress = progress
        self.progress.emit(progress, status)

    def callback(self, result: Dict, *, publish=True):
        with self._progress_lock:
            if self._stopping:
                return
            self._completed_keys.update(result)
            self.finished_subtitle_length = len(self._completed_keys)
            self._report_progress(
                self.finished_subtitle_length,
                self.subtitle_length,
                self._progress_status,
            )
            if publish and not self._switching_language:
                translated = {key: value for key, value in result.items() if value}
                if translated:
                    self.update.emit(translated)

    def stop(self):
        self._stopping = True
        super().stop()
        if hasattr(self, "processor") and self.processor:
            try:
                self.processor.stop()
            except Exception:
                pass
        if self._db_manager is not None:
            try:
                self._db_manager.close()
            except Exception:
                pass
