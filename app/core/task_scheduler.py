"""Resource-lane task scheduler for heterogenous batch pipelines.

Organizes pipeline stages by the physical resource they contend for rather than
running an entire video serially end-to-end:

    TaskScheduler
    ├── GPU Queue       (concurrency = 1 by default)
    │   ├── Vocal separation (BS-RoFormer)
    │   ├── Local GPU Whisper ASR & Qwen verification
    │   ├── Local GPU LLM translation (Ollama / LM Studio / loopback)
    │   └── Hardware GPU video synthesis (NVENC / QSV / AMF)
    ├── Network Queue   (adaptive concurrency, default = 1 pipeline)
    │   ├── Cloud LLM translation / optimization / semantic split
    │   ├── Remote translation (DeepLX / Google) & remote ASR APIs
    └── CPU / IO Queue  (concurrency = 2 by default)
        ├── Soft-subtitle publishing / multi-layout export
        ├── Audio-only fast completion & non-LLM subtitle formatting
        └── CPU-only ASR or software video encoding
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from ipaddress import ip_address
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse

from app.common.config import cfg
from app.core.entities import (
    LANGUAGES,
    LLMServiceEnum,
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SubtitleConfig,
    SynthesisConfig,
    TranscribeConfig,
    TranscribeModelEnum,
    TranslatorServiceEnum,
)
from app.core.utils.logger import setup_logger
from app.core.utils.video_utils import is_audio_only_media

logger = setup_logger("task_scheduler")


class ResourceLane(str, Enum):
    """Physical execution lanes managed by `TaskScheduler`."""

    GPU = "gpu"
    NETWORK = "network"
    CPU_IO = "cpu_io"

    @property
    def label(self) -> str:
        return {
            ResourceLane.GPU: "GPU 队列",
            ResourceLane.NETWORK: "网络翻译队列",
            ResourceLane.CPU_IO: "CPU / IO 队列",
        }[self]


DEFAULT_LANE_CAPACITIES: Dict[ResourceLane, int] = {
    ResourceLane.GPU: 1,
    ResourceLane.NETWORK: 1,
    ResourceLane.CPU_IO: 2,
}

_HARDWARE_ENCODER_MARKERS = ("nvenc", "qsv", "amf", "vaapi", "videotoolbox")
_CLOUD_ASR_MODELS = (
    TranscribeModelEnum.BIJIAN,
    TranscribeModelEnum.JIANYING,
    TranscribeModelEnum.WHISPER_API,
)
_LOCAL_LLM_SERVICES = (
    LLMServiceEnum.OLLAMA,
    LLMServiceEnum.LM_STUDIO,
)


def is_local_llm_endpoint(base_url: Optional[str]) -> bool:
    """Return True when an OpenAI-compatible LLM endpoint points to localhost/loopback."""
    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        return False
    if host in ("localhost", "0.0.0.0"):
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _current_llm_base_url(service: Optional[LLMServiceEnum]) -> str:
    if service == LLMServiceEnum.OPENAI:
        return cfg.openai_api_base.value
    if service == LLMServiceEnum.SILICON_CLOUD:
        return cfg.silicon_cloud_api_base.value
    if service == LLMServiceEnum.DEEPSEEK:
        return cfg.deepseek_api_base.value
    if service == LLMServiceEnum.OLLAMA:
        return cfg.ollama_api_base.value
    if service == LLMServiceEnum.LM_STUDIO:
        return cfg.lm_studio_api_base.value
    if service == LLMServiceEnum.GEMINI:
        return cfg.gemini_api_base.value
    if service == LLMServiceEnum.CHATGLM:
        return cfg.chatglm_api_base.value
    return ""


def _is_windows() -> bool:
    return os.name == "nt"


def _qwen_gpu_verifier_available(model_dir: Optional[str] = None) -> bool:
    """Return True when local Qwen3-ASR CUDA verification will run on GPU."""
    try:
        from app.core.bk_asr.gpu_runtime import resolve_cuda_python
        from app.core.bk_asr.qwen_runner import QWEN_GPU_MODEL_FOLDER, preferred_qwen_dir

        qwen_dir = preferred_qwen_dir(model_dir)
        return (
            qwen_dir is not None
            and qwen_dir.name == QWEN_GPU_MODEL_FOLDER
            and resolve_cuda_python() is not None
        )
    except Exception:
        return False


def _will_use_gpu_qwen_verifier(config: Optional[TranscribeConfig]) -> bool:
    if config is not None:
        raw_hf = config.hallucination_filter
        if raw_hf is None:
            hallucination_enabled = True
        elif isinstance(raw_hf, dict):
            hallucination_enabled = bool(raw_hf.get("enabled", True))
        else:
            hallucination_enabled = bool(getattr(raw_hf, "enabled", True))
        language = str(config.transcribe_language or "").split("-")[0].strip().lower()
        model_dir = config.faster_whisper_model_dir
    else:
        hallucination_enabled = bool(cfg.hallucination_enabled.value)
        lang_enum = cfg.transcribe_language.value
        lang_code = LANGUAGES.get(getattr(lang_enum, "value", lang_enum), "")
        language = str(lang_code or "").split("-")[0].strip().lower()
        model_dir = None

    if not hallucination_enabled or language not in ("", "auto", "ja"):
        return False
    return _qwen_gpu_verifier_available(model_dir)


def _dp_split_already_completed(
    subtitle_path: Optional[str], video_path: Optional[str] = None
) -> bool:
    """Match `SubtitlePipelineRunner`'s exact condition for skipping LLM `split.py`."""
    if not subtitle_path:
        return False
    src = Path(subtitle_path)
    if not src.is_file():
        return False
    try:
        from app.core.bk_asr.asr_data import ASRData
        from app.core.bk_asr.asr_evidence import load_project_evidence
        from app.core.bk_asr.segmentation_router import should_skip_llm_split_for_dp

        track, _ = load_project_evidence(str(src), video_path)
        asr_data = ASRData.from_subtitle_file(str(src), include_ignored=True)
        return should_skip_llm_split_for_dp(track, asr_data.segments)
    except Exception:
        return False


def classify_transcribe_lane(config: Optional[TranscribeConfig] = None) -> ResourceLane:
    """Route a transcription stage to GPU, Network, or CPU/IO based on real backend affinity."""
    if config is not None:
        model = config.transcribe_model
        device = str(config.faster_whisper_device or "").strip().lower()
        separate_vocals = bool(config.faster_whisper_ff_mdx_kim2)
    else:
        model = cfg.transcribe_model.value
        device = str(cfg.faster_whisper_device.value or "").strip().lower()
        separate_vocals = bool(cfg.faster_whisper_ff_mdx_kim2.value)

    if model in _CLOUD_ASR_MODELS:
        return ResourceLane.NETWORK
    if model == TranscribeModelEnum.WHISPER_CPP:
        # Windows portable const_me whisper-cpp runs on GPU via DirectCompute (no --no-gpu flag)
        return ResourceLane.GPU if _is_windows() else ResourceLane.CPU_IO
    if model == TranscribeModelEnum.FASTER_WHISPER:
        if device == "cpu" and not separate_vocals:
            if _will_use_gpu_qwen_verifier(config):
                return ResourceLane.GPU
            return ResourceLane.CPU_IO
        return ResourceLane.GPU
    return ResourceLane.GPU


def classify_subtitle_lane(
    config: Optional[SubtitleConfig] = None,
    *,
    llm_service: Optional[LLMServiceEnum] = None,
    subtitle_path: Optional[str] = None,
    video_path: Optional[str] = None,
) -> ResourceLane:
    """Route subtitle processing/translation by actual resource affinity.

    - Remote LLM (Gemini / OpenAI / DeepSeek / etc.) or DeepLX / Google -> NETWORK
    - Local GPU LLM (Ollama / LM Studio / localhost endpoint) -> GPU (avoids VRAM clash with ASR)
    - Formatting / verified DP-completed segmentation / export without LLM or network -> CPU_IO
    """
    if config is not None:
        need_translate = bool(config.need_translate)
        need_optimize = bool(config.need_optimize)
        need_split = bool(config.need_split)
        translator_service = config.translator_service
        base_url = config.base_url or ""
        seg_backend = config.segmentation_backend
    else:
        need_translate = bool(cfg.need_translate.value)
        need_optimize = bool(cfg.need_optimize.value)
        need_split = bool(cfg.need_split.value)
        translator_service = cfg.translator_service.value
        active_service = llm_service if llm_service is not None else cfg.llm_service.value
        base_url = _current_llm_base_url(active_service)
        seg_backend = cfg.segmentation_backend.value

    uses_llm_translate = need_translate and translator_service == TranslatorServiceEnum.OPENAI
    dp_verified = (
        seg_backend == SEGMENTATION_BACKEND_DP_EXPERIMENTAL
        and _dp_split_already_completed(subtitle_path, video_path)
    )
    uses_llm_split = need_split and not dp_verified
    uses_llm = uses_llm_translate or need_optimize or uses_llm_split

    if uses_llm:
        service = llm_service if llm_service is not None else (
            cfg.llm_service.value if not base_url else None
        )
        if service in _LOCAL_LLM_SERVICES or is_local_llm_endpoint(base_url):
            return ResourceLane.GPU
        return ResourceLane.NETWORK

    if need_translate and translator_service in (
        TranslatorServiceEnum.DEEPLX,
        TranslatorServiceEnum.GOOGLE,
    ):
        return ResourceLane.NETWORK

    return ResourceLane.CPU_IO


def classify_synthesis_lane(
    config: Optional[SynthesisConfig] = None,
    *,
    video_path: Optional[str] = None,
) -> ResourceLane:
    """Route synthesis/publishing to GPU (hardware encode) or CPU_IO (soft-sub / CPU encode)."""
    if video_path and is_audio_only_media(video_path):
        return ResourceLane.CPU_IO
    if config is None:
        config = SynthesisConfig(
            need_video=cfg.need_video.value, soft_subtitle=cfg.soft_subtitle.value,
            video_codec=cfg.video_codec.value, video_encoder=cfg.video_encoder.value,
        )
    encoder = str(config.ffmpeg_encoder or config.video_encoder or "").lower()
    if not config.should_render_video:
        return ResourceLane.CPU_IO
    if any(marker in encoder for marker in _HARDWARE_ENCODER_MARKERS):
        return ResourceLane.GPU
    return ResourceLane.CPU_IO


def _worker_is_running(worker: Any) -> bool:
    if worker is None:
        return False
    is_running = getattr(worker, "isRunning", None)
    if callable(is_running):
        try:
            return bool(is_running())
        except Exception:
            return False
    is_alive = getattr(worker, "is_alive", None)
    if callable(is_alive):
        try:
            return bool(is_alive())
        except Exception:
            return False
    return False


@dataclass
class ScheduledWorkItem:
    """One executable stage queued on a specific `ResourceLane`."""

    task_id: str
    lane: ResourceLane
    stage: str
    runner: Callable[..., None]
    payload: Any = None
    generation: int = 0
    pass_generation: bool = False


@dataclass
class _LaneState:
    capacity: int
    pending: deque = field(default_factory=deque)
    active: Dict[str, ScheduledWorkItem] = field(default_factory=dict)
    retiring: list = field(default_factory=list)
    capacity_provider: Optional[Callable[[], int]] = None


class TaskScheduler:
    """Thread-safe multi-lane scheduler isolating GPU, Network, and CPU/IO workloads."""

    def __init__(
        self,
        capacities: Optional[Dict[ResourceLane, int]] = None,
        *,
        capacity_providers: Optional[Dict[ResourceLane, Callable[[], int]]] = None,
        on_wakeup: Optional[Callable[[], None]] = None,
    ):
        self._lock = threading.RLock()
        self._wakeup = threading.Event()
        self._on_wakeup = on_wakeup
        self._generation = 0
        self._active_by_task: Dict[str, tuple[ResourceLane, int]] = {}
        self._lanes: Dict[ResourceLane, _LaneState] = {}

        merged = dict(DEFAULT_LANE_CAPACITIES)
        if capacities:
            for lane, cap in capacities.items():
                merged[ResourceLane(lane)] = max(1, int(cap))

        providers = capacity_providers or {}
        for lane in ResourceLane:
            self._lanes[lane] = _LaneState(
                capacity=max(1, int(merged.get(lane, 1))),
                capacity_provider=providers.get(lane),
            )

    def _signal_wakeup(self) -> None:
        self._wakeup.set()
        if callable(self._on_wakeup):
            try:
                self._on_wakeup()
            except Exception:
                logger.debug("TaskScheduler wakeup hook failed", exc_info=True)

    def set_capacity(self, lane: ResourceLane, capacity: int) -> None:
        target_lane = ResourceLane(lane)
        with self._lock:
            self._lanes[target_lane].capacity = max(1, int(capacity))
        self._signal_wakeup()

    def set_capacity_provider(
        self, lane: ResourceLane, provider: Optional[Callable[[], int]]
    ) -> None:
        """Attach an optional dynamic concurrency provider (e.g., adaptive Network lane)."""
        target_lane = ResourceLane(lane)
        with self._lock:
            self._lanes[target_lane].capacity_provider = provider
        self._signal_wakeup()

    def effective_capacity(self, lane: ResourceLane) -> int:
        target_lane = ResourceLane(lane)
        with self._lock:
            state = self._lanes[target_lane]
            provider = state.capacity_provider
            fallback = state.capacity
        if callable(provider):
            try:
                return max(1, int(provider()))
            except Exception:
                logger.debug("Lane %s capacity_provider failed; using static %d", target_lane.value, fallback)
        return fallback

    def _prune_retiring_locked(self, lane: ResourceLane) -> int:
        state = self._lanes[lane]
        if state.retiring:
            state.retiring = [w for w in state.retiring if _worker_is_running(w)]
        return len(state.retiring)

    def prune_retiring(self, lane: Optional[ResourceLane] = None) -> int:
        with self._lock:
            targets = [ResourceLane(lane)] if lane is not None else list(ResourceLane)
            return sum(self._prune_retiring_locked(l) for l in targets)

    def submit(
        self,
        task_id: str,
        lane: ResourceLane,
        stage: str,
        runner: Callable[..., None],
        *,
        payload: Any = None,
        pass_generation: bool = False,
    ) -> int:
        """Enqueue a stage for `task_id` on `lane`, replacing any stale pending entry."""
        target_lane = ResourceLane(lane)
        with self._lock:
            for lane_state in self._lanes.values():
                if lane_state.pending:
                    lane_state.pending = deque(
                        item for item in lane_state.pending if item.task_id != task_id
                    )
            self._generation += 1
            item = ScheduledWorkItem(
                task_id=task_id,
                lane=target_lane,
                stage=stage,
                runner=runner,
                payload=payload,
                generation=self._generation,
                pass_generation=bool(pass_generation),
            )
            self._lanes[target_lane].pending.append(item)
            gen = item.generation
        self._signal_wakeup()
        return gen

    def claim_next(self, lane: Optional[ResourceLane] = None) -> list[ScheduledWorkItem]:
        """Claim ready items across the target lane(s) up to each lane's effective capacity."""
        targets = [ResourceLane(lane)] if lane is not None else list(ResourceLane)
        claimed: list[ScheduledWorkItem] = []
        with self._lock:
            for target_lane in targets:
                state = self._lanes[target_lane]
                retiring_count = self._prune_retiring_locked(target_lane)
                capacity = self.effective_capacity(target_lane)
                used = len(state.active) + retiring_count
                if used >= capacity or not state.pending:
                    continue

                deferred = deque()
                while state.pending and used < capacity:
                    item = state.pending.popleft()
                    if item.task_id in self._active_by_task:
                        # A single logical task never runs two stages simultaneously.
                        deferred.append(item)
                        continue
                    state.active[item.task_id] = item
                    self._active_by_task[item.task_id] = (target_lane, item.generation)
                    claimed.append(item)
                    used += 1
                if deferred:
                    deferred.extend(state.pending)
                    state.pending = deferred
        return claimed

    def _requeue_front(self, items: list[ScheduledWorkItem]) -> None:
        """Return unstarted items from an aborted dispatch round to the front of their queues."""
        if not items:
            return
        with self._lock:
            for item in reversed(items):
                entry = self._active_by_task.get(item.task_id)
                if entry is None:
                    continue
                lane, active_gen = entry
                if active_gen != item.generation:
                    continue
                self._active_by_task.pop(item.task_id, None)
                self._lanes[lane].active.pop(item.task_id, None)
                self._lanes[lane].pending.appendleft(item)
        self._signal_wakeup()

    def dispatch(self, lane: Optional[ResourceLane] = None) -> int:
        """Claim and start ready items on the target lane(s) without holding internal locks."""
        claimed = self.claim_next(lane)
        started = 0
        for idx, item in enumerate(claimed):
            try:
                if item.pass_generation:
                    item.runner(item.generation)
                else:
                    item.runner()
                started += 1
            except Exception:
                self.release(item.task_id, generation=item.generation)
                self._requeue_front(claimed[idx + 1 :])
                raise
        return started

    def release(
        self,
        task_id: str,
        *,
        generation: Optional[int] = None,
        retiring_worker: Any = None,
    ) -> Optional[ResourceLane]:
        """Release the active lane permit held by `task_id` and wake waiting work."""
        released_lane: Optional[ResourceLane] = None
        with self._lock:
            entry = self._active_by_task.get(task_id)
            if entry is None:
                return None
            lane, active_gen = entry
            if generation is not None and active_gen != generation:
                return None
            self._active_by_task.pop(task_id, None)
            self._lanes[lane].active.pop(task_id, None)
            if retiring_worker is not None and _worker_is_running(retiring_worker):
                self._lanes[lane].retiring.append(retiring_worker)
            released_lane = lane
        self._signal_wakeup()
        return released_lane

    def cancel(
        self,
        task_id: str,
        *,
        generation: Optional[int] = None,
        retiring_worker: Any = None,
    ) -> bool:
        """Remove pending stages and release/retire any active stage for `task_id`."""
        removed = False
        with self._lock:
            for lane_state in self._lanes.values():
                before = len(lane_state.pending)
                if before:
                    lane_state.pending = deque(
                        item
                        for item in lane_state.pending
                        if item.task_id != task_id
                        or (generation is not None and item.generation != generation)
                    )
                    if len(lane_state.pending) != before:
                        removed = True
            entry = self._active_by_task.get(task_id)
            if entry is not None:
                lane, active_gen = entry
                if generation is None or active_gen == generation:
                    self._active_by_task.pop(task_id, None)
                    self._lanes[lane].active.pop(task_id, None)
                    if retiring_worker is not None and _worker_is_running(retiring_worker):
                        self._lanes[lane].retiring.append(retiring_worker)
                    removed = True
        if removed:
            self._signal_wakeup()
        return removed

    def cancel_all(self, *, retiring_workers: Optional[Dict[ResourceLane, list[Any]]] = None) -> None:
        """Clear all pending and active work across every lane."""
        with self._lock:
            for lane, state in self._lanes.items():
                state.pending.clear()
                state.active.clear()
                if retiring_workers and lane in retiring_workers:
                    for worker in retiring_workers[lane]:
                        if _worker_is_running(worker) and worker not in state.retiring:
                            state.retiring.append(worker)
            self._active_by_task.clear()
        self._signal_wakeup()

    def notify(self) -> None:
        self._signal_wakeup()

    def wait_for_event(self, timeout: float = 0.05) -> bool:
        signaled = self._wakeup.wait(timeout=timeout)
        self._wakeup.clear()
        return signaled

    def active_lane_of(self, task_id: str) -> Optional[ResourceLane]:
        with self._lock:
            entry = self._active_by_task.get(task_id)
            return entry[0] if entry is not None else None

    def active_generation_of(self, task_id: str) -> Optional[int]:
        with self._lock:
            entry = self._active_by_task.get(task_id)
            return entry[1] if entry is not None else None

    def pending_lane_of(self, task_id: str) -> Optional[ResourceLane]:
        with self._lock:
            for lane, state in self._lanes.items():
                if any(item.task_id == task_id for item in state.pending):
                    return lane
            return None

    def active_count(self, lane: Optional[ResourceLane] = None) -> int:
        with self._lock:
            if lane is not None:
                return len(self._lanes[ResourceLane(lane)].active)
            return len(self._active_by_task)

    def pending_count(self, lane: Optional[ResourceLane] = None) -> int:
        with self._lock:
            if lane is not None:
                return len(self._lanes[ResourceLane(lane)].pending)
            return sum(len(state.pending) for state in self._lanes.values())

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            out: Dict[str, Dict[str, Any]] = {}
            for lane, state in self._lanes.items():
                self._prune_retiring_locked(lane)
                out[lane.value] = {
                    "capacity": self.effective_capacity(lane),
                    "active": list(state.active.keys()),
                    "retiring": len(state.retiring),
                    "pending": [item.task_id for item in state.pending],
                }
            return out
