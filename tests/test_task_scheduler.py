"""Unit tests for resource-lane TaskScheduler and BatchProcessThread pipeline overlap."""

from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PyQt5.QtCore import QThread, pyqtSignal

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as _qt_app  # noqa: F401
from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import (
    BatchTaskStatus,
    BatchTaskType,
    LLMServiceEnum,
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SubtitleConfig,
    SynthesisConfig,
    TargetLanguageEnum,
    TranscribeConfig,
    TranscribeModelEnum,
    TranslatorServiceEnum,
)
from app.core.task_scheduler import (
    ResourceLane,
    TaskScheduler,
    classify_subtitle_lane,
    classify_synthesis_lane,
    classify_transcribe_lane,
    is_local_llm_endpoint,
)
from app.thread.batch_process_thread import BatchProcessThread, BatchTask


def _settle(predicate=None, timeout=4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _qt_app.processEvents()
        if predicate is not None and predicate():
            return True
        time.sleep(0.01)
    _qt_app.processEvents()
    return predicate() if predicate is not None else True


class TaskSchedulerCoreTests(unittest.TestCase):
    def test_resource_affinity_classification(self):
        # Local endpoint detection
        self.assertTrue(is_local_llm_endpoint("http://localhost:11434/v1"))
        self.assertTrue(is_local_llm_endpoint("http://127.0.0.1:1234/v1"))
        self.assertTrue(is_local_llm_endpoint("http://[::1]:8000/v1"))
        self.assertFalse(is_local_llm_endpoint("https://generativelanguage.googleapis.com/v1beta/openai/"))
        self.assertFalse(is_local_llm_endpoint(""))

        # Transcribe stage classification
        self.assertEqual(
            classify_transcribe_lane(TranscribeConfig(transcribe_model=TranscribeModelEnum.FASTER_WHISPER, faster_whisper_device="cuda")),
            ResourceLane.GPU,
        )
        # CPU Faster-Whisper with hallucination Qwen GPU disabled -> CPU_IO
        self.assertEqual(
            classify_transcribe_lane(
                TranscribeConfig(
                    transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
                    faster_whisper_device="cpu",
                    faster_whisper_ff_mdx_kim2=False,
                    transcribe_language="en",
                    hallucination_filter={"enabled": False},
                )
            ),
            ResourceLane.CPU_IO,
        )
        # CPU Faster-Whisper with Japanese + hallucination enabled + Qwen GPU available -> GPU
        with patch("app.core.task_scheduler._qwen_gpu_verifier_available", return_value=True):
            self.assertEqual(
                classify_transcribe_lane(
                    TranscribeConfig(
                        transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
                        faster_whisper_device="cpu",
                        faster_whisper_ff_mdx_kim2=False,
                        transcribe_language="ja",
                        hallucination_filter={"enabled": True},
                    )
                ),
                ResourceLane.GPU,
            )
        self.assertEqual(
            classify_transcribe_lane(TranscribeConfig(transcribe_model=TranscribeModelEnum.FASTER_WHISPER, faster_whisper_device="cpu", faster_whisper_ff_mdx_kim2=True)),
            ResourceLane.GPU,
        )
        self.assertEqual(
            classify_transcribe_lane(TranscribeConfig(transcribe_model=TranscribeModelEnum.WHISPER_API)),
            ResourceLane.NETWORK,
        )
        # WhisperCpp: DirectCompute GPU on Windows, CPU_IO on non-Windows (--no-gpu)
        with patch("app.core.task_scheduler._is_windows", return_value=True):
            self.assertEqual(
                classify_transcribe_lane(TranscribeConfig(transcribe_model=TranscribeModelEnum.WHISPER_CPP)),
                ResourceLane.GPU,
            )
        with patch("app.core.task_scheduler._is_windows", return_value=False):
            self.assertEqual(
                classify_transcribe_lane(TranscribeConfig(transcribe_model=TranscribeModelEnum.WHISPER_CPP)),
                ResourceLane.CPU_IO,
            )

        # Subtitle stage classification
        self.assertEqual(
            classify_subtitle_lane(
                SubtitleConfig(
                    need_translate=True,
                    translator_service=TranslatorServiceEnum.OPENAI,
                    base_url="https://api.openai.com/v1",
                )
            ),
            ResourceLane.NETWORK,
        )
        self.assertEqual(
            classify_subtitle_lane(
                SubtitleConfig(
                    need_translate=True,
                    translator_service=TranslatorServiceEnum.OPENAI,
                    base_url="http://localhost:11434/v1",
                )
            ),
            ResourceLane.GPU,
        )
        self.assertEqual(
            classify_subtitle_lane(
                SubtitleConfig(need_translate=True, translator_service=TranslatorServiceEnum.OPENAI),
                llm_service=LLMServiceEnum.LM_STUDIO,
            ),
            ResourceLane.GPU,
        )
        self.assertEqual(
            classify_subtitle_lane(
                SubtitleConfig(need_translate=True, translator_service=TranslatorServiceEnum.GOOGLE)
            ),
            ResourceLane.NETWORK,
        )
        # DP enabled WITHOUT verified DP evidence track MUST still reserve the LLM's lane!
        self.assertEqual(
            classify_subtitle_lane(
                SubtitleConfig(
                    need_translate=False,
                    need_optimize=False,
                    need_split=True,
                    base_url="http://localhost:11434/v1",
                    segmentation_backend=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
                )
            ),
            ResourceLane.GPU,
        )
        # DP enabled WITH verified matching DP evidence track skips LLM splitter -> CPU_IO
        with patch("app.core.task_scheduler._dp_split_already_completed", return_value=True):
            self.assertEqual(
                classify_subtitle_lane(
                    SubtitleConfig(
                        need_translate=False,
                        need_optimize=False,
                        need_split=True,
                        base_url="http://localhost:11434/v1",
                        segmentation_backend=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
                    ),
                    subtitle_path="demo.raw.srt",
                ),
                ResourceLane.CPU_IO,
            )
        # Pure formatting without translate/optimize/split -> CPU_IO
        self.assertEqual(
            classify_subtitle_lane(
                SubtitleConfig(need_translate=False, need_optimize=False, need_split=False)
            ),
            ResourceLane.CPU_IO,
        )

        # Synthesis stage classification
        self.assertEqual(
            classify_synthesis_lane(SynthesisConfig(need_video=True, soft_subtitle=True)),
            ResourceLane.CPU_IO,
        )
        self.assertEqual(
            classify_synthesis_lane(SynthesisConfig(need_video=True, soft_subtitle=False, video_codec="H.265", video_encoder="nvenc")),
            ResourceLane.GPU,
        )
        self.assertEqual(
            classify_synthesis_lane(SynthesisConfig(need_video=True, soft_subtitle=False, video_codec="H.265", video_encoder="cpu")),
            ResourceLane.CPU_IO,
        )
        self.assertEqual(
            classify_synthesis_lane(SynthesisConfig(need_video=True, soft_subtitle=False, video_codec="VP9", video_encoder="nvenc")),
            ResourceLane.CPU_IO,
        )

    def test_gpu_serializes_while_network_and_cpu_overlap(self):
        scheduler = TaskScheduler()
        started = []

        scheduler.submit("v1", ResourceLane.GPU, "transcribe", lambda: started.append(("v1", "gpu")))
        scheduler.submit("v2", ResourceLane.GPU, "transcribe", lambda: started.append(("v2", "gpu")))
        scheduler.submit("v3", ResourceLane.NETWORK, "subtitle", lambda: started.append(("v3", "network")))
        scheduler.submit("v4", ResourceLane.CPU_IO, "export", lambda: started.append(("v4", "cpu1")))
        scheduler.submit("v5", ResourceLane.CPU_IO, "export", lambda: started.append(("v5", "cpu2")))
        scheduler.submit("v6", ResourceLane.CPU_IO, "export", lambda: started.append(("v6", "cpu3")))

        count = scheduler.dispatch()
        self.assertEqual(count, 4)
        self.assertEqual(
            started,
            [("v1", "gpu"), ("v3", "network"), ("v4", "cpu1"), ("v5", "cpu2")],
        )
        snap = scheduler.snapshot()
        self.assertEqual(snap["gpu"]["active"], ["v1"])
        self.assertEqual(snap["gpu"]["pending"], ["v2"])
        self.assertEqual(snap["network"]["active"], ["v3"])
        self.assertEqual(snap["cpu_io"]["active"], ["v4", "v5"])
        self.assertEqual(snap["cpu_io"]["pending"], ["v6"])

        # Releasing v1 on GPU unlocks v2 immediately
        scheduler.release("v1")
        self.assertEqual(scheduler.dispatch(ResourceLane.GPU), 1)
        self.assertEqual(started[-1], ("v2", "gpu"))

    def test_adaptive_network_capacity_and_retiring_worker_guard(self):
        net_cap = [1]
        scheduler = TaskScheduler(capacity_providers={ResourceLane.NETWORK: lambda: net_cap[0]})
        started = []

        scheduler.submit("n1", ResourceLane.NETWORK, "subtitle", lambda: started.append("n1"))
        scheduler.submit("n2", ResourceLane.NETWORK, "subtitle", lambda: started.append("n2"))
        self.assertEqual(scheduler.dispatch(ResourceLane.NETWORK), 1)
        self.assertEqual(started, ["n1"])

        # Raising adaptive network capacity allows n2 to dispatch without waiting for n1
        net_cap[0] = 2
        self.assertEqual(scheduler.dispatch(ResourceLane.NETWORK), 1)
        self.assertEqual(started, ["n1", "n2"])

        # Retiring worker on GPU blocks next GPU task until worker stops running
        running = [True]
        fake_worker = SimpleNamespace(isRunning=lambda: running[0])
        scheduler.submit("g1", ResourceLane.GPU, "transcribe", lambda: started.append("g1"))
        scheduler.submit("g2", ResourceLane.GPU, "transcribe", lambda: started.append("g2"))
        self.assertEqual(scheduler.dispatch(ResourceLane.GPU), 1)
        scheduler.cancel("g1", retiring_worker=fake_worker)
        self.assertEqual(scheduler.dispatch(ResourceLane.GPU), 0)
        self.assertNotIn("g2", started)

        running[0] = False
        self.assertEqual(scheduler.dispatch(ResourceLane.GPU), 1)
        self.assertIn("g2", started)

    def test_dispatch_exception_requeues_unstarted_items_from_same_round(self):
        scheduler = TaskScheduler()
        ran = []

        def boom():
            raise RuntimeError("gpu startup boom")

        scheduler.submit("g1", ResourceLane.GPU, "transcribe", boom)
        scheduler.submit("n1", ResourceLane.NETWORK, "subtitle", lambda: ran.append("n1"))

        with self.assertRaisesRegex(RuntimeError, "gpu startup boom"):
            scheduler.dispatch()

        # GPU failure released g1 AND returned unstarted n1 to pending (NOT stranded in active!)
        self.assertEqual(scheduler.active_count(), 0)
        self.assertEqual(scheduler.pending_count(ResourceLane.NETWORK), 1)
        self.assertEqual(scheduler.dispatch(), 1)
        self.assertEqual(ran, ["n1"])


class BatchPipelineOverlapTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._orig = {
            "work_dir": cfg.work_dir.value,
            "need_video": cfg.need_video.value,
            "soft_subtitle": cfg.soft_subtitle.value,
            "review_before_synthesis": cfg.review_before_synthesis.value,
            "need_translate": cfg.need_translate.value,
            "translator_service": cfg.translator_service.value,
            "llm_service": cfg.llm_service.value,
            "gemini_api_base": cfg.gemini_api_base.value,
            "ollama_api_base": cfg.ollama_api_base.value,
            "transcribe_model": cfg.transcribe_model.value,
            "faster_whisper_device": cfg.faster_whisper_device.value,
            "video_encoder": cfg.video_encoder.value,
            "video_codec": cfg.video_codec.value,
            "export_all_layouts": cfg.export_all_layouts.value,
        }
        cfg.set(cfg.work_dir, str(self.root / "work"), save=False)
        cfg.set(cfg.need_video, True, save=False)
        cfg.set(cfg.soft_subtitle, True, save=False)
        cfg.set(cfg.review_before_synthesis, False, save=False)
        cfg.set(cfg.need_translate, True, save=False)
        cfg.set(cfg.translator_service, TranslatorServiceEnum.OPENAI, save=False)
        cfg.set(cfg.llm_service, LLMServiceEnum.GEMINI, save=False)
        cfg.set(cfg.gemini_api_base, "https://generativelanguage.googleapis.com/v1beta/openai/", save=False)
        cfg.set(cfg.ollama_api_base, "http://localhost:11434/v1", save=False)
        cfg.set(cfg.transcribe_model, TranscribeModelEnum.FASTER_WHISPER, save=False)
        cfg.set(cfg.faster_whisper_device, "cuda", save=False)
        cfg.set(cfg.video_encoder, "nvenc", save=False)
        cfg.set(cfg.video_codec, "H.265", save=False)
        cfg.set(cfg.export_all_layouts, False, save=False)

    def tearDown(self):
        for name, value in self._orig.items():
            cfg.set(getattr(cfg, name), value, save=False)
        self._tmp.cleanup()

    def _make_video(self, name: str) -> Path:
        path = self.root / name
        path.write_bytes(b"fake-video-data")
        return path

    def test_video2_gpu_transcribe_overlaps_with_video1_network_subtitle(self):
        v1 = self._make_video("ep01.mp4")
        v2 = self._make_video("ep02.mp4")

        lock = threading.Lock()
        active_gpu = 0
        peak_gpu = 0
        v1_sub_entered = threading.Event()
        v2_gpu_entered = threading.Event()
        overlap_observed = threading.Event()

        class FakeTranscriptThread(QThread):
            finished = pyqtSignal(object)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)

            def __init__(self, task):
                super().__init__()
                self.task = task

            def stop(self):
                pass

            def run(self):
                nonlocal active_gpu, peak_gpu
                with lock:
                    active_gpu += 1
                    peak_gpu = max(peak_gpu, active_gpu)
                try:
                    if Path(self.task.file_path) == v2:
                        # If v1 is already inside SubtitleThread, we have genuine GPU||Network overlap!
                        if v1_sub_entered.is_set():
                            overlap_observed.set()
                        v2_gpu_entered.set()
                    out = Path(self.task.output_path)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(out))
                    time.sleep(0.03)
                finally:
                    with lock:
                        active_gpu -= 1
                self.finished.emit(self.task)

        class FakeSubtitleThread(QThread):
            finished = pyqtSignal(str, str)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)
            skipped_summary = pyqtSignal(list)

            def __init__(self, task):
                super().__init__()
                self.task = task
                self.untranslated_rows = []

            def stop(self):
                pass

            def run(self):
                if Path(self.task.video_path) == v1:
                    v1_sub_entered.set()
                    # Hold v1's network translation open until v2 enters GPU transcription
                    if v2_gpu_entered.wait(timeout=3.0):
                        overlap_observed.set()
                out = Path(self.task.output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                ASRData([ASRDataSeg("こんにちは", 0, 1000, "你好")]).to_srt(save_path=str(out))
                self.finished.emit(self.task.video_path, str(out))

        batch = BatchProcessThread()
        completed = []
        errors = []
        batch.task_completed.connect(completed.append)
        batch.task_error.connect(lambda p, e: errors.append((p, e)))

        with (
            patch("app.thread.batch_process_thread.TranscriptThread", FakeTranscriptThread),
            patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread),
            patch("app.core.task_factory.is_audio_only_media", return_value=False),
            patch("app.core.task_scheduler.is_audio_only_media", return_value=False),
            patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False),
        ):
            try:
                batch.add_task(BatchTask(str(v1), BatchTaskType.FULL_PROCESS))
                batch.add_task(BatchTask(str(v2), BatchTaskType.FULL_PROCESS))
                self.assertTrue(_settle(lambda: len(completed) == 2, timeout=5.0))
            finally:
                batch.stop_all()
                _settle(lambda: not batch.isRunning(), timeout=2.0)

        self.assertEqual(errors, [])
        self.assertEqual(set(completed), {str(v1), str(v2)})
        self.assertEqual(peak_gpu, 1)
        self.assertTrue(overlap_observed.is_set(), "Video 2 GPU transcribe did not overlap with Video 1 Network subtitle")
        self.assertEqual(batch.scheduler.active_count(), 0)

    def test_local_llm_translation_serializes_on_gpu_lane_without_vram_clash(self):
        cfg.set(cfg.llm_service, LLMServiceEnum.OLLAMA, save=False)
        v1 = self._make_video("local1.mp4")
        v2 = self._make_video("local2.mp4")

        lock = threading.Lock()
        active_gpu_workers = 0
        peak_gpu_workers = 0

        class FakeTranscriptThread(QThread):
            finished = pyqtSignal(object)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)

            def __init__(self, task):
                super().__init__()
                self.task = task

            def stop(self):
                pass

            def run(self):
                nonlocal active_gpu_workers, peak_gpu_workers
                with lock:
                    active_gpu_workers += 1
                    peak_gpu_workers = max(peak_gpu_workers, active_gpu_workers)
                try:
                    time.sleep(0.05)
                    out = Path(self.task.output_path)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(out))
                finally:
                    with lock:
                        active_gpu_workers -= 1
                self.finished.emit(self.task)

        class FakeSubtitleThread(QThread):
            finished = pyqtSignal(str, str)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)
            skipped_summary = pyqtSignal(list)

            def __init__(self, task):
                super().__init__()
                self.task = task
                self.untranslated_rows = []

            def stop(self):
                pass

            def run(self):
                nonlocal active_gpu_workers, peak_gpu_workers
                with lock:
                    active_gpu_workers += 1
                    peak_gpu_workers = max(peak_gpu_workers, active_gpu_workers)
                try:
                    time.sleep(0.05)
                    out = Path(self.task.output_path)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ASRData([ASRDataSeg("こんにちは", 0, 1000, "你好")]).to_srt(save_path=str(out))
                finally:
                    with lock:
                        active_gpu_workers -= 1
                self.finished.emit(self.task.video_path, str(out))

        batch = BatchProcessThread()
        completed = []
        batch.task_completed.connect(completed.append)

        with (
            patch("app.thread.batch_process_thread.TranscriptThread", FakeTranscriptThread),
            patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread),
            patch("app.core.task_factory.is_audio_only_media", return_value=False),
            patch("app.core.task_scheduler.is_audio_only_media", return_value=False),
            patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False),
        ):
            try:
                batch.add_task(BatchTask(str(v1), BatchTaskType.FULL_PROCESS))
                batch.add_task(BatchTask(str(v2), BatchTaskType.FULL_PROCESS))
                self.assertTrue(_settle(lambda: len(completed) == 2, timeout=5.0))
            finally:
                batch.stop_all()
                _settle(lambda: not batch.isRunning(), timeout=2.0)

        self.assertEqual(set(completed), {str(v1), str(v2)})
        self.assertEqual(peak_gpu_workers, 1, "Local Ollama translation must NOT overlap with Whisper on GPU")

    def test_needs_review_releases_network_lane_so_next_video_completes(self):
        cfg.set(cfg.review_before_synthesis, True, save=False)
        v1 = self._make_video("review1.mp4")
        v2 = self._make_video("review2.mp4")

        class FakeTranscriptThread(QThread):
            finished = pyqtSignal(object)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)

            def __init__(self, task):
                super().__init__()
                self.task = task

            def stop(self):
                pass

            def run(self):
                out = Path(self.task.output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(out))
                self.finished.emit(self.task)

        class FakeSubtitleThread(QThread):
            finished = pyqtSignal(str, str)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)
            skipped_summary = pyqtSignal(list)

            def __init__(self, task):
                super().__init__()
                self.task = task
                self.untranslated_rows = ["1"] if Path(task.video_path) == v1 else []

            def stop(self):
                pass

            def run(self):
                out = Path(self.task.output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                tr = "" if Path(self.task.video_path) == v1 else "你好"
                ASRData([ASRDataSeg("こんにちは", 0, 1000, tr)]).to_srt(save_path=str(out))
                self.finished.emit(self.task.video_path, str(out))

        batch = BatchProcessThread()
        completed = []
        needs_review = []
        batch.task_completed.connect(completed.append)
        batch.task_needs_review.connect(lambda p, n: needs_review.append((p, n)))

        with (
            patch("app.thread.batch_process_thread.TranscriptThread", FakeTranscriptThread),
            patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread),
            patch("app.core.task_factory.is_audio_only_media", return_value=False),
            patch("app.core.task_scheduler.is_audio_only_media", return_value=False),
            patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False),
        ):
            try:
                t1 = BatchTask(str(v1), BatchTaskType.FULL_PROCESS)
                t2 = BatchTask(str(v2), BatchTaskType.FULL_PROCESS)
                batch.add_task(t1)
                batch.add_task(t2)
                self.assertTrue(_settle(lambda: len(needs_review) == 1 and len(completed) == 1, timeout=5.0))
                self.assertEqual(t1.status, BatchTaskStatus.NEEDS_REVIEW)
                self.assertEqual(t2.status, BatchTaskStatus.COMPLETED)
                self.assertIsNone(batch.scheduler.active_lane_of(str(v1)))
                self.assertEqual(batch.scheduler.active_count(), 0)
            finally:
                batch.stop_all()
                _settle(lambda: not batch.isRunning(), timeout=2.0)

    def test_hard_sub_nvenc_synthesis_queues_behind_active_gpu_transcribe(self):
        cfg.set(cfg.soft_subtitle, False, save=False)
        cfg.set(cfg.video_encoder, "nvenc", save=False)
        v1 = self._make_video("hard1.mp4")
        v2 = self._make_video("hard2.mp4")

        lock = threading.Lock()
        active_gpu = 0
        peak_gpu = 0
        v2_gpu_started = threading.Event()
        release_v2_gpu = threading.Event()
        v1_synth_queued = threading.Event()

        class FakeTranscriptThread(QThread):
            finished = pyqtSignal(object)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)

            def __init__(self, task):
                super().__init__()
                self.task = task

            def stop(self):
                pass

            def run(self):
                nonlocal active_gpu, peak_gpu
                with lock:
                    active_gpu += 1
                    peak_gpu = max(peak_gpu, active_gpu)
                try:
                    if Path(self.task.file_path) == v2:
                        v2_gpu_started.set()
                        release_v2_gpu.wait(timeout=3.0)
                    out = Path(self.task.output_path)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(out))
                finally:
                    with lock:
                        active_gpu -= 1
                self.finished.emit(self.task)

        class FakeSubtitleThread(QThread):
            finished = pyqtSignal(str, str)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)
            skipped_summary = pyqtSignal(list)

            def __init__(self, task):
                super().__init__()
                self.task = task
                self.untranslated_rows = []

            def stop(self):
                pass

            def run(self):
                if Path(self.task.video_path) == v1:
                    # Wait until v2 is actively holding the GPU lane
                    v2_gpu_started.wait(timeout=3.0)
                out = Path(self.task.output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                ASRData([ASRDataSeg("こんにちは", 0, 1000, "你好")]).to_ass(None, "译文在上", str(out))
                self.finished.emit(self.task.video_path, str(out))

        class FakeSynthesisThread(QThread):
            finished = pyqtSignal(object)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)

            def __init__(self, task):
                super().__init__()
                self.task = task

            def stop(self):
                pass

            def run(self):
                nonlocal active_gpu, peak_gpu
                with lock:
                    active_gpu += 1
                    peak_gpu = max(peak_gpu, active_gpu)
                try:
                    time.sleep(0.03)
                finally:
                    with lock:
                        active_gpu -= 1
                self.finished.emit(self.task)

        batch = BatchProcessThread()
        completed = []
        batch.task_completed.connect(completed.append)
        batch.task_progress.connect(
            lambda p, _prog, msg: v1_synth_queued.set() if p == str(v1) and "GPU" in msg else None
        )

        with (
            patch("app.thread.batch_process_thread.TranscriptThread", FakeTranscriptThread),
            patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread),
            patch("app.thread.batch_process_thread.VideoSynthesisThread", FakeSynthesisThread),
            patch("app.core.task_factory.is_audio_only_media", return_value=False),
            patch("app.core.task_scheduler.is_audio_only_media", return_value=False),
            patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False),
        ):
            try:
                batch.add_task(BatchTask(str(v1), BatchTaskType.FULL_PROCESS))
                batch.add_task(BatchTask(str(v2), BatchTaskType.FULL_PROCESS))
                # Wait until v1 finishes translation and queues its NVENC synthesis behind v2's GPU transcribe
                self.assertTrue(_settle(v1_synth_queued.is_set, timeout=4.0))
                self.assertEqual(batch.scheduler.pending_lane_of(str(v1)), ResourceLane.GPU)
                release_v2_gpu.set()
                self.assertTrue(_settle(lambda: len(completed) == 2, timeout=5.0))
            finally:
                release_v2_gpu.set()
                batch.stop_all()
                _settle(lambda: not batch.isRunning(), timeout=2.0)

        self.assertEqual(set(completed), {str(v1), str(v2)})
        self.assertEqual(peak_gpu, 1, "NVENC synthesis must never collide with Whisper on the GPU lane")

    def test_stale_callbacks_after_cancel_and_resubmit_cannot_release_new_task_slot(self):
        video = self._make_video("rerun.mp4")
        batch = BatchProcessThread()

        # Task A takes GPU slot with gen=1
        task_a = BatchTask(str(video), BatchTaskType.TRANSCRIBE)
        batch.current_tasks[str(video)] = task_a
        gen_a = batch.scheduler.submit(str(video), ResourceLane.GPU, "transcribe", lambda: None, payload=task_a)
        batch.scheduler.dispatch(ResourceLane.GPU)
        task_a.active_generation = gen_a
        self.assertEqual(batch.scheduler.active_count(ResourceLane.GPU), 1)

        # Cancel Task A and immediately submit Task B for the exact same file_path -> gen=2
        batch.stop_task(str(video))
        task_b = BatchTask(str(video), BatchTaskType.TRANSCRIBE)
        task_b.status = BatchTaskStatus.RUNNING
        batch.current_tasks[str(video)] = task_b
        gen_b = batch.scheduler.submit(str(video), ResourceLane.GPU, "transcribe", lambda: None, payload=task_b)
        batch.scheduler.dispatch(ResourceLane.GPU)
        task_b.active_generation = gen_b
        self.assertEqual(batch.scheduler.active_count(ResourceLane.GPU), 1)
        self.assertEqual(batch.scheduler.active_generation_of(str(video)), gen_b)

        # Deliver stale Task A finished & error callbacks (both with gen_a and legacy None)
        batch._on_finished_wrapper(task_a, SimpleNamespace(output_path="old.srt"), generation=gen_a)
        batch._on_error_wrapper(task_a, "stale error", generation=gen_a)
        batch._on_finished_wrapper(task_a, SimpleNamespace(output_path="old.srt"))
        batch._on_error_wrapper(task_a, "stale error no gen")

        # Task B MUST still own its active GPU slot untouched!
        self.assertEqual(batch.scheduler.active_count(ResourceLane.GPU), 1)
        self.assertEqual(batch.scheduler.active_generation_of(str(video)), gen_b)
        self.assertEqual(task_b.status, BatchTaskStatus.RUNNING)

    def test_late_signals_from_an_earlier_stage_leave_current_worker_and_status_intact(self):
        video = self._make_video("handoff.mp4")
        batch = BatchProcessThread()
        task = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
        batch.current_tasks[task.file_path] = task
        worker = Mock()
        task.current_thread = worker
        task.active_generation = 2
        task.status = BatchTaskStatus.RUNNING
        batch.threads.append(worker)
        progress = Mock()

        batch._report_stage_progress(task, 1, progress, 70, "stale")
        batch._on_finished_wrapper(task, generation=1)
        batch._on_error_wrapper(task, "stale", generation=1)
        batch.on_full_process_finished(task, None, generation=1)
        batch.on_full_process_subtitle_finished(task, str(video), "stale.srt", generation=1)
        batch._on_trans_sub_finished_wrapper(task, None, generation=1)
        progress.assert_not_called()
        self.assertIn(worker, batch.threads)
        self.assertIs(task.current_thread, worker)
        self.assertEqual(task.status, BatchTaskStatus.RUNNING)

        batch._report_stage_progress(task, 2, progress, 20, "current")
        progress.assert_called_once_with(task, 20, "current")
        task.active_generation = None
        task.status = BatchTaskStatus.COMPLETED
        batch._on_error_wrapper(task, "late error", generation=2)
        self.assertEqual(task.status, BatchTaskStatus.COMPLETED)

    def test_cancel_and_resubmit_between_claim_and_runner_start_keeps_new_gpu_generation(self):
        video = self._make_video("claim_race.mp4")
        batch = BatchProcessThread()

        # 1) Entry stage race: Task A claimed (gen=1), cancelled & Task B claimed (gen=2) BEFORE Task A's runner runs
        task_a = BatchTask(str(video), BatchTaskType.TRANSCRIBE)
        batch.current_tasks[str(video)] = task_a
        batch.task_queue.put(task_a)
        batch._drain_ingress_queue()
        claimed_a = batch.scheduler.claim_next(ResourceLane.GPU)
        self.assertEqual(len(claimed_a), 1)
        item_a = claimed_a[0]
        self.assertTrue(item_a.pass_generation)

        batch.stop_task(str(video))
        task_b = BatchTask(str(video), BatchTaskType.TRANSCRIBE)
        task_b.status = BatchTaskStatus.RUNNING
        batch.current_tasks[str(video)] = task_b
        batch.task_queue.put(task_b)
        batch._drain_ingress_queue()
        claimed_b = batch.scheduler.claim_next(ResourceLane.GPU)
        self.assertEqual(len(claimed_b), 1)
        gen_b = claimed_b[0].generation
        self.assertNotEqual(item_a.generation, gen_b)
        self.assertEqual(batch.scheduler.active_generation_of(str(video)), gen_b)

        # Execute stale Task A runner with its own claimed generation -> MUST NOT release Task B's GPU slot!
        with patch("app.thread.batch_process_thread.TranscriptThread") as mock_tr:
            item_a.runner(item_a.generation)
            mock_tr.assert_not_called()
        self.assertEqual(batch.scheduler.active_generation_of(str(video)), gen_b)
        self.assertEqual(batch.scheduler.active_count(ResourceLane.GPU), 1)

        # 2) Next-stage race via _schedule_next_stage: same protection when cancelled between claim & runner start
        batch.scheduler.release(str(video), generation=gen_b)
        started_stale = []
        task_c = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
        batch.current_tasks[str(video)] = task_c
        # Occupy GPU briefly so _schedule_next_stage queues task_c without dispatching immediately
        batch.scheduler.submit("blocker", ResourceLane.GPU, "transcribe", lambda: None)
        batch.scheduler.dispatch(ResourceLane.GPU)
        batch._schedule_next_stage(
            task_c, ResourceLane.GPU, "synthesis", lambda g: started_stale.append(g)
        )
        batch.scheduler.release("blocker")
        claimed_c = batch.scheduler.claim_next(ResourceLane.GPU)
        self.assertEqual(len(claimed_c), 1)
        item_c = claimed_c[0]

        batch.stop_task(str(video))
        task_d = BatchTask(str(video), BatchTaskType.FULL_PROCESS)
        batch.current_tasks[str(video)] = task_d
        gen_d = batch.scheduler.submit(str(video), ResourceLane.GPU, "transcribe", lambda: None, payload=task_d)
        batch.scheduler.dispatch(ResourceLane.GPU)
        self.assertEqual(batch.scheduler.active_generation_of(str(video)), gen_d)

        item_c.runner(item_c.generation)
        self.assertEqual(started_stale, [])
        self.assertEqual(batch.scheduler.active_generation_of(str(video)), gen_d)
        self.assertEqual(batch.scheduler.active_count(ResourceLane.GPU), 1)

    def test_dp_skip_decision_uses_single_shared_router_helper(self):
        from app.core.bk_asr.segmentation_router import should_skip_llm_split_for_dp

        segs = [ASRDataSeg("こんにちは", 0, 1000)]
        self.assertFalse(should_skip_llm_split_for_dp(None, segs))
        self.assertFalse(should_skip_llm_split_for_dp(None, []))

        srt = self.root / "dp_shared.srt"
        ASRData(segs).to_srt(save_path=str(srt))
        cfg_dp = SubtitleConfig(
            need_translate=False,
            need_optimize=False,
            need_split=True,
            base_url="http://localhost:11434/v1",
            segmentation_backend=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
        )
        with patch("app.core.bk_asr.segmentation_router.should_skip_llm_split_for_dp", return_value=True) as mock_skip:
            lane = classify_subtitle_lane(cfg_dp, subtitle_path=str(srt))
        self.assertEqual(lane, ResourceLane.CPU_IO)
        mock_skip.assert_called_once()

        with patch("app.core.bk_asr.segmentation_router.should_skip_llm_split_for_dp", return_value=False) as mock_skip2:
            lane2 = classify_subtitle_lane(cfg_dp, subtitle_path=str(srt))
        self.assertEqual(lane2, ResourceLane.GPU)
        mock_skip2.assert_called_once()

    def test_queued_subtitle_stage_started_by_scheduler_thread_preserves_review_rows(self):
        for mode in (BatchTaskType.FULL_PROCESS, BatchTaskType.TRANS_SUB):
            with self.subTest(mode=mode):
                v1 = self._make_video(f"{mode.name}_1.mp4")
                v2 = self._make_video(f"{mode.name}_2.mp4")
                v1_sub_entered = threading.Event()
                release_v1_sub = threading.Event()
                v2_sub_queued = threading.Event()
                expected_skip = {"stage": "optimize", "row_key": "2", "reason": "skipped"}

                class FakeTranscriptThread(QThread):
                    finished = pyqtSignal(object)
                    progress = pyqtSignal(int, str)
                    error = pyqtSignal(str)

                    def __init__(self, task):
                        super().__init__()
                        self.task = task

                    def stop(self):
                        pass

                    def run(self):
                        out = Path(self.task.output_path)
                        out.parent.mkdir(parents=True, exist_ok=True)
                        ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(out))
                        self.finished.emit(self.task)

                class FakeSubtitleThread(QThread):
                    finished = pyqtSignal(str, str)
                    progress = pyqtSignal(int, str)
                    error = pyqtSignal(str)
                    skipped_summary = pyqtSignal(list)

                    def __init__(self, task):
                        super().__init__()
                        self.task = task
                        self.untranslated_rows = []
                        # Deliberately omit `skipped_items` to verify Qt `skipped_summary` delivery
                        # even when constructed on BatchProcessThread.run() (no Qt event loop)!

                    def stop(self):
                        pass

                    def run(self):
                        if Path(self.task.video_path) == v1:
                            v1_sub_entered.set()
                            release_v1_sub.wait(timeout=4.0)
                        out = Path(self.task.output_path)
                        out.parent.mkdir(parents=True, exist_ok=True)
                        ASRData([ASRDataSeg("こんにちは", 0, 1000, "你好")]).to_srt(save_path=str(out))
                        if Path(self.task.video_path) == v2:
                            self.skipped_summary.emit([expected_skip])
                        self.finished.emit(self.task.video_path, str(out))

                batch = BatchProcessThread()
                completed = []
                batch.task_completed.connect(completed.append)
                batch.task_progress.connect(
                    lambda p, _prog, msg: v2_sub_queued.set() if p == str(v2) and "等待" in msg else None
                )

                t1 = BatchTask(str(v1), mode)
                t2 = BatchTask(str(v2), mode)
                with (
                    patch("app.thread.batch_process_thread.TranscriptThread", FakeTranscriptThread),
                    patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread),
                    patch("app.core.task_factory.is_audio_only_media", return_value=False),
                    patch("app.core.task_scheduler.is_audio_only_media", return_value=False),
                    patch("app.thread.batch_process_thread.is_audio_only_media", return_value=False),
                ):
                    try:
                        batch.add_task(t1)
                        batch.add_task(t2)
                        # Wait until v1 holds NETWORK and v2's subtitle stage is queued on NETWORK
                        self.assertTrue(_settle(lambda: v1_sub_entered.is_set() and v2_sub_queued.is_set(), timeout=4.0))
                        release_v1_sub.set()
                        self.assertTrue(_settle(lambda: len(completed) == 2, timeout=5.0))
                    finally:
                        release_v1_sub.set()
                        batch.stop_all()
                        _settle(lambda: not batch.isRunning(), timeout=2.0)

                self.assertEqual(t2.status, BatchTaskStatus.COMPLETED)
                self.assertEqual(t2.review_rows, [expected_skip])

    def test_mid_wait_model_switch_keeps_snapshotted_cloud_config_in_network_lane(self):
        s1 = self.root / "s1.srt"
        s2 = self.root / "s2.srt"
        s3 = self.root / "s3.srt"
        for p in (s1, s2, s3):
            ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(p))

        s1_entered = threading.Event()
        release_s1 = threading.Event()
        seen_urls = {}

        class FakeSubtitleThread(QThread):
            finished = pyqtSignal(str, str)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)
            skipped_summary = pyqtSignal(list)

            def __init__(self, task):
                super().__init__()
                self.task = task
                self.untranslated_rows = []
                seen_urls[task.subtitle_path] = task.subtitle_config.base_url

            def stop(self):
                pass

            def run(self):
                if Path(self.task.subtitle_path) == s1:
                    s1_entered.set()
                    release_s1.wait(timeout=4.0)
                self.finished.emit("", self.task.output_path)

        batch = BatchProcessThread()
        completed = []
        batch.task_completed.connect(completed.append)

        with patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread):
            try:
                # Enqueue s1 and s2 while global LLM is Gemini (cloud -> NETWORK)
                batch.add_task(BatchTask(str(s1), BatchTaskType.SUBTITLE))
                batch.add_task(BatchTask(str(s2), BatchTaskType.SUBTITLE))
                self.assertTrue(
                    _settle(
                        lambda: s1_entered.is_set()
                        and batch.scheduler.pending_lane_of(str(s2)) == ResourceLane.NETWORK,
                        timeout=4.0,
                    )
                )

                # Switch global LLM to local Ollama WHILE s2 is waiting in NETWORK queue!
                cfg.set(cfg.llm_service, LLMServiceEnum.OLLAMA, save=False)

                # Enqueue s3 AFTER the switch -> s3 MUST snapshot Ollama and route to GPU
                batch.add_task(BatchTask(str(s3), BatchTaskType.SUBTITLE))
                self.assertTrue(_settle(lambda: str(s3) in completed, timeout=4.0))

                # Now release s1 -> s2 MUST still run with its snapshotted Gemini URL (NOT localhost!)
                release_s1.set()
                self.assertTrue(_settle(lambda: len(completed) == 3, timeout=4.0))
            finally:
                release_s1.set()
                batch.stop_all()
                _settle(lambda: not batch.isRunning(), timeout=2.0)

        self.assertIn("generativelanguage.googleapis.com", seen_urls[str(s2)])
        self.assertIn("localhost:11434", seen_urls[str(s3)])

    def test_invalid_ipv6_endpoint_fails_single_task_without_crashing_scheduler_loop(self):
        bad_srt = self.root / "bad_url.srt"
        good_srt = self.root / "good_url.srt"
        ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(bad_srt))
        ASRData([ASRDataSeg("こんにちは", 0, 1000)]).to_srt(save_path=str(good_srt))

        class FakeSubtitleThread(QThread):
            finished = pyqtSignal(str, str)
            progress = pyqtSignal(int, str)
            error = pyqtSignal(str)
            skipped_summary = pyqtSignal(list)

            def __init__(self, task):
                super().__init__()
                self.task = task

            def stop(self):
                pass

            def run(self):
                self.finished.emit("", self.task.output_path)

        batch = BatchProcessThread()
        errors = []
        completed = []
        batch.task_error.connect(lambda p, e: errors.append((p, e)))
        batch.task_completed.connect(completed.append)

        with patch("app.thread.batch_process_thread.SubtitleThread", FakeSubtitleThread):
            try:
                cfg.set(cfg.gemini_api_base, "http://[::1:1234/v1", save=False)
                bad_task = BatchTask(str(bad_srt), BatchTaskType.SUBTITLE)
                batch.add_task(bad_task)
                self.assertTrue(_settle(lambda: len(errors) == 1, timeout=4.0))
                self.assertEqual(bad_task.status, BatchTaskStatus.FAILED)
                self.assertTrue(batch.isRunning(), "BatchProcessThread.run() must stay alive after one bad URL")

                # Fix endpoint and queue a valid task -> scheduler loop keeps working!
                cfg.set(cfg.gemini_api_base, "https://generativelanguage.googleapis.com/v1beta/openai/", save=False)
                good_task = BatchTask(str(good_srt), BatchTaskType.SUBTITLE)
                batch.add_task(good_task)
                self.assertTrue(_settle(lambda: str(good_srt) in completed, timeout=4.0))
                self.assertEqual(good_task.status, BatchTaskStatus.COMPLETED)
            finally:
                batch.stop_all()
                _settle(lambda: not batch.isRunning(), timeout=2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
