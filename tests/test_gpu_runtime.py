import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from app.core.bk_asr import gpu_runtime


class GpuRuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(dir=gpu_runtime.app_temp_dir()))
        self.root = Path(directory)
        self.enterContext(patch.multiple(
            gpu_runtime,
            ROOT_PATH=self.root / "app",
            APPDATA_PATH=self.root / "AppData",
            CACHE_PATH=self.root / "AppData" / "cache",
            BIN_PATH=self.root / "resource" / "bin",
        ))
        self.addCleanup(gpu_runtime._require_cuda.cache_clear)

    def make_runtime(self, folder):
        executable = self.root / folder / "python.exe"
        executable.parent.mkdir(parents=True, exist_ok=True)
        executable.touch()
        return executable

    def test_runtime_precedence_and_probe_fallback(self):
        portable = self.make_runtime("runtime-gpu")
        legacy = self.make_runtime("AppData/gpu-worker-runtime")
        self.assertEqual(gpu_runtime.resolve_gpu_python(), portable)
        with patch.object(gpu_runtime, "run_process", side_effect=[subprocess.CalledProcessError(1, []), None]) as run:
            self.assertEqual(gpu_runtime.resolve_cuda_python(), legacy)
        self.assertEqual([call.args[0][0] for call in run.call_args_list], [str(portable), str(legacy)])

    def test_no_runtime_is_optional(self):
        with patch.object(gpu_runtime, "run_process") as run:
            self.assertIsNone(gpu_runtime.resolve_gpu_python())
            self.assertIsNone(gpu_runtime.resolve_cuda_python())
        run.assert_not_called()

    def test_worker_environment_is_local_and_parent_is_unchanged(self):
        with patch.dict(os.environ, {"TEMP": "C:/external", "PYTHONPATH": "C:/external"}):
            env = gpu_runtime.worker_env()
            self.assertEqual(os.environ["TEMP"], "C:/external")
            self.assertEqual(os.environ["PYTHONPATH"], "C:/external")
        cache = self.root / "AppData" / "cache"
        for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "TMP", "TEMP", "TMPDIR", "CUDA_CACHE_PATH"):
            self.assertTrue(Path(env[key]).is_relative_to(cache), key)
        self.assertTrue(Path(env["TEMP"]).is_dir())
        self.assertEqual(env["PATH"].split(os.pathsep)[0], str(self.root / "resource" / "bin"))
        for key in ("PYTHONNOUSERSITE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            self.assertEqual(env[key], "1")
        self.assertEqual(env["KMP_BLOCKTIME"], "0")
        self.assertNotIn("PYTHONPATH", env)
        limited = gpu_runtime.worker_env(cpu_threads=2)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            self.assertEqual(limited[key], "2")

    def test_cuda_probe_failure_is_briefly_cached_and_recovers_after_ttl(self):
        portable = self.make_runtime("runtime-gpu")
        clock = [100.0]
        with patch.object(gpu_runtime.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(gpu_runtime, "run_process", side_effect=[subprocess.CalledProcessError(1, []), None]) as run:
            self.assertIsNone(gpu_runtime.resolve_cuda_python())
            self.assertIsNone(gpu_runtime.resolve_cuda_python())
            self.assertEqual(run.call_count, 1)
            clock[0] += gpu_runtime._CUDA_FAILURE_TTL_SECONDS + 1.0
            self.assertEqual(gpu_runtime.resolve_cuda_python(), portable)
            self.assertEqual(run.call_count, 2)

    def test_ct2_cuda_probe_caches_failures_with_ttl_and_recovers(self):
        portable = self.make_runtime("runtime-gpu")
        clock = [200.0]
        with patch.object(gpu_runtime.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(gpu_runtime, "run_process", side_effect=[subprocess.CalledProcessError(1, []), None]) as run:
            self.assertIsNone(gpu_runtime.resolve_ct2_cuda_python())
            self.assertIsNone(gpu_runtime.resolve_ct2_cuda_python())
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.kwargs["env"]["OMP_NUM_THREADS"], "2")
            clock[0] += gpu_runtime._CUDA_FAILURE_TTL_SECONDS + 1.0
            self.assertEqual(gpu_runtime.resolve_ct2_cuda_python(), portable)
            self.assertEqual(run.call_count, 2)
