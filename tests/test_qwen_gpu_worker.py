from array import array
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.core.bk_asr import qwen_runner
from app.core.bk_asr.audio_clips import write_pcm16
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.qwen_gpu_worker import echoes_context, permitted_context, transcribe_batch
from tests.test_hallucination_filter import cue, evidence


class GpuQwenTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))

    def models(self):
        models = self.root / "models"
        cpu = models / qwen_runner.QWEN_MODEL_FOLDER
        cpu.mkdir(parents=True)
        (cpu / "decoder.int8.onnx").touch()
        gpu = models / qwen_runner.QWEN_GPU_MODEL_FOLDER
        gpu.mkdir()
        (gpu / "config.json").write_text("{}", encoding="utf-8")
        (gpu / "model.safetensors").touch()
        self.enterContext(patch.object(qwen_runner, "MODEL_PATH", models))
        self.enterContext(patch.object(qwen_runner, "resolve_gpu_python", return_value=self.root / "python.exe"))
        return cpu, gpu

    def test_explicit_dir_is_not_replaced_by_installed_gpu_or_cpu(self):
        cpu, gpu = self.models()
        self.assertEqual(qwen_runner.QwenLocalRunner().gpu_model_dir, gpu)
        self.assertEqual(qwen_runner.QwenLocalRunner(model_dir=cpu).model_dir, cpu)
        self.assertIsNone(qwen_runner.QwenLocalRunner(model_dir=cpu).gpu_model_dir)
        self.assertFalse(qwen_runner.QwenLocalRunner(model_dir=self.root / "missing").available)

    def test_gpu_failure_retries_only_missing_indices_on_cpu(self):
        cpu, gpu = self.models()
        calls = []

        def run(command, **kwargs):
            manifest = json.loads(Path(command[-2]).read_text(encoding="utf-8"))
            calls.append((command, [item["index"] for item in manifest], kwargs.get("env", {})))
            entry = {"index": manifest[0]["index"], "text": "読めた"}
            if len(calls) == 1:
                entry["backend"] = "qwen3_1.7b_gpu"
            Path(command[-1]).write_text(json.dumps(entry) + "\n", encoding="utf-8")
            if len(calls) == 1:
                with Path(command[-1]).open("ab") as output:
                    output.write(b'{"index":8,"text":"' + "聞".encode("utf-8")[:2])
                raise subprocess.CalledProcessError(1, command, stderr=b"CUDA out of memory")

        with patch.dict(os.environ, {}, clear=False), \
                patch.object(qwen_runner, "resolve_cuda_python", return_value=self.root / "python.exe"), \
                patch.object(qwen_runner, "run_process", side_effect=run):
            os.environ.pop("OMP_NUM_THREADS", None)
            results = qwen_runner.QwenLocalRunner().run_manifest(
                [{"index": i, "path": "clip.wav"} for i in (5, 8)], self.root,
            )
        self.assertEqual([indices for _, indices, _ in calls], [[5, 8], [8]])
        self.assertIn(str(gpu), calls[0][0])
        self.assertIn(str(cpu), calls[1][0])
        self.assertEqual(calls[0][2]["KMP_BLOCKTIME"], "0")
        self.assertEqual(calls[0][2]["OMP_NUM_THREADS"], "2")
        self.assertEqual(calls[1][2]["KMP_BLOCKTIME"], "0")
        self.assertNotIn("OMP_NUM_THREADS", calls[1][2])
        self.assertEqual(results[5]["backend"], "qwen3_1.7b_gpu")
        self.assertEqual(set(results), {5, 8})

    def test_low_energy_disables_context_and_echo_runs_without_context(self):
        loud, quiet = self.root / "loud.wav", self.root / "quiet.wav"
        write_pcm16(loud, array("h", [2000, -2000]) * 8000)
        write_pcm16(quiet, array("h", [100, -100]) * 8000)
        context = "登場人物：佐々木様。作品背景：ホテルのマナー研修。"
        quiet_entry = {"path": str(quiet), "context": context}
        self.assertEqual(permitted_context(quiet_entry), "")
        self.assertEqual(permitted_context({"path": str(loud)}), "")
        model = Mock()
        model.transcribe.side_effect = [
            [SimpleNamespace(text=context), SimpleNamespace(text="")],
            [SimpleNamespace(text="承知しました。")],
        ]
        results = list(transcribe_batch(model, [{"path": str(loud), "context": context}, quiet_entry]))
        self.assertEqual([result.text for result in results], ["承知しました。", ""])
        self.assertEqual(model.transcribe.call_args_list[0].kwargs["context"], [context, ""])
        self.assertEqual(model.transcribe.call_args_list[1].kwargs["context"], "")
        self.assertTrue(echoes_context("佐々木。", "天神羽衣、佐々木、コンシェルジュ"))
        self.assertFalse(echoes_context("佐々木さんが来ました。", "天神羽衣、佐々木、コンシェルジュ"))
        self.assertEqual(model.transcribe.call_args_list[1].kwargs["audio"], str(loud))

    def test_cpu_fallback_does_not_populate_a_gpu_verified_transcript_cache(self):
        from app.core.bk_asr.faster_whisper import FasterWhisperASR

        cpu, gpu = self.models()
        engine = object.__new__(FasterWhisperASR)
        engine.model_dir = gpu.parent
        engine.audio_path = self.root / "clip.wav"
        engine.repair_model = None
        engine.last_run = {}
        write_pcm16(engine.audio_path, array("h", [2000]) * 16000)
        with patch("app.core.bk_asr.faster_whisper.resolve_cuda_python", return_value=None):
            self.assertEqual(engine._resolve_verify_qwen_dir(), cpu)
        for expected, actual, cacheable in [
            (gpu, "qwen3_0.6b_cpu", False), (cpu, "qwen3_0.6b_cpu", True),
            (gpu, "qwen3_1.7b_gpu", True),
        ]:
            with self.subTest(expected=expected, actual=actual), (
                patch.object(engine, "_resolve_verify_qwen_dir", return_value=expected)
            ), patch.object(qwen_runner.QwenLocalRunner, "run_manifest",
                            return_value={0: {"text": "確認", "backend": actual}}):
                engine._verify_phrases_many([(0, 900)], None, language="ja")
                self.assertEqual(engine._can_cache_result(), cacheable)

    def test_qwen_empty_result_preserves_the_line_for_review(self):
        item = evidence(text="次の動画でお会いしましょう。")
        seg = cue(item)
        decisions = []
        kept, removed = filter_hallucinations(
            [seg], [item], language="ja", decisions=decisions,
            verify_phrase=lambda *_: [],
            verification_sources={(round(item["start"] * 1000), round(item["end"] * 1000)): "qwen"},
        )
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(decisions[0]["reason"], "qwen_retry_empty_unconfirmed")

    def test_echoes_context_catches_partial_glossary_dump_without_blocking_dialogue(self):
        glossary = "佐々木、羽衣、洗脳、バイブ、ペット"
        self.assertTrue(echoes_context("あっ、佐々木、羽衣、洗脳", glossary))
        self.assertTrue(echoes_context("佐々木、洗脳", glossary))
        self.assertFalse(echoes_context("佐々木様、羽衣様がお待ちです。", glossary))

    def test_qwen_review_decisions_do_not_block_asr_cache_while_failures_do(self):
        from app.core.bk_asr.faster_whisper import FasterWhisperASR
        from app.core.bk_asr.hallucination_audit import unresolved_verification_regions
        from app.core.bk_asr.hallucination_phrases import load_phrase_catalog
        from app.core.bk_asr.hallucination_settings import HallucinationConfig

        engine = object.__new__(FasterWhisperASR)
        engine.audit_dir = self.root / "audit"
        engine.source_name = "demo.wav"
        engine.model_path = "large-v3"
        engine.crc32_hex = "deadbeef"
        engine.phrase_catalog = load_phrase_catalog("ja")
        engine.hallucination_config = HallucinationConfig()
        engine._get_key = lambda: "deadbeef-key"
        engine.last_run = {}

        review_decisions = [{
            "start_ms": 1000, "end_ms": 5000, "text": "お疲れ様でした。",
            "decision": "kept", "reason": "qwen_retry_diverged",
            "evidence": {"verification_engine": "qwen", "verification_text": "あ"},
        }]
        engine._save_filter_report("checked", review_decisions, [])
        self.assertEqual(engine.last_run["hallucination_check"]["unresolved_regions"], 1)
        self.assertEqual(engine.last_run["hallucination_check"]["cache_blocking_regions"], 0)
        self.assertTrue(engine._can_cache_result())
        self.assertFalse(engine.last_run["hallucination_check"]["report_path"].endswith("-unresolved.json"))
        self.assertEqual(len(unresolved_verification_regions(review_decisions)), 1)

        failed_decisions = [{
            "start_ms": 1000, "end_ms": 5000, "text": "お疲れ様でした。",
            "decision": "kept", "reason": "suspicious_known_phrase_retry_failed",
            "evidence": {"verification_engine": "qwen"},
        }]
        engine._save_filter_report("checked", failed_decisions, [])
        self.assertEqual(engine.last_run["hallucination_check"]["cache_blocking_regions"], 1)
        self.assertFalse(engine._can_cache_result())
        self.assertTrue(engine.last_run["hallucination_check"]["report_path"].endswith("-unresolved.json"))
