# -*- coding: utf-8 -*-
"""Unit tests for Phase 4A (QwenLocalRunner cancellation) and Phase 4B (headless PipelineRunner)."""

from array import array
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import wave

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_verifier import AnomalyCandidate, ASRVerifierConfig, Qwen3ASRLocalVerifier
from app.core.bk_asr.audio_clips import normalize_pcm16_bounded
from app.core.bk_asr.qwen_runner import QwenLocalRunner
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.pipeline_runner import (
    PipelineCallbacks,
    PipelineDeps,
    SubtitlePipelineRunner,
)
from app.core.utils.cancellation import CancellationToken, TaskCancelled, cancellation_scope


class QwenRunnerAndPipelineTests(unittest.TestCase):
    def test_normalize_pcm16_bounded_caps_gain_at_6x(self):
        quiet = array("h", [100, -100, 50, -50])
        boosted = normalize_pcm16_bounded(quiet, target_peak=26000, max_gain=6.0)
        self.assertEqual(max(abs(x) for x in boosted), 600)

    def test_qwen_local_runner_cancellation_kills_subprocess_tree_with_zero_orphans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "qwen3-asr-0.6b-int8"
            model_dir.mkdir()
            (model_dir / "decoder.int8.onnx").write_bytes(b"mock")

            pid_file = root / "worker.pid"
            worker = root / "slow_worker.py"
            worker.write_text(
                "import os, pathlib, sys, time\n"
                f"pathlib.Path(r'{pid_file}').write_text(str(os.getpid()), encoding='utf-8')\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            clip = root / "clip.wav"
            clip.write_bytes(b"RIFF")

            runner = QwenLocalRunner(model_dir=model_dir, worker_script=worker)
            self.assertTrue(runner.available)
            token = CancellationToken()

            def cancel_soon():
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not pid_file.is_file():
                    time.sleep(0.05)
                token.cancel()

            t = threading.Thread(target=cancel_soon, daemon=True)
            t.start()
            with self.assertRaises(TaskCancelled):
                with cancellation_scope(token):
                    runner.run_manifest(
                        [{"index": 0, "path": str(clip), "whisper": "テスト"}],
                        root,
                        timeout_base=15,
                        timeout_per_clip=5,
                    )
            t.join(timeout=5.0)
            self.assertTrue(pid_file.is_file())
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            time.sleep(0.2)
            self.assertFalse(psutil.pid_exists(pid), f"Orphan worker PID {pid} still alive!")

    def test_asr_verifier_qwen_verifier_respects_cancellation_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "qwen3-asr-0.6b-int8"
            model_dir.mkdir()
            (model_dir / "decoder.int8.onnx").write_bytes(b"mock")
            wav_path = root / "audio.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(bytes(16000 * 2))

            verifier = Qwen3ASRLocalVerifier(model_dir=model_dir)
            cand = AnomalyCandidate(
                candidate_id="c1",
                suspect_type="gap",
                error_category="missing_speech",
                start_ms=0,
                end_ms=500,
                needs_secondary_decode=True,
                primary_text="テスト",
            )
            token = CancellationToken()
            token.cancel()
            with self.assertRaises(TaskCancelled):
                with cancellation_scope(token):
                    verifier.verify_batch([cand], wav_path, ASRVerifierConfig())

    def test_pipeline_runner_executes_headless_without_qt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "demo.srt"
            out = root / "demo.out.srt"
            src.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nありがとう\n",
                encoding="utf-8",
            )

            class FakeTranslator:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = f"ZH:{seg.text}"
                    return data

                def stop(self):
                    pass

            class FakeFactory:
                @staticmethod
                def create_translator(**_kwargs):
                    return FakeTranslator()

            sub_cfg = SubtitleConfig(
                need_split=False,
                need_optimize=False,
                need_translate=True,
                translator_service=TranslatorServiceEnum.GOOGLE,
                target_language="简体中文",
                subtitle_layout="译文在上",
                need_remove_punctuation=False,
                use_cache=False,
            )
            task = SubtitleTask(
                subtitle_path=str(src),
                output_path=str(out),
                subtitle_config=sub_cfg,
                video_path=None,
            )
            progress_events = []
            runner = SubtitlePipelineRunner(
                deps=PipelineDeps(
                    translator_factory=FakeFactory,
                    remember_media_fn=lambda *_a, **_k: None,
                    hallucination_enabled=False,
                ),
                callbacks=PipelineCallbacks(
                    on_progress=lambda p, m: progress_events.append((p, m)),
                ),
            )
            result = runner.run(task)
            self.assertEqual(result.output_path, str(out))
            self.assertTrue(out.is_file())
            text = out.read_text(encoding="utf-8")
            self.assertIn("ZH:こんにちは", text)
            self.assertIn("ZH:ありがとう", text)
            self.assertTrue(any(p == 100 for p, _ in progress_events))


if __name__ == "__main__":
    unittest.main()
