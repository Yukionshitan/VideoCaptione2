import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.whisper_gpu_worker import (
    WORKER_VERSION,
    format_srt_timestamp,
    split_segment_cues,
)
from app.core.utils.faster_whisper_runtime import ProgramInfo


class WhisperGpuWorkerUnitTests(unittest.TestCase):
    def test_format_srt_timestamp_handles_boundaries(self):
        self.assertEqual(format_srt_timestamp(-1.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(0.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(3661.236), "01:01:01,236")

    def test_split_segment_cues_splits_sentences_commas_and_preserves_decimals(self):
        seg = {
            "start": 1.0,
            "end": 9.0,
            "text": "進捗は81.5%です。次の工程に進みます、準備してください。",
            "words": [
                {"start": 1.0, "end": 1.5, "word": "進捗は"},
                {"start": 1.5, "end": 2.0, "word": "81."},
                {"start": 2.0, "end": 2.5, "word": "5%"},
                {"start": 2.5, "end": 3.0, "word": "です。"},
                {"start": 4.0, "end": 5.0, "word": "次の工程に"},
                {"start": 5.0, "end": 6.0, "word": "進みます、"},
                {"start": 6.5, "end": 8.0, "word": "準備してください"},
                {"start": 8.0, "end": 8.2, "word": "。"},
            ],
        }
        cues = split_segment_cues(seg, sentence=True, max_line_width=16, max_comma=8, max_comma_cent=50)
        self.assertEqual([t for _, _, t in cues], [
            "進捗は81.5%です。",
            "次の工程に進みます、",
            "準備してください。",
        ])
        self.assertEqual((cues[0][0], cues[0][1]), (1.0, 3.0))
        self.assertEqual((cues[2][0], cues[2][1]), (6.5, 8.2))

    def test_split_segment_cues_one_word_mode_emits_each_word(self):
        seg = {
            "start": 1.0,
            "end": 2.0,
            "text": "はい。",
            "words": [
                {"start": 1.0, "end": 1.4, "word": "は"},
                {"start": 1.4, "end": 2.0, "word": "い。"},
            ],
        }
        cues = split_segment_cues(seg, one_word=True)
        self.assertEqual(cues, [(1.0, 1.4, "は"), (1.4, 2.0, "い。")])

    def test_non_latin_sentences_keep_separate_text_and_timing(self):
        for first, second in (("Привет.", "Пока."), ("مرحبا!", "شكرا!")):
            with self.subTest(first=first):
                segment = {"text": f"{first} {second}", "words": [
                    {"word": first, "start": 0, "end": 1},
                    {"word": " " + second, "start": 3, "end": 4},
                ]}
                self.assertEqual(split_segment_cues(segment), [(0, 1, first), (3, 4, second)])


class FasterWhisperCt2RoutingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))
        self.audio = self.root / "dialogue_16k.wav"
        self.audio.write_bytes(b"RIFFtest")
        self.xxl_dir = self.root / "xxl"
        self.xxl_dir.mkdir()
        self.executable = self.xxl_dir / "faster-whisper-xxl.exe"
        self.executable.touch()
        self.silero = (
            self.xxl_dir / "_xxl_data" / "faster_whisper" / "assets" / "silero_v4" / "files" / "silero_vad.onnx"
        )
        self.silero.parent.mkdir(parents=True)
        self.silero.write_bytes(b"onnx")
        self.model_dir = self.root / "models"
        (self.model_dir / "faster-whisper-large-v3").mkdir(parents=True)
        (self.model_dir / "faster-whisper-large-v3" / "model.bin").write_bytes(b"ct2")
        self.gpu_python = self.root / "runtime-gpu" / "python.exe"
        self.gpu_python.parent.mkdir(parents=True)
        self.gpu_python.touch()

        self.info = ProgramInfo(
            str(self.executable),
            "r245.4",
            "--batched --vad_method --ff_vocal_extract --word_timestamps --output_format [{json,srt}]",
            "r245.4:123:1",
        )
        self.enterContext(patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=self.info))
        self.enterContext(patch("app.core.bk_asr.base.CacheManager"))
        self.enterContext(patch("app.core.bk_asr.faster_whisper.MODEL_PATH", self.model_dir))

    def make_engine(self, **kwargs):
        args = {
            "audio_path": str(self.audio),
            "faster_whisper_program": str(self.executable),
            "whisper_model": "large-v3",
            "model_dir": str(self.model_dir),
            "language": "ja",
            "device": "cuda",
            "vad_filter": True,
            "vad_method": "silero_v4",
            "prepared_dialogue": True,
            "audit_dir": self.root / "audit",
            "hallucination_filter": {"enabled": False},
        }
        args.update(kwargs)
        return FasterWhisperASR(**args)

    def test_eligibility_gates_and_cache_key_separation(self):
        with patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=self.gpu_python):
            seq = self.make_engine()
            self.assertIsNotNone(seq._resolve_ct2_worker_spec())
            self.assertIsNone(self.make_engine(ff_mdx_kim2=True)._resolve_ct2_worker_spec())
            self.assertIsNone(self.make_engine(device="cpu")._resolve_ct2_worker_spec())
            self.assertIsNone(self.make_engine(vad_method="pyannote_v3")._resolve_ct2_worker_spec())
            ct2_key = seq._get_key()
        with patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=None):
            xxl_key = self.make_engine()._get_key()
        self.assertNotEqual(ct2_key, xxl_key)

        # Missing silero_v4 ONNX must disable CT2 worker instead of silently falling back to silero_v6.
        self.silero.unlink()
        with patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=self.gpu_python):
            self.assertIsNone(self.make_engine(vad_filter=True)._resolve_ct2_worker_spec())
            self.assertIsNotNone(self.make_engine(vad_filter=False)._resolve_ct2_worker_spec())

    def test_ct2_worker_runs_with_limited_cpu_env_and_updates_progress(self):
        seen = []

        def fake_start(cmd, **kwargs):
            seen.append((cmd, kwargs.get("env", {})))
            cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            self.assertEqual(cfg["compute_type"], "float16")
            self.assertEqual(cfg["patience"], 1.0)
            self.assertEqual(Path(cfg["silero_v4_onnx"]), self.silero.resolve())
            Path(cfg["output_srt"]).write_text("1\n00:00:00,500 --> 00:00:02,000\nテスト。\n", encoding="utf-8")
            Path(cfg["output_json"]).write_text(json.dumps({"segments": [], "language": "ja"}), encoding="utf-8")
            proc = Mock()
            proc.stdout = io.BytesIO(
                b"CTranslate2 4.9.1 CUDA sequential worker loading model...\n"
                b"50% | 50/100 | 00:02<<00:02 | 25.00 audio seconds/s\n"
                b"100% | 100/100 | 00:04<<00:00 | 25.00 audio seconds/s\n"
            )
            proc.wait.return_value = 0
            proc.poll.return_value = 0
            return proc

        progress = []
        with patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=self.gpu_python), \
                patch("app.core.bk_asr.faster_whisper.start_process", side_effect=fake_start):
            engine = self.make_engine()
            srt = engine._run(lambda p, m: progress.append((p, m)))

        self.assertIn("テスト。", srt)
        self.assertEqual(len(seen), 1)
        self.assertIn("whisper_gpu_worker.py", seen[0][0][2])
        self.assertEqual(seen[0][1]["KMP_BLOCKTIME"], "0")
        self.assertEqual(seen[0][1]["OMP_NUM_THREADS"], "2")
        self.assertEqual(engine.last_run["engine_backend"], WORKER_VERSION)
        self.assertIn(50, [p for p, _ in progress])
        self.assertEqual(progress[-1][0], 100)

    def test_ct2_worker_failure_falls_back_to_xxl_and_cleans_partial_output(self):
        commands = []

        def fake_start(cmd, **kwargs):
            commands.append(cmd)
            proc = Mock()
            if len(commands) == 1:
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                Path(cfg["output_srt"]).write_text("partial garbage", encoding="utf-8")
                Path(cfg["output_json"]).write_text("partial metadata", encoding="utf-8")
                proc.stdout = io.BytesIO(b"RuntimeError: simulated CUDA init failure\n")
                proc.wait.return_value = 1
                proc.poll.return_value = 1
            else:
                out_dir = Path(cmd[cmd.index("-o") + 1])
                audio = Path(cmd[cmd.index("-l") - 1])
                srt_path = out_dir / audio.with_suffix(".srt").name
                self.assertFalse(srt_path.exists())
                self.assertFalse(srt_path.with_suffix(".json").exists())
                srt_path.write_text("1\n00:00:00,500 --> 00:00:02,000\n回退成功。\n", encoding="utf-8")
                proc.stdout = io.BytesIO(b"100% | 10/10 | 00:01<<00:00 | 10.00 audio seconds/s\n")
                proc.wait.return_value = 0
                proc.poll.return_value = 0
            return proc

        with patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=self.gpu_python), \
                patch("app.core.bk_asr.faster_whisper.start_process", side_effect=fake_start):
            engine = self.make_engine()
            srt = engine._run()

        self.assertEqual(len(commands), 2)
        self.assertIn("whisper_gpu_worker.py", commands[0][2])
        self.assertEqual(Path(commands[1][0]), self.executable.resolve())
        self.assertNotIn("--batched", commands[1])
        self.assertNotIn("--batch_size", commands[1])
        self.assertIn("回退成功。", srt)

    def test_word_subtitles_still_request_timings_without_xxl_json_support(self):
        legacy = ProgramInfo(str(self.executable), "legacy", "--vad_method", "legacy:1")

        def start(cmd, **kwargs):
            config = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            self.assertTrue(config["one_word"])
            self.assertTrue(config["word_timestamps"])
            self.assertIsNone(config["output_json"])
            Path(config["output_srt"]).write_text("1\n00:00:00,100 --> 00:00:00,500\nはい\n", encoding="utf-8")
            proc = Mock(stdout=io.BytesIO())
            proc.wait.return_value = proc.poll.return_value = 0
            return proc

        with patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=legacy), \
                patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=self.gpu_python), \
                patch("app.core.bk_asr.faster_whisper.start_process", side_effect=start):
            data = self.make_engine(need_word_time_stamp=True).run()
        self.assertEqual([(s.start_time, s.end_time, s.text) for s in data.segments], [(100, 500, "はい")])

    def test_launch_failure_cache_is_reused_only_by_the_decoder_that_succeeded(self):
        from app.core.storage.cache_manager import CacheManager

        engine = self.make_engine(use_cache=True)
        engine.cache_manager = CacheManager(str(self.root / "cache"))
        self.addCleanup(engine.cache_manager.db_manager.close)
        calls = []

        def start(cmd, **kwargs):
            if Path(cmd[0]) == self.gpu_python:
                calls.append("native")
                if calls == ["native"]:
                    raise OSError("worker unavailable at launch")
                config = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                out = Path(config["output_srt"])
                text = "原生结果"
            else:
                calls.append("xxl")
                out = Path(cmd[cmd.index("-o") + 1]) / self.audio.with_suffix(".srt").name
                text = "备用结果"
            out.write_text(f"1\n00:00:00,100 --> 00:00:01,000\n{text}\n", encoding="utf-8")
            process = Mock(stdout=io.BytesIO())
            process.wait.return_value = process.poll.return_value = 0
            return process

        with patch("app.core.bk_asr.faster_whisper.start_process", side_effect=start), \
                patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=self.gpu_python) as probe:
            native_key = engine._get_key()
            fallback = engine.run()
            self.assertNotEqual(fallback.evidence_track.cache_key, native_key)
            self.assertEqual(fallback.segments[0].text, "备用结果")
            native = engine.run()
            self.assertEqual(native.segments[0].text, "原生结果")
            self.assertEqual(native.evidence_track.cache_key, native_key)
            self.assertTrue(engine.run().evidence_track.recovered_from_cache)
            probe.return_value = None
            restored = engine.run()
            self.assertTrue(restored.evidence_track.recovered_from_cache)
            self.assertEqual(restored.segments[0].text, "备用结果")
            self.assertEqual(calls, ["native", "xxl", "native"])


if __name__ == "__main__":
    unittest.main()
