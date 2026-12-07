import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from app.core.bk_asr import vocal_separator as separator
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.transcribe import transcribe
from app.core.bk_asr.vocal_separator_worker import (
    MDXC_OVERLAP,
    configure_worker_torch_threads,
    ensure_offline_index,
)
from app.core.entities import TranscribeConfig, TranscribeModelEnum
from app.core.utils.cancellation import TaskCancelled


def write_wave(path, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10" * 3200 * channels)


class VocalSeparatorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))
        self.media = self.root / "media.mp4"
        self.media.write_bytes(b"source media")
        self.subtitle = self.root / "project" / "subtitle" / "media.raw.srt"
        self.models = self.root / "models"
        self.model_dir = self.models / "vocal-separator"
        self.model_dir.mkdir(parents=True)
        for name in (separator.MODEL_CONFIG, separator.MODEL_FILENAME):
            (self.model_dir / name).touch()
        self.enterContext(patch.object(separator, "MODEL_PATH", self.models))
        self.cuda = self.enterContext(patch.object(separator, "resolve_cuda_python", return_value=Path("gpu-python.exe")))
        self.worker = self.enterContext(patch.object(separator, "run_process", side_effect=self.separate))
        self.enterContext(patch.object(separator, "_convert_audio", side_effect=self.convert))

    @staticmethod
    def convert(_source, destination, *options):
        write_wave(destination, channels=int(options[options.index("-ac") + 1]))

    @staticmethod
    def separate(command, **_kwargs):
        write_wave(command[-1], channels=2)

    def test_persistent_cache_is_bound_to_source_and_worker_reuses_it(self):
        track = separator.prepare_dialogue_track(self.subtitle, self.media)
        self.assertEqual(track, self.subtitle.parent.parent / "audio" / "dialogue_16k.wav")
        record = json.loads(track.with_name("tracks.json").read_text(encoding="utf-8"))
        self.assertEqual(record["separator"], separator.SEPARATOR_VERSION)
        self.assertEqual(separator.prepare_dialogue_track(self.subtitle, self.media), track)
        self.worker.assert_called_once()
        self.assertEqual(self.worker.call_args.kwargs["env"]["KMP_BLOCKTIME"], "0")
        self.assertEqual(self.worker.call_args.kwargs["env"]["OMP_NUM_THREADS"], "2")
        self.assertFalse(Path(self.worker.call_args.args[0][-2]).exists())
        self.media.write_bytes(b"another source")
        self.assertIsNone(separator.resolve_dialogue_track(self.subtitle, self.media))

    def test_unavailable_worker_falls_back_and_cancel_propagates(self):
        self.cuda.return_value = None
        self.assertIsNone(separator.prepare_dialogue_track(self.subtitle, self.media))
        self.worker.assert_not_called()
        self.cuda.return_value = Path("gpu-python.exe")
        self.worker.side_effect = subprocess.CalledProcessError(1, [])
        self.assertIsNone(separator.prepare_dialogue_track(self.subtitle, self.media))
        self.worker.side_effect = TaskCancelled()
        with self.assertRaises(TaskCancelled):
            separator.prepare_dialogue_track(self.subtitle, self.media)
        self.assertIsNone(separator.resolve_dialogue_track(self.subtitle, self.media))

    def test_offline_catalog_does_not_replace_installed_catalog(self):
        ensure_offline_index(self.model_dir)
        path = self.model_dir / "download_checks.json"
        catalog = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(any(separator.MODEL_FILENAME in item for item in catalog["roformer_download_list"].values()))
        path.write_text("{}", encoding="utf-8")
        ensure_offline_index(self.model_dir)
        self.assertEqual(path.read_text(encoding="utf-8"), "{}")

    def test_only_prepared_dialogue_disables_the_legacy_filter(self):
        config = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.FASTER_WHISPER, faster_whisper_ff_mdx_kim2=True,
        )
        with patch("app.core.bk_asr.transcribe.FasterWhisperASR") as engine:
            transcribe("dialogue.wav", config, prepared_dialogue=True)
            self.assertFalse(engine.call_args.kwargs["ff_mdx_kim2"])
            self.assertTrue(engine.call_args.kwargs["prepared_dialogue"])
            transcribe("mixed.wav", config)
            self.assertTrue(engine.call_args.kwargs["ff_mdx_kim2"])

    def test_configure_worker_torch_threads_respects_env_and_is_idempotent(self):
        fake_torch = Mock()
        fake_torch.set_num_interop_threads.side_effect = [None, RuntimeError("already started")]
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}, clear=False):
            configure_worker_torch_threads(fake_torch)
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "bad"}, clear=False):
            configure_worker_torch_threads(fake_torch)
        self.assertEqual([call.args for call in fake_torch.set_num_threads.call_args_list], [(3,), (2,)])
        self.assertEqual(fake_torch.set_num_interop_threads.call_count, 2)

    def test_overlap_is_two_and_legacy_overlap_four_cache_is_reused(self):
        self.assertEqual(MDXC_OVERLAP, 2)
        track = separator.prepare_dialogue_track(self.subtitle, self.media)
        manifest = track.with_name("tracks.json")
        record = json.loads(manifest.read_text(encoding="utf-8"))
        record["separator"] = "bs_roformer_ep_368"
        manifest.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(separator.resolve_dialogue_track(self.subtitle, self.media), track)
        self.assertEqual(separator.prepare_dialogue_track(self.subtitle, self.media), track)
        self.worker.assert_called_once()
