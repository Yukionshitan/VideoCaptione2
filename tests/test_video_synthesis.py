import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application as qt_application
os.environ.setdefault(
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    str(ROOT / "runtime/Lib/site-packages/PyQt5/Qt5/plugins"),
)

from PyQt5.QtWidgets import QApplication
from PyQt5 import sip
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import (
    BatchTaskStatus, BatchTaskType, SubtitleConfig, SynthesisConfig, SynthesisTask,
    TargetLanguageEnum, VIDEO_BITRATES_MBPS,
)
from app.core.task_factory import TaskFactory
from app.core.utils.video_utils import add_subtitles
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.thread.video_synthesis_thread import VideoSynthesisThread
from app.view.video_synthesis_interface import VideoSynthesisInterface


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.original = (cfg.need_video.value, cfg.soft_subtitle.value,
                         cfg.video_bitrate_mbps.value, cfg.target_language.value,
                         cfg.video_codec.value, cfg.video_encoder.value)
        self.save = patch.object(QConfig, "save")
        self.save.start()
        cfg.set(cfg.need_video, False)
        cfg.set(cfg.soft_subtitle, True)
        cfg.set(cfg.video_bitrate_mbps, 0)
        cfg.set(cfg.target_language, TargetLanguageEnum.CHINESE_SIMPLIFIED)
        cfg.set(cfg.video_codec, "H.265")
        cfg.set(cfg.video_encoder, "nvenc")
        self.widget = VideoSynthesisInterface()

    def tearDown(self):
        sip.delete(self.widget)
        (cfg.need_video.value, cfg.soft_subtitle.value,
         cfg.video_bitrate_mbps.value, cfg.target_language.value,
         cfg.video_codec.value, cfg.video_encoder.value) = self.original
        self.save.stop()

    def test_manual_export_runs_when_automatic_export_is_off(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "video.mp4"
            subtitle = Path(folder) / "subtitle.srt"
            video.touch()
            subtitle.touch()
            self.widget.video_input.setText(str(video))
            self.widget.subtitle_input.setText(str(subtitle))
            self.widget.subtitle_mode_combo.setCurrentIndex(0)
            self.widget.bitrate_combo.setCurrentIndex(VIDEO_BITRATES_MBPS.index(6))
            self.widget.codec_combo.setCurrentText("H.264")
            self.widget.encoder_combo.setCurrentIndex(self.widget.encoder_combo.findData("cpu"))
            with patch("app.view.video_synthesis_interface.VideoSynthesisThread") as worker:
                self.widget.synthesize_button.click()
                task = worker.call_args.args[0]
                self.assertTrue(task.synthesis_config.need_video)
                self.assertFalse(task.synthesis_config.soft_subtitle)
                self.assertEqual(task.synthesis_config.video_bitrate_mbps, 6)
                self.assertEqual(task.synthesis_config.video_codec, "H.264")
                self.assertEqual(task.synthesis_config.ffmpeg_encoder, "libx264")
                self.assertEqual(Path(task.output_path), video.with_name("video中文字幕.mp4"))
                worker.return_value.start.assert_called_once()
            self.assertFalse(cfg.need_video.value)

    def test_export_settings_are_saved_and_used_by_automatic_tasks(self):
        self.widget.subtitle_mode_combo.setCurrentIndex(0)
        self.widget.bitrate_combo.setCurrentIndex(VIDEO_BITRATES_MBPS.index(4))
        self.widget.codec_combo.setCurrentText("H.264")
        self.widget.encoder_combo.setCurrentIndex(self.widget.encoder_combo.findData("cpu"))
        self.assertEqual(cfg.toDict()["Video"]["BitrateMbps"], 4)
        self.assertEqual(cfg.toDict()["Video"]["Codec"], "H.264")
        self.assertEqual(cfg.toDict()["Video"]["Encoder"], "cpu")
        self.assertIn("1.80", self.widget.bitrate_hint.text())
        task = TaskFactory.create_synthesis_task("input.mp4", "subtitle.ass", need_next_task=True)
        restored = VideoSynthesisInterface()
        try:
            self.assertEqual(restored.bitrate_combo.currentData(), 4)
            self.assertEqual(restored.codec_combo.currentData(), "H.264")
            self.assertEqual(restored.encoder_combo.currentData(), "cpu")
        finally:
            sip.delete(restored)
        self.widget.bitrate_combo.setCurrentIndex(VIDEO_BITRATES_MBPS.index(8))
        self.widget.codec_combo.setCurrentText("H.265")
        self.widget.encoder_combo.setCurrentIndex(self.widget.encoder_combo.findData("nvenc"))
        self.assertEqual(task.synthesis_config.video_bitrate_mbps, 4)
        self.assertEqual(task.synthesis_config.video_codec, "H.264")
        self.assertEqual(task.synthesis_config.video_encoder, "cpu")
        self.assertEqual(cfg.video_bitrate_mbps.value, 8)

    def test_soft_mode_preserves_encoding_choices(self):
        self.widget.subtitle_mode_combo.setCurrentIndex(0)
        self.widget.bitrate_combo.setCurrentIndex(VIDEO_BITRATES_MBPS.index(6))
        self.widget.codec_combo.setCurrentText("H.264")
        self.widget.subtitle_mode_combo.setCurrentIndex(1)
        self.assertFalse(self.widget.bitrate_combo.isEnabled())
        self.assertFalse(self.widget.codec_combo.isEnabled())
        self.assertFalse(self.widget.encoder_combo.isEnabled())
        self.assertIn("独立字幕文件", self.widget.mode_description.text())
        self.assertFalse(self.widget.need_video_checkbox.isEnabled())
        self.widget.subtitle_mode_combo.setCurrentIndex(0)
        self.assertTrue(self.widget.bitrate_combo.isEnabled())
        self.assertTrue(self.widget.codec_combo.isEnabled())
        self.assertTrue(self.widget.encoder_combo.isEnabled())
        self.assertEqual(self.widget.bitrate_combo.currentData(), 6)
        self.assertEqual(self.widget.codec_combo.currentData(), "H.264")

    def test_vp9_uses_cpu_and_restores_preferred_encoder_for_av1(self):
        cfg.set(cfg.need_video, True)
        self.widget.subtitle_mode_combo.setCurrentIndex(0)
        self.widget.codec_combo.setCurrentText("VP9")
        self.assertEqual(self.widget.encoder_combo.currentData(), "cpu")
        self.assertFalse(self.widget.encoder_combo.isEnabled())
        self.assertEqual(cfg.video_encoder.value, "nvenc")
        task = TaskFactory.create_synthesis_task("input.mp4", "subtitle.ass", need_next_task=True)
        self.assertEqual(task.output_path, "input中文字幕.webm")
        self.assertEqual(task.synthesis_config.video_encoder, "cpu")
        self.assertEqual(task.synthesis_config.ffmpeg_encoder, "libvpx-vp9")
        from app.core.task_scheduler import ResourceLane, classify_synthesis_lane
        self.assertEqual(classify_synthesis_lane(), ResourceLane.CPU_IO)

        self.widget.codec_combo.setCurrentText("AV1")
        self.assertTrue(self.widget.encoder_combo.isEnabled())
        self.assertEqual(self.widget.encoder_combo.currentData(), "nvenc")

    def test_skipped_automatic_export_does_not_report_a_created_video(self):
        task = SynthesisTask(synthesis_config=SynthesisConfig(need_video=False))
        with patch.object(self.widget, "open_video_folder") as folder, patch(
            "app.view.video_synthesis_interface.InfoBar.success"
        ) as success:
            self.widget.on_video_synthesis_finished(task)
        folder.assert_not_called()
        success.assert_not_called()
        self.assertIn("跳过", self.widget.status_label.text())

    def test_soft_mode_reports_subtitles_ready(self):
        task = SynthesisTask(subtitle_path="video.srt", synthesis_config=SynthesisConfig(soft_subtitle=True))
        with patch.object(self.widget, "open_video_folder") as folder, patch(
            "app.view.video_synthesis_interface.InfoBar.success"
        ) as success:
            self.widget.on_video_synthesis_finished(task)
        folder.assert_not_called()
        self.assertEqual(success.call_args.args[:2], ("字幕文件已就绪", "video.srt"))
        self.assertEqual(self.widget.status_label.toolTip(), "video.srt")
        self.assertIn("字幕文件已就绪", self.widget.status_label.text())

    def _batch_inputs(self, extension):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        video = Path(folder.name) / f"SPSF-93.{extension}"
        video.write_bytes(folder.name.encode())
        subtitle = video.with_suffix(".ass")
        ASRData([ASRDataSeg("こんにちは", 0, 1000, "Hello")]).save(str(subtitle))
        return str(video), str(subtitle)

    def test_batch_soft_subtitles_finish_without_starting_a_video_worker(self):
        cfg.set(cfg.need_video, True)
        cfg.set(cfg.soft_subtitle, True)
        worker = BatchProcessThread()
        video, subtitle = self._batch_inputs("mp4")
        batch_task = BatchTask(video, BatchTaskType.FULL_PROCESS)
        batch_task.status = BatchTaskStatus.RUNNING
        completed = []
        worker.task_completed.connect(completed.append)
        with patch("app.thread.batch_process_thread.VideoSynthesisThread") as synthesis:
            worker.on_full_process_subtitle_finished(batch_task, batch_task.file_path, subtitle)
        synthesis.assert_not_called()
        self.assertTrue(Path(video).with_suffix(".srt").is_file())
        self.assertEqual(batch_task.status, BatchTaskStatus.COMPLETED)
        self.assertEqual(completed, [batch_task.file_path])

    def test_batch_hard_subtitles_use_completed_tasks_target_language(self):
        cfg.set(cfg.need_video, True)
        cfg.set(cfg.soft_subtitle, False)
        worker = BatchProcessThread()
        video, subtitle = self._batch_inputs("mkv")
        batch_task = BatchTask(video, BatchTaskType.FULL_PROCESS)
        batch_task.status = BatchTaskStatus.RUNNING
        subtitle_config = SubtitleConfig(need_translate=True, target_language=TargetLanguageEnum.ENGLISH.value)
        with patch("app.thread.batch_process_thread.VideoSynthesisThread") as synthesis:
            worker.on_full_process_subtitle_finished(
                batch_task, batch_task.file_path, subtitle, subtitle_config=subtitle_config,
            )
        self.assertEqual(Path(synthesis.call_args.args[0].output_path), Path(video).with_name("SPSF-93英语字幕.mp4"))
        synthesis.return_value.start.assert_called_once()


class ThreadTests(unittest.TestCase):
    def test_soft_subtitles_use_existing_sidecar_without_creating_video(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "SPSF-93.mp4"
            sidecar = video.with_suffix(".srt")
            sidecar.write_text("subtitle", encoding="utf-8")
            task = TaskFactory.create_synthesis_task(
                str(video), str(video.with_suffix(".ass")), need_next_task=True,
                synthesis_config=SynthesisConfig(need_video=True, soft_subtitle=True),
            )
            self.assertEqual(Path(task.subtitle_path), sidecar)
            self.assertIsNone(task.output_path)
            # A task prepared before this change may still carry a video destination.
            task.output_path = str(video.with_name("【测试】SPSF-93.mp4"))
            worker = VideoSynthesisThread(task)
            finished = []
            worker.finished.connect(finished.append)
            with patch("app.thread.video_synthesis_thread.add_subtitles") as encoder:
                worker.run()
            encoder.assert_not_called()
            self.assertEqual(finished, [task])
            self.assertIsNone(task.output_path)
            self.assertEqual(list(Path(folder).iterdir()), [sidecar])

    def test_hard_subtitles_use_translation_language_only_when_exported(self):
        config = SynthesisConfig(soft_subtitle=False)
        for subtitle_config, filename in (
            (SubtitleConfig(need_translate=True, target_language=TargetLanguageEnum.CHINESE_SIMPLIFIED),
             "SPSF-93.1080p中文字幕.mp4"),
            (SubtitleConfig(need_translate=True, target_language=TargetLanguageEnum.CHINESE_TRADITIONAL.value),
             "SPSF-93.1080p繁体中文字幕.mp4"),
            (SubtitleConfig(need_translate=True, target_language=TargetLanguageEnum.ENGLISH.value,
                            subtitle_layout="仅原文"), "SPSF-93.1080p字幕.mp4"),
            (SubtitleConfig(need_translate=False, target_language=TargetLanguageEnum.ENGLISH.value),
             "SPSF-93.1080p字幕.mp4"),
        ):
            with self.subTest(filename=filename):
                task = TaskFactory.create_synthesis_task(
                    "SPSF-93.1080p.mkv", "subtitle.ass", synthesis_config=config,
                    subtitle_config=subtitle_config,
                )
                self.assertEqual(task.output_path, filename)

    def test_selected_codec_and_bitrate_reach_the_encoder(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "output.mp4"
            task = SynthesisTask(
                video_path="input.mp4", subtitle_path="subtitle.ass", output_path=str(output),
                synthesis_config=SynthesisConfig(soft_subtitle=False, video_bitrate_mbps=8, video_codec="H.264"),
            )
            worker = VideoSynthesisThread(task)
            with patch("app.thread.video_synthesis_thread.add_subtitles") as encoder:
                encoder.side_effect = lambda *args, **kwargs: output.write_bytes(b"encoded")
                worker.run()
            self.assertEqual(encoder.call_args.kwargs["video_bitrate_mbps"], 8)
            self.assertEqual(encoder.call_args.kwargs["vcodec"], "h264_nvenc")

    def test_failure_after_encoder_progress_never_reports_100_percent(self):
        task = SynthesisTask(
            video_path="input.mp4", subtitle_path="subtitle.srt", output_path="out.mp4",
            synthesis_config=SynthesisConfig(need_video=True, soft_subtitle=False),
        )
        worker = VideoSynthesisThread(task)
        progress, errors, finished = [], [], []
        worker.progress.connect(lambda value, _: progress.append(value))
        worker.error.connect(errors.append)
        worker.finished.connect(finished.append)

        def fail(*args, progress_callback, **kwargs):
            progress_callback(100, "encoder finished")
            raise RuntimeError("muxer failed")

        with patch("app.thread.video_synthesis_thread.add_subtitles", side_effect=fail):
            worker.run()
        self.assertEqual(errors, ["muxer failed"])
        self.assertFalse(finished)
        self.assertTrue(all(value < 100 for value in progress), progress)


class FFmpegTests(unittest.TestCase):
    @classmethod
    def run_ffmpeg(cls, *args, check=True):
        return subprocess.run(
            [str(ROOT / "resource/bin/ffmpeg.exe"), "-hide_banner", "-nostdin", "-y", *map(str, args)],
            capture_output=True, check=check, timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="字幕 合成'回归-")
        cls.root = Path(cls.directory.name)
        cls.video = cls.root / "原始 视频.mp4"
        cls.run_ffmpeg(
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=10:d=2",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            "-pix_fmt", "yuv420p", cls.video,
        )
        cls.subtitle = cls.root / "新的 字幕's.srt"
        cls.subtitle.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\nVISIBLE NEW SUBTITLE\n", encoding="utf-8"
        )
        cls.ass = cls.root / "样式 字幕's.ass"
        cls.ass.write_text(
            "[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 180\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Default,Arial,28,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,VISIBLE ASS SUBTITLE\n",
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def frame(self, video):
        return self.run_ffmpeg(
            "-v", "error", "-i", video, "-ss", "1", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ).stdout

    def test_srt_is_actually_burned_into_pixels(self):
        output = self.root / "硬字幕 srt.mp4"
        progress = []
        with patch("app.core.utils.video_utils.check_cuda_available", return_value=False):
            add_subtitles(
                str(self.video), str(self.subtitle), str(output), quality="ultrafast",
                vcodec="libx264",
                progress_callback=lambda value, _: progress.append(value),
            )
        self.assertEqual(len(self.frame(output)), 320 * 180)
        self.assertGreater(sum(value > 80 for value in self.frame(output)), 100)
        self.assertEqual(progress[-1], 100)
        self.assertNotIn(100, progress[:-1])

    def test_ass_is_burned_without_an_audio_stream(self):
        silent = self.root / "无音轨.mp4"
        self.run_ffmpeg("-i", self.video, "-an", "-c:v", "copy", silent)
        output = self.root / "硬字幕 ass.mp4"
        with patch("app.core.utils.video_utils.check_cuda_available", return_value=False):
            add_subtitles(
                str(silent), str(self.ass), str(output), quality="ultrafast", vcodec="libx264"
            )
        self.assertGreater(sum(value > 80 for value in self.frame(output)), 100)

    def test_default_hard_export_is_nvenc_hevc_with_burned_subtitles(self):
        output = self.root / "NVIDIA H265 烧录.mp4"
        add_subtitles(str(self.video), str(self.ass), str(output))
        info = self.run_ffmpeg("-i", output, check=False).stderr.decode("utf-8", errors="replace")
        video_stream = next(line for line in info.splitlines() if "Video: hevc" in line)
        self.assertIn("hvc1", video_stream)
        self.assertIn("hevc_nvenc", info)
        self.assertGreater(sum(value > 80 for value in self.frame(output)), 100)

    def test_selected_codec_encodes_with_cbr_and_keeps_burned_text(self):
        for stream, encoder in (("hevc", "hevc_nvenc"), ("h264", "h264_nvenc"), ("av1", "av1_nvenc")):
            with self.subTest(codec=stream):
                output = self.root / f"NVIDIA {stream} 4Mbps.mp4"
                with patch("app.core.utils.video_utils.subprocess.Popen", wraps=subprocess.Popen) as process:
                    add_subtitles(str(self.video), str(self.ass), str(output), vcodec=encoder, video_bitrate_mbps=4)
                command = process.call_args.args[0]
                self.assertEqual(command[command.index("-b:v") + 1], "4M")
                self.assertEqual(command[command.index("-rc") + 1], "cbr")
                self.assertNotIn("-cq", command)
                info = self.run_ffmpeg("-i", output, check=False).stderr.decode("utf-8", errors="replace")
                self.assertIn(f"Video: {stream}", info)
                self.assertGreater(sum(value > 80 for value in self.frame(output)), 100)

    def test_cpu_export_formats_burn_subtitles_and_keep_audio(self):
        for codec, stream, suffix, audio in (
            ("H.264", "h264", ".mp4", "aac"), ("H.265", "hevc", ".mp4", "aac"),
            ("AV1", "av1", ".mp4", "aac"), ("VP9", "vp9", ".webm", "opus"),
        ):
            with self.subTest(codec=codec):
                task = TaskFactory.create_synthesis_task(
                    str(self.video), str(self.ass),
                    synthesis_config=SynthesisConfig(
                        soft_subtitle=False, video_codec=codec, video_encoder="cpu",
                    ),
                )
                self.assertEqual(Path(task.output_path).suffix, suffix)
                worker = VideoSynthesisThread(task)
                errors = []
                worker.error.connect(errors.append)
                with patch("app.core.utils.video_utils.check_cuda_available",
                           side_effect=AssertionError("CPU export attempted CUDA")):
                    worker.run()
                self.assertEqual(errors, [])
                info = self.run_ffmpeg("-i", task.output_path, check=False).stderr.decode("utf-8", errors="replace")
                self.assertIn(f"Video: {stream}", info)
                self.assertIn(f"Audio: {audio}", info)
                self.assertGreater(sum(value > 80 for value in self.frame(task.output_path)), 100)

    def test_soft_export_uses_selected_external_subtitle_and_marks_it_default(self):
        old = self.root / "old.srt"
        old.write_text("1\n00:00:00,000 --> 00:00:02,000\nOLD SUBTITLE\n", encoding="utf-8")
        existing = self.root / "already subtitled.mp4"
        self.run_ffmpeg(
            "-i", self.video, "-i", old, "-map", "0:v:0", "-map", "0:a?",
            "-map", "1:s:0", "-c", "copy", "-c:s", "mov_text", existing,
        )
        output = self.root / "新的软字幕.mp4"
        add_subtitles(str(existing), str(self.subtitle), str(output), soft_subtitle=True)
        extracted = self.run_ffmpeg(
            "-v", "error", "-i", output, "-map", "0:s:0", "-c:s", "srt", "-f", "srt", "pipe:1"
        ).stdout.decode("utf-8")
        self.assertIn("VISIBLE NEW SUBTITLE", extracted)
        self.assertNotIn("OLD SUBTITLE", extracted)
        info = self.run_ffmpeg("-i", output, check=False).stderr.decode("utf-8", errors="replace")
        subtitle_stream = next(line for line in info.splitlines() if "Subtitle: mov_text" in line)
        self.assertIn("(default)", subtitle_stream)
        self.assertFalse(any(value > 80 for value in self.frame(output)))

    def test_soft_export_error_is_reported_with_ffmpeg_details(self):
        invalid = self.root / "invalid.srt"
        invalid.write_text("not a subtitle", encoding="utf-8")
        progress = []
        with self.assertRaisesRegex(RuntimeError, "FFmpeg.*退出码") as error:
            add_subtitles(
                str(self.video), str(invalid), str(self.root / "failed.mp4"),
                soft_subtitle=True, progress_callback=lambda value, _: progress.append(value),
            )
        self.assertIn("Invalid data", str(error.exception))
        self.assertNotIn(100, progress)

    def test_failed_retry_preserves_existing_video_and_cleans_partial_export(self):
        output = self.root / "existing result.mp4"
        output.write_bytes(b"existing completed video")
        progress = []
        with patch("app.core.utils.video_utils.check_cuda_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg.*退出码"):
                add_subtitles(str(self.video), str(self.subtitle), str(output), vcodec="invalid_encoder",
                              progress_callback=lambda value, _: progress.append(value))
        self.assertEqual(output.read_bytes(), b"existing completed video")
        self.assertFalse(list(self.root.glob(".videocaptioner-*")))
        self.assertNotIn(100, progress)

    def test_successful_export_replaces_existing_video_before_reporting_complete(self):
        output = self.root / "replace existing result.mp4"
        output.write_bytes(b"old result")
        completed_sizes = []
        add_subtitles(str(self.video), str(self.subtitle), str(output), soft_subtitle=True,
                      progress_callback=lambda value, _: completed_sizes.append(output.stat().st_size) if value == 100 else None)
        self.assertEqual(completed_sizes, [output.stat().st_size])
        self.assertGreater(completed_sizes[0], 100)
        self.assertFalse(list(self.root.glob(".videocaptioner-*")))

    def test_style_preview_with_unicode_and_quotes_really_contains_subtitles(self):
        from app.core.utils.subtitle_preview import generate_preview
        background = self.root / "预览背景's.png"
        output = self.root / "新的预览's.png"
        self.run_ffmpeg("-i", self.video, "-frames:v", "1", background)
        style = "[V4+ Styles]\n" + self.ass.read_text(encoding="utf-8").split("[V4+ Styles]\n")[1].split("[Events]")[0]
        with patch("app.core.utils.subtitle_preview.PREVIEW_IMAGE_FILENAME", output):
            preview = generate_preview(style, ("VISIBLE PREVIEW", None), str(background), 320, 180)
        pixels = self.run_ffmpeg("-v", "error", "-i", preview, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1").stdout
        self.assertGreater(sum(value > 80 for value in pixels), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
