import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import isolated_app_data
import qt_test_support
from scripts.ocr_export import consolidate, export
from app.core.bk_asr.asr_data import ASRData


def cue(start, end, text, score=0.96):
    return dict(start=start, end=end, text=text, confidence=score)


class OptionalOcrTests(unittest.TestCase):
    def test_manga_fade_and_punctuation(self):
        from scripts.ocr_worker import _filter_manga_transitions
        rows = [cue(0, 800, "何…？"), cue(800, 1000, "何・・・？"), cue(1000, 2000, "何…？"),
                cue(2000, 2200, "…", .7), cue(2400, 2600, "あ", .7), cue(2600, 3200, "…", .7)]
        self.assertEqual(list(_filter_manga_transitions(rows)), [cue(0, 2000, "何…？"), *rows[-2:]])

    def test_short_different_word_is_preserved(self):
        from scripts.ocr_worker import _filter_manga_transitions
        rows = [cue(0, 800, "何？"), cue(800, 1000, "何！"), cue(1000, 2000, "何？")]
        self.assertEqual(list(_filter_manga_transitions(rows)), rows)

    def test_batch_rows_keep_original_grouping(self):
        from scripts.ocr_worker import _batch_cues
        clips = [(0, 1000, [["a", "b"], ["c", "d"]]), (1200, 1500, [["e", "f"]])]
        def read(rows):
            self.assertEqual(rows, list("abcdef"))
            return [("上", .98), ("下", .94), ("误", .7), ("判", .6), ("有字", .93), ("", 0)]
        self.assertEqual(list(_batch_cues(clips, read)), [
            cue(0, 1000, "上\n下", .94), cue(1200, 1500, "有字", .93)])

    def test_manga_device_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            out, _, _ = export([cue(0, 800, "世界")], Path(folder) / "a.srt", gpu="Test GPU")
            info = json.loads(Path(str(out) + ".ocr.json").read_text(encoding="utf8"))
            self.assertEqual((info["model"], info["device"]), ("MangaOCR", "CUDA FP16"))
            self.assertEqual((info["gpu"], info["decoder"]), ("Test GPU", "NVDEC"))

    def test_gpu_default_and_reject_legacy_cpu(self):
        from scripts import ocr_worker
        from unittest.mock import Mock
        with patch.object(ocr_worker, "_scan", return_value=iter([])) as scan:
            self.assertEqual(list(ocr_worker.scan("video", "model")), [])
            scan.assert_called_once_with("video", "model", "manga")
        with patch.object(ocr_worker.sys, "path", list(ocr_worker.sys.path)):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                list(ocr_worker.scan("video", "model", "pp"))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            export([], "unused", backend="pp")
        with self.assertRaisesRegex(RuntimeError, "NVDEC"):
            ocr_worker._gpu_crop(Mock(), None)

    def test_decoder_precedes_model_and_errors_propagate(self):
        from scripts import ocr_worker as worker
        events = []
        def clips(video):
            events.append("decode")
            yield (0, 1000, [["a"]], [])
        def unavailable(model):
            events.append("model")
            raise RuntimeError("CUDA unavailable")
        with patch.object(worker.sys, "path", list(worker.sys.path)), \
                patch.object(worker, "_clips", clips), \
                patch.object(worker, "_manga_reader", unavailable):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                list(worker.scan("video", "model"))
        self.assertEqual(events, ["decode", "model"])

    def test_complete_second_line_beats_partial_reading(self):
        from scripts.ocr_worker import _batch_cues
        clips = [(0, 1000, [["a", "b"], ["c", "d"]])]
        rows = list(_batch_cues(clips, lambda _: [("上", .99), ("", 0), ("上", .97), ("下", .93)]))
        self.assertEqual(rows, [cue(0, 1000, "上\n下", .93)])

    def test_complementary_lines_only_merge_in_same_clip(self):
        from scripts.ocr_worker import _batch_cues
        clips = [(0, 1000, [["a", "b"], ["c", "d"]]),
                 (1000, 2100, [["e", "f"]]), (2100, 2900, [["g", "h"]])]
        pairs = [("上", .99), ("", 0), ("", 0), ("下", .98),
                 ("次", .96), ("", 0), ("", 0), ("終", .91)]
        self.assertEqual(list(_batch_cues(clips, lambda _: pairs)), [
            cue(0, 1000, "上\n下", .98), cue(1000, 2100, "次"), cue(2100, 2900, "終", .91)])

    def test_external_model_override_and_portable_default(self):
        import os
        from scripts import ocr_app
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VIDEOCAPTIONER_MANGA_OCR_MODEL=""):
            base = Path(folder)
            with patch.object(ocr_app, "ROOT", base), patch.object(ocr_app, "MODEL_PATH", base / "models"):
                portable = base / "models" / "manga_ocr"
                self.assertEqual(ocr_app.default_model(), portable)
                (base / ".ocr-model.local").write_text(str(base / "external"), encoding="utf8")
                self.assertEqual(ocr_app.default_model(), base / "external")
                portable.mkdir(parents=True)
                self.assertEqual(ocr_app.default_model(), portable)
                os.environ["VIDEOCAPTIONER_MANGA_OCR_MODEL"] = str(base / "override")
                self.assertEqual(ocr_app.default_model(), base / "override")

    def test_no_silent_loss(self):
        rows = [cue(0, 500, "東京"), cue(500, 700, "東北"), cue(900, 1300, "東北")]
        self.assertEqual(consolidate(rows), rows)
        with self.assertRaises(ValueError):
            consolidate([])
        with self.assertRaises(ValueError):
            consolidate([cue(0, 200, "a"), cue(100, 300, "b")])

    def test_adjacent_variants(self):
        a = cue(0, 1000, "（何？）")
        rows = [a, cue(1000, 1200, "(何？)"), cue(1200, 1400, "（何？）\n5", .7),
                cue(1400, 3000, "（何？）")]
        self.assertEqual(consolidate(rows), [dict(a, end=3000)])
        self.assertEqual(a["end"], 1000)

    def test_flash_broken_bracket_and_low_score_fade(self):
        stable = cue(1000, 3400, "これはテストです")
        final = cue(3600, 7400, "そして、アメトリンは粒子を散らしていく。", .999)
        rows = [cue(0, 200, stable["text"]), stable,
                cue(3400, 3600, "そして、アメドリ落は粒子を散らしている。", .82),
                final, cue(7400, 8400, "(")]
        self.assertEqual(consolidate(rows), [stable, dict(final, start=3400)])
        different = cue(3400, 3600, "そして、アメトリンは粒子を散らしていた。", .99)
        self.assertEqual(consolidate([different, final]), [different, final])

    def test_multiline_and_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.ocr.srt"
            path.write_text("protected")
            text = "日文の一行目\n二行目"
            output, count, risk = export([cue(0, 500, text, .8)], path)
            self.assertEqual((count, risk), (1, 1))
            self.assertEqual(path.read_text(), "protected")
            data = ASRData.from_subtitle_file(str(output))
            self.assertEqual(data.segments[0].text, text)
            self.assertFalse(data.segments[0].translated_text)

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(ASRData, "to_srt", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    export([cue(0, 200, "字幕")], Path(folder) / "sample.srt")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_invalid_results_do_not_publish_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.ocr.srt"
            for row in (cue(-10, 50, "字"), cue(0, 100, "字", "bad"), cue(0, 100, "字", float("nan")),
                        cue(0, 100, "字", 1.2), cue(0, 100, None), {"start": 0}):
                with self.subTest(row=row), self.assertRaises(ValueError):
                    export([row], path)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_orphan_evidence_is_preserved_when_srt_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "a.ocr.srt"
            evidence = target.with_suffix(".srt.ocr.json")
            evidence.write_text("keep")
            output, _, _ = export([cue(0, 1000, "日文")], target)
            self.assertEqual(evidence.read_text(), "keep")
            self.assertFalse(target.exists())
            self.assertEqual(output.name, "a.ocr (2).srt")
            self.assertTrue(output.with_suffix(".srt.ocr.json").exists())

    def make_page(self):
        from app.view.home_interface import HomeInterface
        home = HomeInterface()
        self.addCleanup(home.close)
        return home, home.transcription_interface

    def test_inline_engine_is_local_and_uses_current_video(self):
        from types import SimpleNamespace
        from app.common.config import cfg
        from PyQt5.QtWidgets import QFileDialog, QProgressDialog
        home, page = self.make_page()
        old = cfg.transcribe_model.value
        card = page.video_info_card
        self.assertFalse(hasattr(page, "ocr_button"))
        self.assertTrue(page.ocr_card.isHidden())
        page.ocr_action.trigger()
        self.assertFalse(page.ocr_card.isHidden())
        self.assertTrue(page.transcription_setting_card.isHidden())
        self.assertEqual(cfg.transcribe_model.value, old)
        card.video_info = SimpleNamespace(file_path="sample.mp4", duration_seconds=60, width=1280, height=720)
        with patch("scripts.ocr_app.OcrJob.start"), patch.object(QFileDialog, "getOpenFileName") as picker:
            card.on_start_button_clicked()
            job = card.ocr_job
            self.assertEqual(job.task.file_path, "sample.mp4")
            self.assertTrue(page.is_processing)
            self.assertFalse(page.model_button.isEnabled())
            self.assertFalse(page.findChildren(QProgressDialog))
            picker.assert_not_called()
            job.progress.emit(35, "硬字幕 OCR")
            self.assertEqual(card.progress_label.text(), "35%")
            card.cancel_transcription()
            self.assertTrue(job.aborted)
            self.assertFalse(page.is_processing)
            self.assertTrue(page.model_button.isEnabled())
            self.assertFalse(job.task.output_path)

    def test_home_ocr_bypasses_language_dialog_and_is_consumed(self):
        from app.core.entities import TranscribeTask
        home, page = self.make_page()
        creation = home.task_creation_interface
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "sample.mp4"
            video.touch()
            creation.search_input.setText(str(video))
            creation.set_ocr_selected(True)
            with patch.object(creation, "show_language_settings") as language, \
                    patch.object(page, "update_info"), patch.object(page, "process") as process:
                creation.process()
                process.assert_called_once()
                language.assert_not_called()
                self.assertTrue(page.use_ocr)
                self.assertFalse(creation.ocr_selected)
                page.set_task(TranscribeTask(file_path="next.mp4"))
                self.assertFalse(page.use_ocr)

    def test_ocr_output_never_becomes_asr_destination(self):
        from types import SimpleNamespace
        from app.core.entities import TranscribeTask
        home, page = self.make_page()
        card = page.video_info_card
        card.video_info = SimpleNamespace(file_path="sample.mp4")
        card.task = TranscribeTask(file_path="sample.mp4", output_path="protected.ocr.srt",
                                   use_ocr=True, need_next_task=True)
        with patch("app.view.transcription_interface.TranscriptThread"), \
                patch("app.core.task_factory.TaskFactory.create_transcribe_task",
                      return_value=TranscribeTask(file_path="sample.mp4", output_path="new.raw.srt")) as factory:
            card.start_transcription()
            factory.assert_called_once_with("sample.mp4")
            self.assertEqual(card.task.output_path, "new.raw.srt")
            card.on_transcript_cancelled()

    def test_download_locks_engine_until_cancelled(self):
        home, page = self.make_page()
        creation = home.task_creation_interface
        creation.set_ocr_selected(True)
        with patch("app.view.task_creation_interface.VideoDownloadThread.start"), \
                patch("app.view.task_creation_interface.InfoBar.warning"), \
                patch("app.view.task_creation_interface.InfoBar.info"):
            creation._process_url("https://example.com/ocr")
            self.assertFalse(creation.asr_preset_button.isEnabled())
            creation.video_download_thread.cancelled.emit()
            self.assertTrue(creation.asr_preset_button.isEnabled())

    def test_missing_media_during_probe_does_not_enable_stale_retry(self):
        from app.core.entities import TranscribeTask
        from types import SimpleNamespace
        home, page = self.make_page()
        card = page.video_info_card
        with patch.object(page, "update_info"), patch("scripts.ocr_app.OcrJob.start") as start:
            page.set_task(TranscribeTask(file_path="next.mp4", use_ocr=True, need_next_task=True))
            page.video_info_thread = object()
            page.process()
            card.video_info = SimpleNamespace(file_path="next.mp4")
            page._on_video_info_error("媒体已移除")
            self.assertIsNone(card.video_info)
            self.assertFalse(card.start_button.isEnabled())
            self.assertFalse(page.is_processing)
            start.assert_not_called()

    def test_invalid_model_returns_to_idle_without_dialog(self):
        from types import SimpleNamespace
        home, page = self.make_page()
        page.ocr_action.trigger()
        page.ocr_path.setText("missing-ocr-model")
        card = page.video_info_card
        card.video_info = SimpleNamespace(file_path="test.mp4", duration_seconds=60, width=1280, height=720)
        card.on_start_button_clicked()
        self.assertFalse(page.is_processing)
        self.assertIsNone(card.ocr_job)
        self.assertIn("模型目录", card.progress_status.toolTip())


if __name__ == "__main__":
    unittest.main()
