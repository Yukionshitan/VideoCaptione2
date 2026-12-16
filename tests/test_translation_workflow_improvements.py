import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from PyQt5.QtCore import QEvent
from qfluentwidgets import PrimaryPushButton
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, trim_subtitle_ending
from app.core.entities import (
    SubtitleConfig,
    SubtitleTask,
    TranslatorServiceEnum,
)
from app.core.storage.database import DatabaseManager
from app.core.subtitle_media import find_media
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.task_factory import TaskFactory, clean_subtitle_stem
from app.thread.subtitle_thread import SubtitleThread
from app.view.home_interface import HomeInterface
from app.view.setting_interface import SettingInterface
from app.view.subtitle_interface import RetranslateRowsThread, SubtitleInterface
from app.view.task_creation_interface import TaskCreationInterface


def _snapshot_cfg():
    items = [getattr(type(cfg), name) for name in dir(type(cfg))]
    return [(item, item.value) for item in items if hasattr(item, "serialize")]


def _restore_cfg(snapshot):
    for item, value in snapshot:
        item.value = value


def _flush_qt():
    qt_application.sendPostedEvents(None, QEvent.DeferredDelete)
    qt_application.processEvents()


def _cleanup_widget(widget):
    if not sip.isdeleted(widget):
        widget.close()
        _flush_qt()
    if not sip.isdeleted(widget):
        sip.delete(widget)
        _flush_qt()


def _write_sample_srt(path: Path):
    data = ASRData([
        ASRDataSeg("こんにちは。", 0, 1500),
        ASRDataSeg("元気ですか？", 1600, 3200),
    ])
    data.save(str(path))
    return data


class SubtitleOutputRulesTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(_flush_qt)
        self._cfg_snapshot = _snapshot_cfg()
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()

    def tearDown(self):
        self._save_patch.stop()
        _restore_cfg(self._cfg_snapshot)

    def test_transcribe_task_uses_clean_raw_name_without_emoji_or_model_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "work"
            video = Path(tmp) / "SPSF-93.mp4"
            video.write_bytes(b"video")
            cfg.work_dir.value = str(work_dir)

            task = TaskFactory.create_transcribe_task(str(video), need_next_task=True)
            out = Path(task.output_path)
            self.assertEqual(out.name, "SPSF-93.raw.srt")
            self.assertEqual(out.parent, TaskFactory.work_project_dir(str(video)) / "subtitle")
            self.assertTrue(out.parent.parent.name.startswith("SPSF-93-"))
            self.assertNotIn("✨", task.output_path)
            self.assertNotIn("【原始字幕】", task.output_path)

    def test_subtitle_task_output_paths_for_hard_soft_standalone_and_batch_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "videos" / "episode01.mp4"
            raw_srt = Path(tmp) / "work" / "episode01" / "subtitle" / "episode01.raw.srt"
            standalone = Path(tmp) / "standalone" / "movie.srt"
            video.parent.mkdir(parents=True, exist_ok=True)
            raw_srt.parent.mkdir(parents=True, exist_ok=True)
            standalone.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"v")
            _write_sample_srt(raw_srt)
            _write_sample_srt(standalone)

            # Hard-subtitle full workflow -> clean .ass inside subtitle dir
            cfg.soft_subtitle.value = False
            hard_task = TaskFactory.create_subtitle_task(
                str(raw_srt), video_path=str(video), need_next_task=True
            )
            self.assertEqual(Path(hard_task.output_path), raw_srt.parent / "episode01.ass")

            # Soft-subtitle full workflow with review enabled -> staged .srt inside work dir until confirmed
            cfg.soft_subtitle.value = True
            cfg.review_before_synthesis.value = True
            staged_soft_task = TaskFactory.create_subtitle_task(
                str(raw_srt), video_path=str(video), need_next_task=True
            )
            self.assertEqual(Path(staged_soft_task.output_path), raw_srt.parent / "episode01.srt")
            self.assertTrue(staged_soft_task.stage_for_review)

            # Soft-subtitle full workflow without review -> clean .srt beside video (no .ass)
            cfg.review_before_synthesis.value = False
            soft_task = TaskFactory.create_subtitle_task(
                str(raw_srt), video_path=str(video), need_next_task=True
            )
            self.assertEqual(Path(soft_task.output_path), video.parent / "episode01.srt")
            self.assertFalse(soft_task.stage_for_review)

            # Explicit soft_subtitle=True + stage_for_review=False (BatchTaskType.TRANS_SUB) overrides cfg
            cfg.soft_subtitle.value = False
            cfg.review_before_synthesis.value = True
            batch_task = TaskFactory.create_subtitle_task(
                str(raw_srt), video_path=str(video), need_next_task=True, soft_subtitle=True, stage_for_review=False
            )
            self.assertEqual(Path(batch_task.output_path), video.parent / "episode01.srt")

            # Standalone subtitle never overwrites source .srt
            standalone_task = TaskFactory.create_subtitle_task(str(standalone))
            self.assertEqual(Path(standalone_task.output_path), standalone.parent / "movie-字幕.srt")

            # Standalone .raw.srt outputs clean .srt without extra suffix
            raw_standalone = TaskFactory.create_subtitle_task(str(raw_srt))
            self.assertEqual(Path(raw_standalone.output_path), raw_srt.parent / "episode01.srt")

    def test_subtitle_thread_writes_single_primary_file_and_cleans_split_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video" / "clip.mp4"
            sub_dir = Path(tmp) / "work" / "clip" / "subtitle"
            raw_srt = sub_dir / "clip.raw.srt"
            ass_out = sub_dir / "clip.ass"
            video.parent.mkdir(parents=True, exist_ok=True)
            sub_dir.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"mp4")
            ASRData([
                ASRDataSeg("hello", 0, 500),
                ASRDataSeg("world", 500, 1000),
            ]).save(str(raw_srt))

            config = SubtitleConfig(
                base_url="https://api.example.com/v1",
                api_key="sk-test",
                llm_model="gpt-4o-mini",
                translator_service=TranslatorServiceEnum.OPENAI,
                need_split=True,
                need_optimize=False,
                need_translate=True,
                subtitle_layout="译文在上",
                export_all_layouts=False,
                use_cache=True,
            )
            task = SubtitleTask(
                queued_at=None,
                subtitle_path=str(raw_srt),
                video_path=str(video),
                output_path=str(ass_out),
                subtitle_config=config,
                need_next_task=True,
            )

            class FakeSplitter:
                def __init__(self, *args, **kwargs):
                    self.stopped = False

                def split_subtitle(self, data):
                    return ASRData([ASRDataSeg("hello world", 0, 1000)])

                def stop(self):
                    self.stopped = True

            class FakeTranslator:
                def __init__(self, *args, **kwargs):
                    self.stopped = False
                    self.skipped_rows = []

                def translate_subtitle(self, data):
                    return ASRData([ASRDataSeg("hello world", 0, 1000, "你好世界")])

                def stop(self):
                    self.stopped = True

            finished_events = []
            with patch("app.thread.subtitle_thread.SubtitleSplitter", FakeSplitter), \
                    patch("app.thread.subtitle_thread.TranslatorFactory.create_translator", return_value=FakeTranslator()), \
                    patch("app.thread.subtitle_thread.remember_media"):
                thread = SubtitleThread(task)
                thread.finished.connect(lambda v, o: finished_events.append((v, o)))
                thread.run()

            self.assertEqual(finished_events, [(str(video), str(ass_out))])
            self.assertTrue(ass_out.is_file())
            # No 4 extra layout SRTs, no leftover clip.split.srt, no .layout.json
            self.assertEqual(sorted(p.name for p in sub_dir.iterdir()), ["clip.ass", "clip.raw.srt"])
            # No unrequested sidecar SRT next to video in hard-subtitle mode
            self.assertEqual(sorted(p.name for p in video.parent.iterdir()), ["clip.mp4"])

    def test_subtitle_thread_exports_four_layouts_only_when_opted_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            raw_srt = sub_dir / "demo.raw.srt"
            ass_out = sub_dir / "demo.ass"
            sub_dir.mkdir(parents=True, exist_ok=True)
            _write_sample_srt(raw_srt)

            config = SubtitleConfig(
                base_url="https://api.example.com/v1",
                api_key="sk-test",
                llm_model="gpt-4o-mini",
                translator_service=TranslatorServiceEnum.OPENAI,
                need_split=False,
                need_optimize=False,
                need_translate=True,
                subtitle_layout="译文在上",
                export_all_layouts=True,
                use_cache=True,
            )
            task = SubtitleTask(
                queued_at=None,
                subtitle_path=str(raw_srt),
                video_path=None,
                output_path=str(ass_out),
                subtitle_config=config,
                need_next_task=False,
            )

            class FakeTranslator:
                skipped_rows = []

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = f"译:{seg.text}"
                    return data

                def stop(self):
                    pass

            with patch("app.thread.subtitle_thread.TranslatorFactory.create_translator", return_value=FakeTranslator()), \
                    patch("app.thread.subtitle_thread.remember_media"):
                SubtitleThread(task).run()

            files = sorted(p.name for p in sub_dir.iterdir())
            self.assertEqual(
                files,
                [
                    "demo-仅原文.srt",
                    "demo-仅译文.srt",
                    "demo-原文在上.srt",
                    "demo-原文在上.srt.layout.json",
                    "demo-译文在上.srt",
                    "demo-译文在上.srt.layout.json",
                    "demo.ass",
                    "demo.raw.srt",
                ],
            )

    def test_bilingual_srt_layout_metadata_portable_with_cache_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            out_dir = Path(tmp) / "user_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            srt_path = out_dir / "sample.srt"
            with patch("app.config.CACHE_PATH", cache_dir):
                data = ASRData([ASRDataSeg("Hello", 0, 1000, "你好")])
                data.save(str(srt_path), layout="译文在上")

                self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["sample.srt", "sample.srt.layout.json"])
                srt_path.with_suffix(".srt.layout.json").unlink()
                reloaded = ASRData.from_subtitle_file(str(srt_path))
                self.assertEqual(len(reloaded.segments), 1)
                self.assertEqual(reloaded.segments[0].text, "Hello")
                self.assertEqual(reloaded.segments[0].translated_text, "你好")

    def test_trim_subtitle_ending_preserves_question_exclamation_and_ellipsis(self):
        self.assertEqual(trim_subtitle_ending("你好。"), "你好")
        self.assertEqual(trim_subtitle_ending("好的，"), "好的")
        self.assertEqual(trim_subtitle_ending("你有全套吗？"), "你有全套吗？")
        self.assertEqual(trim_subtitle_ending("太棒了！"), "太棒了！")
        self.assertEqual(trim_subtitle_ending("What?!"), "What?!")
        self.assertEqual(trim_subtitle_ending("等一下…"), "等一下…")

    def test_find_media_strips_new_raw_split_and_subtitle_suffixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "drama_01.mp4"
            video.write_bytes(b"video")
            for sub_name in (
                "drama_01.raw.srt",
                "drama_01.split.srt",
                "drama_01-字幕.srt",
                "drama_01-译文在上.srt",
            ):
                sub = folder / sub_name
                sub.write_text("", encoding="utf-8")
                self.assertEqual(Path(find_media(str(sub), lambda: [])), video)
            self.assertEqual(clean_subtitle_stem(str(folder / "【原始字幕】drama_01.raw.srt")), "drama_01")


class ReviewCheckpointWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = qt_application

    def setUp(self):
        self.addCleanup(_flush_qt)
        self._cfg_snapshot = _snapshot_cfg()
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self._info_patches = [
            patch("app.view.subtitle_interface.InfoBar.success"),
            patch("app.view.subtitle_interface.InfoBar.warning"),
            patch("app.view.subtitle_interface.InfoBar.error"),
            patch("app.application.project_service.remember_media"),
            patch.object(SubtitleInterface, "_prepare_audition"),
        ]
        for p in self._info_patches:
            p.start()

    def tearDown(self):
        qt_application.processEvents()
        for p in reversed(self._info_patches):
            p.stop()
        self._save_patch.stop()
        _restore_cfg(self._cfg_snapshot)

    def _make_task_and_view(self, tmp_dir: Path, *, soft_subtitle=False, need_video=True):
        cfg.soft_subtitle.value = soft_subtitle
        cfg.need_video.value = need_video
        cfg.subtitle_layout.value = "原文在上"
        video = tmp_dir / "movie.mp4"
        sub_dir = tmp_dir / "work" / "movie" / "subtitle"
        raw_srt = sub_dir / "movie.raw.srt"
        out_path = (tmp_dir / "movie.srt") if soft_subtitle else (sub_dir / "movie.ass")
        sub_dir.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"video")
        _write_sample_srt(raw_srt)

        task = SubtitleTask(
            queued_at=None,
            subtitle_path=str(raw_srt),
            video_path=str(video),
            output_path=str(out_path),
            subtitle_config=SubtitleConfig(
                need_translate=True,
                subtitle_layout="原文在上",
                export_all_layouts=False,
            ),
            need_next_task=True,
        )
        view = SubtitleInterface()
        self.addCleanup(_cleanup_widget, view)
        view.set_task(task)
        return view, task, video, out_path

    def test_review_checkpoint_pauses_after_translation_and_saves_latest_edits_before_synthesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg.review_before_synthesis.value = True
            view, task, video, ass_path = self._make_task_and_view(Path(tmp))

            # Simulate translated output with 1 corrected suggestion and 1 review note
            view.model.update_all({
                "1": {
                    "start_time": 0,
                    "end_time": 1500,
                    "original_subtitle": "黒田です",
                    "translated_subtitle": "我是黑田",
                    "corrected_text": "黒田さん",
                    "translation_note": "",
                },
                "2": {
                    "start_time": 1600,
                    "end_time": 3200,
                    "original_subtitle": "元気ですか？",
                    "translated_subtitle": "你好吗",
                    "corrected_text": "",
                    "translation_note": "请核对语气",
                },
            })

            emitted = []
            view.finished.connect(lambda v, o: emitted.append((v, o)))

            view.on_subtitle_optimization_finished(str(video), str(ass_path))

            # Must pause for human confirmation before emitting finished
            self.assertEqual(emitted, [])
            self.assertFalse(view.confirm_banner.isHidden())
            self.assertFalse(view.confirm_adopt_btn.isHidden())
            self.assertIn("1 行有校正原文", view.confirm_summary_label.text())
            self.assertIn("1 行需复核译文", view.confirm_summary_label.text())
            self.assertEqual(view.confirm_synthesis_btn.text(), "确认并合成视频")

            # Human adopts corrected text, edits row 2 translation, and switches layout
            view.confirm_adopt_btn.click()
            view.model.setData(view.model.index(1, 3), "你还好吗？")
            view.on_subtitle_layout_changed("译文在上")

            self.assertTrue(view._dirty)
            self.assertTrue(view.confirm_adopt_btn.isHidden())
            self.assertIn("*", view.confirm_save_btn.text())
            self.assertIn("译文在上", view.confirm_summary_label.text())

            # Click confirm -> saves latest edited ASS and emits finished
            view.confirm_and_proceed_to_synthesis()

            self.assertEqual(emitted, [(str(video), str(ass_path))])
            self.assertTrue(view.confirm_banner.isHidden())
            self.assertFalse(view._dirty)
            self.assertTrue(ass_path.is_file())

            content = ass_path.read_text(encoding="utf-8")
            self.assertIn("黒田さん", content)
            self.assertIn("你还好吗？", content)
            # 译文在上 places Secondary (original) after Default (translated)
            reloaded = ASRData.from_subtitle_file(str(ass_path))
            self.assertEqual(reloaded.segments[0].text, "黒田さん")
            self.assertEqual(reloaded.segments[1].translated_text, "你还好吗？")

    def test_review_checkpoint_disabled_proceeds_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg.review_before_synthesis.value = False
            view, _task, video, ass_path = self._make_task_and_view(Path(tmp))
            emitted = []
            view.finished.connect(lambda v, o: emitted.append((v, o)))

            view.on_subtitle_optimization_finished(str(video), str(ass_path))

            self.assertEqual(emitted, [(str(video), str(ass_path))])
            self.assertTrue(view.confirm_banner.isHidden())

    def test_soft_subtitle_toggle_updates_confirm_banner_and_save_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg.review_before_synthesis.value = True
            view, _task, video, ass_path = self._make_task_and_view(
                Path(tmp), soft_subtitle=False, need_video=True
            )
            view.on_subtitle_optimization_finished(str(video), str(ass_path))
            self.assertEqual(view.confirm_synthesis_btn.text(), "确认并合成视频")

            cfg.set(cfg.soft_subtitle, True)
            self.assertEqual(view.confirm_synthesis_btn.text(), "确认字幕并完成")

            # Intermediate save during review stages .srt in work dir without touching video folder yet
            staged = view.save_current_subtitle(notify=False)
            self.assertEqual(Path(staged), ass_path.with_suffix(".srt"))
            self.assertTrue(Path(staged).is_file())
            expected_srt = video.parent / "movie.srt"
            self.assertFalse(expected_srt.exists())

            # Publishing on review confirmation writes formal .srt beside video
            published = view.save_current_subtitle(notify=False, freeze_all=True, publish=True)
            self.assertEqual(Path(published), expected_srt)
            self.assertTrue(expected_srt.is_file())

    def test_single_primary_button_invariant_preserved_with_confirm_banner(self):
        view = SubtitleInterface()
        self.addCleanup(_cleanup_widget, view)
        primaries = view.findChildren(PrimaryPushButton)
        self.assertEqual(primaries, [view.start_button])

    def test_home_switch_to_video_synthesis_respects_need_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "sample.mp4"
            ass = Path(tmp) / "sample.ass"
            video.write_bytes(b"v")
            ASRData([ASRDataSeg("hi", 0, 1000, "你好")]).to_ass(None, "译文在上", str(ass))

            home = HomeInterface()
            self.addCleanup(_cleanup_widget, home)

            with patch.object(home.video_synthesis_interface, "process") as mock_process:
                cfg.need_video.value = False
                home.switch_to_video_synthesis(str(video), str(ass))
                mock_process.assert_not_called()
                self.assertEqual(home.stackedWidget.currentWidget(), home.video_synthesis_interface)
                self.assertEqual(home.video_synthesis_interface.subtitle_input.text(), str(ass))

                cfg.need_video.value = True
                home.switch_to_video_synthesis(str(video), str(ass))
                mock_process.assert_called_once()

    def test_on_demand_export_all_layouts_writes_four_srt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            export_dir = base / "exported"
            export_dir.mkdir()
            view, _task, _video, _ass = self._make_task_and_view(base)
            view.model.update_all({
                "1": {
                    "start_time": 0,
                    "end_time": 1000,
                    "original_subtitle": "Hello",
                    "translated_subtitle": "你好",
                }
            })

            with patch("app.view.subtitle_interface.QFileDialog.getExistingDirectory", return_value=str(export_dir)):
                view.on_export_all_layouts_clicked()

            self.assertEqual(
                sorted(p.name for p in export_dir.iterdir()),
                [
                    "movie-仅原文.srt",
                    "movie-仅译文.srt",
                    "movie-原文在上.srt",
                    "movie-原文在上.srt.layout.json",
                    "movie-译文在上.srt",
                    "movie-译文在上.srt.layout.json",
                ],
            )


class TranslationHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = qt_application

    def setUp(self):
        self.addCleanup(_flush_qt)
        self._cfg_snapshot = _snapshot_cfg()
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()

    def tearDown(self):
        self._save_patch.stop()
        _restore_cfg(self._cfg_snapshot)

    def test_setup_api_config_validates_locally_without_calling_test_openai(self):
        task = SubtitleTask(
            queued_at=None,
            subtitle_path="demo.srt",
            video_path=None,
            output_path="out.srt",
            subtitle_config=SubtitleConfig(
                base_url="https://api.example.com/v1",
                api_key="sk-secret",
                llm_model="gpt-4o-mini",
            ),
        )
        thread = SubtitleThread(task)
        with patch("app.thread.subtitle_thread.test_openai", side_effect=AssertionError("should not probe network")):
            validated = thread._setup_api_config()
            self.assertEqual(validated.base_url, "https://api.example.com/v1")

        # Invalid URL / empty key fail fast locally
        task.subtitle_config.base_url = "not-a-url"
        with self.assertRaisesRegex(Exception, "Base URL"):
            thread._setup_api_config()
        task.subtitle_config.base_url = "https://api.example.com/v1"
        task.subtitle_config.api_key = ""
        with self.assertRaisesRegex(Exception, "API Key"):
            thread._setup_api_config()

    def test_openai_translator_fails_fast_on_401_without_single_fallback(self):
        class FakeAuthError(Exception):
            status_code = 401

        translator = OpenAITranslator(
            thread_num=1,
            batch_num=2,
            target_language="简体中文",
            model="gpt-4o-mini",
            use_cache=False,
            base_url="https://api.example.com/v1",
            api_key="sk-bad",
        )
        self.addCleanup(translator.stop)
        chunk = {"1": "Hello"}

        with patch.object(translator, "_call_api", side_effect=FakeAuthError("Unauthorized")), \
                patch.object(translator, "_translate_single", side_effect=AssertionError("must not fallback on 401")):
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                translator._translate_chunk(chunk)

    def test_openai_translator_retries_transient_429_before_fallback(self):
        class FakeRateLimitError(Exception):
            status_code = 429

        translator = OpenAITranslator(
            thread_num=1,
            batch_num=2,
            target_language="简体中文",
            model="gpt-4o-mini",
            use_cache=False,
            base_url="https://api.example.com/v1",
            api_key="sk-test",
        )
        self.addCleanup(translator.stop)
        chunk = {"1": "Hello"}

        response = MagicMock()
        response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"1": {"corrected_text": "Hello", "translation": "你好"}}'
                )
            )
        ]
        clock = [100.0]

        def wait(seconds):
            clock[0] += seconds
            return False

        with patch.object(translator, "_call_api", side_effect=[FakeRateLimitError("429"), response]) as call_api, \
                patch("app.core.subtitle_processor.rate_limit.time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(translator._stop_event, "wait", side_effect=wait) as wait_mock, \
                patch.object(translator, "_translate_single", side_effect=AssertionError("retry should avoid fallback")):
            result = translator._translate_chunk(chunk)

        self.assertEqual(call_api.call_count, 2)
        wait_mock.assert_called_once()
        self.assertEqual(result["1"].translation, "你好")

    def test_use_cache_false_bypasses_translation_cache_and_retranslate_disables_cache(self):
        translator = OpenAITranslator(
            thread_num=1,
            batch_num=2,
            target_language="简体中文",
            model="gpt-4o-mini",
            use_cache=False,
            base_url="https://api.example.com/v1",
            api_key="sk-test",
        )
        self.addCleanup(translator.stop)
        data = ASRData([ASRDataSeg("Hello", 0, 1000)])

        response = MagicMock()
        response.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"items": [{"id": "seg_0001", "corrected_text": null, "translation": "新译文"}]}'
                ),
                finish_reason="stop",
            )
        ]
        with patch.object(translator.cache_manager, "get_llm_result", return_value='{"items": [{"id": "seg_0001", "corrected_text": null, "translation": "旧缓存"}]}') as get_cache, \
                patch.object(translator, "_call_api", return_value=response):
            result = translator.translate_subtitle(data)

        get_cache.assert_not_called()
        self.assertEqual(result.segments[0].translated_text, "新译文")

        # RetranslateRowsThread always passes use_cache=False for both LLM and non-LLM translators
        captured_openai = {}

        class FakeOpenAI:
            def __init__(self, **kwargs):
                captured_openai.update(kwargs)
                from concurrent.futures import ThreadPoolExecutor
                self.executor = ThreadPoolExecutor(max_workers=1)

            def _translate_single(self, text, before, after):
                return "补翻结果"

            def log_metrics(self, started):
                pass

            def stop(self):
                self.executor.shutdown(wait=True)

        sub_cfg = SubtitleConfig(
            base_url="https://api.example.com/v1",
            api_key="sk-test",
            llm_model="gpt-4o-mini",
            translator_service=TranslatorServiceEnum.OPENAI,
            use_cache=True,
        )
        worker = RetranslateRowsThread(
            [0],
            {"1": {"start_time": 0, "end_time": 1000, "original_subtitle": "Hello", "translated_subtitle": ""}},
            sub_cfg,
        )
        with patch("app.thread.retranslate_rows_thread.OpenAITranslator", FakeOpenAI):
            worker.run()
        self.assertIs(captured_openai.get("use_cache"), False)

        captured_bing = {}

        class FakeBing:
            def translate_subtitle(self, d):
                for seg in d.segments:
                    seg.translated_text = "必应补翻"
                return d

            def stop(self):
                pass

        def fake_create(**kwargs):
            captured_bing.update(kwargs)
            return FakeBing()

        bing_cfg = SubtitleConfig(
            translator_service=TranslatorServiceEnum.GOOGLE,
            use_cache=True,
        )
        worker_bing = RetranslateRowsThread(
            [0],
            {"1": {"start_time": 0, "end_time": 1000, "original_subtitle": "Hello", "translated_subtitle": ""}},
            bing_cfg,
        )
        with patch("app.thread.retranslate_rows_thread.TranslatorFactory.create_translator", side_effect=fake_create):
            worker_bing.run()
        self.assertIs(captured_bing.get("use_cache"), False)

    def test_sqlite_database_enables_wal_and_busy_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(tmp)
            try:
                with db._engine.connect() as conn:
                    mode = conn.exec_driver_sql("PRAGMA journal_mode").scalar()
                    timeout = conn.exec_driver_sql("PRAGMA busy_timeout").scalar()
                self.assertEqual(str(mode).lower(), "wal")
                self.assertEqual(int(timeout), 15000)
            finally:
                db.close()

    def test_settings_cards_for_review_export_and_cache_bind_config(self):
        page = SettingInterface()
        self.addCleanup(_cleanup_widget, page)
        self.assertTrue(hasattr(page, "reviewBeforeSynthesisCard"))
        self.assertTrue(hasattr(page, "exportAllLayoutsCard"))
        self.assertTrue(hasattr(page, "useTranslationCacheCard"))

        page.reviewBeforeSynthesisCard.setChecked(False)
        self.assertFalse(cfg.review_before_synthesis.value)
        page.exportAllLayoutsCard.setChecked(True)
        self.assertTrue(cfg.export_all_layouts.value)
        page.useTranslationCacheCard.setChecked(False)
        self.assertFalse(cfg.use_translation_cache.value)

    def test_home_translate_menu_exposes_clear_prompt_when_prompt_set(self):
        cfg.custom_prompt_text.value = "黒田 -> 黑田同学"
        page = TaskCreationInterface()
        self.addCleanup(_cleanup_widget, page)

        menu = page.translate_quick_button.menu()
        texts = [a.text() for a in menu.actions()]
        clear_actions = [a for a in menu.actions() if "清空已设文稿提示" in a.text()]
        self.assertEqual(len(clear_actions), 1, texts)

        clear_actions[0].trigger()
        self.assertEqual(cfg.custom_prompt_text.value, "")
        updated_menu = page.translate_quick_button.menu()
        self.assertFalse(any("清空已设文稿提示" in a.text() for a in updated_menu.actions()))


if __name__ == "__main__":
    unittest.main()
