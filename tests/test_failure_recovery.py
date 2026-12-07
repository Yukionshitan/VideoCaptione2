import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from PyQt5.QtCore import Qt
from qfluentwidgets import InfoBar, PrimaryPushButton, Theme, setTheme
from qfluentwidgets.common.config import QConfig

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.errors import SubtitleProcessError, SubtitleValidationError
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.translate import BaseTranslator, OpenAITranslator
from app.core.storage.cache_manager import CacheManager
from app.thread.subtitle_thread import SubtitleThread
from app.view.subtitle_interface import (
    ROLE_CELL_BADGE,
    ROLE_ROW_SEMANTIC,
    SubtitleInterface,
)


def _llm_reply(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class OptimizerFailureRecoveryTests(unittest.TestCase):
    def _make_optimizer(self, batch_num=3, **kwargs):
        with (
            patch.object(SubtitleOptimizer, "_init_client"),
            patch("app.core.subtitle_processor.optimize.CacheManager"),
        ):
            opt = SubtitleOptimizer(thread_num=1, batch_num=batch_num, **kwargs)
        opt.client = Mock()
        opt.cache_manager.get_llm_result.return_value = None
        self.addCleanup(opt.stop)
        return opt

    def test_missing_or_blank_laughter_line_reports_exact_row_and_raw_response(self):
        opt = self._make_optimizer()
        source = ASRData(
            [
                ASRDataSeg("みーちゃん、女の子は?", 1000, 2000),
                ASRDataSeg("笑笑笑笑笑笑笑笑", 2000, 3000),
                ASRDataSeg("よろしくお願いします。", 3000, 4000),
            ]
        )
        raw = json.dumps({"1": "みーちゃん、女の子は？", "2": "", "3": "よろしくお願いします。"}, ensure_ascii=False)
        opt.client.chat.completions.create.return_value = _llm_reply(raw)

        with self.assertRaises(SubtitleProcessError) as ctx:
            opt.optimize_subtitle(source)

        err = ctx.exception
        self.assertEqual(err.stage, "optimize")
        self.assertTrue(err.skippable)
        self.assertEqual(err.failed_keys, ["2"])
        self.assertEqual(err.failed_rows[0].original_text, "笑笑笑笑笑笑笑笑")
        self.assertIn("笑声", err.failed_rows[0].reason)
        self.assertIn("第 2 行", str(err))
        self.assertIn('"2": ""', err.raw_response)

    def test_repair_subtitle_raises_value_error_subclass_for_invalid_types(self):
        with self.assertRaises(SubtitleValidationError) as ctx:
            SubtitleOptimizer._repair_subtitle({"1": "a", "2": "b"}, "not a dict")
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual([item.row_key for item in ctx.exception.failed_rows], ["1", "2"])

    def test_skip_keys_preserves_original_text_and_keeps_other_chunk_boundaries(self):
        opt = self._make_optimizer(batch_num=2, skip_keys=["2"])
        source = ASRData(
            [
                ASRDataSeg("一行目", 1000, 2000),
                ASRDataSeg("笑笑笑笑笑笑笑笑", 2000, 3000),
                ASRDataSeg("三行目", 3000, 4000),
                ASRDataSeg("四行目", 4000, 5000),
            ]
        )

        sent_prompts = []

        def fake_create(**kwargs):
            prompt = kwargs["messages"][-1]["content"]
            sent_prompts.append(prompt)
            if "'1':" in prompt:
                self.assertNotIn("'2':", prompt)
                return _llm_reply(json.dumps({"1": "一行目。"}, ensure_ascii=False))
            return _llm_reply(json.dumps({"3": "三行目。", "4": "四行目。"}, ensure_ascii=False))

        opt.client.chat.completions.create.side_effect = fake_create
        result = opt.optimize_subtitle(source)

        self.assertEqual([s.text for s in result], ["一行目。", "笑笑笑笑笑笑笑笑", "三行目。", "四行目。"])
        self.assertEqual(len(sent_prompts), 2)
        self.assertEqual([item.row_key for item in opt.skipped_rows], ["2"])

    def test_skip_failed_auto_falls_back_without_caching_broken_reply(self):
        opt = self._make_optimizer(batch_num=3, skip_failed=True)
        source = ASRData(
            [
                ASRDataSeg("一行目", 1000, 2000),
                ASRDataSeg("笑笑笑笑笑笑笑笑", 2000, 3000),
                ASRDataSeg("三行目", 3000, 4000),
            ]
        )
        raw = json.dumps({"1": "一行目。", "3": "三行目。"}, ensure_ascii=False)
        opt.client.chat.completions.create.return_value = _llm_reply(raw)

        result = opt.optimize_subtitle(source)
        self.assertEqual([s.text for s in result], ["一行目。", "笑笑笑笑笑笑笑笑", "三行目。"])
        self.assertEqual([item.row_key for item in opt.skipped_rows], ["2"])
        opt.cache_manager.set_llm_result.assert_not_called()


class TranslatorFailureRecoveryTests(unittest.TestCase):
    def _make_openai_translator(self, **kwargs):
        with (
            patch.object(OpenAITranslator, "_init_client"),
            patch("app.core.subtitle_processor.translate.CacheManager"),
        ):
            tr = OpenAITranslator(thread_num=1, batch_num=3, target_language="简体中文", **kwargs)
        tr.client = Mock()
        tr.cache_manager.get_llm_result.return_value = None
        self.addCleanup(tr.stop)
        return tr

    def test_base_translator_reports_exact_missing_row_and_supports_skip_keys(self):
        class PartialTranslator(BaseTranslator):
            def _translate_chunk(self, chunk):
                return {k: ("ERROR" if k == "2" else f"译{k}") for k in chunk}

        source = ASRData([ASRDataSeg(f"line {i}", i * 1000, i * 1000 + 500) for i in range(1, 4)])
        with patch("app.core.subtitle_processor.translate.CacheManager"):
            tr_strict = PartialTranslator(thread_num=1, batch_num=3)
            self.addCleanup(tr_strict.stop)
            with self.assertRaises(SubtitleProcessError) as ctx:
                tr_strict.translate_subtitle(source)
            self.assertEqual(ctx.exception.stage, "translate")
            self.assertEqual(ctx.exception.failed_keys, ["2"])
            self.assertIn("第 2 行", str(ctx.exception))

            tr_skip = PartialTranslator(thread_num=1, batch_num=3, skip_keys=["2"])
            self.addCleanup(tr_skip.stop)
            done = tr_skip.translate_subtitle(source)
            self.assertEqual([s.translated_text for s in done], ["译1", "", "译3"])
            self.assertIn("已跳过翻译", done.segments[1].translation_note)
            self.assertEqual([item.row_key for item in tr_skip.skipped_rows], ["2"])

    def test_openai_translator_single_fallback_failure_pinpoints_row_and_can_auto_skip(self):
        source = ASRData(
            [
                ASRDataSeg("おはよう", 1000, 2000),
                ASRDataSeg("笑笑笑笑笑笑笑笑", 2000, 3000),
            ]
        )
        draft = json.dumps(
            {"items": [{"id": "seg_0001", "corrected_text": None, "translation": "早安"}]},
            ensure_ascii=False,
        )

        tr_strict = self._make_openai_translator()
        tr_strict.client.chat.completions.create.side_effect = [
            _llm_reply(draft),
            _llm_reply('{"items": []}'),
            RuntimeError("content blocked"),
        ]
        with self.assertRaises(SubtitleProcessError) as ctx:
            tr_strict.translate_subtitle(source)
        self.assertEqual(ctx.exception.stage, "translate")
        self.assertEqual(ctx.exception.failed_keys, ["2"])
        self.assertIn("第 2 行", str(ctx.exception))

        tr_auto = self._make_openai_translator(skip_failed=True)
        tr_auto.client.chat.completions.create.side_effect = [
            _llm_reply(draft),
            _llm_reply('{"items": []}'),
            RuntimeError("content blocked"),
        ]
        done = tr_auto.translate_subtitle(source)
        self.assertEqual(done.segments[0].translated_text, "早安")
        self.assertEqual(done.segments[1].translated_text, "")
        self.assertIn("翻译失败已跳过", done.segments[1].translation_note)
        self.assertEqual([item.row_key for item in tr_auto.skipped_rows], ["2"])


class SubtitleThreadAndUIFailureRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self._widgets = []
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.srt_path = self.root / "clip.srt"
        ASRData(
            [
                ASRDataSeg("みーちゃん、女の子は?", 1000, 2000),
                ASRDataSeg("笑笑笑笑笑笑笑笑", 2000, 3000),
                ASRDataSeg("よろしくお願いします。", 3000, 4000),
            ]
        ).to_srt(save_path=str(self.srt_path))

    def tearDown(self):
        for widget in reversed(self._widgets):
            if not sip.isdeleted(widget):
                widget.close()
                sip.delete(widget)
        self.app.processEvents()
        self._tmp.cleanup()
        self._save_patch.stop()

    def test_pipeline_continues_after_one_failed_row_and_preserves_output_on_total_failure(self):
        video = self.root / "video.mp4"
        video.touch()
        rows = ASRData.from_subtitle_file(self.srt_path).to_json()
        rows["2"]["translated_subtitle"] = "manual translation"
        task = SubtitleTask(subtitle_path=str(self.srt_path), subtitle_data=rows, video_path=str(video),
                            output_path=str(self.root / "out.srt"), need_next_task=True,
                            subtitle_config=SubtitleConfig(need_split=False, need_optimize=False, subtitle_layout="原文在上",
                                                          need_translate=True, translator_service=TranslatorServiceEnum.GOOGLE))
        class PartialTranslator(BaseTranslator):
            def _translate_chunk(self, chunk, **options):
                return {key: f"translated {key}" for key in chunk if key != "2"}

        for total_failure in (False, True):
            with self.subTest(total_failure=total_failure), patch("app.thread.subtitle_thread.DatabaseManager"), patch(
                "app.thread.subtitle_thread.ServiceUsageManager"
            ), patch("app.core.subtitle_media.MEDIA_LINKS_PATH", self.root / "media.ini"):
                worker = SubtitleThread(task)
                translator = PartialTranslator(thread_num=1, batch_num=10, skip_failed=True, retry_times=1)
                self.addCleanup(translator.stop)
                finished, errors, skipped = [], [], []
                worker.finished.connect(lambda *args: finished.append(args))
                worker.error.connect(errors.append)
                worker.skipped_summary.connect(skipped.extend)
                if total_failure:
                    translator._translate_chunk = Mock(side_effect=RuntimeError("service unavailable"))
                    Path(task.output_path).write_text("previous result", encoding="utf8")
                with patch("app.thread.subtitle_thread.TranslatorFactory.create_translator", return_value=translator) as factory:
                    worker.run()
                self.assertTrue(factory.call_args.kwargs["skip_failed"])
                output = Path(task.output_path).read_text(encoding="utf8")
                if total_failure:
                    self.assertTrue(errors)
                    self.assertFalse(finished)
                    self.assertEqual(output, "previous result")
                else:
                    self.assertFalse(errors)
                    self.assertEqual(finished, [(str(video), task.output_path)])
                    self.assertEqual([item["row_key"] for item in skipped], ["2"])
                    self.assertIn("manual translation", output)
                    self.assertIn("translated 3", output)

    def test_subtitle_thread_emits_error_detail_and_passes_skip_options(self):
        task = SubtitleTask(
            subtitle_path=str(self.srt_path),
            output_path=str(self.root / "out.srt"),
            need_next_task=False,
            subtitle_config=SubtitleConfig(
                need_split=False,
                need_optimize=True,
                need_translate=False,
                base_url="http://mock/v1",
                api_key="mock-key",
                llm_model="mock-model",
                subtitle_layout="原文在上",
            ),
            skip_optimize_keys=["2"],
            skip_failed_rows=True,
        )
        with (
            patch("app.thread.subtitle_thread.DatabaseManager"),
            patch("app.thread.subtitle_thread.ServiceUsageManager"),
        ):
            worker = SubtitleThread(task)

        captured_detail = []
        captured_errors = []
        captured_skipped = []
        worker.error_detail.connect(captured_detail.append)
        worker.error.connect(captured_errors.append)
        worker.skipped_summary.connect(captured_skipped.append)

        # First verify structured error emission
        err = SubtitleProcessError(
            "字幕 1 至 3 校正失败：第 2 行返回为空白",
            stage="optimize",
            failed_rows=[
                SimpleNamespace(
                    to_dict=lambda: {
                        "row_key": "2",
                        "stage": "optimize",
                        "reason": "模型返回空白文本",
                        "original_text": "笑笑笑笑笑笑笑笑",
                        "returned_value": '""',
                        "suggestion": "点击跳过保留原文",
                    }
                )
            ],
            raw_response='{"1":"a","2":""}',
            skippable=True,
        )
        with (
            patch.object(worker, "_setup_api_config", return_value=task.subtitle_config),
            patch("app.thread.subtitle_thread.SubtitleOptimizer") as opt_cls,
        ):
            opt_cls.return_value.optimize_subtitle.side_effect = err
            worker.run()

        self.assertEqual(len(captured_detail), 1)
        self.assertEqual(captured_detail[0]["stage"], "optimize")
        self.assertTrue(captured_detail[0]["skippable"])
        self.assertEqual(captured_detail[0]["failed_rows"][0]["row_key"], "2")
        self.assertEqual(len(captured_errors), 1)
        self.assertEqual(opt_cls.call_args.kwargs["skip_keys"], ["2"])
        self.assertTrue(opt_cls.call_args.kwargs["skip_failed"])

        # Then verify skipped_summary emission on completion
        captured_detail.clear()
        captured_errors.clear()
        with (
            patch.object(worker, "_setup_api_config", return_value=task.subtitle_config),
            patch("app.thread.subtitle_thread.SubtitleOptimizer") as opt_cls,
        ):
            opt_cls.return_value.optimize_subtitle.side_effect = lambda data: data
            opt_cls.return_value.skipped_rows = [
                SimpleNamespace(to_dict=lambda: {"row_key": "2", "stage": "optimize", "reason": "已跳过校正"})
            ]
            worker.run()

        self.assertFalse(captured_errors)
        self.assertEqual(len(captured_skipped), 1)
        self.assertEqual(captured_skipped[0][0]["row_key"], "2")

    def test_cancel_then_continue_from_editor_reuses_completed_stage_and_disk_cache(self):
        widget = SubtitleInterface()
        widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        self._widgets.append(widget)
        widget.load_subtitle_file(str(self.srt_path))
        output = self.root / "bilingual.srt"
        def new_task(**_):
            return SubtitleTask(subtitle_path=str(self.srt_path), output_path=str(output),
                                need_next_task=False, subtitle_config=SubtitleConfig(
                                    need_split=False, need_optimize=True, need_translate=True,
                                    skip_nonverbal_translation=False,
                                    translator_service=TranslatorServiceEnum.OPENAI, llm_model="offline",
                                    api_key="test", base_url="http://mock", batch_size=1, thread_num=1,
                                    target_language="简体中文", subtitle_layout="译文在上"))

        def wait_until(condition):
            deadline = time.monotonic() + 8
            while not condition() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertTrue(condition())

        calls = []
        second_started = threading.Event()
        release = threading.Event()
        def reply_to_batch(_tr, _prompt, content, *, target_ids, history=()):
            key, = target_ids
            calls.append(key)
            if calls == ["seg_0001", "seg_0002"]:
                second_started.set()
                release.wait(8)
            row = next(item for item in json.loads(content)["targets"] if item["id"] == key)
            num = key.split("_")[-1].lstrip("0") or "0"
            return _llm_reply(
                json.dumps(
                    {"items": [{"id": key, "corrected_text": None, "translation": "译文" + num}]},
                    ensure_ascii=False,
                )
            )

        disk_cache = CacheManager(str(self.root))
        def optimize(data):
            data.segments[0].text = "元気です。"
            return data
        with (
            patch.dict("os.environ"),
            patch("app.view.subtitle_interface.TaskFactory.create_subtitle_task", side_effect=new_task),
            patch.object(SubtitleThread, "_setup_api_config", lambda worker: worker.task.subtitle_config),
            patch("app.thread.subtitle_thread.SubtitleOptimizer") as optimizer,
            patch.object(OpenAITranslator, "_init_client"),
            patch.object(OpenAITranslator, "_call_api", reply_to_batch),
            patch("app.core.subtitle_processor.translate.CacheManager", return_value=disk_cache),
            patch.object(InfoBar, "success"),
        ):
            optimizer.return_value.optimize_subtitle.side_effect = optimize
            try:
                widget.start_button.click()
                wait_until(second_started.is_set)
                widget.cancel_button.click()
                release.set()
                wait_until(lambda: not widget.is_processing)
                self.assertEqual(widget.start_button.text(), "继续翻译")
                self.assertFalse(output.exists())
                widget.start_button.click()
                wait_until(lambda: not widget.is_processing)
                self.assertTrue(widget.subtitle_optimization_thread.wait(1000))
                self.assertEqual(widget.start_button.text(), "开始处理")
                self.assertEqual(calls, ["seg_0001", "seg_0002", "seg_0002", "seg_0003"])
                # OpenAI LLM translation integrates correction and intentionally skips standalone SubtitleOptimizer.
                self.assertEqual(optimizer.call_count, 0)
                self.assertEqual(output.read_text(encoding="utf-8-sig").count(" --> "), 3)
                self.assertEqual([r["translated_subtitle"] for r in widget.model._data.values()],
                                 ["译文1", "译文2", "译文3"])
            finally:
                release.set()
                widget.subtitle_optimization_thread.wait(1000)
                disk_cache.db_manager.close()

    def test_subtitle_interface_highlights_failed_row_shows_banner_and_skips(self):
        widget = SubtitleInterface()
        widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        self._widgets.append(widget)
        widget.load_subtitle_file(str(self.srt_path))

        # Preserve single PrimaryPushButton design invariant
        primaries = widget.findChildren(PrimaryPushButton)
        self.assertEqual(len(primaries), 1)
        self.assertIs(primaries[0], widget.start_button)

        payload = {
            "stage": "optimize",
            "message": "字幕 1 至 3 校正失败：第 2 行模型返回空白文本",
            "failed_rows": [
                {
                    "row_key": "2",
                    "stage": "optimize",
                    "reason": "模型返回了空白文本（常见于纯笑声、语气词被校正规则清空）",
                    "original_text": "笑笑笑笑笑笑笑笑",
                    "returned_value": '""（空白）',
                    "suggestion": "该行疑似纯笑声/语气词，可修改或删除该行，或点击“跳过失败行并继续”保留原文。",
                }
            ],
            "chunk_range": ["1", "3"],
            "raw_response": '{"1": "みーちゃん、女の子は？", "2": "", "3": "よろしくお願いします。"}',
            "suggestion": "可跳过该行保留原文。",
            "skippable": True,
        }

        with patch.object(InfoBar, "error") as error_toast:
            widget._on_subtitle_optimization_error_detail(payload)
            widget.on_subtitle_optimization_error(payload["message"])

        error_toast.assert_called_once()
        # Highlight checks on row 1 (1-based row 2)
        self.assertEqual(widget.model.data(widget.model.index(1, 0), ROLE_ROW_SEMANTIC), "danger")
        self.assertIsNotNone(widget.model.data(widget.model.index(1, 2), Qt.BackgroundRole))
        self.assertEqual(widget.model.data(widget.model.index(1, 2), ROLE_CELL_BADGE), ("danger", "失败"))
        self.assertIn("笑声", widget.model.data(widget.model.index(1, 2), Qt.ToolTipRole))
        self.assertEqual(widget.model.data(widget.model.index(0, 0), ROLE_ROW_SEMANTIC), "")

        # Auto-selected failed row & visible banner + row detail card
        self.assertEqual(widget.subtitle_table.currentIndex().row(), 1)
        self.assertFalse(widget.failure_banner.isHidden())
        self.assertIn("第 2 行", widget.failure_title_label.text())
        self.assertIn("笑笑笑笑笑笑笑笑", widget.failure_summary_label.text())
        self.assertFalse(widget.skip_failed_btn.isHidden())
        self.assertFalse(widget.skip_all_failed_btn.isHidden())
        self.assertFalse(widget.row_detail_card.isHidden())
        self.assertFalse(widget.skip_row_btn.isHidden())

        # Expand / collapse raw model response details
        self.assertTrue(widget.failure_detail_label.isHidden())
        widget.toggle_error_detail_btn.click()
        self.assertFalse(widget.failure_detail_label.isHidden())
        self.assertIn('"2": ""', widget.failure_detail_label.text())

        # Filter to failed rows only
        self.assertFalse(widget.filter_failed_btn.isHidden())
        widget._set_review_filter("failed")
        self.assertTrue(widget.subtitle_table.isRowHidden(0))
        self.assertFalse(widget.subtitle_table.isRowHidden(1))
        self.assertTrue(widget.subtitle_table.isRowHidden(2))

        # Theme switch works cleanly with danger banner
        setTheme(Theme.DARK)
        setTheme(Theme.LIGHT)

        # Clicking "跳过第 2 行并继续" restarts with skip_optimize_keys=["2"]
        created_task = SubtitleTask(
            subtitle_path=str(self.srt_path),
            output_path=str(self.root / "out.srt"),
            need_next_task=False,
            subtitle_config=SubtitleConfig(need_split=False, need_optimize=True),
        )
        with (
            patch("app.view.subtitle_interface.TaskFactory.create_subtitle_task", return_value=created_task),
            patch("app.view.subtitle_interface.SubtitleThread") as thread_cls,
        ):
            widget.skip_failed_btn.click()

        thread_cls.assert_called_once()
        launched_task = thread_cls.call_args.args[0]
        self.assertEqual(launched_task.skip_optimize_keys, ["2"])
        self.assertFalse(launched_task.skip_failed_rows)
        self.assertTrue(widget.failure_banner.isHidden())
        self.assertEqual(widget.model.failed_row_indices(), [])
        widget.set_processing(False)

        # Editing a failed row clears its error highlight and hides the banner
        with patch.object(InfoBar, "error"):
            widget._on_subtitle_optimization_error_detail(payload)
            widget.on_subtitle_optimization_error(payload["message"])
        self.assertFalse(widget.failure_banner.isHidden())
        widget.model.setData(widget.model.index(1, 2), "（笑）")
        self.assertEqual(widget.model.failed_row_indices(), [])
        self.assertTrue(widget.failure_banner.isHidden())

        # Auto-skip future failures button sets skip_failed_rows=True
        with patch.object(InfoBar, "error"):
            widget._on_subtitle_optimization_error_detail(payload)
            widget.on_subtitle_optimization_error(payload["message"])
        with (
            patch("app.view.subtitle_interface.TaskFactory.create_subtitle_task", return_value=created_task),
            patch("app.view.subtitle_interface.SubtitleThread") as thread_cls,
        ):
            thread_cls.return_value.cancel_token.event.is_set.return_value = False
            widget.skip_all_failed_btn.click()
        launched_task = thread_cls.call_args.args[0]
        self.assertEqual(launched_task.skip_optimize_keys, ["2"])
        self.assertTrue(launched_task.skip_failed_rows)
        widget.set_processing(False)

        # Completion with skipped rows summarizes skipped row numbers and clears skip set
        with patch.object(InfoBar, "success") as success_toast:
            widget._on_subtitle_skipped_summary([{"row_key": "2", "stage": "optimize", "reason": "已跳过"}])
            widget.on_subtitle_optimization_finished(None, str(self.root / "out.srt"))
        success_toast.assert_called_once()
        self.assertIn("第 2 行", success_toast.call_args.args[1])
        self.assertEqual(widget._skip_optimize_keys, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
