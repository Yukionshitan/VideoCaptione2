# -*- coding: utf-8 -*-
"""Unit and UI tests for the sidebar LogInterface page and MainWindow Logs navigation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget

from app.view.log_interface import (
    LogInterface,
    filter_log_entries,
    parse_log_entries,
)


SAMPLE_LOG = (
    "正在启动字幕翻译...\n"
    "2026-12-18 14:30:01 - subtitle_translator - WARNING - 第 12 行触发重试 (429)\n"
    "2026-12-18 14:30:02 - review_threads - ERROR - Agent CLI 裁判执行失败: unexpected EOF\n"
    "Traceback (most recent call last):\n"
    "  File \"D:\\VideoCaptioner\\app\\thread\\review_threads.py\", line 115, in run\n"
    "    bundle = run_agent_cli()\n"
    "RuntimeError: unexpected EOF\n"
    "翻译完成\n"
    "2026-12-18 14:30:05 - batch_process_thread - ERROR - 合成阶段失败：ffmpeg 返回 1\n"
)


class LogParserTests(unittest.TestCase):
    def test_provider_401_echo_never_reaches_log_or_copy_errors(self):
        from app.config import LOG_PATH
        from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
        from app.core.subtitle_processor.translate import OpenAITranslator
        from app.thread.subtitle_thread import SubtitleThread

        class ProviderError(Exception):
            status_code = 401

        marker = "OFFLINE_PROVIDER_PRIVATE_TEXT"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.raw.srt"
            source.write_text("1\n00:00:00,000 --> 00:00:01,000\n明日はどこへ行こうか\n", encoding="utf-8")
            task = SubtitleTask(
                subtitle_path=str(source), output_path=str(Path(tmp) / "demo.srt"), need_next_task=False,
                subtitle_config=SubtitleConfig(
                    need_translate=True, need_split=False, thread_num=1, subtitle_layout="译文在上",
                    base_url="https://offline.invalid/v1", api_key="dummy", llm_model="offline",
                    translator_service=TranslatorServiceEnum.OPENAI, target_language="简体中文", use_cache=False,
                ),
            )
            thread = SubtitleThread(task)
            errors = []
            thread.error.connect(errors.append)
            log = LOG_PATH / "app.log"
            offset = log.stat().st_size
            with patch.object(OpenAITranslator, "_call_api", side_effect=ProviderError(marker)), \
                    patch("httpx.Client.send", side_effect=AssertionError("unexpected network request")):
                thread.run()
            self.assertIn("HTTP 401", errors[0])
            records = log.read_bytes()[offset:].decode("utf-8")
            self.assertIn("HTTP 401", records)
            self.assertNotIn(marker, records)
            view = SimpleNamespace(_entries=parse_log_entries(records), tr=lambda text: text)
            with patch("app.view.log_interface.QApplication.clipboard") as clipboard, patch("app.view.log_interface.InfoBar"):
                LogInterface.copy_errors(view)
            copied = clipboard.return_value.setText.call_args.args[0]
            self.assertNotIn(marker, copied)
            self.assertIn("HTTP 401", copied)

    def test_old_log_credentials_masked_on_display(self):
        entries = parse_log_entries(
            '2026-12-18 14:30:00 - api - ERROR - {"api_key": "private-one"}\n'
            "Authorization: Bearer private-two\nhttps://example.invalid/v1?key=private-three&lang=ja\n"
        )
        text = "\n".join(entry.text for entry in entries)
        self.assertNotIn("private-", text)
        self.assertIn("lang=ja", text)

    def test_inline_traceback_with_custom_exception_keeps_next_info_separate(self):
        records = parse_log_entries(
            "2026-12-18 14:30:01 - app-demo - ERROR - Traceback (most recent call last):\n"
            '  File "demo.py", line 3\nLookupError: missing\n\n'
            "During handling of the above exception, another exception occurred:\n\n"
            'Traceback (most recent call last):\n  File "demo.py", line 6\n'
            "demo.RequestTimeout: no response\n下一步\n"
        )
        self.assertEqual([record.level for record in records], ["ERROR", "INFO"])
        self.assertTrue(records[0].text.endswith("demo.RequestTimeout: no response"))
        self.assertEqual(records[1].text, "下一步")

    def test_parse_groups_multiline_traceback_under_parent_error(self):
        entries = parse_log_entries(SAMPLE_LOG)
        self.assertEqual([e.level for e in entries], ["INFO", "WARNING", "ERROR", "INFO", "ERROR"])
        self.assertIn("Traceback (most recent call last):", entries[2].text)
        self.assertIn("RuntimeError: unexpected EOF", entries[2].text)

        errors_only = filter_log_entries(entries, level_filter="ERROR")
        self.assertEqual(len(errors_only), 2)
        self.assertIn("RuntimeError: unexpected EOF", errors_only[0].text)
        self.assertIn("ffmpeg 返回 1", errors_only[1].text)

        searched = filter_log_entries(entries, level_filter="ERROR", query="FFMPEG")
        self.assertEqual(len(searched), 1)
        self.assertIn("ffmpeg 返回 1", searched[0].text)


class LogInterfaceUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = application

    def test_log_interface_missing_file_live_updates_filters_jump_copy_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp, patch("app.view.log_interface.InfoBar"):
            log_dir = Path(tmp)
            page = LogInterface(log_dir=log_dir)
            self.addCleanup(page.close)
            page.setAttribute(Qt.WA_DontShowOnScreen, True)
            page.resize(960, 680)
            page.show()
            self._app.processEvents()

            # Missing log file displays friendly message and starts polling timer
            self.assertIn("暂无日志", page.log_text.toPlainText())
            self.assertTrue(page.timer.isActive())
            self.assertFalse(page.copy_errors_btn.isEnabled())

            # Write log with INFO, WARNING, ERROR + traceback
            app_log = log_dir / "app.log"
            app_log.write_text(SAMPLE_LOG, encoding="utf-8")
            backup_log = log_dir / "app.log.1"
            backup_log.write_text("2026-12-17 10:00:00 - old - WARNING - 旧备份日志\n", encoding="utf-8")
            page._refresh_file_list()
            page.update_log()
            self._app.processEvents()

            self.assertEqual(page.file_combo.count(), 2)
            self.assertTrue(page.copy_errors_btn.isEnabled())
            self.assertIn("2 条错误", page.status_badge.text())

            # Filter to ERROR only -> retains traceback, hides INFO and WARNING
            page.set_level_filter("ERROR")
            err_view = page.log_text.toPlainText()
            self.assertIn("RuntimeError: unexpected EOF", err_view)
            self.assertIn("ffmpeg 返回 1", err_view)
            self.assertNotIn("正在启动字幕翻译", err_view)
            self.assertNotIn("触发重试", err_view)

            # Copy errors puts both error blocks on clipboard
            copied = []
            fake_clip = SimpleNamespace(setText=lambda txt: copied.append(txt))
            with patch("app.view.log_interface.QApplication.clipboard", return_value=fake_clip):
                page.copy_errors()
            self.assertEqual(len(copied), 1)
            self.assertIn("Traceback (most recent call last):", copied[0])
            self.assertIn("ffmpeg 返回 1", copied[0])

            # Jump to error moves cursor to newest error first and pauses auto-scroll
            page.set_level_filter("ALL")
            page.auto_scroll_btn.setChecked(True)
            page.jump_next_error()
            self.assertFalse(page.auto_scroll_btn.isChecked())
            self.assertIn("ffmpeg 返回 1", page.log_text.textCursor().block().text())
            page.jump_next_error()
            self.assertIn("Agent CLI 裁判执行失败", page.log_text.textCursor().block().text())

            # Non-destructive clear view tracks newly appended lines without touching disk
            page.clear_view()
            self.assertIn("已清屏", page.log_text.toPlainText())
            with app_log.open("a", encoding="utf-8") as fh:
                fh.write("2026-12-18 14:31:00 - test - WARNING - 清屏后新警告\n")
            page.update_log()
            self.assertIn("清屏后新警告", page.log_text.toPlainText())
            self.assertNotIn("正在启动字幕翻译", page.log_text.toPlainText())
            # Disk file untouched
            self.assertIn("正在启动字幕翻译", app_log.read_text(encoding="utf-8"))

            # Restore history brings older lines back
            page._on_load_more_or_restore()
            self.assertIn("正在启动字幕翻译", page.log_text.toPlainText())

            # Switch to rotated backup file
            page.file_combo.setCurrentIndex(1)
            self.assertIn("旧备份日志", page.log_text.toPlainText())

            # Narrow 650px layout fits without expanding width
            page.resize(650, 680)
            self._app.processEvents()
            self.assertLessEqual(page.width(), 650)

            # Hiding/closing stops polling timer cleanly
            page.close()
            self.assertFalse(page.timer.isActive())

    def test_chain_copy_and_search_keep_final_exception(self):
        chain = (
            "2026-12-18 14:30:02 - review_threads - ERROR - failed\n"
            "Traceback (most recent call last):\n"
            '  File "demo.py", line 3\nValueError: bad input\n\n'
            "The above exception was the direct cause of the following exception:\n\n"
            "Traceback (most recent call last):\n"
            '  File "demo.py", line 6\nException: final reason\n'
        )
        with tempfile.TemporaryDirectory() as tmp, patch("app.view.log_interface.InfoBar"):
            (Path(tmp) / "app.log").write_text(chain + "finished\n", encoding="utf-8")
            page = LogInterface(log_dir=Path(tmp))
            self.addCleanup(page.close)
            page.filter_error_btn.click()
            page.search_input.setText("final reason")
            self.assertEqual(page.log_text.toPlainText(), chain.rstrip())
            with patch("app.view.log_interface.QApplication.clipboard") as clip:
                page.copy_errors_btn.click()
                clip.return_value.setText.assert_called_once_with(chain.rstrip())

    def test_exact_line_boundary_and_history_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.log"
            tail = b"2026-12-18 14:30:02 - mod - ERROR - first\nmore\n"
            path.write_bytes(b"prior\n" + tail)
            page = LogInterface(log_dir=path.parent)
            self.addCleanup(page.close)
            page.TAIL_BYTES = len(tail)
            page.MAX_FULL_BYTES = len(tail) + 1
            page.update_log(force_reload=True)
            self.assertTrue(page.copy_errors_btn.isEnabled())
            page.load_full_btn.click()
            self.assertIn("仅统计", page.status_label.text())
            path.write_bytes(tail + b"more\n" * 30)
            page.update_log(force_reload=True)
            self.assertFalse(page.copy_errors_btn.isEnabled())
            self.assertNotEqual(page.status_badge.text(), "运行正常")

    def test_live_window_evicts_only_old_bytes_and_recovers_split_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.log"
            path.write_bytes(b"old\n")
            page = LogInterface(log_dir=path.parent)
            self.addCleanup(page.close)
            line = "2026-12-18 14:30:01 - demo - ERROR - 错误\n"
            data = line.encode("utf-8")
            page.MAX_FULL_BYTES = len(data)
            with path.open("ab") as stream:
                stream.write(data[:-2])
            page.update_log()
            with path.open("ab") as stream:
                stream.write(data[-2:])
            page.update_log()
            self.assertEqual(page.log_text.toPlainText(), line.rstrip())
            self.assertTrue(page.copy_errors_btn.isEnabled())
            self.assertIn("仅统计", page.status_label.text())

    def test_eviction_preserves_selected_error_in_full_and_filtered_views(self):
        prefix = "普通进度\n2026-12-18 14:31:00 - app - ERROR - 第一条 🔍\n"
        keep = "另一条进度\n2026-12-18 14:31:01 - app - ERROR - 第二条\n"
        for level in ("ALL", "ERROR"):
            with self.subTest(level=level), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "app.log"
                path.write_bytes((prefix + keep).encode())
                page = LogInterface(log_dir=path.parent)
                self.addCleanup(page.close)
                page.MAX_FULL_BYTES = path.stat().st_size
                page.set_level_filter(level)
                page.jump_next_error()
                selected = page.log_text.textCursor().selectedText()
                self.assertIn("第二条", selected)
                with path.open("ab") as stream:
                    stream.write(b"x" * (len(prefix.encode()) - 1) + b"\n")
                page.update_log()
                self.assertNotIn("第一条", page.log_text.toPlainText())
                self.assertEqual(page.log_text.textCursor().selectedText(), selected)

    def test_live_follow_selection_clear_boundary_and_read_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.log"
            path.write_text(SAMPLE_LOG + "tail\n" * 100, encoding="utf-8")
            page = LogInterface(log_dir=path.parent)
            self.addCleanup(page.close)
            page.setAttribute(Qt.WA_DontShowOnScreen)
            page.show()
            self._app.processEvents()
            page.jump_next_error()
            selected = page.log_text.textCursor().selectedText()
            self.assertTrue(selected)
            with path.open("ab") as stream:
                stream.write(b"new\n")
            page.update_log()
            self.assertEqual(page.log_text.textCursor().selectedText(), selected)
            page.auto_scroll_btn.click()
            bar = page.log_text.verticalScrollBar()
            self.assertEqual(bar.value(), bar.maximum())
            with patch.object(Path, "open", side_effect=PermissionError("busy")):
                page.update_log()
            page.filter_error_btn.click()
            self.assertEqual(page.status_badge.text(), "读取失败")
            page.filter_all_btn.click()
            page.update_log()
            self.assertIn("ffmpeg", page.log_text.toPlainText())
            with path.open("ab") as stream:
                stream.write(b"old\n")
            page.clear_view()
            with path.open("ab") as stream:
                stream.write(b"recent\n")
            page.update_log()
            self.assertEqual(page.log_text.toPlainText(), "recent")

    def test_main_window_mounts_log_sidebar_navigation_and_open_log_page(self):
        from app.view.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            log_iface = LogInterface(log_dir=Path(tmp))
            fake_win = SimpleNamespace(
                homeInterface=QWidget(),
                batchProcessInterface=QWidget(),
                glossaryInterface=QWidget(),
                subtitleStyleInterface=QWidget(),
                logInterface=log_iface,
                settingInterface=QWidget(),
                navigationInterface=SimpleNamespace(addSeparator=MagicMock()),
                added=[],
                switched=[],
                tr=lambda s: s,
            )
            for w in (
                fake_win.homeInterface,
                fake_win.batchProcessInterface,
                fake_win.glossaryInterface,
                fake_win.subtitleStyleInterface,
                fake_win.logInterface,
                fake_win.settingInterface,
            ):
                self.addCleanup(w.close)
            fake_win.addSubInterface = lambda iface, icon, text, *a: fake_win.added.append((iface, text))
            fake_win.switchTo = lambda iface: fake_win.switched.append(iface)

            MainWindow.initNavigation(fake_win)
            labels = [text for _iface, text in fake_win.added]
            self.assertIn("日志", labels)
            self.assertIs(fake_win.added[labels.index("日志")][0], fake_win.logInterface)

            MainWindow.open_log_page(fake_win)
            self.assertIs(fake_win.switched[-1], fake_win.logInterface)


if __name__ == "__main__":
    unittest.main()
