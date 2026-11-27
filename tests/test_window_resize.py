import os
import sys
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

from PyQt5.QtCore import QEventLoop, QPoint, QRect, QTimer, Qt
from PyQt5.QtWidgets import QApplication, QStyle, QStyleOptionButton
from PyQt5 import sip
from qfluentwidgets import FluentIcon as FIF, FluentWindow, Theme, setTheme
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.core.entities import TranscribeModelEnum
from app.view.batch_process_interface import BatchProcessInterface
from app.view.home_interface import HomeInterface
from app.view.setting_interface import SettingInterface
from app.view.subtitle_style_interface import SubtitleStyleInterface


def settle(milliseconds=50):
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec_()


class QtRuntimeTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows bundle")
    def test_missing_platform_falls_back_to_installed_windows_plugin(self):
        from app.qt_runtime import configure_qt_platform
        with patch.dict(os.environ, QT_QPA_PLATFORM="missing", QT_QPA_PLATFORM_PLUGIN_PATH="missing"):
            configure_qt_platform()
            self.assertEqual(os.environ["QT_QPA_PLATFORM"], "windows")
            self.assertTrue((Path(os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"]) / "qwindows.dll").is_file())


class WindowResizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
        cls.application = QApplication.instance() or QApplication([])
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        cls.original = [(item, item.value) for item in items if hasattr(item, "serialize")]
        cls.save = patch.object(QConfig, "save")
        cls.preview = patch("app.view.subtitle_style_interface.PreviewThread.start")
        cls.recent = patch("app.view.task_creation_interface._load_recent_tasks", return_value=[])
        cls.save.start()
        cls.preview.start()
        cls.recent.start()
        cls.window = FluentWindow()
        cls.window.setAttribute(Qt.WA_DontShowOnScreen, True)
        cls.window.setMinimumWidth(700)
        cls.home = HomeInterface(cls.window)
        cls.styles = SubtitleStyleInterface(cls.window)
        pages = [
            (cls.home, FIF.HOME, "Home"),
            (SettingInterface(cls.window), FIF.SETTING, "Settings"),
            (cls.styles, FIF.FONT, "Styles"),
            (BatchProcessInterface(cls.window), FIF.VIDEO, "Batch"),
        ]
        for page, icon, title in pages:
            cls.window.addSubInterface(page, icon, title)
        cls.window.resize(1050, 800)
        cls.window.show()
        settle()

    @classmethod
    def tearDownClass(cls):
        cls.window.hide()
        cls.home.close()
        sip.delete(cls.window)
        cls.recent.stop()
        cls.preview.stop()
        cls.save.stop()
        for item, value in cls.original:
            item.value = value

    def setUp(self):
        self.window.stackedWidget.setCurrentWidget(self.home, popOut=False)
        self.home.stackedWidget.setCurrentIndex(0)
        self.window.resize(1050, 800)
        settle(320)

    def assert_visible_in_viewport(self, control, area):
        rectangle = QRect(control.mapTo(area.viewport(), QPoint(0, 0)), control.size())
        self.assertTrue(area.viewport().rect().contains(rectangle), (rectangle, area.viewport().rect()))

    def test_transcription_and_export_shrink_and_expand_after_switching(self):
        for page in (1, 3, 4, 1, 4):
            self.home.stackedWidget.setCurrentIndex(page)
            settle()
            for height in (1000, 800, 650, 550, 450, 800):
                with self.subTest(page=page, height=height):
                    self.window.resize(1050, height)
                    settle()
                    self.assertEqual(self.window.height(), height)
                    self.assertLessEqual(self.window.minimumHeight(), 450)

    def test_hidden_style_preview_cannot_raise_the_window_minimum_height(self):
        original_height = self.styles.previewTopWidget.height()
        self.styles.previewTopWidget.setFixedHeight(1200)
        try:
            for page in (1, 3, 4):
                self.home.stackedWidget.setCurrentIndex(page)
                self.window.resize(1050, 450)
                settle()
                self.assertEqual(self.window.height(), 450)
        finally:
            self.styles.previewTopWidget.setFixedHeight(original_height)

    def test_small_export_can_scroll_to_controls_and_start_button(self):
        self.home.stackedWidget.setCurrentWidget(self.home.video_synthesis_interface)
        self.window.resize(1050, 450)
        settle()
        area = self.home.page_scroll
        self.assertGreater(area.verticalScrollBar().maximum(), 0)
        page = self.home.video_synthesis_interface
        for control in (page.need_video_checkbox, page.bitrate_combo, page.subtitle_mode_combo,
                        page.codec_combo, page.encoder_combo, page.synthesize_button):
            area.ensureWidgetVisible(control, 0, 0)
            settle()
            self.assert_visible_in_viewport(control, area)

    def test_subtitle_toolbar_wraps_without_clipping_dropdown_labels(self):
        page = self.home.subtitle_optimization_interface
        self.home.stackedWidget.setCurrentWidget(page)
        dropdowns = (page.target_language_button, page.layout_button)
        original_labels = [button.text() for button in dropdowns]
        labels = ("简体中文", "译文在上")
        try:
            for button, label in zip(dropdowns, labels):
                button.setText(label)
            self.window.resize(1280, 800)
            settle()
            wide_height = page.command_bar.height()
            font_sizes = [button.font().pixelSize() for button in dropdowns]

            self.window.resize(700, 800)
            settle()
            self.assertEqual(self.window.width(), 700)
            self.assertGreater(page.command_bar.height(), wide_height)
            for button, label, font_size in zip(dropdowns, labels, font_sizes):
                with self.subTest(label=label):
                    option = QStyleOptionButton()
                    button.initStyleOption(option)
                    contents = button.style().subElementRect(QStyle.SE_PushButtonContents, option, button)
                    self.assertEqual(button.font().pixelSize(), font_size)
                    self.assertGreaterEqual(contents.width(), button.fontMetrics().horizontalAdvance(label))
                    self.assert_visible_in_viewport(button, self.home.page_scroll)
            self.assert_visible_in_viewport(page.settings_button, self.home.page_scroll)

            self.window.resize(1280, 800)
            settle()
            self.assertEqual(page.command_bar.height(), wide_height)
        finally:
            for button, label in zip(dropdowns, original_labels):
                button.setText(label)

    def test_subtitle_review_page_fits_narrow_window_without_clipping(self):
        page = self.home.subtitle_review_interface
        self.home.stackedWidget.setCurrentWidget(page)
        self.window.resize(700, 800)
        settle()
        self.assertEqual(self.window.width(), 700)
        self.assert_visible_in_viewport(page.confirm_synthesis_btn, self.home.page_scroll)
        self.assert_visible_in_viewport(page.gap_scan_button, self.home.page_scroll)
        self.assert_visible_in_viewport(page.shadow_audit_button, self.home.page_scroll)

    def test_subtitle_review_inspector_and_splitters_follow_theme_switches(self):
        self.home.open_subtitle_review()
        page = self.home.subtitle_review_interface
        previous_theme = cfg.themeMode.value
        mica_enabled = self.window.isMicaEffectEnabled()
        try:
            self.window.setMicaEffectEnabled(False)
            for theme in (Theme.LIGHT, Theme.DARK, Theme.LIGHT, Theme.DARK):
                setTheme(theme, save=False)
                settle(180)
                screenshot = self.window.grab()
                rendered = screenshot.toImage()
                scale = screenshot.devicePixelRatio()
                inspector = page.inspector_content
                side_handle = page.bottom_splitter.handle(1)
                upper_handle = page.vertical_splitter.handle(1)
                for area, widget, point in (
                    ("inspector", inspector, QPoint(24, inspector.height() - 24)),
                    ("side handle", side_handle, side_handle.rect().center()),
                    ("upper handle", upper_handle, upper_handle.rect().center()),
                ):
                    with self.subTest(theme=theme, area=area):
                        pos = widget.mapTo(self.window, point)
                        color = rendered.pixelColor(round(pos.x() * scale), round(pos.y() * scale))
                        if theme == Theme.DARK:
                            self.assertLess(color.lightness(), 128, color.name())
                        else:
                            self.assertGreater(color.lightness(), 192, color.name())
        finally:
            setTheme(previous_theme, save=False)
            self.window.setMicaEffectEnabled(mica_enabled)

    def test_short_transcription_can_reach_the_last_engine_setting(self):
        page = self.home.transcription_interface
        page.on_transcription_model_changed(TranscribeModelEnum.FASTER_WHISPER.value)
        self.home.stackedWidget.setCurrentIndex(1)
        self.window.resize(1050, 450)
        settle()
        settings = page.transcription_setting_card
        self.home.page_scroll.ensureWidgetVisible(settings, 0, 0)
        settle()
        faster = settings.faster_whisper_widget
        self.assertGreater(faster.scrollArea.verticalScrollBar().maximum(), 0)
        faster.scrollArea.verticalScrollBar().setValue(faster.scrollArea.verticalScrollBar().maximum())
        settle()
        self.assert_visible_in_viewport(faster.prompt_card.lineEdit, faster.scrollArea)

    def test_switching_back_clears_scroll_and_has_no_hidden_page_blank_space(self):
        self.home.stackedWidget.setCurrentIndex(1)
        self.window.resize(1050, 800)
        settle()
        self.assertEqual(self.home.page_scroll.verticalScrollBar().maximum(), 0)
        self.home.stackedWidget.setCurrentWidget(self.home.video_synthesis_interface)
        self.window.resize(1050, 450)
        settle()
        scrollbar = self.home.page_scroll.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        self.home.stackedWidget.setCurrentIndex(0)
        settle()
        self.assertEqual(scrollbar.value(), 0)
        self.assertEqual(scrollbar.maximum(), 0)
        self.assertEqual(self.window.height(), 450)

    def test_all_transcription_engines_preserve_vertical_resizing(self):
        page = self.home.transcription_interface
        self.home.stackedWidget.setCurrentIndex(1)
        for model in (
            TranscribeModelEnum.WHISPER_API,
            TranscribeModelEnum.WHISPER_CPP,
            TranscribeModelEnum.FASTER_WHISPER,
        ):
            with self.subTest(model=model):
                page.on_transcription_model_changed(model.value)
                self.window.resize(1050, 800)
                settle()
                self.window.resize(1050, 450)
                settle()
                self.assertEqual(self.window.height(), 450)

    def test_new_workflow_does_not_replace_a_running_task(self):
        page = self.home.video_synthesis_interface
        page.set_processing(True)
        try:
            with patch("app.view.home_interface.TaskFactory.create_transcribe_task") as factory, \
                    patch("app.view.home_interface.InfoBar.warning") as warning:
                self.home.switch_to_transcription("other.mp4")
            factory.assert_not_called()
            warning.assert_called_once()
        finally:
            page.set_processing(False)

    def test_workflow_factory_failure_stays_reviewable_without_starting_a_worker(self):
        with patch("app.view.home_interface.TaskFactory.create_transcribe_task", side_effect=ValueError("invalid config")), \
                patch("app.view.home_interface.InfoBar.error") as error:
            self.home.switch_to_transcription("other.mp4")
        error.assert_called_once()
        self.assertFalse(self.home.transcription_interface.is_processing)


if __name__ == "__main__":
    unittest.main(verbosity=2)
