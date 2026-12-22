import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QEventLoop, QTimer, Qt
from PyQt5.QtGui import QKeyEvent, QMouseEvent
from PyQt5.QtWidgets import QAbstractItemView, QLineEdit, QWidget
from qfluentwidgets import (
    CheckBox,
    ExpandGroupSettingCard,
    PrimaryPushButton,
    PrimaryPushSettingCard,
    PushButton,
    TableWidget,
    Theme,
    setTheme,
)
from qfluentwidgets.common.config import QConfig

from app.common.config import DEFAULT_THEME_COLOR, LEGACY_DEFAULT_THEME_COLOR, cfg
from app.components.gap_review_dialog import GapReviewDialog
from app.components.page_style import (
    DesignTokens,
    SoftToggleButton,
    mono_font,
)
from app.core.bk_asr.gap_verifier import (
    GapReviewCue,
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LOW_CONFIDENCE,
)
from app.core.entities import (
    LLMServiceEnum,
    TranscribeModelEnum,
    TranslatorServiceEnum,
)
from app.view.setting_interface import SettingInterface
from app.view.subtitle_interface import (
    ROLE_CELL_BADGE,
    ROLE_ROW_SEMANTIC,
    SubtitleInterface,
    SubtitleTableDelegate,
)
from app.view.task_creation_interface import TaskCreationInterface
from app.view.transcription_interface import TranscriptionInterface


class _IsolatedUITestCase(unittest.TestCase):
    def setUp(self):
        self.app = qt_application
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        self._original_cfg = [
            (item, item.value)
            for item in items
            if hasattr(item, "serialize") and hasattr(item, "value")
        ]
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self._widgets = []

    def tearDown(self):
        for widget in reversed(self._widgets):
            if not sip.isdeleted(widget):
                widget.close()
        self.app.processEvents()
        for item, value in self._original_cfg:
            if item.value != value:
                cfg.set(item, value, save=False)
        self._save_patch.stop()


class DesignTokenTests(_IsolatedUITestCase):
    def test_tokens_adapt_across_dark_and_light_and_accent_is_muted(self):
        self.assertNotEqual(DEFAULT_THEME_COLOR.lower(), LEGACY_DEFAULT_THEME_COLOR.lower())
        f = mono_font(12)
        self.assertTrue(f.fixedPitch())
        self.assertEqual(f.pixelSize(), 12)

        setTheme(Theme.DARK)
        dark_dialog = DesignTokens.surface_dialog()
        dark_text = DesignTokens.text_primary()
        dark_warn = DesignTokens.semantic("warning")

        setTheme(Theme.LIGHT)
        light_dialog = DesignTokens.surface_dialog()
        light_text = DesignTokens.text_primary()
        light_warn = DesignTokens.semantic("warning")

        self.assertNotEqual(dark_dialog.name(), light_dialog.name())
        self.assertNotEqual(dark_text.name(), light_text.name())
        self.assertNotEqual(dark_warn["text"].name(), light_warn["text"].name())

    def test_soft_toggle_button_handles_toggle_and_theme_change(self):
        btn = SoftToggleButton("字幕翻译", tone="accent", pill=True, show_dot=True)
        self._widgets.append(btn)
        self.assertFalse(btn.isChecked())
        btn.setChecked(True)
        self.assertTrue(btn.isChecked())
        setTheme(Theme.LIGHT)
        setTheme(Theme.DARK)
        btn.set_active_highlight(True)
        self.assertTrue(btn._is_soft_active())


class GapReviewFluentDialogTests(_IsolatedUITestCase):
    def test_fluent_widgets_single_primary_and_tier_badges(self):
        parent = QWidget()
        parent.resize(1000, 700)
        self._widgets.append(parent)
        with patch("app.components.gap_review_dialog.GapReviewThread.start", lambda self: None):
            dialog = GapReviewDialog("dummy.mp4", [], None, parent)
        self._widgets.append(dialog)
        self.addCleanup(lambda: dialog.done(0))

        self.assertIsInstance(dialog.table, TableWidget)
        self.assertIsInstance(dialog.show_empty, CheckBox)
        self.assertIsInstance(dialog.boost_audio, CheckBox)
        self.assertIsInstance(dialog.context_preview, CheckBox)
        self.assertIsInstance(dialog.apply, PushButton)
        self.assertIsInstance(dialog.apply_and_translate, PrimaryPushButton)

        primaries = dialog.findChildren(PrimaryPushButton)
        self.assertEqual(len(primaries), 1)
        self.assertIs(primaries[0], dialog.apply_and_translate)

        cues = [
            GapReviewCue(1000, 2500, "A", "B", reason="分歧", suggested="", tier=TIER_DISPUTED),
            GapReviewCue(4000, 5500, "C", "C", reason="一致", suggested="C", tier=TIER_AGREED),
            GapReviewCue(7000, 8000, "D", "", reason="低可信", suggested="", tier=TIER_LOW_CONFIDENCE),
        ]
        dialog._show_rows(cues)
        self.assertFalse(dialog.disputed_badge.isHidden())
        self.assertFalse(dialog.agreed_badge.isHidden())
        self.assertFalse(dialog.low_badge.isHidden())
        self.assertTrue(dialog.table.item(0, 1).font().fixedPitch())


class SubtitleWorkbenchDesignTests(_IsolatedUITestCase):
    def _make_workbench(self):
        widget = SubtitleInterface()
        self._widgets.append(widget)
        widget.model._data = {
            "1": {
                "start_time": 1000,
                "end_time": 2500,
                "original_subtitle": "おはよう",
                "translated_subtitle": "早安",
            },
            "2": {
                "start_time": 3000,
                "end_time": 5000,
                "original_subtitle": "前回持ってたの？",
                "corrected_text": "全巻持ってるの？",
                "translated_subtitle": "失礼了",
                "translation_note": "译文疑似串句",
            },
            "3": {
                "start_time": 6000,
                "end_time": 8000,
                "original_subtitle": "ちょっと待って",
                "translated_subtitle": "",
                "source_gap_id": "gap-3",
            },
        }
        widget.model.layoutChanged.emit()
        return widget

    def test_no_system_icons_custom_semantic_roles_monospace_timecodes_and_single_primary(self):
        widget = self._make_workbench()

        primaries = widget.findChildren(PrimaryPushButton)
        self.assertEqual(len(primaries), 1)
        self.assertIs(primaries[0], widget.start_button)
        self.assertIsInstance(widget.optimize_button, SoftToggleButton)
        self.assertIsInstance(widget.translate_button, SoftToggleButton)
        self.assertIsInstance(widget.subtitle_table.itemDelegate(), SubtitleTableDelegate)

        for r in range(3):
            for c in range(4):
                self.assertIsNone(widget.model.data(widget.model.index(r, c), Qt.DecorationRole))

        self.assertTrue(widget.model.data(widget.model.index(0, 0), Qt.FontRole).fixedPitch())
        self.assertTrue(widget.model.data(widget.model.index(0, 1), Qt.FontRole).fixedPitch())
        self.assertIsNotNone(widget.model.data(widget.model.index(0, 0), Qt.ForegroundRole))

        self.assertEqual(widget.model.data(widget.model.index(0, 0), ROLE_ROW_SEMANTIC), "")
        self.assertEqual(widget.model.data(widget.model.index(1, 0), ROLE_ROW_SEMANTIC), "warning")
        self.assertEqual(widget.model.data(widget.model.index(2, 0), ROLE_ROW_SEMANTIC), "success")
        self.assertEqual(widget.model.data(widget.model.index(1, 2), ROLE_CELL_BADGE), ("info", "校正"))
        self.assertEqual(widget.model.data(widget.model.index(1, 3), ROLE_CELL_BADGE), ("warning", "复核"))
        self.assertEqual(widget.model.data(widget.model.index(2, 3), ROLE_CELL_BADGE), ("success", "待译"))

    def test_untranslated_filter_tracks_first_and_last_translation_with_one_scan(self):
        widget = self._make_workbench()
        model = widget.model
        widget._set_review_filter("untranslated")
        with patch.object(model, "review_groups", wraps=model.review_groups) as scan:
            model.setData(model.index(0, 3), "")
            scan.assert_called_once()
            self.assertFalse(widget.subtitle_table.isRowHidden(0))
        model.setData(model.index(1, 3), " ")
        self.assertTrue(widget.subtitle_table.isRowHidden(0))
        self.assertFalse(widget.subtitle_table.isRowHidden(2))  # Untranslated gap.
        with patch.object(widget, "retranslate_selected_rows") as translate:
            widget.retranslate_untranslated_rows()
            translate.assert_called_once_with([2])
        model.setData(model.index(0, 3), "translated again")
        self.assertFalse(widget.subtitle_table.isRowHidden(1))

    def test_timing_edit_is_atomic_and_only_notifies_time_columns(self):
        widget = self._make_workbench()
        model = widget.model
        row = 1
        original = dict(model._data["2"])
        changes = []
        model.dataChanged.connect(lambda first, last, roles: changes.append(
            (first.row(), first.column(), last.row(), last.column())))
        with patch.object(model, "review_groups", wraps=model.review_groups) as scan:
            self.assertFalse(model.set_row_timing(row, -1, 4000))
            self.assertFalse(model.set_row_timing(row, 5000, 5000))
            self.assertFalse(model.set_row_timing(12, 0, 4000))
            self.assertFalse(model.setData(model.index(row, 0), "00:65:00.123"))
            self.assertEqual(model._data["2"], original)
            self.assertTrue(model.set_row_timing(row, 3000, 5000))
            self.assertEqual(changes, [])
            self.assertTrue(model.set_row_timing(row, 86_400_123, 86_405_000))
            self.assertEqual(model.index(row, 0).data(), "24:00:00.123")
            index = model.index(row, 1)
            widget.subtitle_table.setCurrentIndex(index)
            widget.subtitle_table.edit(index)
            editor = widget.subtitle_table.viewport().findChild(QLineEdit)
            self.assertIsNotNone(editor)
            editor.setText("24:00:06,789")
            widget._commit_subtitle_editor()
            scan.assert_not_called()
        self.assertEqual(changes, [(row, 0, row, 1)] * 2)
        self.assertEqual(model._data["2"], dict(original, start_time=86_400_123, end_time=86_406_789))

    @unittest.skipUnless(sys.platform == "win32", "Windows audio preview")
    def test_audition_cancel_replace_finish_and_cached_replay(self):
        widget = self._make_workbench()
        player = widget._audio_player
        states = []
        player.state_changed.connect(states.append)
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "clip.wav"
            with wave.open(str(media), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(32000 * 6))
            widget._audition_media_path = str(media)
            widget.subtitle_table.setCurrentIndex(widget.model.index(0, 2))
            # Use the bundled decoder and simulate device completion without a sound card.
            with patch.object(player, "_mci", return_value="stopped"):
                self.assertTrue(widget.audition_row())
                self.assertTrue(widget._stop_audition_shortcut.isEnabled())
                widget._stop_audition_shortcut.activated.emit()
                self.assertEqual(states, ["preparing", "idle"])
                self.assertTrue(widget.audition_row())
                widget.subtitle_table.setCurrentIndex(widget.model.index(1, 2))
                self.assertTrue(widget.audition_row())
                self.assertTrue(player._process.waitForFinished(5000))
                self.assertEqual(states[-3:], ["preparing", "preparing", "playing"])
                player._check_playback()
                self.assertFalse(widget._stop_audition_shortcut.isEnabled())
                self.assertEqual(widget.audition_button.text(), "试听")
                self.assertTrue(widget.audition_row())
                self.assertEqual(states[-2:], ["idle", "playing"])
                widget.model.set_row_timing(1, 3100, 4500)
                self.assertEqual(player.state, "idle")
                self.assertTrue(widget.audition_row())
                self.assertEqual(player.state, "preparing")
                player.stop()

    def test_keyboard_audition_discovers_sibling_media_and_respects_edit_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "clip.srt"
            mp4 = Path(tmp) / "clip.mp4"
            srt.write_text("1\n00:00:01,000 --> 00:00:02,500\nおはよう\n", encoding="utf-8")
            mp4.write_bytes(b"video")

            widget = self._make_workbench()
            widget.subtitle_path = str(srt)
            widget.subtitle_table.setCurrentIndex(widget.model.index(1, 2))

            with patch.object(widget._audio_player, "play_segment", return_value=True) as play_mock:
                space_evt = QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier)
                handled = widget.eventFilter(widget.subtitle_table, space_evt)
                self.assertTrue(handled)
                play_mock.assert_called_once_with(str(mp4), 3000, 5000, pad_ms=250)

                play_mock.reset_mock()
                with patch.object(widget.subtitle_table, "state", return_value=QAbstractItemView.EditingState):
                    handled_editing = widget.eventFilter(widget.subtitle_table, space_evt)
                    self.assertFalse(handled_editing)
                    play_mock.assert_not_called()

    def test_row_click_never_autoplays_and_audition_button_resolves_project_audio(self):
        from app.core.subtitle_media import remember_media
        widget = self._make_workbench()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            widget._audio_player, "play_segment", return_value=True
        ) as play, patch.object(widget._audio_player, "prepare"), patch(
            "app.view.subtitle_interface.QFileDialog.getOpenFileName", side_effect=AssertionError("unexpected picker")
        ), patch("app.core.subtitle_media.MEDIA_LINKS_PATH", Path(tmp) / "associations.ini"):
            media = Path(tmp) / "example.mp4"
            media.touch()
            sub = Path(tmp) / "work-dir/example/subtitle/【原始字幕】example-ASR-ja.srt"
            sub.parent.mkdir(parents=True)
            widget.subtitle_path = str(sub)
            # Clicking subtitle table content must NEVER auto-play audio
            widget.subtitle_table.setCurrentIndex(widget.model.index(1, 2))
            widget.subtitle_table.clicked.emit(widget.model.index(1, 2))
            play.assert_not_called()
            # Explicit 试听 button plays the selected row and resolves sibling audio
            widget.audition_button.click()
            play.assert_called_once_with(str(media), 3000, 5000, pad_ms=250)
            other = Path(tmp) / "elsewhere.wav"
            media.rename(other)
            widget.subtitle_table.setCurrentIndex(widget.model.index(0, 2))
            widget.audition_button.click()
            self.assertEqual(play.call_count, 1)
            self.assertIn("关联原音视频", widget.shortcut_hint_label.text())
            remember_media(sub, other)
            widget.audition_button.click()
            play.assert_called_with(str(other), 1000, 2500, pad_ms=250)


class HomeAndSettingsRedesignTests(_IsolatedUITestCase):
    def test_preset_refresh_releases_replaced_menus(self):
        home = TaskCreationInterface()
        self._widgets.append(home)
        buttons = (home.asr_preset_button, home.llm_service_button, home.translate_quick_button)
        old_menus = []
        for _ in range(3):
            old_menus.extend(button.menu() for button in buttons)
            home._refresh_preset_bar()
        for menu in old_menus:
            if not sip.isdeleted(menu):
                self.app.sendPostedEvents(menu, QEvent.DeferredDelete)
            self.assertTrue(sip.isdeleted(menu))
        for button in buttons:
            self.assertTrue(button.menu().menuActions())

    def test_api_key_eye_toggles_on_click_and_resets_on_service_switch(self):
        cfg.set(cfg.llm_service, LLMServiceEnum.GEMINI, save=False)
        settings = SettingInterface()
        self._widgets.append(settings)
        settings.setAttribute(Qt.WA_DontShowOnScreen, True)
        settings.show()
        self.app.processEvents()
        card = settings.llm_service_configs[LLMServiceEnum.GEMINI]["api_key"]
        field = card.lineEdit
        field.setText("test-key")
        button = field.viewButton
        self.assertTrue(button.isVisible())
        self.assertEqual(field.echoMode(), QLineEdit.Password)
        for mode in (QLineEdit.Normal, QLineEdit.Password):
            for event, buttons in ((QEvent.MouseButtonPress, Qt.LeftButton),
                                   (QEvent.MouseButtonRelease, Qt.NoButton)):
                self.app.sendEvent(button, QMouseEvent(
                    event, button.rect().center(), Qt.LeftButton, buttons, Qt.NoModifier
                ))
            self.app.processEvents()
            self.assertEqual(field.echoMode(), mode)
            self.assertEqual(field.text(), "test-key")

        button.click()
        settings.llmServiceCard.comboBox.setCurrentText(LLMServiceEnum.OPENAI.value)
        settings.llmServiceCard.comboBox.setCurrentText(LLMServiceEnum.GEMINI.value)
        self.assertEqual(field.echoMode(), QLineEdit.Password)
        self.assertFalse(button.isChecked())

    def test_home_preset_quick_bar_and_recent_tasks_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            recent_file = Path(tmp) / "recent_tasks.json"
            vid = Path(tmp) / "demo.mp4"
            aud = Path(tmp) / "voice.wav"
            vid.write_bytes(b"mp4")
            aud.write_bytes(b"wav")

            model = Path(tmp) / "faster-whisper-large-v3-turbo"
            model.mkdir()
            (model / "model.bin").touch()
            with (patch("app.view.task_creation_interface.RECENT_TASKS_PATH", recent_file),
                  patch("app.components.FasterWhisperSettingWidget.MODEL_PATH", Path(tmp))):
                home = TaskCreationInterface()
                self._widgets.append(home)

                primaries = home.findChildren(PrimaryPushButton)
                self.assertEqual(len(primaries), 1)
                self.assertIs(primaries[0], home.start_button)
                self.assertTrue(home.recent_section.isHidden())

                home.select_asr_preset("轻声对白")
                self.assertEqual(cfg.transcribe_model.value, TranscribeModelEnum.FASTER_WHISPER)
                self.assertEqual(cfg.faster_whisper_preset.value, "轻声对白")
                self.assertIn("轻声对白", home.asr_preset_button.text())

                home.select_llm_service(LLMServiceEnum.DEEPSEEK)
                self.assertEqual(cfg.llm_service.value, LLMServiceEnum.DEEPSEEK)
                self.assertIn(LLMServiceEnum.DEEPSEEK.value, home.llm_service_button.text())

                home.record_recent_task(str(vid))
                home.record_recent_task(str(aud))
                home.record_recent_task(str(vid))
                self.assertFalse(home.recent_section.isHidden())
                self.assertEqual([e["path"] for e in home._recent_entries], [str(vid), str(aud)])

                home._on_recent_selected(str(aud))
                self.assertEqual(home.search_input.text(), str(aud))

                home.remove_recent_task(str(vid))
                self.assertEqual([e["path"] for e in home._recent_entries], [str(aud)])

                home.clear_recent_tasks()
                self.assertTrue(home.recent_section.isHidden())

    def test_settings_folds_low_frequency_cards_into_expand_groups_and_drops_about_primaries(self):
        settings = SettingInterface()
        self._widgets.append(settings)

        expand_cards = (
            settings.translateAdvancedCard,
            settings.subtitleOptimizeAdvancedCard,
            settings.subtitleAdvancedCard,
            settings.displayAdvancedCard,
        )
        for card in expand_cards:
            self.assertIsInstance(card, ExpandGroupSettingCard)
            self.assertFalse(card.isExpand)

        self.assertEqual(settings.findChildren(PrimaryPushSettingCard), [])

        cfg.set(cfg.translator_service, TranslatorServiceEnum.OPENAI, save=False)
        self.assertIn("批处理", settings.translateAdvancedCard.card.contentLabel.text())
        cfg.set(cfg.translator_service, TranslatorServiceEnum.DEEPLX, save=False)
        self.assertIn("DeepLx", settings.translateAdvancedCard.card.contentLabel.text())

        # Expand and collapse every folded card and verify it collapses cleanly to exact header height
        settings.setAttribute(Qt.WA_DontShowOnScreen, True)
        settings.resize(960, 760)
        settings.show()
        cfg.set(cfg.translator_service, TranslatorServiceEnum.OPENAI, save=False)

        def wait_ms(ms: int):
            loop = QEventLoop()
            QTimer.singleShot(ms, loop.quit)
            loop.exec_()

        # Theme dropdown switching must apply matching light/dark QSS immediately (never off-by-one)
        from qfluentwidgets import isDarkTheme
        settings.themeCard.comboBox.setCurrentText("深色")
        self.app.processEvents()
        self.assertTrue(isDarkTheme())
        self.assertIn("white", settings.personalGroup.styleSheet().lower())

        settings.themeCard.comboBox.setCurrentText("浅色")
        self.app.processEvents()
        self.assertFalse(isDarkTheme())
        self.assertIn("black", settings.personalGroup.styleSheet().lower())

        def wait_expand_done(card_widget, timeout_ms: int = 1200):
            ani = getattr(card_widget, "expandAni", None)
            if ani is not None and ani.state() == ani.Running:
                loop = QEventLoop()
                ani.finished.connect(loop.quit)
                QTimer.singleShot(timeout_ms, loop.quit)
                loop.exec_()
                try:
                    ani.finished.disconnect(loop.quit)
                except TypeError:
                    pass
                self.app.processEvents()
            else:
                wait_ms(260)

        for card in expand_cards:
            header_h = card.card.height()
            self.assertEqual(card.height(), header_h)
            card.setExpand(True)
            wait_expand_done(card)
            self.assertTrue(card.isExpand)
            self.assertEqual(card.height(), header_h + card._content_height())
            card.setExpand(False)
            wait_expand_done(card)
            self.assertFalse(card.isExpand)
            self.assertEqual(card.height(), header_h)

    def test_transcription_page_is_compact_without_redundant_toolbar_and_single_primary(self):
        page = TranscriptionInterface()
        self._widgets.append(page)

        # Engine selector lives in page header; no separate CommandBar row
        self.assertFalse(hasattr(page, "command_bar"))
        self.assertIs(page.model_button.parent(), page.page_header)

        # Compact media bar idle height (< 90px) and expands only during active progress
        self.assertLessEqual(page.video_info_card.height(), 86)
        self.assertFalse(page.video_info_card.empty_hint_label.isHidden())
        self.assertTrue(page.video_info_card.resolution_info.isHidden())

        page.video_info_card.on_transcript_progress(25, "语音识别")
        self.assertGreater(page.video_info_card.height(), 90)
        page.video_info_card.reset_ui()
        self.assertLessEqual(page.video_info_card.height(), 86)

        # Strictly 1 solid PrimaryPushButton on the screen
        primaries = page.findChildren(PrimaryPushButton)
        self.assertEqual(len(primaries), 1)
        self.assertIs(primaries[0], page.video_info_card.start_button)


if __name__ == "__main__":
    unittest.main()
