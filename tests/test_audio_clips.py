from array import array
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import wave

from app.core.bk_asr.audio_clips import extract_pcm16_clip, read_pcm16, resolve_project_audio, write_pcm16
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.vocal_separator import SEPARATOR_VERSION, _stamp
from app.core.subtitle_processor.agent_review.packer import export_agent_review_pack
from app.core.subtitle_processor.translation_state import compute_media_fingerprint


class AudioClipTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))
        self.media = self.root / "mix.wav"
        self.sub = self.root / "project" / "subtitle" / "mix.raw.srt"
        self.audio = self.sub.parent.parent / "audio"
        self.audio.mkdir(parents=True)
        write_pcm16(self.media, array("h", [12000]) * 32000)

    def make_dialogue_track(self):
        track = self.audio / "dialogue_16k.wav"
        write_pcm16(track, array("h", [15000]) * 32000)
        (self.audio / "tracks.json").write_text(json.dumps({
            "media_fingerprint": compute_media_fingerprint(str(self.media)),
            "separator": SEPARATOR_VERSION,
            "dialogue_stamp": _stamp(track),
        }), encoding="utf-8")
        return track

    def test_slice_matches_source_sample_boundaries_without_ffmpeg(self):
        samples = array("h", range(16000))
        write_pcm16(self.media, samples)
        output = self.root / "clip.wav"
        run = Mock()
        extract_pcm16_clip(self.media, 123, 456, output, runner=run)
        run.assert_not_called()
        with wave.open(str(output), "rb") as clip:
            self.assertEqual(read_pcm16(clip), samples[123 * 16:456 * 16])

    def test_track_resolution_preserves_legacy_media_and_checks_fingerprint(self):
        self.assertEqual(resolve_project_audio(self.sub, self.media).audio_track, "original")
        track = self.make_dialogue_track()
        self.assertEqual(resolve_project_audio(self.sub, self.media).path, str(track))
        self.assertEqual(resolve_project_audio(self.sub, self.media, prefer_dialogue=False).path, str(self.media))
        write_pcm16(self.media, array("h", [16500]) * 32000)
        self.assertEqual(resolve_project_audio(self.sub, self.media).audio_track, "original")

    def test_agent_pack_keeps_original_identity_but_exports_dialogue_audio(self):
        self.make_dialogue_track()
        model = {"1": {"segment_id": "one", "start_time": 250, "end_time": 900,
                       "original_subtitle": "発音", "translated_subtitle": "读音"},
                 "2": {"segment_id": "two", "start_time": 1000, "end_time": 1800,
                       "original_subtitle": "確認", "translated_subtitle": "确认"}}
        pack = export_agent_review_pack(model, [], subtitle_path=str(self.sub), media_path=str(self.media),
                                        selected_rows=[0, 1], pack_dir=self.root / "agent", boost_audio=False)
        manifest = json.loads(pack.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["media_path"], str(self.media))
        self.assertEqual(manifest["audio_track"], "bs_roformer")
        audio = pack.pack_dir / manifest["items"][0]["audio_clip"]
        with wave.open(str(audio), "rb") as clip:
            self.assertEqual(max(read_pcm16(clip)), 15000)

    def test_boost_audio_uses_speechnorm_even_for_dialogue_track(self):
        track = self.make_dialogue_track()
        output = self.root / "boosted.wav"
        run = Mock()
        extract_pcm16_clip(track, 100, 900, output, boost_audio=True, runner=run)
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertIn("-af", cmd)
        self.assertTrue(any("speechnorm" in arg for arg in cmd))

    def test_loaded_relisten_candidates_expire_when_dialogue_appears(self):
        from tests.qt_test_support import application  # noqa: F401 - initialize Qt
        from app.core.bk_asr.row_retranscriber import MultiPassRowResult
        from app.core.subtitle_workspace import SubtitleWorkspace
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        workspace = SubtitleWorkspace()
        workspace.subtitle_path = str(self.sub)
        workspace.audition_media_path = str(self.media)
        view = SubtitleReviewInterface(workspace=workspace)
        self.addCleanup(view.deleteLater)
        view.model._data = {"1": {"start_time": 100, "end_time": 900, "original_subtitle": "確認"}}
        candidate = MultiPassRowResult(0, "1", 100, 900, "確認", decode_succeeded=True)
        self.assertEqual(view.project_service.save_relisten_results([candidate], media_path=str(self.media)), 1)
        view._reload_persisted_relisten_cache(refresh_inspector=False)
        self.assertIsNotNone(view._resolve_multipass_for_row(0))
        self.make_dialogue_track()
        self.assertFalse(view._has_multipass_cache(0))
        self.assertIsNone(view._resolve_multipass_for_row(0))

    def test_relisten_dialog_rejects_results_after_track_change(self):
        from unittest.mock import patch
        from tests.qt_test_support import application  # noqa: F401 - initialize Qt
        from app.core.bk_asr.row_retranscriber import MultiPassRowResult
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        self.sub.parent.mkdir(parents=True)
        self.sub.write_text("1\n00:00:00,100 --> 00:00:00,900\n確認\n", encoding="utf-8")
        view = SubtitleReviewInterface()
        self.addCleanup(view.deleteLater)
        self.assertTrue(view.load_subtitle_file(str(self.sub), video_path=str(self.media)))
        result = MultiPassRowResult(0, "1", 100, 900, "確認", decode_succeeded=True)
        with (
            patch("app.components.row_retranscribe_dialog.RowRetranscribeDialog") as dialog,
            patch("app.components.review_dialog_coordinator.InfoBar.warning"),
            patch.object(view.project_service, "save_relisten_results") as save,
            patch.object(view.workspace.edit_service, "apply_retranscribed_rows") as apply,
        ):
            def finish_after_track_change():
                self.make_dialogue_track()
                dialog.call_args.kwargs["on_results_ready"]([result], "multipass")
                return True

            dialog.return_value.exec_.side_effect = finish_after_track_change
            dialog.return_value.selected_replacements.return_value = [{"row_index": 0, "text": "旧候補"}]
            outcome = view.dialog_coordinator.open_row_retranscribe_dialog([0])
            self.assertTrue(outcome.stale_rejected)
            save.assert_not_called()
            apply.assert_not_called()

    def test_row_retranscribe_dialog_can_toggle_original_audio_for_preview(self):
        from unittest.mock import patch
        from tests.qt_test_support import application as qt_application
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        from app.core.bk_asr.row_retranscriber import RowRetranscribeResult

        app = qt_application
        track = self.make_dialogue_track()
        with patch.object(RowRetranscribeDialog, "_start_worker", lambda self, force=False: None):
            dialog = RowRetranscribeDialog(
                str(track),
                [(0, "1", 100, 900, "旧文")],
                None,
                None,
                original_media_path=str(self.media),
            )
            self.addCleanup(dialog.deleteLater)
            self.assertFalse(dialog.original_audio.isHidden())
            dialog.results = [RowRetranscribeResult(0, "1", 100, 900, "旧文")]
            dialog.table.setRowCount(1)
            from PyQt5.QtWidgets import QTableWidgetItem
            dialog.table.setItem(0, 0, QTableWidgetItem(""))
            dialog.table.setCurrentCell(0, 0)
            dialog.table.selectRow(0)
            with patch.object(dialog.audio_player, "play_segment") as play:
                dialog._listen_selected()
                self.assertEqual(play.call_args.args[0], str(track))
                dialog.original_audio.setChecked(True)
                dialog._listen_selected()
                self.assertEqual(play.call_args.args[0], str(self.media))
            app.processEvents()

    def test_audio_segment_player_runs_speechnorm_when_boosted_on_dialogue_track(self):
        from unittest.mock import patch
        from tests.qt_test_support import application as qt_application
        from app.components.audio_segment_player import AudioSegmentPlayer

        _ = qt_application
        track = self.make_dialogue_track()
        player = AudioSegmentPlayer()
        self.addCleanup(player.cleanup)
        with patch.object(player._process, "start") as start_proc, \
                patch.object(player, "_play_wav") as play_wav:
            player.play_segment(str(track), 100, 900, pad_ms=0, boost_audio=True)
            play_wav.assert_not_called()
            start_proc.assert_called_once()
            args = start_proc.call_args.args[1]
            self.assertIn("-af", args)
            self.assertTrue(any("speechnorm" in item for item in args))

    def test_shared_audition_controller_syncs_original_audio_checkbox_between_review_views(self):
        from unittest.mock import patch
        from tests.qt_test_support import application as qt_application
        from app.components.audition_controller import AuditionController
        from app.core.bk_asr.row_retranscriber import MultiPassRowResult
        from app.core.subtitle_workspace import SubtitleWorkspace
        from app.view.asr_review_interface import ASRReviewInterface
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        app = qt_application
        self.sub.parent.mkdir(parents=True, exist_ok=True)
        self.sub.write_text("1\n00:00:00,100 --> 00:00:00,900\nテスト\n", encoding="utf-8")

        workspace = SubtitleWorkspace()
        controller = AuditionController(workspace)
        asr_view = ASRReviewInterface(workspace=workspace, audition_controller=controller)
        sub_view = SubtitleReviewInterface(workspace=workspace, audition_controller=controller)
        self.addCleanup(controller.player.cleanup)
        self.addCleanup(asr_view.deleteLater)
        self.addCleanup(sub_view.deleteLater)

        # Without dialogue track -> hidden in both views
        workspace.subtitle_path = str(self.sub)
        workspace.audition_media_path = str(self.media)
        asr_view._sync_original_audio_checkbox()
        sub_view._sync_original_audio_checkbox()
        self.assertTrue(asr_view.original_audio_checkbox.isHidden())
        self.assertTrue(sub_view.original_audio_checkbox.isHidden())

        # With dialogue track -> shown and bidirectionally synced across views
        self.make_dialogue_track()
        asr_view._sync_original_audio_checkbox()
        sub_view._sync_original_audio_checkbox()
        self.assertFalse(asr_view.original_audio_checkbox.isHidden())
        self.assertFalse(sub_view.original_audio_checkbox.isHidden())
        sub_view.original_audio_checkbox.setChecked(True)
        self.assertTrue(controller.use_original_audio)
        self.assertTrue(asr_view.original_audio_checkbox.isChecked())
        asr_view.original_audio_checkbox.setChecked(False)
        self.assertFalse(controller.use_original_audio)
        self.assertFalse(sub_view.original_audio_checkbox.isChecked())

        # Single-row multipass save passes the captured audio_signature
        expected_sig = sub_view.project_service.relisten_audio_signature(str(self.media))
        sub_view.model._data = {
            "1": {"start_time": 100, "end_time": 900, "original_subtitle": "テスト", "translated_subtitle": ""}
        }
        key = sub_view._multipass_key(0)
        sub_view._multipass_target = (0, key)
        sub_view._multipass_audio_signature = expected_sig
        mp = MultiPassRowResult(0, "1", 100, 900, "テスト", decode_succeeded=True)
        with patch.object(sub_view, "_is_current_operation", return_value=True), \
                patch.object(sub_view, "_finish_local_worker", return_value=True), \
                patch.object(sub_view, "_update_inspector"), \
                patch.object(sub_view.project_service, "save_relisten_results") as save_relisten:
            sub_view._on_multipass_finished([mp])
            save_relisten.assert_called_once()
            self.assertEqual(save_relisten.call_args.kwargs["audio_signature"], expected_sig)
        app.processEvents()
