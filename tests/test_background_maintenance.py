"""Offline lifecycle, cancellation and retention regressions."""
import errno
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil

import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QSettings
from PyQt5.QtWidgets import QWidget

from app.components.agent_review_dialog import AgentReviewConfigDialog
from app.components.FasterWhisperSettingWidget import FasterWhisperDownloadDialog, UnzipThread
from app.components.WhisperCppSettingWidget import WhisperCppDownloadDialog
from app.core.storage.cache_manager import CacheManager
from app.core.storage.database import DatabaseManager
from app.core.storage.models import ASRCache, Base
from app.core.storage.review_cleanup import _prune_agent_audio, cleanup_review_files, missing_local_file
from app.core.subtitle_media import prune_stale_links, remember_path_link
from app.core.utils.cancellation import TaskCancelled, check_cancelled, current_cancel_event
from app.thread.file_download_thread import FileDownloadThread
from app.thread.modelscope_download_thread import ModelscopeDownloadThread
from app.thread.video_info_thread import VideoInfoThread, _thumbnail_path
from app.view.main_window import MainWindow


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def wait_for(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            application.processEvents()
            time.sleep(.005)
        self.assertTrue(condition())

    def test_pool_shared_across_concurrent_clients_and_close_is_local(self):
        with patch.object(Base.metadata, "create_all", wraps=Base.metadata.create_all) as create:
            with ThreadPoolExecutor(max_workers=6) as executor:
                clients = list(executor.map(CacheManager, [self.root, self.root / "sub" / ".."] * 6))
            db = DatabaseManager(self.root)
            self.assertEqual(create.call_count, 1)
            self.assertTrue(all(c.db_manager._engine is db._engine for c in clients))
            with db.get_session() as session:
                clients[0].db_manager.close()
                self.assertEqual(session.query(ASRCache).count(), 0)
            clients[0].set_asr_result("a", "b", {"ok": True})
            self.assertEqual(clients[1].get_asr_result("a", "b"), {"ok": True})
            self.assertEqual(create.call_count, 1)
            for client in clients:
                client.db_manager.close()
            db.close()

    def test_asr_uses_last_write_and_prunes_only_matching_evidence(self):
        cache = CacheManager(self.root)
        self.addCleanup(cache.db_manager.close)
        old = datetime.utcnow() - timedelta(days=95)
        for engine in ("old", "updated", "recent"):
            cache.set_asr_result("key", engine, {"text": "abc"})
            cache.set_asr_evidence("key", engine, {"words": [1]})
        with cache.db_manager.get_session() as session:
            for row in session.query(ASRCache):
                row.created_at = old
                row.updated_at = old if row.asr_type == "old" else datetime.utcnow() - timedelta(days=60)
        cache.set_asr_result("key", "updated", {"text": "new"})
        cache.cleanup_old_cache()
        self.assertIsNone(cache.get_asr_result("key", "old"))
        self.assertIsNone(cache.get_asr_evidence("key", "old"))
        self.assertEqual(cache.get_asr_evidence_stats()["row_count"], 2)
        self.assertEqual(cache.get_asr_result("key", "updated"), {"text": "new"})
        self.assertEqual((self.root / "cache.db-wal").stat().st_size, 0)

    def test_download_drains_stderr_and_replaces_existing_target(self):
        target = self.root / "engine.exe"
        target.write_bytes(b"previous")
        body = "import sys,pathlib;sys.stderr.write('warning\\n'*25000);pathlib.Path(sys.argv[1]).write_bytes(b'new')"
        def command(url, temp_dir, filename):
            return [sys.executable, "-B", "-c", body, str(temp_dir / filename)]
        with patch("app.thread.file_download_thread.CACHE_PATH", self.root), patch(
                "app.thread.file_download_thread._build_aria2c_command", command):
            worker = FileDownloadThread("offline", target)
            worker.start()
            if not worker.wait(7000):
                worker.stop()
                worker.wait(5000)
                self.fail("subprocess output was not drained")
            self.assertTrue(worker.completed, worker.failure)
            self.assertEqual(target.read_bytes(), b"new")
            application.processEvents()

    def test_wait_timeout_preserves_original_failure_and_closes_pipe(self):
        worker = FileDownloadThread("offline", self.root / "target")
        for cause in (TaskCancelled("cancelled"), ValueError("malformed progress")):
            with self.subTest(cause=cause):
                process = Mock(stdout=io.StringIO("progress\n"))
                process.poll.return_value = None
                process.wait.side_effect = subprocess.TimeoutExpired("aria2c", 5)
                with patch("app.thread.file_download_thread.start_process", return_value=process), patch(
                        "app.thread.file_download_thread.kill_process"), self.assertRaises(type(cause)) as caught:
                    worker.stream(["aria2c"], Mock(side_effect=cause))
                self.assertIs(caught.exception, cause)
                process.wait.assert_called_once_with(timeout=5)
                self.assertTrue(process.stdout.closed)

    def test_7z_failure_includes_bounded_diagnostics(self):
        process = Mock(stdout=io.StringIO("preamble\n" + "progress\n" * 12 + "ERROR: Data Error\n"))
        process.poll.return_value = 2
        worker = UnzipThread("broken.7z", self.root / "install")
        with patch("app.thread.file_download_thread.start_process", return_value=process) as start:
            worker.run()
        self.assertEqual(start.call_args.kwargs["stderr"], subprocess.STDOUT)
        self.assertIn("7-Zip 解压失败", worker.failure)
        self.assertIn("ERROR: Data Error", worker.failure)
        self.assertNotIn("preamble", worker.failure)
        self.assertFalse(worker.completed)
        self.assertTrue(process.stdout.closed)

    def test_cancel_silent_process_never_publishes_or_reports_error(self):
        target = self.root / "model.bin"
        target.write_bytes(b"previous")
        marker = self.root / "started"
        child = ("import pathlib,time,sys,subprocess; "
                 "p=subprocess.Popen([sys.executable, '-B', '-c', 'import time;time.sleep(15)']); "
                 "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(15)")
        command = [sys.executable, "-B", "-c", child, str(marker)]
        errors, cancelled = [], []
        with patch("app.thread.file_download_thread.CACHE_PATH", self.root), patch(
                "app.thread.file_download_thread._build_aria2c_command", return_value=command):
            worker = FileDownloadThread("offline", target)
            worker.error.connect(errors.append)
            worker.cancelled.connect(lambda: cancelled.append(True))
            worker.start()
            try:
                self.wait_for(lambda: marker.exists() and marker.stat().st_size > 0)
            finally:
                worker.stop()
                self.assertTrue(worker.wait(5000))
            self.wait_for(lambda: bool(cancelled))
            self.wait_for(lambda: not psutil.pid_exists(int(marker.read_text())))
            self.assertFalse(errors or worker.completed)
            self.assertEqual(target.read_bytes(), b"previous")

    def test_modelscope_error_is_not_success_or_a_global_stream_change(self):
        before = sys.stdout, sys.stderr
        worker = ModelscopeDownloadThread("offline/id", self.root)
        errors = []
        worker.error.connect(errors.append)
        def fail(command, callback):
            self.assertEqual((sys.stdout, sys.stderr), before)
            callback("Downloading [model.bin]: 22%|")
            raise RuntimeError("offline")
        with patch.object(worker, "stream", fail):
            worker.run()
        self.assertEqual(errors, ["offline"])
        self.assertFalse(worker.completed)
        self.assertEqual((sys.stdout, sys.stderr), before)

    def test_closing_each_dialog_stops_worker_without_late_success(self):
        parent = QWidget()
        self.addCleanup(parent.close)
        for dialog_type, worker in (
            (WhisperCppDownloadDialog, FileDownloadThread("offline", self.root / "a")),
            (FasterWhisperDownloadDialog, ModelscopeDownloadThread("offline", self.root)),
            (FasterWhisperDownloadDialog, UnzipThread("offline", self.root / "candidate")),
        ):
            dialog = dialog_type(parent)
            entered = threading.Event()
            callbacks = []
            def wait_for_cancel():
                entered.set()
                current_cancel_event().wait(4)
                check_cancelled()
            with patch.object(worker, "execute", wait_for_cancel):
                dialog._start_worker(worker, None, lambda: callbacks.append("success"), callbacks.append)
                self.assertTrue(entered.wait(2))
                self.assertTrue(dialog_type.is_downloading)
                dialog.reject()
                self.assertTrue(worker.cancel_token.event.is_set())
                self.assertTrue(worker.wait(2000))
                self.wait_for(lambda: not dialog_type.is_downloading)
                self.assertFalse(callbacks)

    def test_failed_download_unlocks_and_can_retry_from_model_table(self):
        parent = QWidget()
        self.addCleanup(parent.close)
        with patch("app.components.WhisperCppSettingWidget.MODEL_PATH", self.root), patch(
                "app.components.WhisperCppSettingWidget.InfoBar") as bar, patch.object(
                FileDownloadThread, "execute", side_effect=[RuntimeError("offline"), None]):
            dialog = WhisperCppDownloadDialog(parent)
            dialog._download_model(0)
            failed = dialog._active_worker
            self.wait_for(lambda: dialog._active_worker is None)
            application.sendPostedEvents(None, QEvent.DeferredDelete)
            self.assertTrue(sip.isdeleted(failed))
            connections = dialog.receivers(dialog.destroyed)
            bar.error.assert_called_once()
            bar.success.assert_not_called()
            self.assertFalse(dialog.is_downloading)
            self.assertEqual(dialog.model_table.item(0, 2).text(), "未下载")
            dialog._download_model(0)
            completed = dialog._active_worker
            self.wait_for(lambda: dialog._active_worker is None)
            application.sendPostedEvents(None, QEvent.DeferredDelete)
            self.assertTrue(sip.isdeleted(completed))
            self.assertEqual(dialog.receivers(dialog.destroyed), connections)
            bar.success.assert_called_once()
            self.assertEqual(dialog.model_table.item(0, 2).text(), "已下载")

    def test_cancelled_extraction_does_not_publish_partial_installation(self):
        target = self.root / "install"
        worker = UnzipThread("test.7z", target)
        def extract(staging):
            staging.mkdir()
            (staging / "part").touch()
            worker.stop()
        with patch.object(worker, "_extract_and_validate", extract):
            worker.run()
        self.assertFalse(worker.completed)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cross_volume_publish_only_replaces_after_copy(self):
        target = self.root / "engine.exe"
        target.write_bytes(b"previous")
        worker = FileDownloadThread("offline", target)
        replace_file = os.replace
        def replace(src, dst):
            self.assertEqual(target.read_bytes(), b"previous")
            if Path(src).parent.name == "aria2c_download_cache":
                raise OSError(errno.EXDEV, "different volume")
            replace_file(src, dst)
        def stream(*_):
            (self.root / "aria2c_download_cache" / target.name).write_bytes(b"new")
        with patch("app.thread.file_download_thread.CACHE_PATH", self.root), patch.object(
                worker, "stream", stream), patch("os.replace", replace):
            worker.run()
        self.assertTrue(worker.completed, worker.failure)
        self.assertEqual(target.read_bytes(), b"new")

    def test_cli_detect_and_selected_probe_are_background_and_cancellable(self):
        main_thread = threading.get_ident()
        ids = []
        entered = threading.Event()
        def detect():
            ids.append(threading.get_ident())
            return {}
        def probe(*args, **kwargs):
            ids.append(threading.get_ident())
            entered.set()
            current_cancel_event().wait(4)
            check_cancelled()
        with patch("app.components.agent_review_dialog.detect_available_agent_clis", detect), patch(
                "app.components.agent_review_dialog.probe_agent_cli", probe):
            dialog = AgentReviewConfigDialog()
            self.assertFalse(dialog.refresh_detect_btn.isEnabled())
            self.wait_for(dialog.test_cli_btn.isEnabled)
            dialog.test_cli_btn.click()
            thread = dialog._probe_thread
            self.assertTrue(entered.wait(2))
            dialog.reject()
            self.assertTrue(thread.wait(2000))
            application.processEvents()
            self.assertIsNone(dialog._probe_thread)
            self.assertEqual(len(ids), 2)
            self.assertNotIn(main_thread, ids)

    def test_finished_probes_are_deleted_while_dialog_stays_open(self):
        with patch("app.components.agent_review_dialog.detect_available_agent_clis", return_value={}), patch(
                "app.components.agent_review_dialog.probe_agent_cli", return_value=(True, "ready")):
            dialog = AgentReviewConfigDialog()
            self.addCleanup(dialog.close)
            workers, connections = [], []
            for action in (None, dialog._refresh_cli_status, dialog._probe_selected_backend):
                if action:
                    action()
                workers.append(dialog._probe_thread)
                self.wait_for(lambda: dialog._probe_thread is None)
                application.sendPostedEvents(None, QEvent.DeferredDelete)
                self.assertTrue(sip.isdeleted(workers[-1]))
                connections.append(dialog.receivers(dialog.destroyed))
                self.assertTrue(dialog.test_cli_btn.isEnabled())
            self.assertEqual(len(set(connections)), 1)
            self.assertIn("ready", dialog.probe_result_label.text())

    def test_stream_metadata_stays_on_one_line_and_cover_is_not_video(self):
        src = self.root / "a.mp4"
        other = self.root / "other" / src.name
        other.parent.mkdir()
        for p in (src, other):
            p.touch()
        self.assertNotEqual(_thumbnail_path(src), _thumbnail_path(other))
        worker = VideoInfoThread(src)
        info = SimpleNamespace(stderr="Stream #0:0: Video: mjpeg, yuv420p, 400x400 (attached pic)\n"
                                      "Stream #0:1(eng): Audio: aac, 48000 Hz, stereo\n")
        with patch("app.thread.video_info_thread.run_process", return_value=info), patch.object(
                worker, "_extract_thumbnail", return_value=True) as extract:
            audio = worker._get_video_info("old.jpg")
            self.assertEqual((audio.thumbnail_path, audio.width, audio.audio_sampling_rate), ("", 0, 48000))
            extract.assert_not_called()
            info.stderr += ("Stream #0:2[0x1](und): Video: h264 (High), yuv420p, 1280x720 [SAR 1:1]\n"
                            "Stream #0:3: Video: hevc, 3840x2160, 24 fps\n")
            video = worker._get_video_info("new.jpg")
            self.assertEqual((video.width, video.height, video.fps, video.video_codec), (1280, 720, 0, "h264"))
            self.assertEqual(extract.call_args.args[-1], "0:2")

    def test_managed_audio_quota_skips_manual_and_unfinished_packs(self):
        def pack(key, age, managed=True, finished=True):
            project = key * 64
            batch = self.root / project / ("batch-20261221-100000-000000-" + key * 32)
            (batch / "clips").mkdir(parents=True)
            (batch / "manifest.json").write_text(json.dumps({
                "project_id": project, "batch_id": key * 32, "cli_run": managed}))
            if finished:
                (batch / ".finished").touch()
                os.utime(batch / ".finished", (age, age))
            wav = batch / "clips" / "001_row.wav"
            wav.write_bytes(b"audio")
            os.utime(wav, (age, age))
            return wav
        expired, over, new = pack("a", 1), pack("b", 3), pack("c", 5)
        manual, active = pack("d", 1, False), pack("e", 1, finished=False)
        _prune_agent_audio(self.root, cutoff=2, max_bytes=5)
        self.assertFalse(expired.exists() or over.exists())
        self.assertTrue(new.exists() and manual.exists() and active.exists())
        self.assertTrue((expired.parent.parent / "manifest.json").exists())

    @unittest.skipUnless(os.name == "nt", "Win32 MAX_PATH")
    def test_long_path_cannot_be_mistaken_for_deleted_source(self):
        path = self.root / ("a" * 120) / ("b" * 120) / "movie.mp4"
        extended = Path("\\\\?\\" + str(path))
        extended.parent.mkdir(parents=True)
        self.addCleanup(extended.parent.rmdir)
        extended.touch()
        self.addCleanup(extended.unlink)
        self.assertTrue(extended.is_file())
        self.assertFalse(missing_local_file(path))

    def test_only_proven_old_orphans_and_generated_thumbnails_removed(self):
        folder = self.root / "translation_states" / "review_drafts"
        folder.mkdir(parents=True)
        paths = []
        for name in ("missing", "live", "state", "legacy"):
            src = self.root / (name + ".srt")
            if name == "live":
                src.touch()
            state = name + ".json"
            if name == "state":
                (folder.parent / state).touch()
            key = hashlib.sha256(os.fsencode(os.path.normcase(str(src)))).hexdigest()[:20]
            draft = folder / (key + "-" + "a" * 20 + ".json")
            data = {"version": 1}
            if name != "legacy":
                data.update(source_path=str(src), state_file=state)
            draft.write_text(json.dumps(data))
            os.utime(draft, (1, 1))
            paths.append(draft)
        thumb = self.root / "thumbnails" / ("f" * 64 + ".jpg")
        thumb.parent.mkdir()
        thumb.touch()
        os.utime(thumb, (1, 1))
        cleanup_review_files(self.root)
        self.assertFalse(paths[0].exists() or thumb.exists())
        self.assertTrue(all(path.exists() for path in paths[1:]))

    def test_broken_links_require_two_observations_and_recovery_resets_grace(self):
        path = self.root / "subtitle-media.ini"
        settings = QSettings(str(path), QSettings.IniFormat)
        src = self.root / "media.mp4"
        key = "a" * 64
        settings.setValue(key, str(src))
        settings.sync()
        prune_stale_links(self.root, now=1000)
        self.assertTrue(settings.contains(key))
        src.touch()
        prune_stale_links(self.root, now=1000 + 31 * 86400)
        self.assertTrue(settings.contains(key))
        src.unlink()
        prune_stale_links(self.root, now=1000 + 32 * 86400)
        prune_stale_links(self.root, now=1000 + 63 * 86400)
        self.assertFalse(settings.contains(key))

    def test_link_cleanup_rechecks_concurrent_writes_and_removes_orphan_markers(self):
        path = self.root / "translation-projects.ini"
        store = QSettings(str(path), QSettings.IniFormat)
        key, removed = "a" * 64, "b" * 64
        old, new = self.root / "deleted.srt", self.root / "current.srt"
        new.touch()
        remember_path_link(store, key, old)
        self.assertTrue(path.is_file())
        store.setValue("missing_since/" + key, 1000)
        store.setValue("missing_since/" + removed, 1000)
        store.setValue("unrelated", "keep")
        store.sync()
        started, resume = threading.Event(), threading.Event()

        def probe(target):
            self.assertEqual(target, old)
            started.set()
            self.assertTrue(resume.wait(3))
            return True

        with patch("app.core.storage.review_cleanup.missing_local_file", probe), ThreadPoolExecutor(1) as pool:
            cleanup = pool.submit(prune_stale_links, self.root, now=1000 + 31 * 86400)
            try:
                self.assertTrue(started.wait(3))
                remember_path_link(store, key, new)
            finally:
                resume.set()
            cleanup.result(timeout=5)
        store.sync()
        self.assertEqual(store.value(key), str(new))
        self.assertEqual(store.value("unrelated"), "keep")
        self.assertFalse(store.contains("missing_since/" + key))
        self.assertFalse(store.contains("missing_since/" + removed))

    def test_close_guard_accepts_style_stub(self):
        window = SimpleNamespace(subtitleStyleInterface=object())
        self.assertTrue(MainWindow._confirm_subtitle_close(window))
