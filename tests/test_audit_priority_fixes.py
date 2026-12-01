"""Regression tests for audited priority fixes (CON-01/02/04/05/07, ASR-01/02/07/09, TRN-01/08, UIA-10, ARC-01)."""

import builtins
import concurrent.futures.thread
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests
from PyQt5.QtCore import pyqtSignal
from qfluentwidgets.common.config import QConfig

import qt_test_support  # noqa: F401
from app.common.config import Config, cfg, load_config_with_backup
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_SOURCE_CHANGED,
    TIMING_ORIGIN_REAL_WORD,
    compute_basis_text_hash,
)
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.hallucination_audit import load_reports, write_report
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.jianying import JianYingASR
from app.core.entities import (
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SubtitleConfig,
    TranscribeConfig,
    TranscribeModelEnum,
    TranscribeTask,
    TranslatorServiceEnum,
)
from app.core.subtitle_processor.agent_review.applier import apply_agent_decisions_to_model_data
from app.core.subtitle_processor.agent_review.models import (
    AgentDecision,
    AgentDecisionBundle,
    is_row_protected_from_agent,
    is_user_edited_uncertain_row,
)
from app.core.subtitle_processor.agent_review.packer import export_agent_review_pack
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.review_assistant import (
    compare_candidates_in_chinese,
    gloss_candidates_batch_in_chinese,
)
from app.core.subtitle_processor.translate import GoogleTranslator
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    atomic_write_json,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.utils.atomic_io import replace_file_with_retry
from app.thread.batch_process_thread import BatchProcessThread, BatchTask, BatchTaskType
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from app.thread.transcript_thread import TranscriptThread
from app.thread.version_manager_thread import VersionManager
from app.view.main_window import MainWindow

ROOT = Path(__file__).resolve().parents[1]


class _CfgBackupCase(unittest.TestCase):
    def setUp(self):
        self._save_patch = patch.object(QConfig, "save")
        self._save_patch.start()
        self.addCleanup(self._save_patch.stop)
        items = [getattr(type(cfg), name) for name in dir(type(cfg))]
        self._original_cfg = [(item, item.value) for item in items if hasattr(item, "serialize")]
        self.addCleanup(self._restore_cfg)

    def _restore_cfg(self):
        for item, value in self._original_cfg:
            item.value = value


class UpdateAndLauncherSafetyTests(_CfgBackupCase):
    def test_con01_version_manager_never_execs_remote_code_or_leaks_mac(self):
        vm = VersionManager()
        self.assertFalse(hasattr(vm, "execute_update_code"))
        captured_headers = {}

        class FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "version": "v99.0.0",
                    "force_update": True,
                    "update_info": "test",
                    "download_url": "https://example.invalid/dl",
                    "update_code": "raise AssertionError('must never execute')",
                    "history": [
                        {
                            "version": vm.currentVersion.lower(),
                            "available": False,
                            "update_code": "raise AssertionError('must never execute')",
                        }
                    ],
                }

        def fake_get(url, timeout=30, headers=None):
            captured_headers.update(headers or {})
            return FakeResp()

        emitted = []
        vm.newVersionAvailable.connect(lambda *args: emitted.append(args))
        with patch("app.thread.version_manager_thread.requests.get", side_effect=fake_get), \
                patch.object(builtins, "exec", side_effect=AssertionError("exec called")):
            self.assertTrue(vm.hasNewVersion())
        self.assertNotIn("tdid", captured_headers)
        self.assertEqual(len(emitted), 1)
        self.assertFalse(emitted[0][1])

    def test_con01_default_check_disabled_and_on_new_version_never_closes_window(self):
        fresh = Config()
        self.assertFalse(fresh.checkUpdateAtStartUp.value)
        fake_win = MagicMock(spec=MainWindow)
        fake_box = MagicMock()
        fake_box.exec.return_value = False
        with patch("app.view.main_window.MessageBox", return_value=fake_box):
            MainWindow.onNewVersion(fake_win, "v99.0.0", True, "info", "https://example.invalid")
        fake_win.close.assert_not_called()

    def test_con07_launcher_has_no_cwd_pyd_cleanup_loop(self):
        launcher = (ROOT / "_pystand_static.int").read_text(encoding="utf-8")
        self.assertNotIn('endswith(".pyd")', launcher)
        self.assertNotIn("os.remove", launcher)


class TranscriptionOverwriteProtectionTests(_CfgBackupCase):
    def test_asr01_standalone_and_batch_transcribe_never_overwrite_sibling_srt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.set(cfg.work_dir, str(root / "work"), save=False)
            media_dir = root / "media"
            media_dir.mkdir()
            audio = media_dir / "podcast.mp3"
            audio.write_bytes(b"mp3-bytes")
            published = media_dir / "podcast.srt"
            original_content = "1\n00:00:00,000 --> 00:00:02,000\n人工精修译文\n"
            published.write_text(original_content, encoding="utf-8")

            # Standalone Step-2 transcription task
            task = TaskFactory.create_transcribe_task(str(audio), need_next_task=False)
            self.assertNotEqual(Path(task.output_path).resolve(), published.resolve())
            self.assertTrue(Path(task.output_path).name.endswith(".raw.srt"))

            worker = TranscriptThread(task)
            errors = []
            worker.error.connect(errors.append)
            with patch("app.thread.transcript_thread.video2audio", return_value=True), \
                    patch("app.thread.transcript_thread.transcribe", return_value=ASRData([ASRDataSeg("生ASR", 0, 1000)])):
                worker.run()
            self.assertEqual(errors, [])
            self.assertEqual(published.read_text(encoding="utf-8"), original_content)
            self.assertIn("生ASR", Path(task.output_path).read_text(encoding="utf-8"))

            # Batch "transcribe only" task also targets work-dir .raw.srt
            batch = BatchProcessThread()
            btask = BatchTask(str(audio), BatchTaskType.TRANSCRIBE)
            with patch("app.thread.batch_process_thread.TranscriptThread") as mock_thread_cls:
                batch._handle_transcribe_task(btask)
            created_task = mock_thread_cls.call_args.args[0]
            self.assertNotEqual(Path(created_task.output_path).resolve(), published.resolve())
            self.assertTrue(Path(created_task.output_path).name.endswith(".raw.srt"))

    def test_asr01_and_asr09_precheck_blocks_before_audio_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mp4"
            video.write_bytes(b"video-bytes")
            sibling_srt = root / "clip.srt"
            sibling_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nexisting\n", encoding="utf-8")

            # 1) Direct caller targeting existing sibling {stem}.srt fails BEFORE video2audio
            direct_task = TranscribeTask(
                file_path=str(video),
                output_path=str(sibling_srt),
                transcribe_config=TranscribeConfig(),
            )
            w_direct = TranscriptThread(direct_task)
            err_direct = []
            w_direct.error.connect(err_direct.append)
            with patch("app.thread.transcript_thread.video2audio") as v2a, \
                    patch("app.thread.transcript_thread.transcribe") as tr:
                w_direct.run()
            v2a.assert_not_called()
            tr.assert_not_called()
            self.assertEqual(len(err_direct), 1)
            self.assertIn("existing", sibling_srt.read_text(encoding="utf-8"))

            # 2) Protected rows in ProjectTranslationState block BEFORE video2audio even if raw.srt is missing
            raw_srt = root / "work" / "clip" / "subtitle" / "clip.raw.srt"
            state, state_path = ProjectTranslationState.load(str(raw_srt), str(video))
            frozen_seg = ASRDataSeg("原句", 0, 1000, "定稿译文", segment_id="seg-1", review_status="frozen", edit_origin="user_edited")
            state.sync_from_segments([frozen_seg])
            state.save(state_path)
            self.assertFalse(raw_srt.exists())

            for backend in ("legacy", SEGMENTATION_BACKEND_DP_EXPERIMENTAL):
                with self.subTest(backend=backend):
                    cfg_obj = TranscribeConfig(segmentation_backend=backend)
                    t = TranscribeTask(file_path=str(video), output_path=str(raw_srt), transcribe_config=cfg_obj)
                    w = TranscriptThread(t)
                    errs = []
                    w.error.connect(errs.append)
                    with patch("app.thread.transcript_thread.video2audio") as v2a, \
                            patch("app.thread.transcript_thread.transcribe") as tr:
                        w.run()
                    v2a.assert_not_called()
                    tr.assert_not_called()
                    self.assertEqual(len(errs), 1)
                    self.assertFalse(raw_srt.exists())


class SaveAtomicityAndSettingsBackupTests(unittest.TestCase):
    def test_con04_replace_retry_recovers_from_transient_permission_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.tmp"
            dst = root / "dst.json"
            src.write_text("new", encoding="utf-8")
            dst.write_text("old", encoding="utf-8")
            real_replace = __import__("os").replace
            calls = {"n": 0}

            def flaky_replace(a, b):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise PermissionError("locked transiently")
                return real_replace(a, b)

            with patch("app.core.utils.atomic_io.os.replace", side_effect=flaky_replace), \
                    patch("app.core.utils.atomic_io.time.sleep"):
                replace_file_with_retry(src, dst, attempts=5, base_delay=0.001)
            self.assertEqual(calls["n"], 3)
            self.assertEqual(dst.read_text(encoding="utf-8"), "new")

    def test_con04_save_project_rolls_back_subtitle_when_state_write_fails_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_path = root / "episode.srt"
            initial_data = ASRData([
                ASRDataSeg("最初原文", 0, 1500, "最初译文"),
                ASRDataSeg("忽略行", 2000, 2500, review_status="ignored"),
            ])
            initial_data.to_srt(save_path=str(sub_path), layout="原文在上")
            initial_bytes = sub_path.read_bytes()

            model = SubtitleTableModel({})
            ws = SubtitleWorkspace(model)
            ws.project_service.load_subtitle_project(str(sub_path))
            model._data["1"]["translated_subtitle"] = "修改后的译文"
            ws.dirty = True

            with patch.object(ASRData, "_save_ignored_rows", side_effect=PermissionError("sidecar locked")):
                with self.assertRaises(PermissionError):
                    ws.project_service.save_project_subtitle(target_path=str(sub_path), layout="原文在上")
            self.assertEqual(sub_path.read_bytes(), initial_bytes)

            real_atomic = atomic_write_json
            failed_once = {"done": False}

            def fail_state_once(path, payload, **kwargs):
                if not failed_once["done"] and str(path).endswith(".json") and "translation_state" in str(path):
                    failed_once["done"] = True
                    raise PermissionError("simulated AV lock on state file")
                return real_atomic(path, payload, **kwargs)

            with patch("app.core.subtitle_processor.translation_state.atomic_write_json", side_effect=fail_state_once):
                with self.assertRaises(PermissionError) as ctx:
                    ws.project_service.save_project_subtitle(target_path=str(sub_path), layout="原文在上")
            self.assertTrue(failed_once["done"])
            # Subtitle was rolled back to the pre-save bytes so disk remains consistent with old state
            self.assertEqual(sub_path.read_bytes(), initial_bytes)
            self.assertFalse(getattr(ctx.exception, "_subtitle_written", True))
            reopened = ASRData.from_subtitle_file(str(sub_path), include_ignored=True)
            self.assertEqual([s.text for s in reopened.segments if s.review_status == "ignored"], ["忽略行"])

            # Immediate retry succeeds cleanly without StateConflictError
            res = ws.project_service.save_project_subtitle(target_path=str(sub_path), layout="原文在上")
            self.assertTrue(res.subtitle_written)
            self.assertIn("修改后的译文", sub_path.read_text(encoding="utf-8"))

    def test_con05_settings_atomic_save_and_backup_recovery(self):
        # QFluentWidgets stores ConfigItems on the class, shared by every Config().
        for item in (cfg.openai_api_key, cfg.openai_model):
            self.addCleanup(setattr, item, "value", item.value)
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            c1 = Config()
            c1.file = settings_file
            c1.set(c1.openai_api_key, "test-backup-key", save=False)
            c1.save()
            c1.set(c1.openai_model, "test-backup-model", save=False)
            c1.save()
            self.assertTrue(Path(str(settings_file) + ".bak").is_file())

            # Truncate/corrupt primary settings.json
            settings_file.write_text("{truncated", encoding="utf-8")
            c1.set(c1.openai_api_key, "", save=False)
            c2 = Config()
            recovered = load_config_with_backup(settings_file, c2)
            self.assertTrue(recovered)
            self.assertEqual(c2.openai_api_key.value, "test-backup-key")
            backup = Path(str(settings_file) + ".bak")
            self.assertEqual(json.loads(settings_file.read_bytes()), json.loads(backup.read_bytes()))


class CopyWithAndOptimizerFieldPreservationTests(unittest.TestCase):
    def test_arc01_and_trn01_copy_with_and_optimizer_preserve_all_lineage_fields(self):
        orig = ASRDataSeg(
            "こんにちわ",
            1000,
            2500,
            "你好",
            corrected_text="こんにちは",
            translation_note="备注",
            original_asr_text="",
            segment_id="seg-42",
            source_gap_id="gap-7",
            translation_basis="source",
            basis_text="こんにちわ",
            basis_text_hash=compute_basis_text_hash("こんにちわ"),
            basis_status=BASIS_STATUS_ALIGNED,
            edit_origin="llm",
            review_status="pending",
            translation_language="简体中文",
            row_version=7,
            timing_origin=TIMING_ORIGIN_REAL_WORD,
            source_word_ids=["run1:w:000001", "run1:w:000002"],
        )
        cloned = orig.copy_with(text="こんにちは")
        self.assertEqual(cloned.text, "こんにちは")
        self.assertEqual(cloned.row_version, 7)
        self.assertEqual(cloned.timing_origin, TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(cloned.source_word_ids, ["run1:w:000001", "run1:w:000002"])
        cloned.source_word_ids.append("run1:w:000003")
        self.assertEqual(len(orig.source_word_ids), 2)
        with self.assertRaises(TypeError):
            orig.copy_with(nonexistent_field=1)

        optimized = SubtitleOptimizer._create_segments([orig], {"1": "こんにちは"})
        seg = optimized[0]
        self.assertEqual(seg.text, "こんにちは")
        self.assertEqual(seg.original_asr_text, "こんにちわ")
        self.assertEqual(seg.row_version, 7)
        self.assertEqual(seg.timing_origin, TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(seg.source_word_ids, ["run1:w:000001", "run1:w:000002"])
        self.assertEqual(seg.basis_status, BASIS_STATUS_SOURCE_CHANGED)

        with tempfile.TemporaryDirectory() as tmp:
            state, _ = ProjectTranslationState.load(str(Path(tmp) / "demo.srt"))
            state.sync_from_segments(optimized)
            rec = state.segments["seg-42"]
            self.assertEqual(rec["original_asr_text"], "こんにちわ")
            self.assertEqual(rec["timing_origin"], TIMING_ORIGIN_REAL_WORD)
            self.assertEqual(rec["source_word_ids"], ["run1:w:000001", "run1:w:000002"])


class WhisperFallbackAndEvidenceAuditIsolationTests(unittest.TestCase):
    def test_asr02_whisper_fallback_keeps_diverged_and_empty_for_review_while_qwen_still_filters(self):
        item = {
            "text": "ご視聴ありがとうございました。",
            "start": 10.0,
            "end": 18.0,
            "no_speech_prob": 0.4,
            "avg_logprob": -0.7,
            "compression_ratio": 1.1,
            "words": [
                {"word": "ご視聴", "start": 10.0, "end": 10.1, "probability": 0.05},
                {"word": "ありがとうございました。", "start": 10.1, "end": 18.0, "probability": 0.2},
            ],
        }
        seg = ASRDataSeg(item["text"], 10000, 18000)
        region = (10000, 18000)

        # 1) Same-family Whisper returns a different sentence -> keep for review, do NOT delete
        d_diff = []
        kept, removed = filter_hallucinations(
            [seg], [item], {"supplementary_signals": True}, language="ja", duration=30.0,
            decisions=d_diff,
            verify_phrase=lambda *_: [ASRDataSeg("別の台詞です。", 10000, 18000)],
            verification_sources={region: "whisper"},
        )
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(d_diff[0]["reason"], "whisper_retry_diverged")
        self.assertEqual(d_diff[0]["evidence"]["verification_text"], "別の台詞です。")

        # 2) Same-family Whisper fallback returns empty -> keep for review, do NOT delete
        d_empty = []
        kept2, removed2 = filter_hallucinations(
            [seg], [item], {"supplementary_signals": True}, language="ja", duration=30.0,
            decisions=d_empty,
            verify_phrase=lambda *_: [],
            verification_sources={region: "whisper"},
        )
        self.assertEqual((kept2, removed2), ([seg], []))
        self.assertEqual(d_empty[0]["reason"], "whisper_retry_empty_unconfirmed")

        # 3) Independent Qwen cross-check returns empty -> still filters hallucination
        d_qwen = []
        kept3, removed3 = filter_hallucinations(
            [seg], [item], {"supplementary_signals": True}, language="ja", duration=30.0,
            decisions=d_qwen,
            verify_phrase=lambda *_: [],
            verification_sources={region: "qwen"},
        )
        self.assertEqual(kept3, [])
        self.assertEqual(len(removed3), 1)
        self.assertEqual(removed3[0]["reason"], "known_phrase_unconfirmed_on_retry")

    def test_asr07_evidence_sidecars_isolated_from_hallucination_audit_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit_dir = root / "hallucination"
            cache_dir = root / "cache"
            write_report(audit_dir / "real-report.json", {"source": "demo.wav", "status": "checked", "removed_cues": 1, "decisions": []})
            (audit_dir / "abc.evidence.json").write_text(json.dumps({"evidence_schema_version": 1, "raw_evidence": {}}), encoding="utf-8")
            (audit_dir / "stray-evidence.json").write_text(json.dumps({"evidence_schema_version": 1, "raw_evidence": {}}), encoding="utf-8")

            reports = load_reports(audit_dir)
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["source"], "demo.wav")

            with patch("app.config.CACHE_PATH", cache_dir):
                dummy = object.__new__(FasterWhisperASR)
                dummy.audit_dir = audit_dir
                ev_path = dummy._evidence_cache_path("key123")
            self.assertEqual(ev_path.parent.resolve(), (cache_dir / "asr_evidence_cache").resolve())
            self.assertNotEqual(ev_path.parent.resolve(), audit_dir.resolve())


class AgentAdvisorySafetyTests(unittest.TestCase):
    def test_trn08_user_edited_uncertain_row_defers_delete_and_replace_to_advisory_and_allows_explicit_adopt(self):
        row = {
            "start_time": 1000,
            "end_time": 2500,
            "original_subtitle": "人工改过的原句",
            "corrected_text": "另一个待核对的听法",
            "translated_subtitle": "人工译文",
            "segment_id": "seg-u1",
            "edit_origin": "user_edited",
            "review_status": "pending",
            "translation_note": "人工试听存疑：请复核",
        }
        llm_row = {
            "start_time": 3000,
            "end_time": 4500,
            "original_subtitle": "普通句",
            "translated_subtitle": "普通译文",
            "segment_id": "seg-l2",
            "edit_origin": "llm",
            "review_status": "pending",
            "translation_note": "核对",
        }
        self.assertTrue(is_user_edited_uncertain_row(row))
        self.assertFalse(is_row_protected_from_agent(row))

        model_data = {"1": dict(row), "2": dict(llm_row)}
        with tempfile.TemporaryDirectory() as tmp:
            pack = export_agent_review_pack(
                model_data,
                [],
                pack_dir=Path(tmp) / "pack",
                selected_rows=[0, 1],
                slice_audio=False,
            )
            manifest = json.loads(pack.manifest_path.read_text(encoding="utf-8"))
            items = manifest["items"]
            item_u = next(it for it in items if it["segment_id"] == "seg-u1")
            item_l = next(it for it in items if it["segment_id"] == "seg-l2")

            # Batch auto-import: high-confidence delete on user-edited uncertain row MUST defer to advisory
            bundle_del = AgentDecisionBundle(
                decisions=[
                    AgentDecision(item_u["item_id"], "delete", "high", reason="疑似幻觉"),
                    AgentDecision(item_l["item_id"], "keep", "high", reason="正常"),
                ],
                batch_id=manifest["batch_id"],
            )
            new_data, _, _, summary = apply_agent_decisions_to_model_data(
                model_data, items, bundle_del, target_language="简体中文"
            )
            self.assertEqual(len(new_data), 2)
            self.assertEqual(summary.applied_delete, 0)
            self.assertEqual(summary.deferred_for_human, 1)
            self.assertIn(item_u["item_id"], summary.advisories)
            self.assertTrue(summary.advisories[item_u["item_id"]]["adoptable"])
            # keep on LLM row records agent provenance
            self.assertEqual(new_data["2"]["edit_origin"], "agent_reviewed")

            keep = AgentDecisionBundle(
                decisions=[AgentDecision(item_u["item_id"], "keep", "high", reason="保留原句")],
                batch_id=manifest["batch_id"],
            )
            kept, _, _, keep_summary = apply_agent_decisions_to_model_data(
                model_data, items, keep, target_language="简体中文"
            )
            self.assertIn(item_u["item_id"], keep_summary.advisories)
            self.assertEqual(kept["1"], model_data["1"])

            # High-confidence replace on user-edited uncertain row ALSO defers to advisory
            bundle_rep = AgentDecisionBundle(
                decisions=[
                    AgentDecision(item_u["item_id"], "replace", "high", new_original="新原文", new_translation="新译文", reason="替换"),
                ],
                batch_id=manifest["batch_id"],
            )
            new_data2, _, _, summary2 = apply_agent_decisions_to_model_data(
                model_data, items, bundle_rep, target_language="简体中文"
            )
            self.assertEqual(new_data2["1"]["original_subtitle"], "人工改过的原句")
            self.assertEqual(summary2.applied_replace, 0)
            self.assertIn(item_u["item_id"], summary2.advisories)

            # Explicit one-click adoption (allow_destructive_on_user_edited=True) applies cleanly
            adopted_data, _, _, adopted_summary = apply_agent_decisions_to_model_data(
                model_data,
                items,
                bundle_rep,
                target_language="简体中文",
                auto_apply_confidences=("high", "medium", "low"),
                allow_destructive_on_user_edited=True,
            )
            self.assertEqual(adopted_summary.applied_replace, 1)
            self.assertEqual(adopted_data["1"]["original_subtitle"], "新原文")


class DefaultsAndJianyingErrorSafetyTests(unittest.TestCase):
    def test_uia10_defaults_local_asr_bing_compare_local_fallback_and_google_https(self):
        fresh = Config()
        self.assertEqual(fresh.transcribe_model.value, TranscribeModelEnum.FASTER_WHISPER)

        sub_cfg = SubtitleConfig(
            translator_service=TranslatorServiceEnum.BING,
            base_url="https://ddg.bkfeng.top/v1",
            api_key="please-do-not-use-for-personal-purposes",
            llm_model="gpt-4o-mini",
        )
        with patch("app.core.subtitle_processor.review_assistant.OpenAI", side_effect=AssertionError("must not call network")):
            res = compare_candidates_in_chinese(
                label_a="Whisper", text_a="おはよう", label_b="Qwen", text_b="おはようございます",
                subtitle_config=sub_cfg,
            )
            gloss = gloss_candidates_batch_in_chinese(
                [{"id": "1", "candidates": ["おはよう"]}],
                subtitle_config=sub_cfg,
            )
        self.assertFalse(res.used_llm)
        self.assertEqual(gloss, {})

        with patch("app.core.subtitle_processor.translate.CacheManager"):
            gt = GoogleTranslator(thread_num=1, batch_num=1, target_language="简体中文", retry_times=1)
        self.assertTrue(gt.endpoint.startswith("https://"))

    def test_con02_jianying_raises_runtime_error_and_cancellable_run_catches_system_exit(self):
        jy = object.__new__(JianYingASR)
        jy.tdid = "0"
        with patch("app.core.bk_asr.jianying.cancellable_request", side_effect=requests.exceptions.ConnectionError("net down")):
            with self.assertRaises(RuntimeError):
                jy._generate_sign_parameters("/test")

        class _BoomThread(CancellableThread):
            error = pyqtSignal(str)

            @cancellable_run
            def run(self):
                raise SystemExit("legacy exit")

        t = _BoomThread()
        errors = []
        t.error.connect(errors.append)
        t.run()
        self.assertEqual(errors, ["legacy exit"])
        self.assertFalse(concurrent.futures.thread._shutdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)
