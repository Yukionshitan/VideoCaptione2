# -*- coding: utf-8 -*-
"""Comprehensive tests for the FineSub-style Agent subtitle adjudication interface:
- `agent_review_pack` export (`manifest.json`, `PROMPT.md`, `clips/*.wav`)
- Local CLI runner (`codex`, `agy`, `claude`, `custom`) with dual-capture fallback
- High-confidence auto-apply + medium/low advisory deferral + row protection + 1-click undo
- `SubtitleReviewInterface` & `AgentReviewConfigDialog` UI integration
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QAbstractButton, QApplication, QFrame
from qfluentwidgets import PrimaryPushButton
from qfluentwidgets.common.config import QConfig

from app.common.config import cfg
from app.components.agent_review_dialog import AgentReviewConfigDialog
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED, TIER_DISPUTED
from app.core.entities import TargetLanguageEnum
from app.core.subtitle_processor.agent_reviewer import (
    AGENT_BACKEND_ANTIGRAVITY,
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_CUSTOM,
    AGENT_PACK_SCHEMA_VERSION,
    AgentDecision,
    AgentDecisionBundle,
    UNCERTAIN_FLAG_MARKER,
    apply_agent_decisions_to_model_data,
    build_agent_cli_command,
    export_agent_review_pack,
    is_row_protected_from_agent,
    load_agent_decisions,
    probe_agent_cli,
    resolve_agent_cli_executable,
    run_agent_cli,
    select_agent_review_items,
)
from app.core.subtitle_processor.review_assistant import (
    PRIORITY_HIGH,
    PRIORITY_MEDIUM,
    build_review_queue,
)
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.view.subtitle_review_interface import SubtitleReviewInterface


class _IsolatedCase(unittest.TestCase):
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
        for w in reversed(self._widgets):
            if not sip.isdeleted(w):
                w.close()
                w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()
        for item, val in self._original_cfg:
            if item.value != val:
                cfg.set(item, val, save=False)
        self._save_patch.stop()


class AgentReviewerCoreTests(unittest.TestCase):
    def test_row_protection_guards_frozen_and_user_edited_but_allows_uncertain_flag(self):
        self.assertTrue(is_row_protected_from_agent({"review_status": "frozen"}))
        self.assertTrue(is_row_protected_from_agent({"review_status": "frozen"}, explicitly_selected=True))
        self.assertTrue(is_row_protected_from_agent({"edit_origin": "user_edited", "translation_note": ""}))
        self.assertFalse(
            is_row_protected_from_agent(
                {"edit_origin": "user_edited", "translation_note": f"{UNCERTAIN_FLAG_MARKER}：听起来不对"}
            )
        )
        self.assertTrue(is_row_protected_from_agent({"edit_origin": "user_edited"}, explicitly_selected=True))
        self.assertFalse(is_row_protected_from_agent({"edit_origin": "agent_reviewed"}))

    def test_select_agent_review_items_defaults_to_all_unhandled_high_medium_and_dedups(self):
        model_data = {
            "1": {
                "start_time": 1000,
                "end_time": 2500,
                "original_subtitle": "雨の刃",
                "translated_subtitle": "雨之刃",
                "corrected_text": "破滅の刃",
                "translation_note": f"{UNCERTAIN_FLAG_MARKER}：意思不对",
                "edit_origin": "user_edited",
                "segment_id": "seg-1",
            },
            "2": {
                "start_time": 3000,
                "end_time": 4200,
                "original_subtitle": "ご視聴ありがとうございました",
                "translated_subtitle": "感谢观看",
                "segment_id": "seg-2",
            },
            "3": {
                "start_time": 5000,
                "end_time": 6200,
                "original_subtitle": "ご視聴ありがとうございました",
                "translated_subtitle": "人工定稿",
                "review_status": "frozen",
                "segment_id": "seg-frozen",
            },
            "4": {
                "start_time": 8000,
                "end_time": 9500,
                "original_subtitle": "おはよう",
                "translated_subtitle": "早安",
                "segment_id": "seg-ok",
            },
        }
        gap_cues = [
            GapReviewCue(6500, 7600, "ちょっと待って", "ちょっと待って", reason="一致", suggested="ちょっと待って", tier=TIER_AGREED, gap_id="gap-1"),
        ]
        all_items = build_review_queue(model_data, gap_scan_rows=gap_cues)
        selected, skipped_protected = select_agent_review_items(model_data, all_items)

        ids = [it.item_id for it in selected]
        self.assertIn("tr-note:seg-1", ids)
        self.assertIn("heur-halluc:seg-2", ids)
        self.assertIn("gap:gap-1", ids)
        self.assertNotIn("heur-halluc:seg-frozen", ids)
        self.assertEqual(skipped_protected, 1)
        # Row 1 has both note & corrected_text, must appear only once in pack
        self.assertEqual(sum(1 for it in selected if it.row_index == 0), 1)

    def test_export_pack_writes_manifest_prompt_and_clips_in_an_isolated_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            media = base / "demo.mp4"
            media.write_bytes(b"fake-video")
            sub = base / "demo.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n雨の刃\n", encoding="utf-8")
            pack_dir = base / "demo_agent_review"
            pack_dir.mkdir()
            stale = pack_dir / "decisions.json"
            stale.write_text('{"decisions": []}', encoding="utf-8")

            model_data = {
                "1": {
                    "start_time": 1000,
                    "end_time": 2500,
                    "original_subtitle": "雨の刃",
                    "translated_subtitle": "雨之刃",
                    "translation_note": "请核对",
                    "segment_id": "seg-1",
                }
            }
            all_items = build_review_queue(model_data)

            def fake_slice(_media, _s, _e, out_wav, **_kw):
                Path(out_wav).write_bytes(b"RIFF....WAVE")
                return {"rms_db": -18.5}

            with patch("app.core.subtitle_processor.agent_reviewer._extract_row_clip", side_effect=fake_slice):
                info = export_agent_review_pack(
                    model_data,
                    all_items,
                    subtitle_path=str(sub),
                    media_path=str(media),
                    custom_prompt="作品：《破灭之刃》",
                )

            self.assertTrue(stale.exists())
            self.assertFalse(info.decisions_path.exists())
            self.assertEqual(info.pack_dir.parent, pack_dir)
            self.assertEqual(info.item_count, 1)
            self.assertEqual(info.audio_clip_count, 1)
            self.assertTrue(info.manifest_path.is_file())
            self.assertTrue(info.prompt_path.is_file())
            manifest = json.loads(info.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["item_count"], 1)
            self.assertTrue(manifest["items"][0]["audio_clip"].startswith("clips/"))
            self.assertTrue((info.pack_dir / manifest["items"][0]["audio_clip"]).is_file())
            self.assertIn("decisions.json", info.clipboard_prompt)

    def test_cli_command_builder_and_dual_capture_stdout_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            info = SimpleNamespace(
                pack_dir=pdir,
                manifest_path=pdir / "manifest.json",
                prompt_path=pdir / "PROMPT.md",
                decisions_path=pdir / "decisions.json",
                item_count=2,
                batch_id="test-cli",
            )
            with patch(
                "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
                return_value="/usr/bin/codex",
            ):
                argv, last_msg = build_agent_cli_command(AGENT_BACKEND_CODEX, info)
                self.assertIn("exec", argv)
                self.assertIn("--skip-git-repo-check", argv)
                self.assertIn("--output-schema", argv)
                self.assertIsNotNone(last_msg)
            with patch(
                "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
                return_value="/usr/bin/agy",
            ):
                argv_agy, _ = build_agent_cli_command(AGENT_BACKEND_ANTIGRAVITY, info)
                self.assertEqual(argv_agy[1], "-p")
                self.assertIn("--add-dir", argv_agy)
                self.assertIn("--output-format", argv_agy)
                self.assertIn("--json-schema", argv_agy)
                self.assertTrue((pdir / "decisions.schema.json").is_file())
            with patch(
                "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
                return_value="/usr/bin/claude",
            ):
                argv_cl, _ = build_agent_cli_command(AGENT_BACKEND_CLAUDE, info)
                self.assertEqual(argv_cl[1], "-p")
                self.assertIn("--add-dir", argv_cl)
            argv_custom, _ = build_agent_cli_command(
                AGENT_BACKEND_CUSTOM,
                info,
                custom_template='my-agent --dir "{pack_dir}" --out "{decisions}" --schema "{schema}"',
            )
            self.assertEqual(argv_custom[0], "my-agent")
            self.assertIn("--schema", argv_custom)

            # Dual-capture 1: Codex prints fenced JSON to stdout instead of writing decisions.json
            fake_proc = SimpleNamespace(
                returncode=0,
                stdout='```json\n{"schema_version":2,"batch_id":"test-cli","agent_name":"codex","decisions":[{"item_id":"tr-note:seg-1","action":"delete","confidence":"high","reason":"明显片尾套话"}]}\n```',
                stderr="",
            )
            with (
                patch(
                    "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
                    return_value="/usr/bin/codex",
                ),
                patch("app.core.subtitle_processor.agent_reviewer.run_process", return_value=fake_proc),
            ):
                bundle = run_agent_cli(AGENT_BACKEND_CODEX, info)
            self.assertEqual(len(bundle.decisions), 1)
            self.assertEqual(bundle.decisions[0].action, "delete")
            self.assertTrue(info.decisions_path.is_file())
            reloaded = load_agent_decisions(info.decisions_path)
            self.assertEqual(reloaded.decisions[0].item_id, "tr-note:seg-1")

            # Dual-capture 2: Antigravity (`agy --output-format json`) envelope with `structured_output`
            info.decisions_path.unlink()
            agy_envelope = json.dumps(
                {
                    "conversation_id": "conv-1",
                    "status": "SUCCESS",
                    "response": "",
                    "structured_output": {
                        "schema_version": 2,
                        "batch_id": "test-cli",
                        "agent_name": "antigravity",
                        "audio_listened": True,
                        "decisions": [
                            {
                                "item_id": "tr-note:seg-1",
                                "action": "replace",
                                "new_original": "破滅の刃",
                                "new_translation": "破灭之刃",
                                "confidence": "high",
                                "reason": "听清原声",
                            }
                        ],
                    },
                },
                ensure_ascii=False,
            )
            with (
                patch(
                    "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
                    return_value="/usr/bin/agy",
                ),
                patch(
                    "app.core.subtitle_processor.agent_reviewer.run_process",
                    return_value=SimpleNamespace(returncode=0, stdout=agy_envelope, stderr=""),
                ),
            ):
                agy_bundle = run_agent_cli(AGENT_BACKEND_ANTIGRAVITY, info)
            self.assertTrue(agy_bundle.audio_listened)
            self.assertEqual(agy_bundle.agent_name, "antigravity")
            self.assertEqual(agy_bundle.decisions[0].new_translation, "破灭之刃")

            # Fallback discovery finds agy in default install dir even when not on PATH
            fake_agy = pdir / "agy.exe"
            fake_agy.write_bytes(b"MZ")
            with (
                patch("shutil.which", return_value=None),
                patch("app.core.subtitle_processor.agent_reviewer.run_process", return_value=SimpleNamespace(returncode=0)),
                patch(
                    "app.core.subtitle_processor.agent_reviewer._candidate_cli_paths",
                    return_value=[fake_agy],
                ),
            ):
                self.assertEqual(resolve_agent_cli_executable("agy"), str(fake_agy))

            # Health probe returns clean status message
            with (
                patch(
                    "app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable",
                    return_value=str(fake_agy),
                ),
                patch(
                    "subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout="1.5.18\n", stderr=""),
                ),
            ):
                ok, msg = probe_agent_cli(AGENT_BACKEND_ANTIGRAVITY)
            self.assertTrue(ok)
            self.assertIn("1.5.18", msg)

    def test_apply_decisions_high_auto_applies_medium_defers_and_guards_stale_or_frozen(self):
        model_data = {
            "1": {
                "start_time": 1000,
                "end_time": 2000,
                "original_subtitle": "雨の刃",
                "translated_subtitle": "雨之刃",
                "translation_note": "请核对",
                "segment_id": "seg-replace",
            },
            "2": {
                "start_time": 3000,
                "end_time": 4000,
                "original_subtitle": "ご視聴ありがとうございました",
                "translated_subtitle": "感谢观看",
                "segment_id": "seg-del",
            },
            "3": {
                "start_time": 5000,
                "end_time": 6000,
                "original_subtitle": "あっ",
                "translated_subtitle": "啊",
                "translation_note": "疑似拟声",
                "segment_id": "seg-ign",
            },
            "4": {
                "start_time": 7000,
                "end_time": 8500,
                "original_subtitle": "あいまいな台詞",
                "translated_subtitle": "模糊台词",
                "translation_note": "拿不准",
                "segment_id": "seg-defer",
            },
            "5": {
                "start_time": 9000,
                "end_time": 10000,
                "original_subtitle": "変えた文",
                "translated_subtitle": "刚改过",
                "translation_note": "旧提示",
                "segment_id": "seg-stale",
            },
        }
        gap_cue = GapReviewCue(4200, 4800, "ちょっと待って", "ちょっと待って", reason="一致", suggested="ちょっと待って", tier=TIER_AGREED, gap_id="gap-ins")
        all_items = build_review_queue(model_data, gap_scan_rows=[gap_cue])
        pack_items, _ = select_agent_review_items(model_data, all_items)
        manifest_dicts = [it.to_manifest_dict() for it in pack_items]

        # Simulate user editing row 5 after export -> hash mismatch must skip row 5!
        live_data = json.loads(json.dumps(model_data))
        live_data["5"]["translated_subtitle"] = "用户刚刚手动改过的译文"

        bundle = AgentDecisionBundle(
            agent_name="antigravity",
            audio_listened=True,
            decisions=[
                AgentDecision("tr-note:seg-replace", "replace", "high", "破滅の刃", "破灭之刃", "听清原声为破灭之刃"),
                AgentDecision("heur-halluc:seg-del", "delete", "high", "", "", "原声无语音，典型片尾幻觉"),
                AgentDecision("tr-note:seg-ign", "mark_ignored", "high", "", "", "纯叹词拟声"),
                AgentDecision("tr-note:seg-defer", "replace", "medium", "曖昧な台詞", "含糊的台词", "原声较轻，供参考"),
                AgentDecision("tr-note:seg-stale", "delete", "high", "", "", "应被哈希拦截"),
                AgentDecision("gap:gap-ins", "insert_gap", "high", "ちょっと待って", "等一下", "空档有清晰人声"),
            ],
        )

        new_data, rem_gaps, _recs, summary = apply_agent_decisions_to_model_data(
            live_data,
            manifest_dicts,
            bundle,
            gap_scan_rows=[gap_cue],
        )
        self.assertEqual(summary.applied_replace, 1)
        self.assertEqual(summary.applied_delete, 1)
        self.assertEqual(summary.applied_ignored, 1)
        self.assertEqual(summary.applied_insert_gap, 1)
        self.assertEqual(summary.deferred_for_human, 1)
        self.assertEqual(summary.skipped_stale, 1)
        self.assertEqual(rem_gaps, [])
        # 5 original - 1 deleted + 1 inserted gap = 5 rows sorted by start_time
        self.assertEqual(len(new_data), 5)
        by_sid = {seg.get("segment_id"): seg for seg in new_data.values()}
        self.assertEqual(by_sid["seg-replace"]["original_subtitle"], "破滅の刃")
        self.assertEqual(by_sid["seg-replace"]["translated_subtitle"], "破灭之刃")
        self.assertNotIn("seg-del", by_sid)
        self.assertEqual(by_sid["seg-ign"]["review_status"], "ignored")
        self.assertEqual(by_sid["seg-ign"]["translated_subtitle"], "")
        # Medium-confidence decision MUST NOT mutate official text
        self.assertEqual(by_sid["seg-defer"]["translated_subtitle"], "模糊台词")
        self.assertIn("tr-note:seg-defer", summary.advisories)
        # Stale row MUST NOT be deleted
        self.assertIn("seg-stale", by_sid)
        # Inserted gap sits at timestamp 4200 (index 2 -> key "2")
        self.assertEqual(new_data["2"]["original_subtitle"], "ちょっと待って")
        self.assertEqual(new_data["2"]["translated_subtitle"], "等一下")


class AgentReviewerUITests(_IsolatedCase):
    def test_config_dialog_saves_backend_and_has_single_primary(self):
        dlg = AgentReviewConfigDialog()
        self._widgets.append(dlg)
        self.assertEqual(len(dlg.findChildren(PrimaryPushButton)), 1)
        idx_custom = [dlg.backend_combo.itemData(i) for i in range(dlg.backend_combo.count())].index(
            AGENT_BACKEND_CUSTOM
        )
        dlg.backend_combo.setCurrentIndex(idx_custom)
        self.assertFalse(dlg.custom_cmd_edit.isHidden())
        dlg.custom_cmd_edit.setText('agy -p "{prompt}"')
        dlg.boost_audio_checkbox.setChecked(True)
        dlg._save_and_accept()
        self.assertEqual(cfg.agent_review_backend.value, AGENT_BACKEND_CUSTOM)
        self.assertEqual(cfg.agent_review_custom_cmd.value, 'agy -p "{prompt}"')
        self.assertTrue(cfg.agent_review_boost_audio.value)

    def test_review_interface_export_import_advisory_adopt_and_undo_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sub = base / "demo.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n雨の刃\n", encoding="utf-8")

            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.workspace.subtitle_path = str(sub)
            review.model.update_all({
                "1": {
                    "start_time": 1000,
                    "end_time": 2500,
                    "original_subtitle": "雨の刃",
                    "translated_subtitle": "雨之刃",
                    "translation_note": "意思可疑",
                    "segment_id": "seg-1",
                },
                "2": {
                    "start_time": 3000,
                    "end_time": 4200,
                    "original_subtitle": "ご視聴ありがとうございました",
                    "translated_subtitle": "感谢观看",
                    "segment_id": "seg-2",
                },
                "3": {
                    "start_time": 5000,
                    "end_time": 6500,
                    "original_subtitle": "ちょっと微妙",
                    "translated_subtitle": "有点微妙",
                    "translation_note": "请复核",
                    "segment_id": "seg-3",
                },
            })
            # Strictly 1 solid PrimaryPushButton on the page
            self.assertEqual(review.findChildren(PrimaryPushButton), [review.confirm_synthesis_btn])
            self.assertFalse(any("Agent 裁判" in b.text() for b in review.findChildren(QAbstractButton)))
            self.assertIsNone(review.findChild(QFrame, "ReviewAgentAdvisoryPanel"))
            self.assertFalse(review.agent_undo_action.isEnabled())

            # 1. Export pack for interactive chat Agent
            copied_texts = []
            fake_cb = SimpleNamespace(setText=lambda txt: copied_texts.append(txt))
            with (
                patch("app.view.subtitle_review_interface.InfoBar.success"),
                patch.object(QApplication, "clipboard", return_value=fake_cb),
            ):
                review.export_agent_review_pack()
                self.assertIsNotNone(review._local_worker)
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()

            pack_dir = Path(review.workspace.last_agent_pack_dir)
            self.assertTrue((pack_dir / "manifest.json").is_file())
            self.assertTrue((pack_dir / "PROMPT.md").is_file())
            self.assertTrue(copied_texts and "decisions.json" in copied_texts[-1])

            # 2. Simulate Antigravity writing decisions.json (2 high-confidence + 1 medium deferred)
            decisions_file = pack_dir / "decisions.json"
            decisions_file.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "batch_id": json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))["batch_id"],
                        "agent_name": "antigravity",
                        "audio_listened": True,
                        "decisions": [
                            {
                                "item_id": "tr-note:seg-1",
                                "action": "replace",
                                "new_original": "破滅の刃",
                                "new_translation": "破灭之刃",
                                "confidence": "high",
                                "reason": "听清原声为破灭之刃",
                            },
                            {
                                "item_id": "heur-halluc:seg-2",
                                "action": "delete",
                                "confidence": "high",
                                "reason": "静音片尾幻觉",
                            },
                            {
                                "item_id": "tr-note:seg-3",
                                "action": "replace",
                                "new_original": "ちょっと微妙かも",
                                "new_translation": "可能有点微妙",
                                "confidence": "medium",
                                "reason": "尾音较轻，供人工确认",
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # 3. Import decisions -> high auto-applied, medium stays in the inspector for confirmation
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.import_agent_decisions())
            self.assertEqual(review.model.rowCount(), 2)
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "破灭之刃")
            self.assertEqual(review.model._data["2"]["translated_subtitle"], "有点微妙")
            self.assertTrue(review.agent_undo_action.isEnabled())
            self.assertEqual(review.queue_table.rowCount(), 1)
            self.assertIn("可能有点微妙", review.detail_reason_label.text())
            self.assertIn("采纳核查建议", [a.text() for a in review._detail_more_menu.actions()])
            self.assertEqual(review.findChildren(PrimaryPushButton), [review.confirm_synthesis_btn])

            # 4. 1-click undo restores exact pre-Agent state (all 3 rows + original texts)
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.undo_last_agent_review())
            self.assertEqual(review.model.rowCount(), 3)
            self.assertEqual(review.model._data["1"]["translated_subtitle"], "雨之刃")
            self.assertEqual(review.model._data["2"]["original_subtitle"], "ご視聴ありがとうございました")
            self.assertFalse(review.agent_undo_action.isEnabled())

            # 5. Re-import and test 1-click adoption of the deferred medium-confidence advisory
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.import_agent_decisions())
                next(a for a in review._detail_more_menu.actions() if a.text() == "采纳核查建议").trigger()
            self.assertEqual(review.model._data["2"]["original_subtitle"], "ちょっと微妙かも")
            self.assertEqual(review.model._data["2"]["translated_subtitle"], "可能有点微妙")
            self.assertEqual(review.queue_table.rowCount(), 0)

    def test_review_interface_cli_worker_end_to_end_auto_applies_high_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sub = base / "cli_demo.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nご視聴ありがとうございました\n", encoding="utf-8")

            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.workspace.subtitle_path = str(sub)
            review.model.update_all({
                "1": {
                    "start_time": 1000,
                    "end_time": 2500,
                    "original_subtitle": "ご視聴ありがとうございました",
                    "translated_subtitle": "感谢观看",
                    "segment_id": "seg-outro",
                },
                "2": {
                    "start_time": 3000,
                    "end_time": 4500,
                    "original_subtitle": "おはよう",
                    "translated_subtitle": "早安",
                    "segment_id": "seg-keep",
                },
            })
            fake_bundle = AgentDecisionBundle(
                agent_name="codex",
                audio_listened=False,
                decisions=[
                    AgentDecision("heur-halluc:seg-outro", "delete", "high", "", "", "明显片尾幻觉"),
                ],
            )
            def complete_batch(_backend, pack, **kwargs):
                fake_bundle.batch_id = pack.batch_id
                return fake_bundle

            with (
                patch.dict(os.environ, {"LOCALAPPDATA": str(base / "local")}),
                patch("app.core.subtitle_processor.agent_reviewer.probe_agent_cli", return_value=(True, "ok")),
                patch("app.core.subtitle_processor.agent_reviewer.run_agent_cli", side_effect=complete_batch),
                patch("app.view.subtitle_review_interface.InfoBar.success"),
            ):
                review.start_agent_cli_review()
                self.assertIsNotNone(review._local_worker)
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()

            self.assertEqual(review.model.rowCount(), 1)
            self.assertEqual(review.model._data["1"]["original_subtitle"], "おはよう")
            self.assertTrue(review.agent_undo_action.isEnabled())


class AgentReviewerAuditRegressionTests(_IsolatedCase):
    """Reproduces every P1 and behavioral deviation from the adversarial write-back audit."""

    @staticmethod
    def _write_decisions(pack_dir: Path, decisions: list[dict], *, batch_id: str | None = None) -> Path:
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        out = pack_dir / "decisions.json"
        out.write_text(
            json.dumps(
                {
                    "schema_version": AGENT_PACK_SCHEMA_VERSION,
                    "batch_id": batch_id if batch_id is not None else manifest["batch_id"],
                    "agent_name": "antigravity",
                    "audio_listened": True,
                    "decisions": decisions,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return out

    def test_p1_1_and_p1_2_stale_source_or_moved_timing_cannot_delete_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "ep1.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,500\n旧原文\n", encoding="utf-8")
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.workspace.subtitle_path = str(sub)
            review.model.update_all({
                "1": {
                    "start_time": 1000, "end_time": 2500,
                    "original_subtitle": "旧原文", "translated_subtitle": "旧译文",
                    "translation_note": "请核对", "segment_id": "seg-1",
                },
                "2": {
                    "start_time": 4000, "end_time": 5500,
                    "original_subtitle": "ご視聴ありがとうございました", "translated_subtitle": "感谢观看",
                    "segment_id": "seg-2",
                },
            })
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review.export_agent_review_pack()
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()
            pack1 = Path(review.workspace.last_agent_pack_dir)
            dec1 = self._write_decisions(
                pack1,
                [
                    {"item_id": "tr-note:seg-1", "action": "delete", "confidence": "high", "reason": "旧删除"},
                    {"item_id": "heur-halluc:seg-2", "action": "delete", "confidence": "high", "reason": "旧音频删除"},
                ],
            )
            # P1 #1: row 1 text updated; P1 #2: row 2 timeline moved after audio clip export
            review.model._data["1"]["original_subtitle"] = "重新核查的新原文"
            review.model.set_row_timing(1, 6000, 7500)
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review.import_agent_decisions(str(dec1))
            self.assertEqual(review.model.rowCount(), 2)
            self.assertEqual(review.model._data["1"]["original_subtitle"], "重新核查的新原文")
            self.assertEqual(review.model._data["2"]["start_time"], 6000)

    def test_p1_3_gap_cannot_duplicate_insert_or_apply_across_projects(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub_a = Path(tmp) / "movie_a.srt"
            sub_b = Path(tmp) / "movie_b.srt"
            sub_a.write_text("1\n00:00:01,000 --> 00:00:02,000\nおはよう\n", encoding="utf-8")
            sub_b.write_text("1\n00:00:01,000 --> 00:00:02,000\n別作品\n", encoding="utf-8")

            review_a = SubtitleReviewInterface()
            self._widgets.append(review_a)
            review_a.workspace.subtitle_path = str(sub_a)
            review_a.model.update_all({
                "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "おはよう", "translated_subtitle": "早安", "segment_id": "seg-a1"},
            })
            gap = GapReviewCue(3000, 4200, "ちょっと待って", "ちょっと待って", reason="一致", suggested="ちょっと待って", tier=TIER_AGREED, gap_id="gap-dup")
            review_a.workspace.gap_records = [gap.to_record()]
            review_a.workspace.set_gap_scan_rows([gap])

            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review_a.export_agent_review_pack()
                self.assertTrue(review_a._local_worker.wait(3000))
                self.app.processEvents()
            pack_a = Path(review_a.workspace.last_agent_pack_dir)
            dec_a = self._write_decisions(
                pack_a,
                [{"item_id": "gap:gap-dup", "action": "insert_gap", "new_original": "ちょっと待って", "new_translation": "等一下", "confidence": "high", "reason": "清晰漏句"}],
            )
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review_a.import_agent_decisions(str(dec_a)))
                self.assertEqual(review_a.model.rowCount(), 2)
                # Importing the exact same decisions.json a second time must NOT double-insert
                self.assertTrue(review_a.import_agent_decisions(str(dec_a)))
            self.assertEqual(review_a.model.rowCount(), 2)

            # Importing movie_a's decisions.json into movie_b MUST be rejected
            review_b = SubtitleReviewInterface()
            self._widgets.append(review_b)
            review_b.workspace.subtitle_path = str(sub_b)
            review_b.model.update_all({
                "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "別作品", "translated_subtitle": "另一部片", "segment_id": "seg-b1"},
            })
            with patch("app.view.subtitle_review_interface.InfoBar.error"):
                self.assertFalse(review_b.import_agent_decisions(str(dec_a)))
            self.assertEqual(review_b.model.rowCount(), 1)

    def test_p1_4_failed_cli_run_never_reuses_previous_delete_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep_agent_review"
            data = {"1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "ご視聴ありがとうございました", "translated_subtitle": "感谢观看", "segment_id": "seg-1"}}
            items = build_review_queue(data)
            pack1 = export_agent_review_pack(data, items, pack_dir=root, slice_audio=False)
            self._write_decisions(pack1.pack_dir, [{"item_id": "heur-halluc:seg-1", "action": "delete", "confidence": "high", "reason": "上次删除"}])

            pack2 = export_agent_review_pack(data, items, pack_dir=root, slice_audio=False)
            self.assertNotEqual(pack1.pack_dir, pack2.pack_dir)
            self.assertFalse(pack2.decisions_path.exists())
            with (
                patch("app.core.subtitle_processor.agent_reviewer.resolve_agent_cli_executable", return_value="/usr/bin/codex"),
                patch("app.core.subtitle_processor.agent_reviewer.run_process", return_value=SimpleNamespace(returncode=1, stdout="", stderr="launch failed")),
            ):
                with self.assertRaises(RuntimeError):
                    run_agent_cli(AGENT_BACKEND_CODEX, pack2)

    def test_p1_5_and_p1_6_undo_blocked_after_manual_edit_and_row_errors_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "undo_err.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nご視聴ありがとうございました\n\n2\n00:00:03,000 --> 00:00:04,000\n二行目\n", encoding="utf-8")
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.workspace.subtitle_path = str(sub)
            review.model.update_all({
                "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "ご視聴ありがとうございました", "translated_subtitle": "感谢观看", "segment_id": "seg-1"},
                "2": {"start_time": 3000, "end_time": 4000, "original_subtitle": "二行目", "translated_subtitle": "", "segment_id": "seg-2"},
                "3": {"start_time": 5000, "end_time": 6000, "original_subtitle": "三行目", "translated_subtitle": "第三句", "segment_id": "seg-3"},
            })
            # P1 #6: row 2 has an existing translation failure error
            review.model._row_errors = {"2": {"row_key": "2", "stage": "translate", "reason": "HTTP 503"}}
            review._refresh_queue()

            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review.export_agent_review_pack()
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()
            pack = Path(review.workspace.last_agent_pack_dir)
            dec = self._write_decisions(
                pack,
                [{"item_id": "heur-halluc:seg-1", "action": "delete", "confidence": "high", "reason": "删片尾幻觉"}],
            )
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.import_agent_decisions(str(dec)))

            # Row 1 deleted -> row 2 shifted to key "1" and its failure record MUST survive remapped to "1"
            self.assertEqual(review.model.rowCount(), 2)
            self.assertIn("1", review.model._row_errors)
            self.assertEqual(review.model._row_errors["1"]["reason"], "HTTP 503")
            self.assertTrue(review.agent_undo_action.isEnabled())

            # P1 #5: user manually edits remaining row 2 -> undo MUST invalidate and never wipe manual edit
            review.model.setData(review.model.index(1, 3), "用户手工定稿")
            self.assertFalse(review.agent_undo_action.isEnabled())
            self.assertFalse(review.undo_last_agent_review())
            self.assertEqual(review.model._data["2"]["translated_subtitle"], "用户手工定稿")

    def test_deviations_65_items_user_edited_protection_advisory_queue_and_merged_keep_reflag(self):
        # Deviation #1: 65 high-priority items -> ALL 65 exported without 40-item cap
        data_65 = {
            str(i): {
                "start_time": i * 2000, "end_time": i * 2000 + 1000,
                "original_subtitle": "ご視聴ありがとうございました", "translated_subtitle": "感谢观看",
                "segment_id": f"seg-{i}",
            }
            for i in range(1, 66)
        }
        selected_65, _ = select_agent_review_items(data_65, build_review_queue(data_65))
        self.assertEqual(len(selected_65), 65)

        # Deviation #2: Ctrl multi-select MUST still protect unflagged user_edited row
        data_prot = {
            "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "手工定稿原文", "translated_subtitle": "手工定稿", "edit_origin": "user_edited", "segment_id": "seg-u1"},
            "2": {"start_time": 3000, "end_time": 4000, "original_subtitle": "普通行", "translated_subtitle": "普通译文", "segment_id": "seg-u2"},
        }
        sel_prot, skipped_prot = select_agent_review_items(data_prot, build_review_queue(data_prot), selected_rows=[0, 1])
        self.assertEqual(skipped_prot, 1)
        self.assertEqual([it.segment_id for it in sel_prot], ["seg-u2"])

        # Deviation #3 & #4: manual clean rows get medium advisories -> visible in queue; stale adopt blocked;
        # merged alerts keep closes BOTH alerts; re-flagging reopens row for next export!
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "adv_merge.srt"
            sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n普通甲\n", encoding="utf-8")
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            review.workspace.subtitle_path = str(sub)
            review.model.update_all({
                "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "普通甲", "translated_subtitle": "译文甲", "segment_id": "seg-m1"},
                "2": {"start_time": 3000, "end_time": 4000, "original_subtitle": "普通乙", "translated_subtitle": "译文乙", "segment_id": "seg-m2"},
            })
            # Select both clean rows via table selection
            review.subtitle_table.selectAll()
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review.export_agent_review_pack()
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()
            pack_m = Path(review.workspace.last_agent_pack_dir)
            dec_m = self._write_decisions(
                pack_m,
                [
                    {"item_id": "manual-row:seg-m1", "action": "replace", "new_original": "新甲", "new_translation": "新译甲", "confidence": "medium", "reason": "建议甲"},
                    {"item_id": "manual-row:seg-m2", "action": "replace", "new_original": "新乙", "new_translation": "新译乙", "confidence": "medium", "reason": "建议乙"},
                ],
            )
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.import_agent_decisions(str(dec_m)))
            self.assertEqual(review.queue_table.rowCount(), 2)

            # Dismiss batch-1 manual advisory on row 1, then import a batch-2 advisory -> must still display!
            review.queue_table.setCurrentCell(0, 0)
            review._on_queue_row_selected(0)
            review._dismiss_selected_item()
            self.assertEqual(review.queue_table.rowCount(), 1)

            # Modify row 2 then try re-exporting and adopting old advisory -> old advisory must be purged/blocked
            old_adv = deepcopy(review.workspace.agent_advisories["manual-row:seg-m2"])
            review.model.setData(review.model.index(1, 3), "人工新改的译文乙")
            self.assertNotIn("manual-row:seg-m2", review.workspace.agent_advisories)
            # Even if someone injects old advisory back, hash mismatch refuses overwrite
            review.workspace.agent_advisories["manual-row:seg-m2"] = old_adv
            review._refresh_queue()
            self.assertEqual(review.model._data["2"]["translated_subtitle"], "人工新改的译文乙")

            # Deviation #4: merged tr-note + verifier alert on row 1 -> keep closes BOTH, re-flag reopens!
            review.model._data["1"]["translation_note"] = "需核对"
            ev = ASRVerificationEvidence(
                evidence_id="ev-m1", segment_id="seg-m1", start_ms=1000, end_ms=2000,
                suspect_type="disagreement", error_category="recognition_error",
                primary_text="普通甲", secondary_text="別案甲", decision="shadow_candidate_recognition_error",
            )
            review.workspace.set_shadow_report(SimpleNamespace(evidence=[ev], audio_hash="", gap_dedup_summary={}))
            review.subtitle_table.clearSelection()
            review._refresh_queue()
            # Both underlying alerts exist, while unified "all" queue folds same-row duplicates into 1 card
            self.assertEqual(len([it for it in review._all_items if not it.is_dismissed]), 2)
            self.assertEqual(review.queue_table.rowCount(), 1)
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review.export_agent_review_pack()
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()
            pack_k = Path(review.workspace.last_agent_pack_dir)
            m_items = json.loads((pack_k / "manifest.json").read_text(encoding="utf-8"))["items"]
            self.assertEqual(len(m_items), 1)
            self.assertEqual(set(m_items[0]["alert_ids"]), {"tr-note:seg-m1", "verifier:ev-m1"})
            dec_k = self._write_decisions(
                pack_k,
                [{"item_id": m_items[0]["item_id"], "action": "keep", "confidence": "high", "reason": "原译准确"}],
            )
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.import_agent_decisions(str(dec_k)))
            self.assertEqual(review.queue_table.rowCount(), 0)

            # Re-flag row 1 -> must reappear and be exported on next batch (NOT 0 items!)
            with patch("app.view.subtitle_review_interface.InfoBar.info"):
                review.flag_rows_uncertain([0])
            self.assertGreaterEqual(review.queue_table.rowCount(), 1)
            re_items, _ = select_agent_review_items(review.model._data, review._all_items)
            self.assertEqual(len(re_items), 1)

    def test_deviations_original_asr_text_english_lang_ignored_reopen_windows_cli_and_wav_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            srt = base / "fresh.srt"
            ASRData([
                ASRDataSeg("雨の刃", 1000, 2500, ""),
                ASRDataSeg("パチパチ", 3000, 4000, "噼里啪啦"),
            ]).to_srt(save_path=str(srt))

            cfg.set(cfg.target_language, TargetLanguageEnum.ENGLISH, save=False)
            review = SubtitleReviewInterface()
            self._widgets.append(review)
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.load_subtitle_file(str(srt)))
            review.model._data["1"]["translation_note"] = "请核对"
            review.model._data["2"]["translation_note"] = "疑似拟声"
            review._refresh_queue()

            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                review.export_agent_review_pack()
                self.assertTrue(review._local_worker.wait(3000))
                self.app.processEvents()
            pack = Path(review.workspace.last_agent_pack_dir)
            m_items = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))["items"]
            dec = self._write_decisions(
                pack,
                [
                    {"item_id": m_items[0]["item_id"], "action": "replace", "new_original": "破滅の刃", "new_translation": "Good morning", "confidence": "high", "reason": "修正并英译"},
                    {"item_id": m_items[1]["item_id"], "action": "mark_ignored", "confidence": "high", "reason": "纯拟声词免译"},
                ],
            )
            with patch("app.view.subtitle_review_interface.InfoBar.success"):
                self.assertTrue(review.import_agent_decisions(str(dec)))
                saved_path = review.save_current_subtitle(notify=False)
            self.assertEqual(saved_path, str(srt))
            # Deviation #5: original_asr_text preserved on first save!
            state, _ = ProjectTranslationState.load(str(srt), None)
            sid1 = review.model._data["1"]["segment_id"]
            self.assertEqual(state.segments[sid1]["original_asr_text"], "雨の刃")
            self.assertEqual(state.segments[sid1]["current_source_text"], "破滅の刃")
            # Deviation #6a: English target language recorded properly (not hardcoded 简体中文)
            expected_lang = TargetLanguageEnum.ENGLISH.value
            self.assertEqual(review.model._data["1"]["translation_language"], expected_lang)
            self.assertEqual(state.segments[sid1]["translation_language"], expected_lang)
            # Deviation #6b: ignored パチパチ hidden from SRT, survives reopen as ignored, stays hidden on re-save!
            self.assertNotIn("パチパチ", srt.read_text(encoding="utf-8"))
            review2 = SubtitleReviewInterface()
            self._widgets.append(review2)
            self.assertTrue(review2.load_subtitle_file(str(srt)))
            reopened = {seg["original_subtitle"]: seg for seg in review2.model._data.values()}
            self.assertEqual(reopened["パチパチ"]["review_status"], "ignored")
            review2.save_current_subtitle(notify=False)
            self.assertNotIn("パチパチ", srt.read_text(encoding="utf-8"))

            # Deviation #7: broken codex.cmd skipped in favor of working exe + custom cmd spaces-in-path unquoted
            broken_cmd = base / "codex.cmd"
            working_exe = base / "codex.exe"
            broken_cmd.write_text("@echo off\nexit /b 1\n", encoding="utf-8")
            working_exe.write_bytes(b"MZ")

            def fake_run(argv, **_kw):
                exe = argv[3] if argv[0].lower() == "cmd.exe" else argv[0]
                return SimpleNamespace(returncode=0 if str(working_exe) in exe else 1)

            with (
                patch("shutil.which", side_effect=lambda name: str(broken_cmd) if name == "codex" else None),
                patch("app.core.subtitle_processor.agent_reviewer._candidate_cli_paths", return_value=[working_exe]),
                patch("app.core.subtitle_processor.agent_reviewer.run_process", side_effect=fake_run),
            ):
                self.assertEqual(resolve_agent_cli_executable("codex"), str(working_exe))

            spaced_dir = base / "My Video Dir" / "batch-1"
            spaced_dir.mkdir(parents=True)
            spaced_info = SimpleNamespace(
                pack_dir=spaced_dir,
                manifest_path=spaced_dir / "manifest.json",
                prompt_path=spaced_dir / "PROMPT.md",
                decisions_path=spaced_dir / "decisions.json",
                item_count=1,
            )
            custom_argv, _ = build_agent_cli_command(
                AGENT_BACKEND_CUSTOM,
                spaced_info,
                custom_template='my-agent --manifest "{manifest}" --out "{decisions}"',
            )
            self.assertEqual(custom_argv[2], str(spaced_dir / "manifest.json"))
            self.assertNotIn('"', custom_argv[2])

            # Deviation #8: second export with slice_audio=False has isolated folder with 0 WAVs
            media = base / "clip.mp4"
            media.write_bytes(b"video")
            raw_data = {"1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "ご視聴ありがとうございました", "translated_subtitle": "", "segment_id": "seg-w1"}}
            q_items = build_review_queue(raw_data)
            pack_root = base / "isolated_packs"

            def fake_slice(_m, _s, _e, out_wav, **_kw):
                Path(out_wav).write_bytes(b"RIFFWAVE")
                return {"rms_db": -20.0}

            with patch("app.core.subtitle_processor.agent_reviewer._extract_row_clip", side_effect=fake_slice):
                p1 = export_agent_review_pack(raw_data, q_items, media_path=str(media), pack_dir=pack_root, slice_audio=True)
            self.assertEqual(len(list((p1.pack_dir / "clips").glob("*.wav"))), 1)
            p2 = export_agent_review_pack(raw_data, q_items, media_path=str(media), pack_dir=pack_root, slice_audio=False)
            self.assertEqual(len(list((p2.pack_dir / "clips").glob("*.wav"))), 0)


if __name__ == "__main__":
    unittest.main()
