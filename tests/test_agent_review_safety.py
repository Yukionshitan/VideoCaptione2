"""Regression coverage for delayed Agent decisions, shared review state and local CLI output."""

from copy import deepcopy
from array import array
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_agent_review_interface import _IsolatedCase
from PyQt5.QtCore import QLockFile
from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.gap_review import load_gap_store, save_gap_store
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED
from app.core.entities import TargetLanguageEnum
from app.core.subtitle_processor import agent_reviewer as agent
from app.core.subtitle_processor.agent_review.packer import managed_cli_pack_root
from app.core.subtitle_processor.review_assistant import build_review_queue
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface


def rows(count=2, note="请复核"):
    return {str(i): dict(segment_id=f"seg-{i}", original_subtitle=f"台詞{i}", translated_subtitle=f"译文{i}",
                         start_time=i * 2000 - 1000, end_time=i * 2000, translation_note=note)
            for i in range(1, count + 1)}


def gap():
    return GapReviewCue(2200, 2800, "待って", "待って", reason="一致", suggested="待って",
                        tier=TIER_AGREED, gap_id="g", audio_hash="audio-a")


def write_decisions(pack, *decisions):
    payload = {"schema_version": agent.AGENT_PACK_SCHEMA_VERSION, "batch_id": pack.batch_id,
               "agent_name": "offline-test", "audio_listened": False, "decisions": [d.to_dict() for d in decisions]}
    pack.decisions_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(pack.decisions_path)


class AgentEvidenceTests(unittest.TestCase):
    def test_default_and_multiselect_include_tail_and_protect_manual_rows(self):
        data = rows(65)
        data["1"].update(edit_origin="user_edited", review_status="pending")
        data["2"].update(edit_origin="user_requested", review_status="frozen")
        data["3"].update(edit_origin="user_edited", translation_note="人工试听存疑")
        queue = build_review_queue(data)
        for selection in ([], list(range(65))):
            with self.subTest(multiselect=bool(selection)):
                items, skipped = agent.select_agent_review_items(data, queue, selected_rows=selection)
                self.assertEqual({it.segment_id for it in items}, {f"seg-{i}" for i in range(3, 66)})
                self.assertEqual(skipped, 2)

    def test_different_id_duplicate_id_retiming_and_missing_hash_all_block_delete(self):
        data = rows()
        items, _ = agent.select_agent_review_items(data, build_review_queue(data))
        entry = items[0].to_manifest_dict()
        bundle = agent.AgentDecisionBundle([agent.AgentDecision(entry["item_id"], "delete", "high")])
        for change in ("id", "duplicate", "time", "hash", "note"):
            with self.subTest(change=change):
                model = deepcopy(data)
                candidate = dict(entry)
                if change == "id":
                    model["1"]["segment_id"] = "another-row"
                elif change == "duplicate":
                    model["2"]["segment_id"] = model["1"]["segment_id"]
                elif change == "time":
                    model["1"]["start_time"] += 100
                elif change == "hash":
                    candidate["row_content_hash"] = ""
                else:
                    model["1"]["translation_note"] = "刚刚重新听过"
                result, _, _, summary = agent.apply_agent_decisions_to_model_data(model, [candidate], bundle)
                self.assertEqual(result, model)
                self.assertEqual(summary.skipped_stale, 1)

    def test_unbound_shadow_stays_read_only_even_when_another_row_has_its_id(self):
        data = rows(1, note="")
        ev = ASRVerificationEvidence("shadow", segment_id="seg-1", start_ms=4000, end_ms=5000,
                                     error_category="recognition_error", primary_text="台詞1", secondary_text="おかしい",
                                     suspect_type="disagreement", reason_codes=["disagreement"])
        report = SimpleNamespace(evidence=[ev])
        items, _ = agent.select_agent_review_items(data, build_review_queue(data, shadow_report=report))
        self.assertEqual([(it.row_index, it.segment_id) for it in items], [(-1, "")])
        bundle = agent.AgentDecisionBundle([agent.AgentDecision("verifier:shadow", "delete", "high")])
        result, _, _, summary = agent.apply_agent_decisions_to_model_data(data, items, bundle)
        self.assertEqual(result, data)
        self.assertFalse(summary.advisories["verifier:shadow"]["adoptable"])
        ev.start_ms, ev.end_ms = 1150, 1700
        items, _ = agent.select_agent_review_items(data, build_review_queue(data, shadow_report=report))
        self.assertEqual((items[0].start_ms, items[0].row_start_ms), (1150, 1000))
        self.assertEqual(agent.apply_agent_decisions_to_model_data(data, items, bundle)[3].applied_delete, 1)

    def test_gap_requires_matching_pending_evidence_and_vacant_span_and_only_inserts_once(self):
        data, cue = rows(), gap()
        items, _ = agent.select_agent_review_items(data, build_review_queue(data, gap_scan_rows=[cue]))
        bundle = agent.AgentDecisionBundle([agent.AgentDecision("gap:g", "insert_gap", "high", "待って", "Wait")])
        for change in ("missing", "changed", "occupied", "accepted"):
            with self.subTest(change=change):
                model = deepcopy(data)
                records = [cue.to_record()]
                if change == "missing":
                    records = []
                elif change == "changed":
                    records[0]["qwen_text"] = "違う"
                elif change == "occupied":
                    model["2"]["start_time"] = 2500
                else:
                    records[0]["resolution"] = "accepted"
                result, _, _, summary = agent.apply_agent_decisions_to_model_data(model, items, bundle, gap_records=records)
                self.assertEqual(result, model)
                self.assertEqual(summary.skipped_stale, 1)
        newer = {**cue.to_record(), "qwen_text": "新しい候補"}
        result, _, _, summary = agent.apply_agent_decisions_to_model_data(
            data, items, bundle, gap_scan_rows=[cue], gap_records=[newer])
        self.assertEqual(result, data)
        self.assertEqual(summary.skipped_stale, 1)
        applied, remaining, records, _ = agent.apply_agent_decisions_to_model_data(
            data, items, bundle, gap_scan_rows=[cue], target_language="英语")
        self.assertEqual((cue.resolution, remaining, records[0]["accepted_text"]), ("pending", [], "待って"))
        self.assertEqual((applied["2"]["source_gap_id"], applied["2"]["translation_language"]), ("g", "英语"))
        for cues in ([], [cue]):
            result, _, _, summary = agent.apply_agent_decisions_to_model_data(
                applied, items, bundle, gap_scan_rows=cues, gap_records=records)
            self.assertEqual(result, applied)
            self.assertEqual(summary.skipped_stale, 1)

    def test_real_audio_batches_and_custom_cli_handle_spaces_and_old_outputs(self):
        with tempfile.TemporaryDirectory(prefix="Agent 核查 ") as tmp:
            base = Path(tmp)
            media = base / "source sound.wav"
            with wave.open(str(media), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(16000 * 2 * 5))
            data = rows(1)
            kwargs = dict(media_path=str(media), subtitle_path=str(base / "临时 字幕.srt"))
            first = agent.export_agent_review_pack(data, build_review_queue(data), **kwargs)
            with wave.open(str(first.pack_dir / first.items[0].audio_clip)) as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (16000, 1, 48000))
            second = agent.export_agent_review_pack(data, build_review_queue(data), slice_audio=False, **kwargs)
            self.assertEqual(list(second.pack_dir.glob("clips/*.wav")), [])
            self.assertNotEqual(first.batch_id, second.batch_id)

            script = base / "local reviewer.py"
            script.write_text(
                "import json, sys\nfrom pathlib import Path\n"
                "p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "print(json.dumps(dict(schema_version=p['schema_version'], batch_id=p['batch_id'], decisions=[])))\n",
                encoding="utf-8")
            template = f'"{sys.executable}" "{script}" "{{manifest}}"'
            result = agent.run_agent_cli("custom", second, custom_template=template)
            self.assertEqual(result.batch_id, second.batch_id)
            self.assertTrue(second.decisions_path.exists())
            (second.pack_dir / ".agent_last_message.txt").write_bytes(second.decisions_path.read_bytes())
            for code in (7, 0):
                with self.subTest(exit_code=code):
                    script.write_text(f"raise SystemExit({code})\n", encoding="utf-8")
                    with self.assertRaisesRegex(RuntimeError, f"退出码 {code}"):
                        agent.run_agent_cli("custom", second, custom_template=template)

    def test_codex_fallback_only_consumes_outputs_from_a_successful_current_attempt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent, "resolve_agent_cli_executable", return_value="codex"):
            data = rows(1)
            pack = agent.export_agent_review_pack(data, build_review_queue(data), pack_dir=Path(tmp), slice_audio=False)
            success = dict(schema_version=2, batch_id=pack.batch_id, decisions=[])
            attempts = []

            def run(argv, **_):
                last = Path(argv[argv.index("-o") + 1])
                attempts.append(last)
                if len(attempts) == 1:
                    last.write_text(json.dumps(success), encoding="utf-8")
                    return SimpleNamespace(returncode=2, stdout=json.dumps(success), stderr="失败")
                if len(attempts) == 2:
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                pack.decisions_path.write_text("{", encoding="utf-8")
                last.write_text(json.dumps({**success, "batch_id": "older"}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="进度 100%\n" + json.dumps(success), stderr="")

            with patch.object(agent, "run_process", side_effect=run):
                with self.assertRaisesRegex(RuntimeError, "退出码 2"):
                    agent.run_agent_cli("codex", pack)
                with self.assertRaisesRegex(RuntimeError, "未生成有效"):
                    agent.run_agent_cli("codex", pack)
                self.assertEqual(agent.run_agent_cli("codex", pack).raw_source, "stdout")
            self.assertEqual(len(set(attempts)), 3)
            self.assertEqual(agent.load_agent_decisions(pack.decisions_path).batch_id, pack.batch_id)

    @unittest.skipUnless(os.name == "nt", "Windows CMD shim selection")
    def test_broken_path_shim_falls_through_to_working_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            shim = Path(tmp) / "codex.cmd"
            shim.write_text("@exit /b 3\n", encoding="ascii")
            with (patch.object(agent.shutil, "which", side_effect=lambda name: sys.executable if name.endswith(".exe") else str(shim)),
                  patch.object(agent, "_candidate_cli_paths", return_value=[])):
                self.assertEqual(agent.resolve_agent_cli_executable("codex"), sys.executable)

    @unittest.skipUnless(os.name == "nt", "Windows CMD wrapper")
    def test_codex_wrapper_receives_spaced_paths_and_standard_input(self):
        with tempfile.TemporaryDirectory(prefix="VC Shell ") as tmp:
            root = Path(tmp)
            script = root / "check args.py"
            script.write_text(
                "import json,sys\nfrom pathlib import Path\n"
                "if '--version' in sys.argv: raise SystemExit(0)\n"
                "assert Path(sys.argv[sys.argv.index('-C') + 1]) == Path.cwd()\n"
                "assert Path(sys.argv[sys.argv.index('--output-schema') + 1]).is_file()\n"
                "assert 'manifest.json' in sys.stdin.buffer.read().decode('utf-8')\n"
                "m = json.loads(Path('manifest.json').read_text(encoding='utf-8'))\n"
                "p = Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "p.write_text(json.dumps(dict(schema_version=m['schema_version'], batch_id=m['batch_id'], decisions=[])), encoding='utf-8')\n",
                encoding="utf-8",
            )
            shim = root / "CLI & %TEMP%" / "codex.cmd"
            shim.parent.mkdir()
            shim.write_text(f'@echo off\n"{sys.executable}" "%~dp0..\\check args.py" %*\n', encoding="utf-8")
            data = rows(1)
            pack = agent.export_agent_review_pack(
                data, build_review_queue(data), pack_dir=root / "核查 ! & %TEMP%", slice_audio=False)
            with (
                patch.object(agent.shutil, "which", side_effect=lambda name: str(shim) if name == "codex" else None),
                patch.object(agent, "_candidate_cli_paths", return_value=[]),
            ):
                self.assertEqual(agent.resolve_agent_cli_executable("codex"), str(shim))
                bundle = agent.run_agent_cli("codex", pack)
            self.assertEqual(bundle.batch_id, pack.batch_id)
            self.assertTrue(Path(bundle.raw_source).name.startswith(".agent_last_message-"))


class AgentReviewStateTests(_IsolatedCase):
    def setUp(self):
        super().setUp()
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="字幕裁判 ")))
        self.enterContext(patch("app.config.CACHE_PATH", self.base / "cache"))
        self.enterContext(patch("app.core.subtitle_processor.translation_state.CACHE_PATH", self.base / "cache"))
        self.enterContext(patch("app.view.subtitle_review_interface.InfoBar"))
        cfg.set(cfg.target_language, TargetLanguageEnum.ENGLISH, save=False)

    def page(self, *, shared=False):
        translation = SubtitleInterface() if shared else None
        if translation is not None:
            self._widgets.append(translation)
        page = SubtitleReviewInterface(workspace=translation.workspace if shared else None, translation_interface=translation)
        self._widgets.append(page)
        page.workspace.subtitle_path = str(self.base / "review.srt")
        return page

    def export(self, page, selected=()):
        args = page._build_agent_export_kwargs()
        args.update(selected_rows=selected, slice_audio=False)
        return agent.export_agent_review_pack(**args)

    def test_import_validates_project_batch_schema_and_all_entries_before_changes(self):
        page = self.page()
        data = rows()
        page.model.update_all(deepcopy(data))
        first, second = self.export(page), self.export(page)
        path = write_decisions(first, agent.AgentDecision(first.items[0].item_id, "delete", "high"))
        second.decisions_path.write_bytes(first.decisions_path.read_bytes())
        self.assertFalse(page.import_agent_decisions(str(second.decisions_path)))
        page.workspace.subtitle_path = str(self.base / "other.srt")
        self.assertFalse(page.import_agent_decisions(path))
        page.workspace.subtitle_path = str(self.base / "review.srt")
        manifest = json.loads(first.manifest_path.read_text(encoding="utf-8"))
        for change in ("old", "invalid", "language"):
            bad = deepcopy(manifest)
            if change == "old":
                bad["schema_version"] = 1
            elif change == "invalid":
                del bad["items"][1]["category"]
            else:
                bad["target_language"] = "法语"
            first.manifest_path.write_text(json.dumps(bad), encoding="utf-8")
            self.assertFalse(page.import_agent_decisions(path))
            self.assertEqual(page.model._data, data)
        first.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model._data["1"]["segment_id"], "seg-2")

    def test_late_delete_after_reexport_and_cross_project_gap_leave_model_intact(self):
        page = self.page()
        page.model.update_all(rows())
        page.workspace.set_gap_scan_rows([gap()])
        first = self.export(page)
        path = write_decisions(first, agent.AgentDecision("tr-note:seg-1", "delete", "high"),
                               agent.AgentDecision("gap:g", "insert_gap", "high", "待って", "Wait"))
        page.model._data["1"]["translated_subtitle"] = "刚重译的内容"
        page._refresh_queue()
        current = self.export(page)
        current.decisions_path.write_bytes(first.decisions_path.read_bytes())
        self.assertFalse(page.import_agent_decisions(str(current.decisions_path)))
        page.workspace.subtitle_path = str(self.base / "second-project.srt")
        self.assertFalse(page.import_agent_decisions(path))
        self.assertEqual(page.model.rowCount(), 2)
        page.workspace.subtitle_path = str(self.base / "review.srt")
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model._data["1"]["translated_subtitle"], "刚重译的内容")
        self.assertEqual(page.model._data["2"]["source_gap_id"], "g")
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model.rowCount(), 3)

    def test_manual_suggestions_stay_visible_and_cannot_apply_after_edits_or_media_relink(self):
        page = self.page()
        page.model.update_all(rows(note=""))
        pack = self.export(page, selected=[0, 1])
        path = write_decisions(pack, *(agent.AgentDecision(it.item_id, "replace", "medium", new_translation="旧建议")
                                       for it in pack.items))
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.queue_table.rowCount(), 2)
        page._selected_item = next(it for it in page._all_items if it.row_index == 0)
        media = self.base / "different.wav"
        media.write_bytes(b"relinked")
        page.workspace.audition_media_path = str(media)
        page._adopt_selected_agent_advisory()
        self.assertEqual(page.model._data["1"]["translated_subtitle"], "译文1")
        page.workspace.audition_media_path = None
        page.model.setData(page.model.index(0, 3), "我的定稿")
        self.export(page, selected=[0, 1])
        self.assertNotIn("manual-row:seg-1", page.workspace.agent_advisories)
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model._data["1"]["translated_subtitle"], "我的定稿")
        self.assertEqual(page.queue_table.rowCount(), 1)

    def test_explicitly_resubmitted_clean_row_can_receive_a_new_suggestion(self):
        page = self.page()
        page.model.update_all(rows(note=""))
        first = self.export(page, selected=[0, 1])
        iid = first.items[0].item_id
        self.assertTrue(page.import_agent_decisions(write_decisions(first, agent.AgentDecision(iid, "keep", "high"))))
        second = self.export(page, selected=[0, 1])
        self.assertTrue(page.import_agent_decisions(write_decisions(second, agent.AgentDecision(iid, "replace", "low", new_translation="再核对"))))
        self.assertEqual(page.queue_table.rowCount(), 1)
        self.assertEqual(page.workspace.agent_advisories[iid]["new_translation"], "再核对")
        self.assertEqual(page.model._data["1"]["translated_subtitle"], "译文1")

    def test_remap_unrelated_failure_and_skips_undo_then_preserve_later_edits(self):
        page = self.page(shared=True)
        data = rows()
        page.model.update_all(deepcopy(data))
        error = dict(row_key="2", stage="translate", reason="未完成")
        page.model.set_row_errors([error])
        translation = page.translation_interface
        translation._skip_translate_keys = {"2"}
        translation._skip_optimize_keys = {"1"}
        page.workspace.set_gap_scan_rows([gap()])
        pack = self.export(page)
        path = write_decisions(pack, agent.AgentDecision("gap:g", "insert_gap", "high", "待って", "Wait"))
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model._row_errors, {"3": {**error, "row_key": "3"}})
        self.assertEqual(translation._skip_translate_keys, {"3"})
        self.assertEqual(translation._skip_optimize_keys, {"1"})
        self.assertTrue(page.undo_last_agent_review())
        self.assertEqual(page.model._row_errors, {"2": error})
        self.assertEqual(translation._skip_translate_keys, {"2"})
        self.assertEqual([cue.gap_id for cue in page.workspace.gap_scan_rows], ["g"])
        self.assertEqual(page.model._data, data)
        self.assertTrue(page.import_agent_decisions(path))
        page.model.setData(page.model.index(2, 3), "后来手工改的")
        self.assertFalse(page.undo_last_agent_review())
        self.assertEqual(page.model._data["3"]["translated_subtitle"], "后来手工改的")

    def test_merged_alerts_close_together_and_new_manual_flag_reopens(self):
        page = self.page()
        page.model.update_all(rows(1))
        evidence = ASRVerificationEvidence("v", segment_id="seg-1", start_ms=1000, end_ms=2000,
                                           suspect_type="disagreement", error_category="recognition_error",
                                           primary_text="台詞1", secondary_text="おかしい", reason_codes=["disagreement"])
        page.workspace.set_shadow_report(SimpleNamespace(evidence=[evidence], audio_hash="a"))
        pack = self.export(page)
        self.assertEqual(set(pack.items[0].alert_ids), {"verifier:v", "tr-note:seg-1"})
        self.assertTrue(page.import_agent_decisions(write_decisions(pack, agent.AgentDecision(pack.items[0].item_id, "keep", "high"))))
        self.assertEqual(page.queue_table.rowCount(), 0)
        self.assertEqual(page.workspace.dismissed_review_ids, set(pack.items[0].alert_keys.values()))
        self.assertEqual(page.flag_rows_uncertain([0]), 1)
        self.assertEqual([it.item_id for it in self.export(page).items], ["tr-note:seg-1"])

    def test_first_save_and_reopen_keep_asr_language_ignored_sound_and_gap_link(self):
        cfg.set(cfg.subtitle_layout, "原文在上", save=False)
        sub = self.base / "review.srt"
        sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n雨の刃\n\n2\n00:00:03,000 --> 00:00:04,000\nパチパチ\n", encoding="utf-8")
        page = self.page()
        self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
        row_pack = self.export(page, selected=[0, 1])
        original_sid = row_pack.items[0].segment_id
        row_path = write_decisions(row_pack, agent.AgentDecision(row_pack.items[0].item_id, "replace", "high", "破滅の刃", "Doom Blade"),
                                    agent.AgentDecision(row_pack.items[1].item_id, "mark_ignored", "high"))
        # Reopen the original SRT before its first save, exactly as a delayed interactive review might.
        self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
        self.assertTrue(page.import_agent_decisions(row_path))
        self.assertEqual(page.model._data["1"]["translated_subtitle"], "Doom Blade")
        page.workspace.gap_records = [gap().to_record()]
        page._refresh_queue()
        gap_pack = self.export(page)
        gap_path = write_decisions(gap_pack, agent.AgentDecision("gap:g", "insert_gap", "medium", "待って", "Wait"))
        self.assertTrue(page.import_agent_decisions(gap_path))
        page._selected_item = next(it for it in page._all_items if it.item_id == "gap:g")
        page._adopt_selected_agent_advisory()
        self.assertEqual(page.save_current_subtitle(notify=False), str(sub))
        self.assertNotIn("パチパチ", sub.read_text(encoding="utf-8-sig"))
        self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
        self.assertTrue(page.import_agent_decisions(gap_path))
        self.assertEqual(page.model.rowCount(), 3)
        self.assertEqual(page.model._data["2"]["source_gap_id"], "g")
        self.assertEqual(page.model._data["3"]["review_status"], "ignored")
        self.assertEqual(page.save_current_subtitle(notify=False), str(sub))
        state, _ = ProjectTranslationState.load(str(sub))
        self.assertEqual(state.segments[original_sid]["original_asr_text"], "雨の刃")
        self.assertEqual(state.segments[original_sid]["current_source_text"], "破滅の刃")
        self.assertEqual(state.segments[original_sid]["translation_language"], "英语")
        self.assertEqual(page.model._data["2"]["translation_language"], "英语")
        self.assertEqual(load_gap_store(str(sub))["records"][0]["resolution"], "accepted")

    def test_bound_shadow_clip_covers_current_row_and_rejects_old_partial_clip(self):
        page = self.page()
        media = self.base / "tone.wav"
        samples = array("h", [0]) * (16 * 16000)
        samples[12 * 16000:14 * 16000] = array("h", [0, 10000, 0, -10000]) * 8000
        with wave.open(str(media), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(samples.tobytes())
        page.workspace.audition_media_path = str(media)
        data = rows()
        data["1"].update(start_time=6000, end_time=10100)
        data["2"].update(start_time=15500, end_time=16000, translation_note="")
        page.model.update_all(data)
        earlier = ASRVerificationEvidence("old", segment_id="seg-1", start_ms=6000, end_ms=10100,
                                          error_category="recognition_error", primary_text="台詞1",
                                          secondary_text="違う", suspect_type="disagreement")
        page.workspace.set_shadow_report(SimpleNamespace(evidence=[earlier], audio_hash=""))
        self.assertTrue(page.model.set_row_timing(0, 10000, 15000))
        args = page._build_agent_export_kwargs()
        args.update(slice_audio=True, boost_audio=False)
        pack = agent.export_agent_review_pack(**args)
        original_manifest = json.loads(pack.manifest_path.read_text(encoding="utf-8"))
        entry = original_manifest["items"][0]
        self.assertEqual((entry["audio_start_ms"], entry["audio_end_ms"]), (10000, 15000))
        self.assertEqual(entry["alert_spans"]["verifier:old"], [6000, 10100])
        with wave.open(str(pack.pack_dir / entry["audio_clip"]), "rb") as wav:
            actual_clip = array("h")
            actual_clip.frombytes(wav.readframes(wav.getnframes()))
            self.assertEqual(wav.getnframes(), 7 * 16000)
        self.assertGreater(max(actual_clip), 0)

        legacy = deepcopy(original_manifest)
        for field in ("audio_start_ms", "audio_end_ms"):
            del legacy["items"][0][field]
        legacy["items"][0].update(start_ms=6000, end_ms=10100)
        pack.manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
        path = write_decisions(pack, agent.AgentDecision(entry["item_id"], "delete", "high"))
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model.rowCount(), 2)
        pack.manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model.rowCount(), 1)

    def test_manual_source_adoption_protects_the_row_until_explicitly_reflagged(self):
        page = self.page(shared=True)
        data = rows()
        data["1"].update(original_subtitle="雨の刃", corrected_text="破滅の刃", edit_origin="llm",
                         translation_note="专名需复核\n人工试听存疑：发音")
        page.model.update_all(data)
        page.adopt_corrected_rows([0])
        confirmed = page.model._data["1"]
        self.assertEqual((confirmed["original_subtitle"], confirmed["original_asr_text"]), ("破滅の刃", "雨の刃"))
        self.assertEqual(confirmed["edit_origin"], "user_edited")
        self.assertNotIn("seg-1", {item.segment_id for item in self.export(page).items})
        self.assertNotIn("seg-1", {item.segment_id for item in self.export(page, selected=[0, 1]).items})
        page.flag_rows_uncertain([0])
        self.assertIn("seg-1", {item.segment_id for item in self.export(page).items})

    def test_failed_worker_output_cannot_be_imported_and_successful_output_is_verified(self):
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.base / "local")}))
        page = self.page()
        page.model.update_all(rows())
        script = self.base / "local CLI.py"
        script.write_text(
            "import json,sys\nfrom pathlib import Path\n"
            "m=json.loads(Path('manifest.json').read_text(encoding='utf-8'))\n"
            "decision=dict(item_id=m['items'][0]['item_id'], action='delete', confidence='high')\n"
            "Path('decisions.json').write_text(json.dumps(dict(schema_version=m['schema_version'], batch_id=m['batch_id'], decisions=[decision])), encoding='utf-8')\n"
            "raise SystemExit(int(sys.argv[1]))\n",
            encoding="utf-8",
        )
        cfg.set(cfg.agent_review_backend, "custom", save=False)
        template = f'"{sys.executable}" "{script}"'
        cfg.set(cfg.agent_review_custom_cmd, f"{template} 7", save=False)
        page.start_agent_cli_review()
        self.assertTrue(page._local_worker.wait(10000))
        self.app.processEvents()
        self.assertEqual(page.model.rowCount(), 2)
        root = managed_cli_pack_root(page.workspace.subtitle_path, None, page.workspace.agent_session_id)
        failed = next(root.glob("batch-*/decisions.json"))
        self.assertFalse((failed.parent / agent.AGENT_CLI_RESULT_RECEIPT).exists())
        self.assertFalse(page.import_agent_decisions())
        self.assertFalse(page.import_agent_decisions(str(failed)))
        self.assertEqual(page.model.rowCount(), 2)

        cfg.set(cfg.agent_review_custom_cmd, f"{template} 0", save=False)
        page.start_agent_cli_review()
        self.assertTrue(page._local_worker.wait(10000))
        self.app.processEvents()
        self.assertEqual(page.model.rowCount(), 1)
        valid = Path(page.workspace.last_agent_pack_dir) / "decisions.json"
        self.assertEqual(len(agent.load_agent_decisions(valid, require_cli_result=True).decisions), 1)
        payload = json.loads(valid.read_text(encoding="utf-8"))
        payload["decisions"][0]["item_id"] = "tr-note:seg-2"
        valid.write_text(json.dumps(payload), encoding="utf-8")
        self.assertFalse(page.import_agent_decisions(str(valid)))
        self.assertEqual(page.model._data["1"]["segment_id"], "seg-2")

    def test_rescan_in_translation_page_replaces_old_candidates_and_invalidates_undo(self):
        page = self.page(shared=True)
        media = self.base / "linked.wav"
        media.write_bytes(b"test media")
        page.workspace.audition_media_path = str(media)
        page.model.update_all(rows())
        old = gap()
        page.workspace.set_gap_review_state([old.to_record()], scan_rows=[old])
        pack = self.export(page)
        path = write_decisions(pack, agent.AgentDecision("gap:g", "insert_gap", "high", "待って", "Wait"))
        replacement = self.export(page)
        self.assertTrue(page.import_agent_decisions(write_decisions(
            replacement, agent.AgentDecision("tr-note:seg-1", "replace", "high", new_translation="Checked"))))
        self.assertTrue(page._has_agent_undo())

        newer = {**old.to_record(), "start_ms": 2400, "end_ms": 2950, "suggested_text": "違う候補"}
        with (patch("app.components.gap_review_dialog.GapReviewDialog") as factory,
              patch("app.view.subtitle_interface.TaskFactory.create_transcribe_task")):
            dialog = factory.return_value
            dialog.exec_.return_value = 0
            dialog.gap_records.return_value = [newer]
            page.translation_interface.review_speech_gaps()
        self.assertFalse(page.undo_last_agent_review())
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model.rowCount(), 2)
        self.assertEqual(page.workspace.gap_records, [newer])
        current_gap = next(item for item in page._all_items if item.item_id == "gap:g")
        self.assertEqual((current_gap.start_ms, current_gap.end_ms, current_gap.official_text), (2400, 2950, "違う候補"))

    def test_delete_last_row_saves_and_reopens_an_empty_project(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                sub = self.base / ("shared.srt" if shared else "standalone.srt")
                sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nご視聴ありがとうございました\n", encoding="utf-8")
                page = self.page(shared=shared)
                self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
                pack = self.export(page)
                self.assertTrue(page.import_agent_decisions(write_decisions(
                    pack, agent.AgentDecision(pack.items[0].item_id, "delete", "high"))))
                self.assertEqual(page.model.rowCount(), 0)
                self.assertEqual(page.save_current_subtitle(notify=False), str(sub))
                self.assertEqual(sub.read_text(encoding="utf-8"), "")
                self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
                self.assertEqual(page.model.rowCount(), 0)

    def test_ordinary_first_save_does_not_invalidate_unchanged_row(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                sub = self.base / ("shared.srt" if shared else "standalone.srt")
                sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nご視聴ありがとうございました\n", encoding="utf-8")
                page = self.page(shared=shared)
                self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
                pack = self.export(page)
                path = write_decisions(pack, agent.AgentDecision(pack.items[0].item_id, "replace", "high",
                                                                new_translation="Thanks for watching"))
                self.assertEqual(page.save_current_subtitle(notify=False), str(sub))
                self.assertEqual(page.model._data["1"]["review_status"], "pending")
                self.assertTrue(page.import_agent_decisions(path))
                self.assertEqual(page.model._data["1"]["translated_subtitle"], "Thanks for watching")

    def test_new_failure_is_visible_and_a_prior_failure_cannot_clear_it(self):
        page = self.page()
        page.model.update_all(rows(1, note=""))
        page.model.set_row_errors([dict(row_key="1", stage="translate", reason="第一次超时")])
        first = self.export(page)
        path = write_decisions(first, agent.AgentDecision(first.items[0].item_id, "keep", "high"))
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.queue_table.rowCount(), 0)

        failure = dict(row_key="1", stage="optimize", reason="校正失败")
        page.model.set_row_errors([failure])
        second = self.export(page)
        self.assertEqual(len(second.items), 1)
        self.assertEqual(page.queue_table.rowCount(), 1)
        self.assertNotEqual(first.items[0].alert_keys, second.items[0].alert_keys)
        self.assertTrue(page.import_agent_decisions(path))
        self.assertEqual(page.model.row_error(0), failure)
        # Repeating the same failure is still a new occurrence.
        page.model.set_row_errors([failure])
        self.assertTrue(page.import_agent_decisions(write_decisions(
            second, agent.AgentDecision(second.items[0].item_id, "keep", "high"))))
        self.assertEqual(page.model.row_error(0), failure)
        latest = self.export(page)
        suggestion = agent.AgentDecision(latest.items[0].item_id, "delete", "medium")
        self.assertTrue(page.import_agent_decisions(write_decisions(latest, suggestion)))
        self.assertIn(suggestion.item_id, page.workspace.agent_advisories)
        page.model.clear_row_errors()
        self.assertNotIn(suggestion.item_id, page.workspace.agent_advisories)

    def test_kept_heuristic_stays_resolved_after_reopen_until_evidence_changes(self):
        sub = self.base / "verified.srt"
        sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nご視聴ありがとうございました\n", encoding="utf-8")
        page = self.page(shared=True)
        self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
        pack = self.export(page)
        self.assertTrue(page.import_agent_decisions(write_decisions(pack, agent.AgentDecision(pack.items[0].item_id, "keep", "high"))))
        self.assertEqual(page.save_current_subtitle(notify=False), str(sub))
        self.assertTrue(page.load_subtitle_file(str(sub), layout="原文在上"))
        self.assertEqual(page.model._data["1"]["review_status"], "reviewed")
        self.assertEqual(self.export(page).item_count, 0)
        self.assertTrue(page.model.set_row_timing(0, 1050, 2050))
        self.assertEqual(self.export(page).item_count, 1)

    def test_gap_sidecar_is_published_while_the_project_lock_is_held(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                sub = self.base / ("shared.srt" if shared else "standalone.srt")
                sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n前の行\n\n2\n00:00:03,000 --> 00:00:04,000\n次の行\n",
                               encoding="utf-8")
                save_gap_store(sub, [gap().to_record()], subtitles=ASRData.from_subtitle_file(str(sub)).segments)
                left, right = self.page(shared=shared), self.page(shared=shared)
                self.assertTrue(left.load_subtitle_file(str(sub), layout="原文在上"))
                left.model.setData(left.model.index(0, 3), "First")
                state_path = left.workspace.state_snapshot[0]

                def save_under_lock(path, records, *, subtitles):
                    other = QLockFile(str(state_path) + ".lock")
                    acquired = other.tryLock(0)
                    if acquired:
                        other.unlock()
                    self.assertFalse(acquired)
                    return save_gap_store(path, records, subtitles=subtitles)

                with patch("app.application.project_service.save_gap_store", side_effect=save_under_lock) as save:
                    self.assertEqual(left.save_current_subtitle(notify=False), str(sub))
                    self.assertTrue(right.load_subtitle_file(str(sub), layout="原文在上"))
                    pack = self.export(right)
                    path = write_decisions(pack, agent.AgentDecision("gap:g", "keep", "high"))
                    self.assertTrue(right.import_agent_decisions(path))
                    self.assertEqual(right.save_current_subtitle(notify=False), str(sub))
                    self.assertEqual(save.call_count, 2)
                self.assertIsNone(left.save_current_subtitle(notify=False))
                self.assertEqual(load_gap_store(sub)["records"][0]["resolution"], "dismissed")
