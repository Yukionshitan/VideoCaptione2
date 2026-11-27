"""Phase 3A/3B integration & invariant tests:
1. Frozen dp-calibrated-v1 config snapshot lock.
2. segmentation_backend=legacy/dp_experimental default & TaskFactory wiring.
3. Raw ASR cache isolation: toggling legacy <-> dp_experimental never re-runs GPU ASR.
4. No double-splitting: JapaneseSegmentRefiner & LLM SubtitleSplitter skipped when DP succeeds.
5. Safe fallback with explicit fallback_reason on missing word timing / schema mismatch / tampered L1.
6. Protection of manually edited or frozen subtitles from background DP re-segmentation.
7. Shadow Mode ASRVerifier project persistence, Gap Review deduplication, and read-only UI v1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
from array import array

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from qt_test_support import application as qt_application
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QAbstractItemView, QStyleOptionViewItem
from qfluentwidgets import Theme, qconfig, setTheme

from app.components.page_style import DesignTokens
from app.components.shadow_verifier_dialog import ShadowVerifierDialog
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_UNKNOWN,
)
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack,
    ASRVerificationEvidence,
    DerivedVerificationEvidence,
    RawASREvidence,
    RawSegmentEvidence,
    RawWordEvidence,
    SubtitleCueProjection,
    SubtitleProjectionEvidence,
    build_from_faster_whisper,
    build_from_segments,
    project_evidence_path,
)
from app.core.bk_asr.asr_verifier import (
    ASRVerifier,
    ASRVerifierReport,
    deduplicate_against_gap_review,
    load_project_shadow_verifier,
    save_project_shadow_verifier,
)
from app.core.bk_asr.base import BaseASR
from app.core.bk_asr.dp_segmenter import (
    DP_CALIBRATED_V1_CONFIG,
    DP_CALIBRATED_V1_DIGEST,
    DP_CALIBRATED_V1_VERSION,
)
from app.core.bk_asr.segmentation_router import (
    POST_FILTER_RAW_PROJECTION_VERSION,
    apply_segmentation_backend,
    is_dp_segmented_track,
)
from app.core.entities import (
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SEGMENTATION_BACKEND_LEGACY,
    SubtitleConfig,
    SubtitleTask,
    TranscribeConfig,
)
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.thread.subtitle_thread import SubtitleThread


def _write_silence_wav(path: Path, ms: int = 2000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(array("h", [0] * (ms * 16)).tobytes())


def _sample_metadata_and_srt():
    # Mirrors START-606-C katakana chop so legacy vs DP produce distinct projections
    words = [
        {"word": "実", "start": 0.0, "end": 0.3, "probability": 0.98},
        {"word": "は、", "start": 0.3, "end": 0.6, "probability": 0.99},
        {"word": "君", "start": 0.7, "end": 1.0, "probability": 0.96},
        {"word": "た", "start": 1.0, "end": 1.2, "probability": 0.95},
        {"word": "ち", "start": 1.2, "end": 1.4, "probability": 0.99},
        {"word": "の", "start": 1.4, "end": 1.5, "probability": 0.99},
        {"word": "ホ", "start": 1.5, "end": 1.65, "probability": 0.99},
        {"word": "テ", "start": 1.65, "end": 1.8, "probability": 1.0},
        {"word": "ル", "start": 1.8, "end": 1.9, "probability": 1.0},
        {"word": "に", "start": 1.9, "end": 2.05, "probability": 0.99},
        {"word": "導", "start": 2.05, "end": 2.4, "probability": 0.98},
        {"word": "入", "start": 2.4, "end": 2.7, "probability": 1.0},
        {"word": "予", "start": 2.7, "end": 2.9, "probability": 0.99},
        {"word": "定", "start": 2.9, "end": 3.1, "probability": 1.0},
        {"word": "の", "start": 3.1, "end": 3.3, "probability": 0.99},
        {"word": "新", "start": 3.3, "end": 4.45, "probability": 0.78},
        {"word": "規", "start": 4.45, "end": 4.8, "probability": 1.0},
        {"word": "顧", "start": 4.8, "end": 5.0, "probability": 1.0},
        {"word": "客", "start": 5.0, "end": 5.2, "probability": 1.0},
        {"word": "管", "start": 5.2, "end": 5.5, "probability": 0.99},
        {"word": "理", "start": 5.5, "end": 5.7, "probability": 1.0},
        {"word": "タ", "start": 5.7, "end": 5.8, "probability": 0.99},
        {"word": "ブ", "start": 5.8, "end": 5.9, "probability": 1.0},
        {"word": "レ", "start": 5.9, "end": 6.0, "probability": 1.0},
        {"word": "ット", "start": 6.0, "end": 6.2, "probability": 1.0},
        {"word": "を", "start": 6.2, "end": 6.3, "probability": 0.95},
        {"word": "テ", "start": 6.3, "end": 6.5, "probability": 0.92},
        {"word": "スト", "start": 6.5, "end": 6.7, "probability": 1.0},
        {"word": "し", "start": 6.7, "end": 6.85, "probability": 0.97},
        {"word": "よう", "start": 6.85, "end": 7.0, "probability": 0.99},
        {"word": "と思", "start": 7.0, "end": 7.2, "probability": 0.99},
        {"word": "って", "start": 7.2, "end": 7.4, "probability": 0.99},
        {"word": "て。", "start": 7.4, "end": 7.6, "probability": 0.90},
    ]
    raw_meta = [{"start": 0.0, "end": 7.6, "text": "".join(w["word"] for w in words), "words": words}]
    legacy_cues = [
        ASRDataSeg("実は、君たちのホテルに導入予定の新規顧客管理タブレットをテ", 0, 6500),
        ASRDataSeg("ストしようと思ってて。", 6500, 7600),
    ]
    return raw_meta, legacy_cues, ASRData(legacy_cues).to_srt()


class _FakeWordASR(BaseASR):
    """Minimal BaseASR subclass verifying cache separation between raw ASR & DP projection."""

    requires_audio_bytes = False

    def __init__(self, audio_path, cache_dir, *, segmentation_backend="legacy", raw_run_counter=None):
        self._cache_dir = cache_dir
        self._raw_run_counter = raw_run_counter if raw_run_counter is not None else [0]
        self.language = "ja"
        self.max_line_width = 30
        super().__init__(audio_path, use_cache=True, segmentation_backend=segmentation_backend)
        self.cache_manager.db_manager.close()
        self.cache_manager = CacheManager(str(cache_dir))

    def _get_key(self):
        # Raw ASR cache key deliberately excludes segmentation_backend!
        return f"fake-raw-{self.crc32_hex}"

    def _make_segments(self, resp_data):
        return ASRData.from_srt(resp_data).segments

    def _run(self, callback=None, **kwargs):
        self._raw_run_counter[0] += 1
        meta, cues, raw_srt = _sample_metadata_and_srt()
        track = build_from_faster_whisper(
            metadata_segments=meta,
            kept_segments=cues,
            raw_srt=raw_srt,
            audio_sha256=self.audio_sha256,
            audio_crc32=self.crc32_hex,
            config_hash=self._config_hash(),
            cache_key=self._get_key(),
            model_name="fake-large-v3",
            language="ja",
            detected_language="ja",
        )
        if self.segmentation_backend == SEGMENTATION_BACKEND_DP_EXPERIMENTAL:
            track.subtitle_projection.projection_version = POST_FILTER_RAW_PROJECTION_VERSION
        self.last_evidence_track = track
        return raw_srt


class TestPhase3AIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = qt_application

    def test_frozen_dp_calibrated_v1_snapshot_matches_code(self):
        snap_path = ROOT / "benchmarks" / "phase2-dp-and-verifier" / "dp-calibrated-v1.snapshot.json"
        self.assertTrue(snap_path.is_file())
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        self.assertEqual(snap["version"], DP_CALIBRATED_V1_VERSION)
        self.assertEqual(snap["config_digest_sha256"], DP_CALIBRATED_V1_DIGEST)
        self.assertEqual(snap["config"], DP_CALIBRATED_V1_CONFIG.to_dict())
        dev_ids = [d["id"] for d in snap["dataset_partition"]["development_calibration_set"]]
        self.assertEqual(dev_ids, ["START-606-C", "MIMK-138-C"])

    def test_default_segmentation_backend_is_legacy(self):
        self.assertEqual(TranscribeConfig().segmentation_backend, SEGMENTATION_BACKEND_LEGACY)
        self.assertEqual(SubtitleConfig().segmentation_backend, SEGMENTATION_BACKEND_LEGACY)

    def test_cache_separation_toggling_legacy_and_dp_never_reruns_raw_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav = tmp_path / "demo.wav"
            _write_silence_wav(wav, ms=8000)
            cache_dir = tmp_path / "cache"
            counter = [0]

            # 1. Cold run with legacy (runs raw ASR once)
            asr_legacy = _FakeWordASR(str(wav), cache_dir, segmentation_backend="legacy", raw_run_counter=counter)
            try:
                res_legacy = asr_legacy.run()
            finally:
                asr_legacy.cache_manager.db_manager.close()
            self.assertEqual(counter[0], 1)
            self.assertEqual(res_legacy.evidence_track.subtitle_projection.backend_applied, "legacy")
            self.assertIn("タブレットをテ", res_legacy.segments[0].text)

            # 2. Switch to dp_experimental on same audio -> MUST hit cache (counter stays 1!)
            asr_dp = _FakeWordASR(str(wav), cache_dir, segmentation_backend="dp_experimental", raw_run_counter=counter)
            try:
                res_dp = asr_dp.run()
            finally:
                asr_dp.cache_manager.db_manager.close()
            self.assertEqual(counter[0], 1, "Switching to dp_experimental must reuse cached raw ASR!")
            self.assertTrue(is_dp_segmented_track(res_dp.evidence_track))
            self.assertEqual(res_dp.evidence_track.subtitle_projection.projection_version, DP_CALIBRATED_V1_VERSION)
            self.assertTrue(any("テスト" in s.text for s in res_dp.segments))
            self.assertEqual(
                res_dp.evidence_track.raw_evidence.raw_evidence_digest,
                res_legacy.evidence_track.raw_evidence.raw_evidence_digest,
            )

            # 3. Switch back to legacy -> STILL cache hit (counter stays 1!)
            asr_legacy2 = _FakeWordASR(str(wav), cache_dir, segmentation_backend="legacy", raw_run_counter=counter)
            try:
                res_legacy2 = asr_legacy2.run()
            finally:
                asr_legacy2.cache_manager.db_manager.close()
            self.assertEqual(counter[0], 1, "Switching back to legacy must reuse cached raw ASR!")
            self.assertEqual(res_legacy2.evidence_track.subtitle_projection.backend_applied, "legacy")

    def test_safe_fallbacks_with_explicit_reasons(self):
        meta, cues, raw_srt = _sample_metadata_and_srt()
        valid_track = build_from_faster_whisper(
            metadata_segments=meta, kept_segments=cues, raw_srt=raw_srt, language="ja"
        )

        # 1. Missing real word timing
        est_track = build_from_segments(segments=cues, timing_origin=TIMING_ORIGIN_ESTIMATED)
        segs1, tr1, out1 = apply_segmentation_backend(est_track, cues, requested_backend="dp_experimental")
        self.assertEqual(out1.backend_applied, "legacy")
        self.assertIn("unreliable_word_timing", out1.fallback_reason)
        self.assertEqual(len(segs1), len(cues))

        # 2. Legacy degraded cache
        deg_track = build_from_segments(
            segments=cues, timing_origin=TIMING_ORIGIN_UNKNOWN, legacy_cache_degraded=True
        )
        _s2, _t2, out2 = apply_segmentation_backend(deg_track, cues, requested_backend="dp_experimental")
        self.assertEqual(out2.backend_applied, "legacy")
        self.assertEqual(out2.fallback_reason, "legacy_cache_degraded")

        # 3. Future schema version mismatch
        future_dict = valid_track.to_dict()
        future_dict["evidence_schema_version"] = 99
        future_track = ASREvidenceTrack.from_dict(future_dict)
        _s3, _t3, out3 = apply_segmentation_backend(future_track, cues, requested_backend="dp_experimental")
        self.assertEqual(out3.backend_applied, "legacy")
        self.assertIn("evidence_schema_version_mismatch", out3.fallback_reason)

        # 4. Tampered Layer 1 raw_evidence_digest
        tampered_dict = valid_track.to_dict()
        tampered_dict["raw_evidence"]["raw_evidence_digest"] = "0" * 64
        tampered_track = ASREvidenceTrack.from_dict(tampered_dict)
        _s4, _t4, out4 = apply_segmentation_backend(tampered_track, cues, requested_backend="dp_experimental")
        self.assertEqual(out4.backend_applied, "legacy")
        self.assertEqual(out4.fallback_reason, "raw_evidence_integrity_failed")

        # 5. Unmappable frozen/manually edited project state refuses background DP overwrite
        fake_state = ProjectTranslationState(project_id="p1", project_label="demo")
        fake_state.segments["seg-frozen-unmapped"] = {"review_status": "frozen", "edit_origin": "user_edited"}
        _s5, _t5, out5 = apply_segmentation_backend(
            valid_track, cues, requested_backend="dp_experimental", project_state=fake_state
        )
        self.assertEqual(out5.backend_applied, "legacy")
        self.assertEqual(out5.fallback_reason, "protected_manual_or_frozen_subtitles_unmappable")

    def test_subtitle_thread_skips_llm_split_when_dp_backend_already_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sub_path = tmp_path / "demo.srt"
            out_path = tmp_path / "demo.out.srt"
            meta, cues, raw_srt = _sample_metadata_and_srt()
            raw_track = build_from_faster_whisper(
                metadata_segments=meta, kept_segments=cues, raw_srt=raw_srt, language="ja"
            )
            dp_segs, dp_track, outcome = apply_segmentation_backend(
                raw_track, cues, requested_backend="dp_experimental"
            )
            self.assertEqual(outcome.backend_applied, "dp_experimental")
            ASRData(dp_segs).to_srt(save_path=str(sub_path))
            ev_path, *_ = project_evidence_path(str(sub_path), None)
            dp_track.save(ev_path)

            cfg_sub = SubtitleConfig(
                need_split=True,
                need_optimize=False,
                need_translate=False,
                segmentation_backend=SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
                subtitle_layout="仅原文",
            )
            task = SubtitleTask(
                subtitle_path=str(sub_path),
                video_path=None,
                output_path=str(out_path),
                subtitle_config=cfg_sub,
                need_next_task=False,
            )
            thread = SubtitleThread(task)
            with patch("app.thread.subtitle_thread.SubtitleSplitter") as mock_splitter:
                thread.run()
                mock_splitter.assert_not_called()
            self.assertTrue(out_path.is_file())

    def test_shadow_dialog_theme_and_width_keep_subtitle_text_readable(self):
        evidence = ASRVerificationEvidence(
            evidence_id="example",
            start_ms=9123,
            end_ms=11780,
            primary_text="当前字幕内容",
            secondary_text="独立复听结果",
            reason_codes=["phrase_repetition_loop", "identical_consecutive_tokens", "secondary_not_run"],
        )
        report = ASRVerifierReport("sample", "shadow", [evidence], {}, {}, 0, 0, 0)
        previous_theme = qconfig.themeMode.value
        dialog = ShadowVerifierDialog(report)
        dialog.setAttribute(Qt.WA_DontShowOnScreen)
        try:
            dialog.show()
            for theme in (Theme.DARK, Theme.LIGHT, Theme.DARK):
                with self.subTest(theme=theme):
                    setTheme(theme, save=False)
                    qt_application.processEvents()
                    background = dialog.grab().toImage().pixelColor(5, 5)
                    self.assertEqual(background, DesignTokens.surface_dialog())
                    label_color = dialog.notice_label.palette().color(QPalette.WindowText)
                    self.assertGreater(abs(background.lightness() - label_color.lightness()), 160)
                    cell = QStyleOptionViewItem()
                    table_index = dialog.table.model().index(0, 2)
                    dialog.table.itemDelegate().initStyleOption(cell, table_index)
                    table_color = cell.palette.color(QPalette.Text)
                    self.assertGreater(abs(background.lightness() - table_color.lightness()), 160)
                    for column in (2, 3):
                        self.assertGreaterEqual(dialog.table.columnWidth(column), 180)
            reason_cell = dialog.table.item(0, 4)
            self.assertEqual(reason_cell.toolTip(), reason_cell.text())
        finally:
            dialog.close()
            dialog.deleteLater()
            setTheme(previous_theme, save=False)

    def test_shadow_verifier_persistence_dedup_and_readonly_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sub_path = tmp_path / "demo.srt"
            sub_path.write_text("1\n00:00:01,000 --> 00:00:02,000\nテスト。\n", encoding="utf-8")

            evs = [
                ASRVerificationEvidence(
                    evidence_id="ev-gap-dup",
                    asr_run_id="asr-run-1",
                    gap_id="gap-001",
                    start_ms=5000,
                    end_ms=7000,
                    suspect_type="gap",
                    error_category="missing_speech",
                    primary_text="",
                    secondary_text="洗脳を開始します。",
                    energy_db=-34.0,
                    decision="shadow_candidate_missing",
                    reason_codes=["gap_inter_cue", "qwen_speech_confirmed"],
                    mode="shadow",
                ),
                ASRVerificationEvidence(
                    evidence_id="ev-gap-unique",
                    asr_run_id="asr-run-1",
                    gap_id="gap-002",
                    start_ms=15000,
                    end_ms=17000,
                    suspect_type="gap",
                    error_category="missing_speech",
                    primary_text="",
                    secondary_text="抵抗確認。",
                    energy_db=-31.0,
                    decision="shadow_candidate_missing",
                    reason_codes=["gap_inter_cue", "qwen_speech_confirmed"],
                    mode="shadow",
                ),
                ASRVerificationEvidence(
                    evidence_id="ev-rep-1",
                    asr_run_id="asr-run-1",
                    segment_id="seg-38",
                    start_ms=25000,
                    end_ms=26500,
                    suspect_type="repetition",
                    error_category="recognition_error",
                    primary_text="おおおおおおおおおお",
                    secondary_text="おお。",
                    energy_db=-35.0,
                    decision="shadow_candidate_recognition_error",
                    reason_codes=["single_kana_loop"],
                    mode="shadow",
                ),
                ASRVerificationEvidence(
                    evidence_id="ev-align-1",
                    asr_run_id="asr-run-1",
                    segment_id="seg-67",
                    start_ms=52000,
                    end_ms=54800,
                    suspect_type="alignment_anomaly",
                    error_category="alignment_anomaly",
                    primary_text="脳",
                    secondary_text="",
                    decision="shadow_logged",
                    reason_codes=["stretched_short_word"],
                    mode="shadow",
                ),
            ]
            gap_records = [
                {
                    "gap_id": "gap-existing-time-overlap",
                    "start_ms": 5200,
                    "end_ms": 6900,
                    "audio_hash": "abc123",
                    "resolution": "pending",
                }
            ]
            dedup_summary = deduplicate_against_gap_review(evs, gap_records, audio_hash="abc123")
            self.assertEqual(dedup_summary["covered_by_gap_review"], 1)
            self.assertEqual(dedup_summary["unique_missing_evidence"], 1)
            self.assertEqual(evs[0].dedup_status, "covered_by_gap_review")
            self.assertEqual(evs[0].linked_gap_id, "gap-existing-time-overlap")
            self.assertEqual(evs[1].dedup_status, "unique")

            report = ASRVerifierReport(
                verifier_version="asr-verifier-v1-shadow",
                mode="shadow",
                asr_run_id="asr-run-1",
                audio_hash="abc123",
                evidence_revision="evrev-1-deadbeef",
                evidence=evs,
                telemetry={},
                gap_dedup_summary=dedup_summary,
                summary={
                    "total_evidence": len(evs),
                    "by_error_category": {
                        "missing_speech": 2,
                        "recognition_error": 1,
                        "alignment_anomaly": 1,
                    },
                    "by_decision": {"shadow_noise_suppressed": 0},
                },
                elapsed_ms=12.5,
                secondary_decode_count=2,
                secondary_elapsed_ms=10.0,
            )

            # Persistence round-trip with monotonic revision bump
            saved_path = save_project_shadow_verifier(report, str(sub_path))
            self.assertTrue(saved_path.is_file())
            loaded, _ = load_project_shadow_verifier(str(sub_path))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.asr_run_id, "asr-run-1")
            self.assertEqual(loaded.audio_hash, "abc123")
            self.assertEqual(loaded.verifier_version, "asr-verifier-v1-shadow")
            self.assertEqual(loaded.mode, "shadow")
            self.assertEqual(len(loaded.evidence), 4)

            # Read-only UI v1 verification
            dlg = ShadowVerifierDialog(loaded, media_path=None)
            try:
                # 1. Table must be strictly non-editable
                self.assertEqual(dlg.table.editTriggers(), QAbstractItemView.NoEditTriggers)
                # 2. Notice must warn read-only & agreement != correctness
                self.assertIn("模型一致不等于正确", dlg.notice_label.text())
                # 3. Default hides Gap Review duplicate -> 3 visible items (ev-gap-unique, ev-rep-1, ev-align-1)
                self.assertEqual(dlg.table.rowCount(), 3)
                # 4. Unchecking hide_gap_dup reveals all 4
                dlg.hide_gap_dup_checkbox.setChecked(False)
                self.assertEqual(dlg.table.rowCount(), 4)
                # 5. Category filter works
                dlg._set_category_filter("recognition_error")
                self.assertEqual(dlg.table.rowCount(), 1)
                self.assertEqual(dlg.table.item(0, 2).text(), "おおおおおおおおおお")
                self.assertEqual(dlg.table.item(0, 3).text(), "おお。")
                # 6. Locate signal emits exact timestamp & segment_id
                located = []
                dlg.locate_requested.connect(lambda ms, sid: located.append((ms, sid)))
                dlg.table.selectRow(0)
                dlg.locate_selected()
                self.assertEqual(located, [(25000, "seg-38")])
            finally:
                dlg.close()
                dlg.deleteLater()


if __name__ == "__main__":
    unittest.main()
