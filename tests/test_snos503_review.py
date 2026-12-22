"""Small offline regressions derived from SNOS-503. No production data is opened."""
from array import array
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application  # noqa: F401
from app.application.project_service import ProjectService
from app.components.subtitle_table_model import SubtitleTableModel
from app.components.subtitle_edit_controls import confirm_subtitle_output, output_review_summary
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack, ASRVerificationEvidence, DerivedVerificationEvidence, RawASREvidence,
    RawWordEvidence, SubtitleCueProjection, SubtitleProjectionEvidence, TIMING_ORIGIN_REAL_WORD, project_evidence_path,
)
from app.core.bk_asr.asr_verifier import ASRVerifier, SecondaryVerificationResult
from app.core.bk_asr.gap_verifier import GapReviewCue, TIER_AGREED
from app.core.bk_asr.hallucination_audit import weak_repetition_regions
from app.core.bk_asr.japanese_segment_refiner import JapaneseSegmentRefiner
from app.core.subtitle_processor.agent_reviewer import AgentDecision, AgentDecisionBundle
from app.core.subtitle_processor.agent_review.packer import select_agent_review_items, validate_agent_manifest_items
from app.core.subtitle_processor.auto_glossary import (
    _filter_and_validate_entries, _parse_confirmed_person_anchors, extract_recurring_terms,
)
from app.core.subtitle_processor.rate_limit import BatchTransportError, RateLimitRegistry, retry_time_hint
from app.core.subtitle_processor.review_queue import build_review_queue
from app.core.subtitle_processor.semantic_review import scan_subtitles, semantic_coverage
from app.core.subtitle_processor.translation_context import GlossaryEntry, ProjectTranslationContext
from app.core.subtitle_processor.translation_state import ProjectTranslationState, StateConflictError
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_workspace import SubtitleWorkspace
from app.thread.retranslate_rows_thread import RetranslateRowsThread
from app.view.subtitle_review_interface import SubtitleReviewInterface

LANG = "简体中文"


def row(i, text="おはよう", **kwargs):
    values = dict(segment_id=f"s{i}", start_time=i * 1000, end_time=i * 1000 + 1000,
                  original_subtitle=text, translated_subtitle="早上好", review_status="pending")
    return {**values, **kwargs}


def response(*issues):
    return NS(choices=[NS(message=NS(content=json.dumps({"issues": issues})), finish_reason="stop")])


def scan(rows, reply, **kwargs):
    def create(**kw):
        return reply([r[0] for r in json.loads(kw["messages"][1]["content"])["rows"]])
    return scan_subtitles(rows, language=LANG, client=NS(chat=NS(completions=NS(create=create))), **kwargs)


def track_for(rows, probability=.2):
    words, cues = [], []
    for i, (start, end, text) in enumerate(rows):
        words.append(RawWordEvidence(f"w{i}", i, text, start, end, probability, TIMING_ORIGIN_REAL_WORD))
        cues.append(SubtitleCueProjection(i + 1, start, end, text, f"s{i}", TIMING_ORIGIN_REAL_WORD,
                                          "exact_word_mapped", [f"w{i}"]))
    return ASREvidenceTrack(
        "sn", language="ja", audio_duration_ms=rows[-1][1], timing_origin=TIMING_ORIGIN_REAL_WORD,
        raw_evidence=RawASREvidence(words=tuple(words)),
        derived_verification=DerivedVerificationEvidence(effective_word_ids=[w.word_id for w in words]),
        subtitle_projection=SubtitleProjectionEvidence(cues=cues),
    )


def quiet_audio(path, duration, bursts=(), amplitude=350):
    samples = array("h", [0]) * (duration * 16)
    for start, end in bursts:
        samples[start * 16:end * 16] = array("h", [amplitude, -amplitude]) * ((end - start) * 8)
    with wave.open(str(path), "wb") as fp:
        fp.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        fp.writeframes(samples.tobytes())


class ScreeningTests(unittest.TestCase):
    def test_concurrent_checkpoints_and_normalized_endpoint(self):
        gate = threading.Barrier(2)
        workers, writes = set(), []
        rows = [row(i) for i in range(301)]
        config = NS(thread_num=2, base_url=" https://example.invalid/v1/ ", llm_model="offline")
        from app.core.utils.atomic_io import atomic_write_json

        def reply(ids):
            workers.add(threading.get_ident())
            gate.wait(timeout=4)
            answer = response()
            answer.choices[0].message.content = '检查完成。\n```json\n{"issues":[]}\n```\n以上是结果。'
            return answer

        def save(path, data, **kwargs):
            writes.append((threading.get_ident(), len(data)))
            atomic_write_json(path, data, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch("app.config.CACHE_PATH", tmp), patch(
                "app.core.subtitle_processor.semantic_review.atomic_write_json", side_effect=save):
            report = scan(rows, reply, config=config, cache_scope="concurrent")
            self.assertEqual(report.scanned, len(rows), report.warning)
            self.assertEqual(len(workers), 2)
            self.assertEqual(len(writes), 4)
            self.assertEqual({tid for tid, _ in writes}, {threading.get_ident()})
            self.assertEqual(writes[-1][1], len(rows))
            self.assertEqual([result[0] for result in report.results], [r["segment_id"] for r in rows])
            config.base_url = "https://example.invalid/v1"
            again = scan(rows, lambda _: self.fail("checkpoint missed"), config=config, cache_scope="concurrent")
            self.assertEqual(again.results, report.results)
            self.assertEqual(len(writes), 4)

    def test_ambiguous_or_truncated_json_is_never_clean(self):
        from app.core.subtitle_processor.semantic_review import _parse_issues
        for text in ('{"issues":[]} {"issues":[]}', '[{"issues":[]}]', '{"data":{"issues":[]}',
                     '{"issues":[{"id":4,"kind":"name","reason":"bad"}]}'):
            with self.assertRaises(ValueError):
                _parse_issues(text, {1})

    def test_overload_deferred_500_not_replayed_successful_clean_rows_covered(self):
        calls = []

        def reply(ids):
            calls.append(ids[0])
            if ids[0] in (1, 101, 201) and calls.count(ids[0]) == 1:
                raise BatchTransportError("overload", status_code={1: 503, 101: 500, 201: 429}[ids[0]])
            return response()

        rows = [row(i) for i in range(301)]
        report = scan(rows, reply)
        self.assertEqual(calls, [1, 101, 201, 301, 1, 201])
        self.assertEqual(semantic_coverage(report, rows, LANG), (201, 301))
        self.assertTrue(report.warning)
        final = scan(rows, reply, previous=report)
        self.assertEqual(calls[-1], 101)
        self.assertEqual(final.scanned, 301)
        self.assertFalse(final.warning)

    def test_invalid_reply_bisected_then_resume_and_context_change(self):
        rows = [row(i) for i in range(4)]
        ctx = ProjectTranslationContext("sn", target_language=LANG)
        sent = []

        def reply(ids):
            sent.append(ids)
            if len(ids) == 4:
                return response(dict(id=45, kind="name", reason="越界"))
            if ids[0] == 3:
                raise BatchTransportError("bad gateway", status_code=502)
            return response(dict(id=1, kind="name", reason="称呼存疑"))

        with tempfile.TemporaryDirectory() as temp, patch("app.config.CACHE_PATH", temp):
            r = scan(rows, reply, cache_scope="sn", context=ctx)
            self.assertEqual((r.scanned, sent), (2, [[1, 2, 3, 4], [1, 2], [3, 4]]))
            sent.clear()
            r = scan(rows, reply, cache_scope="sn", context=deepcopy(ctx))
            self.assertEqual(sent, [[3, 4]])
            self.assertEqual([f.segment_id for f in r.findings], ["s0"])
            rows[0]["translated_subtitle"] = "换了"
            self.assertEqual(semantic_coverage(r, rows, LANG, ctx), (1, 4))
            sent.clear()
            clean = scan(rows, lambda ids: sent.append(ids) or response(), cache_scope="sn", context=ctx, previous=r)
            self.assertEqual(sent, [[1], [3, 4]])
            self.assertFalse(clean.findings)
            ctx.background = "服装展示"
            self.assertEqual(semantic_coverage(clean, rows, LANG, ctx), (0, 4))
            other = scan(rows, lambda ids: sent.append(ids) or response(), cache_scope="sn", context=ctx)
            self.assertEqual(sent[-1], [1, 2, 3, 4])
            self.assertEqual(other.scanned, 4)

    def test_freeze_and_glossary_hit_count_changes_keep_unedited_rows(self):
        rows = [row(0, "サリさん"), row(1, "サリ"), row(2)]
        ctx = ProjectTranslationContext("sn", target_language=LANG,
                                        glossary=[GlossaryEntry("サリ", "沙莉", category="人名")])
        sent = []
        report = scan(rows, lambda ids: response(), context=ctx)
        for r in rows:
            r["review_status"] = "frozen"
        rows[0]["corrected_text"] = "未采纳"
        self.assertEqual(semantic_coverage(report, rows, LANG, ctx), (3, 3))
        rows[1]["original_subtitle"] = "ありがとう"
        result = scan(rows, lambda ids: sent.append(ids) or response(), previous=report, context=ctx)
        self.assertEqual((sent, result.scanned), ([[2]], 3))
        self.assertIn("仅命中 1 行", result.findings[0].reason)
        rows[1]["review_status"] = "ignored"
        self.assertEqual(semantic_coverage(result, rows, LANG, ctx), (2, 2))

    def test_retranslation_respects_long_cooldown_and_still_uses_resume_cache(self):
        service = TranslatorServiceEnum.OPENAI
        cfg = NS(base_url="https://example.invalid", api_key="first", thread_num=2, batch_size=10,
                 custom_prompt_text="", need_reflect=False, use_cache=True, target_language=LANG, llm_model="mock")
        worker = RetranslateRowsThread([0], {"1": row(0)}, cfg)
        with patch.object(RateLimitRegistry, "_buckets", {}), patch(
                "app.thread.retranslate_rows_thread.OpenAITranslator") as factory:
            bucket = RateLimitRegistry.get_bucket(cfg.base_url, cfg.api_key)
            bucket.on_excessive_retry_after(52520)
            with self.assertRaisesRegex(ValueError, "429.*本机时间"):
                worker._make_translator(service, recovering=False)
            factory.assert_not_called()
            worker._make_translator(service, recovering=True)
            self.assertTrue(factory.call_args.kwargs["use_cache"])
            cfg.api_key = "second"
            worker._make_translator(service, recovering=False)
            self.assertFalse(factory.call_args.kwargs["use_cache"])
            self.assertEqual(factory.call_count, 2)

    def test_hard_block_stops_requests_and_keeps_completed_coverage(self):
        sent = []

        def reply(ids):
            sent.append(ids[0])
            if ids[0] > 1:
                raise BatchTransportError("429", status_code=429, retryable=False)
            return response()

        r = scan([row(i) for i in range(301)], reply)
        self.assertEqual((sent, r.scanned), ([1, 101], 100))
        self.assertIn("429", r.warning)
        self.assertIn("本机时间", retry_time_hint(52520))

    def test_long_display_and_word_duration(self):
        rows = [row(0, "後は踊るプレー", end_time=15840), row(1, "お姉さんこっちね", end_time=8460),
                row(2, "お疲れさまでした", end_time=9500)]
        report = scan(rows, lambda ids: response(), stretched_words={"s1": 4780})
        self.assertEqual([f.segment_id for f in report.findings], ["s0", "s1"])

    def test_incomplete_audio_pack_merges_high_regions_and_protects_frozen_rows(self):
        data = {"1": row(0, review_status="frozen", translation_note="已拦截高风险校正"),
                "2": row(1, "春もよ", translated_subtitle="春もよ")}
        report = scan_subtitles(list(data.values()), language=LANG)
        items = build_review_queue(data)
        from app.core.subtitle_processor.semantic_review import semantic_items
        items += semantic_items(report, data, LANG, set())
        cue = items[0]
        items.extend([replace(cue, item_id="verifier:region-test", source="verification_region",
                              row_index=-1, segment_id="", dismissal_key="", end_ms=2000),
                      replace(cue, item_id="already", is_dismissed=True)])
        view = NS(_refresh_queue=lambda: None, _semantic_incomplete=lambda: True,
                  review_service=NS(build_queue=lambda scope: items), _all_items=[])
        ids = SubtitleReviewInterface._agent_queue_selection(view, semantic_only=True)
        self.assertEqual(set(ids), {"tr-note:s0", "semantic:s1", "verifier:region-test"})
        for it in items:
            it.review_with_audio = True
        pack, _ = select_agent_review_items(data, items, selected_item_ids=ids)
        self.assertEqual(len(pack), 3)
        validate_agent_manifest_items([i.to_manifest_dict() for i in pack])
        self.assertEqual(next(i for i in pack if i.row_index < 0).audio_span, (0, 2000))
        view._all_items = items
        view._semantic_incomplete = lambda: False
        self.assertEqual(SubtitleReviewInterface._agent_queue_selection(view, semantic_only=True), ("semantic:s1",))

    def test_partial_ui_export_includes_source_tab_and_keeps_protected_advice(self):
        ui = SubtitleReviewInterface(review_scope="translation")
        try:
            ui.workspace.target_language = LANG
            ui.model.update_all({"1": row(0, "おはよう", review_status="frozen",
                                          translation_note="已拦截高风险校正"),
                                 "2": row(1, "ご視聴ありがとうございました。")})
            ui.workspace.gap_scan_rows = [GapReviewCue(
                2200, 2800, "待って", "待って", reason="一致", suggested="待って",
                tier=TIER_AGREED, gap_id="g", audio_hash="audio-a")]
            ui.workspace.semantic_report = scan_subtitles(
                list(ui.model._data.values()), language=LANG, context=ui.workspace.active_project_context)
            ui._refresh_queue()
            self.assertFalse(ui.semantic_export_btn.isHidden())
            ids = ui._agent_queue_selection(semantic_only=True)
            self.assertIn("heur-halluc:s1", ids)
            self.assertIn("gap:g", ids)
            self.assertIn("tr-note:s0", ids)
            with patch.object(ui.review_service, "build_queue", wraps=ui.review_service.build_queue) as build, \
                    patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=object()):
                kwargs = ui._prepare_agent_export(semantic_only=True)
            self.assertEqual(kwargs["selected_item_ids"], ids)
            self.assertEqual(sum(c.kwargs.get("scope") == "all" for c in build.call_args_list), 1)
            pack, _ = select_agent_review_items(kwargs["model_data"], kwargs["all_items"], selected_item_ids=ids)
            self.assertTrue(all(it.review_with_audio for it in pack))
            for item in pack:
                if item.segment_id == "s0":
                    item.audio_clip = "clips/protected.wav"
            before = deepcopy(ui.model._data)
            bundle = AgentDecisionBundle(
                [AgentDecision(it.item_id, "replace", "high", new_translation="错误写入") for it in pack],
                audio_listened=True, batch_id="sn",
            )
            outcome = ui.review_service.apply_agent_bundle(
                [it.to_manifest_dict() for it in pack], bundle, project_id="sn", target_language=LANG,
                current_alert_keys={it.item_id: it.dismissal_key or it.item_id for it in kwargs["all_items"]})
            self.assertEqual(ui.model._data, before)
            self.assertEqual(outcome.summary.deferred_for_human, 3)
            ui._refresh_queue()
            self.assertIn("gap:g", ui.workspace.agent_advisories)
            self.assertIn("tr-note:s0", ui.workspace.agent_advisories)
            self.assertTrue(ui.workspace.agent_advisories["tr-note:s0"]["can_unlock_adopt"])
            self.assertFalse(ui.workspace.agent_advisories["heur-halluc:s1"]["adoptable"])
        finally:
            ui.close()
            ui.deleteLater()
            application.processEvents()

    def test_export_counts_frozen_pending_and_blocks_stale(self):
        data = {
            "1": row(0, review_status="frozen", translation_basis="proposed_correction", corrected_text="こんにちは"),
            "2": row(1, review_status="frozen", translation_note="已拦截高风险校正「例」"),
            "3": row(2, review_status="ignored", translated_subtitle=""),
            "4": row(3, review_status="frozen", basis_status="mismatch"),
        }
        ws = NS(task=None, review_service=NS(build_queue=lambda scope: build_review_queue(data)))
        view = NS(workspace=ws, model=NS(_data=data), tr=lambda s: s)
        summary = output_review_summary(view)
        self.assertEqual((summary.missing, summary.stale, summary.unverified, summary.total), ((), (3,), (0, 1), 3))
        self.assertEqual(len(summary.risks), 1)
        with patch("app.components.subtitle_edit_controls.QMessageBox") as dialog:
            jump, cancel = object(), object()
            dialog.return_value.addButton.side_effect = [jump, cancel]
            dialog.return_value.clickedButton.return_value = cancel
            self.assertFalse(confirm_subtitle_output(view, all_layouts=True))
            dialog.return_value.setDefaultButton.assert_called_once_with(jump)
            ws.task = NS(subtitle_config=NS(need_translate=True))
            config = NS(subtitle_layout=NS(value="仅原文"), export_all_layouts=NS(value=True))
            with patch("app.components.subtitle_edit_controls.cfg", config):
                self.assertTrue(confirm_subtitle_output(view))
                dialog.return_value.addButton.side_effect = [jump, cancel]
                self.assertFalse(confirm_subtitle_output(view, main_output=True))


class SignalTests(unittest.TestCase):
    def test_point_ownership_and_ambiguous_unbound_boundary(self):
        data = {"1": row(0, "後は踊る", source_word_ids=["a"]),
                "2": row(1, "踊る", source_word_ids=["b"])}
        point = ASRVerificationEvidence("ev", segment_id="s0", start_ms=1000, end_ms=1000,
                                        source_word_ids=["a"], primary_text="踊る",
                                        suspect_type="alignment_anomaly", error_category="alignment_anomaly",
                                        reason_codes=["collapsed_word_timing"])

        def match(ev):
            return [(it.row_index, it.start_ms, it.end_ms) for it in
                    build_review_queue(data, shadow_report=NS(evidence=[ev])) if it.source == "verifier"]

        self.assertEqual(match(point), [(0, 0, 1000)])
        self.assertEqual(match(replace(point, start_ms=1250, end_ms=1250)), [(0, 0, 1000)])
        self.assertEqual(match(replace(point, segment_id=None)), [(0, 0, 1000)])
        self.assertFalse(match(replace(point, segment_id=None, source_word_ids=[])))
        self.assertFalse(match(replace(point, source_word_ids=["b"])))
        self.assertFalse(match(replace(point, segment_id=None, start_ms=0, primary_text="後は踊る",
                                       source_word_ids=["b"])))
        self.assertFalse(match(replace(point, primary_text="別の言葉")))
        self.assertFalse(match(replace(point, start_ms=2000, end_ms=2000)))
        self.assertEqual((point.start_ms, point.end_ms), (1000, 1000))

    def test_weak_repeats_require_actual_independent_disagreement(self):
        track = track_for([(i*1000, i*1000+800, "はい") for i in range(3)])

        def secondary(candidates, path, config):
            return {c.candidate_id: SecondaryVerificationResult(c.candidate_id) for c in candidates}

        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "dialogue.wav"
            quiet_audio(wav, 3000)
            v = ASRVerifier(secondary_fn=secondary)
            before = v.run_shadow(track, vocal_wav_path=wav, run_secondary=False)
            self.assertFalse(list(weak_repetition_regions(before)))
            result = v.run_shadow(track, vocal_wav_path=wav, targeted_only=True)
            region, = weak_repetition_regions(result)
            self.assertEqual((region.start_ms, region.end_ms), (0, 2800))
            data = {str(i+1): row(i, "はい", end_time=1000*i+800) for i in range(3)}
            q = build_review_queue(data, verification_regions=(region,))
            self.assertEqual(q[0].live_region_rows(data), [0, 1, 2])
            result.evidence[0].secondary_text = "はい"
            self.assertFalse(list(weak_repetition_regions(result)))
            good = track_for([(i*1000, i*1000+800, "はい") for i in range(3)], .95)
            self.assertFalse(list(weak_repetition_regions(v.run_shadow(good, vocal_wav_path=wav))))

    def test_shadow_rechecks_when_local_verifier_becomes_available(self):
        track = track_for([(i*1000, i*1000+800, "はい") for i in range(3)])

        def secondary(candidates, path, config):
            return {c.candidate_id: SecondaryVerificationResult(c.candidate_id) for c in candidates}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dialogue.wav"
            quiet_audio(path, 3000)
            sub = str(Path(temp) / "clip.raw.srt")
            Path(sub).write_text("1\n00:00:00,000 --> 00:00:00,800\nはい\n", encoding="utf-8")
            track.save(project_evidence_path(sub)[0])
            audio = NS(audio_track="bs_roformer", path=path, signature=lambda: ["audio"])
            offline = ASRVerifier(dual_verifier=NS(available=False))
            online = ASRVerifier(secondary_fn=secondary)
            with patch("app.application.project_service.resolve_project_audio", return_value=audio), patch(
                    "app.application.project_service.ASRVerifier", side_effect=[offline, online]) as factory:
                first = ProjectService.compute_shadow_verifier(sub, None).report
                second = ProjectService.compute_shadow_verifier(sub, None).report
                reused = ProjectService.compute_shadow_verifier(sub, None).report
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(first.secondary_decode_count, 0)
            self.assertEqual(second.secondary_decode_count, 3)
            self.assertEqual(len(list(weak_repetition_regions(reused))), 1)

    def test_failed_and_partial_secondary_scans_retry_only_missing_readings(self):
        attempts = []

        def secondary(candidates, path, config):
            ids = [c.candidate_id for c in candidates]
            attempts.append(ids)
            if len(attempts) == 1:
                return {}  # Worker terminated before returning any lines.
            if len(attempts) == 2:
                return {ids[0]: SecondaryVerificationResult(ids[0]),
                        ids[1]: SecondaryVerificationResult(ids[1], error="timeout")}
            return {key: SecondaryVerificationResult(key) for key in ids}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dialogue.wav"
            quiet_audio(path, 3000)
            sub = str(Path(temp) / "clip.raw.srt")
            Path(sub).write_text("1\n00:00:00,000 --> 00:00:00,800\nはい\n", encoding="utf-8")
            track_for([(i*1000, i*1000+800, "はい") for i in range(3)]).save(project_evidence_path(sub)[0])
            audio = NS(audio_track="bs_roformer", path=path, signature=lambda: ["audio"])
            with patch("app.application.project_service.resolve_project_audio", return_value=audio), patch(
                    "app.application.project_service.ASRVerifier", return_value=ASRVerifier(secondary_fn=secondary)):
                reports = [ProjectService.compute_shadow_verifier(sub, None).report for _ in range(4)]
            self.assertEqual([r.secondary_decode_count for r in reports], [0, 1, 3, 3])
            self.assertEqual([r.telemetry["secondary_pending"] for r in reports], [3, 2, 0, 0])
            self.assertEqual(attempts, [attempts[0], attempts[0], attempts[0][1:]])
            self.assertEqual(len(list(weak_repetition_regions(reports[-1]))), 1)

    def test_local_floor_works_with_or_without_vad_and_qwen_controls_confirmation(self):
        track = track_for([(0, 1000, "はい"), (11000, 12000, "どうぞ")], .9)

        def verify(candidates, path, config):
            return {c.candidate_id: SecondaryVerificationResult(c.candidate_id, secondary_text="いいですね")
                    for c in candidates}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dialogue.wav"
            quiet_audio(path, 12000, [(5150, 5240)])
            for spans in ([], [dict(start_ms=5000, end_ms=7000)]):
                v = ASRVerifier(secondary_fn=verify)
                report = v.run_shadow(track, vocal_wav_path=path, vad_speech_spans=spans, targeted_only=True)
                ev, = [e for e in report.evidence if "relative_activity" in e.reason_codes]
                self.assertEqual(ev.decision, "shadow_candidate_missing")
                self.assertLess(ev.energy_db, -45)
                self.assertIn("qwen_speech_confirmed", ev.reason_codes)
            quiet_audio(path, 12000)
            silent = v.run_shadow(track, vocal_wav_path=path, vad_speech_spans=[])
            self.assertFalse([e for e in silent.evidence if e.error_category == "missing_speech"])

    def test_quiet_speech_below_fixed_frame_floor_requires_local_contrast(self):
        track = track_for([(0, 1000, "はい"), (11000, 12000, "どうぞ")], .9)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dialogue.wav"
            quiet_audio(path, 12000, [(5100, 5850)], amplitude=130)
            for spans in ([], [dict(start_ms=5000, end_ms=7000)]):
                result = ASRVerifier().run_shadow(track, vocal_wav_path=path, vad_speech_spans=spans,
                                                  run_secondary=False)
                ev, = [e for e in result.evidence if "relative_activity" in e.reason_codes]
                self.assertLess(ev.energy_db, -50)
                self.assertIn("secondary_not_run", ev.reason_codes)
                self.assertNotIn("qwen_speech_confirmed", ev.reason_codes)
            quiet_audio(path, 12000, [(0, 12000)], amplitude=90)
            flat = ASRVerifier().run_shadow(track, vocal_wav_path=path, vad_speech_spans=[], run_secondary=False)
            self.assertFalse([e for e in flat.evidence if "relative_activity" in e.reason_codes])

    def test_extra_dialogue_inside_stretched_word_is_high_priority(self):
        track = track_for([(0, 4780, "こっち")], .9)

        def verify(candidates, path, config):
            return {c.candidate_id: SecondaryVerificationResult(c.candidate_id, secondary_text="私たちも動いてみましょう")
                    for c in candidates}

        report = ASRVerifier(secondary_fn=verify).run_shadow(track, targeted_only=True)
        q = build_review_queue({"1": row(0, "こっち", end_time=4780)}, shadow_report=report)
        self.assertTrue(any(it.priority == "high" and "漏句" in it.title for it in q))


class LanguageAndDeliveryTests(unittest.TestCase):
    def test_single_name_requires_local_anchor_and_stays_advisory(self):
        seasons = ["春になると暖かい", "春の季節", "春は好きです"] * 2
        self.assertFalse(any("春" in t.forms for t in extract_recurring_terms(seasons)))
        for intro in (["何て呼び合ってる？", "私は春。"], ["名前は春です"], ["春って呼んで"], ["春ちゃん"]):
            terms = extract_recurring_terms(intro + seasons)
            self.assertTrue(any("春" in t.forms and t.category == "person_name" for t in terms))
            entries, _ = _filter_and_validate_entries(
                [{"source": "春", "target": "小春"}], terms, intro + seasons, LANG)
            self.assertIn("称呼语境", entries[0][2])
        self.assertFalse(_filter_and_validate_entries(
            [{"source": "春", "target": "小春"}], [], seasons, LANG)[0])
        self.assertFalse(extract_recurring_terms(["母ちゃん", "姉ちゃん"]))
        anchors = _parse_confirmed_person_anchors("春 -> 小春（人名）", {}, {}, set())
        self.assertEqual(anchors[0].forms, ("春",))

    def test_attached_tail_at_width_cap_and_gap_extension(self):
        for left, tail in [("そんだけだけど一緒にいて、喧嘩とかそういうのたまにないんです", "か?"),
                           ("あ、でもこの後ね、この後先ほどのチャリティーの方がいらっしゃ", "るので")]:
            text = left + tail
            words = [dict(word=c, start=i*.1, end=(i+1)*.1) for i,c in enumerate(text)]
            segs = [ASRDataSeg(left, 0, len(left)*100), ASRDataSeg(tail, len(left)*100, len(text)*100),
                    ASRDataSeg("はい", 5000, 5200), ASRDataSeg("次", 6000, 6400)]
            meta = [{"words": words}, {"words": [dict(word="はい", start=5, end=5.2)]},
                    {"words": [dict(word="次", start=6, end=6.4)]}]
            cues, _ = JapaneseSegmentRefiner().refine(segs, meta)
            self.assertEqual("".join(c.text for c in cues), text+"はい次")
            self.assertNotIn(tail, [c.text for c in cues])
            self.assertEqual(cues[-2].end_time, 5700)
            self.assertEqual(cues[-1].start_time, 6000)
            self.assertEqual(segs[-2].end_time, 5200)

    def test_manual_export_to_designated_final_retains_separate_working_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            src, draft, final = (Path(temp) / name for name in ("clip.raw.srt", "clip.srt", "out/clip.srt"))
            ASRData([ASRDataSeg("行こう", 0, 1000)]).to_srt(save_path=str(src))
            ws = SubtitleWorkspace(SubtitleTableModel(""))
            ws.project_service.load_subtitle_project(
                str(src), work_output_path=str(draft), publish_output_path=str(final))
            ws.model._data["1"]["translated_subtitle"] = "走吧"
            ws.project_service.save_project_subtitle(str(draft))
            self.assertEqual(ws.output_status, "draft")
            ws.project_service.export_subtitle_to_path(str(final))
            self.assertEqual(ws.output_status, "published")
            self.assertEqual(ws.project_service._reviewed_output_inputs[0], final)
            state, _ = ProjectTranslationState.load(str(src))
            self.assertEqual(state.output_status(final), "published")
            self.assertEqual(state.output_status(draft), "draft")
            self.assertEqual(ws.work_output_path, str(draft))
            reopened = SubtitleWorkspace(SubtitleTableModel(""))
            reopened.project_service.load_subtitle_project(str(final))
            self.assertEqual(reopened.output_status, "published")

    def _published_pair(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        src, draft, final = (Path(temp.name) / n for n in ("clip.raw.srt", "clip.srt", "out/clip.srt"))
        ASRData([ASRDataSeg("行こう", 0, 1000)]).to_srt(save_path=str(src))
        ws = SubtitleWorkspace(SubtitleTableModel(""))
        ws.project_service.load_subtitle_project(
            str(src), work_output_path=str(draft), publish_output_path=str(final))
        ws.edit_service.update_translation(0, "走吧")
        ws.project_service.save_project_subtitle()
        ws.project_service.export_subtitle_to_path(str(final))
        return ws, src, draft, final

    def test_reopen_original_routes_normal_save_to_draft_in_both_save_orders(self):
        _, src, draft, final = self._published_pair()
        released = final.read_bytes()
        for translation in ("草稿修改一", "草稿修改二"):
            ws = SubtitleWorkspace(SubtitleTableModel(""))
            service = ws.project_service
            service.load_subtitle_project(str(src))
            self.assertEqual(Path(service.resolve_save_target()), draft)
            self.assertEqual(Path(service.resolve_save_target(publish=True)), final)
            ws.edit_service.update_translation(0, translation)
            service.save_project_subtitle()
            self.assertIn(translation, draft.read_text(encoding="utf-8"))
            self.assertEqual(final.read_bytes(), released)
            self.assertEqual(ws.output_status, "draft")

    def test_external_edit_of_noncurrent_release_blocks_republish_and_preserves_state(self):
        ws, src, draft, final = self._published_pair()
        revision = ws.state_snapshot
        draft_bytes = draft.read_bytes()
        external = final.read_bytes().replace("走吧".encode(), "停下".encode())
        final.write_bytes(external)
        ws.edit_service.update_translation(0, "走吧走吧")
        with self.assertRaises(StateConflictError):
            ws.project_service.save_project_subtitle(str(final), freeze_all=True)
        self.assertEqual(final.read_bytes(), external)
        self.assertEqual(draft.read_bytes(), draft_bytes)
        self.assertTrue(ws.dirty)
        self.assertEqual(ws.state_snapshot, revision)
        self.assertEqual(ProjectTranslationState.load(str(src))[0].state_revision, revision[1])
        reopened = SubtitleWorkspace(SubtitleTableModel(""))
        reopened.project_service.load_subtitle_project(str(src))
        with self.assertRaises(StateConflictError):
            reopened.project_service.export_subtitle_to_path(str(final))
        self.assertEqual(final.read_bytes(), external)

    def test_reopen_linked_draft_preserves_its_role_and_release(self):
        _, _, draft, final = self._published_pair()
        released = final.read_bytes()
        ws = SubtitleWorkspace(SubtitleTableModel(""))
        ws.project_service.load_subtitle_project(str(draft))
        self.assertEqual(Path(ws.project_service.resolve_save_target(publish=True)), final)
        ws.edit_service.update_translation(0, "稍后见")
        ws.project_service.save_project_subtitle()
        self.assertEqual(ws.output_status, "draft")
        self.assertEqual(final.read_bytes(), released)

    def test_automatic_video_side_publication_does_not_redirect_later_saves(self):
        from app.common.config import cfg

        with tempfile.TemporaryDirectory() as tmp, patch.object(cfg, "soft_subtitle", NS(value=True)), \
                patch.object(cfg, "export_all_layouts", NS(value=False)):
            root = Path(tmp)
            raw, draft, video = root / "work/clip.raw.srt", root / "work/clip.srt", root / "clip.mp4"
            raw.parent.mkdir()
            video.write_bytes(b"offline")
            ASRData([ASRDataSeg("行こう", 0, 1000)]).to_srt(save_path=str(raw))
            task = SubtitleTask(
                subtitle_path=str(raw), output_path=str(draft), video_path=str(video), stage_for_review=True,
                subtitle_config=SubtitleConfig(need_translate=True, subtitle_layout="译文在上", target_language=LANG),
            )
            ws = SubtitleWorkspace(SubtitleTableModel(""))
            service = ws.project_service
            service.load_subtitle_project(str(raw), task=task)
            ws.edit_service.update_translation(0, "走吧")
            service.save_project_subtitle()
            final = service.resolve_save_target(publish=True)
            service.save_project_subtitle(final, freeze_all=True)
            self.assertEqual(Path(final), video.with_suffix(".srt"))
            self.assertEqual(Path(service.resolve_save_target()), draft)
            self.assertEqual(service.resolve_save_target(publish=True), final)

    def test_latest_output_preserves_hash_bound_staging_and_release_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            src, draft, final = (Path(temp) / f"{name}.srt" for name in ("raw", "draft", "published"))
            for path in (src, draft, final):
                path.write_text(path.stem)
            state = ProjectTranslationState("sn")
            state.record_reviewed_subtitle(src, draft, ["s"], draft=True)
            state.record_reviewed_subtitle(src, final, ["s"])
            restored = ProjectTranslationState.from_dict(state.to_dict())
            self.assertEqual(restored.output_status(draft), "draft")
            self.assertEqual(restored.output_status(final), "published")
            restored.record_reviewed_subtitle(src, draft, ["s"], draft=True)
            self.assertEqual(restored.output_status(final), "published")
            final.write_text("changed outside the app")
            self.assertFalse(restored.output_status(final))


if __name__ == "__main__":
    unittest.main()
