import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qt_test_support import application
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget
from app.components.gap_review_dialog import GapReviewDialog
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.gap_review import find_speech_gaps, review_speech_gaps
from app.core.entities import BatchTaskStatus, BatchTaskType
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.translate import OpenAITranslator
from app.thread.batch_process_thread import BatchProcessThread, BatchTask


class AccuracyWorkflowTests(unittest.TestCase):
    def test_separation_input_can_preserve_source_audio(self):
        from app.core.utils.video_utils import video2audio
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stereo.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setparams((2, 2, 48000, 0, "NONE", ""))
                audio.writeframes(bytes(48000 * 4))
            for preserve, expected in [(False, (1, 16000)), (True, (2, 48000))]:
                target = Path(directory) / f"input-{preserve}.wav"
                self.assertTrue(video2audio(str(source), str(target), preserve_source_audio=preserve))
                with wave.open(str(target), "rb") as audio:
                    self.assertEqual((audio.getnchannels(), audio.getframerate()), expected)

    def translator(self):
        with patch.object(OpenAITranslator, "_init_client"), patch("app.core.subtitle_processor.translate.CacheManager"):
            translator = OpenAITranslator(thread_num=1, batch_num=2, is_reflect=False,
                                          custom_prompt="Aoi = 葵", target_language="简体中文")
        translator.cache_manager.get_llm_result.return_value = None
        self.addCleanup(translator.stop)
        return translator

    def test_context_and_glossary_reach_fallback_and_only_target_ids_are_published(self):
        translator = self.translator()
        calls = []
        def reply(prompt, content, *, reference=None, history=(), target_ids=None):
            payload = {**reference, "target": content} if reference is not None else json.loads(content)
            calls.append((prompt, payload))
            if "target" in payload:
                result = "葵"
            elif "repair" in payload:
                self.assertEqual(list(payload["repair"]), ["seg_0003"])
                self.assertEqual([m["role"] for m in history], ["user", "assistant"])
                result = '{"items": []}'
            else:
                items = [
                    {"id": row["id"], "corrected_text": None, "translation": "测试"}
                    for row in payload["targets"]
                    if row["id"] != "seg_0003"
                ]
                items.append({"id": "seg_0999", "corrected_text": None, "translation": "ignored"})
                result = json.dumps({"items": items}, ensure_ascii=False)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])

        data = ASRData([ASRDataSeg(str(i), i*100, i*100+90) for i in range(1, 7)])
        with patch.object(translator, "_call_api", side_effect=reply):
            translated = translator.translate_subtitle(data)
        self.assertEqual([s.translated_text for s in translated], ["测试","测试","葵","测试","测试","测试"])
        batch, single = calls[1][1], calls[3][1]
        self.assertEqual([r["src"] for r in batch["before"]], ["1", "2"])
        self.assertEqual([r["src"] for r in batch["after"]], ["5", "6"])
        self.assertEqual(batch["targets"][0], {"id": "seg_0003", "start": .3, "gap": 0, "dur": .1, "src": "3"})
        self.assertEqual(single, {"before":["1","2"],"target":"3","after":["4","5"]})
        self.assertTrue(all("Aoi = 葵" in prompt and "简体中文" in prompt for prompt, _ in calls))
        self.assertIn('"target": "3"', translator.cache_manager.get_llm_result.call_args_list[2].args[0])

    def test_cancelled_batch_never_falls_back(self):
        translator = self.translator()
        def cancel(*_, **kwargs):
            translator.stop()
            raise RuntimeError("HTTP 503")
        with patch.object(translator, "_call_api", side_effect=cancel) as api:
            with self.assertRaisesRegex(RuntimeError, "取消"):
                translator._translate_chunk({"1":"a", "2":"b"})
            self.assertEqual(api.call_count, 1)

    def test_prompt_echo_is_not_repaired_into_example_translations(self):
        with self.assertRaises(ValueError):
            OpenAITranslator._batch_reply('# Role: translate\nExamples:\n{"1":"Translated Subtitle 1"}')
        self.assertEqual(OpenAITranslator._batch_reply('```json\n{"1":"是"}\n```'), {"1":"是"})
        self.assertFalse(OpenAITranslator._valid_translation("Translated Subtitle 2", "はい。"))
        self.assertTrue(OpenAITranslator._valid_translation("Translated Subtitle 2", "Translated Subtitle 2"))

    def test_single_repair_sends_only_the_target_in_the_last_user_message(self):
        translator = self.translator()
        translator.client = Mock()
        translator.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="家里有。"))])
        self.assertEqual(translator._translate_single("家には。", ["全巻ある？"], ["後で行く"]), "家里有。")
        messages = translator.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(messages[-1], {"role":"user", "content":"将下面的原文翻译成简体中文：\n家には。"})
        self.assertIn("全巻ある？", messages[1]["content"])
        self.assertIn("後で行く", messages[1]["content"])
        self.assertIn("Aoi = 葵", messages[0]["content"])

    def test_context_leak_retries_only_target_and_caches_only_valid_result(self):
        translator = self.translator()
        replies = ["邻句一。\\n邻句二。", "家里有。"]
        def reply(prompt, target, *, reference):
            self.assertIn("Aoi = 葵", prompt)
            self.assertEqual(target, "家には。")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=replies.pop(0)))])
        with patch.object(translator, "_call_api", side_effect=reply) as api:
            self.assertEqual(translator._translate_single("家には。", ["全巻ある？"], []), "家里有。")
        self.assertEqual(api.call_args_list[-1].kwargs["reference"], {"before": [], "after": []})
        self.assertEqual(translator.cache_manager.set_llm_result.call_count, 1)
        self.assertEqual(translator.cache_manager.set_llm_result.call_args.args[1], "家里有。")
        self.assertTrue(translator._valid_translation("甲\n乙", "A\nB"))
        self.assertFalse(translator._valid_translation('{"1":"家里有。"}', "家には。"))

    def test_context_acknowledgement_echo_is_retranslated_in_isolation(self):
        translator = self.translator()
        translator.cache_manager.get_llm_result.return_value = "已了解语境。"
        def response(text):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        with patch.object(translator, "_call_api", side_effect=[
                response("已了解语境"), response("已确认抵抗。")]) as api:
            value = translator._translate_single("抵抗を確認。", ["警告。"], [])
        self.assertEqual(value, "已确认抵抗。")
        self.assertEqual(api.call_args_list[-1].kwargs["reference"], {"before": [], "after": []})
        self.assertEqual(translator.cache_manager.set_llm_result.call_count, 1)
        self.assertEqual(translator.cache_manager.set_llm_result.call_args.args[1], value)

    def test_kana_retry_rejects_context_acknowledgement_before_cache_write(self):
        translator = self.translator()
        replies = [("一起去图书馆吧ね", "stop"), ("已了解语境。", "stop"), ("一起去图书馆吧", "stop")]
        with patch.object(translator, "_invoke_api", side_effect=replies) as api:
            text = translator._translate_single("一緒に図書館に行こうね。", ["明日は？"], [])
        self.assertEqual(text, "一起去图书馆吧")
        self.assertEqual(api.call_count, 3)
        self.assertEqual(api.call_args.kwargs["reference"], {"before": [], "after": []})
        self.assertEqual(translator.cache_manager.set_llm_result.call_count, 1)
        self.assertEqual(translator.cache_manager.set_llm_result.call_args.args[1], text)

    def test_second_invalid_answer_is_never_published_or_cached(self):
        translator = self.translator()
        bad = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="甲\n乙"))])
        with patch.object(translator, "_call_api", return_value=bad) as api:
            with self.assertRaisesRegex(ValueError, "有效译文"):
                translator._translate_single("家には。", ["全巻ある？"], [])
        self.assertEqual(api.call_count, 2)
        translator.cache_manager.set_llm_result.assert_not_called()

    def test_changed_context_or_terminology_invalidates_single_cache(self):
        translator = self.translator()
        keys = []
        def lookup(content, model, **params):
            keys.append((content, params["prompt_hash"]))
            return "cached text"
        translator.cache_manager.get_llm_result.side_effect = lookup
        translator._translate_single("Aoi", ["one"], [])
        translator._translate_single("Aoi", ["two"], [])
        translator.custom_prompt = "Aoi = 苍井"
        translator._translate_single("Aoi", ["two"], [])
        self.assertEqual(len(set(keys)), 3)

    def test_corrected_translation_replaces_invalid_response_on_next_cache_read(self):
        from app.core.storage.cache_manager import CacheManager
        translator = self.translator()
        with tempfile.TemporaryDirectory() as directory:
            cache = CacheManager(directory)
            translator.cache_manager = cache
            try:
                with patch.object(translator, "_call_api", return_value=SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="家里有。"))]
                )) as api:
                    with patch.object(cache, "get_llm_result", wraps=cache.get_llm_result) as lookup:
                        translator._translate_single("家には。", ["全巻ある？"], [])
                        args, params = lookup.call_args
                    cache.set_llm_result(args[0], "甲\n乙", args[1], **params)
                    self.assertEqual(cache.get_llm_result(*args, **params), "甲\n乙")
                    for _ in range(2):
                        self.assertEqual(translator._translate_single("家には。", ["全巻ある？"], []), "家里有。")
                    self.assertEqual(api.call_count, 2)
            finally:
                cache.db_manager.close()

    def test_multiline_srt_and_mixed_word_timed_and_styled_vtt(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "mixed.srt"
            source.write_text("1\n00:00:01,000 --> 00:00:02,000\nA\nB\n\n2\n00:00:03,000 --> 00:00:04,000\nC", encoding="utf-8")
            self.assertIn("A\nB", ASRData.from_subtitle_file(source).to_srt())
            source = source.with_suffix(".vtt")
            source.write_text("WEBVTT\n\nstyle-id\n00:01.000 --> 00:02.000\n<c>A</c>\n\n"
                              "words\n00:03.000 --> 00:05.000\nB<00:04.000><c>C</c>", encoding="utf-8")
            self.assertEqual([(s.text,s.start_time,s.end_time) for s in ASRData.from_subtitle_file(source)],
                             [("A",1000,2000),("B",3000,4000),("C",4000,5000)])

    def test_optimizer_preserves_translations_and_rejects_partial_chunks(self):
        original = ASRDataSeg("old", 0, 500, "my edit")
        self.assertEqual(SubtitleOptimizer._create_segments([original], {"1":"new"})[0].translated_text, "my edit")
        for response in ({}, {"1":" "}, {"1":"one", "3":"unexpected"}):
            with self.assertRaises(ValueError):
                SubtitleOptimizer._repair_subtitle({"1":"a","2":"b"}, response)

    def test_stage_creation_failure_releases_queue_slot(self):
        batch = BatchProcessThread()
        task = BatchTask("video", BatchTaskType.FULL_PROCESS)
        task.status = BatchTaskStatus.RUNNING
        batch.current_tasks[task.file_path] = task
        errors = []
        batch.task_error.connect(lambda *args: errors.append(args))
        with patch.object(batch.factory,"create_subtitle_task",side_effect=PermissionError("style")):
            batch.on_full_process_finished(task, SimpleNamespace(output_path="in.srt"))
        self.assertEqual(task.status, BatchTaskStatus.FAILED)
        self.assertEqual(errors, [("video","style")])

    def test_gap_review_excludes_covered_speech_and_context_only_candidates(self):
        audio = ROOT / "benchmarks/review-20261112/local-repair-smoke/input.wav"
        covered = [ASRDataSeg("covered",0,3700), ASRDataSeg("covered",6800,16500)]
        gaps = find_speech_gaps(audio, covered)
        self.assertTrue(gaps)
        self.assertTrue(all(3700 <= start < end <= 6800 for start,end in gaps))
        engine = Mock(repair_model="large-v3", _has_word_metadata=True)
        engine.program_info.help_text = "audio [audio ...]"
        start,end = gaps[0]
        engine._retranscribe_many.return_value = {(start,end): [ASRDataSeg("outside",0,start),
                                                               ASRDataSeg("inside",start,end)]}
        self.assertEqual(review_speech_gaps(engine,gaps,None)[0].text, "inside")

    def test_review_dialog_only_applies_explicitly_checked_edits(self):
        parent = QWidget()
        with patch("app.components.gap_review_dialog.GapReviewThread.start"):
            dialog = GapReviewDialog("unused", [], None, parent)
        dialog._show_rows([ASRDataSeg("guess",100,900), ASRDataSeg("",1000,2000)])
        self.assertEqual(dialog.selected_cues(), [])
        dialog.table.item(1,2).setText("my correction")
        dialog.table.item(1,0).setCheckState(Qt.Checked)
        self.assertEqual([(c.text,c.start_time) for c in dialog.selected_cues()], [("my correction",1000)])
        dialog.reject()

    def test_partial_gap_keeps_untranscribed_audio_for_manual_review(self):
        engine = Mock(repair_model="large-v3", _has_word_metadata=True)
        engine.program_info.help_text = "audio [audio ...]"
        region = (1000, 5000)
        engine._retranscribe_many.return_value = {region: [
            ASRDataSeg("B", 3000, 4500), ASRDataSeg("A", 1400, 2400), ASRDataSeg(" ", 4500, 5000)]}
        rows = review_speech_gaps(engine, [region], None)
        self.assertEqual([(r.start_time, r.end_time, r.text) for r in rows], [
            (1000, 1400, ""), (1400, 2400, "A"), (2400, 3000, ""), (3000, 4500, "B"), (4500, 5000, "")])

    def test_disputed_decoders_are_visible_without_inserting_their_evidence(self):
        from app.core.bk_asr.gap_verifier import (
            GapReviewCue, HALLUCINATION_REASON, TIER_AGREED, TIER_DISPUTED, TIER_LOW_CONFIDENCE,
        )
        parent = QWidget()
        with patch("app.components.gap_review_dialog.GapReviewThread.start"):
            dialog = GapReviewDialog("unused", [], None, parent)
        rows = [
            GapReviewCue(0, 900, "ピピピピ", "ピピ、ピピ。", reason="两模型读音相符", suggested="ピピピピ", gap_id="gap-agreed"),
            GapReviewCue(1100, 2800, "全能", "戦闘", reason="实词读音有分歧", gap_id="gap-disputed"),
            GapReviewCue(3000, 4500, "はい、どうぞ。", "システム。", reason=HALLUCINATION_REASON, gap_id="gap-low"),
        ]
        dialog._show_rows(rows)
        # Disputed is pinned first, agreed second, low_confidence collapsed at bottom.
        self.assertEqual([c.tier for c in dialog.rows], [TIER_DISPUTED, TIER_AGREED, TIER_LOW_CONFIDENCE])
        self.assertFalse(dialog.table.isRowHidden(0))
        self.assertFalse(dialog.table.isRowHidden(1))
        self.assertTrue(dialog.table.isRowHidden(2))
        self.assertIn("戦闘", dialog.table.item(0, 3).text())
        self.assertEqual(dialog.table.item(1, 0).checkState(), Qt.Unchecked)
        dialog.table.item(0, 0).setCheckState(Qt.Checked)
        self.assertEqual(dialog.selected_cues(), [])
        # Expanding low_confidence reveals raw evidence without ever deleting it.
        dialog.show_empty.setChecked(True)
        self.assertFalse(dialog.table.isRowHidden(2))
        self.assertIn("システム。", dialog.table.item(2, 3).text())
        # Confirming the agreed candidate carries stable source_gap_id and segment_id.
        dialog.table.item(1, 0).setCheckState(Qt.Checked)
        picked = dialog.selected_cues()
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0].source_gap_id, "gap-agreed")
        self.assertTrue(picked[0].segment_id.startswith("seg-"))
        dialog.reject()

    def test_accepted_gap_survives_rescan_save_as_and_reload(self):
        from app.core.bk_asr.gap_review import load_gap_store
        from app.view.subtitle_interface import SubtitleInterface

        with tempfile.TemporaryDirectory() as folder:
            source, saved, media = (Path(folder) / name for name in ("source.srt", "working.srt", "media.wav"))
            media.touch()
            ASRData([ASRDataSeg("元", 1000, 2000)]).to_srt(save_path=str(source))
            view = SubtitleInterface()
            self.addCleanup(view.deleteLater)
            view.load_subtitle_file(str(source))
            view.task = SimpleNamespace(video_path=str(media))
            addition = ASRDataSeg("手動", 4000, 5000, segment_id="s", source_gap_id="g")
            accepted = dict(gap_id="g", start_ms=4000, end_ms=5000, resolution="accepted", linked_segment_id="s")
            pending = dict(gap_id="other", start_ms=6000, end_ms=7000, resolution="pending")
            with patch("app.components.gap_review_dialog.GapReviewDialog") as make_dialog:
                dialog = make_dialog.return_value
                dialog.exec_.return_value = 1
                dialog.selected_cues.return_value = [addition]
                dialog.gap_records.return_value = [accepted]
                view.review_speech_gaps()
                dialog.exec_.return_value = 0
                dialog.gap_records.return_value = [pending]
                view.review_speech_gaps()
            self.assertEqual(load_gap_store(source)["linked_segments"], [])
            with patch("app.view.subtitle_interface.QFileDialog.getSaveFileName", return_value=(str(saved), "")), \
                    patch("app.view.subtitle_interface.InfoBar.success"):
                view.on_save_format_clicked("srt")
            view.load_subtitle_file(str(saved))
            self.assertEqual(view.model._data["2"]["source_gap_id"], "g")
            self.assertEqual(view.model._data["2"]["segment_id"], "s")
            records = {r["gap_id"]: r for r in load_gap_store(saved)["records"]}
            self.assertEqual(records["g"]["resolution"], "accepted")
            self.assertEqual(records["g"]["accepted_text"], "手動")
            self.assertEqual(records["other"]["resolution"], "pending")

    def test_disputed_rows_sort_by_candidate_quality_score_descending(self):
        from app.core.bk_asr.gap_verifier import GapReviewCue
        parent = QWidget()
        with patch("app.components.gap_review_dialog.GapReviewThread.start"):
            dialog = GapReviewDialog("unused", [], None, parent)
        noisy = GapReviewCue(
            1000, 2500, "ノイズ", "システム。", reason="有效读音过短或长度悬殊",
            gap_id="gap-noisy", signals={"quality_score": 0.2},
        )
        strong = GapReviewCue(
            60000, 62500, "全能を開示します。", "洗脳を開始します。", reason="实词读音有分歧",
            gap_id="gap-strong", signals={"quality_score": 6.4},
        )
        dialog._show_rows([noisy, strong])
        self.assertEqual([c.gap_id for c in dialog.rows], ["gap-strong", "gap-noisy"])
        dialog.reject()

    def test_gap_id_association_survives_insert_renumber_optimize_and_retranslate(self):
        from app.core.bk_asr.asr_data import ASRData
        from app.core.bk_asr.gap_review import sync_gap_records
        from app.core.bk_asr.gap_verifier import GapReviewCue
        from app.core.subtitle_processor.optimize import SubtitleOptimizer
        from app.core.subtitle_processor.translate import BaseTranslator, TranslationRow

        base = ASRData([
            ASRDataSeg("最初の行", 1000, 2500, segment_id="seg-orig-1"),
            ASRDataSeg("最後の行", 8000, 9500, segment_id="seg-orig-2"),
        ])
        cue = GapReviewCue(
            4000, 5500, "よし、おしまいだ。", "よし、おしまいだ。",
            reason="两模型读音相符", suggested="よし、おしまいだ。",
            gap_id="gap-stable-449",
        )
        parent = QWidget()
        with patch("app.components.gap_review_dialog.GapReviewThread.start"):
            dialog = GapReviewDialog("unused", [], None, parent)
        dialog._show_rows([cue])
        dialog.table.item(0, 0).setCheckState(Qt.Checked)
        added = dialog.selected_cues()
        records = dialog.gap_records()
        dialog.reject()

        # Insert an extra earlier cue too so SRT line indices shift multiple times.
        merged_rows = [
            *base.to_json().values(),
            *ASRData(added).to_json().values(),
            *ASRData([ASRDataSeg("前差し込み", 200, 800, segment_id="seg-earlier")]).to_json().values(),
        ]
        merged_rows.sort(key=lambda r: r["start_time"])
        reindexed = {str(i): row for i, row in enumerate(merged_rows, 1)}
        reloaded = ASRData.from_json(reindexed)

        # Pass through SubtitleOptimizer._create_segments and BaseTranslator._create_segments.
        optimized_segs = SubtitleOptimizer._create_segments(
            reloaded.segments, {str(i): s.text for i, s in enumerate(reloaded.segments, 1)}
        )
        translated_segs = BaseTranslator._create_segments(
            optimized_segs,
            {str(i): TranslationRow(s.text, f"ZH-{i}") for i, s in enumerate(optimized_segs, 1)},
        )
        final_data = ASRData.from_json(ASRData(translated_segs).to_json())
        synced = sync_gap_records(records, final_data.segments)
        linked = [s for s in final_data.segments if s.source_gap_id == "gap-stable-449"]
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0].text, "よし、おしまいだ。")
        self.assertEqual(linked[0].translated_text, "ZH-3")
        self.assertEqual(synced[0]["resolution"], "accepted")
        self.assertEqual(synced[0]["linked_segment_id"], linked[0].segment_id)

    def test_unsorted_cues_cannot_generate_false_gaps_over_existing_dialogue(self):
        audio = ROOT / "benchmarks/review-20261112/local-repair-smoke/input.wav"
        cues = [ASRDataSeg("B", 3700, 16500), ASRDataSeg("A", 0, 3700)]
        self.assertEqual(find_speech_gaps(audio, cues), [])
