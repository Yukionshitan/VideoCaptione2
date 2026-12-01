import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qt_test_support import application
import httpx
from openai import BadRequestError
from PyQt5.QtCore import Qt
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor.translate import GoogleTranslator, OpenAITranslator
from app.core.subtitle_processor.translation_alignment import TranslationRow, alignment_issues, assess_content_risks
from app.view.subtitle_interface import SubtitleTableModel


def row(source, target):
    return {"corrected_text": source, "translation": target}


def items_reply(entries):
    items = [
        {"id": item_id, "corrected_text": corr, "translation": tr}
        for item_id, corr, tr in entries
    ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"items": items}, ensure_ascii=False)))]
    )


def reply(data):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data, ensure_ascii=False)))])


class AlignmentTests(unittest.TestCase):
    def test_chinese_kana_review_respects_target_language_and_verified_names(self):
        source = "あずさまりのです。"
        row = TranslationRow(source, "我是梓まりの。")
        flags = assess_content_risks([source], {0: row}, "简体中文")
        self.assertTrue(any(f.code == "kana_in_chinese_translation" and f.requires_review for f in flags[0]))
        for lang, glossary in (("日本語", ()), ("简体中文", [("あずさまりの", "梓まりの")])):
            flags = assess_content_risks([source], {0: row}, lang, verified_glossary=glossary)
            self.assertFalse(any(f.code == "kana_in_chinese_translation" for f in flags.get(0, ())))

    def test_one_row_can_append_or_prepend_the_neighbor_without_any_serial_shift(self):
        first = "佐々木様、本日は誠に遺憾ながら、"
        second = "当ホテルの永久出禁とさせていただきます。"
        sources = [first, second, "どういうことですか。"]
        for i in (0, 1):
            issues = alignment_issues(sources, {i: TranslationRow(first + second, "译文")}, "简体中文")
            self.assertEqual(list(issues), [i])
            self.assertTrue(issues[i].isolate)
        self.assertEqual(alignment_issues(sources, {0: TranslationRow(first + "皆様", "各位")}, "简体中文"), {})

    def translator(self, **options):
        with patch.object(OpenAITranslator, "_init_client"), patch("app.core.subtitle_processor.translate.CacheManager"):
            translator = OpenAITranslator(thread_num=1, target_language="简体中文", custom_prompt="作品词表", **options)
        translator.client = Mock()
        translator.cache_manager.get_llm_result.return_value = None
        self.addCleanup(translator.stop)
        return translator

    def test_timing_crosses_batch_boundary_and_retains_overlap(self):
        t = self.translator(batch_num=1)
        source = ASRData([ASRDataSeg("甲", 191960, 200160), ASRDataSeg("乙", 202920, 208580),
                          ASRDataSeg("丙", 208280, 208980)])
        def answer(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            return items_reply([(v["id"], None, "译文" + v["id"]) for v in payload["targets"]])
        t.client.chat.completions.create.side_effect = answer
        t.translate_subtitle(source)
        batches = [json.loads(c.kwargs["messages"][-1]["content"]) for c in t.client.chat.completions.create.call_args_list]
        self.assertEqual(batches[0]["targets"][0]["gap"], 0)
        self.assertEqual(
            batches[1]["targets"][0],
            {"id": "seg_0002", "start": 202.92, "dur": 5.7, "gap": 2.8, "src": "乙"},
        )
        self.assertEqual(
            batches[1]["before"],
            [{"start": 191.96, "dur": 8.2, "gap": 0.0, "src": "甲"}],
        )
        self.assertEqual(batches[2]["targets"][0]["gap"], -.3)
        self.assertEqual(GoogleTranslator._source_rows(None, source.segments), {"1":"甲", "2":"乙", "3":"丙"})

    def test_source_shift_patch_is_scoped_and_uses_the_original_conversation(self):
        t = self.translator(is_reflect=True, update_callback=Mock())
        lines = ["いらっしゃい。", "雨が降る。", "映画を観よう。", "電車が来た。"]
        draft_items = [
            {"id": "seg_0001", "corrected_text": lines[1], "translation": "错一"},
            {"id": "seg_0002", "corrected_text": lines[2], "translation": "错二"},
            {"id": "seg_0003", "corrected_text": None, "translation": "译3"},
            {"id": "seg_0004", "corrected_text": None, "translation": "译4"},
        ]
        def answer(**kwargs):
            msgs = kwargs["messages"]
            if len(msgs) == 2:
                return reply({"items": draft_items})
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
            self.assertIn("定稿", msgs[0]["content"])
            self.assertIn("作品词表", msgs[0]["content"])
            self.assertEqual(json.loads(msgs[2]["content"]), {"items": draft_items})
            patch_request = json.loads(msgs[-1]["content"])
            self.assertEqual({item["id"] for item in patch_request["targets"]}, {"seg_0001", "seg_0002"})
            return items_reply([
                ("seg_0001", None, "欢迎。"),
                ("seg_0002", None, "下雨了。"),
                ("seg_0003", "越界", "越界"),
                ("seg_0098", "额外", "额外"),
            ])
        t.client.chat.completions.create.side_effect = answer
        data = t.translate_subtitle(ASRData([ASRDataSeg(s,i*1000,i*1000+600) for i,s in enumerate(lines)]))
        self.assertEqual([s.translated_text for s in data], ["欢迎。", "下雨了。", "译3", "译4"])
        self.assertEqual(t.client.chat.completions.create.call_count, 2)
        t.update_callback.assert_called_once_with({"1":"欢迎。", "2":"下雨了。", "3":"译3", "4":"译4"})

    def test_partial_patch_cannot_hide_the_second_row_in_a_shifted_run(self):
        t = self.translator()
        source = {"1":"電車が来た。", "2":"映画を観よう。", "3":"空は青い。"}
        t.client.chat.completions.create.side_effect = [
            items_reply([("1", source["2"], "去看电影。"), ("2", source["3"], "天蓝。"), ("3", None, "天空是蓝色的。")]),
            items_reply([("1", None, "电车来了。"), ("2", source["3"] + "!", "错的。")])]
        with patch.object(t, "_translate_single", return_value="看电影吧。") as single:
            result = t._translate_chunk(source)
        self.assertEqual((result["2"].corrected_text, result["2"].translation), (source["2"], "看电影吧。"))
        single.assert_called_once_with(source["2"], [source["1"]], [source["3"]])

    def test_translation_only_shift_can_use_the_next_batch_as_evidence(self):
        t = self.translator()
        source = {"20": "あの...パンツも...いいですか?"}
        t.client.chat.completions.create.side_effect = [
            reply({"20": row(source["20"], "失礼了。")}), reply({"20": row(source["20"], "那个……内裤也可以吗？")})]
        result = t._translate_chunk(source, before=["足をもう少し広げてもいいですか?"], after=["失礼します。"])
        self.assertEqual(result["20"].translation, "那个……内裤也可以吗？")
        self.assertEqual(t.client.chat.completions.create.call_count, 2)

    def test_a_question_mark_kana_spelling_and_repeated_dialogue_do_not_trigger_patch(self):
        sources = ["それで？", "はい。", "カメラ。", "かめら！", "はい。"]
        translations = ["然后呢。", "好。", "相机。", "相机！", "嗯。"]
        rows = {i:TranslationRow(s.replace("カメラ", "かめら"), zh) for i,(s,zh) in enumerate(zip(sources,translations))}
        self.assertEqual(alignment_issues(sources, rows, "简体中文"), {})

    def test_translation_sequence_shift_with_distinct_names_and_numbers(self):
        sources = ["東京本社へ行きます。","時刻は午後3時。","大阪支店に向かう。","番号はB12です。",
                   "北海道で働く。","明日から新学期。","三重県を訪ねる。"]
        translated = ["去东京总部。","时间是下午3点。","去大阪分店。","编号是B12。","在北海道工作。","明天开学。","到访三重县。"]
        aligned = {i:TranslationRow(src, translated[i]) for i,src in enumerate(sources)}
        self.assertEqual(alignment_issues(sources, aligned, "简体中文"), {})
        slipped = {i:TranslationRow(src, translated[min(i+1,len(sources)-1)]) for i,src in enumerate(sources)}
        issues = alignment_issues(sources, slipped, "简体中文")
        self.assertGreaterEqual(len(issues), 4)
        self.assertTrue(all(issue.column == "translation" for issue in issues.values()))
        self.assertEqual(alignment_issues(sources, slipped, "English"), {})

    def test_duplicate_id_and_wrong_column_language_are_repaired_locally(self):
        t = self.translator()
        draft = t._batch_reply('{"1":{"translation":"甲"},"2":{"corrected_text":"はい","translation":"嗯"},'
                               '"1":{"corrected_text":"错","translation":"错"}}')
        rows, issues = t._check_rows(draft, ["1","2"], ["誰ですか", "はい"], 0)
        self.assertEqual(set(issues), {"1"})
        self.assertEqual(set(rows), {"2"})
        self.assertIsNone(t._read_row(row("那是谁？","那是谁？"), "誰ですか"))
        self.assertIsNone(t._read_row(row("不好意思。","Sorry."), "失礼します。"))

    def test_corrected_text_is_viewable_and_survives_json_without_replacing_original(self):
        t = self.translator()
        t.client.chat.completions.create.return_value = items_reply([("seg_0001", "全巻持ってるの？", "你有全套吗？")])
        source = ASRData([ASRDataSeg("前回持ってたの?", 94710, 96380)])
        result = t.translate_subtitle(source)
        saved = result.to_json()
        seg = ASRData.from_json(saved).segments[0]
        self.assertEqual((seg.text,seg.corrected_text,seg.start_time,seg.end_time),
                         ("前回持ってたの?", "全巻持ってるの？", 94710, 96380))
        self.assertEqual(seg.translation_basis, "proposed_correction")
        self.assertEqual(seg.basis_text, "全巻持ってるの？")
        self.assertTrue(seg.basis_text_hash)
        model = SubtitleTableModel(saved)
        original = model.index(0,2)
        self.assertIn(seg.corrected_text, model.data(original, Qt.ToolTipRole))
        model.setData(original, "人工校订")
        self.assertFalse(model.data(original, Qt.ToolTipRole))

    def test_format_negotiation_is_remembered_and_plain_single_remains_compatible(self):
        t = self.translator()
        error = BadRequestError("response_format json_schema is unsupported", body=None,
                                response=httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1")))
        success = items_reply([("1", None, "嗯")])
        api = t.client.chat.completions.create
        api.side_effect = [error, success, success, success]
        t._invoke_api("JSON", "一", target_ids=["1", "2"])
        t._invoke_api("JSON", "二", target_ids=["1"])
        t._invoke_api("翻译", "はい", reference={"before":[], "after":[]})
        formats = [call.kwargs.get("response_format", {}) for call in api.call_args_list]
        self.assertEqual([fmt.get("type") for fmt in formats], ["json_schema", "json_object", "json_object", None])
        self.assertEqual(formats[0]["json_schema"]["schema"]["required"], ["items"])

    def test_unresolved_translation_is_marked_and_not_written_as_a_valid_batch(self):
        t = self.translator()
        src = "あの...パンツも...いいですか?"
        t.client.chat.completions.create.side_effect = [items_reply([("20", None, "失礼了。")]), items_reply([])]
        with patch.object(t, "_translate_single", return_value="失礼了。") as single:
            result = t._translate_chunk({"20":src}, after=["失礼します。"])
        self.assertEqual(single.call_args.args, (src, [], []))
        self.assertTrue(result["20"].review_note)
        t.cache_manager.set_llm_result.assert_not_called()

    def test_cache_includes_timing_and_reuses_both_columns(self):
        t = self.translator()
        cache = {}
        t.cache_manager.get_llm_result.side_effect = lambda content, *_args, **_kwargs: cache.get(content)
        def save(content, value, *_args, **_kwargs):
            cache[content] = value
        t.cache_manager.set_llm_result.side_effect = save
        t.client.chat.completions.create.return_value = items_reply([("seg_0001", "全巻ある？", "有全套吗？")])
        for end in (2000, 2000, 4000):
            result = t.translate_subtitle(ASRData([ASRDataSeg("前回ある？", 1000, end)]))
            self.assertEqual(result.segments[0].corrected_text, "全巻ある？")
        self.assertEqual(t.client.chat.completions.create.call_count, 2)

    def test_cancel_between_draft_and_patch_prevents_calls_and_cache_writes(self):
        t = self.translator()
        def cancel(**_):
            t.stop()
            return reply({})
        t.client.chat.completions.create.side_effect = cancel
        with self.assertRaisesRegex(RuntimeError, "取消"):
            t._translate_chunk({"1":"元の行"})
        self.assertEqual(t.client.chat.completions.create.call_count, 1)
        t.cache_manager.set_llm_result.assert_not_called()
