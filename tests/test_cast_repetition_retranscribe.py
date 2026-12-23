"""Tests for self-intro Role–VA validation, repetition review flagging, row re-transcription, and audition UX."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.row_retranscriber import RowRetranscribeResult, retranscribe_subtitle_rows
from app.core.subtitle_processor.cast_validator import (
    CastPair,
    extract_self_intro,
    parse_cast_pairs_from_text,
    resolve_cast_pairs,
    validate_self_intro,
)
from app.core.subtitle_processor.rate_limit import RateLimitRegistry
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_alignment import (
    apply_sequence_risk_notes,
    assess_sequence_risks,
)
from app.core.subtitle_processor.translation_context import ProjectTranslationContext


def _llm_resp(payload: dict):
    msg = Mock(content=json.dumps(payload, ensure_ascii=False))
    choice = Mock(message=msg, finish_reason="stop")
    usage = Mock(prompt_tokens=10, completion_tokens=10, total_tokens=20)
    return Mock(choices=[choice], usage=usage)


class CastValidatorTests(unittest.TestCase):
    def test_idolmaster_real_self_intros_high_confidence_auto_correct(self):
        pairs = resolve_cast_pairs(
            project_hint="【偶像大师_幕后花絮】THE IDOLM@STER 765PRO ALLSTARS LIVE ～NEVER END IDOL～.mp4"
        )
        self.assertGreaterEqual(len(pairs), 13)

        cases = [
            (
                "木更吉派役、今谷紗美です。",
                "如吉手派役、今村彩夏です",
                "饰演如吉手派的今村彩夏",
                "auto_corrected",
                "如月千早役、今井麻美です。",
                ("如月千早", "今井麻美"),
            ),
            (
                "そして菊池誠役、平田博美です。",
                "",
                "然后我是饰演菊地真役的平田宏美",
                "auto_corrected",
                "そして菊地真役、平田宏美です。",
                ("菊地真的平田宏美",),
            ),
            (
                "はい、みなせいより役、久喜宮玲恵です。",
                "はい、水瀬伊織役、釘宮理恵です",
                "我是饰演水濑伊织的钉宫理恵",
                "auto_corrected",
                "はい、水瀬伊織役、釘宮理恵です。",
                ("水濑伊织", "钉宫理"),
            ),
            (
                "はい、秋月律子役、若林直美です。",
                "",
                "是的，我是饰演秋月律子的若林直美",
                "exact",
                "",
                ("秋月律子", "若林直美"),
            ),
            (
                "がなは響き役のまくらまのみです。",
                "がはな響役の沼倉愛美です",
                "我是饰演我那霸响的沼仓爱美",
                "auto_corrected",
                "我那覇響役の沼倉愛美です。",
                ("我那霸响", "沼仓爱美"),
            ),
            (
                "おとなし小鳥役のたきたじゅりです。",
                "音無小鳥役の滝田樹里です",
                "我是饰演音无小鸟的泷田树里",
                "auto_corrected",
                "音無小鳥役の滝田樹里です。",
                ("音无小鸟", "泷田树里"),
            ),
        ]
        for src, llm_corr, llm_tr, expected_status, expected_ja, zh_tokens in cases:
            with self.subTest(src=src):
                res = validate_self_intro(
                    src,
                    proposed_corrected=llm_corr,
                    current_translation=llm_tr,
                    target_language="简体中文",
                    cast_pairs=pairs,
                )
                self.assertEqual(res.status, expected_status, f"{src} -> {res}")
                if expected_ja:
                    self.assertEqual(res.corrected_ja, expected_ja)
                for tok in zh_tokens:
                    self.assertIn(tok, res.updated_translation)

    def test_low_confidence_ambiguous_and_conflict_trigger_manual_review(self):
        pairs = resolve_cast_pairs(project_hint="IDOLM@STER 765PRO")

        # Cross-pair Role–VA conflict: 如月千早 with 釘宮理恵 (wrong VA for 千早!)
        conflict = validate_self_intro(
            "如月千早役、釘宮理恵です。",
            target_language="简体中文",
            cast_pairs=pairs,
        )
        self.assertEqual(conflict.status, "needs_review")
        self.assertEqual(conflict.review_code, "self_intro_cast_mismatch")
        self.assertEqual(conflict.corrected_ja, "")

        # Ambiguous twin role (双海亜美 vs 双海真美 both voiced by 下田麻美) when role is garbled
        ambiguous = validate_self_intro(
            "ふたみえみ役のしもだあさみです。",
            target_language="简体中文",
            cast_pairs=pairs,
        )
        self.assertEqual(ambiguous.status, "needs_review")
        self.assertEqual(ambiguous.review_code, "self_intro_cast_review")

        # Heavily corrupted / unknown person -> needs_review, never blindly overwritten
        unknown = validate_self_intro(
            "まったくべつじん役のたれかさんです。",
            target_language="简体中文",
            cast_pairs=pairs,
        )
        self.assertEqual(unknown.status, "needs_review")

    def test_preset_never_pollutes_unrelated_projects_and_unverified_rewrites_flag_review(self):
        # Unrelated video filename + single unrelated self-intro MUST NOT activate 765PRO preset
        unrelated_pairs = resolve_cast_pairs(
            project_hint="SPSB-98.mp4",
            sample_sources=["こんにちは。", "木更吉派役、今谷紗美です。"],
        )
        self.assertEqual(unrelated_pairs, [])

        # Without a cast table, LLM hallucinating completely different names MUST flag manual review
        res = validate_self_intro(
            "木更吉派役、今谷紗美です。",
            proposed_corrected="如吉手派役、今村彩夏です。",
            current_translation="饰演如吉手派的今村彩夏",
            target_language="简体中文",
            cast_pairs=[],
        )
        self.assertEqual(res.status, "needs_review")
        self.assertEqual(res.review_code, "self_intro_unverified_cast")

        # Generic non-character clauses are ignored
        self.assertIsNone(extract_self_intro("主役の人です。"))
        self.assertIsNone(extract_self_intro("大事な役のことです。"))

    def test_custom_cast_pairs_parse_and_project_context_round_trip(self):
        parsed = parse_cast_pairs_from_text(
            "如月千早(きさらぎちはや)役 = 今井麻美(いまいあさみ) -> 如月千早 / 今井麻美\n"
            "高坂穂乃果（CV：新田恵海）\n"
            "角色：星野アイ / 声优：高橋李依"
        )
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0].role_ja, "如月千早")
        self.assertEqual(parsed[0].role_reading, "きさらぎちはや")
        self.assertEqual(parsed[0].va_ja, "今井麻美")
        self.assertEqual(parsed[1].role_ja, "高坂穂乃果")
        self.assertEqual(parsed[1].va_ja, "新田恵海")
        self.assertEqual(parsed[2].role_ja, "星野アイ")
        self.assertEqual(parsed[2].va_ja, "高橋李依")

        with tempfile.TemporaryDirectory() as tmp:
            ctx = ProjectTranslationContext(
                project_id="proj-1",
                project_label="demo",
                cast_pairs=[CastPair("星野アイ", "高橋李依", "星野爱", "高桥李依", "ほしのあい", "たかはしりえ")],
            )
            path = Path(tmp) / "ctx.json"
            ctx.save(path)
            loaded = ProjectTranslationContext.from_dict(json.loads(path.read_text(encoding="utf-8")))
            self.assertEqual(len(loaded.cast_pairs), 1)
            self.assertEqual(loaded.cast_pairs[0].va_zh, "高桥李依")


class SequenceRepetitionRiskTests(unittest.TestCase):
    def test_consecutive_repetitions_and_symbol_loops_flagged_without_false_alarms(self):
        segs = [
            # Symbol/wave-dash loop (Idolmaster #10-#14)
            ASRDataSeg("〜 〜〜〜〜〜〜〜〜〜〜〜〜〜〜〜〜", 60710, 62260, translated_text="~~"),
            # Normal 2x short reply (Idolmaster #54-#55) -> MUST NOT flag
            ASRDataSeg("はーい!", 100000, 101000, translated_text="好！"),
            ASRDataSeg("はーい!", 101200, 102000, translated_text="好！"),
            # Normal 2x sentence (Idolmaster #189-#190) -> MUST NOT flag
            ASRDataSeg("これは好きです。", 200000, 201500, translated_text="我喜欢这个"),
            ASRDataSeg("これは好きです。", 201600, 203000, translated_text="我喜欢这个"),
            # Consecutive 4x ASR hallucination loop (Idolmaster #114-#117) -> MUST flag all 4
            ASRDataSeg("明日も夜中。", 1225880, 1227130, translated_text="明天也是半夜"),
            ASRDataSeg("明日も夜中。", 1227130, 1229020, translated_text="明天也是半夜"),
            ASRDataSeg("明日も夜中。", 1229020, 1230770, translated_text="明天也是半夜"),
            ASRDataSeg("明日も夜中。", 1230770, 1237000, translated_text="明天也是半夜"),
            # Inline repetition inside 1 cue -> MUST flag
            ASRDataSeg("明日も夜中。明日も夜中。明日も夜中。", 1300000, 1305000, translated_text="明天也是半夜"),
        ]
        risks = assess_sequence_risks(segs)
        self.assertIn("symbol_repetition_loop", {f.code for f in risks[0]})
        self.assertNotIn(1, risks)
        self.assertNotIn(2, risks)
        self.assertNotIn(3, risks)
        self.assertNotIn(4, risks)
        for idx in (5, 6, 7, 8):
            self.assertIn("consecutive_repetition", {f.code for f in risks[idx]})
            self.assertTrue(all(f.requires_review for f in risks[idx]))
        self.assertIn("inline_repetition", {f.code for f in risks[9]})

        # Frozen rows are never overwritten by apply_sequence_risk_notes
        segs[6].review_status = "frozen"
        count = apply_sequence_risk_notes(segs)
        self.assertEqual(count, 5)  # idx 0, 5, 7, 8, 9
        self.assertEqual(segs[6].translation_note, "")
        self.assertIn("连续重复 4 次", segs[5].translation_note)
        self.assertIn("重听", segs[5].translation_note)

    def test_translator_end_to_end_cast_auto_correction_and_cross_chunk_repetition(self):
        RateLimitRegistry.reset()
        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CacheManager"
        ):
            t = OpenAITranslator(
                thread_num=1,
                batch_num=3,
                target_language="简体中文",
                model="test-model",
                use_cache=False,
                base_url="https://api.example/v1",
                api_key="sk-test",
                project_hint="THE IDOLM@STER 765PRO ALLSTARS.mp4",
            )
        t.client = Mock()
        t.cache_manager.get_llm_result.return_value = None
        self.addCleanup(t.stop)

        # 6 segments across 2 chunks (batch_num=3):
        # Rows 1-4 are consecutive "明日も夜中。" spanning chunk 1 & chunk 2!
        # Row 5 is Idolmaster #119 where LLM hallucinates 如吉手派 / 今村彩夏
        # Row 6 is a cross-pair conflict 如月千早役、釘宮理恵です -> must flag for human review
        segs = [
            ASRDataSeg("明日も夜中。", 1225880, 1227130),
            ASRDataSeg("明日も夜中。", 1227130, 1229020),
            ASRDataSeg("明日も夜中。", 1229020, 1230770),
            ASRDataSeg("明日も夜中。", 1230770, 1237000),
            ASRDataSeg("木更吉派役、今谷紗美です。", 1242000, 1245000),
            ASRDataSeg("如月千早役、釘宮理恵です。", 1246000, 1249000),
        ]

        def _fake_create(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            items = []
            for entry in payload["targets"]:
                rid = entry["id"]
                src = entry["src"]
                if "木更吉派" in src:
                    items.append({"id": rid, "corrected_text": "如吉手派役、今村彩夏です。", "translation": "饰演如吉手派的今村彩夏"})
                elif "釘宮理恵" in src:
                    items.append({"id": rid, "corrected_text": None, "translation": "饰演如月千早的钉宫理惠"})
                else:
                    items.append({"id": rid, "corrected_text": None, "translation": "明天也是半夜"})
            return _llm_resp({"items": items})

        t.client.chat.completions.create.side_effect = _fake_create
        out = t.translate_subtitle(ASRData(segs))

        # Rows 1-4 flagged across chunk boundary
        for i in range(4):
            self.assertIn("连续重复 4 次", out.segments[i].translation_note)

        # Row 5 high-confidence auto-corrected (canonical JA & ZH, NO manual review needed)
        self.assertEqual(out.segments[4].corrected_text, "如月千早役、今井麻美です。")
        self.assertIn("如月千早", out.segments[4].translated_text)
        self.assertIn("今井麻美", out.segments[4].translated_text)
        self.assertEqual(out.segments[4].translation_note, "")

        # Row 6 Role–VA mismatch flagged for human review
        self.assertIn("关联冲突", out.segments[5].translation_note)


class RowRetranscriberAndUITests(unittest.TestCase):
    def test_retranscribe_subtitle_rows_includes_merged_span_and_prefers_non_looping_qwen(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "live.mp4"
            media.write_bytes(b"fake")
            fake_engine = Mock(repair_model="large-v3", model_dir=tmp)

            def fake_extract(_media, _s, _e, wav_path, **_kw):
                Path(wav_path).write_bytes(b"RIFF")
                return {"rms_db": -18.5}

            def fake_whisper(_engine, clips, _progress):
                # Merged clip (idx 0) still loops on Whisper; row clips (1, 2) return old text
                clips[0]["whisper"] = "明日も夜中。明日も夜中。明日も夜中。"
                clips[1]["whisper"] = "明日も夜中。"
                clips[2]["whisper"] = "明日も夜中。"

            def fake_qwen(_engine, clips, _folder, _progress):
                return {
                    0: {"text": "じゃあ自己紹介いきましょう", "language": "ja", "whisper_kana": "あしたもよなか", "qwen_kana": "じゃあじこしょうかい"},
                    1: {"text": "じゃあ次は", "language": "ja", "whisper_kana": "あしたもよなか", "qwen_kana": "じゃあつぎは"},
                    2: {"text": "自己紹介です", "language": "ja", "whisper_kana": "あしたもよなか", "qwen_kana": "じこしょうかい"},
                }

            with patch("app.core.bk_asr.row_retranscriber._build_whisper_engine", return_value=fake_engine), \
                 patch("app.core.bk_asr.row_retranscriber._extract_row_clip", side_effect=fake_extract), \
                 patch("app.core.bk_asr.row_retranscriber._whisper_clips", side_effect=fake_whisper), \
                 patch("app.core.bk_asr.row_retranscriber._qwen_clips", side_effect=fake_qwen), \
                 patch("app.core.bk_asr.row_retranscriber.resolve_qwen_model_dir", return_value=Path(tmp)):
                results = retranscribe_subtitle_rows(
                    str(media),
                    [
                        (113, "114", 1225880, 1227130, "明日も夜中。"),
                        (114, "115", 1227130, 1229020, "明日も夜中。"),
                    ],
                    qwen_only=False,
                )
            self.assertEqual(len(results), 3)
            self.assertTrue(results[0].is_merged)
            self.assertEqual(results[0].source_rows, (113, 114))
            self.assertEqual(results[0].recommended_text, "じゃあ自己紹介いきましょう")
            self.assertEqual(results[1].recommended_text, "じゃあ次は")

    def test_subtitle_interface_retranscribe_and_no_click_autoplay_and_single_primary(self):
        from qt_test_support import application as qt_application
        from qfluentwidgets import PrimaryPushButton
        from app.components.row_retranscribe_dialog import RowRetranscribeDialog
        from app.view.subtitle_interface import SubtitleInterface

        self.assertIsNotNone(qt_application)
        widget = SubtitleInterface()
        self.addCleanup(widget.deleteLater)

        # Strictly 1 solid PrimaryPushButton invariant preserved
        primaries = widget.findChildren(PrimaryPushButton)
        self.assertEqual(len(primaries), 1)
        self.assertIs(primaries[0], widget.start_button)
        self.assertTrue(hasattr(widget, "retranscribe_button"))
        self.assertTrue(hasattr(widget, "retranscribe_row_btn"))

        widget.model._data = {
            "1": {"start_time": 1000, "end_time": 2000, "original_subtitle": "明日も夜中。", "translated_subtitle": "明天也是半夜"},
            "2": {"start_time": 2000, "end_time": 3000, "original_subtitle": "明日も夜中。", "translated_subtitle": "明天也是半夜"},
            "3": {"start_time": 3000, "end_time": 4000, "original_subtitle": "こんにちは。", "translated_subtitle": "你好"},
        }
        widget.model.layoutChanged.emit()

        # Applying merged replacement replaces rows 0 & 1 with a single updated row
        updated = widget._apply_retranscribed_rows([
            {"is_merged": True, "row_index": -1, "source_rows": (0, 1), "start_ms": 1000, "end_ms": 3000, "text": "じゃあ始めましょう。"}
        ])
        self.assertEqual(updated, [0])
        self.assertEqual(widget.model.rowCount(), 2)
        self.assertEqual(widget.model._data["1"]["original_subtitle"], "じゃあ始めましょう。")
        self.assertEqual(widget.model._data["2"]["original_subtitle"], "こんにちは。")

        # Verify RowRetranscribeDialog mutual exclusion & single PrimaryPushButton
        with patch.object(RowRetranscribeDialog, "_start_worker"):
            dlg = RowRetranscribeDialog("dummy.mp4", [(0, "1", 1000, 2000, "旧1"), (1, "2", 2000, 3000, "旧2")], None)
            self.addCleanup(dlg.deleteLater)
            self.assertEqual(len(dlg.findChildren(PrimaryPushButton)), 1)
            dlg._on_finished([
                RowRetranscribeResult(-1, "1–2 (合并整段)", 1000, 3000, "旧1 / 旧2", "合并新文本", "合并新文本", "合并新文本", "双模型读音相符", 1.0, True, (0, 1)),
                RowRetranscribeResult(0, "1", 1000, 2000, "旧1", "新1", "新1", "新1", "双模型读音相符", 1.0, False, (0,)),
                RowRetranscribeResult(1, "2", 2000, 3000, "旧2", "新2", "新2", "新2", "双模型读音相符", 1.0, False, (1,)),
            ])
            # Individual rows checked by default; checking merged unchecks individuals
            from PyQt5.QtCore import Qt
            self.assertEqual(dlg.table.item(1, 0).checkState(), Qt.Checked)
            dlg.table.item(0, 0).setCheckState(Qt.Checked)
            self.assertEqual(dlg.table.item(1, 0).checkState(), Qt.Unchecked)
            self.assertEqual(dlg.table.item(2, 0).checkState(), Qt.Unchecked)
            chosen = dlg.selected_replacements()
            self.assertEqual(len(chosen), 1)
            self.assertTrue(chosen[0]["is_merged"])


if __name__ == "__main__":
    unittest.main()
