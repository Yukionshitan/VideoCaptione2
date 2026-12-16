# -*- coding: utf-8 -*-
"""Comprehensive unit tests for term_rules.py, ProjectTranslationContext v2, concurrency merge,
two-layer NFKC-safe cache keys, hit/miss analytics, and affected-row impact analysis.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.subtitle_processor.auto_glossary import extract_recurring_terms
from app.core.subtitle_processor.segment_cache import BatchContextSnapshot
from app.core.subtitle_processor.term_rules import (
    compute_batch_rules_version,
    compute_glossary_stats,
    filter_auto_glossary_prompt_block,
    find_affected_rows_for_glossary_changes,
    find_dnt_spans,
    mask_texts_for_dnt,
    match_glossary_for_texts,
    parse_auto_glossary_prompt_block,
    trim_subtitle_ending_protected,
    validate_match_pattern,
    verify_and_unmask_text,
)
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry,
    GlossaryEntry,
    ProjectTranslationContext,
)
from app.core.subtitle_processor.translation_state import StateConflictError


class TermRulesEngineTests(unittest.TestCase):
    def test_regex_validation_rejects_invalid_and_empty_matching_patterns(self):
        self.assertEqual(validate_match_pattern("", "literal")[0], False)
        self.assertEqual(validate_match_pattern("Alice", "literal")[0], True)
        self.assertEqual(validate_match_pattern("[unclosed", "regex")[0], False)
        self.assertEqual(validate_match_pattern(".*", "regex")[0], False)
        self.assertEqual(validate_match_pattern(r"\b", "regex")[0], False)
        self.assertEqual(validate_match_pattern(r"a*", "regex")[0], False)
        self.assertEqual(validate_match_pattern(r"\[[^\]]+\]", "regex")[0], True)

    def test_contextual_regex_trims_only_unprotected_punctuation(self):
        self.assertFalse(validate_match_pattern(r"(?=東京)", "regex")[0])
        self.assertTrue(validate_match_pattern(r"(?=東京)東京", "regex")[0])
        rules = [DoNotTranslateEntry(r"U\.S\.A\.(?=です)", match_mode="regex")]
        self.assertEqual(trim_subtitle_ending_protected(
            "这是U.S.A.。", rules, source_text="これはU.S.A.です。"
        ), "这是U.S.A.")
        self.assertEqual(trim_subtitle_ending_protected("普通文本。", rules), "普通文本")
        spans = find_dnt_spans("New York City", ["New York", "York City"])
        self.assertEqual([span.text for span in spans], ["New York City"])

    def test_variants_survive_confirmation_while_manual_slashes_stay_literal(self):
        ctx = ProjectTranslationContext("aliases", target_language="简体中文")
        ctx.merge_auto_glossary("简体中文", [("コンシェルジュ/コンシルジュ", "礼宾", "")])
        entry = ctx.glossary_for_language()[0]
        entry.status = "user_verified"
        restored = ProjectTranslationContext.from_dict(ctx.to_dict()).verified_glossary()
        for form in ("コンシェルジュ", "コンシルジュ"):
            self.assertEqual(len(match_glossary_for_texts([form], restored)), 1)
        self.assertFalse(match_glossary_for_texts(["AC"], [GlossaryEntry("AC/DC", "乐队")]))
        stats = compute_glossary_stats(
            [{"original_subtitle": "コンシルジュ", "translated_subtitle": "请进"}], restored
        )
        self.assertEqual(stats[0].unfollowed_rows, (0,))

    def test_import_respects_named_buckets_and_conflicts_over_auto_writes(self):
        src = ProjectTranslationContext("src", target_language="简体中文")
        src.set_glossary_for_language("简体中文", [GlossaryEntry("東京", "东京")])
        src.set_glossary_for_language("英语", [GlossaryEntry("東京", "Tokyo")])
        dst = ProjectTranslationContext("dst", target_language="英语")
        dst.import_rules_payload(src.to_dict())
        self.assertEqual(dst.verified_glossary()[0].target, "Tokyo")
        with self.assertRaises(ValueError):
            dst.import_rules_payload(src.to_dict(), "法语")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "clip.raw.srt"
            p.touch()
            old, path = ProjectTranslationContext.load(str(p))
            old.save(path)
            newer, _ = ProjectTranslationContext.load(str(p))
            newer.background = "人工修改"
            newer.save(path, expected_revision=1)
            ProjectTranslationContext.merge_auto_glossary_on_disk(str(p), None, "简体中文", [("黒田", "黑田", "")])
            with self.assertRaises(StateConflictError):
                old.save(path, expected_revision=1)
            self.assertEqual(ProjectTranslationContext.load(str(p))[0].background, "人工修改")

    def test_dnt_overlap_resolution_and_dynamic_salt_collision_avoidance(self):
        rules = [
            DoNotTranslateEntry("Project", match_mode="literal"),
            DoNotTranslateEntry("Project SEKAI", match_mode="literal"),
            DoNotTranslateEntry(r"\[[^\]]+\]", match_mode="regex"),
        ]
        spans = find_dnt_spans("こちらはProject SEKAI [笑] です", rules)
        self.assertEqual([s.text for s in spans], ["Project SEKAI", "[笑]"])

        # Dynamic salt avoids collision when source already contains [[DNT_0]]
        res = mask_texts_for_dnt(
            {"1": "Literal [[DNT_0]] and Project SEKAI"},
            [DoNotTranslateEntry("Project SEKAI")],
        )
        self.assertNotEqual(res.salt, "DNT")
        self.assertIn("[[DNT_0]]", res.masked_texts["1"])
        self.assertIn(f"[[{res.salt}_0]]", res.masked_texts["1"])
        unmasked = verify_and_unmask_text(res.masked_texts["1"], row_key="1", mask_result=res)
        self.assertTrue(unmasked.ok)
        self.assertEqual(unmasked.text, "Literal [[DNT_0]] and Project SEKAI")

    def test_dnt_strict_verification_ownership_multiplicity_foreign_forged_and_soft_restore(self):
        rules = [DoNotTranslateEntry("Project SEKAI"), DoNotTranslateEntry("U.S.A.")]
        mask = mask_texts_for_dnt(
            {
                "1": "こちらはProject SEKAIです。",
                "2": "私はU.S.A.から来ました。",
                "3": "普通の台詞です。",
            },
            rules,
        )
        tok1 = mask.bindings_by_row["1"][0].token  # [[DNT_0]]
        tok2 = mask.bindings_by_row["2"][0].token  # [[DNT_1]]

        # 1. Exact restore
        ok_res = verify_and_unmask_text(f"这里是{tok1}。", row_key="1", mask_result=mask)
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.text, "这里是Project SEKAI。")

        # 2. Soft restore (extra spaces + lowercase)
        soft_res = verify_and_unmask_text("这里是[[ dnt_0 ]]。", row_key="1", mask_result=mask)
        self.assertTrue(soft_res.ok)
        self.assertEqual(soft_res.text, "这里是Project SEKAI。")
        self.assertEqual(soft_res.soft_restored, 1)

        # 3. Missing placeholder -> MUST fail
        miss = verify_and_unmask_text("这里是。", row_key="1", mask_result=mask)
        self.assertFalse(miss.ok)
        self.assertEqual(len(miss.missing_tokens), 1)
        self.assertIn("丢失", miss.reason)

        # 4. Duplicate placeholder -> MUST fail
        dup = verify_and_unmask_text(f"这里是{tok1}和{tok1}。", row_key="1", mask_result=mask)
        self.assertFalse(dup.ok)
        self.assertEqual(len(dup.duplicate_tokens), 1)
        self.assertIn("重复", dup.reason)

        # 5. Cross-row foreign placeholder leakage -> MUST fail (both protected and unprotected rows!)
        foreign_1 = verify_and_unmask_text(f"这里是{tok2}。", row_key="1", mask_result=mask)
        self.assertFalse(foreign_1.ok)
        self.assertTrue(foreign_1.foreign_tokens)
        self.assertIn("串位", foreign_1.reason)

        foreign_unprotected = verify_and_unmask_text(f"普通台词{tok1}。", row_key="3", mask_result=mask)
        self.assertFalse(foreign_unprotected.ok)
        self.assertTrue(foreign_unprotected.foreign_tokens)

        # 6. Forged / malformed placeholder -> MUST fail
        forged = verify_and_unmask_text(f"这里是{tok1} [[DNT_999]]。", row_key="1", mask_result=mask)
        self.assertFalse(forged.ok)
        self.assertTrue(forged.forged_tokens)
        self.assertIn("伪造", forged.reason)

        broken = verify_and_unmask_text("这里是[[DNT_0]。", row_key="1", mask_result=mask)
        self.assertFalse(broken.ok)

    def test_protected_punctuation_trimming_preserves_dnt_trailing_periods(self):
        rules = [DoNotTranslateEntry("U.S.A."), DoNotTranslateEntry("Co., Ltd.")]
        self.assertEqual(trim_subtitle_ending_protected("这是U.S.A.", rules), "这是U.S.A.")
        self.assertEqual(trim_subtitle_ending_protected("这是U.S.A.。", rules), "这是U.S.A.")
        self.assertEqual(trim_subtitle_ending_protected("来自Co., Ltd.", rules), "来自Co., Ltd.")
        self.assertEqual(trim_subtitle_ending_protected("来自Co., Ltd.，", rules), "来自Co., Ltd.")
        self.assertEqual(trim_subtitle_ending_protected("普通句子。", rules), "普通句子")

    def test_per_batch_glossary_matching_and_dnt_precedence(self):
        glossary = [
            GlossaryEntry("Alice", "爱丽丝", note="女主", status="user_verified"),
            GlossaryEntry("Black Rose", "黑蔷薇", note="组织", status="user_verified"),
            GlossaryEntry(r"魔導[器具]", "魔导具", match_mode="regex", status="user_verified"),
            GlossaryEntry("Project SEKAI", "世界计划", status="user_verified"),
            GlossaryEntry("RejectedTerm", "禁用", status="rejected"),
        ]
        dnt = [DoNotTranslateEntry("Project SEKAI")]

        # Batch 1 only mentions Alice and Project SEKAI (Project SEKAI is protected by DNT!)
        m1 = match_glossary_for_texts(["Alice loves Project SEKAI."], glossary, dnt_rules=dnt)
        self.assertEqual([r.source for r in m1], ["Alice"])

        # Batch 2 mentions regex match 魔導器 and Black Rose
        m2 = match_glossary_for_texts(["Black Roseの魔導器だ"], glossary, dnt_rules=dnt)
        self.assertEqual({r.source for r in m2}, {"Black Rose", r"魔導[器具]"})

    def test_nfkc_and_whitespace_sensitive_dnt_spans_never_collide_in_segment_cache(self):
        dnt_full = [DoNotTranslateEntry("ＡＢＣ"), DoNotTranslateEntry("ABC")]
        m_full = mask_texts_for_dnt({"1": "这是ＡＢＣ"}, dnt_full)
        m_half = mask_texts_for_dnt({"1": "这是ABC"}, dnt_full)

        v_full = compute_batch_rules_version(mask_result=m_full, row_order=["1"])
        v_half = compute_batch_rules_version(mask_result=m_half, row_order=["1"])
        self.assertNotEqual(v_full, v_half)

        snap_full = BatchContextSnapshot.build(
            batch_rows=[{"src": "这是ＡＢＣ", "gap": 0.0}],
            before=[], after=[],
            source_language="zh", target_language="en",
            base_url="https://api.example/v1", model_name="m1",
            temperature=0.3, is_reflect=False, prompt_hash="p1",
            glossary_version=v_full,
            exact_dnt_spans_by_slot=[m_full.exact_spans_by_row["1"]],
        )
        snap_half = BatchContextSnapshot.build(
            batch_rows=[{"src": "这是ABC", "gap": 0.0}],
            before=[], after=[],
            source_language="zh", target_language="en",
            base_url="https://api.example/v1", model_name="m1",
            temperature=0.3, is_reflect=False, prompt_hash="p1",
            glossary_version=v_half,
            exact_dnt_spans_by_slot=[m_half.exact_spans_by_row["1"]],
        )
        self.assertNotEqual(
            snap_full.segment_cache_key(0, "这是ＡＢＣ"),
            snap_half.segment_cache_key(0, "这是ABC"),
        )

        # Consecutive spaces inside DNT literal also stay distinct
        dnt_ws = [DoNotTranslateEntry(r"foo\s+bar", match_mode="regex")]
        m_ws1 = mask_texts_for_dnt({"1": "foo bar"}, dnt_ws)
        m_ws2 = mask_texts_for_dnt({"1": "foo  bar"}, dnt_ws)
        self.assertNotEqual(
            compute_batch_rules_version(mask_result=m_ws1, row_order=["1"]),
            compute_batch_rules_version(mask_result=m_ws2, row_order=["1"]),
        )


class ProjectTranslationContextV2Tests(unittest.TestCase):
    def test_language_isolation_shared_dnt_and_legacy_auto_glossary_no_resurrection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sub = Path(tmp) / "ep01.srt"
            sub.write_text("", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ):
                ctx, path = ProjectTranslationContext.load(str(sub))
                ctx.set_glossary_for_language("简体中文", [
                    GlossaryEntry("佐々木", "佐佐木", status="user_verified"),
                    GlossaryEntry("誤抽出", "误提取", status="rejected"),
                ])
                ctx.set_glossary_for_language("英语", [
                    GlossaryEntry("佐々木", "Sasaki", status="user_verified"),
                ])
                ctx.do_not_translate = [DoNotTranslateEntry("Project SEKAI")]
                ctx.save(path)

                loaded, _ = ProjectTranslationContext.load(str(sub))
                zh = loaded.verified_glossary("简体中文")
                en = loaded.verified_glossary("英语")
                self.assertEqual([(e.source, e.target) for e in zh], [("佐々木", "佐佐木")])
                self.assertEqual([(e.source, e.target) for e in en], [("佐々木", "Sasaki")])
                # DNT shared across languages
                self.assertEqual([d.pattern for d in loaded.active_do_not_translate()], ["Project SEKAI"])

                # Legacy auto_glossary_prompt filtering never resurrects rejected or DNT terms
                legacy_block = "【全片高频人名与术语统一参考】\n誤抽出 -> 误提取（人名）\nProject SEKAI -> 世界计划\n新キャラ -> 新角色（人名）"
                filtered = filter_auto_glossary_prompt_block(
                    legacy_block,
                    rejected_sources=loaded.rejected_glossary_sources("简体中文"),
                    verified_sources={e.source for e in zh},
                    dnt_rules=loaded.active_do_not_translate(),
                )
                self.assertNotIn("誤抽出", filtered)
                self.assertNotIn("Project SEKAI", filtered)
                self.assertIn("新キャラ -> 新角色", filtered)

                # Migration into context also respects rejected and DNT
                added = loaded.migrate_legacy_auto_glossary("简体中文", legacy_block)
                self.assertEqual(added, 1)
                sources_zh = {e.source: e.normalized_status() for e in loaded.glossary_for_language("简体中文")}
                self.assertEqual(sources_zh["誤抽出"], "rejected")
                self.assertEqual(sources_zh["新キャラ"], "model_suggested")
                self.assertNotIn("Project SEKAI", sources_zh)

    def test_concurrent_background_merge_never_overwrites_manual_edits_or_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            sub = Path(tmp) / "ep02.srt"
            sub.write_text("", encoding="utf-8")

            with patch("app.core.subtitle_processor.translation_state.CACHE_PATH", cache_dir), patch(
                "app.core.subtitle_processor.translation_context.CACHE_PATH", cache_dir
            ):
                # User starts editing at revision 0 -> saves manual edit (rev 1)
                ctx, path = ProjectTranslationContext.load(str(sub))
                ctx.set_glossary_for_language("简体中文", [
                    GlossaryEntry("佐々木", "佐佐木先生", status="user_verified"),
                    GlossaryEntry("雑音", "杂音", status="rejected"),
                ])
                ctx.save(path)
                self.assertEqual(ctx.context_revision, 1)

                # Background auto-glossary runs concurrently and tries to write Sasaki + 雑音 + ユナ
                merged_ctx, added = ProjectTranslationContext.merge_auto_glossary_on_disk(
                    str(sub),
                    None,
                    "简体中文",
                    [
                        ("佐々木", "佐佐木", "人名"),
                        ("雑音", "杂音", "词"),
                        ("ユナ", "优奈", "人名"),
                    ],
                )
                self.assertEqual(added, 1)
                self.assertEqual(merged_ctx.context_revision, 2)
                by_src = {e.source: e for e in merged_ctx.glossary_for_language("简体中文")}
                # User's manual translation & rejection MUST remain untouched!
                self.assertEqual(by_src["佐々木"].target, "佐佐木先生")
                self.assertEqual(by_src["佐々木"].status, "user_verified")
                self.assertEqual(by_src["雑音"].status, "rejected")
                # New background term was merged cleanly
                self.assertEqual(by_src["ユナ"].target, "优奈")
                self.assertEqual(by_src["ユナ"].status, "model_suggested")

                # If user had dialog open from rev 1 and saves now (while only background advanced to rev 2),
                # save with merge_background_for_language merges cleanly instead of losing ユナ!
                ctx.set_glossary_for_language("简体中文", [
                    GlossaryEntry("佐々木", "佐佐木老师", status="user_verified"),
                    GlossaryEntry("雑音", "杂音", status="rejected"),
                ])
                ctx.save(path, expected_revision=1, merge_background_for_language="简体中文", write_kind="manual")
                reloaded, _ = ProjectTranslationContext.load(str(sub))
                by_src2 = {e.source: e for e in reloaded.glossary_for_language("简体中文")}
                self.assertEqual(by_src2["佐々木"].target, "佐佐木老师")
                self.assertEqual(by_src2["ユナ"].target, "优奈")

                # A stale second manual window trying to save over rev 3 MUST raise StateConflictError
                stale_ctx, _ = ProjectTranslationContext.load(str(sub))
                with self.assertRaises(StateConflictError):
                    stale_ctx.save(path, expected_revision=1, write_kind="manual")

    def test_hit_stats_and_affected_rows_protect_frozen_and_user_edited(self):
        rows = [
            {"original_subtitle": "佐々木さんおはよう", "translated_subtitle": "佐佐木早安", "review_status": "pending", "edit_origin": "llm"},
            {"original_subtitle": "佐々木さんありがとう", "translated_subtitle": "傻傻木谢谢", "review_status": "pending", "edit_origin": "llm"},
            {"original_subtitle": "佐々木さん定稿", "translated_subtitle": "佐佐木定稿", "review_status": "frozen", "edit_origin": "user_edited"},
            {"original_subtitle": "佐々木さん手改", "translated_subtitle": "佐佐木手改", "review_status": "pending", "edit_origin": "user_edited"},
            {"original_subtitle": "普通的台词", "translated_subtitle": "普通台词", "review_status": "pending", "edit_origin": "llm"},
        ]
        old_entries = [GlossaryEntry("佐々木", "佐佐木", status="user_verified")]
        new_entries = [GlossaryEntry("佐々木", "佐佐木先生", status="user_verified")]

        stats = compute_glossary_stats(rows, old_entries)
        self.assertEqual(stats[0].hit_count, 4)
        self.assertEqual(stats[0].unfollowed_rows, (1,))

        impacts = find_affected_rows_for_glossary_changes(old_entries, new_entries, rows)
        self.assertEqual([x.row_index for x in impacts], [0, 1, 2, 3])
        by_idx = {x.row_index: x for x in impacts}
        self.assertTrue(by_idx[0].default_selected)
        self.assertTrue(by_idx[1].default_selected)
        self.assertFalse(by_idx[2].default_selected)
        self.assertTrue(by_idx[2].is_frozen)
        self.assertFalse(by_idx[3].default_selected)
        self.assertTrue(by_idx[3].is_user_edited)

    def test_auto_glossary_recalls_english_proper_nouns_and_skips_dnt_and_blocked(self):
        lines = [
            "Alice joined Black Rose yesterday.",
            "Black Rose gave Alice a mission in Project SEKAI.",
            "Project SEKAI is protected.",
            "BlockedName appeared twice.",
            "BlockedName should not be recalled.",
        ]
        terms = extract_recurring_terms(
            lines,
            blocked_terms=["BlockedName"],
            do_not_translate_rules=[DoNotTranslateEntry("Project SEKAI")],
        )
        forms = {f for t in terms for f in t.forms}
        self.assertIn("Alice", forms)
        self.assertIn("Black Rose", forms)
        self.assertNotIn("Project SEKAI", forms)
        self.assertNotIn("BlockedName", forms)


if __name__ == "__main__":
    unittest.main()
