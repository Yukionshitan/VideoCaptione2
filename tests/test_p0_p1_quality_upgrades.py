import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import isolated_app_data  # noqa: F401
from qt_test_support import application

from app.application.review_service import ReviewService
from app.application.subtitle_edit_service import SubtitleEditService
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_PROPOSED_CORRECTION,
    compute_basis_text_hash,
)
from app.core.bk_asr.asr_evidence import build_from_faster_whisper
from app.core.bk_asr.gap_verifier import (
    HALLUCINATION_REASON,
    READINGS_AGREE,
    RISKY_AGREED_REASON,
    SHORT_READINGS_AGREE,
    SHORT_WEAK_AUDIO_REASON,
    TIER_AGREED,
    TIER_DISPUTED,
    TIER_LOW_CONFIDENCE,
    WEAK_AGREED_REASON,
    _assess_hallucination_risk,
    compare_readings,
    infer_tier,
)
from app.core.bk_asr.japanese_segment_refiner import REFINER_VERSION, JapaneseSegmentRefiner
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor.auto_glossary import (
    AutoGlossaryResult,
    _to_zh_name,
    build_auto_glossary,
    extract_recurring_terms,
)
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.rate_limit import RateLimitRegistry
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_alignment import (
    HIGH_RISK_PHONETIC_MSG,
    SOURCE_LOCKED_REVIEW_PREFIX,
    UNVERIFIED_PHONETIC_MSG,
    assess_content_risks,
    high_confidence_l3_candidates,
    make_translation_row,
)
from app.core.subtitle_processor.translation_state import ProjectTranslationState
from app.core.subtitle_workspace import SubtitleWorkspace


def _llm_resp(obj: dict):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(obj, ensure_ascii=False)),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )


def _words(specs):
    return [{"word": w, "start": st, "end": en, "probability": prob} for w, st, en, prob in specs]


class P0AAutoGlossaryTests(unittest.TestCase):
    def test_odoriji_expansion_and_short_clip_local_only(self):
        self.assertEqual(_to_zh_name("佐々木", "简体中文"), "佐佐木")
        self.assertEqual(_to_zh_name("黒田", "简体中文"), "黑田")
        self.assertEqual(_to_zh_name("佐々木", "繁體中文"), "佐佐木")

        lines = [
            "黒田さん今散らかってて",
            "草",
            "前回持ってんの",
            "あの黒田さんすいません今日もいいですか",
        ]
        terms = extract_recurring_terms(lines)
        self.assertEqual([t.forms for t in terms], [("黒田",)])

        res = build_auto_glossary(lines, target_language="简体中文", allow_local_only=True)
        self.assertEqual(res.status, "local_only")
        self.assertEqual(res.entries, [("黒田", "黑田", "人名")])
        self.assertIn("黒田 -> 黑田", res.prompt_block)
        self.assertTrue(res.fingerprint)

        sasaki_lines = ["佐々木様、本日は誠に遺憾ながら", "佐々木様の言葉遣い"]
        sasaki_terms = extract_recurring_terms(sasaki_lines)
        self.assertEqual([t.forms for t in sasaki_terms], [("佐々木",)])
        sasaki_res = build_auto_glossary(sasaki_lines, target_language="简体中文", allow_local_only=True)
        self.assertEqual(sasaki_res.status, "local_only")
        self.assertEqual(sasaki_res.entries, [("佐々木", "佐佐木", "人名")])

    def test_same_char_kanji_proper_name_retained_and_ungrounded_filtered(self):
        lines = [
            "天神さんこちらをご覧ください",
            "天神さん新しい説明があります",
            "佐々木様、本日は誠に遺憾ながら",
            "佐々木様の言葉遣い",
            "エッセイを見せて",
            "エッセイが好き",
            "エッセイを読む",
        ]
        fake_client = Mock()
        fake_client.chat.completions.create.return_value = _llm_resp(
            {
                "terms": [
                    {"source": "天神", "target": "天神", "note": "人名"},
                    {"source": "佐々木", "target": "佐々木", "note": "人名"},
                    {"source": "幻覚語", "target": "幻觉词", "note": "编造"},
                    {"source": "天神 / 天神羽衣", "target": "天神羽衣", "note": "混入未出现词"},
                    {"source": "エッセイ", "target": "エッセイ", "note": "未译假名"},
                    {"source": "", "target": "空"},
                ]
            }
        )
        res = build_auto_glossary(
            lines,
            target_language="简体中文",
            client=fake_client,
            use_cache=False,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(
            res.entries,
            [("天神", "天神", "人名"), ("佐々木", "佐佐木", "人名")],
        )
        self.assertEqual(res.filtered_reasons.get("ungrounded"), 2)
        self.assertEqual(res.filtered_reasons.get("unchanged"), 1)
        self.assertEqual(res.filtered_reasons.get("empty"), 1)

    def test_surname_variants_recall_only_and_never_merges_distinct_people_or_nouns(self):
        lines = [
            "天神さんこちらへ",
            "天神さんお願いします",
            "天神結衣の簡易洗脳を完了いたしました",
            "私は天神優衣",
            "被験者天神雄",
            "天神病院に着いた",
            "佐藤さんおはようございます",
            "佐藤さんちょっと待って",
            "佐藤太郎が来た",
            "佐藤花子も一緒です",
        ]
        terms = {t.forms[0]: t for t in extract_recurring_terms(lines)}
        self.assertIn("天神", terms)
        tenjin_variants = {rv["form"]: rv for rv in terms["天神"].related_variants}
        self.assertEqual(set(tenjin_variants), {"天神結衣", "天神優衣", "天神雄"})
        self.assertNotIn("天神病院", tenjin_variants)
        self.assertEqual(tenjin_variants["天神結衣"].get("same_reading_peers"), ["天神優衣"])
        self.assertEqual(tenjin_variants["天神優衣"].get("same_reading_peers"), ["天神結衣"])
        self.assertTrue(tenjin_variants["天神雄"].get("single_char_suffix"))

        self.assertIn("佐藤", terms)
        sato_variants = {rv["form"]: rv for rv in terms["佐藤"].related_variants}
        self.assertEqual(set(sato_variants), {"佐藤太郎", "佐藤花子"})
        self.assertNotIn("same_reading_peers", sato_variants["佐藤太郎"])
        self.assertNotIn("same_reading_peers", sato_variants["佐藤花子"])

    def test_katakana_near_variants_and_kanji_domain_stem_across_compounds(self):
        lines = [
            "コンシェルジュとしての誇りを削除しろ",
            "一流のコンシェルジュよ",
            "いい表情だな天才コンシルジュ様",
            "お前を洗脳した",
            "洗脳を開始します",
            "天神結衣の簡易洗脳を完了いたしました",
            "洗脳開始だ",
            "洗脳進捗率5%",
        ]
        terms = extract_recurring_terms(lines)
        by_cat = {(t.category, t.forms[0]): t for t in terms}
        self.assertIn(("katakana_term", "コンシェルジュ"), by_cat)
        self.assertEqual(by_cat[("katakana_term", "コンシェルジュ")].count, 3)
        self.assertIn("コンシルジュ", by_cat[("katakana_term", "コンシェルジュ")].forms)
        self.assertIn(("domain_noun", "洗脳"), by_cat)
        self.assertEqual(by_cat[("domain_noun", "洗脳")].count, 5)

    def test_pipeline_glossary_lifecycle_clears_stale_and_forwards_source_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            srt = tmp_dir / "clip.srt"
            out = tmp_dir / "clip.out.srt"
            ASRData(
                [
                    ASRDataSeg("黒田さん今散らかってて", 1000, 2500),
                    ASRDataSeg("あの黒田さん今日もいいですか", 3000, 4500),
                ]
            ).save(str(srt))

            track = build_from_faster_whisper(
                metadata_segments=[
                    {"start": 1.0, "end": 2.5, "text": "黒田さん今散らかってて", "words": _words([("黒田さん今散らかってて", 1.0, 2.5, 0.9)])},
                    {"start": 3.0, "end": 4.5, "text": "あの黒田さん今日もいいですか", "words": _words([("あの黒田さん今日もいいですか", 3.0, 4.5, 0.9)])},
                ],
                kept_segments=ASRData.from_subtitle_file(str(srt)).segments,
                language="ja",
            )
            captured_kwargs = []

            class _FakeTranslator:
                skipped_rows = ()

                def translate_subtitle(self, data):
                    for seg in data.segments:
                        seg.translated_text = "译文:" + seg.text
                    return data

                def stop(self):
                    pass

            def _make_translator(**kw):
                captured_kwargs.append(kw)
                return _FakeTranslator()

            def _run(target_lang: str, custom_prompt: str = ""):
                cfg = SubtitleConfig(
                    need_translate=True,
                    need_optimize=False,
                    need_split=False,
                    translator_service=TranslatorServiceEnum.OPENAI,
                    target_language=target_lang,
                    custom_prompt_text=custom_prompt,
                    base_url="https://api.example/v1",
                    api_key="sk-test",
                    llm_model="test-model",
                    use_cache=False,
                )
                task = SubtitleTask(subtitle_path=str(srt), output_path=str(out), subtitle_config=cfg)
                runner = SubtitlePipelineRunner(
                    deps=PipelineDeps(
                        translator_factory=SimpleNamespace(create_translator=_make_translator),
                        hallucination_enabled=False,
                    )
                )
                with patch(
                    "app.core.subtitle_processor.pipeline_runner.load_project_evidence",
                    return_value=(track, tmp_dir / "ev.json"),
                ):
                    runner.run(task)
                return ProjectTranslationState.load(str(srt), None)[0]

            # 1. Short clip local_only populates prompt & fingerprint and forwards source_language="ja"
            st1 = _run("简体中文")
            self.assertEqual(captured_kwargs[-1]["source_language"], "ja")
            self.assertIn("黒田 -> 黑田", st1.auto_glossary_prompt)
            # Structured entries must be matched per batch even on a project's first run.
            self.assertNotIn("黒田 -> 黑田", captured_kwargs[-1]["custom_prompt"])
            self.assertIn(("黒田", "黑田"), [
                (entry.source, entry.target) for entry in captured_kwargs[-1]["glossary_entries"]
            ])
            fp1 = st1.auto_glossary_fingerprint
            self.assertTrue(fp1)

            # 2. Transient failure with SAME fingerprint reuses valid glossary
            with patch(
                "app.core.subtitle_processor.pipeline_runner.build_auto_glossary",
                return_value=AutoGlossaryResult(status="failed", fingerprint=fp1, candidate_count=1),
            ):
                st2 = _run("简体中文")
            self.assertIn("黒田 -> 黑田", st2.auto_glossary_prompt)

            # 3. Failure with DIFFERENT fingerprint clears stale glossary
            with patch(
                "app.core.subtitle_processor.pipeline_runner.build_auto_glossary",
                return_value=AutoGlossaryResult(status="failed", fingerprint="different-fp", candidate_count=1),
            ):
                st3 = _run("简体中文")
            self.assertEqual(st3.auto_glossary_prompt, "")

            # 4. Target language switch clears mismatched glossary
            _run("简体中文")
            with patch(
                "app.core.subtitle_processor.pipeline_runner.build_auto_glossary",
                return_value=AutoGlossaryResult(status="no_candidates", fingerprint="en-fp", candidate_count=0),
            ):
                st4 = _run("English")
            self.assertEqual(st4.auto_glossary_prompt, "")
            self.assertEqual(st4.auto_glossary_fingerprint, "en-fp")


class P0BShortCueGapVerifierTests(unittest.TestCase):
    def _eval(self, whisper: str, qwen: str, *, whisper_kana: str, qwen_kana: str, metrics: dict, batch_count: int = 1):
        res = {
            "text": qwen,
            "language": "ja",
            "whisper_kana": whisper_kana,
            "qwen_kana": qwen_kana,
            "whisper_terms": [],
            "qwen_terms": [],
        }
        score, cmp_reason = compare_readings(whisper, res)
        from collections import Counter
        from app.core.bk_asr.hallucination_phrases import normalize

        wc = Counter({normalize(whisper): batch_count}) if normalize(whisper) else Counter()
        qc = Counter({normalize(qwen): batch_count}) if normalize(qwen) else Counter()
        tier, reason, signals = _assess_hallucination_risk(
            whisper,
            qwen,
            res,
            compare_reason=cmp_reason,
            compare_score=score,
            qwen_batch_counts=qc,
            whisper_batch_counts=wc,
            audio_metrics=metrics,
            audio_track="both",
        )
        return score, cmp_reason, tier, reason, signals

    def test_short_2kana_tiers_and_reload_consistency(self):
        # Strong audio (>= -38 dB, voiced >= 0.50) -> TIER_AGREED + prefill
        score, cmp_reason, tier, reason, sig = self._eval(
            "くそ...",
            "くそ。",
            whisper_kana="くそ",
            qwen_kana="くそ",
            metrics={"raw_rms": 0.0135, "rms_db": -37.4, "peak_db": -21.3, "voiced_frame_ratio": 0.837},
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(cmp_reason, SHORT_READINGS_AGREE)
        self.assertEqual(tier, TIER_AGREED)
        self.assertEqual(reason, SHORT_READINGS_AGREE)
        self.assertTrue(sig.get("short_agreed"))
        self.assertEqual(sig.get("short_agreed_tier"), "prefill")
        self.assertEqual(infer_tier("くそ...", "くそ...", "くそ。", reason), TIER_AGREED)

        # Borderline audio (-40 to -38 dB, voiced >= 0.50) -> TIER_DISPUTED (priority audition, NO prefill)
        _, _, tier_b, reason_b, sig_b = self._eval(
            "くそ...",
            "くそ。",
            whisper_kana="くそ",
            qwen_kana="くそ",
            metrics={"raw_rms": 0.011, "rms_db": -39.0, "peak_db": -25.0, "voiced_frame_ratio": 0.65},
        )
        self.assertEqual(tier_b, TIER_DISPUTED)
        self.assertEqual(reason_b, SHORT_WEAK_AUDIO_REASON)
        self.assertEqual(sig_b.get("short_agreed_tier"), "audition_only")
        self.assertEqual(infer_tier("", "くそ...", "くそ。", reason_b), TIER_DISPUTED)

        # Weak audio (< -40 dB) -> TIER_LOW_CONFIDENCE
        _, _, tier_w, reason_w, _ = self._eval(
            "くそ...",
            "くそ。",
            whisper_kana="くそ",
            qwen_kana="くそ",
            metrics={"raw_rms": 0.008, "rms_db": -41.5, "peak_db": -28.0, "voiced_frame_ratio": 0.70},
        )
        self.assertEqual(tier_w, TIER_LOW_CONFIDENCE)
        self.assertEqual(reason_w, WEAK_AGREED_REASON)
        self.assertEqual(infer_tier("", "くそ...", "くそ。", reason_w), TIER_LOW_CONFIDENCE)

        # Low voiced ratio (< 0.50) -> TIER_LOW_CONFIDENCE
        _, _, tier_v, reason_v, _ = self._eval(
            "くそ...",
            "くそ。",
            whisper_kana="くそ",
            qwen_kana="くそ",
            metrics={"raw_rms": 0.02, "rms_db": -34.0, "peak_db": -20.0, "voiced_frame_ratio": 0.42},
        )
        self.assertEqual(tier_v, TIER_LOW_CONFIDENCE)
        self.assertEqual(reason_v, WEAK_AGREED_REASON)

        # Unmeasured audio -> NEVER upgrade
        _, _, tier_u, reason_u, sig_u = self._eval(
            "くそ...",
            "くそ。",
            whisper_kana="くそ",
            qwen_kana="くそ",
            metrics={},
        )
        self.assertEqual(tier_u, TIER_LOW_CONFIDENCE)
        self.assertEqual(sig_u.get("short_agreed_rejected"), "unmeasured")

        # Pure silence (raw_rms == 0) -> TIER_LOW_CONFIDENCE
        _, _, tier_z, reason_z, _ = self._eval(
            "くそ...",
            "くそ。",
            whisper_kana="くそ",
            qwen_kana="くそ",
            metrics={"raw_rms": 0.0, "rms_db": -99.0, "peak_db": -99.0, "voiced_frame_ratio": 0.0},
        )
        self.assertEqual(tier_z, TIER_LOW_CONFIDENCE)
        self.assertEqual(reason_z, HALLUCINATION_REASON)

    def test_short_2kana_blocks_backchannels_fillers_sound_effects_repeats_and_stripped_text(self):
        strong = {"raw_rms": 0.03, "rms_db": -30.0, "peak_db": -16.0, "voiced_frame_ratio": 0.85}
        for raw, kana in (
            ("はい", "はい"),
            ("うん", "うん"),
            ("ああ", "ああ"),
            ("えっ", "えっ"),
            ("はは", "はは"),
            ("ふふ", "ふふ"),
            ("ぴっ", "ぴっ"),
            ("くそABC", "くそ"),  # Must NOT rely on stripping unknown Latin chars!
            ("123", "いちにさん"),  # Counting blocked
            ("12", "いに"),  # Digits in raw text must NOT pass 2-kana short branch
        ):
            with self.subTest(raw=raw):
                _, cmp_reason, tier, _, _ = self._eval(raw, raw, whisper_kana=kana, qwen_kana=kana, metrics=strong)
                self.assertNotIn(cmp_reason, (READINGS_AGREE, SHORT_READINGS_AGREE))
                self.assertNotEqual(tier, TIER_AGREED)

        # Batch-repeated 2-kana cue (count >= 3) -> demoted to RISKY_AGREED_REASON
        _, _, tier_rep, reason_rep, _ = self._eval(
            "くそ", "くそ", whisper_kana="くそ", qwen_kana="くそ", metrics=strong, batch_count=3,
        )
        self.assertEqual(tier_rep, TIER_LOW_CONFIDENCE)
        self.assertEqual(reason_rep, RISKY_AGREED_REASON)


class P1APhoneticGuardL3AndAdoptTests(unittest.TestCase):
    def test_phonetic_risk_classification_positive_negative_pure_kanji_and_homophone(self):
        positives = [
            ("当ホテルの永久出勤とさせていただきます。", "当ホテルの永久出禁とさせていただきます"),
            ("お前を洗脳した素晴らしいいエッセイに連れて行け", "お前を洗脳した素晴らしいエステに連れて行け"),
            ("忠知心", "忠誠心"),
            ("前回持ってんの", "全巻持ってんの"),
            ("草", "臭っ"),
            ("全脳を", "洗脳を"),
        ]
        for src, corr in positives:
            with self.subTest(pos=f"{src}->{corr}"):
                risks = assess_content_risks(
                    [src], {0: make_translation_row(src, corr, "译文")}, "简体中文", source_language="ja",
                )
                self.assertEqual(risks, {})

        # High-risk cases MUST trigger high-severity phonetic_divergence & L3
        for src, corr in (
            ("京都デベル", "起動デバッグ"),
            ("あ、頭が筋", "あ、頭が真っ白に"),
            ("100円です", "200円です"),
            ("行く", "行かない"),
        ):
            with self.subTest(high=f"{src}->{corr}"):
                risks = assess_content_risks(
                    [src], {0: make_translation_row(src, corr, "译文")}, "简体中文", source_language="ja",
                )
                self.assertIn(0, risks)
                self.assertTrue(any(f.code == "phonetic_divergence" and f.severity == "high" for f in risks[0]))
                self.assertEqual(high_confidence_l3_candidates(risks), [0])

        # Pure Kanji short-word medium risk (both explicit source_language="ja" and batch auto-detect)
        r_explicit = assess_content_risks(
            ["全中"], {0: make_translation_row("全中", "中止", "中止")}, "简体中文", source_language="ja",
        )
        self.assertTrue(any(f.code == "phonetic_divergence" and f.severity == "medium" for f in r_explicit[0]))
        self.assertEqual(high_confidence_l3_candidates(r_explicit), [])

        r_batch_ja = assess_content_risks(
            ["処理をします", "全中"],
            {1: make_translation_row("全中", "中止", "中止")},
            "简体中文",
            source_language="",
        )
        self.assertTrue(any(f.code == "phonetic_divergence" and f.severity == "medium" for f in r_batch_ja[1]))

        # Uncorrected suspicious homophone against verified glossary (全脳を vs 洗脳)
        r_homo = assess_content_risks(
            ["全脳を"],
            {0: make_translation_row("全脳を", None, "让全脑")},
            "简体中文",
            source_language="ja",
            verified_glossary=[("洗脳", "洗脑")],
        )
        self.assertTrue(any(f.code == "suspected_homophone_source" for f in r_homo[0]))

    def test_kakasi_unavailable_degrades_safely_without_masquerading_literal_similarity(self):
        with patch("app.core.subtitle_processor.translation_alignment._get_kakasi", return_value=None):
            risks = assess_content_risks(
                ["全中"], {0: make_translation_row("全中", "中止", "中止")}, "简体中文", source_language="ja",
            )
        self.assertIn(0, risks)
        self.assertEqual(risks[0][0].message, UNVERIFIED_PHONETIC_MSG)

    def _make_translator(self):
        RateLimitRegistry.reset()
        with patch.object(OpenAITranslator, "_init_client"), patch(
            "app.core.subtitle_processor.translate.CacheManager"
        ):
            t = OpenAITranslator(
                thread_num=1,
                batch_num=4,
                target_language="简体中文",
                model="test-model",
                use_cache=True,
                base_url="https://api.example/v1",
                api_key="sk-test",
                source_language="ja",
                enable_l3_review=True,
            )
        t.client = Mock()
        t.cache_manager._use_segment_cache = True
        t.cache_manager.get_llm_result.return_value = None
        self.addCleanup(t.stop)
        return t

    def test_l3_source_locked_retranslation_success_syncs_basis_and_excludes_healthy_cache(self):
        t = self._make_translator()
        requests = []

        def fake_create(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            requests.append(payload)
            if "risks" in payload:
                # Verify L3 received lock_source + read-only neighbors
                tgt = payload["targets"][0]
                self.assertTrue(tgt["lock_source"])
                self.assertEqual(tgt["rejected_corrected_text"], "起動デバッグ")
                self.assertIn("自我防壁", tgt.get("context_before", []))
                self.assertIn("処理全中", tgt.get("context_after", []))
                return _llm_resp(
                    {"items": [{"id": tgt["id"], "corrected_text": None, "translation": "京都德贝尔"}]}
                )
            return _llm_resp(
                {
                    "items": [
                        {"id": "seg_0001", "corrected_text": None, "translation": "自我防壁"},
                        {"id": "seg_0002", "corrected_text": "起動デバッグ", "translation": "启动调试"},
                        {"id": "seg_0003", "corrected_text": None, "translation": "处理中"},
                    ]
                }
            )

        t.client.chat.completions.create.side_effect = fake_create
        src = ASRData(
            [
                ASRDataSeg("自我防壁", 1000, 2000),
                ASRDataSeg("京都デベル", 2000, 3500),
                ASRDataSeg("処理全中", 3500, 4500),
            ]
        )
        with patch("app.core.subtitle_processor.translate.persist_healthy_segment_cache") as persist_mock:
            out = t.translate_subtitle(src)

        self.assertEqual(len(requests), 2)  # 1 batch + 1 targeted L3
        seg = out.segments[1]
        self.assertEqual(seg.text, "京都デベル")
        self.assertEqual(seg.corrected_text, "")
        self.assertEqual(seg.translated_text, "京都德贝尔")
        self.assertEqual(seg.translation_basis, "source")
        self.assertEqual(seg.basis_text, "京都デベル")
        self.assertEqual(seg.basis_text_hash, compute_basis_text_hash("京都デベル"))
        self.assertEqual(seg.basis_status, BASIS_STATUS_ALIGNED)
        self.assertIn(SOURCE_LOCKED_REVIEW_PREFIX, seg.translation_note)
        # Source-locked row MUST be excluded from healthy segment cache
        excluded = persist_mock.call_args.kwargs["excluded_keys"]
        self.assertIn("2", excluded)
        self.assertNotIn("1", excluded)

    def test_l3_source_locked_refusal_preserves_original_basis_and_high_risk_note(self):
        t = self._make_translator()

        def fake_create(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            if "risks" in payload:
                tgt = payload["targets"][0]
                # L3 disobeys source-lock and still emits a different corrected_text
                return _llm_resp(
                    {"items": [{"id": tgt["id"], "corrected_text": "起動デバッグ", "translation": "启动调试"}]}
                )
            return _llm_resp(
                {
                    "items": [
                        {"id": "seg_0001", "corrected_text": "起動デバッグ", "translation": "启动调试"},
                    ]
                }
            )

        t.client.chat.completions.create.side_effect = fake_create
        src = ASRData([ASRDataSeg("京都デベル", 2000, 3500)])
        with patch("app.core.subtitle_processor.translate.persist_healthy_segment_cache") as persist_mock:
            out = t.translate_subtitle(src)

        seg = out.segments[0]
        self.assertEqual(seg.corrected_text, "起動デバッグ")
        self.assertEqual(seg.translation_basis, "proposed_correction")
        self.assertEqual(seg.basis_text, "起動デバッグ")
        self.assertEqual(seg.basis_status, BASIS_STATUS_PROPOSED_CORRECTION)
        self.assertIn("高风险改写", seg.translation_note)
        self.assertIn("1", persist_mock.call_args.kwargs["excluded_keys"])

    def test_bulk_adopt_skips_high_risk_and_protected_rows_while_single_adopt_allows_manual_confirm(self):
        self.assertIsNotNone(application)
        data = {
            "1": {
                "start_time": 1000, "end_time": 2000, "segment_id": "s1",
                "original_subtitle": "永久出勤", "corrected_text": "永久出禁",
                "translated_subtitle": "永久禁止进入", "translation_basis": "proposed_correction",
                "basis_text": "永久出禁", "basis_text_hash": compute_basis_text_hash("永久出禁"),
                "edit_origin": "llm", "review_status": "pending",
            },
            "2": {
                "start_time": 2000, "end_time": 3000, "segment_id": "s2",
                "original_subtitle": "京都デベル", "corrected_text": "起動デバッグ",
                "translated_subtitle": "启动调试", "translation_basis": "proposed_correction",
                "basis_text": "起動デバッグ", "basis_text_hash": compute_basis_text_hash("起動デバッグ"),
                "translation_note": HIGH_RISK_PHONETIC_MSG,
                "edit_origin": "llm", "review_status": "pending",
            },
            "3": {
                "start_time": 3000, "end_time": 4000, "segment_id": "s3",
                "original_subtitle": "凍結行", "corrected_text": "凍結校正",
                "translated_subtitle": "冻结行", "edit_origin": "llm", "review_status": "frozen",
            },
            "4": {
                "start_time": 4000, "end_time": 5000, "segment_id": "s4",
                "original_subtitle": "無視行", "corrected_text": "無視校正",
                "translated_subtitle": "", "edit_origin": "llm", "review_status": "ignored",
            },
            "5": {
                "start_time": 5000, "end_time": 6000, "segment_id": "s5",
                "original_subtitle": "手改行", "corrected_text": "手改校正",
                "translated_subtitle": "手改行", "edit_origin": "user_edited", "review_status": "pending",
            },
            "6": {
                "start_time": 6000, "end_time": 7000, "segment_id": "s6",
                "original_subtitle": "拒否行", "corrected_text": "拒否校正",
                "translated_subtitle": "拒绝行", "edit_origin": "llm", "review_status": "pending",
                "correction_decision": "rejected",
            },
        }
        model = SubtitleTableModel(data)
        ws = SubtitleWorkspace(model)
        svc = ReviewService(ws, SubtitleEditService(ws))

        self.assertEqual(svc.count_bulk_adopt_skipped(range(6)), 5)
        adopted = svc.adopt_corrected_rows(range(6), skip_high_risk=True)
        self.assertEqual(adopted, 1)
        self.assertEqual(model._data["1"]["original_subtitle"], "永久出禁")
        self.assertEqual(model._data["2"]["original_subtitle"], "京都デベル")
        self.assertEqual(model._data["3"]["original_subtitle"], "凍結行")
        self.assertEqual(model._data["4"]["original_subtitle"], "無視行")
        self.assertEqual(model._data["5"]["original_subtitle"], "手改行")
        self.assertEqual(model._data["6"]["original_subtitle"], "拒否行")

        # Single-row manual adopt MUST allow user to explicitly confirm high-risk row 2,
        # while still protecting frozen (row 3) and ignored (row 4).
        self.assertEqual(svc.adopt_corrected_rows([1], skip_high_risk=False), 1)
        self.assertEqual(model._data["2"]["original_subtitle"], "起動デバッグ")
        self.assertEqual(svc.adopt_corrected_rows([2, 3], skip_high_risk=False), 0)

    def test_retranslate_update_data_detects_pure_kanji_divergence_and_state_roundtrips_fingerprint(self):
        self.assertIsNotNone(application)
        data = {
            "1": {
                "start_time": 1000, "end_time": 2000, "segment_id": "s1",
                "original_subtitle": "処理を開始します", "translated_subtitle": "开始处理",
            },
            "2": {
                "start_time": 2000, "end_time": 3000, "segment_id": "s2",
                "original_subtitle": "全中", "translated_subtitle": "",
                "translation_note": "翻译失败已跳过：503",
            },
        }
        model = SubtitleTableModel(data)
        resumed = make_translation_row("全中", "中止", "中止")
        model.update_data(
            {"2": "中止"},
            resumed_rows={"2": resumed},
            target_language="简体中文",
        )
        # Even without explicit source_language, Japanese sibling row triggers pure-Kanji reading check
        self.assertIn("偏移风险", model._data["2"].get("translation_note", ""))
        self.assertEqual(model._data["2"].get("corrected_text"), "中止")
        self.assertEqual(model._data["2"].get("translation_basis"), "proposed_correction")

        # ProjectTranslationState round-trip preserves auto_glossary_fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "sample.srt"
            ASRData([ASRDataSeg("テスト", 0, 1000)]).save(str(srt))
            st, st_path = ProjectTranslationState.load(str(srt), None)
            st.target_language = "简体中文"
            st.auto_glossary_prompt = "黒田 -> 黑田"
            st.auto_glossary_fingerprint = "fp-abc123"
            st.save(st_path)
            reloaded, _ = ProjectTranslationState.load(str(srt), None)
            self.assertEqual(reloaded.auto_glossary_prompt, "黒田 -> 黑田")
            self.assertEqual(reloaded.auto_glossary_fingerprint, "fp-abc123")


class P1BJapaneseFragmentRefinerTests(unittest.TestCase):
    def test_merges_start_target_fragments_and_preserves_exact_word_lineage(self):
        self.assertEqual(REFINER_VERSION, "ja-refiner-v7")
        refiner = JapaneseSegmentRefiner(max_chars=30)
        cues = [
            ASRDataSeg("京都デベル", 482680, 484720),
            ASRDataSeg("京", 484720, 485420),
            ASRDataSeg("処理", 487680, 488360),
            ASRDataSeg("全中", 488360, 489140),
            ASRDataSeg("脳内麻薬", 528940, 529980),
            ASRDataSeg("調整し", 529980, 532560),
            ASRDataSeg("全脳を", 540000, 540800),
            ASRDataSeg("進行させます", 540850, 541900),
        ]
        meta = [
            {"start": 482.68, "end": 484.72, "text": "京都デベル", "words": _words([("京都", 482.68, 483.5, 0.8), ("デベル", 483.5, 484.18, 0.85)])},
            {"start": 484.72, "end": 485.42, "text": "京", "words": _words([("京", 484.90, 485.42, 0.25)])},
            {"start": 487.68, "end": 488.36, "text": "処理", "words": _words([("処理", 487.68, 488.36, 0.99)])},
            {"start": 488.36, "end": 489.14, "text": "全中", "words": _words([("全中", 488.36, 489.14, 0.65)])},
            {"start": 528.94, "end": 529.98, "text": "脳内麻薬", "words": _words([("脳内麻薬", 528.94, 529.98, 0.95)])},
            {"start": 529.98, "end": 532.56, "text": "調整し", "words": _words([("調整し", 529.98, 532.56, 0.80)])},
            {"start": 540.00, "end": 540.80, "text": "全脳を", "words": _words([("全脳", 540.00, 540.55, 0.90), ("を", 540.55, 540.80, 0.99)])},
            {"start": 540.85, "end": 541.90, "text": "進行させます", "words": _words([("進行させます", 540.85, 541.90, 0.95)])},
        ]
        refined, events = refiner.refine(cues, meta)
        self.assertEqual(
            [c.text for c in refined],
            ["京都デベル京", "処理全中", "脳内麻薬調整し", "全脳を進行させます"],
        )
        self.assertEqual("".join(c.text for c in refined), "".join(c.text for c in cues))
        self.assertEqual(len(events), 4)
        self.assertTrue(all(ev["action"] == "merge_fragment" for ev in events))

        t_before = build_from_faster_whisper(
            metadata_segments=meta, kept_segments=cues, asr_run_id="run-fixed", language="ja",
        )
        t_after = build_from_faster_whisper(
            metadata_segments=meta, kept_segments=refined, refinement_events=events,
            refiner_version=REFINER_VERSION, asr_run_id="run-fixed", language="ja",
        )
        self.assertEqual(t_after.raw_evidence.raw_evidence_digest, t_before.raw_evidence.raw_evidence_digest)
        self.assertTrue(all(c.alignment_status == "exact_word_mapped" for c in t_after.subtitle_projection.cues))
        wids_after = [wid for c in t_after.subtitle_projection.cues for wid in c.source_word_ids]
        wids_before = [wid for c in t_before.subtitle_projection.cues for wid in c.source_word_ids]
        self.assertEqual(wids_after, wids_before)

    def test_preserves_repeated_warnings_pauses_imperatives_and_caps_chains(self):
        refiner = JapaneseSegmentRefiner(max_chars=30)
        # 1. Identical repeated warning MUST NOT merge
        c_rep = [ASRDataSeg("抵抗を確認", 1000, 2100), ASRDataSeg("抵抗を確認", 2100, 3200)]
        m_rep = [{"words": _words([("抵抗を確認", 1.0, 2.1, 0.9), ("抵抗を確認", 2.1, 3.2, 0.9)])}]
        out_rep, _ = refiner.refine(c_rep, m_rep)
        self.assertEqual([c.text for c in out_rep], ["抵抗を確認", "抵抗を確認"])

        # 2. Long pause (>150ms) MUST NOT merge
        c_gap = [ASRDataSeg("全脳を", 1000, 2000), ASRDataSeg("進行させます", 3060, 4200)]
        m_gap = [{"words": _words([("全脳を", 1.0, 2.0, 0.9), ("進行させます", 3.06, 4.2, 0.9)])}]
        out_gap, _ = refiner.refine(c_gap, m_gap)
        self.assertEqual([c.text for c in out_gap], ["全脳を", "進行させます"])

        # 3. Standalone utterance & imperative MUST NOT merge
        c_imp = [
            ASRDataSeg("いや", 1000, 1500),
            ASRDataSeg("私は天神優衣", 1500, 3000),
            ASRDataSeg("舌出して", 5000, 5980),
            ASRDataSeg("行け", 5980, 7200),
        ]
        m_imp = [
            {"words": _words([("いや", 1.0, 1.5, 0.8), ("私は天神優衣", 1.5, 3.0, 0.9), ("舌出して", 5.0, 5.98, 0.9), ("行け", 5.98, 7.2, 0.9)])}
        ]
        out_imp, _ = refiner.refine(c_imp, m_imp)
        self.assertEqual([c.text for c in out_imp], ["いや", "私は天神優衣", "舌出して", "行け"])

        # 4. Consecutive fragment chain is capped (at most 3 cues per merged group)
        c_chain = [
            ASRDataSeg("処理", 1000, 1600),
            ASRDataSeg("全中", 1600, 2200),
            ASRDataSeg("継続", 2200, 2800),
            ASRDataSeg("完了", 2800, 3400),
        ]
        m_chain = [
            {"words": _words([("処理", 1.0, 1.6, 0.9), ("全中", 1.6, 2.2, 0.9), ("継続", 2.2, 2.8, 0.9), ("完了", 2.8, 3.4, 0.9)])}
        ]
        out_chain, _ = refiner.refine(c_chain, m_chain)
        self.assertEqual(len(out_chain), 2)
        self.assertEqual("".join(c.text for c in out_chain), "処理全中継続完了")


if __name__ == "__main__":
    unittest.main()
