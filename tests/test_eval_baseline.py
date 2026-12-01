import json
import tempfile
import unittest
from pathlib import Path

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from scripts.eval_baseline import evaluate_run, main, render_comparison_markdown, to_kana


def _write_srt(path: Path, rows):
    ASRData([ASRDataSeg(text, start, end) for start, end, text in rows]).to_srt(save_path=str(path))


def _make_mini_baseline(root: Path) -> Path:
    base = root / "baseline"
    base.mkdir(parents=True, exist_ok=True)
    zh_path = base / "ref.zh.srt"
    ja_path = base / "ref.ja.srt"
    _write_srt(zh_path, [
        (1000, 5000, "天神小姐请看这里"),
        (6000, 12000, "我想测试一下平板"),
        (20000, 32000, "天神羽衣洗脑开始"),
    ])
    _write_srt(ja_path, [
        (1000, 5000, "天神さん、こちらをご覧ください。"),
        (6000, 12000, "タブレットをテストしようと思ってて。"),
        (20000, 32000, "天神羽衣の洗脳を開始します。"),
    ])
    ref_doc = {
        "schema_version": "baseline-reference-v1",
        "baseline_id": "mini-baseline",
        "frozen": True,
        "clip_duration_seconds": 40.0,
        "cue_count": 3,
        "entity_glossary": {
            "tenjin": {"canonical_ja": "天神", "canonical_zh": "天神", "reading": "あまがみ", "kind": "person", "accepted_ja": ["天神"]},
            "tenjin_yui": {"canonical_ja": "天神羽衣", "canonical_zh": "天神羽衣", "reading": "あまがみゆい", "kind": "person", "accepted_ja": ["天神羽衣"]},
            "tablet": {"canonical_ja": "タブレット", "canonical_zh": "平板", "reading": "たぶれっと", "kind": "domain_term", "accepted_ja": ["タブレット"]},
            "sennou": {"canonical_ja": "洗脳", "canonical_zh": "洗脑", "reading": "せんのう", "kind": "domain_term", "accepted_ja": ["洗脳"]},
        },
        "cues": [
            {"ref_id": "ref_001", "index": 1, "start_ms": 1000, "end_ms": 5000, "ja": "天神さん、こちらをご覧ください。", "zh": "天神小姐请看这里", "style": "normal", "entities": ["tenjin"]},
            {"ref_id": "ref_002", "index": 2, "start_ms": 6000, "end_ms": 12000, "ja": "タブレットをテストしようと思ってて。", "zh": "我想测试一下平板", "style": "normal", "entities": ["tablet"]},
            {"ref_id": "ref_003", "index": 3, "start_ms": 20000, "end_ms": 32000, "ja": "天神羽衣の洗脳を開始します。", "zh": "天神羽衣洗脑开始", "style": "robotic_reverb", "entities": ["tenjin_yui", "sennou"]},
        ],
    }
    ref_json = base / "reference.json"
    ref_json.write_text(json.dumps(ref_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    import hashlib
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "baseline_id": "mini-baseline",
        "frozen": True,
        "audio": {},
        "subtitles": {
            "spoken_baseline_srt": zh_path.name,
            "spoken_baseline_srt_sha256": sha(zh_path),
            "reference_ja_srt": ja_path.name,
            "reference_ja_srt_sha256": sha(ja_path),
            "reference_json": ref_json.name,
            "reference_json_sha256": sha(ref_json),
        },
    }
    (base / "baseline.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return base


class EvalBaselineTests(unittest.TestCase):
    def test_default_cli_rejects_duplicate_ids_out_of_order_and_malformed_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = _make_mini_baseline(root)
            valid = base / "ref.ja.srt"
            blocks = valid.read_text(encoding="utf-8").strip().split("\n\n")
            zh = root / "edited.srt"
            for invalid in (
                [blocks[0], "1" + blocks[1][1:], blocks[2]],
                ["1" + blocks[1][1:], "2" + blocks[0][1:], blocks[2]],
                [*blocks, "4\nbroken timestamp\ntext"],
                blocks[:1],
            ):
                zh.write_text("\n\n".join(invalid), encoding="utf-8")
                self.assertEqual(main(["evaluate", "--baseline", str(base), "--ja-srt", str(valid),
                                       "--zh-srt", str(zh)]), 2)

    def test_editor_acceptance_and_legacy_gap_rows_check_actual_additions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = _make_mini_baseline(root)
            raw, final, gap = (root / name for name in ("raw.srt", "final.srt", "gap.json"))
            raw_rows = [(1000, 3000, "一")]
            _write_srt(raw, raw_rows)
            _write_srt(final, raw_rows + [(4100, 4900, "手動")])
            accepted = dict(gap_id="g", linked_segment_id="s", start_ms=4000, end_ms=5000,
                            suggested_text="", resolution="accepted")
            pending = dict(gap_id="p", resolution="pending", suggested_text="未採用")
            link = dict(source_gap_id="g", segment_id="s", start_ms=4100, end_ms=4900, text="手動")
            def check(doc):
                gap.write_text(json.dumps(doc), encoding="utf-8")
                return evaluate_run(base, final, raw_ja_srt=raw, gap_json=gap)["consistency"]["passed"]
            self.assertTrue(check(dict(records=[pending, accepted], linked_segments=[link])))
            self.assertFalse(check(dict(records=[accepted], linked_segments=[{**link, "source_gap_id": "wrong"}])))
            self.assertTrue(check(dict(rows=[dict(start=4100, end=4900, suggested="手動")])))
            self.assertFalse(check(dict(rows=[dict(start=4000, end=5000, suggested="手動")])))

    def test_consistency_catches_line_count_and_gap_delta_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = _make_mini_baseline(root)
            raw_ja = root / "raw.ja.srt"
            ja = root / "cand.ja.srt"
            zh = root / "bad.zh.srt"
            gap = root / "gap.json"
            _write_srt(raw_ja, [(1000, 5000, "天神さん、こちらをご覧ください。")])
            _write_srt(ja, [(1000, 5000, "天神さん、こちらをご覧ください。"), (6000, 12000, "タブレットをテストしようと思ってて。")])
            _write_srt(zh, [(1000, 5000, "天神小姐请看这里")])
            gap.write_text(json.dumps({"rows": [{"suggested": ""}]}), encoding="utf-8")

            rc = main([
                "evaluate", "--baseline", str(base), "--ja-srt", str(ja),
                "--raw-ja-srt", str(raw_ja), "--gap-json", str(gap),
                "--zh-srt", str(zh), "--strict-consistency",
            ])
            self.assertEqual(rc, 2)

            report = evaluate_run(base, ja, raw_ja_srt=raw_ja, gap_json=gap, zh_srt=zh)
            self.assertFalse(report["consistency"]["passed"])
            joined = " ".join(report["consistency"]["errors"])
            self.assertIn("行数不一致", joined)
            self.assertIn("复听预填数与候选字幕增量不一致", joined)

    def test_consistency_catches_timestamp_drift_echo_and_baseline_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = _make_mini_baseline(root)
            ja = root / "ja.srt"
            zh = root / "zh.srt"
            _write_srt(ja, [(1000, 5000, "天神さん、こちらをご覧ください。")])
            _write_srt(zh, [(1200, 5000, "已了解语境。")])
            # Tamper frozen reference SRT
            (base / "ref.ja.srt").write_text("1\n00:00:01,000 --> 00:00:05,000\n改写\n", encoding="utf-8")

            report = evaluate_run(base, ja, zh_srt=zh)
            self.assertFalse(report["consistency"]["passed"])
            joined = " ".join(report["consistency"]["errors"])
            self.assertIn("哈希不一致", joined)
            self.assertIn("时间戳错位", joined)
            self.assertIn("提示回显", joined)

    def test_metrics_detect_fragments_overlong_hallucinations_loops_and_entities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = _make_mini_baseline(root)
            ja = root / "hyp.ja.srt"
            _write_srt(ja, [
                (1000, 5000, "アマガミさん、こちらをご覧ください。"),
                (6000, 11000, "タブレットをテスト"),
                (11000, 11800, "しようと思ってて。"),
                (11800, 12050, "ね。"),
                (14000, 16000, "ご視聴ありがとうございました。"),
                (20000, 31500, "ビ" * 20),
            ])
            report = evaluate_run(base, ja, run_id="synthetic-run")
            self.assertTrue(report["consistency"]["passed"])
            self.assertEqual(report["hallucinations"]["outside_reference_count"], 1)
            self.assertEqual(report["hallucinations"]["known_phrase_count"], 1)
            self.assertEqual(report["hallucinations"]["single_kana_loop_count"], 1)
            self.assertEqual(report["segmentation"]["short_under_350ms"], 1)
            self.assertGreaterEqual(report["segmentation"]["orphaned_fragments"], 1)
            self.assertEqual(report["segmentation"]["overlong_ge_10s"], 1)
            # Loop cue must NOT count as semantically covered even though time coverage >= 50%
            ref3 = report["per_ref"][2]
            self.assertTrue(ref3["half_covered"])
            self.assertFalse(ref3["semantically_covered"])
            # Tablet exact hit; アマガミ should count as phonetic hit if pykakasi is installed
            self.assertEqual(report["entities"]["exact_hits"], 1)
            if to_kana("アマガミ") is not None:
                self.assertEqual(report["entities"]["phonetic_hits"], 2)
                self.assertEqual(to_kana("天神羽衣", {"a": {"canonical_ja": "天神羽衣", "reading": "あまがみゆい"}}), "あまがみゆい")

            md = render_comparison_markdown([report], title="Test")
            self.assertIn("synthetic-run", md)
            self.assertIn("ご視聴ありがとうございました。", md)

    def test_frozen_start606_baseline_run_is_consistent(self):
        repo = Path(__file__).resolve().parents[1]
        base = repo / "benchmarks" / "baseline-START-606-C"
        run_dir = repo / "benchmarks" / "runs" / "baseline-START-606-C" / "run-02-turbo-stereo-mdx"
        if not (base / "baseline.json").is_file() or not run_dir.is_dir():
            self.skipTest("Frozen START-606-C baseline run not present")
        report = evaluate_run(
            base,
            run_dir / "03_gap_review" / "asr_after_gap.ja.srt",
            raw_ja_srt=run_dir / "01_asr" / "asr_raw.ja.srt",
            gap_json=run_dir / "03_gap_review" / "gap_review.json",
            zh_srt=run_dir / "04_translated" / "translated.zh.srt",
            run_id="run-02-turbo-stereo-mdx",
            verify_audio_hash=False,
        )
        self.assertTrue(report["consistency"]["passed"], report["consistency"]["errors"])
        self.assertEqual(report["coverage"]["half_covered"], 53)
        self.assertEqual(report["segmentation"]["total_cues"], 64)
        self.assertEqual(report["hallucinations"]["single_kana_loop_count"], 0)


if __name__ == "__main__":
    unittest.main()
