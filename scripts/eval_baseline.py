"""Frozen-baseline multi-metric evaluator and cross-artifact consistency validator.

Evaluates ASR Japanese outputs (and optional Chinese translations / gap-review logs)
against a frozen baseline directory containing `baseline.json` and a unified
reference manifest (`reference-*.json`). Never modifies baseline files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.bk_asr.asr_data import ASRDataSeg, read_srt_cues
from app.core.bk_asr.asr_diagnostics import analyze_evidence_diagnostics
from app.core.bk_asr.asr_evidence import ASREvidenceTrack
from app.core.bk_asr.hallucination_phrases import load_phrase_catalog
from scripts.asr_benchmark import character_error_rate, normalize as norm_text

_KATA_TO_HIRA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_SINGLE_KANA_LOOP = re.compile(r"([ぁ-ゖァ-ヺ])\1{9,}")
_SENTENCE_END = re.compile(r"[。！？?!…\.]$")
_INTERNAL_PUNCT = re.compile(r"[、。，．,.！？!?…]")
_JA_CONTINUATION_START = re.compile(
    r"^(?:し|て|で|ね|よ|の|に|を|が|は|も|と|か|けど|けれど|から|まで|ます|です|だ|な|って)"
)
_JA_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_ECHO_PATTERNS = ("已了解语境", "只供理解语境", "Translated Subtitle", "||ERROR")

_KAKASI_CONVERTER = None
_KAKASI_CHECKED = False


def _get_kakasi():
    global _KAKASI_CONVERTER, _KAKASI_CHECKED
    if _KAKASI_CHECKED:
        return _KAKASI_CONVERTER
    _KAKASI_CHECKED = True
    runtime_deps = ROOT / "AppData" / "gap-review-runtime"
    if runtime_deps.is_dir() and str(runtime_deps) not in sys.path:
        sys.path.insert(0, str(runtime_deps))
    try:
        from pykakasi import kakasi

        _KAKASI_CONVERTER = kakasi()
    except Exception:
        _KAKASI_CONVERTER = None
    return _KAKASI_CONVERTER


def to_kana(text: str, glossary: dict[str, Any] | None = None) -> str | None:
    """Convert Japanese text to normalized hiragana reading if pykakasi is available.

    When `glossary` is given, canonical proper nouns are replaced with their true
    spoken reading before conversion so irregular name readings (e.g. 天神羽衣 ->
    あまがみゆい instead of てんじんはごろも) are scored accurately.
    """
    conv = _get_kakasi()
    if conv is None:
        return None
    normalized = unicodedata.normalize("NFKC", text)
    if glossary:
        pairs = sorted(
            ((meta["canonical_ja"], meta["reading"]) for meta in glossary.values() if meta.get("canonical_ja") and meta.get("reading")),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        for surface, reading in pairs:
            if surface in normalized:
                normalized = normalized.replace(surface, reading)
    hira = "".join(part["hira"] for part in conv.convert(normalized))
    hira = hira.translate(_KATA_TO_HIRA)
    return re.sub(r"[^ぁ-ゖー0-9a-z]", "", hira.lower())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _pinned_file(directory, entry):
    path = directory / entry["file"]
    if _sha256(path) != entry["sha256"]:
        raise ValueError(f"冻结产物哈希不一致: {path}")
    return path


def _union_coverage(start: int, end: int, segs: list[ASRDataSeg]) -> float:
    if end <= start:
        return 0.0
    spans = []
    for seg in segs:
        a = max(start, seg.start_time)
        b = min(end, seg.end_time)
        if b > a:
            spans.append((a, b))
    if not spans:
        return 0.0
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged) / (end - start)


def _lcs_length(a: str, b: str) -> int:
    if not a or not b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    prev = [0] * (len(a) + 1)
    for ch in b:
        cur = [0]
        for i, other in enumerate(a, 1):
            cur.append(prev[i - 1] + 1 if ch == other else max(prev[i], cur[-1]))
        prev = cur
    return prev[-1]


def _overlapping_segments(start: int, end: int, segs: list[ASRDataSeg], pad_ms: int = 0) -> list[tuple[int, ASRDataSeg]]:
    lo, hi = start - pad_ms, end + pad_ms
    return [(i, seg) for i, seg in enumerate(segs, 1) if min(hi, seg.end_time) > max(lo, seg.start_time)]


def _read_eval_srt(path: Path):
    try:
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            content = path.read_text(encoding="gbk")
        return read_srt_cues(content)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def _gap_delta_errors(raw, final, doc):
    def cue_key(cue):
        return cue.start_time, cue.end_time, cue.text

    before = Counter(map(cue_key, raw))
    after = Counter(map(cue_key, final))
    errors = []
    if before - after:
        errors.append("复听结果丢失或改动了已有日文字幕")
    if "records" not in doc and "rows" not in doc:
        return errors + ["复听日志缺少 records 或 rows"]
    rows = doc.get("records", doc.get("rows"))
    links = {}
    for link in doc.get("linked_segments", []):
        segment_id = link.get("segment_id")
        if not segment_id or segment_id in links:
            errors.append(f"复听字幕 segment_id 缺失或重复: {segment_id}")
        links[segment_id] = link
    expected = Counter()
    seen_ids = set()
    seen_segments = set()
    for row in rows:
        if "resolution" in row or "records" in doc or "gap_id" in row:
            gap_id = row.get("gap_id")
            if not gap_id or gap_id in seen_ids:
                errors.append(f"复听 gap_id 缺失或重复: {gap_id}")
            seen_ids.add(gap_id)
            if row.get("resolution") != "accepted":
                continue
            segment_id = row.get("linked_segment_id")
            link = links.get(segment_id)
            ancestor_ids = {gap_id, *row.get("merged_from_gap_ids", [])}
            link_mismatch = "linked_segments" in doc and (not link or link.get("source_gap_id") not in ancestor_ids)
            if not segment_id or segment_id in seen_segments or link_mismatch:
                errors.append(f"复听记录 {gap_id} 的已接受字幕关联无效")
                continue
            seen_segments.add(segment_id)
            source = link or row
            key = (source["start_ms"], source["end_ms"],
                   source.get("text", row.get("accepted_text") or row.get("suggested_text", "")))
            if before[key]:
                continue  # A previously accepted cue was already present before this review.
        else:
            if not row.get("suggested", "").strip():
                continue
            key = (row.get("start", row.get("start_ms")), row.get("end", row.get("end_ms")), row["suggested"])
        expected[key] += 1
    if after - before != expected:
        errors.append("复听预填数与候选字幕增量不一致，或已加入字幕的时间/文本错位")
    if any(link.get("source_gap_id") and sid not in seen_segments for sid, link in links.items()):
        errors.append("已关联字幕缺少对应的已接受复听记录")
    return errors


def check_consistency(
    baseline_dir: Path,
    manifest: dict[str, Any],
    ja_segs: list[ASRDataSeg],
    *,
    zh_segs: list[ASRDataSeg] | None = None,
    raw_ja_segs: list[ASRDataSeg] | None = None,
    gap_doc: dict[str, Any] | None = None,
    verify_audio_hash: bool = True,
) -> dict[str, Any]:
    """Validate baseline integrity and cross-stage alignment."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Verify frozen baseline file hashes
    subs = manifest.get("subtitles", {})
    hash_targets = [
        (subs.get("spoken_baseline_srt"), subs.get("spoken_baseline_srt_sha256")),
        (subs.get("reference_ja_srt"), subs.get("reference_ja_srt_sha256")),
        (subs.get("reference_json"), subs.get("reference_json_sha256")),
    ]
    if verify_audio_hash:
        for entry in manifest.get("audio", {}).values():
            if isinstance(entry, dict) and entry.get("file") and entry.get("sha256"):
                hash_targets.append((entry["file"], entry["sha256"]))
    checked_hashes = []
    for fname, expected in hash_targets:
        if not fname or not expected:
            continue
        fpath = baseline_dir / fname
        if not fpath.is_file():
            errors.append(f"基线文件缺失: {fname}")
            continue
        actual = _sha256(fpath)
        if actual != expected:
            errors.append(f"基线文件哈希不一致: {fname} (expected {expected[:12]}, got {actual[:12]})")
        else:
            checked_hashes.append(fname)

    # 2. Validate JA SRT structural integrity
    if not ja_segs:
        errors.append("日文待测字幕为空")
    invalid_ts = [i for i, s in enumerate(ja_segs, 1) if s.start_time < 0 or s.end_time <= s.start_time]
    out_of_order = [i for i in range(1, len(ja_segs)) if ja_segs[i].start_time < ja_segs[i - 1].start_time]
    if invalid_ts:
        errors.append(f"日文字幕存在非法时间戳行: {invalid_ts[:10]}")
    if out_of_order:
        errors.append(f"日文字幕时间戳倒序位置: {out_of_order[:10]}")

    # 3. Validate JA <-> ZH strict 1-to-1 alignment
    zh_checked = False
    if zh_segs is not None:
        zh_checked = True
        if len(zh_segs) != len(ja_segs):
            errors.append(f"日/中字幕行数不一致: JA={len(ja_segs)} vs ZH={len(zh_segs)}")
        else:
            ts_mismatches = [
                i
                for i, (j, z) in enumerate(zip(ja_segs, zh_segs), 1)
                if (j.start_time, j.end_time) != (z.start_time, z.end_time)
            ]
            if ts_mismatches:
                errors.append(f"日/中字幕时间戳错位行号: {ts_mismatches[:10]}")
        echo_rows = [
            i for i, z in enumerate(zh_segs, 1) if any(pat in z.text for pat in _ECHO_PATTERNS)
        ]
        if echo_rows:
            errors.append(f"中文字幕残留提示回显或错误标记行号: {echo_rows[:10]}")

    # 4. Validate gap-review delta consistency
    gap_checked = False
    if gap_doc is not None and raw_ja_segs is not None:
        gap_checked = True
        gap_errors = _gap_delta_errors(raw_ja_segs, ja_segs, gap_doc)
        errors.extend(gap_errors)
    elif gap_doc is not None:
        errors.append("校验 gap-json 需要 raw-ja-srt")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "checked_baseline_files": checked_hashes,
        "ja_zh_aligned": zh_checked and not any("日/中字幕" in e for e in errors),
        "gap_delta_aligned": gap_checked and not gap_errors,
    }


def evaluate_run(
    baseline_dir: Path,
    ja_srt: Path,
    *,
    zh_srt: Path | None = None,
    raw_ja_srt: Path | None = None,
    gap_json: Path | None = None,
    evidence_json: Path | None = None,
    audio_wav: Path | None = None,
    run_id: str = "",
    verify_audio_hash: bool = True,
) -> dict[str, Any]:
    manifest = json.loads((baseline_dir / "baseline.json").read_text(encoding="utf-8"))
    ref_json_name = manifest["subtitles"]["reference_json"]
    ref_doc = json.loads((baseline_dir / ref_json_name).read_text(encoding="utf-8"))
    ref_cues = ref_doc["cues"]
    glossary = ref_doc["entity_glossary"]

    ja_segs = _read_eval_srt(ja_srt)
    zh_segs = _read_eval_srt(zh_srt) if zh_srt else None
    raw_ja_segs = _read_eval_srt(raw_ja_srt) if raw_ja_srt else None
    gap_doc = json.loads(gap_json.read_text(encoding="utf-8")) if gap_json else None

    consistency = check_consistency(
        baseline_dir,
        manifest,
        ja_segs,
        zh_segs=zh_segs,
        raw_ja_segs=raw_ja_segs,
        gap_doc=gap_doc,
        verify_audio_hash=verify_audio_hash,
    )

    # Global written CER & kana-reading CER
    ref_ids = [cue["ref_id"] for cue in ref_cues]
    if (not all(ref_ids) or len(set(ref_ids)) != len(ref_ids) or
            ref_doc.get("cue_count", len(ref_ids)) != len(ref_ids)):
        consistency["errors"].append("参考稿 ref_id 缺失、重复或行数不一致")
    for field, lang in (("reference_ja_srt", "ja"), ("spoken_baseline_srt", "zh")):
        path = baseline_dir / manifest["subtitles"][field]
        if path.is_file():
            reference = _read_eval_srt(path)
            if len(reference) != len(ref_cues) or any(
                (i, seg.start_time, seg.end_time, seg.text) != (c["index"], c["start_ms"], c["end_ms"], c[lang])
                for i, (seg, c) in enumerate(zip(reference, ref_cues), 1)
            ):
                consistency["errors"].append(f"{path.name} 与参考清单行号、时间戳或正文错位")
    consistency["passed"] = not consistency["errors"]
    full_ref_ja = "".join(c["ja"] for c in ref_cues)
    full_hyp_ja = "".join(s.text for s in ja_segs)
    written_cer = round(character_error_rate(full_ref_ja, full_hyp_ja), 4) if full_hyp_ja else 1.0

    ref_kana_full = to_kana(full_ref_ja, glossary)
    hyp_kana_full = to_kana(full_hyp_ja, glossary)
    kana_cer = (
        round(character_error_rate(ref_kana_full, hyp_kana_full), 4)
        if ref_kana_full and hyp_kana_full
        else (1.0 if ref_kana_full and not hyp_kana_full else None)
    )

    # Per-reference coverage, acoustic-style breakdown, and semantic recall
    per_ref = []
    by_style: dict[str, dict[str, int]] = {}
    half_covered_ids = []
    no_overlap_ids = []
    semantically_covered_ids = []

    # Entity tracking
    entity_exact = 0
    entity_phonetic = 0
    entity_total = 0
    entity_by_kind: dict[str, dict[str, int]] = {}
    entity_misses = []

    for cue in ref_cues:
        rid = cue["ref_id"]
        st, en = cue["start_ms"], cue["end_ms"]
        style = cue.get("style", "normal")
        by_style.setdefault(style, {"total": 0, "half_covered": 0, "semantically_covered": 0, "no_overlap": 0})
        by_style[style]["total"] += 1

        cov = _union_coverage(st, en, ja_segs)
        ov_segs = _overlapping_segments(st, en, ja_segs)
        ov_text = "".join(s.text for _, s in ov_segs)
        has_loop = any(bool(_SINGLE_KANA_LOOP.search(norm_text(s.text))) for _, s in ov_segs)

        # Reference-side kana recall (falls back to normalized character recall if pykakasi absent)
        r_kana = to_kana(cue["ja"], glossary)
        h_kana = to_kana(ov_text, glossary) if ov_text else ""
        if r_kana is not None:
            recall = (_lcs_length(r_kana, h_kana or "") / len(r_kana)) if r_kana else 1.0
        else:
            r_norm = norm_text(cue["ja"])
            h_norm = norm_text(ov_text)
            recall = (_lcs_length(r_norm, h_norm) / len(r_norm)) if r_norm else 1.0

        is_half = cov >= 0.5
        is_none = cov == 0.0
        is_usable = is_half and recall >= 0.70 and not has_loop

        if is_half:
            half_covered_ids.append(rid)
            by_style[style]["half_covered"] += 1
        if is_none:
            no_overlap_ids.append(rid)
            by_style[style]["no_overlap"] += 1
        if is_usable:
            semantically_covered_ids.append(rid)
            by_style[style]["semantically_covered"] += 1

        # Entity occurrences (use slight +-500ms tolerance so tight boundary shifts don't hide an entity)
        ov_padded = _overlapping_segments(st, en, ja_segs, pad_ms=500)
        ov_padded_text = "".join(s.text for _, s in ov_padded)
        ov_padded_kana = to_kana(ov_padded_text, glossary) if ov_padded_text else ""
        for eid in cue.get("entities", []):
            meta = glossary[eid]
            kind = meta.get("kind", "other")
            entity_by_kind.setdefault(kind, {"total": 0, "exact": 0, "phonetic": 0})
            entity_by_kind[kind]["total"] += 1
            entity_total += 1
            exact_ok = any(tok in ov_padded_text for tok in meta["accepted_ja"])
            reading_norm = meta["reading"].translate(_KATA_TO_HIRA)
            phonetic_ok = exact_ok or (bool(ov_padded_kana) and reading_norm in ov_padded_kana)
            if exact_ok:
                entity_exact += 1
                entity_by_kind[kind]["exact"] += 1
            if phonetic_ok:
                entity_phonetic += 1
                entity_by_kind[kind]["phonetic"] += 1
            if not exact_ok:
                entity_misses.append({
                    "ref_id": rid,
                    "entity_id": eid,
                    "kind": kind,
                    "expected_ja": meta["canonical_ja"],
                    "expected_reading": meta["reading"],
                    "phonetic_hit": phonetic_ok,
                    "actual_ja": ov_padded_text[:80],
                })

        per_ref.append({
            "ref_id": rid,
            "index": cue["index"],
            "style": style,
            "time_coverage": round(cov, 4),
            "kana_recall": round(recall, 4),
            "half_covered": is_half,
            "semantically_covered": is_usable,
            "overlapping_cue_indices": [i for i, _ in ov_segs],
            "ja_ref": cue["ja"],
            "ja_hyp": ov_text,
        })

    # Hallucinations & extraneous cues
    catalog = load_phrase_catalog("ja")
    outside_cues = []
    known_phrase_cues = []
    single_kana_loops = []
    adjacent_repeats = []
    for i, seg in enumerate(ja_segs, 1):
        in_any_ref = any(min(c["end_ms"], seg.end_time) > max(c["start_ms"], seg.start_time) for c in ref_cues)
        if not in_any_ref:
            outside_cues.append({"cue_index": i, "start_ms": seg.start_time, "end_ms": seg.end_time, "text": seg.text})
        if catalog.matches(seg.text):
            known_phrase_cues.append({"cue_index": i, "start_ms": seg.start_time, "end_ms": seg.end_time, "text": seg.text, "outside_ref": not in_any_ref})
        if _SINGLE_KANA_LOOP.search(norm_text(seg.text)):
            single_kana_loops.append({"cue_index": i, "start_ms": seg.start_time, "end_ms": seg.end_time, "len": len(seg.text), "text": seg.text[:40]})
        if i > 1 and norm_text(seg.text) and norm_text(seg.text) == norm_text(ja_segs[i - 2].text):
            adjacent_repeats.append({"cue_index": i, "text": seg.text})

    # Segmentation health metrics
    short_under_350ms = []
    orphaned_fragments = []
    overlong_ge_10s = []
    unpunctuated_long = []
    multi_ref_merges_ge_3 = []

    for i, seg in enumerate(ja_segs, 1):
        dur_ms = seg.end_time - seg.start_time
        txt = seg.text.strip()
        txt_norm = norm_text(txt)
        if dur_ms < 350:
            short_under_350ms.append({"cue_index": i, "dur_ms": dur_ms, "text": txt})
        if dur_ms >= 10000:
            overlong_ge_10s.append({"cue_index": i, "dur_s": round(dur_ms / 1000, 2), "len": len(txt), "text": txt[:60]})
        if len(txt) >= 24 and not _INTERNAL_PUNCT.search(txt):
            unpunctuated_long.append({"cue_index": i, "dur_s": round(dur_ms / 1000, 2), "len": len(txt), "text": txt[:60]})
        if i > 1:
            prev = ja_segs[i - 2]
            prev_txt = prev.text.strip()
            gap_ms = seg.start_time - prev.end_time
            if (
                gap_ms <= 150
                and prev_txt
                and not _SENTENCE_END.search(prev_txt)
                and (len(txt_norm) <= 6 or (len(txt_norm) <= 12 and _JA_CONTINUATION_START.match(txt_norm)))
            ):
                orphaned_fragments.append({
                    "cue_index": i,
                    "gap_ms": gap_ms,
                    "prev_text": prev_txt[-20:],
                    "text": txt,
                    "is_identical_repeat": bool(txt_norm and txt_norm == norm_text(prev_txt)),
                })
        ref_hits = [
            c["ref_id"]
            for c in ref_cues
            if min(c["end_ms"], seg.end_time) - max(c["start_ms"], seg.start_time) >= 300
        ]
        if len(ref_hits) >= 3:
            multi_ref_merges_ge_3.append({"cue_index": i, "dur_s": round(dur_ms / 1000, 2), "ref_ids": ref_hits, "text": txt[:60]})

    # Translation diagnostics (when ZH SRT provided)
    translation_metrics = None
    if zh_segs is not None:
        echo_hits = [{"cue_index": i, "text": s.text} for i, s in enumerate(zh_segs, 1) if any(p in s.text for p in _ECHO_PATTERNS)]
        kana_leftovers = [{"cue_index": i, "text": s.text} for i, s in enumerate(zh_segs, 1) if len(_JA_KANA.findall(s.text)) >= 4]
        zh_entity_hits = 0
        zh_entity_total = 0
        zh_entity_misses = []
        for cue in ref_cues:
            ov_zh = _overlapping_segments(cue["start_ms"], cue["end_ms"], zh_segs, pad_ms=500)
            ov_zh_text = "".join(s.text for _, s in ov_zh)
            for eid in cue.get("entities", []):
                meta = glossary[eid]
                if meta.get("kind") != "person":
                    continue
                zh_entity_total += 1
                if meta["canonical_zh"] in ov_zh_text:
                    zh_entity_hits += 1
                else:
                    zh_entity_misses.append({
                        "ref_id": cue["ref_id"],
                        "entity_id": eid,
                        "expected_zh": meta["canonical_zh"],
                        "actual_zh": ov_zh_text[:80],
                    })
        translation_metrics = {
            "total_cues": len(zh_segs),
            "echo_hits": len(echo_hits),
            "echo_details": echo_hits,
            "untranslated_kana_cues": len(kana_leftovers),
            "kana_leftover_details": kana_leftovers,
            "person_entity_zh_hits": zh_entity_hits,
            "person_entity_zh_total": zh_entity_total,
            "person_entity_zh_rate": round(zh_entity_hits / zh_entity_total, 4) if zh_entity_total else None,
            "person_entity_zh_misses": zh_entity_misses,
        }

    # Optional Phase 1 ASR evidence diagnostics (lineage + VAD word coverage + shadow alignment_anomaly)
    evidence_diagnostics = None
    if evidence_json is not None:
        track = ASREvidenceTrack.load(evidence_json)
        if track is None:
            raise ValueError(f"无法读取 ASR 证据文件: {evidence_json}")
        if not track.raw_evidence.verify_integrity():
            consistency["errors"].append(f"ASR 证据轨 Layer 1 完整性校验失败: {evidence_json.name}")
            consistency["passed"] = False
        resolved_wav = audio_wav
        if resolved_wav is None:
            mono_entry = (manifest.get("audio") or {}).get("mono_16k")
            if isinstance(mono_entry, dict) and mono_entry.get("file"):
                candidate_wav = baseline_dir / mono_entry["file"]
                if candidate_wav.is_file():
                    resolved_wav = candidate_wav
        evidence_diagnostics = analyze_evidence_diagnostics(track, wav_path=resolved_wav)

    total_refs = len(ref_cues)
    return {
        "schema_version": "baseline-eval-v1",
        "run_id": run_id or ja_srt.stem,
        "baseline_id": manifest["baseline_id"],
        "reference_sha256": manifest["subtitles"]["reference_json_sha256"],
        "inputs": {
            "baseline_dir": str(baseline_dir),
            "ja_srt": str(ja_srt),
            "zh_srt": str(zh_srt) if zh_srt else None,
            "raw_ja_srt": str(raw_ja_srt) if raw_ja_srt else None,
            "gap_json": str(gap_json) if gap_json else None,
            "evidence_json": str(evidence_json) if evidence_json else None,
            "audio_wav": str(audio_wav) if audio_wav else None,
        },
        "consistency": consistency,
        "coverage": {
            "total_refs": total_refs,
            "half_covered": len(half_covered_ids),
            "half_coverage_rate": round(len(half_covered_ids) / total_refs, 4),
            "semantically_covered": len(semantically_covered_ids),
            "semantic_usability_rate": round(len(semantically_covered_ids) / total_refs, 4),
            "no_overlap": len(no_overlap_ids),
            "no_overlap_ids": no_overlap_ids,
            "by_style": by_style,
        },
        "asr_accuracy": {
            "written_cer": written_cer,
            "kana_cer": kana_cer,
            "ref_chars": len(norm_text(full_ref_ja)),
            "hyp_chars": len(norm_text(full_hyp_ja)),
            "mean_cue_kana_recall": round(sum(x["kana_recall"] for x in per_ref) / total_refs, 4),
        },
        "entities": {
            "total_occurrences": entity_total,
            "exact_hits": entity_exact,
            "exact_rate": round(entity_exact / entity_total, 4) if entity_total else 0.0,
            "phonetic_hits": entity_phonetic,
            "phonetic_rate": round(entity_phonetic / entity_total, 4) if entity_total else 0.0,
            "by_kind": entity_by_kind,
            "misses": entity_misses,
        },
        "hallucinations": {
            "outside_reference_count": len(outside_cues),
            "outside_reference_cues": outside_cues,
            "known_phrase_count": len(known_phrase_cues),
            "known_phrase_cues": known_phrase_cues,
            "single_kana_loop_count": len(single_kana_loops),
            "single_kana_loops": single_kana_loops,
            "adjacent_repeat_count": len(adjacent_repeats),
        },
        "segmentation": {
            "total_cues": len(ja_segs),
            "short_under_350ms": len(short_under_350ms),
            "short_under_350ms_details": short_under_350ms,
            "orphaned_fragments": len(orphaned_fragments),
            "non_repeat_orphaned_fragments": sum(
                1 for item in orphaned_fragments if not item.get("is_identical_repeat")
            ),
            "orphaned_fragment_details": orphaned_fragments,
            "overlong_ge_10s": len(overlong_ge_10s),
            "overlong_ge_10s_details": overlong_ge_10s,
            "unpunctuated_long": len(unpunctuated_long),
            "unpunctuated_long_details": unpunctuated_long,
            "multi_ref_merges_ge_3": len(multi_ref_merges_ge_3),
            "multi_ref_merges_details": multi_ref_merges_ge_3,
        },
        "translation": translation_metrics,
        "evidence_diagnostics": evidence_diagnostics,
        "per_ref": per_ref,
    }


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def render_comparison_markdown(reports: list[dict[str, Any]], title: str = "基线多维评测对照") -> str:
    lines = [
        f"# {title}",
        "",
        f"基线：`{reports[0]['baseline_id']}`（{reports[0]['coverage']['total_refs']} 条冻结口播参考，"
        f"{reports[0]['entities']['total_occurrences']} 处关键专名/术语出现）。",
        "",
        "## 核心指标总览",
        "",
        "| 运行标识 | 一致性 | 字幕条数 | 时段覆盖 (≥50%) | 语义可用覆盖 (≥50%且读音≥70%) | 完全漏句 | 日文 CER ↓ | 假名读音 CER ↓ | 专名字面命中 | 专名读音命中 | 区间外多余/幻觉 | 单假名复读 | 碎片残句 / <350ms | 超长 ≥10s / 跨≥3句 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        cov = r["coverage"]
        acc = r["asr_accuracy"]
        ent = r["entities"]
        hal = r["hallucinations"]
        seg = r["segmentation"]
        ok = "PASS" if r["consistency"]["passed"] else "FAIL"
        lines.append(
            f"| `{r['run_id']}` | {ok} | {seg['total_cues']} | "
            f"{cov['half_covered']}/{cov['total_refs']} ({_pct(cov['half_coverage_rate'])}) | "
            f"{cov['semantically_covered']}/{cov['total_refs']} ({_pct(cov['semantic_usability_rate'])}) | "
            f"{cov['no_overlap']} | {_pct(acc['written_cer'])} | {_pct(acc['kana_cer'])} | "
            f"{ent['exact_hits']}/{ent['total_occurrences']} ({_pct(ent['exact_rate'])}) | "
            f"{ent['phonetic_hits']}/{ent['total_occurrences']} ({_pct(ent['phonetic_rate'])}) | "
            f"{hal['outside_reference_count']} (套话 {hal['known_phrase_count']}) | "
            f"{hal['single_kana_loop_count']} | "
            f"{seg['orphaned_fragments']} / {seg['short_under_350ms']} | "
            f"{seg['overlong_ge_10s']} / {seg['multi_ref_merges_ge_3']} |"
        )

    lines.extend(["", "## 按声学场景拆解（语义可用 / 时段覆盖 / 总数）", ""])
    styles = sorted({s for r in reports for s in r["coverage"]["by_style"]})
    lines.append("| 运行标识 | " + " | ".join(styles) + " |")
    lines.append("|---|" + "|".join("---:" for _ in styles) + "|")
    for r in reports:
        cells = []
        for st in styles:
            b = r["coverage"]["by_style"].get(st, {"semantically_covered": 0, "half_covered": 0, "total": 0})
            cells.append(f"{b['semantically_covered']} / {b['half_covered']} / {b['total']}")
        lines.append(f"| `{r['run_id']}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 主要问题明细", ""])
    for r in reports:
        lines.append(f"### `{r['run_id']}`")
        if not r["consistency"]["passed"]:
            lines.append("- **一致性校验失败**：" + "；".join(r["consistency"]["errors"]))
        lines.append(f"- **完全漏句**：{', '.join(r['coverage']['no_overlap_ids']) or '无'}")
        if r["hallucinations"]["outside_reference_cues"]:
            items = ", ".join(
                f"#{c['cue_index']}({c['start_ms']/1000:.1f}s: {c['text']})"
                for c in r["hallucinations"]["outside_reference_cues"]
            )
            lines.append(f"- **参考时段外字幕**：{items}")
        if r["hallucinations"]["single_kana_loops"]:
            items = ", ".join(f"#{c['cue_index']}(len={c['len']})" for c in r["hallucinations"]["single_kana_loops"])
            lines.append(f"- **单假名崩溃复读**：{items}")
        if r["segmentation"]["orphaned_fragment_details"]:
            items = ", ".join(
                f"#{c['cue_index']}({c['prev_text'][-8:]} | {c['text']})"
                for c in r["segmentation"]["orphaned_fragment_details"]
            )
            lines.append(f"- **疑似切碎残句**：{items}")
        if r["segmentation"]["overlong_ge_10s_details"]:
            items = ", ".join(
                f"#{c['cue_index']}({c['dur_s']}s, {c['len']}字)"
                for c in r["segmentation"]["overlong_ge_10s_details"]
            )
            lines.append(f"- **超长句 (≥10s)**：{items}")
        misses = r["entities"]["misses"]
        if misses:
            sample = ", ".join(
                f"{m['ref_id']} {m['expected_ja']}({'读音对' if m['phonetic_hit'] else '错听'})"
                for m in misses[:10]
            )
            extra = f" 等共 {len(misses)} 处" if len(misses) > 10 else ""
            lines.append(f"- **专名/术语未字面命中**：{sample}{extra}")
        if r["translation"]:
            tr = r["translation"]
            lines.append(
                f"- **中文译文检查**：共 {tr['total_cues']} 行，回显 {tr['echo_hits']}，假名残留 {tr['untranslated_kana_cues']}，"
                f"人名中文命中 {tr['person_entity_zh_hits']}/{tr['person_entity_zh_total']} ({_pct(tr['person_entity_zh_rate'])})"
            )
        lines.append("")

    if any(r.get("evidence_diagnostics") for r in reports):
        lines.extend([
            "## ASR 词级证据与声学覆盖诊断（Shadow 诊断；`projection_boundary_drift` 为相对 Layer 1 原始词级证据的漂移，非真实声学对齐误差）",
            "",
            "| 运行标识 | 时间戳来源 | 词级映射率 | 原始词数 / 有效词数 | VAD 词级覆盖率 | 差集未覆盖段 (句间 / 句内) | Shadow 对齐异常总数 | 主要异常分布 |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for r in reports:
            ed = r.get("evidence_diagnostics")
            if not ed:
                continue
            sm = ed["summary"]
            wc = ed.get("word_coverage")
            aa = ed.get("alignment_anomalies")
            wc_rate = _pct(wc["word_coverage_ratio"]) if wc else "—"
            wc_gaps = (
                f"{wc['suspect_gap_count']} ({wc['inter_cue_gap_count']} / {wc['intra_cue_gap_count']})"
                if wc else "—"
            )
            aa_total = str(aa["total_anomalies"]) if aa else "—"
            aa_dist = (
                ", ".join(f"{k}:{v}" for k, v in aa["by_reason_code"].items())
                if aa and aa["by_reason_code"]
                else ("无" if aa else (ed.get("skipped_reason") or "—"))
            )
            lines.append(
                f"| `{r['run_id']}` | `{sm['timing_origin']}` | "
                f"{sm['exact_word_mapped_count']}/{sm['projected_cue_count']} ({_pct(sm['exact_word_mapped_ratio'])}) | "
                f"{sm['raw_word_count']} / {sm['effective_word_count']} | "
                f"{wc_rate} | {wc_gaps} | {aa_total} | {aa_dist} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate one run against a frozen baseline")
    p_eval.add_argument("--baseline", type=Path, required=True)
    p_eval.add_argument("--ja-srt", type=Path, help="省略时评测清单指定的冻结运行")
    p_eval.add_argument("--zh-srt", type=Path)
    p_eval.add_argument("--raw-ja-srt", type=Path)
    p_eval.add_argument("--gap-json", type=Path)
    p_eval.add_argument("--evidence-json", type=Path, help="可选：ASREvidenceTrack JSON 路径，用于词级覆盖与 Shadow 对齐异常评测")
    p_eval.add_argument("--audio-wav", type=Path, help="可选：16kHz 单声道 WAV 路径，未提供时尝试从 baseline.json 读取 mono_16k")
    p_eval.add_argument("--run-id", default="")
    p_eval.add_argument("--out-json", type=Path)
    p_eval.add_argument("--out-md", type=Path)
    p_eval.add_argument("--skip-audio-hash", action="store_true")
    p_eval.add_argument("--strict-consistency", action="store_true", help=argparse.SUPPRESS)  # legacy spelling

    p_cmp = sub.add_parser("compare", help="Compare multiple eval JSON reports")
    p_cmp.add_argument("--reports", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--title", default="基线多维评测对照")
    p_cmp.add_argument("--out-md", type=Path)

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        try:
            if args.ja_srt is None:
                if args.zh_srt or args.raw_ja_srt or args.gap_json:
                    raise ValueError("自定义产物时需要同时指定 --ja-srt")
                manifest = json.loads((args.baseline / "baseline.json").read_text(encoding="utf-8"))
                run_file = _pinned_file(args.baseline, manifest["frozen_run"])
                run = json.loads(run_file.read_text(encoding="utf-8"))
                for key in ("ja_srt", "zh_srt", "raw_ja_srt", "gap_json"):
                    setattr(args, key, _pinned_file(run_file.parent, run["inputs"][key]))
                args.run_id = args.run_id or run["run_id"]
            report = evaluate_run(
                args.baseline, args.ja_srt,
                zh_srt=args.zh_srt, raw_ja_srt=args.raw_ja_srt, gap_json=args.gap_json,
                evidence_json=args.evidence_json, audio_wav=args.audio_wav,
                run_id=args.run_id, verify_audio_hash=not args.skip_audio_hash,
            )
        except (ValueError, KeyError, OSError) as error:
            print(f"评测输入无效: {error}", file=sys.stderr)
            return 2
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md = render_comparison_markdown([report], title=f"单次评测报告：{report['run_id']}")
        if args.out_md:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md, encoding="utf-8")
        summary_out = {
            "run_id": report["run_id"],
            "consistency_passed": report["consistency"]["passed"],
            "consistency_errors": report["consistency"]["errors"],
            "half_covered": f"{report['coverage']['half_covered']}/{report['coverage']['total_refs']}",
            "semantically_covered": f"{report['coverage']['semantically_covered']}/{report['coverage']['total_refs']}",
            "missed": report["coverage"]["no_overlap"],
            "written_cer": report["asr_accuracy"]["written_cer"],
            "kana_cer": report["asr_accuracy"]["kana_cer"],
            "entity_exact": f"{report['entities']['exact_hits']}/{report['entities']['total_occurrences']}",
            "entity_phonetic": f"{report['entities']['phonetic_hits']}/{report['entities']['total_occurrences']}",
            "outside_cues": report["hallucinations"]["outside_reference_count"],
            "single_kana_loops": report["hallucinations"]["single_kana_loop_count"],
            "orphaned_fragments": report["segmentation"]["orphaned_fragments"],
            "overlong_ge_10s": report["segmentation"]["overlong_ge_10s"],
        }
        if report.get("evidence_diagnostics"):
            ed = report["evidence_diagnostics"]
            summary_out["exact_word_mapped_ratio"] = ed["summary"]["exact_word_mapped_ratio"]
            if ed.get("word_coverage"):
                summary_out["vad_word_coverage_ratio"] = ed["word_coverage"]["word_coverage_ratio"]
                summary_out["uncovered_gaps"] = ed["word_coverage"]["suspect_gap_count"]
            if ed.get("alignment_anomalies"):
                summary_out["shadow_alignment_anomalies"] = ed["alignment_anomalies"]["total_anomalies"]
        print(json.dumps(summary_out, ensure_ascii=False))
        if not report["consistency"]["passed"]:
            return 2
        return 0

    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    versions = {(r["baseline_id"], r.get("reference_sha256"), r["entities"]["total_occurrences"]) for r in reports}
    if len(versions) > 1:
        print("报告使用了不同的参考稿或词表，请使用同一版本重新评测。", file=sys.stderr)
        return 2
    md = render_comparison_markdown(reports, title=args.title)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0 if all(r["consistency"]["passed"] for r in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
