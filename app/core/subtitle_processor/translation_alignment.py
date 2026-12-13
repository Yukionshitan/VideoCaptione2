"""Check one-to-one subtitle rows against the ordered source window."""
import math
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import groupby
from os.path import commonprefix
from pathlib import Path
from statistics import median
import sys
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple


from app.core.bk_asr.asr_data import (
    compute_basis_text_hash,
    is_translation_basis_mismatched,
)
from app.core.bk_asr.hallucination_phrases import looks_looping


def is_failed_translation(row, error=None) -> bool:
    """Recognize failed requests after reload, without treating intentional skips as failures."""
    if (row.get("translated_subtitle") or "").strip():
        return False
    lines = (row.get("translation_note") or "").splitlines()
    if any(line.startswith("翻译失败已跳过") for line in lines):
        return True
    return (error or {}).get("stage") == "translate" and not (
        any(line.startswith("已跳过翻译") for line in lines)
        or str(error.get("reason") or "").startswith("已跳过翻译")
    )


class TranslationRow(NamedTuple):
    corrected_text: str
    translation: str
    review_note: str = ""
    translation_basis: str = ""
    basis_text: str = ""
    basis_text_hash: str = ""
    edit_origin: str = "llm"
    review_status: str = "pending"


def make_translation_row(
    source_text: str,
    corrected_text: str | None,
    translation: str,
    *,
    review_note: str = "",
    edit_origin: str = "llm",
    review_status: str = "pending",
) -> TranslationRow:
    """Build a TranslationRow with deterministic translation_basis and basis_text_hash."""
    src = (source_text or "").strip()
    corr = (corrected_text or "").strip() if isinstance(corrected_text, str) else ""
    has_proposed = bool(corr) and corr != src
    effective_source = corr if has_proposed else src
    basis = "proposed_correction" if has_proposed else "source"
    return TranslationRow(
        corrected_text=effective_source,
        translation=(translation or "").strip(),
        review_note=review_note,
        translation_basis=basis,
        basis_text=effective_source,
        basis_text_hash=compute_basis_text_hash(effective_source),
        edit_origin=edit_origin,
        review_status=review_status,
    )


class RowIssue(NamedTuple):
    column: str | None
    message: str
    isolate: bool = False


_KANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_JAPANESE = re.compile(r"[ぁ-んァ-ヺ]")
_JAPANESE_IN_ZH_TRANSLATION = re.compile(r"[ぁ-んァ-ヺー]")
_CHINESE_TARGET = re.compile(r"中文|汉语|漢語|Chinese|^zh(?:$|[-_])", re.I)


def _plain(text):
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_KANA)
    return re.sub(r"[\W_ー]+", "", folded)


def same_wording(a, b):
    return _plain(a) == _plain(b)


def plausible_columns(source, corrected, translated, target_language, glossary):
    source, corrected, translated = (unicodedata.normalize("NFKC", s) for s in (source, corrected, translated))
    if _plain(source) and not _plain(corrected):
        return False
    if not _JAPANESE.search(source):
        return True
    # A kana-bearing sentence rendered wholly in another script is a common
    # column swap. An explicitly supplied kanji name can legitimately lose all kana.
    if not _JAPANESE.search(corrected) and corrected.strip("。！？?! ") not in (glossary or ""):
        return False
    return True


def _ratio(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _similar(a, b):
    return not a or not b or a in b or b in a or _ratio(a, b) >= .6


def _source_offset(sources, position, corrected):
    own = sources[position]
    if not corrected or own == corrected:
        return 0
    minimum = max(.5, _ratio(corrected, own) + .15)
    if minimum > 1:
        return 0
    matches = [(_ratio(corrected, text), -abs(i - position), i)
               for i, text in enumerate(sources) if i != position and text]
    if matches:
        score, _, donor = max(matches)
        if score >= minimum and not _similar(own, sources[donor]):
            return donor - position
    return 0


def _merged_neighbor(sources, position, corrected):
    own = sources[position]
    if not own or len(corrected) < len(own) + 4:
        return 0
    # The model sometimes retains the entire current cue and completes its
    # sentence using the next one. This leaves no serial offset to measure.
    edges = []
    if corrected.startswith(own) and position + 1 < len(sources):
        edges.append((1, corrected[len(own):], sources[position + 1]))
    if corrected.endswith(own) and position:
        edges.append((-1, corrected[:-len(own)][::-1], sources[position - 1][::-1]))
    for offset, added, neighbor in edges:
        match = len(commonprefix((added, neighbor)))
        if match >= 4 and match >= .7 * len(neighbor) and match >= .7 * len(added):
            return offset
    return 0


class _Features(NamedTuple):
    length: int
    han: set
    tokens: set
    marks: set


def _features(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return _Features(
        max(1, len(_plain(text))), set(re.findall(r"[㐀-鿿]", text)),
        set(re.findall(r"\d+|[a-z]{2,}", text)),
        {p for p in ("?", "!", "…") if p in text or (p == "…" and "..." in text)},
    )


def _fit(target, source, length_ratio):
    union = target.han | source.han
    score = 2 * len(target.han & source.han) / len(union) if union else 0
    if length_ratio is not None:
        score -= abs(math.log(target.length / (source.length * length_ratio)))
    score += .5 * (len(target.marks & source.marks) - len(target.marks ^ source.marks))
    if target.tokens and source.tokens:
        score += 1 if target.tokens & source.tokens else -1
    return score


def alignment_issues(sources, rows, target_language):
    """Return window positions needing a patch. Context has source text but no output row."""
    plain = [_plain(source) for source in sources]
    offsets = [_source_offset(plain, i, _plain(rows[i].corrected_text)) if i in rows else 0
               for i in range(len(sources))]
    issues = {}
    for offset, group in groupby(enumerate(offsets), key=lambda pair: pair[1]):
        positions = [i for i, _ in group]
        if offset and len(positions) >= 2:
            issues.update(dict.fromkeys(positions, RowIssue("corrected_text", f"校正原文连续偏移 {offset:+d} 行")))
    for i, row in rows.items():
        offset = _merged_neighbor(plain, i, _plain(row.corrected_text))
        if offset:
            issues[i] = RowIssue("corrected_text", f"本行拼入了第 {offset:+d} 行的内容，只保留和翻译当前原文", True)

    if not rows or not _CHINESE_TARGET.search(target_language) or not any(_JAPANESE.search(s) for s in sources):
        return issues
    heard = [_features(s) for s in sources]
    said = {i: _features(row.translation) for i, row in rows.items()}
    scale = median(target.length / heard[i].length for i, target in said.items()) if len(said) >= 4 else None
    # A question mark or a length difference alone is too weak to rewrite a translation.
    # Require a distinguishing lexical anchor as well, or a run of independent gains.
    gains = {}
    for i, target in said.items():
        own = heard[i]
        own_score = _fit(target, own, scale)
        fits = [(i, own_score)] + [
            (j, _fit(target, heard[j], scale)) for j in range(max(0, i - 2), min(len(heard), i + 3))
            if j != i and not _similar(plain[i], plain[j])
        ]
        fits.sort(key=lambda pair: pair[1], reverse=True)
        j, best = fits[0]
        if j == i:
            continue
        gain = best - own_score
        if best - fits[1][1] < .25:
            continue
        gains[i] = (j - i, gain)
        donor = heard[j]
        shared_name = len((target.han & donor.han) - own.han) >= 2
        shared_token = bool((target.tokens & donor.tokens) - own.tokens)
        if gain >= 2 and (shared_name or shared_token) and target.marks == donor.marks != own.marks:
            issues.setdefault(i, RowIssue("translation", f"译文的用词和语气更接近偏移 {j - i:+d} 行的原文"))
    for offset, group in groupby(range(len(sources)), key=lambda i: gains.get(i, (0, 0))[0]):
        positions = list(group)
        if offset and len(positions) >= 4 and sum(gains[i][1] for i in positions) > 2.5:
            for i in positions:
                issues.setdefault(i, RowIssue("translation", f"译文连续偏移 {offset:+d} 行"))
    return issues


@dataclass(frozen=True)
class RiskFlag:
    """Structured diagnostic flag with explicit severity tier (L1 / L2 / L3)."""

    code: str
    tier: str  # "L1" | "L2" | "L3"
    message: str
    column: Optional[str] = None

    @property
    def requires_review(self):
        return self.code in {
            "suspected_untranslated",
            "kana_in_chinese_translation",
            "phonetic_divergence",
            "glossary_mismatch",
            "basis_mismatch",
            "self_intro_cast_review",
            "self_intro_cast_mismatch",
            "self_intro_unverified_cast",
            "consecutive_repetition",
            "symbol_repetition_loop",
            "inline_repetition",
            "repeated_translation",
        }


_ENGLISH_TARGET = re.compile(r"英语|英文|English|^en(?:$|[-_])", re.I)
_HANGUL = re.compile(r"[가-힣]")
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_LATIN_LETTERS = re.compile(r"[A-Za-z]")
_HAN_CHARS = re.compile(r"[㐀-鿿]")
_SYMBOL_LOOP_RE = re.compile(r"^[〜～ー\-~・…\s。、，．.,!?！？♪♫★☆]+$")
_ELONGATION_CHAR_RE = re.compile(r"[〜～ー~…]")

_KAKASI_UNINIT = object()
_KAKASI_INSTANCE = _KAKASI_UNINIT


def _get_kakasi():
    """Lazily load pykakasi (including bundled AppData/gap-review-runtime) for text-reading comparison."""
    global _KAKASI_INSTANCE
    if _KAKASI_INSTANCE is not _KAKASI_UNINIT:
        return _KAKASI_INSTANCE
    try:
        import pykakasi

        _KAKASI_INSTANCE = pykakasi.kakasi()
        return _KAKASI_INSTANCE
    except ImportError:
        pass
    try:
        from app.config import APPDATA_PATH

        runtime_dir = Path(APPDATA_PATH) / "gap-review-runtime"
        if runtime_dir.is_dir() and str(runtime_dir) not in sys.path:
            sys.path.insert(0, str(runtime_dir))
        import pykakasi

        _KAKASI_INSTANCE = pykakasi.kakasi()
        return _KAKASI_INSTANCE
    except Exception:
        _KAKASI_INSTANCE = None
        return None


def japanese_text_reading(text: str) -> str:
    """Lightweight text-to-kana reading conversion (NOT acoustic verification)."""
    cleaned = unicodedata.normalize("NFKC", text or "").strip()
    if not cleaned:
        return ""
    kakasi = _get_kakasi()
    if kakasi is not None:
        try:
            parts = kakasi.convert(cleaned)
            hira = "".join(item.get("hira", "") or item.get("orig", "") for item in parts)
            return _plain(hira)
        except Exception:
            pass
    return _plain(cleaned)


def _source_script_mismatch_for_copy(source: str, target_language: str) -> bool:
    """Check whether verbatim copying a long source sentence into target_language looks untranslated."""
    if _CHINESE_TARGET.search(target_language or ""):
        if _JAPANESE.search(source) and len(_JAPANESE.findall(source)) >= 4:
            return True
        if _HANGUL.search(source) and len(_HANGUL.findall(source)) >= 5:
            return True
        if _CYRILLIC.search(source) and len(_CYRILLIC.findall(source)) >= 6:
            return True
        latin_len = len(_LATIN_LETTERS.findall(source))
        han_len = len(_HAN_CHARS.findall(source))
        if latin_len >= 16 and han_len == 0 and len(source.split()) >= 4:
            return True
    elif _ENGLISH_TARGET.search(target_language or ""):
        if _JAPANESE.search(source) and len(_JAPANESE.findall(source)) >= 5:
            return True
        if _HAN_CHARS.search(source) and len(_HAN_CHARS.findall(source)) >= 6:
            return True
        if _HANGUL.search(source) and len(_HANGUL.findall(source)) >= 5:
            return True
    return False


def assess_content_risks(
    sources: Sequence[str],
    rows: Dict[int, TranslationRow],
    target_language: str,
    *,
    verified_glossary: Optional[Sequence[Tuple[str, str]]] = None,
    cast_pairs: Optional[Sequence[Any]] = None,
    auto_verified_cast_positions: Optional[Iterable[int]] = None,
) -> Dict[int, List[RiskFlag]]:
    """L2 non-destructive content, glossary, basis, and text-phonetic risk checks.

    NEVER overwrites translations automatically — only attaches structured RiskFlags
    so proper names, acronyms, and legitimate translations are never falsely destroyed.
    Verified glossary entries NEVER auto-bypass text-phonetic correction checks.
    """
    from app.core.subtitle_processor.cast_validator import validate_self_intro

    flags: Dict[int, List[RiskFlag]] = {}
    verified_cast_set = set(auto_verified_cast_positions or ())
    glossary_pairs = [
        (str(s).strip(), str(t).strip())
        for s, t in (verified_glossary or ())
        if str(s).strip() and str(t).strip()
    ]

    for pos, row in rows.items():
        if not 0 <= pos < len(sources):
            continue
        src = (sources[pos] or "").strip()
        corr = (row.corrected_text or "").strip()
        tr = (row.translation or "").strip()
        row_flags: List[RiskFlag] = []

        # 1. Proposed correction checks (complete-sentence & text-phonetic plausibility)
        has_proposed_corr = bool(corr) and corr != src
        if has_proposed_corr:
            plain_src = _plain(src)
            plain_corr = _plain(corr)
            if len(plain_src) >= 6 and len(plain_corr) <= len(plain_src) * 0.45:
                row_flags.append(
                    RiskFlag(
                        code="fragment_correction",
                        tier="L2",
                        column="corrected_text",
                        message="校正原文疑似仅为局部词组而非完整整句，请核对后再决定是否采纳",
                    )
                )
            literal_sim = _ratio(plain_src, plain_corr)
            if _JAPANESE.search(src) or _JAPANESE.search(corr):
                reading_sim = _ratio(japanese_text_reading(src), japanese_text_reading(corr))
            else:
                reading_sim = literal_sim
            # Strict R5 rule: even if a verified glossary term appears in corr,
            # glossary proves spelling, NOT that the speaker uttered that word.
            # Only a high-confidence Role–VA phonetic+association match may bypass generic divergence.
            if pos not in verified_cast_set and reading_sim < 0.45 and literal_sim < 0.55:
                row_flags.append(
                    RiskFlag(
                        code="phonetic_divergence",
                        tier="L2",
                        column="corrected_text",
                        message="校正原文与原 ASR 文本读音/字面差异较大（术语表不替代听辨），请点击「试听」或「重听」确认原声",
                    )
                )

        # 1b. Self-introduction (「〇〇役の〇〇です」) Role–VA review check
        if pos not in verified_cast_set and "役" in src:
            cast_res = validate_self_intro(
                src,
                proposed_corrected=corr if has_proposed_corr else "",
                current_translation=tr,
                target_language=target_language,
                cast_pairs=cast_pairs or (),
            )
            if cast_res.status == "needs_review" and cast_res.review_message:
                row_flags.append(
                    RiskFlag(
                        code=cast_res.review_code or "self_intro_cast_review",
                        tier="L2",
                        column="corrected_text",
                        message=cast_res.review_message,
                    )
                )

        # 2. Multilingual suspected untranslated copy (L2 flag only, never auto-erased)
        effective_src = corr if has_proposed_corr else src
        if tr and same_wording(tr, effective_src) and _source_script_mismatch_for_copy(effective_src, target_language):
            row_flags.append(
                RiskFlag(
                    code="suspected_untranslated",
                    tier="L2",
                    column="translation",
                    message="译文与原文高度一致，疑似漏翻（若为专名/片名/缩写可标记已复核）",
                )
            )
        elif _CHINESE_TARGET.search(target_language or "") and _JAPANESE_IN_ZH_TRANSLATION.search(tr):
            unchecked = tr
            for term, approved in glossary_pairs:
                if term in src or term in effective_src:
                    unchecked = unchecked.replace(approved, "")
            if _JAPANESE_IN_ZH_TRANSLATION.search(unchecked):
                row_flags.append(RiskFlag(
                    code="kana_in_chinese_translation", tier="L2", column="translation",
                    message="中文译文中含日文假名或片假名长音符，请核对人名写法或漏译片段",
                ))

        # 3. Verified glossary consistency check
        if tr and glossary_pairs:
            for g_src, g_tgt in glossary_pairs:
                if (g_src in src or g_src in effective_src) and g_tgt not in tr:
                    row_flags.append(
                        RiskFlag(
                            code="glossary_mismatch",
                            tier="L2",
                            column="translation",
                            message=f"已确认术语「{g_src} -> {g_tgt}」在译文中未命中，请核对",
                        )
                    )
                    break

        # 4. Translation basis fingerprint consistency check
        if (
            row.basis_text_hash
            and row.translation_basis == "source"
            and is_translation_basis_mismatched(src, row.basis_text_hash)
        ):
            row_flags.append(
                RiskFlag(
                    code="basis_mismatch",
                    tier="L2",
                    column="translation",
                    message="当前原文与生成译文所依据的原文指纹不一致，请核对或按当前原文重译",
                )
            )

        if row_flags:
            flags[pos] = row_flags

    return flags


def assess_sequence_risks(
    segments: Sequence[Any],
    *,
    max_gap_ms: int = 6000,
) -> Dict[int, List[RiskFlag]]:
    """Whole-track L2 risk detector for consecutive ASR repetition loops & symbol hallucinations.

    Operates across the full segment sequence (never split by LLM chunk boundaries) and
    NEVER mutates subtitle text — only returns review flags for non-ignored, non-frozen rows.
    """
    flags: Dict[int, List[RiskFlag]] = {}

    def _add(idx: int, flag: RiskFlag) -> None:
        bucket = flags.setdefault(idx, [])
        if all(existing.code != flag.code for existing in bucket):
            bucket.append(flag)

    def _extract(item: Any) -> Tuple[str, str, Optional[int], Optional[int], bool, bool]:
        if isinstance(item, dict):
            src = str(item.get("original_subtitle") or item.get("text") or "").strip()
            tr = str(item.get("translated_subtitle") or item.get("translated_text") or "").strip()
            start = item.get("start_time")
            end = item.get("end_time")
            status = str(item.get("review_status") or "")
            return src, tr, start, end, status == "ignored", status == "frozen"
        src = str(getattr(item, "text", "") or "").strip()
        tr = str(getattr(item, "translated_text", "") or "").strip()
        start = getattr(item, "start_time", None)
        end = getattr(item, "end_time", None)
        status = str(getattr(item, "review_status", "") or "")
        return src, tr, start, end, status == "ignored", status == "frozen"

    records = [_extract(seg) for seg in (segments or ())]
    active_indices = [i for i, rec in enumerate(records) if not rec[4]]

    # 1. Single-cue symbol/wave-dash loops & inline phrase loops
    for idx in active_indices:
        src, _tr, _st, _en, _ign, frozen = records[idx]
        if frozen or not src:
            continue
        if len(src) >= 4 and _SYMBOL_LOOP_RE.fullmatch(src) and len(_ELONGATION_CHAR_RE.findall(src)) >= 3:
            _add(
                idx,
                RiskFlag(
                    code="symbol_repetition_loop",
                    tier="L2",
                    column="original_subtitle",
                    message="疑似识别为无意义符号/长音循环，建议试听原声、点击「重听」重新识别或删除此行",
                ),
            )
            continue
        if looks_looping(src):
            _add(
                idx,
                RiskFlag(
                    code="inline_repetition",
                    tier="L2",
                    column="original_subtitle",
                    message="单句内出现连续重复片段，疑似语音识别循环，建议试听原声或点击「重听」重新识别",
                ),
            )

    def _gap_ok(prev_idx: int, curr_idx: int) -> bool:
        prev_end = records[prev_idx][3]
        curr_start = records[curr_idx][2]
        if prev_end is None or curr_start is None:
            return True
        return (curr_start - prev_end) <= max_gap_ms

    # 2. Consecutive identical / near-identical source cues (e.g. 「明日も夜中。」 ×4)
    _SHORT_BACKCHANNEL_RUN_EXEMPT = frozenset({"はい", "うん", "え", "あ", "ん", "ね", "お", "ええ", "ああ", "ううん"})
    src_run: List[int] = []
    src_norms: List[str] = []

    def _flush_src_run() -> None:
        if not src_run:
            return
        max_len = max((len(n) for n in src_norms), default=0)
        if all(n in _SHORT_BACKCHANNEL_RUN_EXEMPT for n in src_norms):
            min_run = 6
        else:
            min_run = 4 if max_len <= 2 else 3
        if len(src_run) >= min_run:
            msg = f"连续重复 {len(src_run)} 次，疑似语音识别幻觉/循环，建议试听原声或点击「重听」重新识别"
            for r_idx in src_run:
                if not records[r_idx][5]:
                    _add(
                        r_idx,
                        RiskFlag(
                            code="consecutive_repetition",
                            tier="L2",
                            column="original_subtitle",
                            message=msg,
                        ),
                    )

    for idx in active_indices:
        norm = _plain(records[idx][0])
        if not norm:
            _flush_src_run()
            src_run = []
            src_norms = []
            continue
        if src_run:
            prev_idx = src_run[-1]
            prev_norm = src_norms[-1]
            similar = (
                norm == prev_norm
                or (len(norm) >= 4 and len(prev_norm) >= 4 and _ratio(norm, prev_norm) >= 0.88)
            )
            if similar and _gap_ok(prev_idx, idx):
                src_run.append(idx)
                src_norms.append(norm)
                continue
            _flush_src_run()
        src_run = [idx]
        src_norms = [norm]
    _flush_src_run()

    # 3. Consecutive identical non-trivial translations (>= 3 times)
    tr_run: List[int] = []
    tr_norm_prev = ""

    def _flush_tr_run() -> None:
        if len(tr_run) < 3:
            return
        msg = f"连续 {len(tr_run)} 行译文完全相同，疑似识别重复或翻译异常，请试听原声或点击「重听」复核"
        for r_idx in tr_run:
            if records[r_idx][5]:
                continue
            existing_codes = {f.code for f in flags.get(r_idx, ())}
            if "consecutive_repetition" in existing_codes or "symbol_repetition_loop" in existing_codes:
                continue
            _add(
                r_idx,
                RiskFlag(
                    code="repeated_translation",
                    tier="L2",
                    column="translation",
                    message=msg,
                ),
            )

    for idx in active_indices:
        norm_tr = _plain(records[idx][1])
        if len(norm_tr) < 3:
            _flush_tr_run()
            tr_run = []
            tr_norm_prev = ""
            continue
        if tr_run and norm_tr == tr_norm_prev and _gap_ok(tr_run[-1], idx):
            tr_run.append(idx)
        else:
            _flush_tr_run()
            tr_run = [idx]
            tr_norm_prev = norm_tr
    _flush_tr_run()

    return flags


def apply_sequence_risk_notes(
    segments: Sequence[Any],
    *,
    max_gap_ms: int = 6000,
) -> int:
    """Attach whole-track sequence repetition/loop review notes onto ASRDataSeg objects."""
    seq_flags = assess_sequence_risks(segments, max_gap_ms=max_gap_ms)
    flagged_count = 0
    for idx, risk_list in seq_flags.items():
        seg = segments[idx]
        if getattr(seg, "review_status", "") in ("ignored", "frozen"):
            continue
        existing = [n for n in (getattr(seg, "translation_note", "") or "").splitlines() if n.strip()]
        added = False
        for flag in risk_list:
            if flag.requires_review and flag.message not in existing:
                existing.append(flag.message)
                added = True
        if added:
            seg.translation_note = "\n".join(existing)
            flagged_count += 1
    return flagged_count


def high_confidence_l3_candidates(risks: Dict[int, List[RiskFlag]]) -> List[int]:
    """Select only high-confidence L2 flagged positions eligible for optional L3 targeted review."""
    candidates = []
    high_codes = {
        "glossary_mismatch",
        "fragment_correction",
        "suspected_untranslated",
        "kana_in_chinese_translation",
    }
    for pos, row_flags in sorted(risks.items()):
        if len(row_flags) >= 2 or any(flag.code in high_codes for flag in row_flags):
            candidates.append(pos)
    return candidates
