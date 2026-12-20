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
    severity: str = "medium"  # "low" | "medium" | "high"

    @property
    def requires_review(self):
        return self.code in {
            "suspected_untranslated",
            "kana_in_chinese_translation",
            "phonetic_divergence",
            "suspected_homophone_source",
            "glossary_mismatch",
            "do_not_translate_violated",
            "basis_mismatch",
            "self_intro_cast_review",
            "self_intro_cast_mismatch",
            "self_intro_unverified_cast",
            "consecutive_repetition",
            "symbol_repetition_loop",
            "inline_repetition",
            "repeated_translation",
        }


HIGH_RISK_PHONETIC_MSG = (
    "校正原文与原 ASR 文本读音/字面差异较大（高风险改写，术语表不替代听辨），请点击「试听」或「重听」确认原声"
)
MEDIUM_RISK_PHONETIC_MSG = (
    "校正原文与原 ASR 文本存在读音或语义偏移风险，请点击「试听」确认原声"
)
UNVERIFIED_PHONETIC_MSG = (
    "日语假名读音校验当前不可用，无法验证校正原文与原 ASR 读音一致性，请试听确认原声"
)
NUMBER_CHANGE_PHONETIC_MSG = (
    "校正原文修改了数字信息（高风险改写），请点击「试听」确认原声"
)
INSERTED_CONTENT_PHONETIC_MSG = (
    "校正原文凭空插入了原 ASR 中没有的内容（高风险改写，可能新增身份、金额、地点等事实），请点击「试听」确认原声"
)
ENTITY_SWAP_PHONETIC_MSG = (
    "校正原文替换了读音不同的汉字词（高风险改写，可能改动人名、地名、机构等专名），请点击「试听」确认原声"
)
SOURCE_LOCKED_REVIEW_PREFIX = "已拦截高风险校正"
L3_PENDING_REVIEW_NOTE = "定向复核未完成，高风险校正保持待核（未采纳），请点击「试听」确认原声"
_JA_NEGATION_RE = re.compile(r"(?:ない|ません|なかった|ませんでした|じゃな|ではな|[ずぬ])$")
_KANJI_TOKEN_RE = re.compile(r"[一-龥々]{2,4}")
_KANJI_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_BIG_UNITS = {"万": 10**4, "億": 10**8, "兆": 10**12}
_NUMERAL_COUNTERS = "円人個本回歳才枚件匹頭杯倍割年月日時分秒階番台冊着点位週度発泊章話期勝敗戦曲品皿足軒通組名つ"
# A digit run, or a Kanji numeral run that is a number by itself (contains a unit such
# as 百/千/万) or is followed by a counter or currency (三人, 五円, 一億ドル, 一週間).
_NUMBER_TOKEN_RE = re.compile(
    r"\d+(?:[.,]\d+)?"
    r"|[〇零一二三四五六七八九十百千万億兆]+(?=[" + _NUMERAL_COUNTERS + r"]|ドル|ユーロ|パーセント|ヶ月|ヵ月|か月)"
    r"|[〇零一二三四五六七八九]*[十百千万億兆][〇零一二三四五六七八九十百千万億兆]*"
)
# Ordinary words that happen to start with a numeral Kanji.
_NUMBER_WORD_EXCEPTIONS = ("十分", "百合", "万が一", "万一", "一緒", "一番", "一応", "一旦", "一瞬", "一生", "一気", "一体")
# Suffixes that make the preceding Kanji word a person, place or organization name.
_ENTITY_SUFFIX_RE = re.compile(
    r"^(?:駅|県|市|区|町|村|都|府|州|国|大学|高校|学校|病院|空港|港|線|通り|店|社|会社|ほてる|"
    r"さん|様|さま|氏|君|くん|ちゃん|先生|先輩|社長|部長|課長|教授|選手|監督)"
)
_ENTITY_SUFFIX_TAIL_RE = re.compile(
    r"(?:駅|県|市|区|町|村|都|府|州|国|大学|高校|学校|病院|空港|港|線|店|社|会社|氏|先生|社長|部長|課長|教授|選手|監督)$"
)


def _kanji_numeral_value(text: str) -> Optional[int]:
    """Parse a Kanji numeral (三, 二十五, 百万, 一億二千万). Return None when not a numeral."""
    total = 0
    section = 0
    digit: Optional[int] = None
    for ch in text:
        if ch in _KANJI_DIGITS:
            digit = (digit or 0) * 10 + _KANJI_DIGITS[ch]
        elif ch in _KANJI_SMALL_UNITS:
            section += (digit if digit is not None else 1) * _KANJI_SMALL_UNITS[ch]
            digit = None
        elif ch in _KANJI_BIG_UNITS:
            section += digit or 0
            total += (section or 1) * _KANJI_BIG_UNITS[ch]
            section = 0
            digit = None
        else:
            return None
    return total + section + (digit or 0)


def _number_tokens(text: str) -> List[str]:
    """Numbers written with digits or Kanji, normalized so 3人 and 三人 compare equal."""
    normalized = unicodedata.normalize("NFKC", text or "")
    masked = normalized
    for word in _NUMBER_WORD_EXCEPTIONS:
        masked = masked.replace(word, "・" * len(word))
    values: List[str] = []
    for match in _NUMBER_TOKEN_RE.finditer(masked):
        token = match.group(0)
        if token[0].isdigit():
            values.append(token.replace(",", ""))
            continue
        value = _kanji_numeral_value(token)
        values.append(str(value) if value is not None else token)
    return values


def is_high_risk_correction_note(note: str) -> bool:
    """Return True when a row's translation_note flags a high-risk/unverified proposed correction."""
    text = str(note or "")
    if not text.strip():
        return False
    return any(
        marker in text
        for marker in (
            "高风险改写",
            "已拦截高风险校正",
            "校正原文与原 ASR 文本读音/字面差异较大",
            "校正原文疑似仅为局部词组",
            "无法验证校正原文与原 ASR 读音一致性",
            "定向复核未完成",
        )
    )


_ENGLISH_TARGET = re.compile(r"英语|英文|English|^en(?:$|[-_])", re.I)
_HANGUL = re.compile(r"[가-힣]")
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_LATIN_LETTERS = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_HAN_CHARS = re.compile(r"[㐀-鿿]")
_SYMBOL_LOOP_RE = re.compile(r"^[〜～ー\-~・…\s。、，．.,!?！？♪♫★☆]+$")
_ELONGATION_CHAR_RE = re.compile(r"[〜～ー~…]")
_JA_SMALL_OR_ELONG_RE = re.compile(r"[ぁぃぅぇぉっゃゅょー〜～\ufffd]")
NON_JA_HANZI_PHONETIC_MSG = (
    "校正原文混入疑似非日语/简体汉字或无法读音校验的字词（高风险改写），请点击「试听」确认原声"
)


def _strip_kana_voicing(text: str) -> str:
    """Fold Japanese dakuten/handakuten (e.g. ぱ/ば -> は) for tolerant phonetic comparison."""
    decomposed = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in decomposed if ch not in ("\u3099", "\u309a"))


def _has_unreadable_new_hanzi(src: str, corr: str, reading_corr: str) -> bool:
    """Detect newly introduced Hanzi in Japanese `corr` that pykakasi failed to convert to kana."""
    src_chars = set(src or "")
    new_han = [ch for ch in (corr or "") if ch not in src_chars and _HAN_CHARS.fullmatch(ch)]
    if not new_han:
        return False
    return any(ch in (reading_corr or "") for ch in new_han)

_GRAMMAR_ONLY_INSERTS = frozenset(
    _strip_kana_voicing(word)
    for word in "が を に は で と も の へ や ね よ か な さ って から まで より けど だ です ます".split()
)


def _inserted_content_risk(
    inserted_reading: str, src_reading: str, *, high_only: bool = False,
) -> Optional[Tuple[str, str, str]]:
    """Flag kana-level content that a proposal adds without any counterpart in the source."""
    inserted = _strip_kana_voicing(inserted_reading or "")
    content = _JA_SMALL_OR_ELONG_RE.sub("", inserted)
    if not content or content in _GRAMMAR_ONLY_INSERTS:
        return None
    # Restoring a repetition already heard elsewhere in the line is not new content.
    if inserted in _strip_kana_voicing(src_reading or ""):
        return None
    if len(content) >= 5:
        return ("phonetic_divergence", "high", INSERTED_CONTENT_PHONETIC_MSG)
    if not high_only and len(content) >= 3:
        return ("phonetic_divergence", "medium", MEDIUM_RISK_PHONETIC_MSG)
    return None


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _diff_bounds(pa: str, pb: str) -> Tuple[int, int, int]:
    """Return ``(start, end_a, end_b)`` bounding the differing slice of two normalized strings."""
    i = 0
    while i < len(pa) and i < len(pb) and pa[i] == pb[i]:
        i += 1
    j = 0
    while j < len(pa) - i and j < len(pb) - i and pa[len(pa) - 1 - j] == pb[len(pb) - 1 - j]:
        j += 1
    end_a = len(pa) - j if j else len(pa)
    end_b = len(pb) - j if j else len(pb)
    return i, end_a, end_b


def _expanded_kanji_diff(plain_src: str, plain_corr: str) -> Tuple[str, str, str]:
    """Expand the diff span outward across contiguous Kanji so shared-Kanji entities stay whole."""
    i, end_a, end_b = _diff_bounds(plain_src, plain_corr)
    left = i
    while left > 0 and _HAN_CHARS.fullmatch(plain_src[left - 1]):
        left -= 1
    right_a, right_b = end_a, end_b
    while (
        right_a < len(plain_src)
        and right_b < len(plain_corr)
        and _HAN_CHARS.fullmatch(plain_src[right_a])
    ):
        right_a += 1
        right_b += 1
    return plain_src[left:right_a], plain_corr[left:right_b], plain_corr[right_b:]


def _entity_swap_risk(
    sa: str,
    sb: str,
    read_a: str,
    read_b: str,
    plain_src: str,
    plain_corr: str,
    *,
    single_char_sub: bool = False,
) -> Optional[Tuple[str, str, str]]:
    """Flag a Kanji word/entity replaced by one that reads differently (東京駅->京都駅, 東京大学->東北大学, 佐藤さん->加藤さん)."""
    if not sa or not sb or sa == sb or not read_a or not read_b or read_a == read_b:
        return None
    if not (_HAN_CHARS.search(sa) and _HAN_CHARS.search(sb)):
        return None
    word_a, word_b, tail = _expanded_kanji_diff(plain_src, plain_corr)
    han_a = len(_HAN_CHARS.findall(word_a))
    han_b = len(_HAN_CHARS.findall(word_b))
    if han_a < 2 or han_b < 2 or han_a * 2 < len(word_a) or han_b * 2 < len(word_b):
        return None
    shared_entity = bool(
        _ENTITY_SUFFIX_RE.match(tail)
        or (_ENTITY_SUFFIX_TAIL_RE.search(word_a) and _ENTITY_SUFFIX_TAIL_RE.search(word_b))
    )
    if single_char_sub:
        if not shared_entity:
            return None
        w_read_a = _strip_kana_voicing(japanese_text_reading(word_a))
        w_read_b = _strip_kana_voicing(japanese_text_reading(word_b))
        if not w_read_a or not w_read_b or w_read_a == w_read_b:
            return None
        loc_dist = _edit_distance(read_a, read_b)
        if 1 - loc_dist / max(len(read_a), len(read_b)) >= 0.5:
            return None
        return ("phonetic_divergence", "high", ENTITY_SWAP_PHONETIC_MSG)
    span_han_a = len(_HAN_CHARS.findall(sa))
    span_han_b = len(_HAN_CHARS.findall(sb))
    if span_han_a < 2 or span_han_b < 2 or span_han_a * 2 < len(sa) or span_han_b * 2 < len(sb):
        return None
    distance = _edit_distance(read_a, read_b)
    if distance < 2 or 1 - distance / max(len(read_a), len(read_b)) >= 0.6:
        return None
    is_entity = bool(
        shared_entity
        or _ENTITY_SUFFIX_TAIL_RE.search(sa)
        or _ENTITY_SUFFIX_TAIL_RE.search(sb)
    )
    if is_entity:
        return ("phonetic_divergence", "high", ENTITY_SWAP_PHONETIC_MSG)
    return ("phonetic_divergence", "medium", MEDIUM_RISK_PHONETIC_MSG)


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

        for runtime_dir in (
            Path(APPDATA_PATH) / "gap-review-runtime",
            Path(__file__).resolve().parents[3] / "AppData" / "gap-review-runtime",
        ):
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


def _changed_spans(src: str, corr: str) -> Tuple[str, str]:
    """Isolate the changed span between normalized `src` and `corr`."""
    pa = _plain(src)
    pb = _plain(corr)
    i, end_a, end_b = _diff_bounds(pa, pb)
    return pa[i:end_a], pb[i:end_b]


def _japanese_reading_pair(src: str, corr: str) -> Tuple[str, str, bool]:
    """Return `(src_reading, corr_reading, kakasi_available)` without faking Kanji readings."""
    has_han = bool(_HAN_CHARS.search(src) or _HAN_CHARS.search(corr))
    kakasi = _get_kakasi()
    if kakasi is None:
        if has_han:
            return "", "", False
        return _plain(src), _plain(corr), True
    try:
        ra = japanese_text_reading(src)
        rb = japanese_text_reading(corr)
        return ra, rb, True
    except Exception:
        if has_han:
            return "", "", False
        return _plain(src), _plain(corr), True


def _is_japanese_language(source_language: str, sources: Sequence[str]) -> bool:
    sl = (source_language or "").strip().lower()
    if sl in ("ja", "jpn", "japanese", "日本語", "日语", "日文") or sl.startswith("ja-"):
        return True
    return any(_JAPANESE.search(s or "") for s in sources)


def _classify_proposed_correction_risk(
    src: str,
    corr: str,
    *,
    is_japanese: bool,
) -> Optional[Tuple[str, str, str]]:
    """Classify proposed correction phonetic/semantic risk into None / medium / high."""
    plain_src = _plain(src)
    plain_corr = _plain(corr)
    whole_lit = _ratio(plain_src, plain_corr)

    # Number substitution (digits or Kanji numerals such as 百万円) is high risk regardless of language.
    use_ja = is_japanese or bool(_JAPANESE.search(src) or _JAPANESE.search(corr))
    ja_reading_pair: Optional[Tuple[str, str, bool]] = None
    if _number_tokens(src) != _number_tokens(corr):
        # Allow pure Japanese homophone spelling normalization (e.g. ちば駅 -> 千葉駅,
        # ひとり -> 一人) when Arabic digits are unchanged and the full reading is identical.
        digits_equal = re.findall(r"\d+(?:[.,]\d+)?", unicodedata.normalize("NFKC", src or "")) == re.findall(
            r"\d+(?:[.,]\d+)?", unicodedata.normalize("NFKC", corr or "")
        )
        same_ja_reading = False
        if digits_equal and use_ja:
            ja_reading_pair = _japanese_reading_pair(src, corr)
            same_ja_reading = ja_reading_pair[2] and bool(ja_reading_pair[0]) and ja_reading_pair[0] == ja_reading_pair[1]
        if not same_ja_reading:
            return ("phonetic_divergence", "high", NUMBER_CHANGE_PHONETIC_MSG)

    if not use_ja:
        if whole_lit < 0.45:
            return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)
        return None

    ra, rb, kakasi_ok = ja_reading_pair if ja_reading_pair is not None else _japanese_reading_pair(src, corr)
    if not kakasi_ok:
        if whole_lit < 0.85:
            return ("phonetic_divergence", "medium", UNVERIFIED_PHONETIC_MSG)
        return None

    whole_read = _ratio(ra, rb)
    sa, sb = _changed_spans(src, corr)
    loc_lit = _ratio(sa, sb) if (sa or sb) else 1.0
    if sa or sb:
        rsa = japanese_text_reading(sa) if sa else ""
        rsb = japanese_text_reading(sb) if sb else ""
        loc_read = _ratio(rsa, rsb)
    else:
        loc_read = 1.0

    # Polarity/negation flip (e.g. 行く -> 行かない)
    if (bool(_JA_NEGATION_RE.search(plain_src)) != bool(_JA_NEGATION_RE.search(plain_corr))) and whole_read < 0.85:
        return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)

    # H1: Whole-sentence phonetic & literal divergence (e.g. 京都デベル -> 起動デバッグ)
    if whole_read < 0.45 and whole_lit < 0.55:
        return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)

    # H2: Shared-prefix masked local hallucination (e.g. あ、頭が筋 -> あ、頭が真っ白に)
    if (
        whole_read < 0.70
        and whole_lit < 0.65
        and loc_read < 0.35
        and loc_lit < 0.25
        and max(len(sa), len(sb)) >= 2
    ):
        return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)

    # M1: Short-word phonetic/state drift (e.g. 全中 -> 中止, 好き -> 嫌い)
    if len(plain_src) <= 3 and len(plain_corr) <= 3 and whole_read < 0.72 and whole_lit < 0.65:
        return ("phonetic_divergence", "medium", MEDIUM_RISK_PHONETIC_MSG)

    # M2: Moderate whole-sentence or local stem drift
    if (whole_read < 0.62 and whole_lit < 0.60) or (
        whole_read < 0.72 and loc_read < 0.45 and loc_lit < 0.25 and max(len(sa), len(sb)) >= 2
    ):
        return ("phonetic_divergence", "medium", MEDIUM_RISK_PHONETIC_MSG)

    # H3: Newly introduced non-Japanese/Simplified-Chinese Hanzi that kakasi cannot read as Japanese
    if _has_unreadable_new_hanzi(src, corr, rb):
        return ("phonetic_divergence", "high", NON_JA_HANZI_PHONETIC_MSG)

    # H4: Multi-letter Latin word introduced or removed with low phonetic similarity (e.g. 出す戦国 -> VTuber, AVで -> 汗かいて)
    latin_src = {w.lower() for w in _LATIN_WORD_RE.findall(unicodedata.normalize("NFKC", src))}
    latin_corr = {w.lower() for w in _LATIN_WORD_RE.findall(unicodedata.normalize("NFKC", corr))}
    if latin_src != latin_corr and loc_read < 0.55:
        return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)

    # H5/H6/H8: Long-sentence local rewrite/deletion not gated on whole_read.
    # Entity swaps with shared Kanji (東京大学->東北大学, 新宿駅->原宿駅, 佐藤さん->加藤さん)
    # collapse to a 1-char diff span, so check them before skipping 1-char non-entity fixes
    # (e.g. 永久出勤->永久出禁, 忠知心->忠誠心).
    single_char_sub = len(sa) == 1 and len(sb) == 1
    rsa_fold = _strip_kana_voicing(rsa) if (sa or sb) else ""
    rsb_fold = _strip_kana_voicing(rsb) if (sa or sb) else ""
    entity_risk = _entity_swap_risk(
        sa, sb, rsa_fold, rsb_fold, plain_src, plain_corr, single_char_sub=single_char_sub
    )
    if entity_risk is not None and entity_risk[1] == "high":
        return entity_risk
    if not single_char_sub:
        loc_read_fold = _ratio(rsa_fold, rsb_fold) if (rsa_fold or rsb_fold) else 1.0
        if sa and not sb:
            cleaned_del = _JA_SMALL_OR_ELONG_RE.sub("", rsa)
            is_stutter = bool(rsa) and (rsa in rb)
            if not is_stutter and len(rsa) >= 3 and len(cleaned_del) >= 2:
                return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)
        # H7: Pure insertion. ASR cannot drop a whole phrase silently, so new
        # content (東京大学の教授として, 百万円で) is invented, not a fix.
        if sb and not sa:
            insert_risk = _inserted_content_risk(rsb, ra)
            if insert_risk is not None:
                return insert_risk
        if sa and sb and max(len(rsa), len(rsb)) >= 3 and loc_lit < 0.25 and loc_read_fold < 0.35:
            sev = "high" if (max(len(rsa), len(rsb)) >= 4 or loc_read_fold < 0.20) else "medium"
            msg = HIGH_RISK_PHONETIC_MSG if sev == "high" else MEDIUM_RISK_PHONETIC_MSG
            return ("phonetic_divergence", sev, msg)

        # H6: Opcode-level localized replacement/deletion inside a wider changed span (e.g. shared middle words)
        ra_fold = _strip_kana_voicing(ra)
        rb_fold = _strip_kana_voicing(rb)
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, ra_fold, rb_fold, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            chunk_a = ra_fold[i1:i2]
            chunk_b = rb_fold[j1:j2]
            if tag == "delete":
                cleaned_del = _JA_SMALL_OR_ELONG_RE.sub("", chunk_a)
                if len(chunk_a) >= 3 and len(cleaned_del) >= 2 and chunk_a not in rb_fold:
                    return ("phonetic_divergence", "high", HIGH_RISK_PHONETIC_MSG)
            elif tag == "insert":
                insert_risk = _inserted_content_risk(chunk_b, ra_fold, high_only=True)
                if insert_risk is not None:
                    return insert_risk
            elif tag == "replace":
                clean_a = _JA_SMALL_OR_ELONG_RE.sub("", chunk_a)
                clean_b = _JA_SMALL_OR_ELONG_RE.sub("", chunk_b)
                sim = _ratio(chunk_a, chunk_b)
                max_clean = max(len(clean_a), len(clean_b))
                min_clean = min(len(clean_a), len(clean_b))
                if (max_clean >= 3 and min_clean >= 2 and sim < 0.35) or (max_clean >= 5 and sim < 0.45):
                    sev = "high" if (max_clean >= 4 or sim < 0.20) else "medium"
                    msg = HIGH_RISK_PHONETIC_MSG if sev == "high" else MEDIUM_RISK_PHONETIC_MSG
                    return ("phonetic_divergence", sev, msg)
        if entity_risk is not None:
            return entity_risk

    return None


def assess_content_risks(
    sources: Sequence[str],
    rows: Dict[int, TranslationRow],
    target_language: str,
    *,
    source_language: str = "",
    verified_glossary: Optional[Sequence[Any]] = None,
    do_not_translate_rules: Optional[Sequence[Any]] = None,
    cast_pairs: Optional[Sequence[Any]] = None,
    auto_verified_cast_positions: Optional[Iterable[int]] = None,
) -> Dict[int, List[RiskFlag]]:
    """L2 non-destructive content, glossary, DNT, basis, and text-phonetic risk checks.

    NEVER overwrites translations automatically — only attaches structured RiskFlags
    so proper names, acronyms, and legitimate translations are never falsely destroyed.
    Verified glossary entries NEVER auto-bypass text-phonetic correction checks.
    """
    from app.core.subtitle_processor.cast_validator import validate_self_intro
    from app.core.subtitle_processor.term_rules import (
        find_dnt_spans,
        glossary_entry_matches_text,
        glossary_target_satisfied,
        normalize_match_mode,
        strip_dnt_spans,
    )

    flags: Dict[int, List[RiskFlag]] = {}
    verified_cast_set = set(auto_verified_cast_positions or ())
    is_japanese_ctx = _is_japanese_language(source_language, sources)
    dnt_list = list(do_not_translate_rules or ())

    # Normalize verified glossary items (accepts legacy (src, tgt) tuples OR GlossaryEntry/dicts)
    glossary_items: List[Tuple[str, str, str, Any]] = []
    for item in verified_glossary or ():
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            s, t = str(item[0]).strip(), str(item[1]).strip()
            if s and t:
                glossary_items.append((s, t, "literal", (s, t)))
        else:
            if not bool(getattr(item, "enabled", True) if not isinstance(item, dict) else item.get("enabled", True)):
                continue
            status = str(
                getattr(item, "status", "user_verified")
                if not isinstance(item, dict)
                else item.get("status", "user_verified")
            ).strip()
            if status != "user_verified":
                continue
            s = str(getattr(item, "source", "") if not isinstance(item, dict) else item.get("source", "")).strip()
            t = str(getattr(item, "target", "") if not isinstance(item, dict) else item.get("target", "")).strip()
            m = normalize_match_mode(
                getattr(item, "match_mode", "literal") if not isinstance(item, dict) else item.get("match_mode", "literal")
            )
            if s and t:
                glossary_items.append((s, t, m, item))

    ja_glossary_readings: List[Tuple[str, str, str]] = []
    if is_japanese_ctx and glossary_items and _get_kakasi() is not None:
        for g_src, g_tgt, g_mode, _raw_item in glossary_items:
            if g_mode == "literal" and _KANJI_TOKEN_RE.fullmatch(g_src):
                ja_glossary_readings.append((g_src, g_tgt, japanese_text_reading(g_src)))

    for pos, row in rows.items():
        if not 0 <= pos < len(sources):
            continue
        src = (sources[pos] or "").strip()
        corr = (row.corrected_text or "").strip()
        tr = (row.translation or "").strip()
        row_flags: List[RiskFlag] = []

        # 1. Proposed correction checks (complete-sentence & whole+local text-phonetic plausibility)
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
                        severity="high",
                        message="校正原文疑似仅为局部词组而非完整整句，请核对后再决定是否采纳",
                    )
                )
            # Strict R5 rule: even if a verified glossary term appears in corr,
            # glossary proves spelling, NOT that the speaker uttered that word.
            # Only a high-confidence Role–VA phonetic+association match may bypass generic divergence.
            if pos not in verified_cast_set:
                phonetic_risk = _classify_proposed_correction_risk(
                    src, corr, is_japanese=is_japanese_ctx,
                )
                if phonetic_risk is not None:
                    code, severity, message = phonetic_risk
                    row_flags.append(
                        RiskFlag(
                            code=code,
                            tier="L2",
                            column="corrected_text",
                            severity=severity,
                            message=message,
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

        # 2. Multilingual suspected untranslated copy & DNT integrity (L2 flag only, never auto-erased)
        effective_src = corr if has_proposed_corr else src
        dnt_spans = find_dnt_spans(src, dnt_list) if dnt_list else []
        if not dnt_spans and dnt_list and has_proposed_corr:
            dnt_spans = find_dnt_spans(effective_src, dnt_list)
        if tr and dnt_spans:
            # Verify each protected DNT span survives with expected multiplicity in the translation
            expected_counts: Dict[str, int] = {}
            for sp in dnt_spans:
                expected_counts[sp.text] = expected_counts.get(sp.text, 0) + 1
            for raw_span, need_count in expected_counts.items():
                # A model may preserve the token but also echo its literal spelling.
                # Flag possible duplicates without deleting legitimate words.
                if len(raw_span) > 1 and tr.count(raw_span) > max(need_count, src.count(raw_span)):
                    row_flags.append(RiskFlag(
                        code="do_not_translate_violated", tier="L2", column="translation",
                        message=f"禁翻内容「{raw_span}」在译文中疑似重复，请核对",
                    ))
                    break
                if tr.count(raw_span) < need_count:
                    row_flags.append(
                        RiskFlag(
                            code="do_not_translate_violated",
                            tier="L2",
                            column="translation",
                            severity="high",
                            message=f"禁翻内容「{raw_span}」在译文中丢失或被改写，请核对或重译",
                        )
                    )
                    break

        src_for_copy_check = strip_dnt_spans(effective_src, dnt_list, replacement="").strip() if dnt_spans else effective_src
        tr_for_copy_check = tr
        if dnt_spans:
            for sp in dnt_spans:
                tr_for_copy_check = tr_for_copy_check.replace(sp.text, "")
            tr_for_copy_check = tr_for_copy_check.strip()

        if (
            tr
            and src_for_copy_check
            and same_wording(tr_for_copy_check, src_for_copy_check)
            and _source_script_mismatch_for_copy(src_for_copy_check, target_language)
        ):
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
            for sp in dnt_spans:
                unchecked = unchecked.replace(sp.text, "")
            for g_src, g_tgt, _g_mode, g_raw in glossary_items:
                if glossary_entry_matches_text(g_raw, src, dnt_rules=dnt_list) or glossary_entry_matches_text(
                    g_raw, effective_src, dnt_rules=dnt_list
                ):
                    unchecked = unchecked.replace(g_tgt, "")
            if _JAPANESE_IN_ZH_TRANSLATION.search(unchecked):
                row_flags.append(RiskFlag(
                    code="kana_in_chinese_translation", tier="L2", column="translation",
                    message="中文译文中含日文假名或片假名长音符，请核对人名写法或漏译片段",
                ))

        # 3. Verified glossary consistency check (+ homophone-near source check without proposed correction)
        if tr and glossary_items:
            glossary_missed = False
            for g_src, g_tgt, _g_mode, g_raw in glossary_items:
                matched_src = glossary_entry_matches_text(
                    g_raw, src, dnt_rules=dnt_list
                ) or glossary_entry_matches_text(g_raw, effective_src, dnt_rules=dnt_list)
                if matched_src and not glossary_target_satisfied(g_raw, tr):
                    row_flags.append(
                        RiskFlag(
                            code="glossary_mismatch",
                            tier="L2",
                            column="translation",
                            message=f"已确认术语「{g_src} -> {g_tgt}」在译文中未命中，请核对",
                        )
                    )
                    glossary_missed = True
                    break
            if not glossary_missed and not has_proposed_corr and ja_glossary_readings:
                src_kanji_tokens = set(_KANJI_TOKEN_RE.findall(src))
                matched_homophone = False
                for tok in src_kanji_tokens:
                    tok_read = japanese_text_reading(tok)
                    if not tok_read:
                        continue
                    for g_src, g_tgt, g_read in ja_glossary_readings:
                        if (
                            tok != g_src
                            and len(tok) == len(g_src)
                            and g_src not in src
                            and g_tgt not in tr
                            and g_read
                            and _ratio(tok_read, g_read) >= 0.72
                        ):
                            row_flags.append(
                                RiskFlag(
                                    code="suspected_homophone_source",
                                    tier="L2",
                                    column="translation",
                                    severity="medium",
                                    message=f"原文中的「{tok}」与已确认术语「{g_src} -> {g_tgt}」读音高度相近，疑似听写同音误认，请试听或核对译文",
                                )
                            )
                            matched_homophone = True
                            break
                    if matched_homophone:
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
        if (
            len(row_flags) >= 2
            or any(
                flag.code in high_codes
                or (flag.code == "phonetic_divergence" and flag.severity == "high")
                for flag in row_flags
            )
        ):
            candidates.append(pos)
    return candidates
