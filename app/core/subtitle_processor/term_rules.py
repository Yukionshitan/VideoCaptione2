# -*- coding: utf-8 -*-
"""Pure-Python glossary matching, do-not-translate placeholder protection,
protected punctuation cleanup, hit/miss analytics, and impact analysis.

Design invariants:
1. Do-Not-Translate (DNT) takes strict precedence over Glossary matching.
2. Placeholders are row-owned and batch-unique (`[[DNT_k]]`, dynamically salted on collision).
3. Verification enforces strict ownership, exact multiplicity (=1), zero foreign/cross-row leakage,
   and zero forged/stray placeholder remnants before unmasking.
4. Regex rules are validated against syntax errors and empty-string matches.
5. Zero Qt dependency for fast deterministic unit testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

VALID_MATCH_MODES = ("literal", "regex")
DEFAULT_DNT_SALT = "DNT"
_MAX_MATCHES_PER_RULE_PER_LINE = 64

# Mirrors app.core.bk_asr.asr_data.trim_subtitle_ending trailing punctuation pattern.
_TRAILING_PUNCT_RE = re.compile(r"""[，。；：、,.;:]+(?=[”’」』）)】\]"']*\s*$)""")
_GLOSSARY_LINE_SPLIT_RE = re.compile(r"\s*(?:->|=>|→|＝|=)\s*")
_AUTO_GLOSSARY_NOTE_RE = re.compile(r"^(.*?)[（(]([^（）()]{1,32})[）)]$")

DNT_PROMPT_INSTRUCTION = (
    "【禁翻占位符保护规则（必须严格遵守）】\n"
    "原文中形如 [[${salt}_编号]] 的标记代表受保护的禁翻内容。"
    "输出译文（及如有 corrected_text）时，必须原样保留该行对应的全部占位符文本与编号，"
    "每个占位符只能且必须出现一次，严禁翻译、改写、删漏、重复、伪造或挪动到其他行。"
)


def _attr(obj: Any, name: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def normalize_match_mode(mode: Any) -> str:
    value = str(mode or "literal").strip().lower()
    return value if value in VALID_MATCH_MODES else "literal"


def validate_match_pattern(
    pattern: str,
    match_mode: str = "literal",
    *,
    case_sensitive: bool = True,
) -> Tuple[bool, str]:
    """Validate a literal or regex pattern; reject empty patterns, bad regexes, and empty-string matches."""
    raw = str(pattern or "")
    if not raw.strip():
        return False, "匹配内容不能为空"
    mode = normalize_match_mode(match_mode)
    if mode == "literal":
        return True, ""
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        re.compile(raw, flags)
        # CPython reports the minimum consumed width independently of lookaround contents.
        # A few probe strings cannot detect zero-width matches such as (?=東京).
        try:
            from re import _parser
        except ImportError:  # Python 3.10
            import sre_parse as _parser
        min_width, _ = _parser.parse(raw, flags).getwidth()
    except (re.error, OverflowError, RecursionError) as exc:
        return False, f"正则表达式语法错误：{exc}"
    if min_width == 0:
        return False, "正则表达式不能匹配空字符串，请收窄规则"
    return True, ""


@lru_cache(maxsize=512)
def _compile_cached_regex(pattern: str, case_sensitive: bool) -> Optional[re.Pattern]:
    ok, _ = validate_match_pattern(pattern, "regex", case_sensitive=case_sensitive)
    if not ok:
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(pattern, flags)


@lru_cache(maxsize=512)
def _compile_cached_literal(pattern: str, case_sensitive: bool) -> Optional[re.Pattern]:
    if not pattern:
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(re.escape(pattern), flags)


def compile_rule_pattern(
    pattern: str,
    match_mode: str = "literal",
    *,
    case_sensitive: bool = True,
) -> Optional[re.Pattern]:
    raw = str(pattern or "")
    if not raw:
        return None
    mode = normalize_match_mode(match_mode)
    if mode == "regex":
        return _compile_cached_regex(raw, bool(case_sensitive))
    return _compile_cached_literal(raw, bool(case_sensitive))


@dataclass(frozen=True)
class ProtectedSpan:
    start: int
    end: int
    text: str
    rule_pattern: str
    rule_note: str = ""
    match_mode: str = "literal"
    case_sensitive: bool = True


def _iter_enabled_dnt_rules(dnt_rules: Sequence[Any]) -> List[Tuple[str, str, str, bool]]:
    active: List[Tuple[str, str, str, bool]] = []
    for item in dnt_rules or ():
        if isinstance(item, str):
            pat = item
            note = ""
            mode = "literal"
            cs = True
            enabled = True
        else:
            pat = str(_attr(item, "pattern", "") or "")
            note = str(_attr(item, "note", "") or "").strip()
            mode = normalize_match_mode(_attr(item, "match_mode", "literal"))
            cs = bool(_attr(item, "case_sensitive", True))
            enabled = bool(_attr(item, "enabled", True))
        if not enabled or not pat.strip():
            continue
        active.append((pat, note, mode, cs))
    return active


def find_dnt_spans(text: str, dnt_rules: Sequence[Any]) -> List[ProtectedSpan]:
    """Protect the union of intersecting matches while leaving adjacent terms distinct."""
    source = str(text or "")
    if not source or not dnt_rules:
        return []
    candidates: List[ProtectedSpan] = []
    for pat, note, mode, cs in _iter_enabled_dnt_rules(dnt_rules):
        compiled = compile_rule_pattern(pat, mode, case_sensitive=cs)
        if compiled is None:
            continue
        count = 0
        for m in compiled.finditer(source):
            if m.end() <= m.start():
                continue
            candidates.append(
                ProtectedSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    rule_pattern=pat,
                    rule_note=note,
                    match_mode=mode,
                    case_sensitive=cs,
                )
            )
            count += 1
            if count >= _MAX_MATCHES_PER_RULE_PER_LINE:
                break
    if not candidates:
        return []
    candidates.sort(key=lambda sp: (sp.start, -(sp.end - sp.start), sp.rule_pattern))
    resolved: List[ProtectedSpan] = []
    cursor = 0
    for sp in candidates:
        if sp.start < cursor:
            if sp.end > cursor:
                previous = resolved[-1]
                resolved[-1] = ProtectedSpan(
                    previous.start, sp.end, source[previous.start:sp.end],
                    previous.rule_pattern, previous.rule_note, previous.match_mode, previous.case_sensitive,
                )
                cursor = sp.end
            continue
        resolved.append(sp)
        cursor = sp.end
    return resolved


def strip_dnt_spans(text: str, dnt_rules: Sequence[Any], *, replacement: str = " ") -> str:
    """Replace DNT-protected spans with a neutral separator (for glossary & L2 checks)."""
    source = str(text or "")
    spans = find_dnt_spans(source, dnt_rules)
    if not spans:
        return source
    parts: List[str] = []
    last = 0
    for sp in spans:
        parts.append(source[last:sp.start])
        parts.append(replacement)
        last = sp.end
    parts.append(source[last:])
    return "".join(parts)


def trim_subtitle_ending_protected(
    text: str, dnt_rules: Sequence[Any] = (), *, source_text: str = "",
) -> str:
    """Trim trailing subtitle punctuation while NEVER modifying any character inside a DNT span."""
    source = str(text or "")
    if not source:
        return source
    match = _TRAILING_PUNCT_RE.search(source)
    if not match:
        return source
    if not dnt_rules:
        return (source[: match.start()] + source[match.end() :]) or source

    # Restore protection from the source literals. Regex lookarounds/anchors may no
    # longer match in translated text, and the translator can reorder the spans.
    spans = find_dnt_spans(source, dnt_rules)
    if source_text and source_text != source:
        literals = {sp.text for sp in find_dnt_spans(source_text, dnt_rules)}
        spans.extend(find_dnt_spans(source, sorted(literals)))
    if not spans:
        return (source[: match.start()] + source[match.end() :]) or source

    p_start, p_end = match.start(), match.end()
    # Keep characters in [p_start, p_end) that fall inside ANY protected span.
    kept_chars = []
    for idx in range(p_start, p_end):
        if any(sp.start <= idx < sp.end for sp in spans):
            kept_chars.append(source[idx])
    rebuilt = source[:p_start] + "".join(kept_chars) + source[p_end:]
    return rebuilt or source


# ------------------------------------------------------------------ DNT Placeholder Mask / Verify / Unmask


@dataclass(frozen=True)
class DntTokenBinding:
    token_id: int
    token: str
    raw_text: str
    row_key: str
    rule_pattern: str
    rule_note: str = ""
    match_mode: str = "literal"
    case_sensitive: bool = True


@dataclass(frozen=True)
class BatchDntMaskResult:
    salt: str
    masked_texts: Dict[str, str] = field(default_factory=dict)
    bindings_by_row: Dict[str, Tuple[DntTokenBinding, ...]] = field(default_factory=dict)
    all_bindings: Dict[int, DntTokenBinding] = field(default_factory=dict)
    exact_spans_by_row: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    matched_rules: Tuple[Tuple[str, str, bool], ...] = ()

    @property
    def has_protections(self) -> bool:
        return bool(self.all_bindings)

    def prompt_instruction(self) -> str:
        if not self.has_protections:
            return ""
        return DNT_PROMPT_INSTRUCTION.replace("${salt}", self.salt)


def _pick_safe_salt(texts: Iterable[str], base_salt: str = DEFAULT_DNT_SALT) -> str:
    joined = "\n".join(str(t or "") for t in texts).lower()
    salt = base_salt
    suffix = 1
    while (
        f"[[{salt.lower()}" in joined
        or f"{salt.lower()}_" in joined
        or f"{salt.lower()}-" in joined
    ):
        salt = f"{base_salt}{suffix}"
        suffix += 1
    return salt


def mask_texts_for_dnt(
    texts_by_key: Dict[str, str],
    dnt_rules: Sequence[Any],
    *,
    extra_texts_for_salt: Sequence[str] = (),
) -> BatchDntMaskResult:
    """Mask all enabled DNT spans across a batch with strictly row-owned unique placeholders."""
    if not texts_by_key or not dnt_rules:
        return BatchDntMaskResult(
            salt=DEFAULT_DNT_SALT,
            masked_texts={k: str(v or "") for k, v in (texts_by_key or {}).items()},
            bindings_by_row={k: () for k in (texts_by_key or {})},
            exact_spans_by_row={k: () for k in (texts_by_key or {})},
        )

    salt = _pick_safe_salt([*texts_by_key.values(), *extra_texts_for_salt])
    masked_texts: Dict[str, str] = {}
    bindings_by_row: Dict[str, Tuple[DntTokenBinding, ...]] = {}
    all_bindings: Dict[int, DntTokenBinding] = {}
    exact_spans_by_row: Dict[str, Tuple[str, ...]] = {}
    matched_rule_set: Set[Tuple[str, str, bool]] = set()
    next_id = 0

    for row_key, raw_val in texts_by_key.items():
        source = str(raw_val or "")
        spans = find_dnt_spans(source, dnt_rules)
        if not spans:
            masked_texts[row_key] = source
            bindings_by_row[row_key] = ()
            exact_spans_by_row[row_key] = ()
            continue
        parts: List[str] = []
        row_bindings: List[DntTokenBinding] = []
        last = 0
        for sp in spans:
            token_id = next_id
            next_id += 1
            token = f"[[{salt}_{token_id}]]"
            binding = DntTokenBinding(
                token_id=token_id,
                token=token,
                raw_text=sp.text,
                row_key=str(row_key),
                rule_pattern=sp.rule_pattern,
                rule_note=sp.rule_note,
                match_mode=sp.match_mode,
                case_sensitive=sp.case_sensitive,
            )
            parts.append(source[last:sp.start])
            parts.append(token)
            last = sp.end
            row_bindings.append(binding)
            all_bindings[token_id] = binding
            matched_rule_set.add((sp.rule_pattern, sp.match_mode, sp.case_sensitive))
        parts.append(source[last:])
        masked_texts[row_key] = "".join(parts)
        bindings_by_row[row_key] = tuple(row_bindings)
        exact_spans_by_row[row_key] = tuple(b.raw_text for b in row_bindings)

    return BatchDntMaskResult(
        salt=salt,
        masked_texts=masked_texts,
        bindings_by_row=bindings_by_row,
        all_bindings=all_bindings,
        exact_spans_by_row=exact_spans_by_row,
        matched_rules=tuple(sorted(matched_rule_set)),
    )


@dataclass(frozen=True)
class DntUnmaskResult:
    ok: bool
    text: str
    missing_tokens: Tuple[DntTokenBinding, ...] = ()
    duplicate_tokens: Tuple[DntTokenBinding, ...] = ()
    foreign_tokens: Tuple[str, ...] = ()
    forged_tokens: Tuple[str, ...] = ()
    soft_restored: int = 0
    reason: str = ""


def verify_and_unmask_text(
    text: str,
    *,
    row_key: str,
    mask_result: BatchDntMaskResult,
    allow_soft_match: bool = True,
) -> DntUnmaskResult:
    """Strictly verify placeholder ownership, multiplicity (=1), and absence of foreign/forged tokens before unmasking."""
    raw = str(text or "")
    expected = mask_result.bindings_by_row.get(str(row_key), ())
    if not mask_result.has_protections and not expected:
        return DntUnmaskResult(ok=True, text=raw)

    salt_esc = re.escape(mask_result.salt)
    token_re = (
        re.compile(rf"\[\[\s*{salt_esc}\s*[_-]?\s*(\d+)\s*\]\]", re.IGNORECASE)
        if allow_soft_match
        else re.compile(rf"\[\[{salt_esc}_(\d+)\]\]")
    )
    stray_re = re.compile(rf"(?:\[\[\s*{salt_esc}[^\]]*\]?\]?|{salt_esc}[_-]\d+)", re.IGNORECASE)

    expected_by_id = {b.token_id: b for b in expected}
    counts: Dict[int, int] = {b.token_id: 0 for b in expected}
    foreign_tokens: List[str] = []
    forged_tokens: List[str] = []
    soft_restored = 0

    matches = list(token_re.finditer(raw))
    for m in matches:
        tid = int(m.group(1))
        matched_str = m.group(0)
        if tid in expected_by_id:
            counts[tid] += 1
            if matched_str != expected_by_id[tid].token:
                soft_restored += 1
        elif tid in mask_result.all_bindings:
            foreign_tokens.append(matched_str)
        else:
            forged_tokens.append(matched_str)

    missing = tuple(b for b in expected if counts[b.token_id] == 0)
    duplicates = tuple(b for b in expected if counts[b.token_id] > 1)

    # Check for mangled/partial remnants outside valid token spans
    stripped_valid = token_re.sub("", raw)
    for stray in stray_re.finditer(stripped_valid):
        forged_tokens.append(stray.group(0))

    if missing or duplicates or foreign_tokens or forged_tokens:
        reasons: List[str] = []
        if missing:
            names = "、".join(f"「{b.raw_text}」" for b in missing[:3])
            reasons.append(f"禁翻内容丢失：{names}")
        if duplicates:
            names = "、".join(f"「{b.raw_text}」" for b in duplicates[:3])
            reasons.append(f"禁翻占位符重复：{names}")
        if foreign_tokens:
            reasons.append(f"禁翻占位符跨行串位：{', '.join(foreign_tokens[:3])}")
        if forged_tokens:
            reasons.append(f"出现伪造或损坏的禁翻占位符：{', '.join(forged_tokens[:3])}")
        return DntUnmaskResult(
            ok=False,
            text="",
            missing_tokens=missing,
            duplicate_tokens=duplicates,
            foreign_tokens=tuple(foreign_tokens),
            forged_tokens=tuple(forged_tokens),
            soft_restored=soft_restored,
            reason="；".join(reasons),
        )

    # All invariants verified: restore exact raw text byte-for-byte
    def _replace(m: re.Match) -> str:
        tid = int(m.group(1))
        return expected_by_id[tid].raw_text

    restored = token_re.sub(_replace, raw)
    return DntUnmaskResult(ok=True, text=restored, soft_restored=soft_restored)


# ------------------------------------------------------------------ Glossary Matching & Formatting


@dataclass(frozen=True)
class MatchedGlossaryRule:
    source: str
    target: str
    note: str = ""
    match_mode: str = "literal"
    status: str = "user_verified"
    reading: str = ""
    matched_samples: Tuple[str, ...] = ()

    @property
    def is_verified(self) -> bool:
        return self.status == "user_verified"


def _unpack_glossary_entry(item: Any) -> Optional[Tuple[str, str, str, str, str, str, bool]]:
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        src = str(item[0] or "").strip()
        tgt = str(item[1] or "").strip()
        note = str(item[2] or "").strip() if len(item) >= 3 else ""
        return (src, tgt, note, "literal", "user_verified", "", True) if src else None
    src = str(_attr(item, "source", "") or "").strip()
    tgt = str(_attr(item, "target", "") or "").strip()
    if not src:
        return None
    note = str(_attr(item, "note", "") or _attr(item, "category", "") or "").strip()
    mode = normalize_match_mode(_attr(item, "match_mode", "literal"))
    status = str(_attr(item, "status", "user_verified") or "user_verified").strip()
    reading = str(_attr(item, "reading", "") or "").strip()
    enabled = bool(_attr(item, "enabled", True))
    return (src, tgt or src, note, mode, status, reading, enabled)


_PURE_HIRAGANA_TERM_RE = re.compile(r"^[ぁ-ゖー]+$")
_JA_HONORIFIC_FOLLOW_RE = re.compile(r"^(?:ちゃ[ー〜～]*ん|くん|君|さん|様|さま|先生|先輩|氏)")
_JA_KANJI_CHAR_RE = re.compile(r"[一-龥々]")
_JA_HIRAGANA_CHAR_RE = re.compile(r"[ぁ-ゖ]")
_JA_LEFT_BOUNDARY_HIRA = frozenset("はがをにでとものへやさねよかてだっー〜")
_JA_RIGHT_BOUNDARY_HIRA = frozenset("はがをにでとものへやさねよかてだじ")
# Negative / colloquial-negative endings that turn a trailing 「な」 into a verb form:
# わかんない, 分かんなかった, 分かんなくて, わかんないな, 分かんないらしい, たんないよ, みないで.
# Excludes standalone verbs/interrogatives starting with い/く/け (いる, いた, いつ, いく, いない, くる, けど).
_JA_NEGATION_TAIL_RE = re.compile(
    r"^(?:い(?!ない|[るたてつくいえ])|かっ|く(?:て|な|$|[\s、。，．,.!?！？])|きゃ|けれ|けりゃ)"
)
# Standalone colloquial verbs/interrogatives that can follow a particle-dropped name
# (うちのかんないる？, くるみかんないる？, 山田かんないたよ, 山田かんないつ来る？).
_JA_COLLOQUIAL_VERB_FOLLOW = r"いる|いた|いて|いない|いつ|いく|いった|くる|きた"
_JA_COLLOQUIAL_VERB_FOLLOW_RE = re.compile(rf"^(?:{_JA_COLLOQUIAL_VERB_FOLLOW})")
# What may follow a noun glued after a Kanji (橋本かんなです, 山田かんなが, 橋本かんなから, 黒ねこで遊ぶ).
# Excludes okurigana continuations such as 集まり|ました or 住まい|ます.
_JA_NOUN_FOLLOW_RE = re.compile(
    r"^(?:$|[\s、。，．,.!?！？…~〜ー「」『』（）()・/／]|[一-龥々ァ-ヺA-Za-z0-9０-９]|"
    r"です|でし|だ|じゃ|は|が|を|に|で|の|と|も|へ|や|から|まで|より|だけ|しか|ばかり|こそ|さえ|すら|など|とか|なら|"
    rf"って|よ|ね|か[?？。、!！\s]|か$|たち|さん|ちゃん|くん|様|先生|{_JA_COLLOQUIAL_VERB_FOLLOW})"
)


def _literal_term_matches_in_text(term: str, searchable: str) -> bool:
    """Match a literal glossary term, guarding pure-Hiragana terms from verb/adjective substring collisions."""
    if not term or term not in searchable:
        return False
    if not _PURE_HIRAGANA_TERM_RE.fullmatch(term):
        return True
    term_len = len(term)
    pos = 0
    while True:
        idx = searchable.find(term, pos)
        if idx < 0:
            return False
        pos = idx + 1
        prev_ch = searchable[idx - 1] if idx > 0 else ""
        rest = searchable[idx + term_len :]
        next_ch = rest[:1]
        if rest and _JA_HONORIFIC_FOLLOW_RE.match(rest):
            return True
        # Negative conjugation collisions only: わかんない / 分かんなかった / たんないよ / みないで.
        # Standalone verbs like かんないる？ / 山田かんないたよ / くるみかんないる？ are not negative forms.
        if term.endswith("な") and _JA_NEGATION_TAIL_RE.match(rest):
            continue
        # After a Kanji the term is either a compound/full-name part (橋本かんな, 黒ねこ)
        # or okurigana of a verb (集まり, 住まい). Accept only when a noun boundary follows.
        if term_len <= 4 and prev_ch and _JA_KANJI_CHAR_RE.fullmatch(prev_ch):
            if not _JA_NOUN_FOLLOW_RE.match(rest):
                continue
            return True
        # Reject short pure-Hiragana matches tightly embedded mid-word between non-boundary Hiragana.
        if (
            term_len <= 4
            and prev_ch
            and next_ch
            and _JA_HIRAGANA_CHAR_RE.fullmatch(prev_ch)
            and _JA_HIRAGANA_CHAR_RE.fullmatch(next_ch)
            and prev_ch not in _JA_LEFT_BOUNDARY_HIRA
            and next_ch not in _JA_RIGHT_BOUNDARY_HIRA
            and not _JA_COLLOQUIAL_VERB_FOLLOW_RE.match(rest)
        ):
            continue
        return True


def glossary_entry_matches_text(
    entry: Any,
    text: str,
    *,
    dnt_rules: Sequence[Any] = (),
) -> bool:
    unpacked = _unpack_glossary_entry(entry)
    if unpacked is None:
        return False
    src, _tgt, _note, mode, status, _reading, enabled = unpacked
    if not enabled or status == "rejected":
        return False
    searchable = strip_dnt_spans(text, dnt_rules) if dnt_rules else str(text or "")
    if not searchable:
        return False
    if mode == "regex":
        compiled = compile_rule_pattern(src, "regex", case_sensitive=True)
        return bool(compiled is not None and compiled.search(searchable) is not None)
    return _literal_term_matches_in_text(src, searchable) or any(
        _literal_term_matches_in_text(alias, searchable) for alias in _attr(entry, "aliases", ())
    )


_CHINESE_LANGUAGE = re.compile(r"中文|汉语|漢語|Chinese|^zh(?:$|[-_])", re.I)
_KANA_IN_TRANSLATION = re.compile(r"[ぁ-ゖァ-ヺーｦ-ﾝゝゞヽヾ]")


def has_unprotected_kana(
    source: str,
    translation: str,
    language: str,
    context=None,
    *,
    dnt_rules=None,
    verified_glossary=None,
) -> bool:
    """Check a final or proposed Chinese translation against active project exceptions."""
    if not _CHINESE_LANGUAGE.search(language or "") or not _KANA_IN_TRANSLATION.search(translation):
        return False
    dnt = list(dnt_rules) if dnt_rules is not None else (context.active_do_not_translate() if context else [])
    if dnt:
        for span in find_dnt_spans(source, dnt):
            translation = translation.replace(span.text, "")
    terms = (
        list(verified_glossary)
        if verified_glossary is not None
        else (context.active_glossary_entries(language, include_suggested=False) if context else [])
    )
    for term in terms:
        if isinstance(term, (tuple, list)) and len(term) >= 2:
            tgt = str(term[1] or "").strip()
        else:
            tgt = str(_attr(term, "target", "") or "").strip()
        if tgt and tgt in translation and glossary_entry_matches_text(term, source, dnt_rules=dnt):
            translation = translation.replace(tgt, "")
    return bool(_KANA_IN_TRANSLATION.search(translation))


def glossary_target_satisfied(entry: Any, translated_text: str) -> bool:
    unpacked = _unpack_glossary_entry(entry)
    if unpacked is None:
        return True
    _src, tgt, _note, _mode, _status, _reading, _enabled = unpacked
    if not tgt:
        return True
    return tgt in str(translated_text or "")


def match_glossary_for_texts(
    texts: Sequence[str],
    entries: Sequence[Any],
    *,
    dnt_rules: Sequence[Any] = (),
    include_suggested: bool = True,
) -> List[MatchedGlossaryRule]:
    """Return ONLY the enabled glossary rules that actually match the non-DNT text in `texts`."""
    if not texts or not entries:
        return []
    searchable_lines = [
        strip_dnt_spans(str(t or ""), dnt_rules) if dnt_rules else str(t or "")
        for t in texts
        if str(t or "").strip()
    ]
    if not searchable_lines:
        return []

    matched: List[MatchedGlossaryRule] = []
    seen: Set[Tuple[str, str, str]] = set()
    for item in entries:
        unpacked = _unpack_glossary_entry(item)
        if unpacked is None:
            continue
        src, tgt, note, mode, status, reading, enabled = unpacked
        if not enabled or status == "rejected":
            continue
        if not include_suggested and status != "user_verified":
            continue
        key = (src, tgt, mode)
        if key in seen:
            continue
        samples: List[str] = []
        if mode == "regex":
            compiled = compile_rule_pattern(src, "regex", case_sensitive=True)
            if compiled is None:
                continue
            for line in searchable_lines:
                m = compiled.search(line)
                if m is not None:
                    sample = m.group(0)
                    if sample and sample not in samples and len(samples) < 3:
                        samples.append(sample)
        else:
            for line in searchable_lines:
                if _literal_term_matches_in_text(src, line):
                    samples.append(src)
                    break
                for alias in _attr(item, "aliases", ()):
                    if _literal_term_matches_in_text(alias, line) and alias not in samples:
                        samples.append(alias)
        if samples:
            seen.add(key)
            matched.append(
                MatchedGlossaryRule(
                    source=src,
                    target=tgt,
                    note=note,
                    match_mode=mode,
                    status=status,
                    reading=reading,
                    matched_samples=tuple(samples),
                )
            )

    matched.sort(key=lambda r: (0 if r.is_verified else 1, -len(r.source), r.source))
    return matched


def format_batch_glossary_prompt(matched_rules: Sequence[MatchedGlossaryRule]) -> str:
    """Format per-batch matched glossary entries into crisp verified & advisory prompt sections."""
    verified = [r for r in matched_rules if r.is_verified]
    suggested = [r for r in matched_rules if not r.is_verified]
    sections: List[str] = []

    def _format_rule(r: MatchedGlossaryRule) -> str:
        meta: List[str] = []
        if r.reading:
            meta.append(f"读音：{r.reading}")
        if r.note:
            meta.append(r.note)
        if r.match_mode == "regex" and r.matched_samples:
            meta.append(f"匹配：{' / '.join(r.matched_samples)}")
        suffix = f"（{'；'.join(meta)}）" if meta else ""
        if r.target and r.target != r.source:
            return f"{r.source} -> {r.target}{suffix}"
        return f"{r.source}{suffix}"

    if verified:
        sections.append(
            "【本批命中术语对照表（已人工确认，请严格遵守）】\n"
            + "\n".join(_format_rule(r) for r in verified)
        )
    if suggested:
        sections.append(
            "【本批自动术语参考（请跨批次保持译名一致；如与人工确认术语冲突以人工确认为准）】\n"
            + "\n".join(_format_rule(r) for r in suggested)
        )
    return "\n\n".join(sections)


def compute_batch_rules_version(
    *,
    matched_glossary: Sequence[MatchedGlossaryRule] = (),
    mask_result: Optional[BatchDntMaskResult] = None,
    row_order: Sequence[str] = (),
) -> str:
    """Compute a deterministic SHA-256 over ONLY the rules & exact raw DNT spans active in this batch.

    Ensures:
    1. Modifying an unrelated glossary entry does NOT invalidate batches where it doesn't appear.
    2. Fullwidth / whitespace-sensitive DNT literals are hashed verbatim (never NFKC-folded).
    """
    has_glossary = bool(matched_glossary)
    has_dnt = bool(mask_result is not None and mask_result.has_protections)
    if not has_glossary and not has_dnt:
        return ""
    keys = list(row_order) if row_order else (list(mask_result.exact_spans_by_row.keys()) if mask_result else [])
    payload = {
        "glossary": [
            {
                "s": r.source,
                "t": r.target,
                "n": r.note,
                "m": r.match_mode,
                "st": r.status,
                "r": r.reading,
            }
            for r in matched_glossary
        ],
        "dnt_rules": [
            {"p": p, "m": m, "cs": cs}
            for p, m, cs in (mask_result.matched_rules if mask_result is not None else ())
        ],
        "dnt_exact_spans": [
            list(mask_result.exact_spans_by_row.get(k, ()))
            for k in keys
        ] if mask_result is not None else [],
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------------ Legacy Auto-Glossary Parsing & Filtering


def parse_auto_glossary_prompt_block(block: str) -> List[Tuple[str, str, str]]:
    """Parse legacy `auto_glossary_prompt` text block back into `(source, target, note)` tuples."""
    entries: List[Tuple[str, str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for raw_line in str(block or "").splitlines():
        line = raw_line.strip()
        if not line or (line.startswith("【") and line.endswith("】")):
            continue
        line = line.lstrip("-•*").strip()
        parts = _GLOSSARY_LINE_SPLIT_RE.split(line, maxsplit=1)
        if len(parts) != 2:
            continue
        src = parts[0].strip()
        rhs = parts[1].strip()
        if not src or not rhs:
            continue
        note = ""
        m = _AUTO_GLOSSARY_NOTE_RE.match(rhs)
        if m:
            tgt = m.group(1).strip()
            note = m.group(2).strip()
        else:
            tgt = rhs
        if not tgt:
            continue
        key = (src, tgt)
        if key in seen:
            continue
        seen.add(key)
        entries.append((src, tgt, note))
    return entries


def filter_auto_glossary_prompt_block(
    block: str,
    *,
    rejected_sources: Set[str] = frozenset(),
    verified_sources: Set[str] = frozenset(),
    dnt_rules: Sequence[Any] = (),
) -> str:
    """Filter legacy auto_glossary_prompt lines so rejected / verified / DNT terms never resurrect."""
    if not str(block or "").strip():
        return ""
    if not rejected_sources and not verified_sources and not dnt_rules:
        return str(block).strip()
    out_lines: List[str] = []
    kept_entries = 0
    for raw_line in str(block).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("【") and line.endswith("】"):
            out_lines.append(line)
            continue
        parts = _GLOSSARY_LINE_SPLIT_RE.split(line.lstrip("-•*").strip(), maxsplit=1)
        if len(parts) == 2:
            src = parts[0].strip()
            src_variants = [p.strip() for p in re.split(r"[/／、,，]", src) if p.strip()]
            blocked = (
                src in rejected_sources
                or src in verified_sources
                or any(v in rejected_sources or v in verified_sources for v in src_variants)
                or (bool(dnt_rules) and bool(find_dnt_spans(src, dnt_rules)))
            )
            if blocked:
                continue
            kept_entries += 1
            out_lines.append(line)
        else:
            out_lines.append(line)
    if kept_entries == 0:
        return ""
    return "\n".join(out_lines)


# ------------------------------------------------------------------ Hit / Miss Analytics & Affected Rows Diff


@dataclass(frozen=True)
class GlossaryTermStats:
    index: int
    source: str
    target: str
    match_mode: str
    status: str
    enabled: bool
    hit_rows: Tuple[int, ...] = ()
    unfollowed_rows: Tuple[int, ...] = ()

    @property
    def hit_count(self) -> int:
        return len(self.hit_rows)

    @property
    def unfollowed_count(self) -> int:
        return len(self.unfollowed_rows)


def _extract_row_fields(row: Any) -> Tuple[str, str, str, str, str]:
    """Extract `(source_text, translated_text, review_status, edit_origin, row_key)` from dict or ASRDataSeg."""
    if isinstance(row, dict):
        src = str(row.get("corrected_text") or row.get("original_subtitle") or row.get("text") or "").strip()
        tr = str(row.get("translated_subtitle") or row.get("translated_text") or "").strip()
        status = str(row.get("review_status") or "").strip()
        origin = str(row.get("edit_origin") or "").strip()
        return src, tr, status, origin, ""
    src = str(getattr(row, "corrected_text", "") or getattr(row, "text", "") or "").strip()
    tr = str(getattr(row, "translated_text", "") or "").strip()
    status = str(getattr(row, "review_status", "") or "").strip()
    origin = str(getattr(row, "edit_origin", "") or "").strip()
    return src, tr, status, origin, ""


def compute_glossary_stats(
    rows: Sequence[Any],
    entries: Sequence[Any],
    *,
    dnt_rules: Sequence[Any] = (),
) -> List[GlossaryTermStats]:
    """Compute per-entry hit counts and unfollowed translation counts (0-based row indices)."""
    # Mask once per row. Repeating the DNT scan for every entry freezes the Qt thread.
    parsed_rows = [
        (strip_dnt_spans(src, dnt_rules) if dnt_rules and status != "ignored" else src, tr, status)
        for src, tr, status, _, _ in map(_extract_row_fields, rows or ())
    ]
    # Reject whole blocks only when no literal or alias occurs anywhere in them.
    # Actual matching stays row-local, including kana boundaries and regex anchors.
    block_size = 64
    blocks = [(start, "\n".join(r[0] for r in parsed_rows[start:start + block_size]))
              for start in range(0, len(parsed_rows), block_size)]
    stats: List[GlossaryTermStats] = []
    for idx, item in enumerate(entries or ()):
        unpacked = _unpack_glossary_entry(item)
        if unpacked is None:
            continue
        src, tgt, _note, mode, status, _reading, enabled = unpacked
        hits: List[int] = []
        unfollowed: List[int] = []
        if enabled and status != "rejected":
            regex = compile_rule_pattern(src, mode) if mode == "regex" else None
            literals = (src, *_attr(item, "aliases", ()))
            for start, block in blocks:
                if mode != "regex" and not any(s and s in block for s in literals):
                    continue
                for row_idx in range(start, min(start + block_size, len(parsed_rows))):
                    row_src, row_tr, rev_status = parsed_rows[row_idx]
                    if rev_status == "ignored" or not row_src:
                        continue
                    if mode == "regex":
                        matched = regex is not None and regex.search(row_src) is not None
                    else:
                        matched = _literal_term_matches_in_text(src, row_src) or (
                            len(literals) > 1 and any(_literal_term_matches_in_text(s, row_src) for s in literals[1:])
                        )
                    if matched:
                        hits.append(row_idx)
                        if row_tr and tgt and tgt not in row_tr:
                            unfollowed.append(row_idx)
        stats.append(
            GlossaryTermStats(
                index=idx,
                source=src,
                target=tgt,
                match_mode=mode,
                status=status,
                enabled=enabled,
                hit_rows=tuple(hits),
                unfollowed_rows=tuple(unfollowed),
            )
        )
    return stats


@dataclass(frozen=True)
class AffectedRowImpact:
    row_index: int
    row_key: str
    source_text: str
    current_translation: str
    changed_terms: Tuple[str, ...]
    is_frozen: bool = False
    is_user_edited: bool = False
    is_ignored: bool = False
    default_selected: bool = True
    protect_reason: str = ""


def _active_glossary_signature(entries: Sequence[Any]) -> Dict[Tuple[str, str], Tuple[str, str, str, Any]]:
    sig: Dict[Tuple[str, str], Tuple[str, str, str, Any]] = {}
    for item in entries or ():
        unpacked = _unpack_glossary_entry(item)
        if unpacked is None:
            continue
        src, tgt, note, mode, status, _reading, enabled = unpacked
        if not enabled or status == "rejected":
            continue
        sig[(src, mode)] = (tgt, note, status, item)
    return sig


def find_affected_rows_for_glossary_changes(
    old_entries: Sequence[Any],
    new_entries: Sequence[Any],
    rows: Sequence[Any],
    *,
    row_keys: Optional[Sequence[str]] = None,
    old_dnt_rules: Sequence[Any] = (),
    new_dnt_rules: Sequence[Any] = (),
    old_glossary_enabled: bool = True,
    new_glossary_enabled: bool = True,
    old_dnt_enabled: bool = True,
    new_dnt_enabled: bool = True,
) -> List[AffectedRowImpact]:
    """Identify subtitle rows affected by glossary/DNT changes, protecting frozen and user-edited rows."""
    effective_old_glossary = old_entries if old_glossary_enabled else ()
    effective_new_glossary = new_entries if new_glossary_enabled else ()
    effective_old_dnt = old_dnt_rules if old_dnt_enabled else ()
    effective_new_dnt = new_dnt_rules if new_dnt_enabled else ()

    old_sig = _active_glossary_signature(effective_old_glossary)
    new_sig = _active_glossary_signature(effective_new_glossary)

    changed_glossary_items: List[Tuple[str, Any, Optional[str], str]] = []
    # Added or modified rules
    for key, (new_tgt, new_note, new_status, new_item) in new_sig.items():
        old_val = old_sig.get(key)
        if old_val is None:
            changed_glossary_items.append((f"{key[0]} -> {new_tgt}（新增）", new_item, new_tgt, "added"))
        elif old_val[0] != new_tgt or old_val[1] != new_note:
            changed_glossary_items.append((f"{key[0]}：{old_val[0]} -> {new_tgt}", new_item, new_tgt, "modified"))
        elif old_val[2] == "model_suggested" and new_status == "user_verified" and new_tgt:
            changed_glossary_items.append((f"{key[0]} -> {new_tgt}（人工确认）", new_item, new_tgt, "confirmed"))
    # Removed or disabled rules
    for key, (old_tgt, _old_note, _old_status, old_item) in old_sig.items():
        if key not in new_sig:
            changed_glossary_items.append((f"{key[0]} -> {old_tgt}（已停用/删除）", old_item, None, "removed"))

    old_dnt_set = set(_iter_enabled_dnt_rules(effective_old_dnt))
    new_dnt_set = set(_iter_enabled_dnt_rules(effective_new_dnt))
    dnt_changed = old_dnt_set != new_dnt_set

    if not changed_glossary_items and not dnt_changed:
        return []

    impacts: List[AffectedRowImpact] = []
    for idx, row in enumerate(rows or ()):
        src, tr, rev_status, edit_origin, _ = _extract_row_fields(row)
        if rev_status == "ignored" or not src:
            continue
        reasons: List[str] = []
        for label, item, expected_tgt, change in changed_glossary_items:
            matched_old = glossary_entry_matches_text(item, src, dnt_rules=effective_old_dnt)
            matched_new = glossary_entry_matches_text(item, src, dnt_rules=effective_new_dnt)
            if matched_old or matched_new:
                if change == "confirmed" and not tr:
                    continue
                if change in ("added", "confirmed") and expected_tgt and expected_tgt in tr:
                    continue
                reasons.append(label)
        if dnt_changed:
            old_spans = tuple(sp.text for sp in find_dnt_spans(src, effective_old_dnt))
            new_spans = tuple(sp.text for sp in find_dnt_spans(src, effective_new_dnt))
            if old_spans != new_spans:
                reasons.append(f"禁翻保护变更（{', '.join(new_spans or old_spans)}）")
        if not reasons:
            continue
        is_frozen = rev_status == "frozen"
        is_user_edited = edit_origin in ("user_edited", "user_requested")
        protect_reason = ""
        if is_frozen:
            protect_reason = "已冻结定稿（受保护）"
        elif is_user_edited:
            protect_reason = "人工编辑过（受保护）"
        rkey = str(row_keys[idx]) if (row_keys is not None and idx < len(row_keys)) else str(idx + 1)
        impacts.append(
            AffectedRowImpact(
                row_index=idx,
                row_key=rkey,
                source_text=src,
                current_translation=tr,
                changed_terms=tuple(dict.fromkeys(reasons)),
                is_frozen=is_frozen,
                is_user_edited=is_user_edited,
                is_ignored=False,
                default_selected=bool(tr) and not is_frozen and not is_user_edited,
                protect_reason=protect_reason,
            )
        )
    return impacts
