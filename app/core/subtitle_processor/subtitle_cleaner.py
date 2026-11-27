"""Conservative cue-level cleanup before subtitle processing."""
import re
import unicodedata

from app.core.bk_asr.hallucination_phrases import load_phrase_catalog, normalize


_KATAKANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_DIALOGUE = frozenset("はい ええ いいえ いえ いい いいよ え えっ なに そう うん ううん ふうん はは だめ やめて 痛い すごい 気持ちいい".split())
# Consume complete utterances only. A destination, particle or question protects the line.
_VOCAL_TOKEN = re.compile(
    r"いっちゃう[ぅうっー]*|(?:いく){2,}[ぅっー]*|いく[ぅっー]+|[あぁ]+[っー]*|ん+[っー]*|"
    r"は[ぁあ]+[っー]*|ふ[ぅう]+[っー]*|う[ぅう]+[っー]*|[ひき]ゃっ[ー]*"
)
_KANA_LOOP = re.compile(r"([ぁ-ゖァ-ヺ])\1{5,}")


def is_nonverbal(text):
    folded = unicodedata.normalize("NFKC", text).strip().translate(_KATAKANA)
    if not folded or "?" in folded:
        return False
    compact = normalize(folded.replace("~", "ー"))
    if compact in _DIALOGUE:
        return False
    if not compact or all(c == "ー" or unicodedata.category(c).startswith("S") for c in compact):
        return True
    if re.fullmatch(r"w{2,}|笑+|哈{2,}|啊{2,}|嗯{2,}|は{3,}|ふ{2,}|へ{2,}|あはは+", compact):
        return True
    pos = 0
    while pos < len(compact):
        token = _VOCAL_TOKEN.match(compact, pos)
        if not token:
            return False
        pos = token.end()
    return True


def _protected(seg):
    return bool(seg.review_status == "frozen" or seg.source_gap_id
                or seg.edit_origin in ("user_edited", "user_requested")
                or (seg.translated_text and seg.edit_origin != "llm"))


def _nonverbal_cue(seg):
    return is_nonverbal(seg.text) and (not seg.corrected_text or is_nonverbal(seg.corrected_text))


def recheck_ignored_cues(segments):
    """Release dialogue hidden by an older classifier when reopening an editor project."""
    for seg in segments:
        if seg.review_status == "ignored" and not seg.is_reviewed_ignored and not _nonverbal_cue(seg):
            seg.review_status = "pending"


def clean_repeated_cues(segments, protected_ids=()):
    """Remove adjacent outro runs; retain one cue of a repeated single-kana loop."""
    catalog = load_phrase_catalog()
    kept = []
    i = 0
    while i < len(segments):
        first = segments[i]
        phrase = normalize(first.text)
        loop = _KANA_LOOP.fullmatch(phrase)
        if first.segment_id in protected_ids or _protected(first) or not (loop or catalog.matches(phrase)):
            kept.append(first)
            i += 1
            continue
        repeated_outro = None if loop else re.fullmatch(r"(.+?)\1+", phrase)
        internal_outro = repeated_outro and catalog.matches(repeated_outro[1])
        j = i + 1
        max_gap_ms = 3_000 if loop else 30_000
        while j < len(segments) and segments[j].start_time - segments[j - 1].end_time <= max_gap_ms:
            cue = segments[j]
            token = normalize(cue.text)
            if cue.segment_id in protected_ids or _protected(cue):
                break
            if loop:
                if len(token) < 6 or set(token) != {loop[1]}:
                    break
            elif token != phrase:
                break
            j += 1
        if loop or (j == i + 1 and not internal_outro):
            kept.append(first)
        i = j
    return kept


def classify_for_translation(segments, enabled, language, *, word_timed=False):
    for seg in segments:
        if seg.is_reviewed_ignored:
            continue
        if enabled and word_timed and seg.review_status != "ignored":
            continue
        if enabled and not _protected(seg) and _nonverbal_cue(seg):
            seg.review_status = "ignored"
            seg.translated_text = ""
            seg.translation_note = ""
            seg.translation_basis = seg.basis_text = seg.basis_text_hash = ""
            seg.translation_language = language
        elif seg.review_status == "ignored":
            seg.review_status = "pending"
