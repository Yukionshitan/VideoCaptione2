"""Boundary-only Japanese subtitle segmentation refiner.

Strictly preserves every ASR character from the input cues while repairing:
1. Ungrammatical width-cap chops (e.g. splitting a compound verb or stranding a
   trailing particle such as `テスト | し ようと思ってて。` or `だから | ね。`).
2. Overlong unpunctuated or multi-clause cues where Whisper absorbed multi-second
   pauses into the leading word of the next clause.
3. Suspected speaker transitions (marking them in audit events when uncertain
   rather than forcing arbitrary merges or text edits).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata
from typing import Any

from .asr_data import ASRDataSeg
from .hallucination_phrases import normalize

# v9: heal mid-word kanji compound chops (関|係, 反|応) and geminate adverb chops (ゆっく|り).
REFINER_VERSION = "ja-refiner-v9"

_TERMINAL_PUNCT = re.compile(r"(?:[。！？?!…]|\.{2,})$")
_COMMA_PUNCT = re.compile(r"[、，,]$")
_ANY_PUNCT = re.compile(r"[、。，．,.！？!?…]")
_PURE_PUNCT = re.compile(r"^[\s、。，．,.！？!?…・ー「」『』（）()\[\]【】]+$")

# Trailing ultra-short particles / sentence-final endings that cannot stand alone
# directly after a non-terminal cue at ~0ms gap.
_SHORT_TAIL_FRAGMENT = re.compile(
    r"^(?:ね|よ|よね|か|な|さ|わ|ぞ|ぜ|の|だ|です|ます|った|て|で|から|けど|けれど|じゃん)[。！？?!…]?$"
)

# Unconditional bound grammatical starts (cannot open a new cue immediately after a non-terminal cue).
_BOUND_FRAGMENT_START = re.compile(
    r"^(?:"
    r"を(?=\s|[ぁ-ゖァ-ヺ一-龥A-Za-z0-9]|$)"
    r"|(?:ます|ません|ました|でした|です|だろ|だろう|じゃない|でしょう|って|けど|けれど|のに|ので|ながら|たり)"
    r"|[っーゃゅょァィゥェォッャュョ]"
    r")"
)
# Case particles that only indicate an orphaned fragment when followed by whitespace/punctuation/end
# or directly by kanji/katakana (never hiragana content words like はいはい / はじめ / はぁ / はい行く).
_PARTICLE_FRAGMENT_START = re.compile(
    r"^(?:が|に|へ|は)(?=\s|[、。！？?!…]|$|[一-龥ァ-ヺ])"
)
# Chopped te-form auxiliaries (gated on non-complete previous clause).
_TE_FRAGMENT_START = re.compile(
    r"^て(?:\s|る(?:[、。！？?!\s]|$)|いる|いく|しまう|みる|みて|みた|おく|ある)"
)
# Chopped suru-verb continuations (only after non-complete clause stems like `テスト | しよう`).
_SURU_FRAGMENT_START = re.compile(
    r"^し\s*(?:よう|て|た|ない|ます|ま|てる)"
)

# Tokens that must NOT become the first word of the right half when splitting.
_FORBIDDEN_RIGHT_START = re.compile(
    r"^(?:"
    r"[、。，．,.！？!?…・っーゃゅょんァィゥェォッャュョン]"
    r"|(?:を|が|に|へ|の)(?=$|[ぁ-ゖァ-ヺ一-龥\s、。！？?!])"
    r"|は(?!い|は|あ)(?=$|[ぁ-ゖァ-ヺ一-龥\s、。])"
    r"|で(?!も|は)(?=$|[ぁ-ゖァ-ヺ一-龥\s、。])"
    r"|と(?!にかく|りあえず)(?=$|思|[ぁ-ゖ\s、。])"
    r"|も(?!っと|う)(?=$|\s|[、。])"
    r"|(?:さま|様|さん|ちゃん|くん|君|たち|達|ども)(?:[、。！？?!\s]|で|だ|に|を|が|は|も|と|の|$)"
    r"|(?:ございま|なさい|まし(?:た|て|ょう))"
    r"|(?:ね|よ|よね|か|さ|わ|ぞ|ぜ|ます|ません|ました|です|でした|だ|だろ|だろう|ない|った|って|て|し|けど|けれど|から|のに|ので|ながら|たり)(?:[。！？?!…]?$)"
    r")"
)
_FORBIDDEN_LEFT_END = re.compile(
    r"(?:この|その|あの|どの|こんな|そんな|あんな|どんな)$"
)
_BARE_DEGREE_ADVERB_END = re.compile(
    r"(?:めっちゃ|めちゃくちゃ|すごく|とても|非常に|本当に|ほんとに|ちょっと|もっと|ずっと|かなり|結構|けっこう|ちゃんと)$"
)

# Clause-ending verb/predicate or particle endings that make good split points
# BEFORE a content word when paired with a pause.
_PREDICATE_END = re.compile(r"(?:(?:です|ます)(?:ね|よ|よね|か)?|ません|ました|でした|ください|くださいませ|しろ|せよ|込め|落とせ|ない|だろ|だろう|だ)$")
_CONJUNCTIVE_END = re.compile(r"(?:の|が|けど|けれど|から|ので|のに|し|て|で|を|に)$")
_KATAKANA_ONLY = re.compile(r"^[ァ-ヺー]+$")
_ASCII_WORD = re.compile(r"^[A-Za-z0-9]+$")
_FOREIGN_SCRIPT_RE = re.compile(r"[\uac00-\ud7af\u0590-\u05ff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f]")
_STANDALONE_UTTERANCE = re.compile(
    r"^(?:あ[あぁーっ]*|い[いぃーっ]*|う[うぅーんーっ]*|え[えぇーっ]*|えいっ?|お[おぉーっ]*|おい|ん[んーっ]*|"
    r"は[はぁあーっ]*|はい(?:はい)*|はーい|ふ[ふぅうーんーっ]*|へ[へぇえーっ]*|ほら|まあ|いや|そう|"
    r"ね[えぇー]+|なぁ|なー|ちょっと|待って|もう|うわ[ぁあーっ]*|わ[ぁあーっ]+|きゃ[ぁあーっ]*|"
    r"行くな|やめて|だめ|すごい|最高|乾杯|了解|いいよ|いい|違う|本当|マジ|なるほど|"
    r"ありがとう|ごめん|すみません)[。！？?!…]*$"
)
_COMPLETE_CLAUSE_END = re.compile(
    r"(?:です|ます|ません|ました|でした|ください|くださいませ|わ|よ|ね|な|なぁ|なー|ねぇ|ねー|"
    r"よな|よね|わよ|わね|ぞ|ぜ|じゃん|かな|かも|でしょ|でしょう|ちゃう|ちゃった|"
    r"から|けど|けれど|のに|ので|だよ|だね|だわ|てる|てた|た|だ|ない|たい|ろう|よう)$"
)
_SINGLE_KANJI_RE = re.compile(r"^[一-龥々]$")
_KANJI_OR_KATA_END_RE = re.compile(r"[一-龥々ァ-ヺー]$")
_KANJI_ONLY_FRAGMENT_RE = re.compile(r"^[一-龥々]{2,4}$")
_RENYOKEI_SURU_FRAGMENT_RE = re.compile(r"^[一-龥々ァ-ヺ]{2,3}し$")
_INCOMPLETE_CASE_PARTICLE_END_RE = re.compile(r"[一-龥々ァ-ヺぁ-ゖー][をのがにへ]$")
_RENYOKEI_SURU_END_RE = re.compile(r"[一-龥々]{2,4}し$")
_MIDWORD_KANJI_LEFT_RE = re.compile(r"[ぁ-ゖ][一-龥々]$")
_MIDWORD_KANJI_RIGHT_RE = re.compile(r"^[一-龥々](?:です|ます|ない|な|だ|し|て|た|れ|る|が|を|に|は|で|の|と|も|か)")
_STANDALONE_SINGLE_KANJI = frozenset("私僕俺君誰何今前上下中外内方時日年皆気事物所訳為話見来行出手目口顔声心音人")
_MIDWORD_GEMINATE_LEFT_RE = re.compile(r"[ぁ-ゖ]っ[くかきこち]$")
_INTERJECTION_START_RE = re.compile(
    r"^(?:あ[、。！？?!\s]|え[、。！？?!\s]|う[、。！？?!\s]|お[、。！？?!\s]|はい[、。！？?!\s]|いや[、。！？?!\s])"
)


@dataclass(frozen=True)
class _TimedWord:
    text: str
    norm: str
    start_ms: int
    end_ms: int
    probability: float
    seg_index: int


def _extract_word_stream(metadata: list[dict[str, Any]]) -> list[_TimedWord]:
    stream: list[_TimedWord] = []
    for seg_index, item in enumerate(metadata or ()):
        for raw in item.get("words") or ():
            word_text = str(raw.get("word") or "")
            start, end = raw.get("start"), raw.get("end")
            if (
                not word_text
                or not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                or end < start
            ):
                continue
            # Strip leading whitespace Whisper attaches to tokens; preserve exact chars.
            cleaned = word_text.strip()
            if not cleaned:
                continue
            prob = raw.get("probability", 1.0)
            if not isinstance(prob, (int, float)) or not math.isfinite(prob):
                prob = 1.0
            stream.append(
                _TimedWord(
                    text=cleaned,
                    norm=normalize(cleaned),
                    start_ms=round(start * 1000),
                    end_ms=round(end * 1000),
                    probability=float(prob),
                    seg_index=seg_index,
                )
            )
    return stream


def _map_cues_to_words(
    segments: list[ASRDataSeg], stream: list[_TimedWord]
) -> list[tuple[ASRDataSeg, list[_TimedWord] | None]]:
    """Map each SRT cue sequentially to its exact contiguous slice in `stream`."""
    if not stream:
        return [(seg, None) for seg in segments]

    mapped: list[tuple[ASRDataSeg, list[_TimedWord] | None]] = []
    cursor = 0
    total = len(stream)

    for seg in segments:
        target = normalize(seg.text)
        if not target:
            mapped.append((seg, None))
            continue

        found_slice: list[_TimedWord] | None = None
        # Search forward from cursor within a reasonable time window.
        for start_idx in range(cursor, total):
            w0 = stream[start_idx]
            if w0.start_ms > seg.end_time + 600:
                break
            if w0.end_ms < seg.start_time - 600:
                continue
            acc = ""
            for end_idx in range(start_idx, total):
                w = stream[end_idx]
                if w.start_ms > seg.end_time + 600:
                    break
                acc += w.norm
                if acc == target:
                    # Also absorb immediately trailing pure-punctuation word if part of same cue
                    k = end_idx + 1
                    while k < total and not stream[k].norm and stream[k].end_ms <= seg.end_time + 200:
                        if stream[k].text in seg.text:
                            k += 1
                        else:
                            break
                    found_slice = stream[start_idx:k]
                    cursor = k
                    break
                if len(acc) > len(target) or not target.startswith(acc):
                    break
            if found_slice is not None:
                break
        mapped.append((seg, found_slice))
    return mapped


def _is_midword_chop(prev_text: str, cur_text: str) -> bool:
    """True when ASR chopped a katakana/ASCII word, 2-kanji compound, or geminate adverb mid-word."""
    p = prev_text.strip()
    c = cur_text.strip()
    if not p or not c:
        return False
    if (
        (re.search(r"[ァ-ヺー]$", p) and re.match(r"^[ァ-ヺー]", c))
        or (re.search(r"[A-Za-z0-9]$", p) and re.match(r"^[A-Za-z0-9]", c))
    ):
        return True
    if _MIDWORD_GEMINATE_LEFT_RE.search(p) and c.startswith("り"):
        return True
    if (
        _MIDWORD_KANJI_LEFT_RE.search(p)
        and p[-1] not in _STANDALONE_SINGLE_KANJI
        and _MIDWORD_KANJI_RIGHT_RE.match(c)
    ):
        return True
    return False


def _attached_tail(text: str) -> bool:
    return bool(re.fullmatch(r"(?:る(?:ので|の|から)?|か|ので|ね)[。！？?!…]?", text.strip()))


def _is_orphaned_fragment(
    prev: ASRDataSeg,
    cur: ASRDataSeg,
    *,
    prev_words: list[_TimedWord] | None = None,
    cur_words: list[_TimedWord] | None = None,
    max_chars: int = 30,
    group_len: int = 1,
    group_norm_len: int | None = None,
    group_start_ms: int | None = None,
) -> bool:
    gap_ms = cur.start_time - prev.end_time
    if gap_ms > 150:
        return False
    prev_text = prev.text.strip()
    cur_text = cur.text.strip()
    if not prev_text or not cur_text:
        return False
    same_segment = bool(prev_words and cur_words and prev_words[-1].seg_index == cur_words[0].seg_index)
    if (same_segment and cur.end_time - cur.start_time < 300 and prev_text == cur_text
            and len(normalize(cur_text)) >= 2 and prev_text.endswith(("?", "？"))):
        return True
    if _TERMINAL_PUNCT.search(prev_text):
        return False
    prev_norm = normalize(prev_text)
    cur_norm = normalize(cur_text)
    if not prev_norm or not cur_norm:
        return False
    # Never glue foreign-script glitches or repeated identical/single-kana moans together.
    if _FOREIGN_SCRIPT_RE.search(cur_text) or _FOREIGN_SCRIPT_RE.search(prev_text):
        return False
    if cur_norm == prev_norm:
        return False
    if len(set(cur_norm)) == 1 and set(prev_norm) == set(cur_norm):
        return False
    if same_segment and _attached_tail(cur_text) and cur.end_time - cur.start_time < 700:
        return True
    if _SHORT_TAIL_FRAGMENT.match(cur_text) and not cur_text.endswith(("?", "？")):
        return True
    if _BOUND_FRAGMENT_START.match(cur_text):
        return True
    # Protect standalone backchannels, reactions, questions, and utterances after a complete clause.
    if _STANDALONE_UTTERANCE.match(cur_text) or cur_text.endswith(("?", "？", "!", "！")):
        return False
    if _COMMA_PUNCT.search(prev_text) or _COMPLETE_CLAUSE_END.search(prev_norm):
        return False
    if _STANDALONE_UTTERANCE.match(prev_text):
        return False
    if _PARTICLE_FRAGMENT_START.match(cur_text):
        return True
    if _TE_FRAGMENT_START.match(cur_text):
        return True
    if _SURU_FRAGMENT_START.match(cur_text) and (
        re.search(r"[一-龥ァ-ヺーA-Za-z0-9]$", prev_text)
        or re.match(r"^し\s+", cur_text)
        or len(cur_norm) <= 4
    ):
        return True
    cur_dur = cur.end_time - cur.start_time
    # Heal mid-word Katakana/ASCII chops (e.g. `...さんとのコ` | `ラボ` -> `...コラボ`),
    # geminate adverb chops (`ゆっく` | `り動かして`), and split 2-Kanji compounds (`すごい反` | `応ですね`, `...は関` | `係ないしなあ`).
    if (
        (re.search(r"[ァ-ヺー]$", prev_text) and re.match(r"^[ァ-ヺー]", cur_text))
        or (re.search(r"[A-Za-z0-9]$", prev_text) and re.match(r"^[A-Za-z0-9]", cur_text))
    ) and len(cur_norm) <= 4:
        return True
    word_gap_ms = (
        (cur_words[0].start_ms - prev_words[-1].end_ms)
        if (prev_words and cur_words)
        else gap_ms
    )
    if word_gap_ms <= 150 and (
        (_MIDWORD_GEMINATE_LEFT_RE.search(prev_text) and cur_text.startswith("り"))
        or (
            _MIDWORD_KANJI_LEFT_RE.search(prev_text)
            and prev_text[-1] not in _STANDALONE_SINGLE_KANJI
            and _MIDWORD_KANJI_RIGHT_RE.match(cur_text)
        )
    ):
        return True
    if len(cur_norm) <= 3 and cur_dur < 500:
        return True

    # Evidence-gated P1-B fragment merges: capped consecutive merges, line length, and total duration.
    combined_norm_len = (group_norm_len if group_norm_len is not None else len(prev_norm)) + len(cur_norm)
    combined_dur_ms = cur.end_time - (group_start_ms if group_start_ms is not None else prev.start_time)
    if group_len >= 3 or combined_norm_len > max_chars or combined_dur_ms > 6000:
        return False
    # 1. Single-Kanji orphaned tail (e.g. 京都デベル | 京)
    if (
        len(cur_norm) == 1
        and _SINGLE_KANJI_RE.fullmatch(cur_norm)
        and word_gap_ms <= 800
        and cur_dur <= 1200
    ):
        return True
    if word_gap_ms > 150:
        return False
    # 2. Adjacent short robotic/announcement Kanji or ren'yōkei fragments (e.g. 処理 | 全中, 脳内麻薬 | 調整し)
    if (
        _KANJI_OR_KATA_END_RE.search(prev_text)
        and 2 <= len(prev_norm) <= 5
        and 2 <= len(cur_norm) <= 4
        and (_KANJI_ONLY_FRAGMENT_RE.fullmatch(cur_norm) or _RENYOKEI_SURU_FRAGMENT_RE.fullmatch(cur_norm))
    ):
        return True
    if _INTERJECTION_START_RE.match(cur_text):
        return False
    # 3. Incomplete case-particle end with contiguous continuation (e.g. 全脳を | 進行させます)
    if (
        _INCOMPLETE_CASE_PARTICLE_END_RE.search(prev_text)
        and len(prev_norm) <= 12
        and len(cur_norm) <= 12
    ):
        return True
    # 4. Suspended ren'yōkei suru-verb stem (e.g. 調整し | 全脳を...)
    if (
        _RENYOKEI_SURU_END_RE.search(prev_norm)
        and len(prev_norm) <= 10
        and len(cur_norm) <= 12
    ):
        return True
    return False


def _render_words(words: list[_TimedWord], clamp_leading_pause: bool = False) -> ASRDataSeg:
    text = "".join(w.text for w in words).strip()
    start_ms = words[0].start_ms
    end_ms = words[-1].end_ms
    # If the leading short word absorbed a long silent pause (>1.0s), trim the
    # cue start closer to the actual vocal onset while keeping >=350ms for the word.
    if clamp_leading_pause and len(words[0].norm) <= 2:
        w0_dur = words[0].end_ms - words[0].start_ms
        if w0_dur >= 1000:
            start_ms = max(words[0].start_ms, words[0].end_ms - 350)
    if end_ms <= start_ms:
        end_ms = max(words[-1].end_ms, start_ms + 100)
    return ASRDataSeg(text, start_ms, end_ms)


def _render_original_parts(source, parts):
    """Use word timestamps for timing and cut the original string at aligned offsets."""
    cues = []
    offset = 0
    for idx, (words, clamp) in enumerate(parts):
        target = "".join(w.norm for w in words)
        if idx == len(parts) - 1:
            end = len(source)
        else:
            end = offset
            while end < len(source) and normalize(source[offset:end]) != target:
                end += 1
            # Keep closing punctuation on the left and opening quotes on the right.
            while (end < len(source) and not normalize(source[end])
                   and unicodedata.category(source[end]) not in ("Ps", "Pi")):
                end += 1
        original_text = source[offset:end]
        if not original_text or normalize(original_text) != target:
            return []  # No unambiguous character boundary (e.g. inside a ligature).
        cue = _render_words(words, clamp_leading_pause=clamp)
        cue.text = original_text
        cues.append(cue)
        offset = end
    return cues


def _effective_pause_ms(prev_w: _TimedWord, next_w: _TimedWord) -> tuple[int, bool]:
    """Return (effective_pause_ms, absorbed_into_next_word)."""
    inter_gap = max(0, next_w.start_ms - prev_w.end_ms)
    # Faster-Whisper often stretches a 1-2 char clause-opening word backward across
    # preceding silence instead of leaving an inter-word gap.
    next_dur = next_w.end_ms - next_w.start_ms
    absorbed = 0
    if 1 <= len(next_w.norm) <= 2 and next_dur >= 950 and not _FORBIDDEN_RIGHT_START.match(next_w.text):
        absorbed = max(0, next_dur - 350)
    if absorbed > inter_gap:
        return absorbed, True
    return inter_gap, False


def _score_split(words: list[_TimedWord], k: int) -> tuple[float, int, bool] | None:
    """Score splitting `words` into `words[:k]` and `words[k:]`, or None if forbidden."""
    left_words = words[:k]
    right_words = words[k:]
    left_text = "".join(w.text for w in left_words).strip()
    right_text = "".join(w.text for w in right_words).strip()
    left_norm = normalize(left_text)
    right_norm = normalize(right_text)

    if not left_norm or not right_norm:
        return None

    prev_w = left_words[-1]
    next_w = right_words[0]

    # Never leave pure punctuation or break inside an atomic katakana/ASCII token without strong pause.
    if _PURE_PUNCT.match(next_w.text) or _FORBIDDEN_RIGHT_START.match(right_text):
        return None
    if _FORBIDDEN_LEFT_END.search(left_text):
        return None

    # Whisper's "words" can be just part of a Japanese word. A stretched
    # token is not a clause boundary after an honorific prefix, geminate sokuon, or before okurigana.
    if (re.search(r"(?:^|[、。，,！？!?])(?:お|ご)$", left_text)
            and re.match(r"[一-龥]", right_text)):
        return None
    if re.search(r"[一-龥]$", left_text) and re.match(r"[ぁ-ゖ]+(?:[、。，,.！？!?]|$)", right_text):
        return None
    if (
        (re.search(r"ッ$", left_text) and re.match(r"^[ァ-ヺ]", right_text))
        or (re.search(r"っ$", left_text) and re.match(r"^[ぁ-ゖ]", right_text))
    ):
        return None

    pause_ms, absorbed = _effective_pause_ms(prev_w, next_w)
    if (
        (re.search(r"[ァ-ヺー]$", left_text) and re.match(r"^[ァ-ヺー]", right_text))
        or (re.search(r"[A-Za-z0-9]$", left_text) and re.match(r"^[A-Za-z0-9]", right_text))
    ):
        left_k = re.search(r"[ァ-ヺー]+$", left_text)
        right_k = re.match(r"^[ァ-ヺー]+", right_text)
        short_kata_piece = bool(
            left_k and right_k and (len(left_k.group(0)) <= 2 or len(right_k.group(0)) <= 2)
        )
        if absorbed or pause_ms < 1200 or (short_kata_piece and pause_ms < 2000):
            return None

    if (
        _BARE_DEGREE_ADVERB_END.search(left_text)
        and not _TERMINAL_PUNCT.search(left_text)
        and not _COMMA_PUNCT.search(left_text)
    ):
        if (
            _BARE_DEGREE_ADVERB_END.fullmatch(left_norm)
            or absorbed
            or pause_ms < 2500
            or prev_w.seg_index == next_w.seg_index
        ):
            return None

    # Protect minimum side lengths unless left side is already a complete sentence.
    if len(right_norm) < 4:
        return None
    if len(left_norm) < 4 and not _TERMINAL_PUNCT.search(left_text):
        return None

    score = 0.0
    if _TERMINAL_PUNCT.search(left_text):
        score += 4.0
    elif _COMMA_PUNCT.search(left_text):
        score += 2.0
    elif _PREDICATE_END.search(left_norm):
        score += 2.4
    elif _CONJUNCTIVE_END.search(left_norm):
        # Ending in a bare case particle like `に`/`を` is weaker than `の`/`し`/`て`.
        score += 0.7 if left_norm[-1] in ("に", "を") else 1.4
    elif _KATAKANA_ONLY.match(prev_w.text) and not _KATAKANA_ONLY.match(next_w.text):
        score += 1.0

    if pause_ms >= 1500:
        score += 4.0
    elif pause_ms >= 1000:
        score += 2.6
    elif pause_ms >= 700:
        score += 1.6
    elif pause_ms >= 450:
        score += 0.6

    # True inter-word silence and Whisper segment boundaries are stronger evidence
    # than a single stretched word inside the same segment.
    if prev_w.seg_index != next_w.seg_index:
        score += 2.0
    if not absorbed and pause_ms >= 800:
        score += 0.5

    # Gentle preference for balanced halves when length exceeds target width.
    total_len = len(left_norm) + len(right_norm)
    if total_len > 0:
        balance = 1.0 - abs(len(left_norm) - len(right_norm)) / total_len
        score += 0.4 * balance

    return score, pause_ms, absorbed


class JapaneseSegmentRefiner:
    """Boundary-only Japanese cue refiner backed by Whisper word timestamps."""

    def __init__(
        self,
        *,
        max_chars: int = 30,
        overlong_ms: int = 9000,
        min_split_score: float = 2.5,
        speaker_pause_ms: int = 1500,
    ):
        self.max_chars = max_chars
        self.overlong_ms = overlong_ms
        self.min_split_score = min_split_score
        self.speaker_pause_ms = speaker_pause_ms

    def _split_words_recursive(
        self,
        words: list[_TimedWord],
        *,
        clamp_start: bool = False,
        depth: int = 0,
    ) -> tuple[list[tuple[list[_TimedWord], bool]], list[str]]:
        if not words or depth >= 6:
            return [(words, clamp_start)], []

        text = "".join(w.text for w in words).strip()
        norm_len = len(normalize(text))
        rendered = _render_words(words, clamp_leading_pause=clamp_start)
        dur_ms = rendered.end_time - rendered.start_time

        # Check whether this unit needs splitting:
        # 1) Over character width cap or overlong duration, OR
        # 2) Contains an explicit terminal-punct + large speaker-change pause inside.
        needs_width_or_dur = norm_len > self.max_chars or dur_ms >= self.overlong_ms
        best_k = None
        best_score = -1.0
        best_pause = 0
        best_absorbed = False
        has_speaker_break = False

        for k in range(1, len(words)):
            scored = _score_split(words, k)
            if scored is None:
                continue
            sc, pause_ms, absorbed = scored
            left_text = "".join(w.text for w in words[:k]).strip()
            is_speaker_break = bool(_TERMINAL_PUNCT.search(left_text)) and pause_ms >= self.speaker_pause_ms
            if is_speaker_break:
                has_speaker_break = True
            if not needs_width_or_dur and not is_speaker_break:
                continue
            if sc > best_score:
                best_score = sc
                best_k = k
                best_pause = pause_ms
                best_absorbed = absorbed

        flags: list[str] = []
        if best_k is None or best_score < self.min_split_score:
            if dur_ms >= self.overlong_ms or norm_len > self.max_chars + 8:
                flags.append("flagged_overlong_unsplit")
            return [(words, clamp_start)], flags

        if has_speaker_break and best_pause >= self.speaker_pause_ms:
            flags.append(f"split_speaker_or_pause_{best_pause}ms")
        else:
            flags.append(f"split_clause_score_{best_score:.1f}_pause_{best_pause}ms")

        left_parts, left_flags = self._split_words_recursive(words[:best_k], clamp_start=clamp_start, depth=depth + 1)
        right_parts, right_flags = self._split_words_recursive(
            words[best_k:], clamp_start=best_absorbed, depth=depth + 1
        )
        return left_parts + right_parts, flags + left_flags + right_flags

    def _reanchor_overlong_cue(
        self,
        cue: ASRDataSeg,
        words: list[_TimedWord],
    ) -> tuple[ASRDataSeg, str] | None:
        """Tighten an unsplit overlong cue whose Whisper DTW word timestamps span multi-second dead silence.

        Preserves 100% of `cue.text` while re-anchoring `[start_time, end_time]` onto the
        dominant contiguous word cluster when only minor fragments (<=3 chars, or <=4 chars
        with dominant cluster >=65% of text) were displaced across >=3s silence, or when a
        1-2 char edge word absorbed >=3s of silence.
        """
        if len(words) < 2:
            return None
        orig_start = cue.start_time
        orig_end = cue.end_time
        orig_dur = orig_end - orig_start
        max_gap = max(
            (max(0, words[i].start_ms - words[i - 1].end_ms) for i in range(1, len(words))),
            default=0,
        )
        has_stretched_internal = any(
            1 <= len(w.norm) <= 2 and (w.end_ms - w.start_ms) >= 3500
            for w in words[1:]
        )
        if orig_dur < 7000:
            return None
        if orig_dur < self.overlong_ms and max_gap < 3000:
            return None

        # Partition into contiguous clusters separated by >= 3000ms silence or a 1-2 char word
        # that absorbed >= 3500ms of preceding silence.
        clusters: list[list[_TimedWord]] = [[words[0]]]
        for w in words[1:]:
            inter_gap = w.start_ms - clusters[-1][-1].end_ms
            absorbed_stretch = 1 <= len(w.norm) <= 2 and (w.end_ms - w.start_ms) >= 3500
            if inter_gap >= 3000 or absorbed_stretch:
                clusters.append([w])
            else:
                clusters[-1].append(w)

        def _cluster_bounds(cl: list[_TimedWord]) -> tuple[int, int]:
            st = cl[0].start_ms
            en = cl[-1].end_ms
            if len(cl[0].norm) <= 2 and (cl[0].end_ms - cl[0].start_ms) >= 1500:
                st = max(cl[0].start_ms, cl[0].end_ms - 400)
            if len(cl[-1].norm) <= 2 and (cl[-1].end_ms - cl[-1].start_ms) >= 1500:
                en = min(cl[-1].end_ms, cl[-1].start_ms + 400)
            if en <= st:
                en = st + 350
            return st, en

        if len(clusters) > 1 and (max_gap >= 3000 or has_stretched_internal):
            total_chars = sum(len(w.norm) for w in words)
            if total_chars <= 0:
                return None
            scored_clusters = []
            for idx, cl in enumerate(clusters):
                cl_chars = sum(len(w.norm) for w in cl)
                mean_prob = sum(w.probability for w in cl) / max(1, len(cl))
                scored_clusters.append(((cl_chars, round(mean_prob, 2), idx), idx, cl_chars))
            _, dom_idx, dom_chars = max(scored_clusters, key=lambda x: x[0])
            other_chars = total_chars - dom_chars
            if not (other_chars <= 3 or (other_chars <= 4 and dom_chars / total_chars >= 0.65)):
                return None

            dom = clusters[dom_idx]
            dom_start, dom_end = _cluster_bounds(dom)
            lead_chars = sum(len(w.norm) for cl in clusters[:dom_idx] for w in cl)
            trail_chars = sum(len(w.norm) for cl in clusters[dom_idx + 1:] for w in cl)
            lead_pad = min(1200, lead_chars * 220) if lead_chars > 0 else 0
            trail_pad = min(1200, trail_chars * 220) if trail_chars > 0 else 0
            new_start = max(orig_start, dom_start - lead_pad)
            new_end = min(orig_end, dom_end + trail_pad)
            if new_end - new_start < 400:
                new_end = min(orig_end, new_start + 400)
            saved_ms = orig_dur - (new_end - new_start)
            if saved_ms >= 2000:
                tag = f"gap_{max_gap}ms" if max_gap >= 3000 else "stretched_internal"
                return (
                    ASRDataSeg(cue.text, new_start, new_end),
                    f"reanchor_intra_cue_{tag}_saved_{saved_ms}ms",
                )
            return None

        if orig_dur < self.overlong_ms:
            return None
        new_start = orig_start
        new_end = orig_end
        if len(words[0].norm) <= 2 and (words[0].end_ms - words[0].start_ms) >= 3000:
            new_start = max(orig_start, words[0].end_ms - 400)
        if len(words[-1].norm) <= 2 and (words[-1].end_ms - words[-1].start_ms) >= 3000:
            new_end = min(orig_end, words[-1].start_ms + 400)
        if new_end <= new_start:
            return None
        saved_ms = orig_dur - (new_end - new_start)
        if saved_ms >= 2000:
            return (
                ASRDataSeg(cue.text, new_start, new_end),
                f"reanchor_stretched_edge_saved_{saved_ms}ms",
            )
        return None

    def refine(
        self, segments: list[ASRDataSeg], metadata: list[dict[str, Any]]
    ) -> tuple[list[ASRDataSeg], list[dict[str, Any]]]:
        """Refine Japanese cue boundaries without altering any ASR character."""
        if not segments or not metadata:
            return list(segments), []

        stream = _extract_word_stream(metadata)
        if not stream:
            return list(segments), []

        mapped = _map_cues_to_words(segments, stream)
        events: list[dict[str, Any]] = []

        # Pass 1: group adjacent cues where a width-cap chop or tight incomplete fragment occurred.
        groups: list[list[tuple[ASRDataSeg, list[_TimedWord] | None]]] = []
        for seg, words in mapped:
            if (
                groups
                and groups[-1][-1][1] is not None
                and words is not None
                and _is_orphaned_fragment(
                    groups[-1][-1][0],
                    seg,
                    prev_words=groups[-1][-1][1],
                    cur_words=words,
                    max_chars=self.max_chars,
                    group_len=len(groups[-1]),
                    group_norm_len=sum(len(normalize(s.text)) for s, _ in groups[-1]),
                    group_start_ms=groups[-1][0][0].start_time,
                )
            ):
                groups[-1].append((seg, words))
            else:
                groups.append([(seg, words)])

        refined: list[ASRDataSeg] = []
        for group in groups:
            orig_cues = [seg for seg, _ in group]
            if any(words is None for _, words in group):
                refined.extend(orig_cues)
                continue

            combined_words = [w for _, words in group for w in (words or ())]
            original_text = "".join(c.text for c in orig_cues)
            if "".join(w.norm for w in combined_words) != normalize(original_text):
                refined.extend(orig_cues)
                continue

            parts, flags = self._split_words_recursive(combined_words, clamp_start=False)
            if len(group) == len(parts) == 1:
                cue = orig_cues[0]
                reanchored = self._reanchor_overlong_cue(cue, combined_words)
                if reanchored is not None:
                    new_cue, reason = reanchored
                    refined.append(new_cue)
                    events.append({
                        "action": "reanchor_overlong",
                        "reasons": [reason],
                        "before": [{"start_ms": cue.start_time, "end_ms": cue.end_time, "text": cue.text}],
                        "after": [{"start_ms": new_cue.start_time, "end_ms": new_cue.end_time, "text": new_cue.text}],
                    })
                else:
                    refined.append(cue)
                    if flags:
                        row = {"start_ms": cue.start_time, "end_ms": cue.end_time, "text": cue.text}
                        events.append({"action": flags[0], "before": [row], "after": [row.copy()]})
                continue

            attached = (len(group) > 1 and _attached_tail(orig_cues[-1].text)
                        and orig_cues[-1].end_time - orig_cues[-1].start_time < 700
                        and group[-2][1][-1].seg_index == group[-1][1][0].seg_index)
            if attached and len(parts) == 1 and len(normalize(original_text)) > self.max_chars:
                # Rebalance at an earlier safe boundary rather than restoring an orphan.
                cuts = []
                for k in range(1, len(combined_words)):
                    scored = _score_split(combined_words, k)
                    if not scored or scored[0] < .5:
                        continue
                    halves = (combined_words[:k], combined_words[k:])
                    if all(len("".join(w.norm for w in part)) <= self.max_chars
                           and part[-1].end_ms - part[0].start_ms >= 700 for part in halves):
                        cuts.append((scored[0], k))
                if cuts:
                    k = max(cuts)[1]
                    parts = [(combined_words[:k], False), (combined_words[k:], False)]
                    flags.append("rebalance_attached_tail")
            new_cues = _render_original_parts(original_text, parts)
            has_midword_chop = len(orig_cues) > 1 and any(
                _is_midword_chop(a.text, b.text)
                for a, b in zip(orig_cues, orig_cues[1:])
            )
            width_limit = max(self.max_chars, max(len(normalize(c.text)) for c in orig_cues)) + (
                4 if has_midword_chop or attached else 0
            )
            if not new_cues or (len(group) > 1 and any(len(normalize(c.text)) > width_limit for c in new_cues)):
                refined.extend(orig_cues)
                continue
            for idx_p, (part_words, _clamp) in enumerate(parts):
                reanchored = self._reanchor_overlong_cue(new_cues[idx_p], part_words)
                if reanchored is not None:
                    new_cues[idx_p], reason = reanchored
                    flags.append(reason)
            refined.extend(new_cues)
            events.append({
                "action": ("split_overlong" if len(group) == 1 else
                           "rebalance_fragment" if len(new_cues) > 1 else "merge_fragment"),
                "reasons": flags or ["healed_orphaned_fragment"],
                "before": [{"start_ms": c.start_time, "end_ms": c.end_time, "text": c.text} for c in orig_cues],
                "after": [{"start_ms": c.start_time, "end_ms": c.end_time, "text": c.text} for c in new_cues],
            })

        # Ensure non-overlapping monotonicity across output cues.
        aligned = []
        for cue in refined:
            if aligned and cue.start_time < aligned[-1].end_time:
                prev = aligned[-1]
                before = [{"text": s.text, "start_ms": s.start_time, "end_ms": s.end_time}
                          for s in (prev, cue)]
                if cue.end_time <= prev.end_time:
                    # A contained cue has no separately supported display interval.
                    # Keep both utterances in order over their common window.
                    cue = ASRDataSeg(prev.text + cue.text, prev.start_time, prev.end_time)
                    aligned.pop()
                else:
                    cue = ASRDataSeg(cue.text, prev.end_time, cue.end_time)
                after = [{"text": cue.text, "start_ms": cue.start_time, "end_ms": cue.end_time}]
                if cue.start_time == prev.end_time:
                    after.insert(0, before[0])
                events.append({"action": "resolve_overlap", "before": before, "after": after})
            aligned.append(cue)

        # Use only unoccupied time. Never cross a following speaker or guess the media end.
        for i in range(len(aligned) - 1):
            cue = aligned[i]
            new_end = min(cue.start_time + 700, aligned[i + 1].start_time)
            if cue.start_time < cue.end_time < new_end:
                aligned[i] = ASRDataSeg(cue.text, cue.start_time, new_end)
                events.append({
                    "action": "extend_short_display",
                    "before": [{"text": cue.text, "start_ms": cue.start_time, "end_ms": cue.end_time}],
                    "after": [{"text": cue.text, "start_ms": cue.start_time, "end_ms": new_end}],
                })

        # Final global text-preservation assertion (fail-safe fallback if ever violated).
        if "".join(c.text for c in aligned) != "".join(c.text for c in segments):
            return list(segments), []

        return aligned, events
