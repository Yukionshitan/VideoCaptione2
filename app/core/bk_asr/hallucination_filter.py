"""Evidence-based Whisper output checks with editable, serializable settings."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re

from .asr_data import ASRDataSeg
from .hallucination_phrases import has_garbled_unicode, load_phrase_catalog, looks_looping, normalize
from .hallucination_settings import HallucinationConfig

# v16: word-supported anomalous segments are kept for review instead of removed.
# Bumping this changes the ASR cache identity; FasterWhisperASR re-derives older
# entries from their raw evidence instead of decoding the audio again.
FILTER_VERSION = "whisper-evidence-v16"
REPEATED_PHRASE = re.compile(r"(.{3,60}?)\1+")
REPETITION_REASON = "repetition_with_anomalous_alignment"
CUE_PADDING_MS = 120
_KATA_TO_HIRA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})


def _phrase_confirmed(orig_norm: str, retry_norm: str, language: str = "", *, allow_substring=True) -> bool:
    if not orig_norm or not retry_norm:
        return False
    if orig_norm == retry_norm or (allow_substring and orig_norm in retry_norm):
        return True
    if SequenceMatcher(None, orig_norm, retry_norm, autojunk=False).ratio() >= 0.8:
        return True
    if (language or "").split("-")[0].lower() == "ja" and len(retry_norm) >= 3:
        orig_hira = orig_norm.translate(_KATA_TO_HIRA)
        retry_hira = retry_norm.translate(_KATA_TO_HIRA)
        if SequenceMatcher(None, orig_hira, retry_hira, autojunk=False).ratio() >= 0.8:
            return True
        length_ratio = min(len(orig_norm), len(retry_norm)) / max(len(orig_norm), len(retry_norm))
        if length_ratio >= 0.65:
            try:
                from . import asr_verifier
                asr_verifier._to_hiragana(orig_norm)
                if asr_verifier._KAKASI_CONVERTER is not None:
                    kana_sim = asr_verifier.compute_kana_similarity(orig_norm, retry_norm)
                    if kana_sim is not None and kana_sim >= 0.85:
                        return True
            except Exception:
                pass
    return False


@dataclass
class _RepeatWindow:
    decision: dict
    text: str
    offsets: list[int]
    word_times: list[tuple[int, int]]
    first_char: int
    after_char: int
    intact_occurrences: set[tuple[int, int]]


def _word_timing_score(duration):
    return max(0.0, 0.133 - duration) * 15 + max(0.0, duration - 2.0)


def _word_evidence(segment, config, language):
    words = [w for w in (segment.get("words") or []) if normalize(w.get("word", ""))][:8]
    timing_score, weak_words, japanese_long = 0.0, 0, False
    valid = bool(words)
    for word in words:
        if not all(key in word for key in ("start", "end", "probability")):
            valid = False
            break
        duration = word["end"] - word["start"]
        probability = word["probability"]
        if duration < 0 or not all(math.isfinite(v) for v in (duration, probability)):
            valid = False
            break
        weak_words += int(probability < config.low_probability)
        timing_score += _word_timing_score(duration)
        japanese_long |= (language == "ja" and len(normalize(word["word"])) == 1
                          and duration >= config.japanese_long_word_seconds)
    if not valid:
        timing_score, weak_words, japanese_long = 0.0, 0, False
    ratio = weak_words / len(words) if valid else 0.0
    return {"word_alignment_available": valid, "timing_score": round(timing_score, 4),
            "word_count": len(words) if valid else 0, "weak_word_count": weak_words,
            "low_probability_fraction": round(ratio, 4),
            "weak_word_confidence": valid and len(words) >= 3 and ratio >= config.weak_word_ratio,
            "japanese_long_word": japanese_long}


def _repeat_counts(metadata):
    counts = [1] * len(metadata)
    texts = [normalize(item.get("text", "")) for item in metadata]
    start = 0
    while start < len(metadata):
        end = start + 1
        while (end < len(metadata) and texts[start] and texts[end] == texts[start]
               and metadata[end]["start"] - metadata[end - 1]["end"] <= 3.0):
            end += 1
        for index in range(start, end):
            repeated = REPEATED_PHRASE.fullmatch(texts[index])
            internal = len(texts[index]) // len(repeated[1]) if repeated else 1
            counts[index] = max(end - start, internal)
        start = end
    return counts


def _word_alignment(item):
    tokens, times, span_times, offsets = [], [], [], [0]
    for word in item.get("words") or []:
        token = normalize(word.get("word", ""))
        start, end = word.get("start"), word.get("end")
        if not token:
            if (span_times
                    and all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                    and end >= start):
                punct_start, punct_end = round(start * 1000), round(end * 1000)
                if (punct_start >= span_times[-1][0]
                        and punct_start <= span_times[-1][1] + 500
                        and punct_end > span_times[-1][1]):
                    span_times[-1] = (span_times[-1][0], punct_end)
            continue
        if (not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                or end < start):
            return None
        ms_span = (round(start * 1000), round(end * 1000))
        tokens.append(token)
        times.append(ms_span)
        span_times.append(ms_span)
        offsets.append(offsets[-1] + len(token))
    text = "".join(tokens)
    if text and text == normalize(item.get("text", "")):
        return text, offsets, times, span_times
    return None


def _repeat_windows(metadata, config, catalog):
    minimum = math.ceil(config.repeat_min_count)
    min_short = max(5, minimum + 2)
    short_pattern = re.compile(r"(.{2})\1{" + str(min_short - 1) + r",}")
    long_pattern = re.compile(r"(.{3,60}?)\1{" + str(minimum - 1) + r",}")
    for index, item in enumerate(metadata):
        alignment = _word_alignment(item)
        if alignment is None:
            continue
        text, offsets, times, span_times = alignment
        # A decoder can emit hundreds of copies of one kana in a single
        # segment. The phrase detector below deliberately skips such matches.
        pure_loop = re.fullmatch(r"([ぁ-ゖァ-ヺ])\1{15,}", text)
        prefixed_loop = (not pure_loop and re.fullmatch(r"[ぁ-ゖァ-ヺ]([ぁ-ゖァ-ヺ])\1{63,}", text)
                         and (item.get("compression_ratio") or 0) > config.compression_ratio_threshold)
        if not config.known_only and (pure_loop or prefixed_loop) and len(times) >= 8:
            elapsed = times[-1][1] - times[0][0]
            short_words = sum(end - start <= 40 for start, end in times)
            collapsed = short_words * 2 >= len(times) or (prefixed_loop and short_words >= 2)
            if 0 < elapsed < len(text) * 50 and collapsed:
                decision = {
                    "start_ms": span_times[0][0], "end_ms": span_times[-1][1], "segment_index": index,
                    "text": item["text"], "decision": "kept",
                    "reason": "collapsed_kana_alignment" if pure_loop else "repetition_retry_unavailable",
                    "repair_candidate": True, "matched_cues": 0,
                    "evidence": {"single_kana_loop": bool(pure_loop), "prefixed_kana_loop": bool(prefixed_loop),
                                 "characters": len(text),
                                 "characters_per_second": round(len(text) * 1000 / elapsed, 2),
                                 "short_words": short_words, "aligned_words": len(times)},
                }
                yield _RepeatWindow(decision, text, offsets, span_times, 0, len(text), set())
                continue
        boundaries = {offset: i for i, offset in enumerate(offsets)}
        compression = item.get("compression_ratio") or 0
        next_start = 0
        for start in offsets[:-1]:
            if start < next_start:
                continue
            match = short_pattern.match(text, start)
            if not match or len(set(match[1])) < 2:
                match = long_pattern.match(text, start)
            if not match:
                continue
            phrase = match[1]
            if len(set(phrase)) < 2 or (config.known_only and not catalog.matches(phrase)):
                continue
            width = len(phrase)
            count = (match.end() - start) // width
            repeat_score = 0.5 * min(count - minimum + 1, 6)
            bonus = repeat_score + (0.5 if compression > config.compression_ratio_threshold else 0)
            anomalies = []
            intact = set()
            for offset in range(start, match.end(), width):
                first = boundaries.get(offset)
                after = boundaries.get(offset + width)
                if first is None or after is None:
                    continue
                durations = [(end - begin) / 1000 for begin, end in times[first:after]]
                collapsed = sum(duration <= 0.04 for duration in durations)
                timing_score = sum(_word_timing_score(duration) for duration in durations)
                if not collapsed and max(durations) < 3 and timing_score < config.anomaly_threshold:
                    intact.add((offset, offset + width))
                if collapsed < min(2, len(durations)) and max(durations) < 3:
                    continue
                if timing_score + bonus >= config.anomaly_threshold:
                    anomalies.append((offset, timing_score))
            if len(anomalies) < 2:
                continue

            first_char, score = anomalies[0]
            after_char = anomalies[-1][0] + width
            if catalog.matches(phrase) and match.end() in boundaries:
                first_char, after_char = start, match.end()
            remainder = text[after_char:]
            if after_char == match.end() and 0 < len(remainder) < width and phrase.startswith(remainder):
                after_char = len(text)
            start_ms = span_times[boundaries[first_char]][0]
            end_ms = span_times[boundaries[after_char] - 1][1]
            if end_ms <= start_ms:
                continue
            decision = {
                "start_ms": start_ms, "end_ms": end_ms, "segment_index": index,
                "text": item["text"], "decision": "kept", "reason": "repetition_retry_unavailable",
                "repair_candidate": True, "matched_cues": 0,
                "evidence": {
                    "repetition_count": count, "repetition_score": repeat_score,
                    "anomalous_repetitions": len(anomalies), "timing_score": round(score, 4),
                    "supplementary_score": bonus, "total_score": round(score + bonus, 4),
                    "compression_ratio": compression, "word_alignment_available": True,
                    "bad_word_timing": True, "known_phrase": catalog.matches(phrase),
                },
            }
            yield _RepeatWindow(decision, text, offsets, span_times, first_char, after_char, intact)
            next_start = match.end()


def _cue_overlap(cue, start_ms, end_ms):
    return min(cue.end_time, end_ms) - max(cue.start_time, start_ms)


def _cue_fits(cue, start_ms, end_ms):
    duration = cue.end_time - cue.start_time
    return (duration > 0
            and cue.start_time >= start_ms - CUE_PADDING_MS
            and cue.end_time <= end_ms + CUE_PADDING_MS
            and _cue_overlap(cue, start_ms, end_ms) >= duration * 0.75)


def _repeat_cue_parts(cue, window):
    """Map the cue to its timed occurrence and retain any words outside the loop."""
    text = normalize(cue.text)
    if not text or cue.end_time <= cue.start_time:
        return None
    candidates = []
    for match in re.finditer(r"(?=" + re.escape(text) + r")", window.text):
        start, end = match.start(), match.start() + len(text)
        first_word = bisect_right(window.offsets, start) - 1
        last_word = bisect_left(window.offsets, end) - 1
        begin, finish = window.word_times[first_word][0], window.word_times[last_word][1]
        if _cue_fits(cue, begin, finish):
            distance = abs(cue.start_time - begin) + abs(cue.end_time - finish)
            candidates.append((distance, start, end))
    if not candidates:
        if (text in window.text[window.first_char:window.after_char]
                and _cue_fits(cue, window.decision["start_ms"], window.decision["end_ms"])):
            return cue.start_time, cue.end_time, [], False
        return None
    _, start, end = min(candidates)
    if end <= window.first_char or start >= window.after_char:
        return None

    before = window.text[start:max(start, window.first_char)]
    after = window.text[min(end, window.after_char):end]
    if (before or after) and cue.translated_text:
        return None
    retained = []
    begin, finish = cue.start_time, cue.end_time
    if before:
        split = max((i for i in range(len(cue.text) + 1) if normalize(cue.text[:i]) == before), default=None)
        begin = window.decision["start_ms"]
        if split is None or begin <= cue.start_time:
            return None
        retained.append(ASRDataSeg(cue.text[:split].strip(), cue.start_time, begin))
    if after:
        split = min((i for i in range(len(cue.text) + 1) if normalize(cue.text[i:]) == after), default=None)
        finish = window.decision["end_ms"]
        if split is None or finish >= cue.end_time:
            return None
        suffix = cue.text[split:].lstrip(" \t\r\n、。，．,.！？!?…").rstrip()
        retained.append(ASRDataSeg(suffix, finish, cue.end_time))
    if begin < finish:
        return begin, finish, retained, (start, end) in window.intact_occurrences
    return None


def _repair_repetition(segments, window, retranscribe, catalog, language, independent_reading):
    decision = window.decision
    overlapping_indices = [
        index for index, cue in enumerate(segments)
        if _cue_overlap(cue, decision["start_ms"], decision["end_ms"]) > 0
    ]
    if not overlapping_indices:
        decision["repair_candidate"] = False
        decision["reason"] = "no_overlapping_cues"
        return segments, []
    mapped = {}
    for index in overlapping_indices:
        parts = _repeat_cue_parts(segments[index], window)
        if parts is not None:
            mapped[index] = parts
    if not mapped:
        decision["reason"] = "cue_mapping_mismatch"
        return segments, []

    start_ms = min(parts[0] for parts in mapped.values())
    end_ms = max(parts[1] for parts in mapped.values())
    clip_start_floor, clip_end_ceil = start_ms, end_ms
    for index, cue in enumerate(segments):
        if index in mapped:
            continue
        ov = _cue_overlap(cue, start_ms, end_ms)
        if ov <= 0:
            continue
        cue_dur = max(1, cue.end_time - cue.start_time)
        if ov <= 500 and ov * 4 < cue_dur and cue.start_time < start_ms and cue.end_time < end_ms:
            clip_start_floor = max(clip_start_floor, cue.end_time)
        elif ov <= 500 and ov * 4 < cue_dur and cue.start_time > start_ms and cue.end_time > end_ms:
            clip_end_ceil = min(clip_end_ceil, cue.start_time)
        else:
            decision["reason"] = "cue_mapping_mismatch"
            return segments, []
    if clip_start_floor >= clip_end_ceil:
        decision["reason"] = "cue_mapping_mismatch"
        return segments, []
    collapsed_kana = decision["evidence"].get("single_kana_loop", False)
    if retranscribe is None and not collapsed_kana:
        return segments, []

    # The callback returns absolute timestamps, including the surrounding audio.
    retry = retranscribe(start_ms, end_ms) if retranscribe is not None else []
    if retry is None:
        decision["reason"] = "repetition_retry_failed"
        return segments, []
    replacement = []
    for cue in sorted(retry, key=lambda cue: cue.start_time):
        overlap = _cue_overlap(cue, start_ms, end_ms)
        if overlap <= 0 or overlap * 2 < cue.end_time - cue.start_time or not normalize(cue.text):
            continue
        start = max(cue.start_time, clip_start_floor, replacement[-1].end_time if replacement else clip_start_floor)
        end = min(cue.end_time, clip_end_ceil)
        if start < end:
            replacement.append(ASRDataSeg(cue.text, start, end))
    retry_text = "".join(cue.text for cue in replacement)
    original = normalize(decision["text"])
    if looks_looping(retry_text):
        decision["reason"] = "repetition_retry_unconfirmed"
        decision["evidence"]["retry_text"] = retry_text
        return segments, []
    retry_norm = normalize(retry_text)
    if any(m.group() not in original for m in catalog.pattern.finditer(retry_norm)):
        decision["reason"] = "repetition_retry_introduced_phrase"
        decision["evidence"]["retry_text"] = retry_text
        return segments, []
    empty_known_repeat = not replacement and decision["evidence"].get("known_phrase", False)
    if not replacement and not collapsed_kana and not empty_known_repeat:
        decision["reason"] = "repetition_retry_unconfirmed"
        return segments, []

    # Replacing several cues needs support for the whole reading. A shared short
    # fragment in a longer independent transcript cannot justify dropping the rest.
    ja_repeat = (language or "").split("-")[0].lower() == "ja" and REPEATED_PHRASE.fullmatch(retry_norm)
    if independent_reading is not None or ja_repeat:
        reading = independent_reading(start_ms, end_ms) if independent_reading else None
        text = "".join(cue.text for cue in (reading or []) if _cue_overlap(cue, start_ms, end_ms) > 0)
        confirmed = reading is not None and not looks_looping(text) and (
            _phrase_confirmed(retry_norm, normalize(text), language, allow_substring=False)
            if replacement else not text.strip()
        )
        decision["evidence"].update(retry_text=retry_text, verification_confirmed=confirmed)
        if reading is not None:
            decision["evidence"].update(verification_engine="qwen", verification_text=text)
        if not confirmed:
            decision["reason"] = "repetition_retry_not_corroborated"
            return segments, []

    # A second pass can miss a genuine repetition between two alignment faults.
    # Keep the intact cue when the new transcript has no words at its time.
    mapped = {
        index: parts for index, parts in mapped.items()
        if empty_known_repeat or not parts[3] or any(_cue_overlap(segments[index], cue.start_time, cue.end_time) > 0
                               for cue in replacement)
    }
    if not mapped:
        decision["reason"] = "repetition_retry_unconfirmed"
        return segments, []
    decision.update(start_ms=start_ms, end_ms=end_ms,
                    decision="retranscribed" if replacement else "filtered",
                    reason="collapsed_kana_alignment" if collapsed_kana else REPETITION_REASON,
                    matched_cues=len(mapped),
                    replacement_cues=len(replacement))
    kept = [cue for i, cue in enumerate(segments) if i not in mapped]
    for _, _, retained, _ in mapped.values():
        kept.extend(retained)
    kept.extend(replacement)
    removed = [{**decision, "start_ms": segments[i].start_time, "end_ms": segments[i].end_time,
                "text": segments[i].text} for i in mapped]
    return sorted(kept, key=lambda cue: cue.start_time), removed


def filter_hallucinations(
    segments: list[ASRDataSeg], metadata: list[dict], config=None, *,
    language="", duration=None, catalog=None, decisions=None, retranscribe=None,
    verify_phrase=None, verification_sources=None, verify_repair=None,
) -> tuple[list[ASRDataSeg], list[dict]]:
    config = config if isinstance(config, HallucinationConfig) else HallucinationConfig(**(config or {}))
    if not config.enabled:
        return segments, []
    catalog = catalog or load_phrase_catalog(language)
    windows = list(_repeat_windows(metadata, config, catalog)) if config.supplementary_signals else []
    repeat_indices = {window.decision["segment_index"] for window in windows}
    repeats = _repeat_counts(metadata)
    evidence, candidates = [], []
    for index, item in enumerate(metadata):
        entry = _word_evidence(item, config, language)
        known, isolated_greeting = catalog.classify(item.get("text", ""))
        high_compression = (item.get("compression_ratio") or 0) > config.compression_ratio_threshold
        repeated = repeats[index] >= config.repeat_min_count
        bonus = (0.5 * (int(high_compression) + int(repeated))) if config.supplementary_signals else 0.0
        if config.japanese_timing_boost and entry["japanese_long_word"]:
            bonus += 1.0
        score = entry["timing_score"] + bonus
        # Supplementary cues can strengthen bad timing, never replace it.
        bad_timing = entry["word_alignment_available"] and entry["timing_score"] > 0 and score >= config.anomaly_threshold
        no_speech = item.get("no_speech_prob", 0) > 0.6
        low_logprob = item.get("avg_logprob", 0) < -1.0
        duration_sec = max(0.0, item["end"] - item["start"])
        abnormal_duration = duration_sec <= 0.25 or duration_sec >= 8.0
        in_scope = not config.known_only or known or isolated_greeting
        candidate = in_scope and bad_timing and (known or entry["weak_word_confidence"] or no_speech)
        if in_scope and isolated_greeting and (bad_timing or abnormal_duration):
            candidate = True
        entry.update({"known_phrase": known, "isolated_greeting": isolated_greeting,
                      "garbled_unicode": has_garbled_unicode(item.get("text", "")),
                      "compression_ratio": item.get("compression_ratio"),
                      "high_compression": high_compression, "repetition_count": repeats[index],
                      "repeated": repeated, "supplementary_score": bonus, "total_score": round(score, 4),
                      "bad_word_timing": bad_timing, "no_speech_probability": item.get("no_speech_prob"),
                      "average_log_probability": item.get("avg_logprob"), "no_speech": no_speech,
                      "low_logprob": low_logprob, "in_scope": in_scope})
        evidence.append(entry)
        candidates.append(candidate)

    rejected = []
    for index, (item, entry) in enumerate(zip(metadata, evidence)):
        if index in repeat_indices:
            continue
        start, end = item["start"], item["end"]
        left = max(0.0, start - (metadata[index - 1]["end"] if index else 0.0))
        last = index + 1 == len(metadata)
        right = max(0.0, (metadata[index + 1]["start"] if not last else duration) - end) if not last or duration is not None else None
        previous_bad = index > 0 and candidates[index - 1]
        next_bad = not last and candidates[index + 1]
        before = left >= config.gap_seconds or previous_bad
        after = last or (right is not None and right >= config.gap_seconds) or next_bad
        long_neighbor = (left >= config.long_gap_seconds and next_bad) or (
            right is not None and right >= config.long_gap_seconds and previous_bad)
        distance_to_end = max(0.0, duration - start) if duration is not None else None
        in_tail = distance_to_end is not None and distance_to_end <= config.tail_window_seconds
        tail_context = config.tail_relaxation and in_tail and (
            left >= config.tail_gap_seconds or (right is not None and right >= config.tail_gap_seconds)
            or previous_bad or next_bad)
        context = (before and after) or long_neighbor or tail_context
        entry.update({"gap_before_seconds": round(left, 4),
                      "gap_after_seconds": round(right, 4) if right is not None else None,
                      "gap_before_met": before, "gap_after_met": after,
                      "previous_candidate": previous_bad, "next_candidate": next_bad,
                      "long_gap_with_neighbor": long_neighbor, "at_sequence_end": last,
                      "distance_to_end_seconds": distance_to_end, "in_tail": in_tail,
                      "tail_context": tail_context, "audio_duration_seconds": duration})
        reason = None
        kept_override = None
        silent_decode = entry["in_scope"] and entry["no_speech"] and entry["low_logprob"]
        anomalous = candidates[index] and context
        strong_word_support = (
            not entry["known_phrase"]
            and not entry["weak_word_confidence"]
            and not entry["low_logprob"]
            and not entry["garbled_unicode"]
            and not entry["repeated"]
            and not entry["high_compression"]
            and entry["word_count"] >= 3
            and entry["low_probability_fraction"] < 0.25
            and entry["average_log_probability"] is not None
            and entry["average_log_probability"] > -0.55
            and (entry["no_speech_probability"] or 0.0) < 0.85
        )
        moderate_risk = config.supplementary_signals and context and (
            entry["no_speech"]
            or (entry["average_log_probability"] is not None and entry["average_log_probability"] < -0.45)
            or entry["weak_word_count"] >= 1
        )
        isolated_greeting = entry["isolated_greeting"]
        strong_known = entry["known_phrase"] and (
            entry["repetition_count"] >= 2 or (entry["bad_word_timing"] and left >= config.long_gap_seconds
                                               and right is not None and right >= config.long_gap_seconds)
        )
        verification_candidate = False
        unlisted_verification = False
        if isolated_greeting:
            # Legitimate greetings are common in dialogue; require isolation or independent verification.
            abnormal_duration = end - start <= 0.25 or end - start >= 8.0
            long_left = left >= 6.0
            long_right = right is not None and right >= 6.0
            isolated_both = long_left and long_right
            isolated_extreme = abnormal_duration and (long_left or long_right)
            isolated_chained = (previous_bad or next_bad) and (long_left or long_right)
            if (entry["in_scope"]
                    and (isolated_both or isolated_extreme or isolated_chained)
                    and (entry["bad_word_timing"] or abnormal_duration)):
                verification_candidate = True
            elif (entry["in_scope"] and config.supplementary_signals and context
                  and (entry["bad_word_timing"] or abnormal_duration or entry["low_logprob"]
                       or (entry["average_log_probability"] is not None
                           and entry["average_log_probability"] < -0.60
                           and entry["weak_word_count"] >= 1))):
                verification_candidate = True
            silent_decode = anomalous = False
        elif entry["known_phrase"] and (
            strong_known or silent_decode or anomalous or moderate_risk
            or (config.supplementary_signals and entry["bad_word_timing"]
                and (left >= config.long_gap_seconds
                     or (right is not None and right >= config.long_gap_seconds)
                     or previous_bad or next_bad))
        ):
            verification_candidate = True
        elif (not silent_decode and not anomalous and entry["in_scope"]
              and entry.get("garbled_unicode") and entry["bad_word_timing"]):
            if verify_phrase is not None:
                verification_candidate = True
                unlisted_verification = True
            elif not config.known_only and (context or entry["timing_score"] >= 6.0):
                reason = "garbled_unicode_hallucination"
        elif (not silent_decode and not anomalous and entry["in_scope"]
              and config.supplementary_signals and context
              and entry["bad_word_timing"] and entry["timing_score"] >= 10.0
              and entry["average_log_probability"] is not None
              and entry["average_log_probability"] <= -0.85
              and entry["low_probability_fraction"] >= 0.30):
            verification_candidate = True
            unlisted_verification = True
        elif not silent_decode and anomalous and strong_word_support:
            # Real dialogue with strong per-word confidence must not be silently deleted
            # solely due to borderline no_speech + timing anomaly; verify or hold for review.
            if verify_phrase is not None:
                verification_candidate = True
                unlisted_verification = True
            else:
                kept_override = "anomalous_with_word_support_kept_for_review"
                entry["held_for_review"] = True
            anomalous = False

        if verification_candidate:
            if unlisted_verification:
                entry["suspicious_unlisted_anomaly"] = True
            else:
                entry["suspicious_known_phrase"] = True
            if verify_phrase is not None:
                start_ms, end_ms = round(start * 1000), round(end * 1000)
                retry = verify_phrase(start_ms, end_ms)
                verifier = (verification_sources or {}).get((start_ms, end_ms))
                if verifier:
                    entry["verification_engine"] = verifier
                overlapping = [
                    cue for cue in (retry or [])
                    if cue.end_time > cue.start_time
                    and _cue_overlap(cue, start_ms, end_ms) > 0
                    and 2 * _cue_overlap(cue, start_ms, end_ms) >= min(end_ms - start_ms, cue.end_time - cue.start_time)
                ]
                retry_text = "".join(cue.text.strip() for cue in overlapping)
                if retry is None or looks_looping(retry_text):
                    if retry is not None:
                        entry["verification_text"] = retry_text
                        entry["verification_issue"] = "looping_reading"
                    kept_override = (
                        "suspicious_unlisted_retry_failed" if unlisted_verification
                        else "suspicious_known_phrase_retry_failed"
                    )
                else:
                    retry_norm = normalize(retry_text)
                    orig_norm = normalize(item.get("text", ""))
                    confirmed = _phrase_confirmed(orig_norm, retry_norm, language)
                    entry["verification_text"] = retry_text
                    entry["verification_confirmed"] = confirmed and verifier != "whisper"
                    if verifier == "whisper":
                        if confirmed:
                            kept_override = "phrase_repeated_by_whisper"
                        elif retry_norm:
                            kept_override = "whisper_retry_diverged"
                        else:
                            kept_override = "whisper_retry_empty_unconfirmed"
                    elif confirmed:
                        kept_override = "unlisted_phrase_verified_real" if unlisted_verification else "known_phrase_verified_real"
                    elif verifier == "qwen":
                        kept_override = "qwen_retry_diverged" if retry_norm else "qwen_retry_empty_unconfirmed"
                        if (
                            entry["known_phrase"]
                            and entry.get("in_tail")
                            and (entry.get("no_speech_probability") or 0.0) >= 0.80
                        ):
                            entry["tail_outro_high_priority"] = True
                    else:
                        reason = (
                            "unlisted_hallucination_unconfirmed_on_retry"
                            if unlisted_verification
                            else "known_phrase_unconfirmed_on_retry"
                        )
                        kept_override = None
            else:
                kept_override = (
                    "suspicious_unlisted_unverified"
                    if unlisted_verification
                    else "suspicious_known_phrase_unverified"
                )
        elif reason:
            pass
        elif silent_decode:
            reason = "no_speech_and_low_confidence"
        elif anomalous:
            reason = "weak_acoustics_with_anomalous_alignment_and_gaps"

        kept_reason = kept_override or (
            "outside_scope" if not entry["in_scope"] else
            "normal_alignment" if not entry["bad_word_timing"] else
            "insufficient_support" if not candidates[index] else "insufficient_context"
        )
        decision = {"start_ms": round(start * 1000), "end_ms": round(end * 1000),
                    "segment_index": index,
                    "text": item.get("text", ""), "decision": "filtered" if reason else "kept",
                    "reason": reason or kept_reason, "evidence": entry}
        if verification_candidate:
            decision["verification_candidate"] = True
        if decisions is not None and (reason or verification_candidate or kept_override == "anomalous_with_word_support_kept_for_review" or (config.diagnostics and (
                entry["known_phrase"] or entry["bad_word_timing"] or entry["weak_word_confidence"]
                or entry["no_speech"] or entry["repeated"] or entry["high_compression"]))):
            decisions.append(decision)
        if reason:
            rejected.append(decision)

    kept, removed = [], []
    rejected_texts = []
    for item in rejected:
        seg_idx = item["segment_index"]
        raw_item = metadata[seg_idx]
        next_start_ms = round(metadata[seg_idx + 1]["start"] * 1000) if seg_idx + 1 < len(metadata) else None
        rejected_texts.append((item, normalize(item["text"]), _word_alignment(raw_item), next_start_ms))

    def _matches_rejected(segment, item, raw_text, alignment, next_start_ms):
        text = normalize(segment.text)
        if not text or text not in raw_text:
            return False
        if _cue_fits(segment, item["start_ms"], item["end_ms"]):
            return True
        # Faster-Whisper-XXL SRT output can linger the final cue of a segment up to ~800ms
        # into trailing silence to satisfy minimum display duration.
        if (alignment is not None
                and raw_text.endswith(text)
                and segment.end_time > item["end_ms"] + CUE_PADDING_MS
                and segment.end_time <= item["end_ms"] + 800
                and (next_start_ms is None or segment.end_time <= next_start_ms)):
            _, offsets, _, span_times = alignment
            pos = len(raw_text) - len(text)
            first_word = bisect_right(offsets, pos) - 1
            if 0 <= first_word < len(span_times):
                word_start = span_times[first_word][0]
                if abs(segment.start_time - word_start) <= CUE_PADDING_MS:
                    return True
        return False

    for segment in segments:
        match = next((item for item, raw_text, alignment, next_start_ms in rejected_texts
                      if _matches_rejected(segment, item, raw_text, alignment, next_start_ms)), None)
        if match:
            removed.append({**match, "start_ms": segment.start_time, "end_ms": segment.end_time,
                            "text": segment.text})
        else:
            kept.append(segment)
    for item, raw_text, _, _ in rejected_texts:
        item["matched_cues"] = sum(row["segment_index"] == item["segment_index"] for row in removed)
        item["unmatched_cues"] = sum(
            _cue_overlap(cue, item["start_ms"], item["end_ms"]) > 0
            and bool(text := normalize(cue.text)) and text in raw_text for cue in kept
        )
        if not item["matched_cues"]:
            item["decision"] = "kept"
            item["reason"] = "cue_mapping_mismatch"
        elif item["unmatched_cues"]:
            item["decision"] = "partially_filtered"

    for window in windows:
        repair = retranscribe
        if repair is None and window.decision["evidence"].get("known_phrase"):
            repair = verify_phrase
        kept, replaced = _repair_repetition(
            kept, window, repair, catalog, language,
            verify_repair if retranscribe is not None else None,
        )
        removed.extend(replaced)
        if decisions is not None:
            decisions.append(window.decision)
    return kept, removed
