"""Read-only local clues shared by semantic inspection and audio routing."""
from bisect import bisect_left
from collections import defaultdict
from difflib import SequenceMatcher
import re
import unicodedata

from app.core.subtitle_processor.review_delivery import character_warnings
from app.core.subtitle_processor.translation_alignment import (
    _classify_proposed_correction_risk, _kanji_numeral_value,
)

_QUANTITY = re.compile(
    r"(?<![\d.])(\d{1,10}(?:,\d{3})*[千万億亿]?|[零〇一二三四五六七八九十百千万億两兩亿]{1,12})"
    r"\s*(日元|円|歳|岁|歲|回|次|秒|時間|小时|小時|人|%|公里|公斤|日後|日前|天前|天后|天後)"
)
_UNITS = {"日元": "円", "岁": "歳", "歲": "歳", "次": "回", "小时": "時間", "小時": "時間",
          "天前": "日前", "天后": "日後", "天後": "日後"}
_QUESTION = re.compile(r"(?:[?？]|(?:です|ます|なの|いい)か[。!！]?)$")
_OPEN = re.compile("いつ|何時|何人|何歳|どこ|どうして|なぜ|いくら|誰|どちら")
_ACK = re.compile(r"(?:はい|うん|ええ|いいえ|そうです)[。！!、]*")
_TEXT = {"已确认术语不一致", "疑似误译", "假名残留", "源语残留", "数量矛盾", "时间方向矛盾", "否定关系存疑",
         "跨行错位", "疑似重复译文", "译法不一致", "人名称呼不一致", "主客体存疑"}


def text_only(title):
    return set(title.split(" / ")) <= _TEXT


def _quantities(text):
    values = defaultdict(list)
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub("一人前|一人ひとり|二人三脚|一回り|一人一人", " ", normalized)
    for token, unit in _QUANTITY.findall(normalized):
        token = token.translate(str.maketrans("两兩亿", "二二億", ","))
        if token[0].isdigit():
            factor = {"千": 1000, "万": 10000, "億": 100000000}.get(token[-1], 1)
            value = int(token[:-1] if factor > 1 else token) * factor
        else:
            value = _kanji_numeral_value(token)
        if value is not None:
            values[_UNITS.get(unit, unit)].append(value)
    return dict(values)


def _plain(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text or ""))


def _lines(indices):
    return "、".join(str(i + 1) for i in indices[:6]) + (f" 等 {len(indices)} 行" if len(indices) > 6 else "")


def timing_evidence(rows, evidence):
    """Only credit the intersection with the current cue. Keep boundary conflicts separate."""
    live = {r.get("segment_id"): r for r in rows if r.get("review_status") != "ignored"}
    stretched, boundary = {}, {}
    for ev in evidence:
        sid = ev.segment_id
        if not sid or sid not in live or getattr(ev, "decision", "") in ("shadow_noise_suppressed", "shadow_confirmed_ok"):
            continue
        if not {"stretched_short_word", "overlong_word_duration"}.intersection(ev.reason_codes):
            continue
        row = live[sid]
        overlap = min(row["end_time"], ev.end_ms) - max(row["start_time"], ev.start_ms)
        span = ev.end_ms - ev.start_ms
        if overlap >= 3000:
            stretched[sid] = max(overlap, stretched.get(sid, 0))
        elif span >= 3000 and overlap >= 300 and overlap * 2 < span:
            boundary[sid] = (span, overlap)
    return stretched, boundary


def nearby_context(rows):
    """Bind questions and replies to their neighbours for incremental AI review."""
    active = [i for i, row in enumerate(rows) if row.get("review_status") != "ignored"]
    links = defaultdict(set)
    for i, j in zip(active, active[1:]):
        a, b = rows[i], rows[j]
        if not -300 <= b["start_time"] - a["end_time"] <= 4500:
            continue
        if (_QUESTION.search((a.get("original_subtitle") or "").strip())
                or _ACK.fullmatch((b.get("original_subtitle") or "").strip())):
            links[i].add(j)
            links[j].add(i)
    return links


def local_signals(rows, context, language):
    """Yield anchor, label, reason, severity and dependent rows. Never suggest edits."""
    active = [(i, (r.get("original_subtitle") or "").strip(), (r.get("translated_subtitle") or "").strip())
              for i, r in enumerate(rows) if r.get("review_status") != "ignored"]
    chinese = "中文" in language or language.lower().startswith("zh")
    repeated = defaultdict(lambda: defaultdict(list))
    amounts = {}
    for i, src, tr in active:
        row = rows[i]
        original = (row.get("original_asr_text") or "").strip()
        if (original and src and original != src and row.get("edit_origin") != "agent_reviewed"
                and row.get("review_status") != "reviewed"
                and (row.get("correction_decision") == "accepted" or row.get("edit_origin") == "user_edited")):
            risk = _classify_proposed_correction_risk(original, src, is_japanese=bool(re.search("[ぁ-ヿ]", original + src)))
            if risk and risk[1] == "high":
                yield i, "原文校正偏差", f"初识「{original[:65]}」→ 当前「{src[:65]}」。{risk[2]}，请对照原声。", True, ()
        if not src or not tr:
            continue
        if len(_plain(src)) >= 9 and len(_plain(tr)) >= 4:
            repeated[_plain(src)][_plain(tr)].append(i)
        if not chinese:
            continue
        left, right = amounts[i] = _quantities(src), _quantities(tr)
        for unit in sorted(left.keys() & right.keys()):
            if unit in ("秒", "時間") and re.search("半|分", src + tr):
                continue
            if len(left[unit]) == len(right[unit]) == 1 and left[unit] != right[unit]:
                yield i, "数量矛盾", f"同一单位「{unit}」原文为 {left[unit][0]}，译文为 {right[unit][0]}。", True, ()
        for before, after in (("日前", "日後"), ("日後", "日前")):
            if len(left.get(before, [])) == 1 and left[before] == right.get(after) and after not in left and before not in right:
                yield i, "时间方向矛盾", "相同天数在原文与译文中的前后方向相反。", True, ()
        if (re.search("なくていい|なくてもいい|ないでください|てはいけない|てはだめ|てはダメ", src)
                and re.search("必须|必須|务必|務必|一定要", tr)
                and not re.search("不必|不用|不要|不一定|不需要|并非|不是|没必要|必须不|必須不", tr)):
            yield i, "否定关系存疑", "原文含免除或禁止表达，译文含强制要求，请确认否定范围。", True, ()

    for versions in repeated.values():
        if 2 <= len(versions) <= 6 and any(SequenceMatcher(None, a, b).ratio() < .38 for a in versions for b in versions):
            indices = sorted(j for values in versions.values() for j in values)
            yield indices[0], "译法不一致", f"第 {_lines(indices)} 行原文相同，译法差异大，请结合场景核对。", False, indices

    for (i, a, ta), (j, b, tb) in zip(active, active[1:]):
        gap = rows[j]["start_time"] - rows[i]["end_time"]
        if not a or not b or not -300 <= gap <= 4500:
            continue
        if _QUESTION.search(a) and _OPEN.search(a) and _ACK.fullmatch(b):
            yield i, "问答衔接存疑", f"第 {i+1} 行为开放式提问，第 {j+1} 行仅有「{b}」。请核对是否漏听回答。", False, (j,)
        if (len(_plain(ta)) >= 6 and _plain(ta) == _plain(tb)
                and len(_plain(a)) >= 5 and len(_plain(b)) >= 5 and SequenceMatcher(None, a, b).ratio() < .35):
            yield j, "疑似重复译文", f"第 {i+1}、{j+1} 行原文不同，译文完全相同，请检查漏译或错位。", False, (i,)
        if i in amounts and j in amounts:
            aa, taq = amounts[i]
            bb, tbq = amounts[j]
            if aa and bb and aa != bb and aa == tbq and bb == taq:
                yield i, "跨行错位", f"第 {i+1}、{j+1} 行的数量信息在相邻译文中互换，请检查分行。", True, (j,)

    grouped = defaultdict(list)
    for idx, labels in character_warnings(dict(enumerate(rows)), context, language).items():
        for label in labels:
            grouped[label].append(idx)
    for label, indices in grouped.items():
        indices.sort()
        title = "人名称呼不一致" if "称呼不一" in label or "关系译法不一" in label else "姓名线索"
        yield indices[0], title, f"{label}。关联第 {_lines(indices)} 行，请对照人物和场景。", False, indices


def audio_observation(original, result):
    """An independent reading is evidence, never permission to replace a row."""
    source = _plain(original)
    if not source or not result.decode_succeeded:
        return ""
    usable = [c.text for c in result.candidates if not c.risky and _plain(c.text)]
    readings = [_plain(text) for text in usable]
    if not readings:
        return "千问未获得可靠对白，仍需试听"
    if source in readings:
        return "千问读法与原文一致，仍需核对语境或时间轴"
    other = readings[0]
    if len(other) >= len(source) + 5 and (source in other or re.search("[?？]", usable[0])):
        return "千问读到额外内容，请核对句内漏词、多人问答或邻句串入"
    return "千问读法与当前原文不同，请试听确认"


def _candidate_gap(item, timeline, starts, previous_ends, confirmed):
    """Unverified energy in long, otherwise quiet stretches is not enough to auto-decode."""
    if (item.source != "verifier" or item.row_index >= 0 or item.candidate_b_text
            or not 450 <= item.end_ms - item.start_ms <= 12000):
        return False
    pos = bisect_left(starts, item.end_ms)
    if pos and previous_ends[pos - 1] > item.start_ms:
        return False
    if confirmed:
        return True
    codes = set(getattr(item.raw_ref, "reason_codes", ()))
    if not codes.intersection(("gap_vad_blind_acoustic", "gap_inter_cue", "gap_intra_cue")):
        return False
    if codes.intersection(("relative_activity", "gap_intra_cue")):
        return True
    if pos == 0:
        return False
    prior = timeline[pos - 1]
    near_left = item.start_ms - prior["end_time"] <= 2000
    near_right = pos < len(starts) and starts[pos] - item.end_ms <= 2000
    question = _QUESTION.search((prior.get("original_subtitle") or "").strip())
    # Inter-cue windows already start/end next to cues by construction.
    # The verifier stores voiced_frame_ratio under vad_probability, not speech confidence.
    ratio = getattr(item.raw_ref, "vad_probability", None) or 0
    continuous = "gap_vad_blind_acoustic" in codes or ratio >= 2 / 3
    return bool(prior.get("review_status") != "ignored" and near_left and
                (question or continuous and near_right and timeline[pos].get("review_status") != "ignored"))


def plan_audio_checks(items, data, pending, advisories):
    """No selection fallback. Never expand the user's selection or decode a text-only issue."""
    from app.core.subtitle_processor.review_policy import (
        CATEGORY_MISSING, PRIORITY_HIGH, PRIORITY_LOW, has_relisten_evidence, relisten_skip_reason,
    )
    timeline = sorted(data.values(), key=lambda r: r["start_time"])
    starts = [r["start_time"] for r in timeline]
    previous_ends = []
    for row in timeline:
        previous_ends.append(max(previous_ends[-1] if previous_ends else 0, row["end_time"]))
    targets = {}
    gaps = {}
    for item in items:
        if item.is_dismissed or item.priority == PRIORITY_LOW or item.text_only_issue:
            continue
        advice = advisories.get(item.item_id, {})
        if advice.get("audio_listened") and (advice.get("action") != "needs_human"
                or advice.get("suggestion", {}).get("kind") in ("insert", "retime", "split")):
            continue
        if item.category == CATEGORY_MISSING:
            if _candidate_gap(item, timeline, starts, previous_ends, item.priority == PRIORITY_HIGH):
                gaps[(item.start_ms, item.end_ms)] = (-1, item.item_id, item.start_ms, item.end_ms, "")
            continue
        if item.source == "verifier" and getattr(item.raw_ref, "secondary_text", ""):
            continue
        indices = item.live_region_rows(data) if item.region_members else [item.row_index]
        for idx in indices:
            key = str(idx + 1)
            row = data.get(key)
            if not row or row.get("segment_id") in pending or idx in targets:
                continue
            if not item.region_members and item.segment_id and item.segment_id != row.get("segment_id"):
                continue
            if relisten_skip_reason(row, has_evidence=has_relisten_evidence(item, row)):
                continue
            targets[idx] = (idx, key, row["start_time"], row["end_time"], row.get("original_subtitle") or "")
    return sorted([*targets.values(), *gaps.values()], key=lambda t: t[2])


def audit_key(row, language):
    from app.core.subtitle_processor.semantic_review import row_stamp
    return f"heur-audit:{language}:{row.get('segment_id')}@{row_stamp(row)}"


def audit_alerts(data, answers, dismissed, language):
    from app.core.subtitle_processor.review_policy import CATEGORY_TRANSLATION, PRIORITY_HIGH, ReviewQueueItem
    for idx, row in enumerate(data.values()):
        if row.get("review_status") == "ignored":
            continue
        key = audit_key(row, language)
        if answers.get(key) == "missed":
            yield ReviewQueueItem(
                item_id=key, source="heuristic", category=CATEGORY_TRANSLATION, priority=PRIORITY_HIGH,
                title=f"第 {idx+1} 行 · 抽查发现问题", plain_reason="人工抽查标记，请核对原文和译文。",
                start_ms=row["start_time"], end_ms=row["end_time"], row_index=idx, segment_id=row.get("segment_id", ""),
                official_text=row.get("original_subtitle") or "", translated_text=row.get("translated_subtitle") or "",
                is_dismissed=key in dismissed, dismissal_key=key,
            )


def audit_sample(data, items, answers, language, evidence=(), limit=20):
    """Stable rotating stratified sample. Never count uninspected rows as correct."""
    from collections import deque
    from hashlib import sha256
    covered = {idx for item in items for idx in (item.row_index, *item.related_rows)}
    for it in items:
        if it.region_members:
            covered.update(it.live_region_rows(data, include_frozen=True))
    weak = {ev.segment_id for ev in evidence if getattr(ev, "suspect_type", "") == "weak_speech"}
    strata = defaultdict(list)
    for i, r in enumerate(data.values()):
        if i in covered or r.get("review_status") in ("ignored", "reviewed") or not r.get("segment_id"):
            continue
        if not r.get("translated_subtitle") or r.get("edit_origin") == "agent_reviewed":
            continue
        key = audit_key(r, language)
        if key in answers:
            continue
        src = r.get("original_subtitle") or ""
        if r["segment_id"] in weak:
            bucket = "弱语音"
        elif r.get("correction_decision") == "accepted" or r.get("corrected_text"):
            bucket = "校正行"
        elif re.search("[一-鿿]{2,4}(?:さん|様|君|ちゃん)", src):
            bucket = "人名称呼"
        elif len(_plain(src)) * 1000 > 6 * (r["end_time"] - r["start_time"]):
            bucket = "快速对白"
        elif r.get("cache_hit") or "cache" in (r.get("edit_origin") or ""):
            bucket = "缓存译文"
        else:
            bucket = "普通对白"
        strata[(bucket, i * 4 // len(data))].append((sha256(key.encode()).digest(), i))
    queues = deque((label, deque(sorted(group))) for (label, _), group in sorted(strata.items()))
    result = []
    while queues and len(result) < limit:
        label, group = queues.popleft()
        result.append((group.popleft()[1], label))
        if group:
            queues.append((label, group))
    return sorted(result)
