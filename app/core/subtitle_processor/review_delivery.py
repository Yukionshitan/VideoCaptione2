"""Read-only delivery diagnostics and validation for optional audio editing suggestions."""
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from functools import lru_cache
import re

from app.core.subtitle_processor.translation_alignment import japanese_text_reading


@lru_cache(maxsize=2048)
def _reading(name):
    return japanese_text_reading(name)


def name_groups(names):
    """Prefer a reviewable cluster over an automatic spelling or gender decision."""
    names = sorted({n for n in names if re.fullmatch(r"[\u3400-\u9fff]{2,5}", n)})
    readings = {n: _reading(n) for n in names}
    groups = []
    for a, b in combinations(names, 2):
        x, y = readings[a], readings[b]
        if x and y and (x == y or (a[-1] == b[-1] and SequenceMatcher(None, x, y).ratio() >= .65)):
            linked = {a, b}
            for group in list(groups):
                if linked.intersection(group):
                    linked.update(group)
                    groups.remove(group)
            groups.append(linked)
    return groups


def character_warnings(data, context, language):
    terms = {}
    if context and context.glossary_enabled:
        for entry in context.glossary_for_language(language):
            if entry.enabled and entry.status != "rejected" and "人名" in (entry.category or ""):
                for name in entry.source.split("/"):
                    terms[name.strip()] = entry.target
    hits = defaultdict(set)
    titles = defaultdict(lambda: defaultdict(set))
    relations = defaultdict(lambda: defaultdict(set))
    ages = defaultdict(lambda: defaultdict(set))
    active = [(i, r.get("original_subtitle") or "", r.get("translated_subtitle") or "")
              for i, r in enumerate(data.values()) if r.get("review_status") != "ignored"]
    # Discover names before counting. Day and time expressions can touch a surname
    # without a space (あの日沼田さん). Prefer an existing name after such a boundary.
    for index, src, _ in active:
        cleaned = re.sub(r"(?:あの|この|その)日|今日|昨日|明日|今朝|先日", " ", src)
        for name in re.findall(r"(?:^|[、。！？\sぁ-ん])([一-鿿]{2,4})(?=さん|様|ちゃん|君)", cleaned):
            terms.setdefault(name, name)
        for name, age in re.findall(r"(?:^|[、。！？\s])([一-鿿]{2,5})[、，, ]*(\d{1,2})歳", src):
            ages[age][name].add(index)
    for index, src, tr in active:
        for name, target in terms.items():
            if not name or name not in src:
                continue
            hits[name].add(index)
            if target and target in tr and "の" in src:
                # Compare the same named person's explicit relation across scenes.
                # Do not infer a speaker or gender from pronouns alone.
                source_roles = re.findall(re.escape(name) + r"(?:さん|君|様)?の(父親|母親|兄|弟|姉|妹|夫|妻)(?=[はがをにのとで、。]|$)", src)
                target_roles = re.findall(re.escape(target) + r"(?:先生|小姐|女士)?的(父亲|母亲|哥哥|弟弟|姐姐|妹妹|丈夫|妻子)", tr)
                if len(source_roles) == len(target_roles) == 1:
                    relations[(name, source_roles[0])][target_roles[0]].add(index)
            for title in ("先生", "小姐", "女士"):
                if target and target + title in tr:
                    titles[name][title].add(index)
    findings = defaultdict(list)
    def warn(indices, label):
        for idx in indices:
            findings[idx].append(label)
    for group in name_groups(hits):
        warn(set.union(*(hits[n] for n in group)), "疑似同名异写 · " + " / ".join(sorted(group)))
    for name, variants in titles.items():
        if "先生" in variants and len(variants) > 1:
            warn(set.union(*variants.values()), f"{name} 称呼不一 · " + " / ".join(sorted(variants)))
    for (name, role), variants in relations.items():
        if len(variants) > 1:
            warn(set.union(*variants.values()), f"{name}の{role} 关系译法不一 · " + " / ".join(sorted(variants)))
    for age, people in ages.items():
        if len(people) > 1:
            # Age alone is insufficient. Repeated self-introductions often
            # have a common character even if the name reading is ambiguous.
            for a, b in combinations(people, 2):
                if not (a[:2] == b[:2] or name_groups((a, b))
                        or len(a) >= 3 and len(b) >= 3 and a[1] == b[1]):
                    continue
                warn(people[a] | people[b], f"同为 {age} 岁的自我介绍，请核对姓名 · {a} / {b}")
    return findings


def timed_suggestion(entry, suggestion, rows):
    kind = suggestion.get("kind")
    cues = suggestion.get("cues")
    if kind not in ("split", "retime", "insert") or not isinstance(cues, list) or not 1 <= len(cues) <= 30:
        raise ValueError("无有效的时间轴建议")
    if kind == "split" and len(cues) < 2 or kind == "retime" and len(cues) != 1:
        raise ValueError("建议行数与操作不符")
    if kind == "insert":
        if entry.get("row_index") != -1 or entry.get("source") not in ("verifier", "verification_region"):
            raise ValueError("只能向未绑定字幕的区间补句")
        cursor, limit = entry["start_ms"], entry["end_ms"]
    else:
        cursor, limit = entry.get("row_start_ms"), entry.get("row_end_ms")
    if type(cursor) is not int or type(limit) is not int or cursor < 0:
        raise ValueError("建议未绑定有效时间轴")
    result = []
    for cue in cues:
        if not isinstance(cue, list) or len(cue) != 3:
            raise ValueError("建议格式有误")
        start, end, text = cue
        if (type(start) is not int or type(end) is not int or not cursor <= start < end <= limit
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("建议时间越界、重叠或缺少原文")
        if kind == "insert" and any(r["start_time"] < end and start < r["end_time"] for r in rows):
            raise ValueError("建议与当前字幕重叠，请逐行核查")
        result.append((start, end, text.strip()))
        cursor = end
    return result
