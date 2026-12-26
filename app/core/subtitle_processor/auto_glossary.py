"""Automatic recurring proper-noun & domain-term extraction for cross-batch translation consistency.

Design invariants:
1. Strictly advisory consistency reference: NEVER mutates `ProjectTranslationContext.verified_glossary()`
   and NEVER bypasses R5 phonetic correction checks.
2. Fast, deterministic local extraction (<5ms) + at most ONE cached LLM call per project.
3. Fail-safe: any network/LLM/parsing error gracefully degrades to an empty prompt block without
   blocking or slowing down translation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import hashlib
import json
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.utils.openai_compat import OpenAI

from app.config import CACHE_PATH
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.rate_limit import (
    FatalAPIError,
    LLMRequestRunner,
    RateLimitRegistry,
    classify_fatal_api_error,
    close_llm_client,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.segment_cache import normalize_provider_id
from app.core.subtitle_processor.translation_alignment import japanese_text_reading
from app.core.utils.cancellation import check_cancelled, current_cancel_event
from app.core.utils.json_repair import loads as repair_json_loads
from app.core.utils.logger import setup_logger

logger = setup_logger("auto_glossary")

AUTO_GLOSSARY_CACHE_VERSION = "auto-glossary-v8"
_CONFIRMED_GLOSSARY_LINE_RE = re.compile(r"^[\s\-*•・]*(.+?)(?:（([^）]+)）)?(?:\s*(?:->|→)\s*\S+)?$")
_PERSON_NOTE_RE = re.compile(r"人名|角色|人物|姓名|称呼")
_SUGGESTED_SECTION_RE = re.compile(r"全片高频|统一参考")
_KATA_TO_HIRA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_KANA_RE = re.compile(r"[ぁ-ゖァ-ヺ]")
_KANJI_ONLY_RE = re.compile(r"^[一-龥々]+$")
_ZH_TARGET_RE = re.compile(r"中文|汉语|漢語|Chinese|^zh(?:$|[-_])", re.I)
_ZH_TRAD_RE = re.compile(r"繁體|繁体|Traditional|zh[-_](?:tw|hk|hant)", re.I)
_ZH_CN_NAME_MAP = str.maketrans({
    "黒": "黑", "広": "广", "沢": "泽", "澤": "泽", "島": "岛", "斉": "齐", "斎": "斋",
    "辺": "边", "邉": "边", "櫻": "樱", "桜": "樱", "龍": "龙", "竜": "龙", "濱": "滨",
    "國": "国", "廣": "广", "東": "东", "馬": "马", "鳥": "鸟", "鶴": "鹤", "亀": "龟",
    "滝": "泷", "瀧": "泷", "関": "关", "鈴": "铃", "愛": "爱", "優": "优", "結": "结",
    "絵": "绘", "亜": "亚", "実": "实", "恵": "惠", "穂": "穗", "陽": "阳", "葉": "叶",
    "華": "华", "麗": "丽", "綾": "绫", "紗": "纱", "織": "织", "遙": "遥", "誠": "诚",
    "豊": "丰", "輝": "辉", "駿": "骏", "蓮": "莲", "楓": "枫", "蘭": "兰", "脳": "脑",
})

_SINGLE_NAME_RE = re.compile(
    r"(?:名前は[「『]?([一-龥])(?=です|だよ|と申し|[」』。、！？?!\s]|$)"
    r"|(?:^|[「『、。！？!?\s]|私を|僕を|俺を|あの子を)([一-龥])(?=って呼んで|ちゃん|くん))"
)
_CALL_QUESTION = re.compile(r"呼び合|何て呼|なんて呼|どう呼|お名前は")
_CALL_ANSWER = re.compile(r"^(?:私は|僕は|俺は)?[「『]?([一-龥])[」』]?(?:です)?[。？！?!]*$")
_NAME_HINT = "单字人名候选，仅在称呼语境参考，保留普通词义"


_HONORIFIC_NAME_RE = re.compile(
    r"(?<![ぁ-ゖァ-ヺー一-龥々])([ぁ-ゖァ-ヺー一-龥々]{2,8})(?:ちゃん|くん|君|さん|様|さま|先生|先輩|店長|社長|部長)"
)
_KATAKANA_TERM_RE = re.compile(r"[ァ-ヺー]{2,12}")
_HONORIFIC_O_NOUN_RE = re.compile(r"お([一-龥]{2})")
_KANJI_DOMAIN_RE = re.compile(r"(?<![一-龥々])([一-龥々]{2,4})(?![一-龥々])")
_COUNTER_PREFIX_RE = re.compile(r"[0-9０-９一二三四五六七八九十百千万何]$")
_KANJI_COUNTER_SUFFIXES = frozenset({"本目", "回目", "番目", "人目", "日目", "年目", "週目", "ヶ月", "か月", "時間"})
_KANJI_TRUNCATED_OKURIGANA_RE = re.compile(r"^(?:[いくけろっ]|き(?![っ])|かっ|る|り|れ)")
_SURNAME_OKURIGANA_TAIL_RE = re.compile(r"^(?:[いえくけろっ]|き(?![っ])|かっ|る|り|れ|すぎ|そう|っぽ|だっ|ない|ちゃ)")
_KANJI_CHAR_RE = re.compile(r"[一-龥々]")
_SHORT_MOAN_KANA_KEYS = frozenset({
    "あい", "あう", "あえ", "いう", "うえ", "おい", "おう", "うん", "えい", "えう", "はい", "ふう", "へい",
})
_SURNAME_NON_GIVEN_PREFIXES = (
    "様", "君", "先生", "先輩", "店長", "社長", "部長", "殿", "氏", "達", "等",
    "家", "邸", "店", "社", "側", "中", "前", "後", "上", "下", "内", "外",
    "部", "課", "室", "駅", "市", "区", "町", "村", "県", "道", "都", "府", "国",
    "組", "団", "会", "党", "派", "軍", "隊", "班", "号", "番", "回", "度",
    "風", "系", "流", "式", "用", "製", "向け", "化", "旅館", "病院", "医院",
    "高校", "大学", "中学", "小学", "学校", "会社", "銀行", "商事", "事務所",
)

_GENERIC_NAME_STEMS = frozenset({
    "お客", "おきゃく", "お姉", "おねえ", "お兄", "おにい", "お母", "おかあ", "お父", "おとう",
    "おばあ", "おじい", "おじ", "お嬢", "おじょう", "ご主人", "ごしゅじん", "お主人", "おしゅじん", "奥", "おく", "旦那", "だんな",
    "皆", "みな", "みんな", "お前", "おまえ", "あなた", "わたし", "私", "自分", "じぶん",
    "本当", "ほんとう", "大丈夫", "だいじょうぶ", "そんな", "こんな", "あんな", "どんな",
    "誰", "だれ", "何", "なに", "なん", "店員", "てんいん", "会社", "かいしゃ", "先生", "せんせい",
    "店長", "てんちょう", "先輩", "せんぱい", "社長", "しゃちょう", "部長", "ぶちょう", "上司", "じょうし",
    "友達", "ともだち", "彼女", "かのじょ", "彼氏", "かれし", "子供", "こども", "娘", "むすめ", "息子", "むすこ",
    "女の子", "男の子", "お巡り", "お医者", "お隣", "お宅", "そちら", "こちら", "あちら",
    "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "いま", "今", "今日", "明日", "昨日",
    "お疲れ", "おつかれ", "疲れ", "つかれ", "お帰り", "おかえり", "ご苦労", "ごくろう", "ご馳走", "ごちそう",
    "お待たせ", "おまたせ", "お邪魔", "おじゃま", "お世話", "おせわ",
    "たく", "すごくたく", "こっち向", "おっ", "びん", "プロデューサー", "マネージャー", "カメラマン",
    "はい", "おい", "ほら", "ちょっと", "やば", "やばい", "だめ", "いく", "いっ",
    "あっ", "うん", "うっ", "ええ", "おお", "ねえ", "なあ",
})

_GENERIC_KATAKANA = frozenset({
    "ホント", "ホンマ", "マジ", "ヤバ", "ヤバイ", "ダメ", "スゴイ", "カワイイ", "キモチ", "キモイ",
    "エロ", "エロい", "エッチ", "キス", "セックス", "トイレ", "スマホ", "テレビ", "ホテル", "カメラ",
    "ベッド", "ベット", "ソファ", "テーブル", "イス", "ドア", "ガラス", "パンツ", "シャツ", "スカート",
    "ドレス", "ブーツ", "バッグ", "グラス", "カップ", "ビール", "ワイン", "ドリンク", "メニュー", "ランチ",
    "ディナー", "サービス", "チェック", "スタート", "ストップ", "クリア", "レベル", "タイプ", "サイズ",
    "イメージ", "タイミング", "テンション", "ポイント", "バランス", "パターン", "チャンス", "リズム",
    "スタイル", "カップル", "メッセージ", "プレゼント", "アルバイト", "バイト", "マスター", "オーナー",
    "スタッフ", "キャスト", "デート", "ラブ", "ゲーム", "テスト", "コース", "プラン", "ルール",
    "リスト", "セット", "アップ", "ダウン", "カット", "バック", "サイド", "トップ", "ベスト", "ラスト",
    "ネクスト", "ファースト", "セカンド", "ピンク", "ブラック", "ホワイト", "ブルー", "レッド", "ゴールド",
    "シルバー", "スペシャル", "オリジナル", "ノーマル", "シンプル", "リアル", "スーパー", "ハイパー",
    "オーケー", "オッケー", "バイバイ", "ハロー", "サンキュー", "ソーリー", "イエス", "ノー",
    "メモ", "ノート", "ペン", "メール", "ライン", "チャット", "ネット", "サイト", "ページ", "アプリ",
    "ビデオ", "ムービー", "ドラマ", "アニメ", "マンガ", "コミック", "ミュージック", "ソング", "ダンス",
    "パーティー", "イベント", "ライブ", "ショー", "ステージ", "フロア", "ルーム", "ショップ", "ストア",
    "バー", "クラブ", "ラウンジ", "オフィス", "ビル", "マンション", "アパート", "タクシー", "バス",
    "トレイン", "バイク", "カー", "カード", "マネー", "キャッシュ", "クレジット", "チケット", "クーポン",
    "クーポン", "レシート", "オーダー", "キャンセル", "チェンジ", "チャージ", "チップ", "ボーナス",
    "マナー", "トラブル", "ミス", "エラー", "ショック", "ストレス", "リラックス", "マッサージ", "オイル",
    "クリーム", "ローション", "タオル", "シャワー", "バスルーム", "トイレ", "ミラー", "ライト", "エアコン",
    "スロー", "スピード", "パワー", "エネルギー", "ハート", "ボディ", "フェイス", "ヘア", "メイク",
    "ネイル", "ピアス", "リング", "ネックレス", "イヤリング", "アクセサリー", "ファッション", "ブランド",
    "モデル", "タレント", "アイドル", "ファン", "カメラマン", "マネージャー", "プロデューサー", "ディレクター",
    "インタビュー", "アンケート", "スケジュール", "カレンダー", "プロフィール", "エピソード", "シーン",
    "セリフ", "タイトル", "テーマ", "ジャンル", "シリーズ", "バージョン", "シーズン", "チャプター",
    "アッ", "アン", "アァ", "ウッ", "ウン", "エッ", "オッ", "ハァ", "ハッ", "フゥ", "フッ", "ンッ",
    "イク", "イッ", "イっちゃう", "ダメー", "ヤダー", "イヤ", "ヤダ", "モウ", "チョット", "マッテ",
    "スゴ", "ヤバ", "キモ", "マジ", "ガチ", "ホント", "チョー", "メチャ", "めっちゃ",
    "チンポ", "チンコ", "チンプ", "マンコ", "ケツマンコ", "ケツ", "チクビ", "ベロ", "メス",
    "クソ", "バカ", "ギャル", "キャラ", "マスク", "マイク", "レンタル", "ポーズ", "イエロー",
    "ガチガチ", "カチカチ", "シュッ", "エナジー", "ウエスト", "タバコ", "ブルー",
})

_GENERIC_O_NOUNS = frozenset({
    "お願い", "お疲れ", "お帰り", "お待ち", "お待た", "お客様", "お姉様", "お兄様", "お母様", "お父様",
    "お名前", "お仕事", "お店", "お酒", "お茶", "お金", "お話", "お電話", "お時間", "お天気", "お元気",
    "お食事", "お料理", "お掃除", "お洗濯", "お買い物", "お出かけ", "お休み", "お祝い", "お土産", "お礼",
    "お詫び", "お返事", "お手伝", "お手数", "お世話", "お邪魔", "お気持", "お身体", "お大事", "お幸せ",
    "お似合", "お気に", "お楽し", "お好き", "お上手", "お綺麗", "お可愛", "お優し", "お忙し", "お詳し",
    "お近く", "お遠く", "お隣", "お宅", "お部屋", "お風呂", "お布団", "お化粧", "お洋服", "お着替",
    "お尻", "お腹", "お胸", "お顔", "お口", "お目", "お手", "お足", "お声", "お肌", "お肉", "お水", "お湯",
})


_GENERIC_KANJI_NOUNS = frozenset({
    "本当", "大丈夫", "自分", "今日", "明日", "昨日", "時間", "人間", "仕事", "会社",
    "気持", "気持ち", "一緒", "普通", "全部", "最初", "最後", "絶対", "無理", "意味",
    "理由", "関係", "問題", "必要", "可能", "状態", "状況", "確認", "開始", "終了",
    "完了", "準備", "説明", "連絡", "相談", "約束", "記憶", "世界", "日本", "東京",
    "学校", "先生", "友達", "家族", "彼女", "彼氏", "名前", "言葉", "電話", "写真",
    "動画", "映画", "音楽", "料理", "部屋", "風呂", "布団", "身体", "今回", "前回",
    "次回", "非常", "最高", "大変", "失礼", "我慢", "安心", "心配", "元気", "気分",
    "以上", "以下", "以外", "以内", "途中", "最近", "今度", "毎日", "毎回", "全然",
    "突然", "一応", "結構", "特別", "直接", "自然", "当然", "実際", "反対", "賛成",
    "成功", "失敗", "注意", "危険", "安全", "秘密", "命令", "処理", "起動", "対象",
    "不要", "警告", "抵抗", "進行", "調整", "削除", "導入", "予定", "新規", "管理",
    "思考", "表情", "天才", "態度", "永久", "簡易", "強制", "生成", "漫画", "主人",
    "ご主人", "本日", "遺憾", "出勤", "出禁", "品位", "敷居", "業者", "画面", "認証",
    "精度", "接客", "誇り", "常識", "規範", "自尊心", "羞恥心", "忠誠心", "頑固",
    "奉仕", "映像", "分泌", "執行", "麻薬", "全脳",
})


_EN_PROPER_PHRASE_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-zA-Z0-9]{1,}){0,2})\b")
_EN_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9]{2,8})\b")
_EN_GENERIC_WORDS = frozenset({
    "The", "This", "That", "These", "Those", "There", "Here", "What", "When", "Where",
    "Which", "Who", "Why", "How", "Yes", "Yeah", "Nope", "Okay", "Well", "Please",
    "Sorry", "Thanks", "Thank", "Hello", "Hey", "Wait", "Stop", "Come", "Look", "Listen",
    "Just", "Now", "Then", "Maybe", "Really", "Actually", "Because", "Before", "After",
    "While", "About", "Right", "Good", "Great", "Nice", "Fine", "Sure", "True", "False",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "June", "July", "August", "September",
    "October", "November", "December", "Today", "Tomorrow", "Yesterday", "Everyone",
    "Somebody", "Someone", "Nothing", "Everything", "Anything", "Something",
    "AND", "THE", "FOR", "NOT", "YOU", "ARE", "BUT", "ALL", "YES", "OKAY", "OMG", "WTF",
})


def _expand_odoriji(text: str) -> str:
    """Expand Japanese iteration mark 々 (e.g. 佐々木 -> 佐佐木) for Chinese targets."""
    s = str(text or "")
    while "々" in s:
        updated = re.sub(r"([一-龥])々", r"\1\1", s)
        if updated == s:
            break
        s = updated
    return s


def _to_zh_name(form: str, target_language: str) -> str:
    expanded = _expand_odoriji(form)
    if _ZH_TARGET_RE.search(target_language or "") and not _ZH_TRAD_RE.search(target_language or ""):
        return expanded.translate(_ZH_CN_NAME_MAP)
    return expanded


@dataclass(frozen=True)
class RecurringTerm:
    reading_key: str
    forms: Tuple[str, ...]
    category: str  # "person_name" | "katakana_term" | "domain_noun"
    count: int
    examples: Tuple[str, ...]
    related_variants: Tuple[Dict[str, Any], ...] = ()


@dataclass(frozen=True)
class AutoGlossaryResult:
    entries: List[Tuple[str, str, str]] = field(default_factory=list)
    prompt_block: str = ""
    status: str = "no_candidates"  # "ok" | "local_only" | "no_candidates" | "empty_result" | "failed"
    fingerprint: str = ""
    candidate_count: int = 0
    cache_hit: bool = False
    filtered_reasons: Dict[str, int] = field(default_factory=dict)


def _reading_key(text: str) -> str:
    return (text or "").strip().translate(_KATA_TO_HIRA).rstrip("ー")


def _clean_name_stem(raw: str) -> str:
    stem = (raw or "").strip().lstrip("ー")
    # Drop leading particles/conjunctions/pronouns accidentally captured before a short name
    stem = re.sub(
        r"^(?:私は|わたしは|僕は|俺は|今日は|昨日は|明日は|すごく|めっちゃ|って|でも|じゃ|もう|あの|この|その|まあ|ねえ|おい|あ|え|ん|の|は|が|を|に|で|と|も|や)+",
        "",
        stem,
    )
    return stem.strip()


def _collect_surname_variants(
    surname: str,
    lines: Sequence[str],
    *,
    max_variants: int = 6,
) -> Tuple[Dict[str, Any], ...]:
    """Recall surname-prefixed full-name candidates with readings and independent examples.

    Recall only: never auto-merges variants locally. Distinct people sharing a surname
    or surname + common noun are left for context-aware adjudication.
    """
    if not _KANJI_ONLY_RE.fullmatch(surname) or not (2 <= len(surname) <= 3):
        return ()
    pat = re.compile(rf"{re.escape(surname)}([一-龥々ァ-ヺ]{{1,3}})")
    counts: Counter = Counter()
    suffix_lens: Dict[str, int] = {}
    examples: Dict[str, List[str]] = defaultdict(list)
    for line in lines:
        for m in pat.finditer(line):
            tail = m.group(1)
            if not tail or any(tail.startswith(bad) for bad in _SURNAME_NON_GIVEN_PREFIXES):
                continue
            # Reject surname + truncated adjective/verb stem (e.g. 高橋遅えよ -> 高橋遅).
            after = line[m.end() : m.end() + 2]
            if after and _SURNAME_OKURIGANA_TAIL_RE.match(after):
                continue
            full = f"{surname}{tail}"
            if full in _GENERIC_NAME_STEMS or full in _GENERIC_KANJI_NOUNS:
                continue
            counts[full] += 1
            suffix_lens[full] = len(tail)
            bucket = examples[full]
            cleaned = line.strip()[:48]
            if cleaned and len(bucket) < 2 and cleaned not in bucket:
                bucket.append(cleaned)
    if not counts:
        return ()
    readings_by_form = {form: japanese_text_reading(form) for form in counts}
    forms_by_reading: Dict[str, List[str]] = defaultdict(list)
    for form, reading in readings_by_form.items():
        if reading:
            forms_by_reading[reading].append(form)
    variants = []
    for form, cnt in counts.most_common(max_variants):
        reading = readings_by_form[form]
        peers = [peer for peer in forms_by_reading.get(reading, ()) if peer != form]
        item: Dict[str, Any] = {
            "form": form,
            "reading": reading,
            "count": cnt,
            "examples": examples[form],
        }
        if peers:
            item["same_reading_peers"] = peers
        if suffix_lens.get(form, 0) == 1:
            item["single_char_suffix"] = True
        variants.append(item)
    return tuple(variants)


def _parse_confirmed_person_anchors(
    existing_prompt: str,
    name_counts: Counter,
    examples_by_key: Dict[str, List[str]],
    seen_keys: set[str],
) -> List[RecurringTerm]:
    """Extract explicitly confirmed person names from existing_prompt as read-only homophone anchors."""
    anchors: List[RecurringTerm] = []
    in_suggested_section = False
    for raw_line in (existing_prompt or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("【"):
            in_suggested_section = bool(_SUGGESTED_SECTION_RE.search(line))
            continue
        if in_suggested_section or line.startswith("#"):
            continue
        has_arrow = ("->" in line) or ("→" in line)
        match = _CONFIRMED_GLOSSARY_LINE_RE.match(line)
        if not match:
            continue
        raw_left = match.group(1).strip()
        # Manual and imported glossaries can put the category on either side of the arrow.
        meta_text = " ".join(re.findall(r"（([^）]+)）", line))
        is_person_entry = bool(_PERSON_NOTE_RE.search(meta_text))
        if not has_arrow and not is_person_entry:
            continue
        for raw_form in re.split(r"[/／、,，|]+", raw_left):
            form = raw_form.strip(" 「」『』()（）\"'")
            if not form or len(form) > 8:
                continue
            if len(form) == 1 and not (_KANJI_ONLY_RE.fullmatch(form)
                                       and (is_person_entry or name_counts.get(form))):
                continue
            rkey = _reading_key(form)
            if not rkey or rkey in seen_keys:
                continue
            if not is_person_entry and name_counts.get(rkey, 0) < 1:
                continue
            seen_keys.add(rkey)
            anchors.append(
                RecurringTerm(
                    reading_key=rkey,
                    forms=(form,),
                    category="person_name",
                    count=max(1, int(name_counts.get(rkey, 0))),
                    examples=tuple(examples_by_key.get(rkey, ())[:2]),
                )
            )
    return anchors


def extract_recurring_terms(
    texts: Sequence[str],
    *,
    existing_prompt: str = "",
    blocked_terms: Sequence[str] = (),
    do_not_translate_rules: Sequence[Any] = (),
    min_name_count: int = 2,
    min_katakana_count: int = 3,
    min_noun_count: int = 3,
    min_kanji_domain_count: int = 4,
    min_en_proper_count: int = 2,
    max_terms: int = 18,
) -> List[RecurringTerm]:
    """Extract recurring character names, katakana terms, domain nouns, and English proper nouns."""
    if not texts:
        return []

    from app.core.subtitle_processor.term_rules import find_dnt_spans, strip_dnt_spans

    dnt_list = list(do_not_translate_rules or ())
    cleaned_lines = [str(raw or "").strip() for raw in texts if str(raw or "").strip()]
    if not cleaned_lines:
        return []

    existing_norm = (existing_prompt or "").translate(_KATA_TO_HIRA)
    blocked_set = {str(b or "").strip() for b in (blocked_terms or ()) if str(b or "").strip()}
    blocked_hira = {b.translate(_KATA_TO_HIRA) for b in blocked_set}
    name_counts: Counter = Counter()
    kata_counts: Counter = Counter()
    noun_counts: Counter = Counter()
    kanji_domain_counts: Counter = Counter()
    en_proper_counts: Counter = Counter()
    forms_by_key: Dict[str, Counter] = defaultdict(Counter)
    examples_by_key: Dict[str, List[str]] = defaultdict(list)

    def _record_example(key: str, line: str) -> None:
        bucket = examples_by_key[key]
        cleaned = line.strip()
        if cleaned and len(bucket) < 2 and cleaned not in bucket:
            bucket.append(cleaned[:48])

    single_names = set()
    honorific_genders: Dict[str, set[str]] = defaultdict(set)
    embedded_name_hits: Counter = Counter()
    previous = ""
    for line in cleaned_lines:
        scan_line = strip_dnt_spans(line, dnt_list) if dnt_list else line
        names = [match.group(1) or match.group(2) for match in _SINGLE_NAME_RE.finditer(scan_line)]
        answer = _CALL_ANSWER.fullmatch(scan_line) if _CALL_QUESTION.search(previous) else None
        if answer:
            names.append(answer.group(1))
        previous = scan_line
        for name in names:
            if name in "私僕俺彼君父母姉兄妹弟娘子爺婆皆何誰様神犬猫":
                continue
            single_names.add(name)
            name_counts[name] += 1
            forms_by_key[name][name] += 1
            _record_example(name, line)
        # 1. Honorific-attached names (e.g. ユナちゃん / ゆなちゃん / 佐々木様 / 天神さん)
        # Track matched spans so step 2 does not double-count katakana names like タンナちゃん.
        name_spans_in_line: List[Tuple[int, int, str]] = []
        compact_line_len = len(re.sub(r"[\s、。,.!?！？…ー「」『』()（）]+", "", scan_line))
        for m in _HONORIFIC_NAME_RE.finditer(scan_line):
            stem = _clean_name_stem(m.group(1))
            if len(stem) < 2 or len(stem) > 5:
                continue
            rkey = _reading_key(stem)
            if not rkey or stem in _GENERIC_NAME_STEMS or rkey in _GENERIC_NAME_STEMS:
                continue
            if len(set(rkey)) == 1:  # e.g. ああちゃん / ええさん
                continue
            suffix = m.group(0)[len(m.group(1)):]
            if suffix in ("くん", "君"):
                honorific_genders[rkey].add("male")
            elif suffix == "ちゃん":
                honorific_genders[rkey].add("female")
            if compact_line_len >= len(m.group(0)) + 2:
                embedded_name_hits[rkey] += 1
            name_counts[rkey] += 1
            forms_by_key[rkey][stem] += 1
            name_spans_in_line.append((m.start(1), m.end(1), rkey))
            _record_example(rkey, line)

        # 2. Katakana terms (e.g. オリシャン / チェキ / コンシェルジュ / ユナ)
        for m in _KATAKANA_TERM_RE.finditer(scan_line):
            token = m.group(0).lstrip("ー")
            # Collapse only runaway trailing prolonged-sound marks (e.g. ダメーー -> ダメー), preserving genuine `ー`.
            token = re.sub(r"ー{2,}$", "ー", token)
            if len(token) < 2 or len(token) > 10:
                continue
            # Skip short katakana tails directly fused after Kanji (e.g. 満タン -> タン).
            if len(token) <= 2 and m.start() > 0 and _KANJI_CHAR_RE.fullmatch(scan_line[m.start() - 1]):
                continue
            if len(set(token)) == 1 or token in _GENERIC_KATAKANA or token.rstrip("ー") in _GENERIC_KATAKANA:
                continue
            rkey = _reading_key(token)
            if not rkey or rkey in _GENERIC_NAME_STEMS:
                continue
            if any(
                nrkey == rkey and m.start() < ne and m.end() > ns
                for ns, ne, nrkey in name_spans_in_line
            ):
                continue
            kata_counts[rkey] += 1
            forms_by_key[rkey][token] += 1
            _record_example(rkey, line)

        # 3. Honorific-prefix domain nouns (e.g. お給仕)
        for m in _HONORIFIC_O_NOUN_RE.finditer(scan_line):
            full = m.group(0)
            if full in _GENERIC_O_NOUNS or any(full.startswith(g) for g in _GENERIC_O_NOUNS):
                continue
            rkey = _reading_key(full)
            noun_counts[rkey] += 1
            forms_by_key[rkey][full] += 1
            _record_example(rkey, line)

        # 4. Standalone multi-Kanji domain candidates (e.g. 洗脳); compound occurrences counted after scan
        seen_in_line = set()
        for m in _KANJI_DOMAIN_RE.finditer(scan_line):
            token = m.group(1)
            if token in seen_in_line or len(set(token)) == 1:
                continue
            if token in _GENERIC_KANJI_NOUNS or token in _GENERIC_NAME_STEMS:
                continue
            # Filter digit-prefixed counters (e.g. 2本目 -> 本目) and truncated adjective/verb stems (大好き/頑張る/可愛い).
            if token in _KANJI_COUNTER_SUFFIXES and m.start() > 0 and _COUNTER_PREFIX_RE.search(scan_line[: m.start()]):
                continue
            after_tail = scan_line[m.end() : m.end() + 2]
            if after_tail and _KANJI_TRUNCATED_OKURIGANA_RE.match(after_tail):
                continue
            seen_in_line.add(token)
            kanji_domain_counts[token] += 1
            forms_by_key[token][token] += 1
            _record_example(token, line)

        # 5. English proper nouns / organizations / acronyms (e.g. Alice, Black Rose, SHIELD)
        seen_en_in_line = set()
        for m in _EN_PROPER_PHRASE_RE.finditer(scan_line):
            phrase = m.group(1).strip()
            if not phrase or phrase in _EN_GENERIC_WORDS:
                continue
            # Single word at very start of an English sentence is often just capitalized grammar; require mid-sentence OR multi-word
            is_multi = " " in phrase
            if not is_multi and m.start() == 0:
                # Only count sentence-initial single word if it also appears elsewhere (handled via count >= 2 or mid-sentence check)
                # Keep sentence-initial occurrences with lower priority by requiring >= 2 total or multi-word
                pass
            words = phrase.split()
            if all(w in _EN_GENERIC_WORDS for w in words):
                continue
            ekey = f"en:{phrase.lower()}"
            if ekey in seen_en_in_line:
                continue
            seen_en_in_line.add(ekey)
            en_proper_counts[ekey] += 1
            forms_by_key[ekey][phrase] += 1
            _record_example(ekey, line)
        for m in _EN_ACRONYM_RE.finditer(scan_line):
            acr = m.group(1).strip()
            if not acr or acr in _EN_GENERIC_WORDS:
                continue
            ekey = f"en:{acr.lower()}"
            if ekey in seen_en_in_line:
                continue
            seen_en_in_line.add(ekey)
            en_proper_counts[ekey] += 1
            forms_by_key[ekey][acr] += 1
            _record_example(ekey, line)

    # Expand standalone-verified Kanji stems (>=2 standalone lines) to cross-line compound hits (e.g. 簡易洗脳/洗脳開始)
    for token in [tok for tok, cnt in kanji_domain_counts.items() if cnt >= 2]:
        cross_line_hits = 0
        for line in cleaned_lines:
            if token in line:
                cross_line_hits += 1
                _record_example(token, line)
        kanji_domain_counts[token] = max(kanji_domain_counts[token], cross_line_hits)

    # Merge close katakana spelling variants (e.g. コンシェルジュ x2 + コンシルジュ x1)
    kata_ordered = sorted(kata_counts, key=lambda k: (-kata_counts[k], -len(k), k))
    merged_kata: set[str] = set()
    for i, primary in enumerate(kata_ordered):
        if primary in merged_kata or len(primary) < 4 or kata_counts[primary] < 2:
            continue
        for other in kata_ordered[i + 1:]:
            if other in merged_kata or len(other) < 4 or other[:2] != primary[:2]:
                continue
            if SequenceMatcher(None, primary, other).ratio() >= 0.80:
                kata_counts[primary] += kata_counts[other]
                forms_by_key[primary].update(forms_by_key[other])
                for ex in examples_by_key[other]:
                    _record_example(primary, ex)
                merged_kata.add(other)
    for other in merged_kata:
        kata_counts.pop(other, None)

    name_keys = {k for k, cnt in name_counts.items() if cnt >= min_name_count} | single_names
    # Drop isolated 2-kana moan/ASR artifacts (e.g. bare `アイ君` / `あいちゃん` with zero
    # sentence context and either mixed male/female honorifics or vowel-moan phonetics).
    filtered_name_keys = set()
    for k in name_keys:
        if (
            len(k) == 2
            and not _KANJI_CHAR_RE.search(k)
            and all(not _KANJI_CHAR_RE.search(f) for f in forms_by_key[k])
            and embedded_name_hits.get(k, 0) == 0
            and ({"male", "female"} <= honorific_genders.get(k, set()) or k in _SHORT_MOAN_KANA_KEYS)
        ):
            continue
        filtered_name_keys.add(k)
    name_keys = filtered_name_keys
    name_forms_all = {f for k in name_keys for f in forms_by_key[k]}

    selected: List[Tuple[float, RecurringTerm]] = []
    all_keys = (
        set(name_counts)
        | set(kata_counts)
        | set(noun_counts)
        | set(kanji_domain_counts)
        | set(en_proper_counts)
    )
    kanji_domain_added = 0
    en_proper_added = 0
    confirmed_person_anchors: List[RecurringTerm] = []
    for rkey in sorted(
        all_keys,
        key=lambda k: (
            -(
                name_counts.get(k, 0)
                + kata_counts.get(k, 0)
                + noun_counts.get(k, 0)
                + kanji_domain_counts.get(k, 0)
                + en_proper_counts.get(k, 0)
            ),
            k,
        ),
    ):
        n_cnt = name_counts.get(rkey, 0)
        k_cnt = kata_counts.get(rkey, 0)
        o_cnt = noun_counts.get(rkey, 0)
        d_cnt = kanji_domain_counts.get(rkey, 0)
        e_cnt = en_proper_counts.get(rkey, 0)
        related_variants: Tuple[Dict[str, Any], ...] = ()

        if rkey in name_keys:
            cat = "person_name"
            total_cnt = n_cnt + k_cnt
            score = total_cnt * 2.5 + 10.0
            top_name = forms_by_key[rkey].most_common(1)[0][0]
            related_variants = _collect_surname_variants(top_name, cleaned_lines)
        elif k_cnt >= min_katakana_count:
            cat = "katakana_term"
            total_cnt = k_cnt
            score = float(k_cnt)
        elif o_cnt >= min_noun_count:
            cat = "domain_noun"
            total_cnt = o_cnt
            score = float(o_cnt) * 1.4
        elif (
            d_cnt >= min_kanji_domain_count
            and kanji_domain_added < 6
            and rkey not in name_forms_all
            and not any(rkey in nf or nf in rkey for nf in name_forms_all)
        ):
            cat = "domain_noun"
            total_cnt = d_cnt
            score = float(d_cnt) * 1.2
            kanji_domain_added += 1
        elif e_cnt >= min_en_proper_count and en_proper_added < 8:
            top_en = forms_by_key[rkey].most_common(1)[0][0]
            cat = "proper_noun"
            total_cnt = e_cnt
            score = float(e_cnt) * (1.8 if " " in top_en else 1.1)
            en_proper_added += 1
        else:
            continue

        top_forms = tuple(form for form, _ in forms_by_key[rkey].most_common(3))
        if not top_forms:
            continue
        # Skip terms already covered by user's verified context/prompt, rejected/blocked terms, or DNT rules.
        # A confirmed person name stays as a read-only anchor so near-homophone
        # variants (タンナ for かんな) are still flagged against it.
        if any(f.translate(_KATA_TO_HIRA) in existing_norm for f in top_forms):
            if cat == "person_name":
                confirmed_person_anchors.append(
                    RecurringTerm(
                        reading_key=rkey,
                        forms=top_forms,
                        category=cat,
                        count=total_cnt,
                        examples=tuple(examples_by_key[rkey][:2]),
                    )
                )
            continue
        if any(f in blocked_set or f.translate(_KATA_TO_HIRA) in blocked_hira for f in top_forms):
            continue
        if dnt_list and any(find_dnt_spans(f, dnt_list) for f in top_forms):
            continue
        selected.append(
            (
                score,
                RecurringTerm(
                    reading_key=rkey,
                    forms=top_forms,
                    category=cat,
                    count=total_cnt,
                    examples=tuple(examples_by_key[rkey][:2]),
                    related_variants=related_variants,
                ),
            )
        )

    selected.sort(key=lambda pair: (-pair[0], -pair[1].count, pair[1].reading_key))
    result_terms = [term for _, term in selected[:max_terms]]

    # Annotate lower-frequency person_name candidates that are phonetically close to a
    # higher-frequency person_name (likely ASR homophone mishearing, e.g. かんな vs タンナ / 花菜).
    from app.core.subtitle_processor.translation_alignment import _get_kakasi

    kakasi_inst = _get_kakasi()

    def _romaji_reading(text: str) -> str:
        if kakasi_inst is None or not text:
            return ""
        try:
            return re.sub(
                r"[^a-z]",
                "",
                "".join(str(p.get("hepburn", "") or "") for p in kakasi_inst.convert(text)).lower(),
            )
        except Exception:
            return ""

    def _person_entry(idx: int, term: RecurringTerm):
        return (
            idx,
            term,
            japanese_text_reading(term.forms[0]) or term.reading_key,
            _romaji_reading(term.forms[0]),
        )

    person_entries = [
        _person_entry(idx, term)
        for idx, term in enumerate(result_terms)
        if term.category == "person_name" and term.forms
    ]
    # Confirmed names are never re-extracted, but they remain the reference that
    # lower-confidence spellings are compared against, whatever their counts.
    confirmed_person_anchors.extend(
        _parse_confirmed_person_anchors(
            existing_prompt,
            name_counts,
            examples_by_key,
            {term.reading_key for term in confirmed_person_anchors},
        )
    )
    anchor_entries = [_person_entry(-1, term) for term in confirmed_person_anchors if term.forms]
    if person_entries and (len(person_entries) >= 2 or anchor_entries):
        updated_terms = list(result_terms)

        def _similarity(read_cur: str, rom_cur: str, read_dom: str, rom_dom: str) -> float:
            kana_sim = SequenceMatcher(None, read_cur, read_dom, autojunk=False).ratio()
            rom_sim = (
                SequenceMatcher(None, rom_cur, rom_dom, autojunk=False).ratio()
                if (len(rom_cur) >= 4 and len(rom_dom) >= 4)
                else 0.0
            )
            return max(kana_sim, rom_sim) if (kana_sim >= 0.65 or rom_sim >= 0.70) else 0.0

        for pos, (idx, term, read_cur, rom_cur) in enumerate(person_entries):
            if not read_cur or len(read_cur) < 2:
                continue
            suspect_links: List[Dict[str, Any]] = []
            dominants = [(entry, True) for entry in anchor_entries] + [
                (entry, False) for entry in person_entries[:pos]
            ]
            for (_p_idx, p_term, read_dom, rom_dom), confirmed in dominants:
                if (not confirmed and p_term.count < term.count) or not read_dom or len(read_dom) < 2:
                    continue
                if p_term.forms[0] == term.forms[0]:
                    continue
                similarity = _similarity(read_cur, rom_cur, read_dom, rom_dom)
                if similarity:
                    link = {
                        "form": p_term.forms[0],
                        "reading": read_dom,
                        "kind": "possible_same_person_as",
                        "similarity": round(similarity, 2),
                    }
                    if confirmed:
                        link["confirmed"] = True
                    suspect_links.append(link)
            if suspect_links:
                updated_terms[idx] = RecurringTerm(
                    reading_key=term.reading_key,
                    forms=term.forms,
                    category=term.category,
                    count=term.count,
                    examples=term.examples,
                    related_variants=tuple(list(term.related_variants) + suspect_links[:2]),
                )
        result_terms = updated_terms

    return result_terms


_AUTO_GLOSSARY_SYSTEM_PROMPT = """你是一位影视字幕术语统一专家。
下面是一部外语视频字幕中高频出现的人名、称呼与领域专有名词（可能含假名/片假名写法变体或听写变体）。
请为其中确实需要全片统一译名的人名和专有名词，制定一份简洁、自然、准确的${target_language}统一译名对照表，避免翻译不同批次时出现同一人物或术语多种译法。

严格要求：
1. 只输出一个合法 JSON 对象，不要 markdown 代码块或多余说明。
2. 格式固定为：
   {"terms": [{"source": "原文及变体（用 / 分隔）", "target": "统一译名", "note": "简短类别如 人名/店务术语/场所"}]}
3. 过滤掉误提取的普通日常词、动词、语气词或非专名，只保留真正需要统一译名的人名、称呼、专有名词、行业/领域术语。
4. 若输入中提供了同姓全名候选或疑似同音人名提示（related_variants / possible_same_person_as）：
   - 仅当例句语境明确指向同一人物且读音相近时才统一为同一个译名，并在 note 中注明“字形待确认”；
   - 若低频人名候选带有 `possible_same_person_as` 且与高频主角名读音高度相近（如 `かんな` 与 `タンナ` / `花菜`），极可能是语音识别同音错听：严禁凭空当作另一个独立新角色命名；若不能确认是独立角色请直接省略，或在 note 中注明“疑似与高频角色为同一人，请人工确认”；
   - 同姓不同人、姓氏后接普通名词、或无法确认关系的单字尾缀，严禁强行合并；
   - 没有可靠角色表时严禁凭空编造输入中未出现的汉字字形。
5. 译名必须符合${target_language}常见影视字幕习惯：日文叠字符「々」在中文姓氏中应展开（如「佐々木」译作「佐佐木」）；合法同字专名（如「天神 -> 天神」）可以保留；每个词只给一个最自然的首选译名（不要给多个斜杠备选）。
6. 所有 source 必须严格来自输入的候选或例句，严禁编造输入中未出现的新词。"""

DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT = _AUTO_GLOSSARY_SYSTEM_PROMPT


def format_auto_glossary_prompt(entries: Sequence[Tuple[str, str, str]]) -> str:
    """Format `(source, target, note)` entries into a concise, deterministic prompt reference block."""
    lines = []
    for src, tgt, note in entries:
        src_s = str(src or "").strip()
        tgt_s = str(tgt or "").strip()
        note_s = str(note or "").strip()
        if not src_s or not tgt_s:
            continue
        if len(src_s) == 1 and _KANJI_ONLY_RE.fullmatch(src_s):
            note_s = _NAME_HINT
        suffix = f"（{note_s}）" if note_s else ""
        lines.append(f"{src_s} -> {tgt_s}{suffix}")
    if not lines:
        return ""
    from app.core.subtitle_processor.review_delivery import name_groups
    names = [name for src, _, note in entries if "人名" in str(note) for name in str(src).split("/")]
    for group in name_groups(names):
        lines.append("疑似同一人物，结合语境核对：" + " / ".join(sorted(group)))
    return (
        "【全片高频人名与术语统一参考（请跨批次严格保持译名一致；如与人工确认术语冲突则以人工确认为准）】\n"
        + "\n".join(lines)
        + "\n遇到同音或近音人名，先结合自我介绍、相邻对话和已确认人物表判断是否同一人。"
          "不要仅凭「さん」推断性别，称呼不确定时保留姓名，不擅自补先生或小姐。"
    )


def _glossary_fingerprint(
    terms: Sequence[RecurringTerm],
    target_language: str,
    existing_prompt: str,
) -> str:
    basis = {
        "v": AUTO_GLOSSARY_CACHE_VERSION,
        "lang": str(target_language or "简体中文"),
        "existing": hashlib.sha256((existing_prompt or "").strip().encode("utf-8")).hexdigest()[:16],
        "terms": [
            {
                "k": t.reading_key,
                "f": list(t.forms),
                "c": t.category,
                "n": t.count,
                "v": [rv["form"] for rv in t.related_variants],
            }
            for t in terms
        ],
    }
    return hashlib.sha256(json.dumps(basis, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _can_use_local_only_glossary(terms: Sequence[RecurringTerm], target_language: str) -> bool:
    """Only short clips with purely deterministic single-form Kanji names bypass the LLM."""
    if not terms or not _ZH_TARGET_RE.search(target_language or ""):
        return False
    return all(
        t.category == "person_name"
        and len(t.forms) == 1
        and not t.related_variants
        and bool(_KANJI_ONLY_RE.fullmatch(t.forms[0]))
        for t in terms
    )


def _filter_and_validate_entries(
    raw_terms: Any,
    terms: Sequence[RecurringTerm],
    cleaned_lines: Sequence[str],
    target_language: str,
) -> Tuple[List[Tuple[str, str, str]], Dict[str, int]]:
    filtered: Counter = Counter()
    if not isinstance(raw_terms, list):
        return [], {}
    target_is_zh = bool(_ZH_TARGET_RE.search(target_language or ""))
    allowed_forms = set()
    for t in terms:
        for f in t.forms:
            allowed_forms.add(f)
            allowed_forms.add(f.translate(_KATA_TO_HIRA))
        for rv in t.related_variants:
            rf = rv.get("form", "")
            if rf:
                allowed_forms.add(rf)
                allowed_forms.add(rf.translate(_KATA_TO_HIRA))
    joined_corpus = "\n".join(cleaned_lines)
    joined_hira = joined_corpus.translate(_KATA_TO_HIRA)

    def _is_grounded(src_text: str) -> bool:
        parts = [p.strip() for p in re.split(r"[/／、,，]", src_text) if p.strip()]
        if not parts:
            return False
        return all(
            part in allowed_forms
            or part.translate(_KATA_TO_HIRA) in allowed_forms
            or part in joined_corpus
            or part.translate(_KATA_TO_HIRA) in joined_hira
            for part in parts
        )

    def _is_truncated_okurigana_alias(part: str, primary: str) -> bool:
        if not part or part == primary or not primary or not part.startswith(primary):
            return False
        if not _KANJI_ONLY_RE.fullmatch(primary) or len(part) <= len(primary):
            return False
        pattern = re.compile(re.escape(part))
        hits = 0
        okurigana_hits = 0
        for line in cleaned_lines:
            for m in pattern.finditer(line):
                hits += 1
                after = line[m.end() : m.end() + 2]
                if after and _SURNAME_OKURIGANA_TAIL_RE.match(after):
                    okurigana_hits += 1
        return hits > 0 and okurigana_hits == hits

    entries: List[Tuple[str, str, str]] = []
    seen = set()
    for item in raw_terms:
        if not isinstance(item, dict):
            filtered["non_dict"] += 1
            continue
        src = str(item.get("source") or "").strip()
        tgt = str(item.get("target") or "").strip()
        note = str(item.get("note") or "").strip()[:24]
        if not src or not tgt:
            filtered["empty"] += 1
            continue
        if not _is_grounded(src):
            filtered["ungrounded"] += 1
            continue
        parts = [p.strip() for p in re.split(r"[/／、,，]", src) if p.strip()]
        if len(parts) >= 2:
            primary = parts[0]
            kept_parts = [p for p in parts if not _is_truncated_okurigana_alias(p, primary)]
            if kept_parts and len(kept_parts) < len(parts):
                src = " / ".join(kept_parts)
                filtered["truncated_alias_stripped"] += len(parts) - len(kept_parts)
        if len(src) == 1 and _KANJI_ONLY_RE.fullmatch(src):
            if not any(t.category == "person_name" and src in t.forms for t in terms):
                filtered["unanchored_single_name"] += 1
                continue
            note = _NAME_HINT
        if target_is_zh and "々" in tgt:
            tgt = _expand_odoriji(tgt)
        if src == tgt:
            if target_is_zh and not _KANA_RE.search(src) and _KANJI_ONLY_RE.fullmatch(src):
                pass  # Grounded Kanji proper name (e.g. 天神 -> 天神) is valid and must be kept.
            else:
                filtered["unchanged"] += 1
                continue
        key = (src, tgt)
        if key in seen:
            filtered["duplicate"] += 1
            continue
        seen.add(key)
        entries.append((src, tgt, note))

    # Flag lower-frequency phonetically near person names emitted with a different target than the dominant name.
    suspect_parent_by_form: Dict[str, str] = {}
    for t in terms:
        if t.category != "person_name":
            continue
        parent = next(
            (rv.get("form", "") for rv in t.related_variants if rv.get("kind") == "possible_same_person_as"),
            "",
        )
        if parent:
            for f in t.forms:
                suspect_parent_by_form[f] = parent
                suspect_parent_by_form[f.translate(_KATA_TO_HIRA)] = parent
    if suspect_parent_by_form and entries:
        target_by_form = {src: tgt for src, tgt, _ in entries}
        target_by_form.update({src.translate(_KATA_TO_HIRA): tgt for src, tgt, _ in entries})
        annotated: List[Tuple[str, str, str]] = []
        for src, tgt, note in entries:
            parent = suspect_parent_by_form.get(src) or suspect_parent_by_form.get(src.translate(_KATA_TO_HIRA))
            parent_tgt = target_by_form.get(parent or "") if parent else None
            # Warn unless the reply explicitly maps the variant to the same name as its
            # parent. A reply that omits the parent (or a parent already confirmed by
            # the user) gives no evidence that they are different people.
            if parent and parent_tgt != tgt and "疑似" not in note and "同音" not in note:
                suffix = f"疑似「{parent}」同音错听，请确认"
                note = f"{note}·{suffix}" if note else suffix
            annotated.append((src, tgt, note))
        entries = annotated

    return entries[:20], dict(filtered)


def build_auto_glossary(
    texts: Sequence[str],
    *,
    target_language: str = "简体中文",
    existing_prompt: str = "",
    extraction_prompt: str = "",
    blocked_terms: Sequence[str] = (),
    do_not_translate_rules: Sequence[Any] = (),
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    thread_num: int = 2,
    use_cache: bool = True,
    client: Any = None,
    timeout: float = 25.0,
    stop_event: Optional[threading.Event] = None,
    allow_local_only: bool = False,
) -> AutoGlossaryResult:
    """Extract recurring terms and resolve unified translations with structured diagnostics."""
    cleaned_lines = [str(raw or "").strip() for raw in (texts or ()) if str(raw or "").strip()]
    terms = extract_recurring_terms(
        cleaned_lines,
        existing_prompt=existing_prompt,
        blocked_terms=blocked_terms,
        do_not_translate_rules=do_not_translate_rules,
    )
    fingerprint = _glossary_fingerprint(terms, target_language, existing_prompt)
    if not terms:
        logger.info("自动术语表 status=no_candidates candidates=0 injected=0 cache_hit=False")
        return AutoGlossaryResult(status="no_candidates", fingerprint=fingerprint, candidate_count=0)

    if (
        allow_local_only
        and client is None
        and not (extraction_prompt or "").strip()
        and _can_use_local_only_glossary(terms, target_language)
    ):
        local_entries = [
            (t.forms[0], _to_zh_name(t.forms[0], target_language), _NAME_HINT if len(t.forms[0]) == 1 else "人名")
            for t in terms
        ]
        block = format_auto_glossary_prompt(local_entries)
        logger.info(
            "自动术语表 status=local_only candidates=%d injected=%d cache_hit=False",
            len(terms), len(local_entries),
        )
        return AutoGlossaryResult(
            entries=local_entries,
            prompt_block=block,
            status="local_only",
            fingerprint=fingerprint,
            candidate_count=len(terms),
        )

    own_client = client is None
    resolved_base = ""
    resolved_key = ""
    if own_client:
        try:
            resolved_base, resolved_key = normalize_llm_credentials(base_url, api_key)
        except ValueError:
            logger.info("自动术语表 status=failed candidates=%d injected=0 reason=invalid_credentials", len(terms))
            return AutoGlossaryResult(status="failed", fingerprint=fingerprint, candidate_count=len(terms))
    else:
        resolved_base = str(base_url or "")

    candidates_payload = []
    for t in terms:
        item: Dict[str, Any] = {
            "forms": list(t.forms),
            "category": t.category,
            "count": t.count,
            "examples": list(t.examples),
        }
        if t.related_variants:
            item["related_variants"] = list(t.related_variants)
        candidates_payload.append(item)

    payload = {
        "target_language": str(target_language or "简体中文"),
        "candidates": candidates_payload,
    }
    user_content = json.dumps(payload, ensure_ascii=False)
    if existing_prompt and existing_prompt.strip():
        user_content += f"\n\n已有背景与术语参考（请勿冲突或重复）：\n{existing_prompt.strip()[:1000]}"

    raw_system = (extraction_prompt or "").strip() or _AUTO_GLOSSARY_SYSTEM_PROMPT
    if '"terms"' not in raw_system:
        raw_system += (
            '\n\n输出格式要求：只输出合法 JSON 对象，格式固定为 '
            '{"terms": [{"source": "原文", "target": "译文", "note": "类别或备注"}]}。'
        )
    system_prompt = raw_system.replace(
        "${target_language}", str(target_language or "简体中文")
    )
    cache_params = {
        "op": "auto_glossary",
        "version": AUTO_GLOSSARY_CACHE_VERSION,
        "provider": normalize_provider_id(resolved_base),
        "target_language": str(target_language or "简体中文"),
        "prompt_hash": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16],
    }

    cache_mgr = None
    if use_cache and own_client:
        try:
            cache_mgr = CacheManager(CACHE_PATH)
            cached_raw = cache_mgr.get_llm_result(user_content, model, **cache_params)
            if cached_raw:
                parsed_cache = json.loads(cached_raw)
                cached_items = (
                    parsed_cache.get("entries", [])
                    if isinstance(parsed_cache, dict)
                    else (parsed_cache if isinstance(parsed_cache, list) else None)
                )
                if cached_items is not None:
                    entries = [
                        (str(item[0]), str(item[1]), str(item[2]))
                        for item in cached_items
                        if isinstance(item, (list, tuple)) and len(item) >= 3
                    ]
                    status = "ok" if entries else "empty_result"
                    block = format_auto_glossary_prompt(entries)
                    logger.info(
                        "自动术语表 status=%s candidates=%d injected=%d cache_hit=True",
                        status, len(terms), len(entries),
                    )
                    return AutoGlossaryResult(
                        entries=entries,
                        prompt_block=block,
                        status=status,
                        fingerprint=fingerprint,
                        candidate_count=len(terms),
                        cache_hit=True,
                    )
        except Exception as exc:
            logger.debug("读取自动术语表缓存失败：%s", exc)

    effective_stop = stop_event if stop_event is not None else (current_cancel_event() or threading.Event())
    try:
        check_cancelled()
        if own_client:
            client = OpenAI(base_url=resolved_base, api_key=resolved_key, timeout=timeout, max_retries=0)
            bucket = RateLimitRegistry.get_bucket(
                resolved_base, resolved_key, max_concurrency=max(1, int(thread_num or 1))
            )
            runner = LLMRequestRunner(
                bucket,
                effective_stop,
                logger,
                stage="translate",
                cancel_message="术语预提取已取消",
            )
        else:
            runner = None

        def send():
            return client.chat.completions.create(
                model=model,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            )

        resp = (
            runner.invoke(send, metric_field="auto_glossary_requests", max_rate_limit_retries=1, max_transient_retries=1)
            if runner is not None
            else send()
        )
        check_cancelled()
        raw = ""
        if getattr(resp, "choices", None):
            msg = getattr(resp.choices[0], "message", None)
            raw = (getattr(msg, "content", None) or "").strip()
        parsed = repair_json_loads(raw) if raw else None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("terms"), list):
            logger.warning("自动术语表 status=failed candidates=%d reason=invalid_json", len(terms))
            return AutoGlossaryResult(status="failed", fingerprint=fingerprint, candidate_count=len(terms))

        entries, filtered = _filter_and_validate_entries(
            parsed.get("terms"), terms, cleaned_lines, target_language,
        )
        status = "ok" if entries else "empty_result"
        block = format_auto_glossary_prompt(entries)
        if cache_mgr is not None:
            try:
                cache_mgr.set_llm_result(
                    user_content,
                    json.dumps({"entries": entries, "status": status}, ensure_ascii=False),
                    model,
                    **cache_params,
                )
            except Exception as exc:
                logger.debug("写入自动术语表缓存失败：%s", exc)
        logger.info(
            "自动术语表 status=%s candidates=%d injected=%d cache_hit=False filtered=%s",
            status, len(terms), len(entries), filtered,
        )
        return AutoGlossaryResult(
            entries=entries,
            prompt_block=block,
            status=status,
            fingerprint=fingerprint,
            candidate_count=len(terms),
            filtered_reasons=filtered,
        )
    except FatalAPIError:
        raise
    except Exception as exc:
        fatal = classify_fatal_api_error(exc)
        if fatal is not None:
            raise fatal from None
        check_cancelled()
        logger.warning("自动预提取全片统一术语失败（已跳过，不影响翻译）：%s", exc)
        return AutoGlossaryResult(status="failed", fingerprint=fingerprint, candidate_count=len(terms))
    finally:
        if own_client and client is not None:
            close_llm_client(client, logger)
        if cache_mgr is not None:
            try:
                cache_mgr.db_manager.close()
            except Exception:
                pass


def build_auto_glossary_prompt(
    texts: Sequence[str],
    *,
    target_language: str = "简体中文",
    existing_prompt: str = "",
    extraction_prompt: str = "",
    blocked_terms: Sequence[str] = (),
    do_not_translate_rules: Sequence[Any] = (),
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    thread_num: int = 2,
    use_cache: bool = True,
    client: Any = None,
    timeout: float = 25.0,
    stop_event: Optional[threading.Event] = None,
    allow_local_only: bool = False,
) -> Tuple[List[Tuple[str, str, str]], str]:
    """Backward-compatible wrapper returning `(entries, prompt_block)`."""
    res = build_auto_glossary(
        texts,
        target_language=target_language,
        existing_prompt=existing_prompt,
        extraction_prompt=extraction_prompt,
        blocked_terms=blocked_terms,
        do_not_translate_rules=do_not_translate_rules,
        model=model,
        base_url=base_url,
        api_key=api_key,
        thread_num=thread_num,
        use_cache=use_cache,
        client=client,
        timeout=timeout,
        stop_event=stop_event,
        allow_local_only=allow_local_only,
    )
    return res.entries, res.prompt_block
