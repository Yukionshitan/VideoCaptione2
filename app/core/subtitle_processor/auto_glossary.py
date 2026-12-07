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
from dataclasses import dataclass
import hashlib
import json
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openai import OpenAI

from app.config import CACHE_PATH
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.rate_limit import (
    LLMRequestRunner,
    RateLimitRegistry,
    close_llm_client,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.segment_cache import normalize_provider_id
from app.core.utils.cancellation import check_cancelled
from app.core.utils.json_repair import loads as repair_json_loads
from app.core.utils.logger import setup_logger

logger = setup_logger("auto_glossary")

AUTO_GLOSSARY_CACHE_VERSION = "auto-glossary-v1"
_KATA_TO_HIRA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})

_HONORIFIC_NAME_RE = re.compile(
    r"(?<![ぁ-ゖァ-ヺー一-龥])([ぁ-ゖァ-ヺー一-龥]{2,8})(?:ちゃん|くん|君|さん|様|さま|先生|先輩|店長|社長|部長)"
)
_KATAKANA_TERM_RE = re.compile(r"[ァ-ヺー]{2,12}")
_HONORIFIC_O_NOUN_RE = re.compile(r"お([一-龥]{2})")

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


@dataclass(frozen=True)
class RecurringTerm:
    reading_key: str
    forms: Tuple[str, ...]
    category: str  # "person_name" | "katakana_term" | "domain_noun"
    count: int
    examples: Tuple[str, ...]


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


def extract_recurring_terms(
    texts: Sequence[str],
    *,
    existing_prompt: str = "",
    min_name_count: int = 2,
    min_katakana_count: int = 3,
    min_noun_count: int = 3,
    max_terms: int = 18,
) -> List[RecurringTerm]:
    """Extract recurring character names, katakana terms, and domain nouns from subtitle lines."""
    if not texts:
        return []

    existing_norm = (existing_prompt or "").translate(_KATA_TO_HIRA)
    name_counts: Counter = Counter()
    kata_counts: Counter = Counter()
    noun_counts: Counter = Counter()
    forms_by_key: Dict[str, Counter] = defaultdict(Counter)
    examples_by_key: Dict[str, List[str]] = defaultdict(list)

    def _record_example(key: str, line: str) -> None:
        bucket = examples_by_key[key]
        cleaned = line.strip()
        if cleaned and len(bucket) < 2 and cleaned not in bucket:
            bucket.append(cleaned[:48])

    for raw_line in texts:
        line = str(raw_line or "").strip()
        if not line:
            continue

        # 1. Honorific-attached names (e.g. ユナちゃん / ゆなちゃん / 佐藤さん)
        for m in _HONORIFIC_NAME_RE.finditer(line):
            stem = _clean_name_stem(m.group(1))
            if len(stem) < 2 or len(stem) > 5:
                continue
            rkey = _reading_key(stem)
            if not rkey or stem in _GENERIC_NAME_STEMS or rkey in _GENERIC_NAME_STEMS:
                continue
            if len(set(rkey)) == 1:  # e.g. ああちゃん / ええさん
                continue
            name_counts[rkey] += 1
            forms_by_key[rkey][stem] += 1
            _record_example(rkey, line)

        # 2. Katakana terms (e.g. オリシャン / チェキ / コンカフェ / ユナ)
        for m in _KATAKANA_TERM_RE.finditer(line):
            token = m.group(0).lstrip("ー")
            # Collapse only runaway trailing prolonged-sound marks (e.g. ダメーー -> ダメー), preserving genuine `ー`.
            token = re.sub(r"ー{2,}$", "ー", token)
            if len(token) < 2 or len(token) > 10:
                continue
            if len(set(token)) == 1 or token in _GENERIC_KATAKANA or token.rstrip("ー") in _GENERIC_KATAKANA:
                continue
            rkey = _reading_key(token)
            if not rkey or rkey in _GENERIC_NAME_STEMS:
                continue
            kata_counts[rkey] += 1
            forms_by_key[rkey][token] += 1
            _record_example(rkey, line)

        # 3. Honorific-prefix domain nouns (e.g. お給仕)
        for m in _HONORIFIC_O_NOUN_RE.finditer(line):
            full = m.group(0)
            if full in _GENERIC_O_NOUNS or any(full.startswith(g) for g in _GENERIC_O_NOUNS):
                continue
            rkey = _reading_key(full)
            noun_counts[rkey] += 1
            forms_by_key[rkey][full] += 1
            _record_example(rkey, line)

    selected: List[Tuple[float, RecurringTerm]] = []
    all_keys = set(name_counts) | set(kata_counts) | set(noun_counts)
    for rkey in all_keys:
        n_cnt = name_counts.get(rkey, 0)
        k_cnt = kata_counts.get(rkey, 0)
        o_cnt = noun_counts.get(rkey, 0)

        if n_cnt >= min_name_count:
            cat = "person_name"
            total_cnt = n_cnt + k_cnt
            score = total_cnt * 2.5 + 10.0
        elif k_cnt >= min_katakana_count:
            cat = "katakana_term"
            total_cnt = k_cnt
            score = float(k_cnt)
        elif o_cnt >= min_noun_count:
            cat = "domain_noun"
            total_cnt = o_cnt
            score = float(o_cnt) * 1.4
        else:
            continue

        top_forms = tuple(form for form, _ in forms_by_key[rkey].most_common(3))
        if not top_forms:
            continue
        # Skip terms already covered by user's verified context/prompt
        if any(f.translate(_KATA_TO_HIRA) in existing_norm for f in top_forms):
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
                ),
            )
        )

    selected.sort(key=lambda pair: (-pair[0], -pair[1].count, pair[1].reading_key))
    return [term for _, term in selected[:max_terms]]


_AUTO_GLOSSARY_SYSTEM_PROMPT = """你是一位影视字幕术语统一专家。
下面是一部外语视频字幕中高频出现的人名、称呼与领域专有名词（可能含假名/片假名写法变体或轻微听写变体）。
请为其中确实需要全片统一译名的人名和专有名词，制定一份简洁、自然、准确的${target_language}统一译名对照表，避免翻译不同批次时出现同一人物或术语多种译法。

严格要求：
1. 只输出一个合法 JSON 对象，不要 markdown 代码块或多余说明。
2. 格式固定为：
   {"terms": [{"source": "原文及变体（用 / 分隔）", "target": "统一译名", "note": "简短类别如 人名/店务术语/场所"}]}
3. 过滤掉误提取的普通日常词、动词、语气词或非专名，只保留真正需要统一译名的人名、称呼、专有名词、行业/领域术语。
4. 如果某词存在明显同音听写偏差（如「お給仕」可能被听成「お給引/お灸」），可在 note 中简短注明语境含义，但严禁编造原文中未出现的新角色。
5. 译名必须符合${target_language}常见影视字幕习惯，每个词只给一个最自然的首选译名（不要给多个斜杠备选）。"""


def format_auto_glossary_prompt(entries: Sequence[Tuple[str, str, str]]) -> str:
    """Format `(source, target, note)` entries into a concise, deterministic prompt reference block."""
    lines = []
    for src, tgt, note in entries:
        src_s = str(src or "").strip()
        tgt_s = str(tgt or "").strip()
        note_s = str(note or "").strip()
        if not src_s or not tgt_s:
            continue
        suffix = f"（{note_s}）" if note_s else ""
        lines.append(f"{src_s} -> {tgt_s}{suffix}")
    if not lines:
        return ""
    return (
        "【全片高频人名与术语统一参考（请跨批次严格保持译名一致；如与人工确认术语冲突则以人工确认为准）】\n"
        + "\n".join(lines)
    )


def build_auto_glossary_prompt(
    texts: Sequence[str],
    *,
    target_language: str = "简体中文",
    existing_prompt: str = "",
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    thread_num: int = 2,
    use_cache: bool = True,
    client: Any = None,
    timeout: float = 25.0,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[List[Tuple[str, str, str]], str]:
    """Extract recurring terms and resolve unified translations in 1 cached LLM call.

    Returns `(entries, prompt_block)` where `entries` is `[(source, target, note), ...]`.
    Fails safe to `([], "")` on any error.
    """
    terms = extract_recurring_terms(texts, existing_prompt=existing_prompt)
    if not terms:
        return [], ""

    own_client = client is None
    resolved_base = ""
    resolved_key = ""
    if own_client:
        try:
            resolved_base, resolved_key = normalize_llm_credentials(base_url, api_key)
        except ValueError:
            return [], ""
    else:
        resolved_base = str(base_url or "")

    payload = {
        "target_language": str(target_language or "简体中文"),
        "candidates": [
            {
                "forms": list(t.forms),
                "category": t.category,
                "count": t.count,
                "examples": list(t.examples),
            }
            for t in terms
        ],
    }
    user_content = json.dumps(payload, ensure_ascii=False)
    if existing_prompt and existing_prompt.strip():
        user_content += f"\n\n已有背景与术语参考（请勿冲突或重复）：\n{existing_prompt.strip()[:1000]}"

    system_prompt = _AUTO_GLOSSARY_SYSTEM_PROMPT.replace(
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
                parsed = json.loads(cached_raw)
                if isinstance(parsed, list):
                    entries = [
                        (str(item[0]), str(item[1]), str(item[2]))
                        for item in parsed
                        if isinstance(item, (list, tuple)) and len(item) >= 3
                    ]
                    return entries, format_auto_glossary_prompt(entries)
        except Exception as exc:
            logger.debug("读取自动术语表缓存失败：%s", exc)

    try:
        check_cancelled()
        if own_client:
            client = OpenAI(base_url=resolved_base, api_key=resolved_key, timeout=timeout, max_retries=0)
            bucket = RateLimitRegistry.get_bucket(
                resolved_base, resolved_key, max_concurrency=max(1, int(thread_num or 1))
            )
            runner = LLMRequestRunner(
                bucket,
                stop_event or threading.Event(),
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
        entries: List[Tuple[str, str, str]] = []
        if isinstance(parsed, dict):
            seen = set()
            for item in parsed.get("terms") or ():
                if not isinstance(item, dict):
                    continue
                src = str(item.get("source") or "").strip()
                tgt = str(item.get("target") or "").strip()
                note = str(item.get("note") or "").strip()[:24]
                if not src or not tgt or src == tgt:
                    continue
                key = (src, tgt)
                if key in seen:
                    continue
                seen.add(key)
                entries.append((src, tgt, note))
        entries = entries[:20]
        if cache_mgr is not None and entries:
            try:
                cache_mgr.set_llm_result(
                    user_content,
                    json.dumps(entries, ensure_ascii=False),
                    model,
                    **cache_params,
                )
            except Exception as exc:
                logger.debug("写入自动术语表缓存失败：%s", exc)
        if entries:
            logger.info("自动预提取全片统一术语 %d 项", len(entries))
        return entries, format_auto_glossary_prompt(entries)
    except Exception as exc:
        check_cancelled()
        logger.warning("自动预提取全片统一术语失败（已跳过，不影响翻译）：%s", exc)
        return [], ""
    finally:
        if own_client and client is not None:
            close_llm_client(client, logger)
        if cache_mgr is not None:
            try:
                cache_mgr.db_manager.close()
            except Exception:
                pass
