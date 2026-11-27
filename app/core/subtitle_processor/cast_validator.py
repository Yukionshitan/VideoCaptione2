"""Self-introduction (「〇〇役の〇〇です」) phonetic fuzzy matching & Role–VA validation.

Detects Japanese character–voice-actor self-introduction patterns, scores observed
role & VA spans against project/preset cast tables using kana phonetic fuzzy matching
and joint Role–VA association checks, auto-corrects high-confidence matches, and
flags low-confidence, conflicting, or unverified self-introductions for manual review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata

from app.config import APPDATA_PATH
from app.core.utils.logger import setup_logger

logger = setup_logger("cast_validator")

# Confidence thresholds
HIGH_CONFIDENCE_THRESHOLD = 0.72
HIGH_CONFIDENCE_MIN_SIDE = 0.52
HIGH_CONFIDENCE_ANCHOR_STRONG = 0.88
HIGH_CONFIDENCE_ANCHOR_OTHER = 0.44
HIGH_CONFIDENCE_MARGIN = 0.10
LOW_CONFIDENCE_HINT_THRESHOLD = 0.45
CONFLICT_SINGLE_SIDE_THRESHOLD = 0.78

_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)
_CHINESE_TARGET_RE = re.compile(r"中文|汉语|漢語|chinese|zh\b", re.IGNORECASE)

# Generic non-character role nouns / non-person VA words to avoid false matches
_GENERIC_ROLE_WORDS = frozenset({
    "主", "悪", "脇", "端", "代", "進行", "司会", "案内", "案内人",
    "まとめ", "ツッコミ", "ボケ", "聞き", "聞き手", "仕切り", "案内係",
    "カメラ", "撮影", "運転", "受付", "MC", "mc",
})
_GENERIC_VA_WORDS = frozenset({
    "人", "方", "子", "人達", "みんな", "誰", "だれ", "僕", "私", "俺",
    "自分", "こと", "もの", "方々", "みなさん", "皆さん",
})

# Self-introduction sentence pattern:
# Handles both 「〇〇役の〇〇です」 and 「〇〇役、〇〇です」 with optional spoken prefixes/honorifics.
_PREFIX_TOKEN = (
    r"(?:はい|ええ|えー|えっと|あの|あ|うーん|そして|では|それでは|じゃあ|まず|"
    r"次は|続いては|続いて|改めまして|改めて|本日は|今日は|どうも|"
    r"こんにちは|こんばんは|おはようございます|よろしくお願いします|"
    r"私も|私は|僕は|俺は|こちら|こちらは)"
)
_SELF_INTRO_RE = re.compile(
    rf"^(?P<prefix>(?:{_PREFIX_TOKEN}[、,\s]*)*)"
    r"(?P<role>[^、。,.！？!?\s役]{2,18})"
    r"(?P<connector>役の|役[、,\s]+|役(?=[ぁ-ゖァ-ヺ一-龥]))"
    r"(?P<va>[^、。,.！？!?\s]{2,16}?)"
    r"(?P<suffix>(?:さん|ちゃん|くん|様)?(?:です|でございます|と申します|と言います|といいます|"
    r"をやらせていただい[^。！？]*|を演じて[^。！？]*|を担当して[^。！？]*)[。！!？?]*)$"
)

# Common Japanese person-name kanji readings where dictionary-based pykakasi often
# picks common-noun/on-yomi readings (e.g. 木更->きこう, 紗美->さび, 玲恵->れいめぐみ, 響->きょう).
_NAME_READING_SUBS: Tuple[Tuple[str, str], ...] = (
    ("木更", "きさら"),
    ("紗美", "さみ"),
    ("麻美", "あさみ"),
    ("愛美", "まなみ"),
    ("直美", "なおみ"),
    ("博美", "ひろみ"),
    ("宏美", "ひろみ"),
    ("理恵", "りえ"),
    ("玲恵", "れえ"),
    ("利恵", "りえ"),
    ("里恵", "りえ"),
    ("梨恵", "りえ"),
    ("樹里", "じゅり"),
    ("繪里子", "えりこ"),
    ("絵里子", "えりこ"),
    ("絵理子", "えりこ"),
    ("恵里子", "えりこ"),
    ("杏美", "あずみ"),
    ("明子", "あきこ"),
    ("智秋", "ちあき"),
    ("由実", "ゆみ"),
    ("真耶子", "まやこ"),
    ("響き", "ひびき"),
    ("響", "ひびき"),
    ("伊織", "いおり"),
    ("律子", "りつこ"),
    ("小鳥", "ことり"),
    ("春香", "はるか"),
    ("千早", "ちはや"),
    ("雪歩", "ゆきほ"),
    ("雪步", "ゆきほ"),
    ("美希", "みき"),
    ("貴音", "たかね"),
    ("亜美", "あみ"),
    ("真美", "まみ"),
    ("誠", "まこと"),
    ("真", "まこと"),
    ("釘宮", "くぎみや"),
    ("久喜宮", "くきみや"),
    ("沼倉", "ぬまくら"),
    ("滝田", "たきた"),
    ("浅倉", "あさくら"),
    ("長谷川", "はせがわ"),
    ("若林", "わかばやし"),
    ("我那覇", "がなは"),
    ("音無", "おとなし"),
    ("秋月", "あきづき"),
    ("如月", "きさらぎ"),
    ("水瀬", "みなせ"),
    ("菊地", "きくち"),
    ("菊池", "きくち"),
    ("天海", "あまみ"),
    ("星井", "ほしい"),
    ("萩原", "はぎわら"),
    ("高槻", "たかつき"),
    ("四条", "しじょう"),
    ("三浦", "みうら"),
    ("双海", "ふたみ"),
    ("下田", "しもだ"),
    ("仁後", "にご"),
    ("今井", "いまい"),
    ("平田", "ひらた"),
    ("中村", "なかむら"),
    ("原", "はら"),
)

_VOICED_FOLD_TABLE = str.maketrans({
    "が": "か", "ぎ": "き", "ぐ": "く", "げ": "け", "ご": "こ",
    "ざ": "さ", "じ": "し", "ず": "す", "ぜ": "せ", "ぞ": "そ",
    "だ": "た", "ぢ": "し", "づ": "す", "で": "て", "ど": "と",
    "ば": "は", "び": "ひ", "ぶ": "ふ", "べ": "へ", "ぼ": "ほ",
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ",
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "ゎ": "わ",
    "ゐ": "い", "ゑ": "え", "を": "お",
})

_STRICT_FOLD_TABLE = str.maketrans({
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "ゎ": "わ",
    "ゐ": "い", "ゑ": "え", "を": "お",
})

# Loose kanji/traditional-simplified normalizer for checking whether a Chinese translation
# already uses the canonical character/VA name (e.g. 釘宮理恵 vs 钉宫理惠 vs 钉宫理恵).
_ZH_EQUIV_TABLE = str.maketrans({
    "繪": "绘", "絵": "绘", "恵": "惠", "釘": "钉", "宮": "宫", "瀨": "濑", "瀬": "濑",
    "滝": "泷", "瀧": "泷", "樹": "树", "鳥": "鸟", "無": "无", "覇": "霸", "倉": "仓",
    "愛": "爱", "貴": "贵", "実": "实", "實": "实", "長": "长", "淺": "浅", "浅": "浅",
    "歩": "步", "亜": "亚", "亞": "亚", "澤": "泽", "沢": "泽", "櫻": "樱", "桜": "樱",
    "橋": "桥", "高": "高", "遙": "遥", "凜": "凛", "凛": "凛", "藍": "蓝", "蘭": "兰",
    "麗": "丽", "華": "华", "優": "优", "綾": "绫", "紗": "纱", "結": "结", "織": "织",
    "誠": "诚", "眞": "真", "廣": "广", "広": "广", "齊": "齐", "斉": "齐", "藤": "藤",
    "邊": "边", "辺": "边", "島": "岛", "嶋": "岛", "岡": "冈", "崎": "崎", "﨑": "崎",
})


@dataclass(frozen=True)
class CastPair:
    """Canonical character–voice-actor association entry."""

    role_ja: str
    va_ja: str
    role_zh: str = ""
    va_zh: str = ""
    role_reading: str = ""
    va_reading: str = ""
    role_aliases: Tuple[str, ...] = ()
    va_aliases: Tuple[str, ...] = ()

    @property
    def effective_role_zh(self) -> str:
        return (self.role_zh or self.role_ja).strip()

    @property
    def effective_va_zh(self) -> str:
        return (self.va_zh or self.va_ja).strip()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, item: Dict[str, Any]) -> Optional["CastPair"]:
        if not isinstance(item, dict):
            return None
        role_ja = str(item.get("role_ja") or item.get("role") or "").strip()
        va_ja = str(item.get("va_ja") or item.get("va") or item.get("cv") or "").strip()
        if not role_ja or not va_ja:
            return None
        return cls(
            role_ja=role_ja,
            va_ja=va_ja,
            role_zh=str(item.get("role_zh") or "").strip(),
            va_zh=str(item.get("va_zh") or "").strip(),
            role_reading=str(item.get("role_reading") or "").strip(),
            va_reading=str(item.get("va_reading") or "").strip(),
            role_aliases=tuple(str(x).strip() for x in (item.get("role_aliases") or ()) if str(x).strip()),
            va_aliases=tuple(str(x).strip() for x in (item.get("va_aliases") or ()) if str(x).strip()),
        )


@dataclass(frozen=True)
class CastPreset:
    name: str
    triggers: Tuple[str, ...]
    pairs: Tuple[CastPair, ...]


@dataclass(frozen=True)
class SelfIntroMatch:
    prefix: str
    role: str
    connector: str
    va: str
    suffix: str
    raw_text: str

    def rebuild(self, role: str, va: str) -> str:
        return f"{self.prefix}{role}{self.connector}{va}{self.suffix}"


@dataclass(frozen=True)
class CastValidationResult:
    status: str  # "none" | "exact" | "auto_corrected" | "needs_review"
    intro: Optional[SelfIntroMatch] = None
    matched_pair: Optional[CastPair] = None
    corrected_ja: str = ""
    updated_translation: str = ""
    confidence: float = 0.0
    role_similarity: float = 0.0
    va_similarity: float = 0.0
    review_code: str = ""
    review_message: str = ""


# Built-in preset: THE IDOLM@STER 765PRO ALLSTARS (+ 音無小鳥)
# Activated ONLY when project context/filename matches triggers or >=2 distinct pairs appear in track.
_BUILTIN_PRESETS: Tuple[CastPreset, ...] = (
    CastPreset(
        name="idolmaster_765pro",
        triggers=(
            "idolmaster",
            "idolm@ster",
            "アイドルマスター",
            "アイマス",
            "偶像大师",
            "765pro",
            "765プロ",
            "765as",
            "never end idol",
        ),
        pairs=(
            CastPair("天海春香", "中村繪里子", "天海春香", "中村绘里子", "あまみはるか", "なかむらえりこ", va_aliases=("中村絵里子",)),
            CastPair("如月千早", "今井麻美", "如月千早", "今井麻美", "きさらぎちはや", "いまいあさみ"),
            CastPair("星井美希", "長谷川明子", "星井美希", "长谷川明子", "ほしいみき", "はせがわあきこ"),
            CastPair("萩原雪歩", "浅倉杏美", "萩原雪步", "浅仓杏美", "はぎわらゆきほ", "あさくらあずみ", role_aliases=("萩原雪步",)),
            CastPair("高槻やよい", "仁後真耶子", "高槻弥生", "仁后真耶子", "たかつきやよい", "にごまやこ"),
            CastPair("菊地真", "平田宏美", "菊地真", "平田宏美", "きくちまこと", "ひらたひろみ"),
            CastPair("水瀬伊織", "釘宮理恵", "水濑伊织", "钉宫理惠", "みなせいおり", "くぎみやりえ", va_aliases=("釘宮理惠",)),
            CastPair("四条貴音", "原由実", "四条贵音", "原由实", "しじょうたかね", "はらゆみ"),
            CastPair("秋月律子", "若林直美", "秋月律子", "若林直美", "あきづきりつこ", "わかばやしなおみ", role_aliases=("秋月律子",)),
            CastPair("三浦あずさ", "たかはし智秋", "三浦梓", "高桥智秋", "みうらあずさ", "たかはしちあき", va_aliases=("高橋智秋",)),
            CastPair("双海亜美", "下田麻美", "双海亚美", "下田麻美", "ふたみあみ", "しもだあさみ"),
            CastPair("双海真美", "下田麻美", "双海真美", "下田麻美", "ふたみまみ", "しもだあさみ"),
            CastPair("我那覇響", "沼倉愛美", "我那霸响", "沼仓爱美", "がなはひびき", "ぬまくらまなみ"),
            CastPair("音無小鳥", "滝田樹里", "音无小鸟", "泷田树里", "おとなしことり", "たきたじゅり"),
        ),
    ),
)

# Line parsers for user-authored Role–VA entries in PromptDialog / ProjectTranslationContext:
# Examples:
#   如月千早役 = 今井麻美
#   如月千早(きさらぎちはや)役 = 今井麻美(いまいあさみ) -> 如月千早 / 今井麻美
#   如月千早（CV：今井麻美）
#   角色：如月千早 / 声优：今井麻美
_PAREN_READING_RE = re.compile(r"^(.+?)[（(]([^（）()]+)[）)]$")
_CAST_LINE_ROLE_YAK_RE = re.compile(
    r"^(?P<role>[^=＝:：→\->/／]+?)役\s*(?:[:：=＝]|->|→|=>)\s*(?P<va>[^→\->]+?)"
    r"(?:\s*(?:->|→|=>)\s*(?P<zh_role>[^/／,，]+?)\s*[/／,，]\s*(?P<zh_va>.+))?$"
)
_CAST_LINE_CV_RE = re.compile(
    r"^(?P<role>[^（(【\[/:：=＝]+?)\s*[（(]?\s*(?:CV|cv|声优|聲優|声優)\s*[:：=]?\s*(?P<va>[^）)】\]→\->]+?)\s*[）)]?"
    r"(?:\s*(?:->|→|=>)\s*(?P<zh_role>[^/／,，]+?)\s*[/／,，]\s*(?P<zh_va>.+))?$"
)
_CAST_LINE_LABELED_RE = re.compile(
    r"^(?:角色|人物)\s*[:：=]\s*(?P<role>[^,，/／;；]+?)\s*[,，/／;；\s]+(?:声优|聲優|声優|CV|cv)\s*[:：=]\s*(?P<va>.+)$"
)


def _plain(text: str) -> str:
    return _NON_WORD_RE.sub("", unicodedata.normalize("NFKC", text or "")).lower()


def _kata_to_hira(text: str) -> str:
    out = []
    for ch in unicodedata.normalize("NFKC", text or ""):
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _strip_optional_reading(token: str) -> Tuple[str, str]:
    token = (token or "").strip()
    m = _PAREN_READING_RE.match(token)
    if not m:
        return token, ""
    name, inside = m.group(1).strip(), m.group(2).strip()
    # Treat inside as reading only if it contains kana
    if re.search(r"[ぁ-ゖァ-ヺ]", inside):
        return name, _plain(_kata_to_hira(inside))
    return token, ""


def _kakasi_reading(text: str) -> str:
    from app.core.subtitle_processor.translation_alignment import japanese_text_reading

    return _kata_to_hira(japanese_text_reading(text))


def _reading_variants(text: str, explicit_reading: str = "") -> List[str]:
    variants: List[str] = []
    seen = set()

    def _add(val: str) -> None:
        cleaned = _plain(_kata_to_hira(val))
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            variants.append(cleaned)

    if explicit_reading:
        _add(explicit_reading)
    raw = unicodedata.normalize("NFKC", text or "").strip()
    if not raw:
        return variants
    _add(_kakasi_reading(raw))

    # Apply general Japanese name-kanji reading substitutions as an additional variant
    substituted = raw
    for kanji, hira in _NAME_READING_SUBS:
        if kanji in substituted:
            substituted = substituted.replace(kanji, hira)
    if substituted != raw:
        _add(_kakasi_reading(substituted))
    else:
        _add(raw)
    return variants


def _fold_strict(kana: str) -> str:
    return _plain(_kata_to_hira(kana)).translate(_STRICT_FOLD_TABLE).replace("ー", "").replace("っ", "")


def _fold_voiced(kana: str) -> str:
    return _plain(_kata_to_hira(kana)).translate(_VOICED_FOLD_TABLE).replace("ー", "").replace("っ", "")


def phonetic_similarity(
    observed: str,
    canonical: str,
    canonical_reading: str = "",
    aliases: Sequence[str] = (),
) -> float:
    """Compute fuzzy Japanese phonetic similarity in [0.0, 1.0]."""
    obs_plain = _plain(observed)
    can_plain = _plain(canonical)
    if not obs_plain or not can_plain:
        return 0.0
    if obs_plain == can_plain:
        return 1.0
    for alias in aliases:
        if obs_plain == _plain(alias):
            return 1.0

    obs_variants = _reading_variants(observed)
    can_variants = _reading_variants(canonical, explicit_reading=canonical_reading)
    for alias in aliases:
        for v in _reading_variants(alias):
            if v not in can_variants:
                can_variants.append(v)

    best = 0.0
    char_sim = SequenceMatcher(None, obs_plain, can_plain, autojunk=False).ratio()
    for ov in obs_variants:
        os_strict = _fold_strict(ov)
        os_voiced = _fold_voiced(ov)
        for cv in can_variants:
            cs_strict = _fold_strict(cv)
            cs_voiced = _fold_voiced(cv)
            if not os_strict or not cs_strict:
                continue
            if os_strict == cs_strict:
                return 1.0
            s_strict = SequenceMatcher(None, os_strict, cs_strict, autojunk=False).ratio()
            s_voiced = SequenceMatcher(None, os_voiced, cs_voiced, autojunk=False).ratio()
            combined = max(
                0.50 * s_strict + 0.50 * s_voiced,
                0.35 * s_strict + 0.45 * s_voiced + 0.20 * char_sim,
            )
            if combined > best:
                best = combined
    return round(min(1.0, best), 4)


def extract_self_intro(text: str) -> Optional[SelfIntroMatch]:
    """Detect Japanese self-introduction sentence patterns like 「〇〇役の〇〇です」."""
    raw = (text or "").strip()
    if not raw or "役" not in raw:
        return None
    match = _SELF_INTRO_RE.match(raw)
    if not match:
        return None
    prefix = match.group("prefix") or ""
    role = (match.group("role") or "").strip()
    connector = match.group("connector") or ""
    va = (match.group("va") or "").strip()
    suffix = match.group("suffix") or ""

    if len(role) < 2 or len(va) < 2:
        return None
    if role in _GENERIC_ROLE_WORDS or role.endswith(("係", "担当", "役")):
        return None
    if va in _GENERIC_VA_WORDS:
        return None
    # Guard against clauses like "大事な役のことです"
    if connector == "役の" and va.startswith(("こと", "ため", "ほう", "方", "人", "中", "時", "とき")):
        return None
    return SelfIntroMatch(
        prefix=prefix,
        role=role,
        connector=connector,
        va=va,
        suffix=suffix,
        raw_text=raw,
    )


def parse_cast_pairs_from_text(text: str) -> List[CastPair]:
    """Extract Role–VA pairs from user prompt / background / glossary text."""
    pairs: List[CastPair] = []
    seen = set()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip().lstrip("-•*・").strip()
        if not line:
            continue
        m = (
            _CAST_LINE_ROLE_YAK_RE.match(line)
            or _CAST_LINE_LABELED_RE.match(line)
            or _CAST_LINE_CV_RE.match(line)
        )
        if not m:
            continue
        groups = m.groupdict()
        role_ja, role_reading = _strip_optional_reading(groups.get("role") or "")
        va_ja, va_reading = _strip_optional_reading(groups.get("va") or "")
        role_zh = (groups.get("zh_role") or "").strip()
        va_zh = (groups.get("zh_va") or "").strip()
        if not role_ja or not va_ja or len(role_ja) > 24 or len(va_ja) > 24:
            continue
        key = (role_ja, va_ja)
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            CastPair(
                role_ja=role_ja,
                va_ja=va_ja,
                role_zh=role_zh,
                va_zh=va_zh,
                role_reading=role_reading,
                va_reading=va_reading,
            )
        )
    return pairs


def _load_user_presets() -> List[CastPreset]:
    presets: List[CastPreset] = []
    preset_dir = Path(APPDATA_PATH) / "cast_presets"
    if not preset_dir.is_dir():
        return presets
    for path in sorted(preset_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            triggers = tuple(str(t).strip().lower() for t in (payload.get("triggers") or ()) if str(t).strip())
            pairs = tuple(
                p for p in (CastPair.from_dict(item) for item in (payload.get("pairs") or ()))
                if p is not None
            )
            if pairs:
                presets.append(CastPreset(name=str(payload.get("name") or path.stem), triggers=triggers, pairs=pairs))
        except Exception as exc:
            logger.warning("读取角色—声优预设失败 %s: %s", path, exc)
    return presets


def _all_presets() -> List[CastPreset]:
    return [*_BUILTIN_PRESETS, *_load_user_presets()]


def _score_pair(obs_role: str, obs_va: str, pair: CastPair) -> Tuple[float, float, float]:
    """Return (joint_confidence, role_similarity, va_similarity)."""
    r_sim = phonetic_similarity(obs_role, pair.role_ja, pair.role_reading, pair.role_aliases)
    v_sim = phonetic_similarity(obs_va, pair.va_ja, pair.va_reading, pair.va_aliases)
    joint = 0.50 * r_sim + 0.50 * v_sim
    low_side = min(r_sim, v_sim)
    high_side = max(r_sim, v_sim)
    if low_side >= HIGH_CONFIDENCE_ANCHOR_OTHER and high_side >= 0.80:
        # Pair association bonus: strong anchor on one side reinforces a phonetically compatible partner
        joint = min(1.0, joint + 0.08 * (high_side - 0.80) / 0.20)
    elif low_side < 0.38:
        # Penalize strongly when one side has almost zero phonetic similarity to the paired partner
        joint *= 0.65
    return round(joint, 4), r_sim, v_sim


def resolve_cast_pairs(
    *,
    explicit_pairs: Sequence[CastPair] = (),
    prompt_text: str = "",
    project_hint: str = "",
    sample_sources: Sequence[str] = (),
) -> List[CastPair]:
    """Resolve active CastPairs for a project without cross-project pollution.

    1. Explicit project pairs and Role–VA lines parsed from prompt_text are always active.
    2. Built-in / user presets activate ONLY when project_hint/prompt_text matches preset
       triggers OR >= 2 distinct self-introduction lines in sample_sources match that preset.
    """
    resolved: Dict[Tuple[str, str], CastPair] = {}
    for p in explicit_pairs or ():
        if isinstance(p, CastPair):
            resolved[(p.role_ja, p.va_ja)] = p
    for p in parse_cast_pairs_from_text(prompt_text):
        resolved.setdefault((p.role_ja, p.va_ja), p)

    haystack = f"{project_hint or ''}\n{prompt_text or ''}".lower()
    intros = [m for m in (extract_self_intro(s) for s in (sample_sources or ())) if m is not None]

    for preset in _all_presets():
        activated = bool(preset.triggers) and any(t.lower() in haystack for t in preset.triggers)
        if not activated and len(intros) >= 2:
            matched_keys = set()
            for intro in intros:
                best_score, best_pair = 0.0, None
                for pair in preset.pairs:
                    score, r_sim, v_sim = _score_pair(intro.role, intro.va, pair)
                    if score > best_score and min(r_sim, v_sim) >= 0.55:
                        best_score, best_pair = score, pair
                if best_pair is not None and best_score >= 0.78:
                    matched_keys.add((best_pair.role_ja, best_pair.va_ja))
            if len(matched_keys) >= 2:
                activated = True
        if activated:
            for pair in preset.pairs:
                resolved.setdefault((pair.role_ja, pair.va_ja), pair)

    return list(resolved.values())


def _zh_equiv(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").translate(_ZH_EQUIV_TABLE)


def _sync_chinese_self_intro_translation(
    current_translation: str,
    intro: SelfIntroMatch,
    pair: CastPair,
    target_language: str,
) -> str:
    """Ensure Chinese self-intro translation uses canonical Role & VA names."""
    if not _CHINESE_TARGET_RE.search(target_language or ""):
        return current_translation
    role_zh = pair.effective_role_zh
    va_zh = pair.effective_va_zh
    tr = (current_translation or "").strip()
    tr = re.sub(
        rf"((?:饰演|扮演|配音|担任)\s*{re.escape(role_zh)})役(?=[的，,、\s])",
        r"\1",
        tr,
    )
    tr_norm = _zh_equiv(tr)
    if tr and _zh_equiv(role_zh) in tr_norm and _zh_equiv(va_zh) in tr_norm:
        return tr

    # Try preserving natural Chinese wrapper when LLM already emitted a self-intro structure
    wrapper_match = re.match(
        r"^(?P<lead>.*?(?:饰演|扮演|配音|担任))(?P<old_role>[^，,。！!？?\s的]+?)(?P<mid>的|，|,|、|\s+)(?P<old_va>[^，,。！!？?\s]+?)(?P<tail>[。！!？?]*)$",
        tr,
    )
    if wrapper_match:
        lead = wrapper_match.group("lead")
        mid = wrapper_match.group("mid")
        tail = wrapper_match.group("tail")
        if mid in ("，", ",", "、") or not mid.strip():
            mid = "的"
        return f"{lead}{role_zh}{mid}{va_zh}{tail}"

    # Fallback clean self-intro preserving leading spoken prefix
    lead = ""
    pref = intro.prefix
    if "そして" in pref:
        lead = "然后是"
    elif "続いて" in pref:
        lead = "接下来是"
    elif "はい" in pref:
        lead = "是的，我是"
    elif "私は" in pref or "私も" in pref:
        lead = "我是"
    else:
        lead = "我是"
    end_punct = "。" if tr.endswith("。") else ""
    return f"{lead}饰演{role_zh}的{va_zh}{end_punct}"


def validate_self_intro(
    source_text: str,
    *,
    proposed_corrected: str = "",
    current_translation: str = "",
    target_language: str = "",
    cast_pairs: Sequence[CastPair] = (),
) -> CastValidationResult:
    """Validate a single subtitle row for self-intro Role–VA association & phonetic matching."""
    intro = extract_self_intro(source_text)
    if intro is None:
        return CastValidationResult(status="none")

    pairs = list(cast_pairs or ())
    if not pairs:
        # Without a cast table, guard against unverified LLM rewrites of self-intro names
        corr = (proposed_corrected or "").strip()
        if corr and corr != source_text.strip():
            corr_intro = extract_self_intro(corr)
            if corr_intro is not None:
                r_sim = phonetic_similarity(intro.role, corr_intro.role)
                v_sim = phonetic_similarity(intro.va, corr_intro.va)
                if min(r_sim, v_sim) < 0.72:
                    return CastValidationResult(
                        status="needs_review",
                        intro=intro,
                        confidence=round(0.5 * (r_sim + v_sim), 4),
                        role_similarity=r_sim,
                        va_similarity=v_sim,
                        review_code="self_intro_unverified_cast",
                        review_message=(
                            f"检测到自我介绍句式「{intro.role}{intro.connector}{intro.va}」，"
                            "未配置角色—声优表且模型改写人名读音差异较大，请试听原声或补充文稿提示后人工复核"
                        ),
                    )
        return CastValidationResult(status="none", intro=intro)

    # Check exact match first
    for pair in pairs:
        role_exact = _plain(intro.role) == _plain(pair.role_ja) or _plain(intro.role) in {_plain(a) for a in pair.role_aliases}
        va_exact = _plain(intro.va) == _plain(pair.va_ja) or _plain(intro.va) in {_plain(a) for a in pair.va_aliases}
        if role_exact and va_exact:
            canonical_ja = intro.rebuild(pair.role_ja, pair.va_ja)
            updated_tr = _sync_chinese_self_intro_translation(
                current_translation, intro, pair, target_language
            )
            return CastValidationResult(
                status="exact",
                intro=intro,
                matched_pair=pair,
                corrected_ja=canonical_ja if canonical_ja != source_text.strip() else "",
                updated_translation=updated_tr,
                confidence=1.0,
                role_similarity=1.0,
                va_similarity=1.0,
            )

    # Score all candidate pairs
    scored: List[Tuple[float, float, float, CastPair]] = []
    best_role_only: Tuple[float, Optional[CastPair]] = (0.0, None)
    best_va_only: Tuple[float, Optional[CastPair]] = (0.0, None)
    for pair in pairs:
        joint, r_sim, v_sim = _score_pair(intro.role, intro.va, pair)
        scored.append((joint, r_sim, v_sim, pair))
        if r_sim > best_role_only[0]:
            best_role_only = (r_sim, pair)
        if v_sim > best_va_only[0]:
            best_va_only = (v_sim, pair)

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_r, top_v, top_pair = scored[0]
    second_score = scored[1][0] if len(scored) >= 2 else 0.0
    margin = top_score - second_score

    # Detect explicit Role–VA cross-pair mismatch (role clearly belongs to A while VA clearly belongs to B)
    role_pair = best_role_only[1]
    va_pair = best_va_only[1]
    if (
        role_pair is not None
        and va_pair is not None
        and best_role_only[0] >= CONFLICT_SINGLE_SIDE_THRESHOLD
        and best_va_only[0] >= CONFLICT_SINGLE_SIDE_THRESHOLD
        and role_pair.role_ja != va_pair.role_ja
        and role_pair.va_ja != va_pair.va_ja
    ):
        return CastValidationResult(
            status="needs_review",
            intro=intro,
            matched_pair=top_pair,
            confidence=top_score,
            role_similarity=top_r,
            va_similarity=top_v,
            review_code="self_intro_cast_mismatch",
            review_message=(
                f"检测到自我介绍句式「{intro.role}{intro.connector}{intro.va}」，"
                f"角色疑似「{role_pair.role_ja}」但声优疑似「{va_pair.va_ja}」，角色—声优关联冲突，请试听原声人工复核"
            ),
        )

    # High-confidence auto-correction gate
    both_sides_ok = (
        min(top_r, top_v) >= HIGH_CONFIDENCE_MIN_SIDE
        or (max(top_r, top_v) >= HIGH_CONFIDENCE_ANCHOR_STRONG and min(top_r, top_v) >= HIGH_CONFIDENCE_ANCHOR_OTHER)
    )
    if top_score >= HIGH_CONFIDENCE_THRESHOLD and both_sides_ok and margin >= HIGH_CONFIDENCE_MARGIN:
        canonical_ja = intro.rebuild(top_pair.role_ja, top_pair.va_ja)
        updated_tr = _sync_chinese_self_intro_translation(
            current_translation, intro, top_pair, target_language
        )
        return CastValidationResult(
            status="auto_corrected",
            intro=intro,
            matched_pair=top_pair,
            corrected_ja=canonical_ja,
            updated_translation=updated_tr,
            confidence=top_score,
            role_similarity=top_r,
            va_similarity=top_v,
        )

    # Low confidence / ambiguous -> flag for manual review with helpful candidate hint
    if top_score >= LOW_CONFIDENCE_HINT_THRESHOLD:
        hint = f"候选：{top_pair.role_ja} / {top_pair.va_ja}，置信度 {int(round(top_score * 100))}%"
        if len(scored) >= 2 and margin < HIGH_CONFIDENCE_MARGIN and scored[1][0] >= LOW_CONFIDENCE_HINT_THRESHOLD:
            alt = scored[1][3]
            hint += f"（与 {alt.role_ja} / {alt.va_ja} 接近）"
        msg = f"检测到自我介绍句式「{intro.role}{intro.connector}{intro.va}」，读音/角色—声优匹配置信度偏低（{hint}），请试听原声人工复核"
    else:
        msg = f"检测到自我介绍句式「{intro.role}{intro.connector}{intro.va}」，未在角色—声优表中找到高置信度匹配，请试听原声人工复核"

    return CastValidationResult(
        status="needs_review",
        intro=intro,
        matched_pair=top_pair if top_score >= LOW_CONFIDENCE_HINT_THRESHOLD else None,
        confidence=top_score,
        role_similarity=top_r,
        va_similarity=top_v,
        review_code="self_intro_cast_review",
        review_message=msg,
    )
