"""Non-Japanese-friendly subtitle review triage, plain-Chinese diagnostics,
and strictly read-only LLM Chinese context comparison assistant.

Safety invariants:
1. Strictly read-only: NEVER mutates official subtitles, Layer 1 raw_evidence,
   Layer 3 subtitle_projection, or project glossary/knowledge base.
2. All LLM outputs are presented purely as advisory Chinese explanations so users
   who do not speak the source language (e.g., Japanese) can judge fit against
   surrounding Chinese dialogue; final adoption always requires explicit user action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from app.core.utils.openai_compat import OpenAI

from app.config import CACHE_PATH
from app.core.bk_asr.asr_data import compute_basis_text_hash, is_translation_basis_mismatched
from app.core.bk_asr.asr_verifier import compute_kana_similarity
from app.core.entities import SubtitleConfig, TranslatorServiceEnum
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.rate_limit import (
    FatalAPIError,
    LLMRequestRunner,
    RateLimitRegistry,
    classify_fatal_api_error,
    close_llm_client,
    extract_cached_prompt_tokens,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.segment_cache import normalize_provider_id
from app.core.utils.cancellation import check_cancelled
from app.core.utils.json_repair import loads as repair_json_loads
from app.core.utils.logger import setup_logger

# Existing extensions import the review API from this module.
from app.core.subtitle_processor.review_policy import (  # noqa: F401
    CATEGORY_ALIGNMENT, CATEGORY_MISSING, CATEGORY_RECOGNITION, CATEGORY_TRANSLATION,
    PRIORITY_HIGH, PRIORITY_LOW, PRIORITY_MEDIUM, PRIORITY_ORDER,
    ReviewQueueItem, effective_char_count, humanize_reason_codes, humanize_verifier_evidence,
    _same_subtitle_text,
    PRIORITY_LABELS, OVERLONG_ALIGNMENT_MS,
)
from app.core.subtitle_processor.review_queue import (  # noqa: F401
    build_review_queue, verification_region_items, _OVERLONG_GREETING_RE,
)

logger = setup_logger("review_assistant")


@dataclass
class CandidateComparisonResult:
    """Strictly read-only Chinese gloss & contextual comparison for non-Japanese speakers."""

    meaning_a: str = ""
    meaning_b: str = ""
    difference_summary: str = ""
    recommendation: str = "uncertain"  # "A" | "B" | "same" | "uncertain" | "single"
    reason: str = ""
    confidence: str = "medium"  # "high" | "medium" | "low"
    used_llm: bool = False
    kana_similarity: Optional[float] = None
    warning: str = ""

    @classmethod
    def single_reading(cls, *, meaning_a="", meaning_b="", used_llm=False, warning=""):
        return cls(
            meaning_a=meaning_a, meaning_b=meaning_b, used_llm=used_llm, warning=warning,
            difference_summary="仅有一版，无法交叉验证", recommendation="single", confidence="low",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meaning_a": str(self.meaning_a or ""),
            "meaning_b": str(self.meaning_b or ""),
            "difference_summary": str(self.difference_summary or ""),
            "recommendation": str(self.recommendation or "uncertain"),
            "reason": str(self.reason or ""),
            "confidence": str(self.confidence or "medium"),
            "used_llm": bool(self.used_llm),
            "kana_similarity": self.kana_similarity,
            "warning": str(self.warning or ""),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateComparisonResult":
        rec = str(data.get("recommendation") or "uncertain").strip()
        if rec not in ("A", "B", "same", "uncertain", "single"):
            rec = "uncertain"
        conf = str(data.get("confidence") or "medium").strip().lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        sim = data.get("kana_similarity")
        if sim is not None:
            try:
                sim = float(sim)
            except (TypeError, ValueError):
                sim = None
        return cls(
            meaning_a=str(data.get("meaning_a") or "").strip(),
            meaning_b=str(data.get("meaning_b") or "").strip(),
            difference_summary=str(data.get("difference_summary") or "").strip(),
            recommendation=rec,
            reason=str(data.get("reason") or "").strip(),
            confidence=conf,
            used_llm=bool(data.get("used_llm", True)),
            kana_similarity=sim,
            warning=str(data.get("warning") or "").strip(),
        )

    def format_display(self, label_a: str = "候选 A", label_b: str = "候选 B") -> str:
        lines: List[str] = []
        if self.meaning_a:
            lines.append(f"• {label_a} 中文参考：{self.meaning_a}")
        if self.meaning_b:
            lines.append(f"• {label_b} 中文参考：{self.meaning_b}")
        if self.recommendation == "single":
            lines.append(self.difference_summary)
            if self.warning:
                lines.append(f"• 提示：{self.warning}")
            return "\n".join(lines)
        if self.difference_summary:
            lines.append(f"• 差异说明：{self.difference_summary}")
        rec_map = {
            "A": f"倾向「{label_a}」",
            "B": f"倾向「{label_b}」",
            "same": "两版意思基本一致（通常无需修改）",
            "uncertain": "仅凭文本较难定夺（建议试听或保守保留）",
        }
        conf_map = {"high": "把握较高", "medium": "供参考", "low": "把握偏低"}
        rec_text = rec_map.get(self.recommendation, rec_map["uncertain"])
        conf_text = conf_map.get(self.confidence, "供参考")
        reason_tail = f"：{self.reason}" if self.reason else ""
        lines.append(f"• 语境建议（{conf_text}）：{rec_text}{reason_tail}")
        if self.warning:
            lines.append(f"• 提示：{self.warning}")
        return "\n".join(lines)


_COMPARE_SYSTEM_PROMPT = """你是一位专门协助不懂外语（如不懂日语）的用户审核字幕的中文顾问。
你的输出**仅供人工只读参考**，帮助用户凭中文前后剧情判断哪一版识别原文更合理，或单条候选原文在中文语境下是否通顺。

严格要求：
1. 只输出一个合法 JSON 对象，不要 markdown 代码块或额外解释。
2. JSON 字段固定为：
   - "meaning_a": 字符串，候选 A 的简明直白中文意思（无候选 A 则空字符串）
   - "meaning_b": 字符串，候选 B 的简明直白中文意思（无候选 B 则空字符串）
   - "difference_summary": 字符串，用 1 句大白话指出两版在中文意思上的区别；若只有一版，说明它和前后剧情衔接得顺不顺
   - "recommendation": 只能是 "A"、"B"、"same"、"uncertain" 之一
   - "reason": 字符串，结合前后中文剧情给出 1-2 句判断依据；若证据不足诚实回答 "uncertain"，不要编造
   - "confidence": 只能是 "high"、"medium"、"low" 之一
3. 严禁盲信任一语音模型；如果是明显片尾套话/静音幻觉/复读，请在 reason 中直接提醒用户可能是幻觉。"""


def _format_context_lines(lines: Sequence[Tuple[str, str]], heading: str) -> str:
    if not lines:
        return f"{heading}：（无）"
    rendered = []
    for orig, trans in lines:
        o = (orig or "").strip()
        t = (trans or "").strip()
        if o and t:
            rendered.append(f"  - 原文：{o} ｜ 译文：{t}")
        elif t:
            rendered.append(f"  - 译文：{t}")
        elif o:
            rendered.append(f"  - 原文：{o}")
    return f"{heading}：\n" + ("\n".join(rendered) if rendered else "（无）")


def _local_kana_fallback(
    text_a: str,
    text_b: str,
    warning: str = "",
) -> CandidateComparisonResult:
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a or not b:
        return CandidateComparisonResult.single_reading(warning=warning)
    if _same_subtitle_text(a, b):
        return CandidateComparisonResult(
            difference_summary="两版原文经假名和空白规范化后相同。",
            recommendation="same",
            reason="两版保留了相同的用词和标点。",
            confidence="high",
            used_llm=False,
            kana_similarity=1.0,
            warning=warning,
        )
    sim = compute_kana_similarity(a, b)
    diff = (
        f"两版读音相似度 {sim:.0%}。请结合语境核对用词、肯定或否定等差异。"
        if sim is not None
        else "无法比对日语读音。"
    )
    return CandidateComparisonResult(
        difference_summary=diff,
        recommendation="uncertain",
        reason="未能调用大模型生成中文直译，请先试听原声或配置 OpenAI 兼容大模型后再试。",
        confidence="low",
        used_llm=False,
        kana_similarity=sim,
        warning=warning,
    )


COMPARE_CACHE_VERSION = "compare-zh-v1"


def _is_unconfigured_or_public_aux_llm(subtitle_config: Optional[SubtitleConfig]) -> bool:
    if subtitle_config is None:
        return True
    service = subtitle_config.translator_service or TranslatorServiceEnum.OPENAI
    base_url_raw = str(subtitle_config.base_url or "").strip()
    api_key_raw = str(subtitle_config.api_key or "").strip()
    is_public_endpoint = (
        "ddg.bkfeng.top" in base_url_raw.lower()
        or api_key_raw == "please-do-not-use-for-personal-purposes"
    )
    return service != TranslatorServiceEnum.OPENAI and (
        not (base_url_raw and subtitle_config.llm_model) or is_public_endpoint
    )


def compare_candidates_in_chinese(
    *,
    label_a: str,
    text_a: str,
    label_b: str = "",
    text_b: str = "",
    current_translation: str = "",
    before_context: Sequence[Tuple[str, str]] = (),
    after_context: Sequence[Tuple[str, str]] = (),
    subtitle_config: Optional[SubtitleConfig] = None,
    custom_prompt: str = "",
    client: Any = None,
    timeout: float = 25.0,
    stop_event: Optional[threading.Event] = None,
    use_cache: Optional[bool] = None,
    cache_manager: Any = None,
) -> CandidateComparisonResult:
    """Compare one or two source-language candidates in plain Chinese using surrounding dialogue."""
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a and not b:
        return CandidateComparisonResult(
            difference_summary="当前没有可供对比的候选原文。",
            recommendation="uncertain",
            reason="可先点「试听」或「重听选中行」。",
            confidence="low",
        )

    if a and b and a == b and current_translation:
        return CandidateComparisonResult(
            meaning_a=current_translation.strip(),
            meaning_b=current_translation.strip(),
            difference_summary="两版原文完全相同。",
            recommendation="same",
            reason="两版原文无差异，中文译文不变。",
            confidence="high",
            used_llm=False,
            kana_similarity=1.0,
        )

    if subtitle_config is None and client is None:
        return _local_kana_fallback(a, b, warning="未提供 LLM 配置，无法生成中文释义。")

    own_client = False
    model = "gpt-4o-mini"
    base_url = ""
    api_key = ""
    if client is None:
        if _is_unconfigured_or_public_aux_llm(subtitle_config):
            return _local_kana_fallback(
                a, b, warning="当前翻译服务不是大模型接口，请在设置中配置个人 LLM 后使用中文语境对比。"
            )
        try:
            base_url, api_key = normalize_llm_credentials(
                subtitle_config.base_url, subtitle_config.api_key
            )
        except ValueError as exc:
            return _local_kana_fallback(a, b, warning=f"LLM 配置未就绪（{exc}），无法生成中文释义。")
        model = (subtitle_config.llm_model or "").strip() or "gpt-4o-mini"
        own_client = True
    elif subtitle_config is not None:
        model = (subtitle_config.llm_model or "").strip() or model
        base_url = str(subtitle_config.base_url or "")

    user_parts = [
        _format_context_lines(before_context, "前文语境"),
        "\n待核对内容：",
        f"  - {label_a or '候选 A'}：{a or '（无读数）'}",
    ]
    if b or label_b:
        user_parts.append(f"  - {label_b or '候选 B'}：{b or '（无读数）'}")
    if not a or not b:
        field = "meaning_a" if a else "meaning_b"
        user_parts.append(f"只看文本，未核对音频。结合前后文将这条读数的中文释义填入 {field}，另一版释义留空。")
    if current_translation:
        user_parts.append(f"  - 当前表格中文译文：{current_translation.strip()}")
    user_parts.append("")
    user_parts.append(_format_context_lines(after_context, "后文语境"))
    if custom_prompt and custom_prompt.strip():
        user_parts.append(f"\n作品背景与专名参考：\n{custom_prompt.strip()[:1200]}")

    user_prompt = "\n".join(user_parts)
    if use_cache is not None:
        should_cache = bool(use_cache)
    elif not own_client and cache_manager is None:
        should_cache = False
    else:
        should_cache = bool(getattr(subtitle_config, "use_cache", True))

    cache_params = {
        "op": "review_compare_zh",
        "version": COMPARE_CACHE_VERSION,
        "provider": normalize_provider_id(base_url),
        "prompt_hash": hashlib.sha256(_COMPARE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
    }
    resolved_cache = cache_manager
    own_cache = False
    if should_cache:
        try:
            if resolved_cache is None:
                resolved_cache = CacheManager(CACHE_PATH)
                own_cache = True
            cached_raw = resolved_cache.get_llm_result(user_prompt, model, **cache_params)
            if cached_raw:
                cached_parsed = json.loads(cached_raw)
                if isinstance(cached_parsed, dict):
                    if own_cache and resolved_cache is not None:
                        try:
                            resolved_cache.db_manager.close()
                        except Exception:
                            pass
                    return CandidateComparisonResult.from_dict(cached_parsed)
        except Exception as exc:
            logger.debug("读取中文对比缓存失败，改为实时请求：%s", exc)

    if own_client:
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    try:
        check_cancelled()

        def send():
            return client.chat.completions.create(
                model=model, temperature=0.1,
                messages=[
                    {"role": "system", "content": _COMPARE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )

        if own_client:
            bucket = RateLimitRegistry.get_bucket(base_url, api_key, max_concurrency=subtitle_config.thread_num)
            runner = LLMRequestRunner(
                bucket, stop_event or threading.Event(), logger, stage="review", cancel_message="对比已取消",
            )
            resp = runner.invoke(send, metric_field="compare_requests", max_rate_limit_retries=1, max_transient_retries=1)
        else:
            resp = send()
        check_cancelled()
        cached_pt = extract_cached_prompt_tokens(getattr(resp, "usage", None))
        if cached_pt > 0:
            logger.debug("中文语境对比命中服务端 Prompt Cache: cached_prompt_tokens=%d", cached_pt)
        raw_content = ""
        if getattr(resp, "choices", None):
            msg = getattr(resp.choices[0], "message", None)
            raw_content = (getattr(msg, "content", None) or "").strip()
        parsed = repair_json_loads(raw_content) if raw_content else None
        if not isinstance(parsed, dict):
            return _local_kana_fallback(a, b, warning="模型未返回标准 JSON，无法取得中文释义。")

        rec = str(parsed.get("recommendation") or "uncertain").strip()
        if rec not in ("A", "B", "same", "uncertain"):
            rec = "uncertain"
        conf = str(parsed.get("confidence") or "medium").strip().lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        meaning_a = str(parsed.get("meaning_a") or "").strip() if a else ""
        meaning_b = str(parsed.get("meaning_b") or "").strip() if b else ""
        if a and b:
            result = CandidateComparisonResult(
                meaning_a=meaning_a, meaning_b=meaning_b,
                difference_summary=str(parsed.get("difference_summary") or "").strip(),
                recommendation=rec, reason=str(parsed.get("reason") or "").strip(),
                confidence=conf, used_llm=True, kana_similarity=compute_kana_similarity(a, b),
            )
        else:
            result = CandidateComparisonResult.single_reading(meaning_a=meaning_a, meaning_b=meaning_b, used_llm=True)
        if should_cache and resolved_cache is not None and result.used_llm and not result.warning:
            try:
                resolved_cache.set_llm_result(
                    user_prompt,
                    json.dumps(result.to_dict(), ensure_ascii=False),
                    model,
                    **cache_params,
                )
            except Exception as exc:
                logger.debug("写入中文对比缓存失败：%s", exc)
        return result
    except Exception as exc:
        check_cancelled()
        logger.warning("中文语境对比调用失败：%s", exc)
        return _local_kana_fallback(a, b, warning=f"大模型请求失败（{str(exc)[:100]}），已回退本地比对。")
    finally:
        if own_client and client is not None:
            close_llm_client(client, logger)
        if own_cache and resolved_cache is not None:
            try:
                resolved_cache.db_manager.close()
            except Exception:
                pass


_CHINESE_TARGET_LANGUAGES = frozenset({"简体中文", "繁体中文"})


def is_chinese_target_language(target_language: Any) -> bool:
    """Return True when the project's target translation language is Simplified or Traditional Chinese."""
    if target_language is None:
        return False
    value = getattr(target_language, "value", target_language)
    return str(value or "").strip() in _CHINESE_TARGET_LANGUAGES


_BATCH_GLOSS_SYSTEM_PROMPT = """你是一位专门协助不懂外语（如不懂日语）用户的字幕复听中文译者与审校顾问。
用户对部分字幕做了二次重听，得到若干声学候选原文。请先**严格依据每个候选原文自身的真实字面含义**给出自然中文译文，再结合前后句语境（before / after）与作品背景客观判断其契合度。

重要防偏置原则：
- **严禁为了迎合语境强行编造或曲解字面含义**（例如将与语境无关的日语汉字词「金剛」「銀行」强行译成「好硬」或拟声词）；若候选字面意思不通顺，请如实直译其字面含义并将 fit 标为 "unlikely"。
- 若输入同时提供了 original_asr_text（原始语音识别）与 unverified_edited_text（未经人工确认的改写文本），绝不可将未经确认的改写文本或旧译文当作真值来否定真实声学候选；当声学候选与 original_asr_text 读音吻合且符合前后语境时，即使它与 unverified_edited_text 不同，也不应仅因此标为 "unlikely"。
- 若输入仅有 current_text（未标记为未确认改写），也只将其视作待核查的现有字幕参考，综合声学候选与前后剧情客观评判。

严格要求：
1. 只输出一个合法 JSON 对象，不要 markdown 代码块或多余文字。
2. 输出格式固定为：
   {
     "items": [
       {
         "id": "输入中的 id",
         "glosses": [
           {
             "text": "原样抄录对应候选原文",
             "chinese": "严格忠于该候选字面意思、自然口语化的中文字幕译文（不要加括号解释、出处说明或点评）",
             "fit": "good | possible | unlikely",
             "note": "不超过 18 字的契合度或幻觉提醒（如：契合前文话题 / 疑似片尾套话 / 疑似听错人名 / 实词与语境不符）"
           }
         ]
       }
     ]
   }
3. "chinese" 字段必须干净自然、忠实于对应候选文本本身，严禁无中生有或跨义项脑补；所有解释、提醒、语气说明只写在 "note" 字段里。
4. 严禁虚构不存在的 id；如果是明显套话、复读、与上下文无关的胡言乱语、字面意思与剧情明显违和的同音错词，或把前后句/术语表已确认的人名与专名误听成无关词，fit 必须标为 "unlikely"。"""


_UNTRUSTED_BASIS_STATUSES = ("mismatch", "source_changed")


def _row_source_trust(row: Dict[str, Any]) -> Tuple[str, str, bool, bool]:
    """Return ``(original_asr, current_source, confirmed, unverified)`` for one table row.

    A rewrite counts as confirmed only after a concrete per-row action: an explicit
    low-risk relisten choice of this wording, or a manual edit that is not simply an
    adopted model proposal. Freezing a batch does not prove anyone checked each word.
    """
    current = str(row.get("original_subtitle") or "").strip()
    original = str(row.get("original_asr_text") or "").strip() or current
    rewritten = bool(original and current and original != current)
    choice = row.get("relisten_choice") if isinstance(row.get("relisten_choice"), dict) else {}
    heard = bool(
        choice
        and str(choice.get("text") or "").strip() == current
        and choice.get("explicit")
        and not choice.get("high_risk")
    )
    decision = str(row.get("correction_decision") or "")
    decision_text = str(row.get("correction_decision_text") or "").strip()
    adopted_proposal = decision == "accepted" and decision_text in ("", current)
    legacy_unverified_adopt = False
    if (
        rewritten
        and not heard
        and not adopted_proposal
        and decision == "pending"
        and row.get("edit_origin") == "user_edited"
    ):
        # Legacy adopt_corrected_text wrote edit_origin="user_edited" while leaving
        # correction_decision="pending". Treat high-risk phonetic rewrites in that
        # shape as unverified until confirmed by an explicit low-risk relisten choice.
        from app.core.subtitle_processor.translation_alignment import _classify_proposed_correction_risk

        risk = _classify_proposed_correction_risk(original, current, is_japanese=False)
        if risk is not None and risk[1] == "high":
            legacy_unverified_adopt = True
    typed = (
        row.get("edit_origin") in ("user_edited", "user_requested")
        and not adopted_proposal
        and not legacy_unverified_adopt
    )
    if not rewritten:
        return original, current, row.get("review_status") == "frozen" or heard, False
    confirmed = heard or typed
    return original, current, confirmed, not confirmed


def _row_translation_trusted(row: Dict[str, Any], current: str, unverified: bool) -> bool:
    """A translation may be shown to the scorer only if it was made from the wording on screen."""
    translation = str(row.get("translated_subtitle") or "").strip()
    if not translation or unverified or row.get("review_status") == "ignored":
        return False
    if str(row.get("basis_status") or "") in _UNTRUSTED_BASIS_STATUSES:
        return False
    if row.get("translation_basis") == "proposed_correction":
        return False
    basis_hash = row.get("basis_text_hash") or compute_basis_text_hash(row.get("basis_text") or "")
    return not is_translation_basis_mismatched(current, basis_hash)


def relisten_context_for_rows(
    subtitle_rows: Dict[str, Dict[str, Any]],
    source_rows: Sequence[int],
    *,
    window: int = 2,
    span: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Build the context fields of one relisten scoring request from table rows.

    Rows whose wording is an unverified rewrite contribute their original ASR text,
    and translations made from a pending proposal or an unverified rewrite are left
    out, for both the target rows and their neighbours.
    """
    empty = {
        "before": [],
        "after": [],
        "current_translation": "",
        "original_asr_text": "",
        "source_confirmed": False,
        "source_unverified": False,
    }
    if not subtitle_rows or (not source_rows and span is None):
        return empty
    keys = list(subtitle_rows.keys())
    targets = [i for i in sorted(set(source_rows)) if 0 <= i < len(keys)]
    if any(subtitle_rows[keys[i]].get("review_status") == "ignored" for i in targets):
        return empty

    def neighbour(i: int) -> Tuple[str, str]:
        row = subtitle_rows[keys[i]]
        original, current, _confirmed, unverified = _row_source_trust(row)
        text = original if unverified else current
        translation = (
            str(row.get("translated_subtitle") or "").strip()
            if _row_translation_trusted(row, current, unverified)
            else ""
        )
        return text, translation

    def take(indices):
        result = []
        for i in indices:
            if len(result) >= window:
                break
            if subtitle_rows[keys[i]].get("review_status") != "ignored":
                result.append(neighbour(i))
        return result

    if not targets:
        if span is None:
            return empty
        # Rowless gaps have no editable target. Use the closest non-overlapping cues.
        timed = [(i, row) for i, row in enumerate(subtitle_rows.values())
                 if row.get("start_time") is not None and row.get("end_time") is not None]
        left = sorted(((r["end_time"], i) for i, r in timed if r["end_time"] <= span[0]), reverse=True)
        right = sorted((r["start_time"], i) for i, r in timed if r["start_time"] >= span[1])
        return dict(empty, before=take(i for _, i in left)[::-1], after=take(i for _, i in right))
    before = take(range(targets[0] - 1, -1, -1))[::-1]
    after = take(range(targets[-1] + 1, len(keys)))
    trust = [_row_source_trust(subtitle_rows[keys[i]]) for i in targets]
    translations = [
        str(subtitle_rows[keys[i]].get("translated_subtitle") or "").strip()
        if _row_translation_trusted(subtitle_rows[keys[i]], current, unverified)
        else None
        for i, (_original, current, _confirmed, unverified) in zip(targets, trust)
    ]
    # One untrusted part makes the joined translation misleading, so drop it whole.
    current_translation = (
        " ".join(t for t in translations if t) if all(t is not None for t in translations) else ""
    )
    return {
        "before": before,
        "after": after,
        "current_translation": current_translation.strip(),
        "original_asr_text": " / ".join(original for original, *_ in trust).strip(),
        "source_confirmed": all(confirmed for _o, _c, confirmed, _u in trust),
        "source_unverified": any(unverified for *_rest, unverified in trust),
    }


def comparison_context(rows, item: ReviewQueueItem, window=2):
    """Resolve the same live targets for both review pages, including frozen cues."""
    targets = item.live_region_rows(rows, include_frozen=True) if item.is_verification_region else []
    if not item.is_verification_region and item.row_index >= 0:
        index = item.row_index
        if item.segment_id and rows.get(str(index + 1), {}).get("segment_id") != item.segment_id:
            index = next((i for i, r in enumerate(rows.values()) if r.get("segment_id") == item.segment_id), -1)
        if index >= 0:
            targets = [index]
    return relisten_context_for_rows(rows, targets, window=window, span=(item.start_ms, item.end_ms))


def gloss_candidates_batch_in_chinese(
    requests: Sequence[Dict[str, Any]],
    *,
    subtitle_config: Optional[SubtitleConfig] = None,
    custom_prompt: str = "",
    target_language: Any = None,
    client: Any = None,
    timeout: float = 30.0,
    stop_event: Optional[threading.Event] = None,
    chunk_size: int = 15,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Batch-translate multi-pass ASR candidates into read-only Chinese glosses in one LLM call.

    Each request dict:
        {"id": str, "before": [(orig, zh), ...], "after": [(orig, zh), ...],
         "current_text": str, "current_translation": str, "candidates": [str, ...]}

    Returns:
        {request_id: {candidate_text: {"chinese": str, "fit": str, "note": str}}}
    """
    valid_reqs = [
        req for req in (requests or ())
        if req.get("id") and any((c or "").strip() for c in (req.get("candidates") or ()))
    ]
    if not valid_reqs or (subtitle_config is None and client is None):
        return {}

    own_client = client is None
    model = "gpt-4o-mini"
    base_url = ""
    api_key = ""
    if own_client:
        if _is_unconfigured_or_public_aux_llm(subtitle_config):
            return {}
        try:
            base_url, api_key = normalize_llm_credentials(subtitle_config.base_url, subtitle_config.api_key)
        except ValueError:
            return {}
        model = (subtitle_config.llm_model or "").strip() or "gpt-4o-mini"
    elif subtitle_config is not None:
        model = (subtitle_config.llm_model or "").strip() or model

    payload_items = []
    for req in valid_reqs:
        cands = []
        seen = set()
        for c in req.get("candidates") or ():
            s = (c or "").strip()
            if s and s not in seen:
                seen.add(s)
                cands.append(s)
        if not cands:
            continue
        orig_asr = (req.get("original_asr_text") or "").strip()
        cur_txt = (req.get("current_text") or "").strip()
        cur_tr = (req.get("current_translation") or "").strip()
        source_unverified = bool(req.get("source_unverified")) or bool(
            orig_asr and cur_txt and orig_asr != cur_txt and not bool(req.get("source_confirmed"))
        )
        entry_payload: Dict[str, Any] = {
            "id": str(req["id"]),
            "before": [f"{t or o}" for o, t in (req.get("before") or ())[-2:] if (t or o).strip()],
            "after": [f"{t or o}" for o, t in (req.get("after") or ())[:2] if (t or o).strip()],
            "candidates": cands,
        }
        if source_unverified and orig_asr:
            entry_payload["original_asr_text"] = orig_asr
            if cur_txt and cur_txt != orig_asr:
                entry_payload["unverified_edited_text"] = cur_txt
        else:
            entry_payload["current_text"] = cur_txt
            if cur_tr:
                entry_payload["current_translation"] = cur_tr
            if orig_asr and orig_asr != cur_txt:
                entry_payload["original_asr_text"] = orig_asr
        payload_items.append(entry_payload)
    if not payload_items:
        return {}

    resolved_lang = target_language
    if not resolved_lang and subtitle_config is not None:
        resolved_lang = getattr(subtitle_config, "target_language", None)
    resolved_lang_str = str(getattr(resolved_lang, "value", resolved_lang) or "").strip()
    system_prompt = _BATCH_GLOSS_SYSTEM_PROMPT
    if resolved_lang_str == "繁体中文":
        system_prompt += '\n5. 所有 "chinese" 译文必须输出自然流畅的繁体中文，且句末不要加中文句号或逗号。'
    else:
        system_prompt += '\n5. 所有 "chinese" 译文必须严格输出自然流畅的简体中文（禁止混入繁体字），且句末不要加中文句号或逗号。'

    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    step = max(1, int(chunk_size or 15))
    prompt_suffix = (
        f"\n\n作品背景与专名参考：\n{custom_prompt.strip()[:1200]}"
        if custom_prompt and custom_prompt.strip()
        else ""
    )
    try:
        check_cancelled()
        if own_client:
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
            bucket = RateLimitRegistry.get_bucket(base_url, api_key, max_concurrency=subtitle_config.thread_num)
            runner = LLMRequestRunner(
                bucket, stop_event or threading.Event(), logger, stage="review", cancel_message="中文参考已取消",
            )
        else:
            runner = None

        total_items = len(payload_items)
        for offset in range(0, total_items, step):
            check_cancelled()
            chunk = payload_items[offset:offset + step]
            user_content = json.dumps({"items": chunk}, ensure_ascii=False) + prompt_suffix

            def send(content=user_content):
                return client.chat.completions.create(
                    model=model,
                    temperature=0.1,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ],
                )

            try:
                if runner is not None:
                    resp = runner.invoke(
                        send,
                        metric_field="batch_gloss_requests",
                        max_rate_limit_retries=1,
                        max_transient_retries=1,
                    )
                else:
                    resp = send()
                check_cancelled()
                raw = ""
                if getattr(resp, "choices", None):
                    msg = getattr(resp.choices[0], "message", None)
                    raw = (getattr(msg, "content", None) or "").strip()
                parsed = repair_json_loads(raw) if raw else None
                if isinstance(parsed, dict):
                    for entry in parsed.get("items") or ():
                        if not isinstance(entry, dict):
                            continue
                        rid = str(entry.get("id") or "")
                        if not rid:
                            continue
                        gloss_map: Dict[str, Dict[str, str]] = {}
                        raw_glosses = entry.get("glosses")
                        if isinstance(raw_glosses, list):
                            for g in raw_glosses:
                                if not isinstance(g, dict):
                                    continue
                                txt = str(g.get("text") or "").strip()
                                zh = str(g.get("chinese") or "").strip()
                                fit = str(g.get("fit") or "possible").strip().lower()
                                if fit not in ("good", "possible", "unlikely"):
                                    fit = "possible"
                                note = str(g.get("note") or "").strip()
                                if txt and zh:
                                    gloss_map[txt] = {"chinese": zh, "fit": fit, "note": note}
                        elif isinstance(raw_glosses, dict):
                            for txt, val in raw_glosses.items():
                                if isinstance(val, dict):
                                    zh = str(val.get("chinese") or "").strip()
                                    fit = str(val.get("fit") or "possible").strip().lower()
                                    note = str(val.get("note") or "").strip()
                                else:
                                    zh, fit, note = str(val or "").strip(), "possible", ""
                                if txt and zh:
                                    gloss_map[str(txt).strip()] = {"chinese": zh, "fit": fit, "note": note}
                        if gloss_map:
                            out[rid] = gloss_map
            except FatalAPIError:
                raise
            except Exception as chunk_exc:
                fatal = classify_fatal_api_error(chunk_exc)
                if fatal is not None:
                    raise fatal from None
                check_cancelled()
                logger.warning(
                    "批量生成重听候选中文参考分批失败 (%d–%d/%d)：%s",
                    offset + 1,
                    min(offset + len(chunk), total_items),
                    total_items,
                    chunk_exc,
                )
            if progress is not None:
                try:
                    progress(min(offset + len(chunk), total_items), total_items)
                except Exception:
                    pass
        return out
    except FatalAPIError as exc:
        logger.warning("批量生成重听候选中文参考因不可重试接口错误中止：%s", exc)
        return out
    except Exception as exc:
        check_cancelled()
        logger.warning("批量生成重听候选中文参考失败：%s", exc)
        return out
    finally:
        if own_client and client is not None:
            close_llm_client(client, logger)

