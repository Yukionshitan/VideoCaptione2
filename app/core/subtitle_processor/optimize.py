import atexit
import hashlib
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Union

import retry
from app.core.utils.openai_compat import OpenAI

from app.config import CACHE_PATH
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, compute_basis_status
from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.errors import (
    RowFailure,
    SubtitleProcessError,
    SubtitleValidationError,
    format_row_keys,
    looks_like_nonverbal_or_filler,
    truncate_preview,
)
from app.core.utils import json_repair
from app.core.subtitle_processor.prompt import OPTIMIZER_PROMPT
from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    FatalAPIError,
    LLMRequestRunner,
    RateLimitRegistry,
    close_llm_client,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.term_rules import (
    compute_batch_rules_version,
    mask_texts_for_dnt,
    verify_and_unmask_text,
)
from app.core.utils.logger import setup_logger

logger = setup_logger("subtitle_optimizer")


def is_optimize_protected(seg) -> bool:
    """Return True when a subtitle row must be excluded from automatic optimization."""
    return (
        getattr(seg, "review_status", "") in ("frozen", "ignored")
        or getattr(seg, "edit_origin", "") in ("user_edited", "user_requested")
    )


class SubtitleOptimizer:
    """字幕优化器,支持缓存功能"""

    def __init__(
        self,
        thread_num: int = 5,
        batch_num: int = 10,
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        temperature: float = 0.3,
        timeout: int = 60,
        retry_times: int = 1,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        do_not_translate_rules: Optional[Sequence[Any]] = None,
    ):
        self.do_not_translate_rules: List[Any] = list(do_not_translate_rules or ())
        self._base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self._init_client()
        self._stop_event = threading.Event()
        self._rate_limiter = RateLimitRegistry.get_bucket(
            self._base_url, self._api_key, max_concurrency=thread_num,
        )
        self._request_runner = LLMRequestRunner(
            self._rate_limiter, self._stop_event, logger, stage="optimize", cancel_message="字幕校正已取消",
        )
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.model = model
        self.custom_prompt = custom_prompt
        self.temperature = temperature
        self.timeout = timeout
        self.retry_times = retry_times
        self.is_running = True
        self.update_callback = update_callback
        self.skip_keys: Set[str] = {str(k) for k in (skip_keys or ())}
        self.skip_failed = bool(skip_failed)
        self.use_cache = bool(use_cache)
        self.skipped_rows: List[RowFailure] = []
        self._skip_lock = threading.Lock()
        self._init_thread_pool()
        self.cache_manager = CacheManager(str(CACHE_PATH))

    def _record_skipped(self, items: Iterable[RowFailure]) -> None:
        items_list = list(items)
        if not items_list:
            return
        with self._skip_lock:
            self.skipped_rows.extend(items_list)

    def _init_client(self):
        """初始化OpenAI客户端"""
        self._base_url, self._api_key = normalize_llm_credentials(self._base_url, self._api_key)
        self.client = OpenAI(base_url=self._base_url, api_key=self._api_key, max_retries=0)

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    def optimize_subtitle(self, subtitle_data: Union[str, ASRData]) -> ASRData:
        """优化字幕文件"""
        try:
            self.skipped_rows = []
            self._request_runner.start_pass()
            # 读取字幕文件
            if isinstance(subtitle_data, str):
                asr_data = ASRData.from_subtitle_file(subtitle_data)
            else:
                asr_data = subtitle_data

            # 将ASRData转换为字典格式（跳过已冻结、已忽略及用户手工编辑过的行，避免覆盖人工修正原文）
            subtitle_dict = {
                str(i): seg.text for i, seg in enumerate(asr_data.segments, 1)
                if not is_optimize_protected(seg)
            }

            # 分批处理字幕
            chunks = self._split_chunks(subtitle_dict)

            # 多线程优化
            optimized_dict = self._parallel_optimize(chunks)

            # 创建新的ASRDataSeg列表
            new_segments = self._create_segments(asr_data.segments, optimized_dict)

            return ASRData(new_segments)
        except FatalAPIError:
            self.stop()
            raise
        except SubtitleProcessError as e:
            logger.error(f"优化失败：{str(e)}")
            raise
        except Exception as e:
            logger.error(f"优化失败：{str(e)}")
            raise RuntimeError(f"优化失败：{str(e)}")

    def _split_chunks(self, subtitle_dict: Dict[str, str]) -> List[Dict[str, str]]:
        """将字幕分割成块"""
        items = list(subtitle_dict.items())
        return [
            dict(items[i : i + self.batch_num])
            for i in range(0, len(items), self.batch_num)
        ]

    def _parallel_optimize(self, chunks: List[Dict[str, str]]) -> Dict[str, str]:
        """并行优化所有块"""
        futures = {}
        optimized_dict = {}

        for chunk in chunks:
            if not self.executor:
                raise ValueError("线程池未初始化")
            future = self.executor.submit(self._safe_optimize_chunk, chunk)
            futures[future] = chunk

        for future in as_completed(futures):
            if not self.is_running:
                raise RuntimeError("字幕校正已取消")
            chunk = futures[future]
            try:
                result = future.result()
                if not isinstance(result, dict) or any(
                    not isinstance(result.get(key), str) or not result[key].strip() for key in chunk
                ):
                    self._repair_subtitle(chunk, result)
                optimized_dict.update(result)
                if self.update_callback:
                    self.update_callback(result)
            except FatalAPIError:
                raise
            except Exception as error:
                self.stop()
                if isinstance(error, RuntimeError) and str(error) == "字幕校正已取消":
                    raise
                start_key = next(iter(chunk))
                end_key = next(reversed(chunk))
                if isinstance(error, SubtitleProcessError):
                    raise
                if isinstance(error, SubtitleValidationError):
                    raise SubtitleProcessError(
                        f"字幕 {start_key} 至 {end_key} 校正失败：{error}",
                        stage="optimize",
                        failed_rows=error.failed_rows,
                        chunk_range=(start_key, end_key),
                        raw_response=error.raw_response,
                        suggestion=error.suggestion,
                        skippable=True,
                    ) from error
                active_items = [
                    (k, v) for k, v in chunk.items() if k not in self.skip_keys
                ] or list(chunk.items())
                failed_rows = [
                    RowFailure(
                        row_key=k,
                        stage="optimize",
                        reason=f"接口调用或解析失败：{truncate_preview(str(error), 160)}",
                        original_text=v,
                        suggestion="请检查网络或模型接口状态，也可点击“跳过失败行并继续”保留原文。",
                    )
                    for k, v in active_items
                ]
                raise SubtitleProcessError(
                    f"字幕 {start_key} 至 {end_key} 校正失败：{error}",
                    stage="optimize",
                    failed_rows=failed_rows,
                    chunk_range=(start_key, end_key),
                    suggestion="请检查接口状态或内容过滤限制，也可点击“跳过失败行并继续”保留原文。",
                    skippable=True,
                ) from error

        return optimized_dict

    def _safe_optimize_chunk(self, chunk: Dict[str, str]) -> Dict[str, str]:
        """安全的优化块，包含重试逻辑"""
        for i in range(self.retry_times):
            if not self.is_running:
                raise RuntimeError("字幕校正已取消")
            try:
                return self._optimize_chunk(chunk)
            except FatalAPIError:
                raise
            except Exception as e:
                if not self.is_running or (
                    isinstance(e, RuntimeError) and str(e) == "字幕校正已取消"
                ):
                    raise RuntimeError("字幕校正已取消") from e
                if isinstance(e, BatchTransportError) or i == self.retry_times - 1:
                    if self.skip_failed:
                        active_items = [
                            (k, v) for k, v in chunk.items() if k not in self.skip_keys
                        ]
                        skipped = [
                            RowFailure(
                                row_key=k,
                                stage="optimize",
                                reason=f"已自动跳过校正并保留原文（{truncate_preview(str(e), 120)}）",
                                original_text=v,
                            )
                            for k, v in active_items
                        ]
                        self._record_skipped(skipped)
                        logger.warning(
                            "字幕 %s - %s 校正失败，已自动跳过并保留原文：%s",
                            next(iter(chunk)),
                            next(reversed(chunk)),
                            e,
                        )
                        return dict(chunk)
                    raise
                logger.warning(f"优化重试 {i+1}/{self.retry_times}: {str(e)}")
        return chunk

    def _optimize_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """优化字幕块"""
        start_key = next(iter(subtitle_chunk))
        end_key = next(reversed(subtitle_chunk))
        logger.info(f"[+]正在优化字幕：{start_key} - {end_key}")

        skipped_keys = [k for k in subtitle_chunk if k in self.skip_keys]
        active_chunk = {
            k: v for k, v in subtitle_chunk.items() if k not in self.skip_keys
        }
        if skipped_keys:
            self._record_skipped(
                RowFailure(
                    row_key=k,
                    stage="optimize",
                    reason="已跳过校正（保留原文）",
                    original_text=subtitle_chunk[k],
                )
                for k in skipped_keys
            )
            logger.info(
                "字幕 %s - %s 中跳过 %s（保留原文）",
                start_key,
                end_key,
                format_row_keys(skipped_keys),
            )
        if not active_chunk:
            return dict(subtitle_chunk)

        mask_res = mask_texts_for_dnt(active_chunk, self.do_not_translate_rules)
        prompt_chunk = mask_res.masked_texts if mask_res.has_protections else active_chunk
        user_prompt = f"Correct the following subtitles. Keep the original language, do not translate:\n<input_subtitle>{str(prompt_chunk)}</input_subtitle>"
        prompt_parts = []
        if self.custom_prompt:
            prompt_parts.append(self.custom_prompt)
        if mask_res.has_protections:
            prompt_parts.append(mask_res.prompt_instruction())
        if prompt_parts:
            user_prompt += f"\nReference content:\n<prompt>{chr(10).join(prompt_parts)}</prompt>"

        # 检查缓存
        cache_params: Dict[str, Any] = {
            "temperature": self.temperature,
            "model": self.model,
            "prompt_hash": hashlib.sha256(OPTIMIZER_PROMPT.encode()).hexdigest(),
        }
        if mask_res.has_protections:
            cache_params["dnt_version"] = compute_batch_rules_version(
                mask_result=mask_res, row_order=list(active_chunk.keys())
            )
        # 构建缓存key
        cache_key = f"strict-ids-v2_{user_prompt}"
        cache_result = (
            self.cache_manager.get_llm_result(cache_key, self.model, **cache_params)
            if self.use_cache
            else None
        )

        if cache_result:
            logger.info("使用缓存的优化结果")
            auto_skipped: List[RowFailure] = []
            aligned_active = self._repair_subtitle(
                active_chunk,
                json.loads(cache_result),
                allow_fallback=self.skip_failed,
                skipped_out=auto_skipped,
            )
            if auto_skipped:
                self._record_skipped(auto_skipped)
            return {
                k: (subtitle_chunk[k] if k in self.skip_keys else aligned_active[k])
                for k in subtitle_chunk
            }

        # 构建提示词
        messages = [
            {"role": "system", "content": OPTIMIZER_PROMPT},
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        # 调用API优化
        response = self._request_completion(messages)

        raw_content = response.choices[0].message.content or ""
        # 解析结果
        result: Dict[str, str] = json_repair.loads(raw_content)  # type: ignore

        # 修复字幕对齐
        auto_skipped = []
        try:
            aligned_active = self._repair_subtitle(
                prompt_chunk,
                result,
                allow_fallback=self.skip_failed,
                skipped_out=auto_skipped,
            )
        except SubtitleValidationError as err:
            preview = truncate_preview(raw_content, 400)
            err.raw_response = preview
            logger.warning(
                "字幕 %s - %s 校正返回校验失败：%s | 模型原始返回：%s",
                start_key,
                end_key,
                err,
                preview,
            )
            raise

        # 严格校验并还原禁翻占位符；若某行破坏占位符，绝不破坏原文，安全回退原句且不写缓存
        if mask_res.has_protections:
            for k in list(aligned_active.keys()):
                unmasked = verify_and_unmask_text(
                    aligned_active[k], row_key=k, mask_result=mask_res, allow_soft_match=True
                )
                if unmasked.ok:
                    aligned_active[k] = unmasked.text
                else:
                    logger.warning("字幕校正行 %s 禁翻占位符校验失败，保留原文：%s", k, unmasked.reason)
                    aligned_active[k] = active_chunk[k]
                    auto_skipped.append(
                        RowFailure(
                            row_key=k,
                            stage="optimize",
                            reason=f"校正破坏禁翻保护（已保留原文）：{unmasked.reason}",
                            original_text=active_chunk[k],
                        )
                    )

        if auto_skipped:
            self._record_skipped(auto_skipped)
            logger.warning(
                "字幕 %s - %s 中 %s 校正返回不完整或触发禁翻保护，已保留原文",
                start_key,
                end_key,
                format_row_keys([item.row_key for item in auto_skipped]),
            )
        else:
            # 仅完整通过校验时写入缓存，避免污染后续运行
            self.cache_manager.set_llm_result(
                cache_key,
                json.dumps(aligned_active, ensure_ascii=False),
                self.model,
                **cache_params,
            )

        return {
            k: (subtitle_chunk[k] if k in self.skip_keys else aligned_active[k])
            for k in subtitle_chunk
        }

    def _request_completion(self, messages):
        return self._request_runner.invoke(
            lambda: self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=self.temperature, timeout=self.timeout,
            ),
        )

    @staticmethod
    def _repair_subtitle(
        original: Dict[str, str],
        optimized: Dict[str, str],
        *,
        allow_fallback: bool = False,
        skipped_out: Optional[List[RowFailure]] = None,
    ) -> Dict[str, str]:
        """校验并修复字幕对齐问题，失败时返回具体行号与原因"""
        if not isinstance(optimized, dict):
            type_name = type(optimized).__name__
            preview = truncate_preview(repr(optimized), 120)
            failures = [
                RowFailure(
                    row_key=key,
                    stage="optimize",
                    reason=f"模型返回结果不是有效 JSON 对象（实际类型：{type_name}）",
                    original_text=orig_text,
                    returned_value=preview,
                    suggestion="可能是模型输出格式异常或触发内容过滤，可重试或跳过这些行保留原文。",
                )
                for key, orig_text in original.items()
            ]
            if allow_fallback:
                if skipped_out is not None:
                    skipped_out.extend(failures)
                return dict(original)
            keys_text = format_row_keys(list(original))
            raise SubtitleValidationError(
                f"{keys_text} 校正返回的格式无效（期望 JSON 对象，实际为 {type_name}）",
                stage="optimize",
                failed_rows=failures,
                suggestion="可能是接口返回格式异常或触发内容过滤，可重试或点击“跳过失败行并继续”保留原文。",
            )

        failures: List[RowFailure] = []
        for key, orig_text in original.items():
            nonverbal = looks_like_nonverbal_or_filler(orig_text)
            if key not in optimized:
                reason = (
                    "模型未返回该行编号（常见于纯笑声、语气词或非对白行被校正规则移除）"
                    if nonverbal
                    else "模型未返回该行编号（可能漏行或合并了相邻字幕）"
                )
                suggestion = (
                    "该行疑似纯笑声/语气词，可修改或删除该行，或点击“跳过失败行并继续”保留原文。"
                    if nonverbal
                    else "可检查该行内容后重试，或点击“跳过失败行并继续”保留原文。"
                )
                failures.append(
                    RowFailure(
                        row_key=key,
                        stage="optimize",
                        reason=reason,
                        original_text=orig_text,
                        returned_value="未返回该编号",
                        suggestion=suggestion,
                    )
                )
                continue

            value = optimized[key]
            if not isinstance(value, str):
                failures.append(
                    RowFailure(
                        row_key=key,
                        stage="optimize",
                        reason=f"模型返回了非文本类型（{type(value).__name__}）",
                        original_text=orig_text,
                        returned_value=truncate_preview(repr(value), 80),
                        suggestion="可重试或点击“跳过失败行并继续”保留原文。",
                    )
                )
            elif not value.strip():
                reason = (
                    "模型返回了空白文本（常见于纯笑声、语气词被校正规则清空）"
                    if nonverbal
                    else "模型返回了空白文本"
                )
                suggestion = (
                    "该行疑似纯笑声/语气词，可修改或删除该行，或点击“跳过失败行并继续”保留原文。"
                    if nonverbal
                    else "可检查该行内容后重试，或点击“跳过失败行并继续”保留原文。"
                )
                failures.append(
                    RowFailure(
                        row_key=key,
                        stage="optimize",
                        reason=reason,
                        original_text=orig_text,
                        returned_value='""（空白）',
                        suggestion=suggestion,
                    )
                )

        if failures:
            if allow_fallback:
                if skipped_out is not None:
                    skipped_out.extend(failures)
                return {
                    key: (
                        optimized[key]
                        if isinstance(optimized.get(key), str) and optimized[key].strip()
                        else original[key]
                    )
                    for key in original
                }

            if len(failures) == 1:
                first = failures[0]
                msg = f"第 {first.row_key} 行（{truncate_preview(first.original_text, 28)}）{first.reason}"
                suggestion = first.suggestion
            else:
                first = failures[0]
                keys_text = format_row_keys([f.row_key for f in failures])
                msg = f"{keys_text} 校正返回的编号或原文不完整（例如第 {first.row_key} 行：{first.reason}）"
                suggestion = first.suggestion or "可点击“定位失败行”检查异常字幕，或跳过这些行保留原文继续处理。"
            raise SubtitleValidationError(
                msg,
                stage="optimize",
                failed_rows=failures,
                suggestion=suggestion,
            )

        return {key: optimized[key] for key in original}

    @staticmethod
    def _create_segments(
        original_segments: List[ASRDataSeg],
        optimized_dict: Dict[str, str],
    ) -> List[ASRDataSeg]:
        """创建新的字幕段，保留原始 ASR 听写、行版本与词级血缘字段。"""
        result: List[ASRDataSeg] = []
        for i, seg in enumerate(original_segments, 1):
            new_text = optimized_dict.get(str(i), seg.text)
            changes: Dict[str, Any] = {"text": new_text}
            if not seg.original_asr_text:
                changes["original_asr_text"] = seg.text
            if new_text != seg.text and seg.translated_text:
                changes["basis_status"] = compute_basis_status(
                    new_text,
                    translated_text=seg.translated_text,
                    translation_basis=seg.translation_basis,
                    basis_text_hash=seg.basis_text_hash,
                    corrected_text=seg.corrected_text,
                )
            result.append(seg.copy_with(**changes))
        return result

    def stop(self):
        """停止优化器"""
        if not self.is_running:
            return

        logger.info("正在停止优化器...")
        self.is_running = False
        self._stop_event.set()
        atexit.unregister(self.stop)
        if hasattr(self, "executor") and self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"关闭线程池时出错：{str(e)}")
            finally:
                self.executor = None
        close_llm_client(getattr(self, "client", None), logger)
