import atexit
import hashlib
from string import Template
from typing import Callable, Dict, Iterable, Optional, List, Any, Set, Union
import logging
from pathlib import Path
import os
import threading
import retry
from concurrent.futures import ThreadPoolExecutor, as_completed
from abc import ABC, abstractmethod
from enum import Enum
from openai import APIStatusError, OpenAI
import json
from dataclasses import dataclass
from functools import lru_cache
import signal
import requests
import re
import html
from urllib.parse import quote

import time
from app.core.entities import LANGUAGES
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    compute_basis_status,
    compute_basis_text_hash,
)
from app.core.subtitle_processor.errors import (
    RowFailure,
    SubtitleProcessError,
    SubtitleValidationError,
    format_row_keys,
    truncate_preview,
)
from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    FatalAPIError,
    LLMRequestRunner,
    OVERLOAD_STATUSES,
    RateLimitRegistry,
    TranslationMetrics,
    close_llm_client,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.segment_cache import (
    BatchContextSnapshot,
    build_translation_request,
    persist_healthy_segment_cache,
)
from app.core.subtitle_processor.segment_identity import (
    build_request_id_map,
    ensure_segment_ids,
)
from app.core.subtitle_processor.translation_chunker import (
    ChunkingConfig,
    TranslationChunk,
    chunk_subtitle_rows,
)
from app.core.subtitle_processor.cast_validator import (
    CastPair,
    resolve_cast_pairs,
    validate_self_intro,
)
from app.core.subtitle_processor.translation_alignment import (
    RiskFlag,
    RowIssue,
    TranslationRow,
    alignment_issues,
    apply_sequence_risk_notes,
    assess_content_risks,
    high_confidence_l3_candidates,
    make_translation_row,
    plausible_columns,
    same_wording,
)
from app.core.subtitle_processor.prompt import (
    TRANSLATE_PROMPT,
    REFLECT_TRANSLATE_PROMPT,
)
from app.core.storage.cache_manager import CacheManager
from app.config import CACHE_PATH
from app.core.utils.logger import setup_logger

_REAL_CACHE_MANAGER = CacheManager


logger = setup_logger("subtitle_translator")
CONTEXT_ACKNOWLEDGEMENT = "已了解语境。"

ITEMS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "corrected_text": {
                        "anyOf": [{"type": "string"}, {"type": "null"}]
                    },
                    "translation": {"type": "string"},
                },
                "required": ["id", "corrected_text", "translation"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


class _UnsupportedResponseFormat(Exception):
    def __init__(self, level: int):
        super().__init__(level)
        self.level = level


class TranslatorType(Enum):
    """翻译器类型"""

    OPENAI = "openai"
    GOOGLE = "google"
    BING = "bing"
    DEEPLX = "deeplx"


class BaseTranslator(ABC):
    """翻译器基类"""

    context_lines = 0

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 60,
        update_callback: Optional[Callable] = None,
        custom_prompt: Optional[str] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        frozen_segment_ids: Optional[Iterable[str]] = None,
        source_language: str = "",
        glossary_version: str = "",
    ):
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.target_language = target_language
        self.source_language = source_language
        self.glossary_version = glossary_version
        self.retry_times = retry_times
        self.timeout = timeout
        self.is_running = True
        self._stop_event = threading.Event()
        self.update_callback = update_callback
        self.custom_prompt = custom_prompt
        self.skip_keys: Set[str] = {str(k) for k in (skip_keys or ())}
        self.frozen_segment_ids: Set[str] = {str(s) for s in (frozen_segment_ids or ()) if s}
        self._frozen_rows: Dict[str, TranslationRow] = {}
        self.skip_failed = bool(skip_failed)
        self.use_cache = bool(use_cache)
        self.skipped_rows: List[RowFailure] = []
        self._skip_lock = threading.Lock()
        self.metrics = TranslationMetrics()
        self._init_thread_pool()
        self.cache_manager = CacheManager(CACHE_PATH)

    def _record_skipped(self, items: Iterable[RowFailure]) -> None:
        items_list = list(items)
        if not items_list:
            return
        with self._skip_lock:
            self.skipped_rows.extend(items_list)

    @staticmethod
    def _source_text(value: Any) -> str:
        if isinstance(value, dict):
            return str(value.get("src", ""))
        return str(value or "")

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    def translate_subtitle(self, subtitle_data: Union[str, ASRData], *, selected_keys=None) -> ASRData:
        """翻译字幕文件"""
        started = time.perf_counter()
        try:
            self.skipped_rows = []
            self.metrics = TranslationMetrics()
            # 读取字幕文件
            if isinstance(subtitle_data, str):
                asr_data = ASRData.from_subtitle_file(subtitle_data)
            else:
                asr_data = subtitle_data

            ensure_segment_ids(asr_data.segments)

            # 识别人工冻结行：重跑翻译时严禁覆盖已冻结定稿
            self._frozen_rows = {}
            for i, seg in enumerate(asr_data.segments, 1):
                is_frozen = (
                    (seg.segment_id in self.frozen_segment_ids)
                    or seg.review_status == "frozen"
                )
                if (
                    is_frozen
                    and seg.translation_language == self.target_language
                    and (seg.translated_text or "").strip()
                ):
                    basis_text = seg.basis_text or (seg.corrected_text or seg.text)
                    self._frozen_rows[str(i)] = TranslationRow(
                        corrected_text=seg.corrected_text or seg.text,
                        translation=seg.translated_text,
                        review_note=seg.translation_note,
                        translation_basis=seg.translation_basis or (
                            "proposed_correction" if seg.corrected_text else "source"
                        ),
                        basis_text=basis_text,
                        basis_text_hash=seg.basis_text_hash or compute_basis_text_hash(basis_text),
                        edit_origin=seg.edit_origin or "user_edited",
                        review_status="frozen",
                    )

            # 将ASRData转换为字典格式
            subtitle_dict = self._source_rows(asr_data.segments)

            # 解析本项目的角色—声优关联表（显式配置优先，预设按标题或轨内多条自我介绍自动激活）
            if hasattr(self, "_prepare_cast_pairs"):
                self._prepare_cast_pairs(asr_data.segments)

            # 分批处理字幕
            if selected_keys is not None:
                selected_keys = set(selected_keys)
            chunks = (
                self._split_chunks(subtitle_dict)
                if selected_keys is None else self._split_selected_chunks(subtitle_dict, selected_keys)
            )

            # 多线程翻译
            translated_dict = self._parallel_translate(chunks)

            # 创建新的ASRDataSeg列表
            new_segments = self._create_segments(asr_data.segments, translated_dict, selected_keys=selected_keys)

            for i, seg in enumerate(new_segments, 1):
                val = translated_dict.get(str(i))
                produced = (
                    bool(val.translation.strip())
                    if isinstance(val, TranslationRow)
                    else bool(str(val or "").strip())
                )
                if seg.translated_text and produced:
                    seg.translation_language = self.target_language

            # 全轨连续重复 / 符号循环风险复核标记（不跨批漏检，不覆盖已冻结行）
            if selected_keys is None:
                apply_sequence_risk_notes(new_segments)
            return ASRData(new_segments)
        except FatalAPIError as e:
            self.stop()
            logger.error("翻译失败：%s", e)
            raise
        except (SubtitleProcessError, BatchTransportError) as e:
            logger.error(f"翻译失败：{str(e)}")
            raise
        except Exception as e:
            logger.error(f"翻译失败：{str(e)}")
            raise RuntimeError(f"翻译失败：{str(e)}")
        finally:
            self.skipped_rows = list({row.row_key: row for row in self.skipped_rows}.values())
            self.log_metrics(started)

    def log_metrics(self, started: float) -> None:
        self.metrics.set_value("elapsed_seconds", round(time.perf_counter() - started, 3))
        if hasattr(self, "_format_level"):
            self.metrics.set_value("negotiated_format_level", self._format_level)
        logger.info("翻译请求指标 %s", json.dumps({**self.metrics.to_dict(), "skipped_rows": len(self.skipped_rows)}))

    def _check_running(self):
        if not self.is_running:
            raise RuntimeError("翻译已取消")

    def _source_rows(self, segments):
        return {str(i): seg.text for i, seg in enumerate(segments, 1) if seg.review_status != "ignored"}

    def _split_chunks(self, subtitle_dict):
        """将字幕分割成块"""
        items = list(subtitle_dict.items())
        return [
            dict(items[i : i + self.batch_num])
            for i in range(0, len(items), self.batch_num)
        ]

    def _split_selected_chunks(self, rows, selected_keys):
        selected_rows = {k: row for k, row in rows.items() if k in selected_keys}
        chunks = self._split_chunks(selected_rows)
        if self.context_lines:
            all_keys = list(rows)
            positions = {key: pos for pos, key in enumerate(all_keys)}
            for chunk in chunks:
                targets = [positions[key] for key in chunk.keys]
                first, last = targets[0], targets[-1]
                chunk.before = [rows[k] for k in all_keys[max(0, first - self.context_lines):first]]
                chunk.after = [rows[k] for k in all_keys[last + 1:last + self.context_lines + 1]]
                neighbors = {
                    pos
                    for target in targets
                    for pos in range(max(first, target - self.context_lines), min(last, target + self.context_lines) + 1)
                }
                chunk.window = {all_keys[pos]: rows[all_keys[pos]] for pos in sorted(neighbors)}
        return chunks

    def _chunk_requests(self, chunks):
        uses_plan = bool(chunks) and isinstance(chunks[0], TranslationChunk)
        lines = (
            [text for chunk in chunks for text in chunk.values()]
            if (not uses_plan and self.context_lines)
            else []
        )
        offset = 0
        for item in chunks:
            if isinstance(item, TranslationChunk):
                chunk = item.items
                options = {}
                if self.context_lines:
                    options["before"] = item.before
                    options["after"] = item.after
                if item.window:
                    options["window"] = item.window
            else:
                chunk = item
                end = offset + len(chunk)
                options = {}
                if self.context_lines:
                    options["before"] = lines[max(0, offset - self.context_lines):offset]
                    options["after"] = lines[end:end + self.context_lines]
                offset = end
            yield chunk, options

    def _parallel_translate(self, chunks):
        """Retry only deferred blocks once the endpoint cooldown permits another pass."""
        requests = list(self._chunk_requests(chunks))
        translated_dict = {}
        failed_rows: List[RowFailure] = []
        runner = getattr(self, "_request_runner", None)
        if runner is not None:
            runner.start_pass()
        deferred = self._collect_batches(
            requests, translated_dict, failed_rows, defer_overload=self.skip_failed and runner is not None,
        )
        if deferred:
            logger.info("LLM 冷却后补跑翻译块 batches=%d", len(deferred))
            self.metrics.inc("replayed_batches", len(deferred))
            runner.start_pass(replay=True)
            self._collect_batches(deferred, translated_dict, failed_rows, defer_overload=False)
        if failed_rows:
            failed_rows.sort(key=lambda item: (int(item.row_key) if item.row_key.isdigit() else 0, item.row_key))
            keys_text = format_row_keys([item.row_key for item in failed_rows])
            first_reason = truncate_preview(failed_rows[0].reason, 120)
            raise SubtitleProcessError(
                f"{keys_text} 翻译失败（{first_reason}）；未生成完成文件",
                stage="translate",
                failed_rows=failed_rows,
                suggestion=failed_rows[0].suggestion or "可点击“定位失败行”检查异常字幕，或点击“跳过失败行并继续”先完成其余字幕。",
                skippable=True,
            )
        return translated_dict

    def _collect_batches(self, requests, translated_dict, failed_rows, *, defer_overload):
        futures = {
            self.executor.submit(self._safe_translate_chunk, chunk, **options): (chunk, options)
            for chunk, options in requests
        }
        deferred = []
        for future in as_completed(futures):
            self._check_running()
            chunk, options = futures[future]
            try:
                result = future.result()
                translated_dict.update(result)
            except FatalAPIError:
                raise
            except Exception as e:
                self._check_running()
                if (
                    defer_overload
                    and isinstance(e, BatchTransportError)
                    and getattr(e, "retryable", True)
                    and e.status_code in OVERLOAD_STATUSES
                ):
                    deferred.append((chunk, options))
                    continue
                logger.error(f"翻译块失败：{str(e)}")
                if self.skip_failed:
                    skipped = []
                    note = f"翻译失败已跳过：{truncate_preview(str(e), 80)}"
                    display = {}
                    for key, value in chunk.items():
                        src = self._source_text(value)
                        if key in self._frozen_rows:
                            translated_dict[key] = self._frozen_rows[key]
                            display[key] = self._frozen_rows[key].translation
                            continue
                        translated_dict[key] = TranslationRow(src, "", review_note=note)
                        display[key] = ""
                        if key not in self.skip_keys:
                            skipped.append(
                                RowFailure(
                                    row_key=key,
                                    stage="translate",
                                    reason=note,
                                    original_text=src,
                                )
                            )
                    self._record_skipped(skipped)
                    if self.update_callback and self.is_running:
                        self.update_callback(display)
                elif isinstance(e, SubtitleValidationError) and e.failed_rows:
                    failed_rows.extend(e.failed_rows)
                else:
                    for key, value in chunk.items():
                        if key in self.skip_keys:
                            continue
                        failed_rows.append(
                            RowFailure(
                                row_key=key,
                                stage="translate",
                                reason=truncate_preview(str(e), 160),
                                original_text=self._source_text(value),
                                suggestion="请检查翻译接口后重试，也可点击“跳过失败行并继续”保留空译文并在完成后补翻。",
                            )
                        )
        return deferred

    def _translate_active(self, chunk, active, options):
        return self._translate_chunk(active, **options)

    def _safe_translate_chunk(self, chunk, **options):
        """安全的翻译块，包含重试、跳过与人工冻结保护逻辑"""
        frozen_in_chunk = [k for k in chunk if k in self._frozen_rows]
        skipped_in_chunk = [k for k in chunk if k in self.skip_keys and k not in self._frozen_rows]
        active_chunk = {
            k: v for k, v in chunk.items() if k not in self.skip_keys and k not in self._frozen_rows
        }
        if frozen_in_chunk:
            self.metrics.inc("frozen_skips", len(frozen_in_chunk))
        if skipped_in_chunk:
            self._record_skipped(
                RowFailure(
                    row_key=k,
                    stage="translate",
                    reason="已跳过翻译（请手动补翻）",
                    original_text=self._source_text(chunk[k]),
                )
                for k in skipped_in_chunk
            )
        if not active_chunk:
            combined_result = {}
            display = {}
            for k in chunk:
                if k in self._frozen_rows:
                    combined_result[k] = self._frozen_rows[k]
                    display[k] = self._frozen_rows[k].translation
                else:
                    combined_result[k] = TranslationRow(
                        self._source_text(chunk[k]), "", review_note="已跳过翻译，请手动补翻"
                    )
                    display[k] = ""
            if self.update_callback and self.is_running:
                self.update_callback(display)
            return combined_result

        for i in range(self.retry_times):
            if not self.is_running:
                raise RuntimeError("翻译已取消")
            try:
                result = self._translate_active(chunk, active_chunk, options)
                display = {k: v.translation if isinstance(v, TranslationRow) else v for k, v in result.items()}
                missing = []
                for key in active_chunk:
                    raw_val = result.get(key)
                    if (
                        self.skip_failed
                        and isinstance(raw_val, TranslationRow)
                        and not raw_val.translation.strip()
                        and raw_val.review_note
                    ):
                        continue
                    text_val = display.get(key)
                    if (
                        not isinstance(text_val, str)
                        or not text_val.strip()
                        or text_val.strip() == "ERROR"
                    ):
                        missing.append(key)
                if missing:
                    row_failures = [
                        result[key] if isinstance(result.get(key), RowFailure) else RowFailure(
                            row_key=key,
                            stage="translate",
                            reason="翻译返回缺少有效译文",
                            original_text=self._source_text(active_chunk[key]),
                            returned_value=truncate_preview(repr(display.get(key, "未返回")), 80),
                            suggestion="可重试或点击“跳过失败行并继续”，完成后在表中手动补翻。",
                        )
                        for key in missing
                    ]
                    if self.skip_failed:
                        for failure in row_failures:
                            key = failure.row_key
                            src = self._source_text(active_chunk[key])
                            result[key] = TranslationRow(src, "", review_note=f"翻译失败已跳过：{failure.reason}")
                            display[key] = ""
                        self._record_skipped(row_failures)
                    else:
                        raise SubtitleValidationError(
                            f"{format_row_keys(missing)} 翻译返回缺少有效译文",
                            stage="translate",
                            failed_rows=row_failures,
                            suggestion="可重试或点击“跳过失败行并继续”，完成后在表中手动补翻。",
                        )
                for key in frozen_in_chunk:
                    result[key] = self._frozen_rows[key]
                    display[key] = self._frozen_rows[key].translation
                for key in skipped_in_chunk:
                    src = self._source_text(chunk[key])
                    result[key] = TranslationRow(src, "", review_note="已跳过翻译，请手动补翻")
                    display[key] = ""
                if not self.is_running:
                    raise RuntimeError("翻译已取消")
                if self.update_callback:
                    self.update_callback(display)
                return result
            except (FatalAPIError, BatchTransportError):
                raise
            except Exception as e:
                if i == self.retry_times - 1:
                    raise
                logger.warning(f"翻译重试 {i+1}/{self.retry_times}: {str(e)}")

    @staticmethod
    def _create_segments(
        original_segments: List[ASRDataSeg], translated_dict, *, selected_keys=None,
    ) -> List[ASRDataSeg]:
        """创建新的字幕段（保留原始 ASR 文本不变，完整记录译文依据与指纹）"""
        for i, seg in enumerate(original_segments, 1):
            key = str(i)
            if seg.review_status == "ignored" or (selected_keys is not None and key not in selected_keys):
                continue
            try:
                value = translated_dict[key]
                if isinstance(value, TranslationRow):
                    if value.translation or not value.review_note:
                        seg.translated_text = value.translation
                    proposed = (
                        value.corrected_text
                        if value.corrected_text and value.corrected_text != seg.text
                        else ""
                    )
                    seg.corrected_text = proposed
                    seg.translation_note = value.review_note
                    effective_basis_text = value.basis_text or (proposed or seg.text)
                    seg.translation_basis = value.translation_basis or (
                        "proposed_correction" if proposed else "source"
                    )
                    seg.basis_text = effective_basis_text
                    seg.basis_text_hash = value.basis_text_hash or compute_basis_text_hash(effective_basis_text)
                    seg.basis_status = compute_basis_status(
                        seg.text,
                        translated_text=seg.translated_text,
                        translation_basis=seg.translation_basis,
                        basis_text_hash=seg.basis_text_hash,
                        corrected_text=seg.corrected_text,
                    )
                    if seg.edit_origin not in ("user_requested", "user_edited"):
                        seg.edit_origin = value.edit_origin or "llm"
                    seg.review_status = value.review_status or "pending"
                else:
                    seg.translated_text = value
                    seg.translation_note = ""
                    seg.translation_basis = "source"
                    seg.basis_text = seg.text
                    seg.basis_text_hash = compute_basis_text_hash(seg.text)
                    seg.basis_status = compute_basis_status(
                        seg.text,
                        translated_text=seg.translated_text,
                        translation_basis=seg.translation_basis,
                        basis_text_hash=seg.basis_text_hash,
                    )
                    if seg.edit_origin not in ("user_requested", "user_edited"):
                        seg.edit_origin = "llm"
                    seg.review_status = "pending"
            except Exception as e:
                logger.error(f"创建新的字幕段失败：{str(e)}")
                seg.translated_text = seg.text
        return original_segments

    @abstractmethod
    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        pass

    def stop(self):
        """停止翻译器"""
        if not self.is_running:
            return

        logger.info("正在停止翻译器...")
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
        if hasattr(self, "cache_manager") and getattr(self.cache_manager, "db_manager", None) is not None:
            engine = getattr(self.cache_manager.db_manager, "_engine", None)
            if engine is not None:
                try:
                    engine.dispose()
                except Exception:
                    pass


class OpenAITranslator(BaseTranslator):
    """OpenAI 兼容翻译器（支持 OpenAI / DeepSeek / Gemini / 本地模型）"""

    context_lines = 2
    max_rate_limit_retries = 4
    max_transient_retries = 3
    max_bisect_depth = 4

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        is_reflect: bool = False,
        temperature: float = 0.3,
        timeout: int = 60,
        retry_times: int = 1,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        frozen_segment_ids: Optional[Iterable[str]] = None,
        source_language: str = "",
        glossary_version: str = "",
        verified_glossary: Optional[List[tuple]] = None,
        enable_l3_review: bool = False,
        source_is_final: bool = False,
        cast_pairs: Optional[Iterable[CastPair]] = None,
        project_hint: str = "",
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
            frozen_segment_ids=frozen_segment_ids,
            source_language=source_language,
            glossary_version=glossary_version,
        )

        self._base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.chunking_config = chunking_config
        self.verified_glossary = list(verified_glossary or ())
        self.enable_l3_review = bool(enable_l3_review)
        self.source_is_final = source_is_final
        self.cast_pairs: List[CastPair] = list(cast_pairs or ())
        self.project_hint: str = str(project_hint or "")
        self._active_cast_pairs: List[CastPair] = list(self.cast_pairs)
        try:
            self._init_client()
        except Exception:
            self.stop()
            raise
        self._rate_limiter = RateLimitRegistry.get_bucket(
            self._base_url, self._api_key, max_concurrency=thread_num,
        )
        self._request_runner = LLMRequestRunner(
            self._rate_limiter, self._stop_event, logger, stage="translate", cancel_message="翻译已取消",
        )
        self._format_level = 0
        self._format_ready = False
        self._format_lock = threading.Lock()
        self.model = model
        self.custom_prompt = custom_prompt
        self.is_reflect = is_reflect
        self.temperature = temperature

    def _prepare_cast_pairs(self, segments: List[ASRDataSeg]) -> None:
        sample_sources = [seg.text for seg in segments if seg.review_status != "ignored"]
        self._active_cast_pairs = resolve_cast_pairs(
            explicit_pairs=self.cast_pairs,
            prompt_text=self.custom_prompt,
            project_hint=self.project_hint,
            sample_sources=sample_sources,
        )

    def _effective_glossary_version(self) -> str:
        base = (self.glossary_version or "").strip()
        active_pairs = getattr(self, "_active_cast_pairs", None) or ()
        if not active_pairs:
            return base
        serialized_pairs = sorted(
            [
                (
                    getattr(p, "role_ja", ""),
                    getattr(p, "va_ja", ""),
                    getattr(p, "role_zh", ""),
                    getattr(p, "va_zh", ""),
                    getattr(p, "role_reading", ""),
                    getattr(p, "va_reading", ""),
                    tuple(getattr(p, "role_aliases", ()) or ()),
                    tuple(getattr(p, "va_aliases", ()) or ()),
                )
                for p in active_pairs
            ]
        )
        cast_fp = hashlib.sha256(
            json.dumps(serialized_pairs, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        return f"{base}|cast:{cast_fp}" if base else f"cast:{cast_fp}"

    def _split_chunks(self, subtitle_dict):
        """Semantic + timing boundary chunker with parameterized ChunkingConfig."""
        cfg = self.chunking_config or ChunkingConfig(
            min_items=min(6, max(1, int(self.batch_num))),
            max_items=max(1, int(self.batch_num)),
            context_before_lines=self.context_lines,
            context_after_lines=self.context_lines,
        )
        return chunk_subtitle_rows(subtitle_dict, cfg)

    def _init_client(self):
        """初始化OpenAI客户端"""
        self._base_url, self._api_key = normalize_llm_credentials(self._base_url, self._api_key)
        self.client = OpenAI(base_url=self._base_url, api_key=self._api_key, max_retries=0)

    def _check_running(self):
        self._request_runner.check_running()
        super()._check_running()

    def _source_rows(self, segments):
        row_to_req, _req_to_row, _req_to_seg = build_request_id_map(segments)
        result = {}
        previous_end = None
        for i, seg in enumerate(segments, 1):
            if seg.review_status == "ignored":
                continue
            row_key = str(i)
            gap = 0.0 if previous_end is None else round((seg.start_time - previous_end) / 1000, 1)
            result[row_key] = {
                "id": row_to_req[row_key],
                "segment_id": seg.segment_id,
                "start": seg.start_time / 1000,
                "dur": round((seg.end_time - seg.start_time) / 1000, 1),
                "gap": gap,
                "src": seg.text,
            }
            previous_end = seg.end_time
        return result

    @staticmethod
    def _sanitize_neighbor(row: Any) -> Any:
        """Strip target-like IDs from read-only before/after neighbor entries."""
        if isinstance(row, dict):
            return {k: v for k, v in row.items() if k not in ("id", "segment_id")}
        return row

    @staticmethod
    def _build_target_entry(req_id: str, row: Any) -> Dict[str, Any]:
        if isinstance(row, dict):
            entry = {k: v for k, v in row.items() if k != "segment_id"}
            entry["id"] = req_id
            return entry
        return {"id": req_id, "src": str(row or "")}

    @staticmethod
    def _choose_bisect_index(subtitle_chunk: Dict[str, Any]) -> int:
        """Split a truncated batch near its midpoint, preferring the largest silence gap."""
        values = list(subtitle_chunk.values())
        n = len(values)
        if n <= 2:
            return 1
        mid = n // 2
        lo = max(1, mid - max(1, n // 4))
        hi = min(n - 1, mid + max(1, n // 4))
        best_idx = mid
        best_score = float("-inf")
        for idx in range(lo, hi + 1):
            row = values[idx]
            gap = float(row.get("gap", 0.0)) if isinstance(row, dict) else 0.0
            score = gap - abs(idx - mid) * 0.25
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    @staticmethod
    def _looks_truncated_json(text: str) -> bool:
        body = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
        if body.startswith("```"):
            body = re.sub(r"^```(?:json)?\s*", "", body, flags=re.I)
            body = re.sub(r"\s*```$", "", body)
        body = body.strip()
        if not body.startswith("{"):
            return False
        return not body.endswith("}")

    def _read_row(self, value, source):
        if not isinstance(value, dict):
            return None
        allowed_keys = {"id", "corrected_text", "translation"}
        if "translation" not in value or not set(value).issubset(allowed_keys):
            return None
        translated = value.get("translation")
        raw_corrected = value.get("corrected_text", None)

        if raw_corrected is None:
            proposed_corrected = None
            effective_source = source.strip()
        elif isinstance(raw_corrected, str):
            stripped_corr = raw_corrected.strip()
            if not stripped_corr or stripped_corr == source.strip():
                proposed_corrected = None
                effective_source = source.strip()
            else:
                if self.source_is_final:
                    return None
                if not self._valid_translation(stripped_corr, source):
                    return None
                proposed_corrected = stripped_corr
                effective_source = stripped_corr
        else:
            return None

        if not self._valid_translation(translated, source):
            return None
        if not plausible_columns(
            source, effective_source, translated, self.target_language, self.custom_prompt
        ):
            return None
        return make_translation_row(source, proposed_corrected, translated)

    def _check_rows(self, raw, keys, sources, offset, *, key_at_pos=None):
        if key_at_pos is None:
            key_at_pos = dict(enumerate(keys, offset))
        rows, issues = {}, {}
        for pos, key in key_at_pos.items():
            row = self._read_row(raw.get(key), sources[pos])
            if row is None:
                issues[key] = RowIssue(None, "缺行、重复 ID 或字段无效，请按 items 数组返回合法的 corrected_text 和 translation")
            else:
                rows[pos] = row
        for pos, reason in alignment_issues(sources, rows, self.target_language).items():
            issues[key_at_pos[pos]] = reason
        return {key_at_pos[pos]: row for pos, row in rows.items()}, issues

    def _invoke_api(
        self,
        prompt: str,
        content: str,
        target_ids: Optional[List[str]] = None,
        *,
        reference=None,
        history=(),
        metric_field: str = "batch_requests",
    ):
        """Apply the same transport policy to batch, patch, review and single requests."""
        call_kwargs: Dict[str, Any] = {}
        if history:
            call_kwargs["history"] = history
        if target_ids is not None:
            call_kwargs["target_ids"] = target_ids
        if reference is not None:
            call_kwargs["reference"] = reference

        def request():
            return self._request_runner.invoke(
                lambda: self._call_api(prompt, content, **call_kwargs),
                metrics=self.metrics,
                metric_field=metric_field,
                max_rate_limit_retries=self.max_rate_limit_retries,
                max_transient_retries=self.max_transient_retries,
            )

        response = request() if target_ids is None else self._request_structured(request)
        choices = getattr(response, "choices", None) or []
        if not choices:
            return "", None
        msg = getattr(choices[0], "message", None)
        return getattr(msg, "content", None) or "", getattr(choices[0], "finish_reason", None)

    def _request_structured(self, request):
        # Only the first successful negotiation holds the lock over a request.
        while True:
            self._check_running()
            if not self._format_ready:
                with self._format_lock:
                    while not self._format_ready:
                        try:
                            response = request()
                        except _UnsupportedResponseFormat as error:
                            self._downgrade_format(error.level)
                        else:
                            self._format_ready = True
                            return response
            try:
                return request()
            except _UnsupportedResponseFormat as error:
                with self._format_lock:
                    self._downgrade_format(error.level)

    def _downgrade_format(self, rejected_level: int):
        if rejected_level == self._format_level:
            self._format_level += 1
            self._format_ready = False
            self.metrics.inc("format_downgrades")
            logger.info("LLM 响应格式降级 level=%d -> %d", rejected_level, self._format_level)

    def _patch_draft(
        self,
        prompt,
        content,
        draft,
        raw,
        targets,
        issues,
        key_to_req_id: Dict[str, str],
        req_id_to_key: Dict[str, str],
    ):
        requested_ids = [key_to_req_id[k] for k in issues]
        requested_targets = [
            self._build_target_entry(key_to_req_id[k], targets[k]) for k in issues
        ]
        request = json.dumps(
            {
                "修复要求": "只重写 repair 中列出的 id，严格按 {\"items\": [{\"id\", \"corrected_text\", \"translation\"}]} 返回，未改原文时 corrected_text 填 null。",
                "repair": {key_to_req_id[k]: issue.message for k, issue in issues.items()},
                "targets": requested_targets,
            },
            ensure_ascii=False,
        )
        assistant_items = [
            {
                "id": key_to_req_id[k],
                "corrected_text": v.get("corrected_text") if isinstance(v, dict) else None,
                "translation": v.get("translation", "") if isinstance(v, dict) else "",
            }
            for k, v in raw.items()
            if k in key_to_req_id and isinstance(v, dict)
        ]
        assistant_snapshot = (
            json.dumps({"items": assistant_items}, ensure_ascii=False)
            if assistant_items
            else draft[:2000]
        )
        history = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": assistant_snapshot},
        ]
        self._check_running()
        try:
            patch_draft, _finish = self._invoke_api(
                prompt,
                request,
                requested_ids,
                history=history,
                metric_field="patch_requests",
            )
            patch_raw = self._batch_reply(patch_draft, allowed_ids=set(requested_ids))
            patch = {
                req_id_to_key[rid]: val
                for rid, val in patch_raw.items()
                if rid in req_id_to_key
            }
        except (FatalAPIError, BatchTransportError):
            raise
        except Exception as error:
            self._check_running()
            logger.warning("字幕局部补翻失败：%s", error)
            patch = {}
        self._check_running()
        for key, reason in issues.items():
            previous = raw.pop(key, None)
            replacement = patch.get(key)
            if not isinstance(replacement, dict):
                continue
            field = reason.column
            if (
                field
                and isinstance(previous, dict)
                and isinstance(previous.get(field), str)
                and isinstance(replacement.get(field), str)
                and same_wording(previous[field], replacement[field])
            ):
                continue
            if (
                reason.isolate
                and isinstance(previous, dict)
                and previous.get("translation") == replacement.get("translation")
            ):
                continue
            raw[key] = replacement

    def _translate_active(self, chunk, active, options):
        frozen = {k: self._frozen_rows[k] for k in chunk if k in self._frozen_rows}
        context_window = options.get("window")
        if not frozen and not context_window:
            return self._translate_chunk(active, **options)
        request_options = {k: value for k, value in options.items() if k != "window"}
        window = {
            k: row for k, row in (context_window or chunk).items()
            if k in active or k in frozen or k not in chunk
        }
        read_only = {k: frozen.get(k) for k in window if k not in active}
        results = self._translate_chunk(window, **request_options, _known_rows=read_only)
        return {k: value for k, value in results.items() if k in active or k in frozen}

    def _translate_chunk(self, subtitle_chunk, before=(), after=(), *, _bisect_depth: int = 0, _known_rows=None):
        self._check_running()
        template = REFLECT_TRANSLATE_PROMPT if self.is_reflect else TRANSLATE_PROMPT
        prompt = Template(template).safe_substitute(
            target_language=self.target_language, custom_prompt=self.custom_prompt or ""
        )
        if self.source_is_final:
            prompt += "\n待补翻的原文已确认，请只生成译文，每一项的 corrected_text 必须为 null。"
        all_keys = list(subtitle_chunk)
        params = self._cache_params(prompt)

        # Phase 2B two-layer per-segment cache: freeze BatchContextSnapshot BEFORE lookup
        use_segment_cache = (
            isinstance(self.cache_manager, _REAL_CACHE_MANAGER)
            or getattr(self.cache_manager, "_use_segment_cache", False) is True
        )
        seg_request = None
        known_rows = _known_rows or {}
        cached_partial_rows = {k: known_rows[k] for k in all_keys if k in known_rows}
        if use_segment_cache:
            eff_base = self._base_url
            snapshot = BatchContextSnapshot.build(
                batch_rows=list(subtitle_chunk.values()),
                before=before,
                after=after,
                source_language=self.source_language,
                target_language=self.target_language,
                base_url=eff_base,
                model_name=self.model,
                temperature=self.temperature,
                is_reflect=self.is_reflect,
                prompt_hash=params["prompt_hash"],
                glossary_version=self._effective_glossary_version(),
                mode="batch",
            )
            seg_request = build_translation_request(
                subtitle_chunk=subtitle_chunk,
                snapshot=snapshot,
                cache_manager=self.cache_manager,
                use_cache=self.use_cache,
                readonly_keys=cached_partial_rows,
            )
            cached_partial_rows.update(seg_request.cached_rows)
            self.metrics.inc("cache_hits", len(seg_request.cached_rows))
            self.metrics.inc("cache_misses", len(seg_request.missing_keys))
        active_keys = [k for k in all_keys if k not in cached_partial_rows]
        if not active_keys:
            return cached_partial_rows

        # Build request payload for ONLY active_keys; cached rows in the same window remain read-only context.
        active_chunk = {k: subtitle_chunk[k] for k in active_keys}
        key_to_req_id = {
            k: (str(v["id"]) if isinstance(v, dict) and v.get("id") else str(k))
            for k, v in active_chunk.items()
        }
        req_id_to_key = {rid: k for k, rid in key_to_req_id.items()}
        target_req_ids = [key_to_req_id[k] for k in active_keys]
        targets_payload = [
            self._build_target_entry(key_to_req_id[k], active_chunk[k]) for k in active_keys
        ]
        # Fold any preceding/following cached rows inside the same window into read-only neighbors
        if cached_partial_rows:
            first_pos = all_keys.index(active_keys[0])
            last_pos = all_keys.index(active_keys[-1])
            effective_before = [*before, *[subtitle_chunk[k] for k in all_keys[:first_pos]]]
            effective_after = [*[subtitle_chunk[k] for k in all_keys[last_pos + 1 :]], *after]
        else:
            effective_before = list(before)
            effective_after = list(after)
        before_payload = [self._sanitize_neighbor(r) for r in effective_before]
        after_payload = [self._sanitize_neighbor(r) for r in effective_after]
        payload = {"before": before_payload, "targets": targets_payload, "after": after_payload}
        if cached_partial_rows and any(k in cached_partial_rows for k in all_keys[first_pos:last_pos + 1]):
            payload["window"] = [
                {"id": key_to_req_id[k]} if k in active_chunk else self._sanitize_neighbor(subtitle_chunk[k])
                for k in all_keys[first_pos:last_pos + 1]
            ]
        content = json.dumps(payload, ensure_ascii=False)
        keys = active_keys
        sources = [self._source_text(row) for row in (*before, *subtitle_chunk.values(), *after)]
        offset = len(before)
        key_at_pos = {i: k for i, k in enumerate(all_keys, offset) if k in active_chunk}

        cached = None
        if not use_segment_cache:
            cached = (
                self.cache_manager.get_llm_result(content, self.model, **params)
                if self.use_cache
                else None
            )
            if cached:
                self.metrics.inc("cache_hits", len(keys))
            else:
                self.metrics.inc("cache_misses", len(keys))

        draft = cached or ""
        finish_reason = None
        if not draft:
            draft, finish_reason = self._invoke_api(
                prompt, content, target_req_ids, metric_field="batch_requests"
            )

        self._check_running()

        # Bounded bisection on output truncation (finish_reason == "length" or truncated JSON)
        is_truncated = finish_reason == "length" or (
            not cached and bool(draft) and self._looks_truncated_json(draft)
        )
        if is_truncated and len(keys) >= 2 and _bisect_depth < self.max_bisect_depth:
            bisected = self._bisect_chunk(subtitle_chunk, before, after, _bisect_depth, cached_partial_rows)
            merged_bisected = {**cached_partial_rows, **bisected}
            if seg_request is not None and self.use_cache:
                persist_healthy_segment_cache(
                    request=seg_request,
                    subtitle_chunk=subtitle_chunk,
                    rows=merged_bisected,
                    cache_manager=self.cache_manager,
                )
            return merged_bisected

        raw_by_req_id: Dict[str, Any] = {}
        parse_failed = False
        try:
            raw_by_req_id = self._batch_reply(draft, allowed_ids=set(target_req_ids))
        except ValueError as parse_err:
            parse_failed = True
            logger.warning("批量返回 JSON 解析失败：%s", parse_err)

        # JSON format recovery: downgrade Level 0 -> Level 1 once, or bisect once if still broken
        if parse_failed and not cached:
            downgraded = False
            with self._format_lock:
                if self._format_level == 0:
                    self._format_level = 1
                    downgraded = True
            if downgraded:
                self.metrics.inc("format_downgrades")
                logger.warning("批量结构化输出解析失败，降级为 json_object 重试本批")
                draft, finish_reason = self._invoke_api(
                    prompt, content, target_req_ids, metric_field="batch_requests"
                )
                if (
                    (finish_reason == "length" or self._looks_truncated_json(draft))
                    and len(keys) >= 2
                    and _bisect_depth < self.max_bisect_depth
                ):
                    bisected = self._bisect_chunk(
                        subtitle_chunk, before, after, _bisect_depth, cached_partial_rows
                    )
                    merged_bisected = {**cached_partial_rows, **bisected}
                    if seg_request is not None and self.use_cache:
                        persist_healthy_segment_cache(
                            request=seg_request,
                            subtitle_chunk=subtitle_chunk,
                            rows=merged_bisected,
                            cache_manager=self.cache_manager,
                        )
                    return merged_bisected
                try:
                    raw_by_req_id = self._batch_reply(draft, allowed_ids=set(target_req_ids))
                    parse_failed = False
                except ValueError:
                    parse_failed = True

            if parse_failed and len(keys) >= 2 and _bisect_depth < min(1, self.max_bisect_depth):
                bisected = self._bisect_chunk(
                    subtitle_chunk, before, after, _bisect_depth, cached_partial_rows
                )
                merged_bisected = {**cached_partial_rows, **bisected}
                if seg_request is not None and self.use_cache:
                    persist_healthy_segment_cache(
                        request=seg_request,
                        subtitle_chunk=subtitle_chunk,
                        rows=merged_bisected,
                        cache_manager=self.cache_manager,
                    )
                return merged_bisected

        raw = {
            req_id_to_key[rid]: val
            for rid, val in raw_by_req_id.items()
            if rid in req_id_to_key
        }
        rows, issues = self._check_rows(raw, keys, sources, offset, key_at_pos=key_at_pos)
        refresh_cache = not cached or bool(issues) or set(raw) != set(keys)
        trusted_anchors = {
            k: rows[k].corrected_text for k, issue in issues.items() if issue.column == "translation"
        }
        isolate = {k for k, issue in issues.items() if issue.isolate}
        if issues and draft and not parse_failed:
            self._patch_draft(
                prompt, content, draft, raw, active_chunk, issues, key_to_req_id, req_id_to_key
            )
            rows, issues = self._check_rows(raw, keys, sources, offset, key_at_pos=key_at_pos)

        auto_skipped_keys: Set[str] = set()
        consecutive_single_failures = 0
        single_fallback_breaker_limit = 4
        breaker_tripped_err: Optional[Exception] = None
        for pos, key in key_at_pos.items():
            if key not in issues:
                continue
            self._check_running()
            if self.skip_failed and consecutive_single_failures >= single_fallback_breaker_limit:
                auto_skipped_keys.add(key)
                reason_detail = truncate_preview(
                    str(breaker_tripped_err or "连续单行补翻失败触发熔断"), 80
                )
                row_err = RowFailure(
                    row_key=key,
                    stage="translate",
                    reason=f"单行补翻熔断跳过（连续失败 {consecutive_single_failures} 行）：{reason_detail}",
                    original_text=sources[pos],
                    suggestion="当前模型连续返回无效结果，请检查模型/提示词后重试或手工补翻。",
                )
                rows[key] = make_translation_row(
                    sources[pos],
                    None,
                    "",
                    review_note=f"翻译失败已跳过（批次熔断）：{reason_detail}",
                )
                self._record_skipped([row_err])
                continue
            source = trusted_anchors.get(key, sources[pos])
            if key in rows and issues[key].column == "translation":
                source = rows[key].corrected_text
            preceding = sources[max(0, pos - self.context_lines) : pos]
            following = sources[pos + 1 : pos + 1 + self.context_lines]
            try:
                translated = (
                    self._translate_single(source, [], [])
                    if key in isolate or issues[key].isolate
                    else self._translate_single(source, preceding, following)
                )
                proposed_corr = source if source != sources[pos].strip() else None
                rows[key] = make_translation_row(sources[pos], proposed_corr, translated)
                consecutive_single_failures = 0
            except (FatalAPIError, BatchTransportError):
                raise
            except Exception as err:
                self._check_running()
                row_err = RowFailure(
                    row_key=key,
                    stage="translate",
                    reason=f"单行补翻失败：{truncate_preview(str(err), 140)}",
                    original_text=sources[pos],
                    suggestion="可编辑该行原文后重试，或点击“跳过失败行并继续”先完成其余字幕。",
                )
                if self.skip_failed:
                    consecutive_single_failures += 1
                    breaker_tripped_err = err
                    auto_skipped_keys.add(key)
                    rows[key] = make_translation_row(
                        sources[pos],
                        None,
                        "",
                        review_note=f"翻译失败已跳过：{truncate_preview(str(err), 80)}",
                    )
                    self._record_skipped([row_err])
                    logger.warning("已跳过翻译失败行 %s：%s", key, err)
                else:
                    raise SubtitleValidationError(
                        f"第 {key} 行（{truncate_preview(sources[pos], 28)}）翻译失败：{err}",
                        stage="translate",
                        failed_rows=[row_err],
                        suggestion=row_err.suggestion,
                    ) from err

        remaining = {}
        if issues:
            checkable = {
                i: rows[k] for i, k in key_at_pos.items() if k not in auto_skipped_keys
            }
            remaining = alignment_issues(sources, checkable, self.target_language)
            if remaining:
                for pos, issue in remaining.items():
                    key = key_at_pos[pos]
                    source = sources[pos] if issue.column == "corrected_text" else rows[key].corrected_text
                    try:
                        translated = self._translate_single(source, [], [])
                        proposed_corr = source if source != sources[pos].strip() else None
                        rows[key] = make_translation_row(sources[pos], proposed_corr, translated)
                    except (FatalAPIError, BatchTransportError):
                        raise
                    except Exception as err:
                        self._check_running()
                        row_err = RowFailure(
                            row_key=key,
                            stage="translate",
                            reason=f"单行复译失败：{truncate_preview(str(err), 140)}",
                            original_text=sources[pos],
                            suggestion="可编辑该行原文后重试，或点击“跳过失败行并继续”先完成其余字幕。",
                        )
                        if self.skip_failed:
                            auto_skipped_keys.add(key)
                            rows[key] = make_translation_row(
                                sources[pos],
                                None,
                                "",
                                review_note=f"翻译失败已跳过：{truncate_preview(str(err), 80)}",
                            )
                            self._record_skipped([row_err])
                        else:
                            raise SubtitleValidationError(
                                f"第 {key} 行（{truncate_preview(sources[pos], 28)}）翻译失败：{err}",
                                stage="translate",
                                failed_rows=[row_err],
                                suggestion=row_err.suggestion,
                            ) from err
                checkable = {
                    i: rows[k] for i, k in key_at_pos.items() if k not in auto_skipped_keys
                }
                remaining = alignment_issues(sources, checkable, self.target_language)
            for pos, reason in remaining.items():
                key = key_at_pos[pos]
                rows[key] = rows[key]._replace(review_note=reason.message)
                logger.warning("字幕 %s 需人工复核：%s", key, reason.message)

        # Phase 2.5: Self-introduction (「〇〇役の〇〇です」) phonetic fuzzy matching & Role–VA validation
        auto_verified_cast_positions: Set[int] = set()
        active_cast_pairs = self._active_cast_pairs
        for pos, key in key_at_pos.items():
            if key not in rows or key in auto_skipped_keys:
                continue
            src = sources[pos]
            if "役" not in src:
                continue
            row = rows[key]
            proposed = row.corrected_text if row.translation_basis == "proposed_correction" else ""
            cast_res = validate_self_intro(
                src,
                proposed_corrected=proposed,
                current_translation=row.translation,
                target_language=self.target_language,
                cast_pairs=active_cast_pairs,
            )
            if cast_res.status == "auto_corrected" and cast_res.corrected_ja:
                new_tr = cast_res.updated_translation or row.translation
                rows[key] = make_translation_row(
                    src,
                    cast_res.corrected_ja,
                    new_tr,
                    review_note=row.review_note,
                )
                auto_verified_cast_positions.add(pos)
                logger.info(
                    "自我介绍高置信度自动校正 [%s]: %s -> %s (conf=%.2f)",
                    key,
                    src,
                    cast_res.corrected_ja,
                    cast_res.confidence,
                )
            elif cast_res.status == "exact":
                new_tr = cast_res.updated_translation or row.translation
                canonical_corr = cast_res.corrected_ja or None
                if new_tr != row.translation or proposed:
                    rows[key] = make_translation_row(
                        src,
                        canonical_corr,
                        new_tr,
                        review_note=row.review_note,
                    )
                auto_verified_cast_positions.add(pos)

        # Phase 3: L2 non-destructive content / glossary / text-phonetic / cast risk assessment
        l2_checkable = {
            i: rows[k]
            for i, k in key_at_pos.items()
            if k in rows and k not in auto_skipped_keys
        }
        l2_risks = assess_content_risks(
            sources,
            l2_checkable,
            self.target_language,
            verified_glossary=self.verified_glossary,
            cast_pairs=active_cast_pairs,
            auto_verified_cast_positions=auto_verified_cast_positions,
        )
        if l2_risks and self.enable_l3_review:
            l3_positions = high_confidence_l3_candidates(l2_risks)
            if l3_positions:
                self._run_l3_targeted_review(
                    prompt,
                    l3_positions,
                    key_at_pos,
                    sources,
                    rows,
                    active_chunk,
                    key_to_req_id,
                    req_id_to_key,
                    l2_risks,
                )
                l2_checkable = {
                    i: rows[k]
                    for i, k in key_at_pos.items()
                    if k in rows and k not in auto_skipped_keys
                }
                l2_risks = assess_content_risks(
                    sources,
                    l2_checkable,
                    self.target_language,
                    verified_glossary=self.verified_glossary,
                    cast_pairs=active_cast_pairs,
                    auto_verified_cast_positions=auto_verified_cast_positions,
                )
        for pos, risk_list in l2_risks.items():
            key = key_at_pos[pos]
            if key not in rows:
                continue
            existing_notes = [n for n in (rows[key].review_note or "").splitlines() if n.strip()]
            for flag in risk_list:
                if flag.requires_review and flag.message not in existing_notes:
                    existing_notes.append(flag.message)
            rows[key] = rows[key]._replace(review_note="\n".join(existing_notes))

        self._check_running()
        merged_rows = {**cached_partial_rows, **rows}
        if use_segment_cache and seg_request is not None:
            if self.use_cache:
                unhealthy_keys = (
                    set(auto_skipped_keys)
                    | {key_at_pos[pos] for pos in remaining}
                    | {key_at_pos[pos] for pos in l2_risks}
                )
                persist_healthy_segment_cache(
                    request=seg_request,
                    subtitle_chunk=subtitle_chunk,
                    rows=merged_rows,
                    cache_manager=self.cache_manager,
                    excluded_keys=unhealthy_keys,
                )
        else:
            saved_items = [
                {
                    "id": key_to_req_id[k],
                    "corrected_text": (
                        rows[k].corrected_text
                        if rows[k].translation_basis == "proposed_correction"
                        else None
                    ),
                    "translation": rows[k].translation,
                }
                for k in keys
                if k in rows
            ]
            if refresh_cache and not remaining and not auto_skipped_keys:
                self.cache_manager.set_llm_result(
                    content,
                    json.dumps({"items": saved_items}, ensure_ascii=False),
                    self.model,
                    **params,
                )
        return merged_rows

    def _run_l3_targeted_review(
        self,
        prompt: str,
        positions: List[int],
        key_at_pos: Dict[int, str],
        sources: List[str],
        rows: Dict[str, TranslationRow],
        active_chunk: Dict[str, Any],
        key_to_req_id: Dict[str, str],
        req_id_to_key: Dict[str, str],
        l2_risks: Dict[int, List[RiskFlag]],
    ) -> None:
        """L3 targeted second-pass review ONLY for high-confidence L2 risk rows."""
        review_targets = []
        review_req_ids = []
        risk_notes = {}
        for pos in positions:
            key = key_at_pos[pos]
            if key not in rows:
                continue
            rid = key_to_req_id[key]
            review_req_ids.append(rid)
            entry = self._build_target_entry(rid, active_chunk[key])
            entry["current_translation"] = rows[key].translation
            if rows[key].translation_basis == "proposed_correction":
                entry["current_corrected_text"] = rows[key].corrected_text
            review_targets.append(entry)
            risk_notes[rid] = "；".join(f.message for f in l2_risks.get(pos, ()))
        if not review_req_ids:
            return
        review_payload = json.dumps(
            {
                "定向复核要求": "仅复核以下高风险条目；若原译文已合理请保持，若确有术语遗漏、漏翻或片段纠错请修正为完整整句，仍按 {\"items\": [{\"id\", \"corrected_text\", \"translation\"}]} 输出。",
                "risks": risk_notes,
                "targets": review_targets,
            },
            ensure_ascii=False,
        )
        try:
            draft, _finish = self._invoke_api(
                prompt,
                review_payload,
                review_req_ids,
                metric_field="l3_review_requests",
            )
            parsed = self._batch_reply(draft, allowed_ids=set(review_req_ids))
        except (FatalAPIError, BatchTransportError):
            raise
        except Exception as exc:
            logger.warning("L3 定向复核失败（保留原 L2 风险提示）：%s", exc)
            return
        for pos in positions:
            key = key_at_pos[pos]
            rid = key_to_req_id[key]
            candidate = self._read_row(parsed.get(rid), sources[pos])
            if candidate is not None:
                rows[key] = candidate

    def _bisect_chunk(self, subtitle_chunk, before, after, depth: int, known_rows=None):
        items = list(subtitle_chunk.items())
        known_rows = known_rows or {}
        missing = {k: v for k, v in items if k not in known_rows}
        first_right = list(missing)[self._choose_bisect_index(missing)]
        mid = list(subtitle_chunk).index(first_right)
        left_chunk = dict(items[:mid])
        right_chunk = dict(items[mid:])
        self.metrics.inc("bisect_splits")
        logger.warning(
            "检测到输出截断/格式异常，执行有界二分拆批（depth=%d/%d，%d -> %d + %d）",
            depth + 1,
            self.max_bisect_depth,
            len(items),
            len(left_chunk),
            len(right_chunk),
        )
        left_after = [*right_chunk.values(), *after]
        right_before = [*before, *left_chunk.values()]
        left_res = self._translate_chunk(
            left_chunk, before=before, after=left_after, _bisect_depth=depth + 1, _known_rows=known_rows
        )
        right_res = self._translate_chunk(
            right_chunk, before=right_before, after=after, _bisect_depth=depth + 1, _known_rows=known_rows
        )
        merged = {}
        merged.update(left_res)
        merged.update(right_res)
        return merged

    @staticmethod
    def _batch_reply(content, *, allowed_ids: Optional[Set[str]] = None):
        """Parse batch JSON reply into {id: row_dict | None}.

        Supports the primary static ``{"items": [{"id", "corrected_text", "translation"}]}``
        protocol and gracefully normalizes legacy/weak-model keyed dicts ``{id: {...}}``.
        Duplicate IDs are explicitly marked as ``None`` so L1 validation rejects & repairs them
        instead of silently overwriting.
        """
        body = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, flags=re.DOTALL | re.I)
        if fenced:
            body = fenced.group(1).strip()
        if not body.startswith("{"):
            raise ValueError("批量返回没有按 JSON 对象格式输出")

        def unique_fields(pairs):
            fields = {}
            for key, value in pairs:
                fields[key] = None if key in fields else value
            return fields

        parsed = json.loads(body, object_pairs_hook=unique_fields)
        if not isinstance(parsed, dict):
            raise ValueError("批量返回顶层不是 JSON 对象")

        if "items" in parsed:
            items = parsed["items"]
            if not isinstance(items, list):
                raise ValueError("批量返回 items 字段不是数组")
            mapped: Dict[str, Any] = {}
            for entry in items:
                if not isinstance(entry, dict):
                    continue
                item_id = entry.get("id")
                if not isinstance(item_id, str) or not item_id.strip():
                    continue
                item_id = item_id.strip()
                if allowed_ids is not None and item_id not in allowed_ids:
                    continue
                if item_id in mapped:
                    # Duplicate ID in items array -> mark invalid for L1 repair, never overwrite.
                    mapped[item_id] = None
                else:
                    mapped[item_id] = entry
            return mapped

        if allowed_ids is not None:
            return {k: v for k, v in parsed.items() if k in allowed_ids}
        return parsed

    @staticmethod
    def _valid_translation(value, source):
        if not isinstance(value, str):
            return False
        value = value.strip()
        if not value or value == "ERROR":
            return False
        if value == source.strip():
            return True
        if value in {"corrected_text", "translation", "src", "items"} or re.fullmatch(
            r"Translated Subtitle \d+", value, re.I
        ):
            return False
        returned_lines = value.replace(r"\n", "\n").splitlines()
        source_lines = source.strip().replace(r"\n", "\n").splitlines()
        if len(returned_lines) > len(source_lines):
            return False
        envelope = r'^(?:```(?:json)?\s*)?\{\s*"(?:\d+|items|id|before|after|targets?|src|corrected_text|translation|revised_translation)"\s*:'
        return not re.match(envelope, value, re.I)

    def _cache_params(self, prompt):
        return {
            "translation_revision": 7,
            "target_language": self.target_language,
            "is_reflect": self.is_reflect,
            "temperature": self.temperature,
            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
        }

    def _translate_single(self, text, before, after):
        prompt = (
            f"你是字幕译者。只翻译最后一条用户消息，保留人称和语气，"
            f"只输出这一句的{self.target_language}译文。"
        )
        if self.custom_prompt:
            prompt += "\n术语和文稿要求：\n" + self.custom_prompt
        content = json.dumps({"before": before, "target": text, "after": after}, ensure_ascii=False)
        params = self._cache_params(prompt)
        cached = (
            self.cache_manager.get_llm_result(content, self.model, **params)
            if self.use_cache
            else None
        )
        if (
            cached
            and self._usable_single(cached, text)
            and not ((before or after) and same_wording(cached, CONTEXT_ACKNOWLEDGEMENT))
        ):
            return cached
        references = [{"before": before, "after": after}]
        if before or after:
            references.append({"before": [], "after": []})
        for reference in references:
            self._check_running()
            value, _ = self._invoke_api(prompt, text, reference=reference, metric_field="single_requests")
            self._check_running()
            value = re.sub(r"<think>.*?</think>", "", value or "", flags=re.DOTALL).strip()
            if (reference["before"] or reference["after"]) and same_wording(
                value, CONTEXT_ACKNOWLEDGEMENT
            ):
                continue
            if self._usable_single(value, text):
                if self.use_cache:
                    self.cache_manager.set_llm_result(content, value, self.model, **params)
                return value
        raise ValueError("补翻未返回与当前字幕对应的有效译文")

    def _usable_single(self, value, source):
        return self._valid_translation(value, source) and plausible_columns(
            source, source, value, self.target_language, self.custom_prompt
        )

    def _call_api(self, prompt: str, user_content: str, *, reference=None, history=(), target_ids=None) -> Any:
        self._check_running()
        messages = [{"role": "system", "content": prompt}, *history]
        if reference and (reference["before"] or reference["after"]):
            messages.extend(
                [
                    {"role": "user", "content": "只供理解语境的邻句：\n" + json.dumps(reference, ensure_ascii=False)},
                    {"role": "assistant", "content": CONTEXT_ACKNOWLEDGEMENT},
                ]
            )
        if reference is not None:
            user_content = f"将下面的原文翻译成{self.target_language}：\n{user_content}"
        messages.append({"role": "user", "content": user_content})
        options = dict(
            model=self.model, messages=messages, temperature=self.temperature, timeout=self.timeout
        )
        if target_ids is None:
            return self.client.chat.completions.create(**options)
        formats = [
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "subtitle_translation_items",
                        "strict": True,
                        "schema": ITEMS_JSON_SCHEMA,
                    },
                }
            },
            {"response_format": {"type": "json_object"}},
            {},
        ]
        level = self._format_level
        try:
            return self.client.chat.completions.create(**options, **formats[level])
        except APIStatusError as error:
            if level < len(formats) - 1 and error.status_code in (400, 422) and re.search(
                r"response[_. -]?(?:format|schema)|json[_. -]?(?:schema|object)|structured output|"
                r"anyOf|nullable|\bstrict\b|additionalProperties",
                str(error), re.I,
            ):
                raise _UnsupportedResponseFormat(level) from error
            raise


def _target_code(language, service, simplified, traditional, aliases=None):
    language = getattr(language, "value", language)
    codes = {**LANGUAGES, "简体中文": simplified, "繁体中文": traditional}
    code = codes.get(language, language)
    aliases = {"zh": simplified, "zh-CN": simplified, "zh-Hans": simplified,
               "zh-TW": traditional, "zh-Hant": traditional, **(aliases or {})}
    code = aliases.get(code, code)
    if code not in codes.values() and code not in aliases.values():
        raise ValueError(f"{service} 无法识别目标语言：{language}")
    return code


class GoogleTranslator(BaseTranslator):
    """谷歌翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
    ):
        self.target_code = _target_code(target_language, "Google", "zh-CN", "zh-TW", {"jw": "jv"})
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
        )
        self.session = requests.Session()
        self.endpoint = "https://translate.google.com/m"
        self.headers = {
            "User-Agent": "Mozilla/4.0 (compatible;MSIE 6.0;Windows NT 5.1;SV1;.NET CLR 1.1.4322;.NET CLR 2.0.50727;.NET CLR 3.0.04506.30)"
        }

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        target_lang = self.target_code

        for idx, text in subtitle_chunk.items():
            try:
                lookup_text = text[:5000]  # google translate max length (read/write use identical key)
                # 检查缓存
                cache_params = {"target_language": target_lang}
                cache_result = (
                    self.cache_manager.get_translation(
                        lookup_text, TranslatorType.GOOGLE.value, **cache_params
                    )
                    if self.use_cache
                    else None
                )

                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的Google翻译结果：{idx}")
                    continue

                response = self.session.get(
                    self.endpoint,
                    params={"tl": target_lang, "sl": "auto", "q": lookup_text},
                    headers=self.headers,
                    timeout=self.timeout,
                )

                response.raise_for_status()
                re_result = re.findall(
                    r'(?s)class="(?:t0|result-container)">(.*?)<', response.text
                )
                if re_result:
                    translated_text = html.unescape(re_result[0])
                    # 保存到缓存
                    if self.use_cache:
                        self.cache_manager.set_translation(
                            lookup_text,
                            translated_text,
                            TranslatorType.GOOGLE.value,
                            **cache_params,
                        )
                    result[idx] = translated_text
                else:
                    result[idx] = "ERROR"
                    logger.warning(f"无法从Google翻译响应中提取翻译结果: {idx}")
            except Exception as e:
                result[idx] = RowFailure(row_key=idx, stage="translate", original_text=text,
                                         reason=f"Google 翻译到 {target_lang} 失败：{e}")
        return result


class BingTranslator(BaseTranslator):
    """必应翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
    ):
        self.target_code = _target_code(target_language, "Bing", "zh-Hans", "zh-Hant", {"no": "nb", "tl": "fil", "jw": "jv"})
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
        )
        self.session = requests.Session()
        self.auth_endpoint = "https://edge.microsoft.com/translate/auth"
        self.translate_endpoint = (
            "https://api-edge.cognitive.microsofttranslator.com/translate"
        )
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
        }
        self._auth_lock = threading.Lock()
        self._init_session()

    def _init_session(self):
        """初始化会话，获取必要的token"""
        try:
            response = self.session.get(self.auth_endpoint, timeout=self.timeout)
            response.raise_for_status()
            self.auth_token = response.text
            self.headers["authorization"] = f"Bearer {self.auth_token}"
        except Exception as e:
            logger.error(f"初始化必应翻译会话失败: {str(e)}")
            raise RuntimeError(f"初始化必应翻译会话失败: {str(e)}")

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        target_lang = self.target_code

        # 准备批量翻译的数据
        texts_to_translate = []
        idx_map = []

        for idx, text in subtitle_chunk.items():
            lookup_text = text[:5000]  # 限制文本长度，读写缓存使用相同 key
            # 检查缓存
            cache_params = {"target_language": target_lang}
            cache_result = (
                self.cache_manager.get_translation(
                    lookup_text, TranslatorType.BING.value, **cache_params
                )
                if self.use_cache
                else None
            )

            if cache_result:
                result[idx] = cache_result
                logger.debug(f"使用缓存的Bing翻译结果：{idx}")
            else:
                texts_to_translate.append({"Text": lookup_text})
                idx_map.append(idx)

        if texts_to_translate:
            try:
                params = {
                    "to": target_lang,
                    "api-version": "3.0",
                    "includeSentenceLength": "true",
                }

                for attempt in range(2):
                    headers = self.headers.copy()
                    response = self.session.post(self.translate_endpoint, params=params,
                                                 headers=headers, json=texts_to_translate, timeout=self.timeout)
                    if response.status_code not in (401, 403) or attempt:
                        break
                    with self._auth_lock:
                        if self.headers.get("authorization") == headers.get("authorization"):
                            self._init_session()
                response.raise_for_status()
                translations = response.json()
                if not isinstance(translations, list) or len(translations) != len(idx_map):
                    raise ValueError("必应返回的译文数与请求行数不一致")

                # 处理翻译结果
                for i, translation in enumerate(translations):
                    idx = idx_map[i]
                    translated_text = translation["translations"][0]["text"]

                    # 保存到缓存
                    original_text = texts_to_translate[i]["Text"]
                    if self.use_cache:
                        self.cache_manager.set_translation(
                            original_text,
                            translated_text,
                            TranslatorType.BING.value,
                            **{"target_language": target_lang},
                        )

                    result[idx] = translated_text

            except Exception as e:
                logger.error(f"必应翻译失败: {str(e)}")
                for idx in idx_map:
                    if idx not in result:
                        result[idx] = RowFailure(row_key=idx, stage="translate", original_text=subtitle_chunk[idx],
                                                 reason=f"Bing 翻译到 {target_lang} 失败：{e}")

        return result


class DeepLXTranslator(BaseTranslator):
    """DeepLX翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        endpoint: Optional[str] = None,
    ):
        self.target_code = _target_code(target_language, "DeepLX", "zh", "zh-Hant", {"no": "nb", "jw": "jv"})
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
        )
        self.session = requests.Session()
        self.endpoint = endpoint or os.getenv("DEEPLX_ENDPOINT") or "https://api.deeplx.org/translate"

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        target_lang = self.target_code

        for idx, text in subtitle_chunk.items():
            try:
                # 检查缓存
                cache_params = {
                    "target_language": target_lang,
                    "endpoint": self.endpoint,
                }
                cache_result = (
                    self.cache_manager.get_translation(
                        text, TranslatorType.DEEPLX.value, **cache_params
                    )
                    if self.use_cache
                    else None
                )

                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的DeepLX翻译结果：{idx}")
                    continue

                response = self.session.post(
                    self.endpoint,
                    json={
                        "text": text,
                        "source_lang": "auto",
                        "target_lang": target_lang,
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                payload = response.json()
                if payload.get("code", 200) != 200 or not isinstance(payload.get("data"), str):
                    raise ValueError(payload.get("message") or "DeepLX 返回无效译文")
                translated_text = payload["data"]

                # 保存到缓存
                if self.use_cache:
                    self.cache_manager.set_translation(
                        text, translated_text, TranslatorType.DEEPLX.value, **cache_params
                    )

                result[idx] = translated_text
            except Exception as e:
                result[idx] = RowFailure(row_key=idx, stage="translate", original_text=text,
                                         reason=f"DeepLX 翻译到 {target_lang} 失败：{e}")
        return result


class TranslatorFactory:
    """翻译器工厂类"""

    @staticmethod
    def create_translator(
        translator_type: TranslatorType,
        thread_num: int = 5,
        batch_num: int = 10,
        target_language: str = "Chinese",
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        temperature: float = 0.3,
        is_reflect: bool = False,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        deeplx_endpoint: Optional[str] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        frozen_segment_ids: Optional[Iterable[str]] = None,
        source_language: str = "",
        glossary_version: str = "",
        verified_glossary: Optional[List[tuple]] = None,
        enable_l3_review: bool = False,
        cast_pairs: Optional[Iterable[CastPair]] = None,
        project_hint: str = "",
    ) -> BaseTranslator:
        """创建翻译器实例"""
        try:
            if translator_type == TranslatorType.OPENAI:
                return OpenAITranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    model=model,
                    custom_prompt=custom_prompt,
                    is_reflect=is_reflect,
                    temperature=temperature,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                    base_url=base_url,
                    api_key=api_key,
                    chunking_config=chunking_config,
                    frozen_segment_ids=frozen_segment_ids,
                    source_language=source_language,
                    glossary_version=glossary_version,
                    verified_glossary=verified_glossary,
                    enable_l3_review=enable_l3_review,
                    cast_pairs=cast_pairs,
                    project_hint=project_hint,
                )
            elif translator_type == TranslatorType.GOOGLE:
                batch_num = 5
                return GoogleTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                )
            elif translator_type == TranslatorType.BING:
                batch_num = 10
                return BingTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                )
            elif translator_type == TranslatorType.DEEPLX:
                batch_num = 5
                return DeepLXTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                    endpoint=deeplx_endpoint,
                )
            else:
                raise ValueError(f"不支持的翻译器类型：{translator_type}")
        except Exception as e:
            logger.error(f"创建翻译器失败：{str(e)}")
            raise
