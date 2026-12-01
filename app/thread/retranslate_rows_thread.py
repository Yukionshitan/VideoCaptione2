# -*- coding: utf-8 -*-
"""Background thread for localized row re-translation with AsyncWriteGuard validation."""

from __future__ import annotations

from copy import deepcopy
import threading
import time

from PyQt5.QtCore import pyqtSignal

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, trim_subtitle_ending
from app.core.entities import SubtitleConfig, TranslatorServiceEnum
from app.core.subtitle_processor.errors import truncate_preview
from app.core.subtitle_processor.rate_limit import normalize_llm_credentials
from app.core.subtitle_processor.translate import (
    OpenAITranslator,
    TranslatorFactory,
    TranslatorType,
)
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
from app.core.subtitle_workspace import AsyncWriteGuard, SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.thread.cancellable_thread import CancellableThread, cancellable_run

retranslate_logger = setup_logger("subtitle_retranslation")


class RetranslateRowsThread(CancellableThread):
    """Retranslate only selected subtitle rows using surrounding lines as context."""

    progress = pyqtSignal(int, str)
    row_updated = pyqtSignal(str, str)
    finished = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(
        self,
        rows: list[int],
        snapshot: dict,
        subtitle_config: SubtitleConfig,
        custom_prompt_text: str | None = None,
        *,
        verified_glossary=(),
        cast_pairs=(),
        project_hint: str = "",
        project_generation: int | None = None,
        write_guards: dict[str, AsyncWriteGuard] | None = None,
    ):
        super().__init__()
        self.rows = sorted(set(rows))
        self.snapshot = snapshot
        self.subtitle_config = subtitle_config
        self.custom_prompt_text = (
            subtitle_config.custom_prompt_text
            if custom_prompt_text is None
            else custom_prompt_text
        )
        self.verified_glossary = tuple(verified_glossary)
        self.cast_pairs = tuple(cast_pairs or ())
        self.project_hint = str(project_hint or "")
        self.project_generation = project_generation
        self.write_guards: dict[str, AsyncWriteGuard] = dict(write_guards or {})
        self.translator = None

    @classmethod
    def for_workspace(cls, workspace: SubtitleWorkspace, rows: list[int], media_path: str | None):
        source = workspace.subtitle_path
        subtitle_config = TaskFactory.create_subtitle_task(file_path=source or "subtitle.srt").subtitle_config
        project_lang = workspace.effective_target_language()
        if project_lang:
            subtitle_config.target_language = project_lang
        context, _ = ProjectTranslationContext.load(source, media_path)
        prompt = context.compile_prompt_text() if context.exists_on_disk else workspace.custom_prompt_text
        project_label = context.project_label if context.exists_on_disk else ""
        write_guards = workspace.capture_write_guards(rows)
        return cls(
            rows,
            deepcopy(workspace.model._data),
            subtitle_config,
            prompt,
            verified_glossary=[(entry.source, entry.target) for entry in context.verified_glossary()],
            cast_pairs=context.effective_cast_pairs() if context.exists_on_disk else (),
            project_hint="\n".join(filter(None, (source, media_path, project_label))),
            project_generation=workspace.project_generation,
            write_guards=write_guards,
        )

    def apply_result(self, workspace: SubtitleWorkspace, key: str, translated: str) -> bool:
        if self.cancel_token.event.is_set():
            return False
        guard = self.write_guards.get(key)
        if guard is not None:
            live_key, _rejection = workspace.validate_write_guard(
                guard,
                operation="retranslate",
                check_translation_revision=True,
                allow_frozen=False,
                candidate_text=translated,
            )
            if live_key is None:
                return False
            workspace.model.update_data(
                {live_key: translated},
                clean_corrections=self.subtitle_config.need_remove_punctuation,
                target_language=self.subtitle_config.target_language,
                verified_glossary=self.verified_glossary,
            )
            workspace.dirty = True
            return True

        original = self.snapshot.get(key)
        if (
            workspace.project_generation != self.project_generation
            or original is None
            or workspace.model._data.get(key) != original
        ):
            return False
        workspace.model.update_data(
            {key: translated},
            clean_corrections=self.subtitle_config.need_remove_punctuation,
            target_language=self.subtitle_config.target_language,
            verified_glossary=self.verified_glossary,
        )
        workspace.dirty = True
        return True

    @cancellable_run
    def run(self):
        try:
            if not self.rows:
                self.finished.emit(0)
                return
            cfg_sub = self.subtitle_config
            keys = list(self.snapshot.keys())
            sources = [
                (
                    self.snapshot[key].get("corrected_text")
                    or self.snapshot[key].get("original_subtitle")
                    or ""
                ).strip()
                for key in keys
            ]
            valid_rows = [row for row in self.rows if 0 <= row < len(keys) and sources[row]]
            active_ids = {keys[row] for row in valid_rows}
            total = len(active_ids)
            if not total:
                self.finished.emit(0)
                return

            service = cfg_sub.translator_service or TranslatorServiceEnum.OPENAI
            self.progress.emit(0, f"正在补翻 {total} 条字幕")
            if service == TranslatorServiceEnum.OPENAI:
                base_url, api_key = normalize_llm_credentials(cfg_sub.base_url, cfg_sub.api_key)
                model = (cfg_sub.llm_model or "").strip() or "gpt-4o-mini"
                self.translator = OpenAITranslator(
                    thread_num=max(1, cfg_sub.thread_num),
                    batch_num=max(1, cfg_sub.batch_size),
                    target_language=cfg_sub.target_language or "简体中文",
                    model=model,
                    custom_prompt=self.custom_prompt_text or "",
                    is_reflect=cfg_sub.need_reflect,
                    skip_failed=True,
                    use_cache=False,
                    base_url=base_url,
                    api_key=api_key,
                    verified_glossary=list(self.verified_glossary),
                    source_is_final=True,
                    cast_pairs=list(self.cast_pairs),
                    project_hint=self.project_hint,
                )
                if total == 1:
                    row = valid_rows[0]
                    before = [s for s in sources[max(0, row - 2):row] if s]
                    after = [s for s in sources[row + 1:row + 3] if s]
                    started = time.perf_counter()
                    try:
                        self._publish_translation(
                            keys[row], self.translator._translate_single(sources[row], before, after)
                        )
                    finally:
                        self.translator.log_metrics(started)
                    self.progress.emit(100, "已补翻 1 条字幕")
                    self.finished.emit(1)
                    return
            else:
                translator_map = {
                    TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
                    TranslatorServiceEnum.BING: TranslatorType.BING,
                    TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
                }
                if service not in translator_map:
                    raise ValueError(f"当前翻译服务不支持局部补翻：{service}")
                self.translator = TranslatorFactory.create_translator(
                    translator_type=translator_map[service],
                    thread_num=max(1, cfg_sub.thread_num),
                    batch_num=max(1, cfg_sub.batch_size),
                    skip_failed=True,
                    target_language=cfg_sub.target_language or "简体中文",
                    use_cache=False,
                    deeplx_endpoint=cfg_sub.deeplx_endpoint,
                )

            segments = ASRData(
                [
                    ASRDataSeg(
                        source,
                        self.snapshot[key]["start_time"],
                        self.snapshot[key]["end_time"],
                        segment_id=key,
                    )
                    for key, source in zip(keys, sources)
                    if source and (service == TranslatorServiceEnum.OPENAI or key in active_ids)
                ]
            )
            published_ids = set()
            if service == TranslatorServiceEnum.OPENAI:
                keys_by_row = {
                    str(i): seg.segment_id
                    for i, seg in enumerate(segments, 1)
                    if seg.segment_id in active_ids
                }
                completed_rows = set()
                progress_lock = threading.Lock()

                def publish_batch(results):
                    self.cancel_token.check()
                    with progress_lock:
                        for row_key, translation in results.items():
                            key = keys_by_row.get(row_key)
                            if key is not None and translation:
                                self._publish_translation(key, translation)
                                published_ids.add(key)
                        completed_rows.update(keys_by_row.keys() & results.keys())
                        count = len(completed_rows)
                        self.progress.emit(min(99, count * 100 // total), f"已处理 {count}/{total} 条")

                self.translator.update_callback = publish_batch
                translated_data = self.translator.translate_subtitle(segments, selected_keys=keys_by_row)
            else:
                translated_data = self.translator.translate_subtitle(segments)
            check_cancelled()
            failure_notes = {}
            for seg in translated_data.segments:
                if seg.segment_id not in active_ids:
                    continue
                if seg.translated_text:
                    if seg.segment_id not in published_ids:
                        self._publish_translation(seg.segment_id, seg.translated_text)
                    published_ids.add(seg.segment_id)
                else:
                    failure_notes[seg.segment_id] = seg.translation_note or "未返回译文"
            count = len(published_ids)
            if count < total:
                missing_ids = [key for key in keys if key in active_ids and key not in published_ids]
                first = missing_ids[0]
                reason = truncate_preview(failure_notes.get(first, "未返回译文"), 160)
                raise ValueError(f"已补翻 {count}/{total} 条，{len(missing_ids)} 条待补翻。第 {first} 行：{reason}")
            self.progress.emit(100, f"已补翻 {count} 条字幕")
            self.finished.emit(count)
        except Exception as exc:
            check_cancelled()
            detail = truncate_preview(str(exc), 260)
            retranslate_logger.warning("字幕补翻未完成：%s", detail)
            self.error.emit(detail)
        finally:
            if self.translator is not None:
                self.translator.stop()

    def _publish_translation(self, key, text):
        self.cancel_token.check()
        if self.subtitle_config.need_remove_punctuation:
            text = trim_subtitle_ending(text)
        self.row_updated.emit(key, text)

    def stop(self):
        super().stop()
        if self.translator is not None:
            try:
                self.translator.stop()
            except Exception:
                pass
