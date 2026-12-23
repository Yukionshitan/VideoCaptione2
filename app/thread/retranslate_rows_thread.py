# -*- coding: utf-8 -*-
"""Background thread for localized row re-translation with AsyncWriteGuard validation."""

from __future__ import annotations

from copy import deepcopy
import time

from PyQt5.QtCore import pyqtSignal

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, trim_subtitle_ending
from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.entities import SubtitleConfig, TranslatorServiceEnum
from app.core.subtitle_processor.errors import truncate_preview
from app.core.subtitle_processor.rate_limit import (
    MAX_RETRY_AFTER_SECONDS, RateLimitRegistry, normalize_llm_credentials, retry_time_hint,
)
from app.core.subtitle_processor.translate import (
    OpenAITranslator,
    TranslatorFactory,
    TranslatorType,
)
from app.core.subtitle_processor.translation_alignment import TranslationRow, assess_sequence_risks
from app.core.subtitle_processor.translation_context import (
    ProjectTranslationContext,
    normalize_glossary_language,
    with_auto_glossary,
)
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
        glossary_entries=(),
        do_not_translate_rules=(),
        glossary_version: str = "",
        resume_keys=(),
        cast_pairs=(),
        project_hint: str = "",
        source_language: str = "",
        project_generation: int | None = None,
        write_guards: dict[str, AsyncWriteGuard] | None = None,
    ):
        super().__init__()
        self.rows = sorted(set(rows))
        self.snapshot = snapshot
        # A successful translation supersedes failures and translation-specific warnings.
        # Identify existing source-only alerts once, including runs spanning several batches.
        keys = list(snapshot)
        self._source_notes = {
            keys[pos]: tuple(risk.message for risk in risks if risk.column == "original_subtitle")
            for pos, risks in assess_sequence_risks(list(snapshot.values())).items()
        }
        self.subtitle_config = subtitle_config
        self.custom_prompt_text = (
            subtitle_config.custom_prompt_text
            if custom_prompt_text is None
            else custom_prompt_text
        )
        self.verified_glossary = tuple(verified_glossary)
        self.glossary_entries = tuple(glossary_entries)
        self.do_not_translate_rules = tuple(do_not_translate_rules)
        self.glossary_version = glossary_version
        self.resume_keys = frozenset(resume_keys)
        self._resumed: dict[str, TranslationRow] = {}
        self.cast_pairs = tuple(cast_pairs or ())
        self.project_hint = str(project_hint or "")
        self.source_language = str(source_language or "")
        self.project_generation = project_generation
        self.write_guards: dict[str, AsyncWriteGuard] = dict(write_guards or {})
        self.translator = None
        self._last_progress = 0

    def _report_retry(self, message: str) -> None:
        if not self.cancel_token.event.is_set():
            self.progress.emit(self._last_progress, message)

    @classmethod
    def for_workspace(cls, workspace: SubtitleWorkspace, rows: list[int], media_path: str | None, *, resume_keys=()):
        source = workspace.subtitle_path
        subtitle_config = TaskFactory.create_subtitle_task(file_path=source or "subtitle.srt").subtitle_config
        project_lang = workspace.effective_target_language()
        if project_lang:
            subtitle_config.target_language = project_lang
        context, _ = ProjectTranslationContext.load(source, media_path)
        target_lang_key = normalize_glossary_language(subtitle_config.target_language)
        if context.has_context:
            dnt_rules = context.active_do_not_translate()
            verified_entries = context.verified_glossary(target_lang_key)
            active_entries = context.active_glossary_entries(target_lang_key, include_suggested=True)
            # Even an empty structured bucket supersedes the old generated prompt.
            prompt = context.compile_base_prompt_text()
            glossary_ver = context.global_context_version(target_lang_key)
        else:
            dnt_rules = ()
            verified_entries = ()
            active_entries = ()
            base = workspace.base_prompt_text
            prompt = with_auto_glossary(base, workspace.auto_glossary_prompt)
            glossary_ver = ""
        if resume_keys:
            resume_keys = workspace.model.translation_resume_keys(rows).intersection(resume_keys)
        project_label = context.project_label if context.has_context else ""
        source_language = ""
        if source:
            try:
                evidence_track, _ = load_project_evidence(source, media_path)
                if evidence_track is not None:
                    source_language = (
                        str(getattr(evidence_track, "language", "") or "").strip()
                        or str(getattr(evidence_track, "detected_language", "") or "").strip()
                    )
            except Exception:
                source_language = ""
        write_guards = workspace.capture_write_guards(rows)
        return cls(
            rows,
            deepcopy(workspace.model._data),
            subtitle_config,
            prompt,
            resume_keys=resume_keys,
            glossary_version=glossary_ver,
            verified_glossary=list(verified_entries),
            glossary_entries=list(active_entries),
            do_not_translate_rules=list(dnt_rules),
            cast_pairs=context.effective_cast_pairs(target_lang_key) if context.has_context else (),
            project_hint="\n".join(filter(None, (source, media_path, project_label))),
            source_language=source_language,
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
        else:
            live_key = key
            original = self.snapshot.get(key)
            if (
                workspace.project_generation != self.project_generation
                or original is None
                or original.get("review_status") == "frozen"
                or workspace.model._data.get(key) != original
            ):
                return False
        # The guard covers text, status and revisions. A dismissal or a rejected
        # correction can also change eligibility without changing any text.
        if key in self.resume_keys and live_key not in workspace.model.translation_resume_keys([int(live_key) - 1]):
            return False
        workspace.model.update_data(
            {live_key: translated},
            resumed_rows={live_key: self._resumed.get(key)},
            clean_corrections=self.subtitle_config.need_remove_punctuation,
            target_language=self.subtitle_config.target_language,
            verified_glossary=self.verified_glossary,
            do_not_translate_rules=self.do_not_translate_rules,
            retain_notes=self._source_notes.get(key, ()),
            source_language=self.source_language,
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
            resume = active_ids.intersection(self.resume_keys) if service == TranslatorServiceEnum.OPENAI else set()
            published_ids = set()
            failure_notes = {}
            for group, recovering in ((resume, True), (active_ids - resume, False)):
                if not group:
                    continue
                self.cancel_token.check()
                self.translator = self._make_translator(service, recovering)
                try:
                    if hasattr(self.translator, "set_retry_callback"):
                        self.translator.set_retry_callback(self._report_retry)
                    self._translate_group(
                        keys, sources, group, service, recovering, total, published_ids, failure_notes,
                    )
                finally:
                    self.translator.stop()
                    self.translator = None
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

    def _make_translator(self, service, recovering):
        cfg = self.subtitle_config
        common = dict(
            thread_num=max(1, cfg.thread_num),
            batch_num=max(1, cfg.batch_size),
            target_language=cfg.target_language or "简体中文",
            skip_failed=True,
            use_cache=bool(recovering and cfg.use_cache),
        )
        if service == TranslatorServiceEnum.OPENAI:
            base_url, api_key = normalize_llm_credentials(cfg.base_url, cfg.api_key)
            # Cached resumes still need to run local validation and can recover clean hits.
            if not common["use_cache"]:
                wait, status = RateLimitRegistry.blocked_remaining(base_url, api_key)
                if wait > MAX_RETRY_AFTER_SECONDS:
                    raise ValueError(f"翻译服务限流（HTTP {status or 429}），已暂停未发送的补翻请求"
                                     + retry_time_hint(wait))
            return OpenAITranslator(
                **common, model=(cfg.llm_model or "").strip() or "gpt-4o-mini",
                custom_prompt=self.custom_prompt_text or "", is_reflect=cfg.need_reflect,
                base_url=base_url, api_key=api_key,
                verified_glossary=list(self.verified_glossary),
                glossary_entries=list(self.glossary_entries),
                do_not_translate_rules=list(self.do_not_translate_rules),
                glossary_version=self.glossary_version, source_is_final=not recovering,
                source_language=self.source_language,
                cast_pairs=list(self.cast_pairs), project_hint=self.project_hint, enable_l3_review=True,
            )
        choices = {
            TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
            TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
        }
        if service not in choices:
            raise ValueError(f"当前翻译服务不支持局部补翻：{service}")
        return TranslatorFactory.create_translator(
            **common, translator_type=choices[service], deeplx_endpoint=cfg.deeplx_endpoint,
            do_not_translate_rules=list(self.do_not_translate_rules),
        )

    def _translate_group(self, keys, sources, group, service, recovering, total, published, failures):
        llm = service == TranslatorServiceEnum.OPENAI
        if llm and not recovering and total == 1:
            key = next(iter(group))
            row = keys.index(key)
            before = [s for s in sources[max(0, row - 2):row] if s]
            after = [s for s in sources[row + 1:row + 3] if s]
            started = time.perf_counter()
            try:
                text = self.translator._translate_single(sources[row], before, after)
                if text and text.strip():
                    self._publish_translation(key, text)
                    published.add(key)
            finally:
                self.translator.log_metrics(started)
            return

        entries = []
        for key, source in zip(keys, sources):
            if not source or (not llm and key not in group):
                continue
            row = self.snapshot[key]
            if recovering and row.get("review_status") == "ignored":
                continue
            seg = ASRDataSeg(
                source, row["start_time"], row["end_time"],
                segment_id=(row.get("segment_id") or key) if recovering else key,
            )
            entries.append((key, seg))
        # ASRData sorts by time. Use the same stable order for editor keys and request IDs.
        entries.sort(key=lambda entry: entry[1].start_time)
        segments = ASRData([seg for _, seg in entries])
        keys_by_row = {
            str(i): key for i, (key, _) in enumerate(entries, 1) if key in group
        }
        if llm:
            completed = set()
            offset = len(published)

            def publish_batch(results):
                self.cancel_token.check()
                for row_key, result in results.items():
                    key = keys_by_row.get(row_key)
                    if key is None:
                        continue
                    completed.add(key)
                    text = result.translation if isinstance(result, TranslationRow) else result
                    if text and key not in published:
                        if recovering and isinstance(result, TranslationRow):
                            self._resumed[key] = result
                        self._publish_translation(key, text)
                        published.add(key)
                count = offset + len(completed)
                self._last_progress = min(99, count * 100 // total)
                self.progress.emit(self._last_progress, f"已处理 {count}/{total} 条")

            self.translator.row_result_callback = publish_batch
            translated = self.translator.translate_subtitle(segments, selected_keys=keys_by_row)
        else:
            translated = self.translator.translate_subtitle(segments)
        check_cancelled()
        for index, seg in enumerate(translated.segments, 1):
            key = keys_by_row.get(str(index)) if recovering else seg.segment_id
            if key not in group or key in published:
                continue
            if seg.translated_text:
                if recovering:
                    self._resumed[key] = TranslationRow(
                        seg.corrected_text,
                        seg.translated_text,
                        seg.translation_note,
                        seg.translation_basis,
                        seg.basis_text,
                        seg.basis_text_hash,
                    )
                self._publish_translation(key, seg.translated_text)
                published.add(key)
            else:
                failures[key] = seg.translation_note or "未返回译文"

    def _publish_translation(self, key, text):
        self.cancel_token.check()
        if self.subtitle_config.need_remove_punctuation:
            row = self.snapshot.get(key, {})
            text = trim_subtitle_ending(
                text, do_not_translate_rules=self.do_not_translate_rules,
                source_text=row.get("corrected_text") or row.get("original_subtitle") or "",
            )
        self.row_updated.emit(key, text)

    def stop(self):
        super().stop()
        if self.translator is not None:
            try:
                self.translator.stop()
            except Exception:
                pass
