"""Qt background threads for subtitle review assistance and agent adjudication.

Extracted from `app/core/subtitle_processor/` so core modules stay decoupled from
`PyQt5` and `app.thread`.
"""

from __future__ import annotations

import threading
from time import perf_counter
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from app.core.entities import SubtitleConfig
from app.core.subtitle_processor import agent_reviewer, review_assistant
from app.core.subtitle_processor.semantic_review import scan_subtitles
from app.core.subtitle_processor.agent_review.packer import (
    finalize_managed_cli_pack,
    managed_cli_pack_root,
    prepare_cli_audio,
)
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("review_threads")


class SemanticScanThread(CancellableThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, rows, *, language, context, readings, config, previous=None,
                 cache_scope=None, stretched_words=None, boundary_words=None, auto_listen=False):
        super().__init__()
        self.rows = rows
        self.language = language
        self.context = context
        self.readings = readings
        self.previous = previous
        self.cache_scope = cache_scope
        self.stretched_words = stretched_words
        self.boundary_words = boundary_words
        self.auto_listen = auto_listen
        self.config = config

    @cancellable_run
    def run(self):
        try:
            report = scan_subtitles(
                self.rows, language=self.language, context=self.context, readings=self.readings,
                previous=self.previous, cache_scope=self.cache_scope, stretched_words=self.stretched_words,
                boundary_words=self.boundary_words,
                config=self.config, stop_event=self.cancel_token.event, progress=self.progress.emit,
            )
            check_cancelled()
            self.finished.emit(report)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class AgentPackExportThread(CancellableThread):
    """Background thread exporting an `agent_review_pack` (with FFmpeg audio slicing)."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)  # AgentReviewPackInfo
    error = pyqtSignal(str)

    def __init__(self, kwargs: Dict[str, Any]):
        super().__init__()
        self._kwargs = dict(kwargs)

    @cancellable_run
    def run(self):
        try:
            pack_info = agent_reviewer.export_agent_review_pack(
                **self._kwargs,
                progress=lambda pct, msg: self.progress.emit(pct, msg),
            )
            check_cancelled()
            self.progress.emit(100, f"核查包已导出（共 {pack_info.item_count} 项）")
            self.finished.emit(pack_info)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class AgentCliReviewThread(CancellableThread):
    """Background thread: export review pack -> invoke CLI agent -> parse `decisions.json`."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)  # Tuple[AgentReviewPackInfo, AgentDecisionBundle]
    error = pyqtSignal(str)

    def __init__(
        self,
        *,
        backend: str,
        custom_template: str,
        export_kwargs: Dict[str, Any],
        timeout: int = 600,
        chunk_size: int = agent_reviewer.AGENT_CLI_CHUNK_SIZE,
    ):
        super().__init__()
        self.backend = backend
        self.custom_template = custom_template
        self.export_kwargs = dict(export_kwargs)
        self.timeout = int(timeout)
        self.chunk_size = int(chunk_size)

    @cancellable_run
    def run(self):
        pack_info = None
        managed_root = None
        try:
            self.progress.emit(0, "正在检查 Agent CLI…")
            available, detail = agent_reviewer.probe_agent_cli(self.backend, custom_template=self.custom_template)
            check_cancelled()
            if not available:
                raise RuntimeError(detail)

            export_kwargs = dict(self.export_kwargs)
            media_path = export_kwargs.get("media_path")
            slice_audio = export_kwargs.pop("slice_audio", True)
            boost_audio = bool(export_kwargs.get("boost_audio", False))
            if export_kwargs.get("pack_dir") is None:
                managed_root = managed_cli_pack_root(
                    export_kwargs.get("subtitle_path"), media_path, export_kwargs.get("session_id", ""),
                )
                export_kwargs["pack_dir"] = managed_root
            pack_info = agent_reviewer.export_agent_review_pack(
                **export_kwargs,
                cli_run=True,
                slice_audio=False,
                progress=lambda pct, msg: self.progress.emit(min(55, pct), msg),
            )
            check_cancelled()
            if pack_info.item_count == 0:
                self.finished.emit(
                    (pack_info, agent_reviewer.AgentDecisionBundle(batch_id=pack_info.batch_id))
                )
                return
            prepare_audio = None
            if slice_audio and media_path and Path(media_path).is_file():
                def prepare_audio(items):
                    prepare_cli_audio(pack_info, items, media_path, boost_audio)

            bundle = agent_reviewer.run_agent_cli_chunked(
                self.backend,
                pack_info,
                custom_template=self.custom_template,
                timeout=self.timeout,
                chunk_size=self.chunk_size,
                progress=lambda pct, msg: self.progress.emit(pct, msg),
                prepare_audio=prepare_audio,
            )
            check_cancelled()
            agent_reviewer._publish_agent_cli_result(pack_info, bundle)
            self.progress.emit(100, f"Agent 裁判完成，共返回 {len(bundle.decisions)} 条裁决")
            self.finished.emit((pack_info, bundle))
        except Exception as exc:
            check_cancelled()
            logger.exception("Agent CLI 裁判执行失败 (backend=%s): %s", self.backend, exc)
            self.error.emit(str(exc))
        finally:
            if managed_root is not None and pack_info is not None:
                try:
                    finalize_managed_cli_pack(managed_root, pack_info)
                except OSError as exc:
                    logger.warning("无法清理旧 Agent 核查缓存：%s", exc)


class CompareCandidatesThread(CancellableThread):
    """Background thread running read-only Chinese context comparison."""

    ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, kwargs: Dict[str, Any]):
        super().__init__()
        self._kwargs = dict(kwargs)
        self._stop_event = threading.Event()

    def stop(self):
        super().stop()
        self._stop_event.set()

    @cancellable_run
    def run(self):
        try:
            result = review_assistant.compare_candidates_in_chinese(
                **self._kwargs, stop_event=self._stop_event
            )
            check_cancelled()
            self.ready.emit(result)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


_FIT_LABELS = {"good": "契合剧情", "possible": "可能", "unlikely": "不太通顺/疑幻觉"}


def relisten_scoring_request(item, subtitle_rows: Optional[dict], idx: int = 0) -> Optional[dict]:
    """Build the context-scoring request for one relisten result from the current table rows."""
    from app.core.bk_asr.row_retranscriber import MultiPassRowResult, _is_spelling_variant_same_reading

    if isinstance(item, MultiPassRowResult):
        candidates = item.texts_for_context()
        if not any(not c.matches_rejected and not c.is_looping for c in item.candidates):
            return None
    else:
        candidates = [
            t for t in dict.fromkeys((item.whisper_text, item.qwen_text, item.recommended_text)) if t and t.strip()
        ]
    if not candidates or all(_is_spelling_variant_same_reading(item.current_text, t) for t in candidates):
        return None
    target_rows = list(item.source_rows) or ([item.row_index] if item.row_index >= 0 else [])
    context = review_assistant.relisten_context_for_rows(dict(subtitle_rows or {}), target_rows)
    return {"id": str(idx), "current_text": item.current_text, "candidates": candidates, **context}


def score_relisten_results(
    results: Sequence[Any],
    subtitle_rows: Optional[dict],
    *,
    subtitle_config: Optional[SubtitleConfig],
    custom_prompt: str = "",
    target_language: str = "",
    stop_event: Optional[threading.Event] = None,
    progress=None,
    gloss_fn=None,
    skip_agreed: bool = False,
) -> list:
    """Attach context scores (fit and Chinese gloss) to relisten results and sign them.

    The signature records the scoring version and the exact context sent, so a cached
    score is reused only while that context still holds. Rows the model did not answer
    stay unsigned and are scored again next time.
    """
    from dataclasses import replace

    from app.core.bk_asr.row_retranscriber import (
        MultiPassRowResult,
        has_context_scores,
        missing_scored_candidates,
        relisten_scoring_signature,
    )

    results = list(results)
    requests, signatures = [], {}
    for idx, item in enumerate(results):
        if (
            skip_agreed
            and isinstance(item, MultiPassRowResult)
            and item.candidates
            and all(c.matches_rejected for c in item.candidates)
        ):
            continue
        request = relisten_scoring_request(item, subtitle_rows, idx)
        if not request:
            continue
        signature = relisten_scoring_signature(
            request, target_language, custom_prompt=custom_prompt, subtitle_config=subtitle_config,
        )
        pending = request["candidates"]
        if item.scoring_signature == signature and not item.stale_scoring:
            pending = missing_scored_candidates(item, pending)
        if pending:
            requests.append({**request, "candidates": pending})
            signatures[str(idx)] = signature
    if not requests or subtitle_config is None:
        return results
    if progress:
        progress(88, f"正在为 {len(requests)} 项重听候选生成中文语境参考…")
    gloss = gloss_fn or review_assistant.gloss_candidates_batch_in_chinese
    started = perf_counter()
    gloss_by_id = gloss(
        requests,
        subtitle_config=subtitle_config,
        custom_prompt=custom_prompt,
        target_language=target_language,
        stop_event=stop_event,
        progress=(
            (lambda done, total: progress(88 + int(10 * done / max(1, total)), f"正在生成中文语境参考 ({done}/{total})…"))
            if progress
            else None
        ),
    )
    by_id = {req["id"]: req for req in requests}
    logger.info("中文参考 rows=%d elapsed=%.2fs", len(requests), perf_counter() - started)
    scored = []
    for idx, item in enumerate(results):
        request = by_id.get(str(idx))
        if request is None:
            scored.append(item)
            continue
        raw = gloss_by_id.get(str(idx)) or {}
        gloss_map = {
            text: entry for text, entry in raw.items()
            if text in request["candidates"] and isinstance(entry, dict)
            and str(entry.get("chinese") or "").strip()
        }
        if not gloss_map:
            scored.append(
                item if has_context_scores(item) else replace(item, scoring_signature="", stale_scoring=True)
            )
            continue
        signature = signatures[str(idx)]
        if isinstance(item, MultiPassRowResult):
            candidates = []
            for cand in item.candidates:
                entry = gloss_map.get(cand.text)
                if entry:
                    fit = entry.get("fit", "")
                    note = " · ".join(p for p in (_FIT_LABELS.get(fit, ""), entry.get("note", "")) if p)
                    cand = replace(cand, chinese_gloss=entry["chinese"], fit=fit, fit_note=note)
                candidates.append(cand)
            scored.append(replace(item, candidates=candidates, scoring_signature=signature, stale_scoring=False))
        else:
            prior = item.chinese_gloss_map if item.scoring_signature == signature and not item.stale_scoring else None
            scored.append(
                replace(item, chinese_gloss_map={**(prior or {}), **gloss_map},
                        scoring_signature=signature, stale_scoring=False)
            )
    return scored


class RelistenRescoreThread(CancellableThread):
    """Re-score cached relisten readings whose context scores are stale, without decoding audio again."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(
        self,
        results: Sequence[Any],
        *,
        subtitle_rows: Optional[dict],
        subtitle_config: Optional[SubtitleConfig],
        custom_prompt: str = "",
        target_language: str = "",
    ):
        super().__init__()
        self.results = list(results)
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        self.target_language = str(target_language or "")
        self._stop_event = threading.Event()

    def stop(self):
        super().stop()
        self._stop_event.set()

    @cancellable_run
    def run(self):
        from app.core.bk_asr.row_retranscriber import (
            MultiPassRowResult,
            apply_multipass_context_ranking,
            extract_glossary_source_terms,
        )

        try:
            scored = score_relisten_results(
                self.results,
                self.subtitle_rows,
                subtitle_config=self.subtitle_config,
                custom_prompt=self.custom_prompt,
                target_language=self.target_language,
                stop_event=self._stop_event,
                progress=self.progress.emit,
            )
            check_cancelled()
            protected_terms = extract_glossary_source_terms(self.custom_prompt)
            ranked = [
                apply_multipass_context_ranking(item, protected_terms=protected_terms)
                if isinstance(item, MultiPassRowResult)
                else item.with_context_ranking()
                for item in scored
            ]
            self.progress.emit(100, f"已按当前语境重新评分 {len(ranked)} 项重听结果")
            self.finished.emit(ranked)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class MultiPassRetranscribeThread(CancellableThread):
    """Run local re-listening, scoring online only when explicitly requested."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(
        self,
        media_path: str,
        rows_payload: Sequence[Tuple[int, str, int, int, str]],
        transcribe_config,
        *,
        subtitle_rows: Optional[dict] = None,
        subtitle_config: Optional[SubtitleConfig] = None,
        custom_prompt: str = "",
        include_merged: bool = True,
        include_wide: bool = True,
        targets_override=None,
        auto_chinese_gloss: bool = False,
        target_language: str = "",
        qwen_only: bool = True,
    ):
        super().__init__()
        self.media_path = media_path
        self.rows_payload = list(rows_payload)
        self.transcribe_config = transcribe_config
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        self.include_merged = bool(include_merged)
        self.include_wide = bool(include_wide and not qwen_only)
        self.targets_override = targets_override
        self.auto_chinese_gloss = bool(auto_chinese_gloss)
        self.target_language = str(target_language or "")
        self.qwen_only = bool(qwen_only)
        self._stop_event = threading.Event()

    def stop(self):
        super().stop()
        self._stop_event.set()

    def _row_source_meta(self, source_rows: Sequence[int]):
        ctx = review_assistant.relisten_context_for_rows(self.subtitle_rows, source_rows)
        return ctx["original_asr_text"], ctx["source_confirmed"], ctx["source_unverified"]

    def _context_for_rows(self, source_rows: Sequence[int], window: int = 2):
        ctx = review_assistant.relisten_context_for_rows(self.subtitle_rows, source_rows, window=window)
        return ctx["before"], ctx["after"], ctx["current_translation"]

    @cancellable_run
    def run(self):
        from app.core.bk_asr.row_retranscriber import (
            apply_multipass_context_ranking,
            extract_glossary_source_terms,
            multipass_retranscribe_rows,
        )

        try:
            logger.info(
                "开始%s rows=%d merged=%s wide=%s gloss=%s qwen_only=%s",
                "千问快听" if self.qwen_only else "多路重听",
                len(self.rows_payload),
                self.include_merged,
                self.include_wide,
                self.auto_chinese_gloss,
                self.qwen_only,
            )
            protected_terms = extract_glossary_source_terms(self.custom_prompt)
            mp_kwargs = {
                "progress": lambda pct, msg: self.progress.emit(
                    min(85, int(pct * 0.85)) if self.auto_chinese_gloss else pct, msg
                ),
                "include_merged": self.include_merged,
                "include_wide": self.include_wide,
                "qwen_only": self.qwen_only,
            }
            if self.targets_override is not None:
                mp_kwargs["targets_override"] = self.targets_override
            mp_results = multipass_retranscribe_rows(
                self.media_path,
                self.rows_payload,
                self.transcribe_config,
                **mp_kwargs,
            )
            check_cancelled()
            if self.auto_chinese_gloss and mp_results and self.subtitle_config is not None:
                mp_results = score_relisten_results(
                    mp_results,
                    self.subtitle_rows,
                    subtitle_config=self.subtitle_config,
                    custom_prompt=self.custom_prompt,
                    target_language=self.target_language,
                    stop_event=self._stop_event,
                    progress=self.progress.emit,
                    skip_agreed=self.qwen_only,
                )
            check_cancelled()
            ranked_results = [
                apply_multipass_context_ranking(item, protected_terms=protected_terms)
                for item in mp_results
            ]
            logger.info(
                "完成%s items=%d decoded=%d needs_audition=%d",
                "千问快听" if self.qwen_only else "多路重听",
                len(ranked_results),
                sum(1 for item in ranked_results if item.decode_succeeded),
                sum(1 for item in ranked_results if item.needs_audition),
            )
            label = "千问快听完成" if self.qwen_only else "多路重听完成"
            self.progress.emit(100, f"{label}（共 {len(ranked_results)} 项）")
            self.finished.emit(ranked_results)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class AutoSplitCueThread(CancellableThread):
    """Background worker that detects pauses inside one overlong cue and splits it via local ASR."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(int, list)  # (row_index, list[(start_ms, end_ms, text)])
    error = pyqtSignal(str)

    def __init__(
        self,
        media_path: str,
        row_index: int,
        start_ms: int,
        end_ms: int,
        transcribe_config,
    ):
        super().__init__()
        self.media_path = media_path
        self.row_index = int(row_index)
        self.start_ms = int(start_ms)
        self.end_ms = int(end_ms)
        self.transcribe_config = transcribe_config

    @cancellable_run
    def run(self):
        from app.core.bk_asr.cue_splitter import split_overlong_cue_audio

        try:
            cues = split_overlong_cue_audio(
                self.media_path,
                self.start_ms,
                self.end_ms,
                self.transcribe_config,
                progress=self.progress.emit,
            )
            check_cancelled()
            self.finished.emit(self.row_index, cues)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class ShadowVerifierThread(CancellableThread):
    """Background thread computing/loading read-only Shadow ASRVerifier diagnostics off the UI thread."""

    ready = pyqtSignal(object)  # ShadowLoadResult
    error = pyqtSignal(str)

    def __init__(
        self,
        subtitle_path: str,
        media_path: Optional[str],
        gap_records: Optional[Sequence[dict]] = None,
    ):
        super().__init__()
        self.subtitle_path = str(subtitle_path or "")
        self.media_path = media_path
        self.gap_records = [dict(record) for record in gap_records or ()]

    @cancellable_run
    def run(self):
        from app.application.project_service import ProjectService

        try:
            check_cancelled()
            result = ProjectService.compute_shadow_verifier(
                self.subtitle_path,
                self.media_path,
                self.gap_records,
            )
            check_cancelled()
            self.ready.emit(result)
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))


class ShadowVerifierJobs(QObject):
    """One cancellable diagnostic request shared by both review pages."""

    completed = pyqtSignal(object, str)

    @classmethod
    def for_workspace(cls, workspace):
        return workspace.findChild(cls) or cls(workspace)

    def __init__(self, workspace):
        super().__init__(workspace)
        self.workspace = workspace
        self.worker = None
        self._requested = self._loaded = None
        workspace.project_loaded.connect(self.stop)
        workspace.media_link_changed.connect(self.request)

    @pyqtSlot()
    def stop(self):
        worker, self.worker = self.worker, None
        self._requested = self._loaded = None
        if worker is not None:
            worker.stop()

    def request(self, *, force=False):
        ws = self.workspace
        if not ws.subtitle_path:
            return
        try:
            key = ws.project_service.shadow_input_key()
            if self.worker is not None and self._requested == key:
                return
            pending = getattr(ws.shadow_report, "telemetry", {}).get("secondary_pending")
            if not force and key == self._loaded and not pending:
                return
            if self._loaded and self._loaded != key and ws.shadow_report is not None:
                ws.set_shadow_report(None)
            self.stop()
            self._requested = key
            self.worker = ShadowVerifierThread(key[1], key[2], ws.gap_records)
            self.worker.ready.connect(self._ready)
            self.worker.error.connect(self._error)
            self.worker.start()
        except Exception as exc:
            self._failed(str(exc))

    @pyqtSlot(object)
    def _ready(self, result):
        if self.worker is None or self.sender() is not self.worker:
            return
        ws = self.workspace
        worker, self.worker = self.worker, None
        if (ws.project_generation, ws.subtitle_path) != self._requested[:2]:
            return
        try:
            # Translation can bind segment IDs while a cold acoustic scan runs.
            # Refresh against the new projection before publishing any row actions.
            if self._requested != ws.project_service.shadow_input_key() or worker.gap_records != ws.gap_records:
                self.request(force=True)
                return
            self._loaded = self._requested
            if result.has_reliable_evidence and result.report is not None:
                ws.set_shadow_report(result.report)
            elif ws.shadow_report is not None:
                ws.set_shadow_report(None)
            self.completed.emit(result, "")
        except Exception as exc:
            self._failed(str(exc))

    @pyqtSlot(str)
    def _error(self, message):
        if self.worker is not None and self.sender() is self.worker:
            self._failed(message)

    def _failed(self, message):
        self.stop()
        logger.warning("后台异常诊断未完成：%s", message)
        self.completed.emit(None, message)
