"""Qt background threads for subtitle review assistance and agent adjudication.

Extracted from `app/core/subtitle_processor/` so core modules stay decoupled from
`PyQt5` and `app.thread`.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from app.core.entities import SubtitleConfig
from app.core.subtitle_processor import agent_reviewer, review_assistant
from app.core.subtitle_processor.agent_review.packer import (
    finalize_managed_cli_pack,
    managed_cli_pack_root,
    prepare_cli_audio,
)
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("review_threads")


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


class MultiPassRetranscribeThread(CancellableThread):
    """Run local multi-pass re-transcription + automatic read-only Chinese gloss in one background task."""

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
        auto_chinese_gloss: bool = True,
        target_language: str = "",
    ):
        super().__init__()
        self.media_path = media_path
        self.rows_payload = list(rows_payload)
        self.transcribe_config = transcribe_config
        self.subtitle_rows = dict(subtitle_rows or {})
        self.subtitle_config = subtitle_config
        self.custom_prompt = str(custom_prompt or "")
        self.include_merged = bool(include_merged)
        self.include_wide = bool(include_wide)
        self.targets_override = targets_override
        self.auto_chinese_gloss = bool(auto_chinese_gloss)
        self.target_language = str(target_language or "")
        self._stop_event = threading.Event()

    def stop(self):
        super().stop()
        self._stop_event.set()

    def _context_for_rows(self, source_rows: Sequence[int], window: int = 2):
        if not self.subtitle_rows or not source_rows:
            return [], [], ""
        keys = list(self.subtitle_rows.keys())
        first_idx, last_idx = min(source_rows), max(source_rows)
        before = [
            (
                self.subtitle_rows[keys[i]].get("original_subtitle") or "",
                self.subtitle_rows[keys[i]].get("translated_subtitle") or "",
            )
            for i in range(max(0, first_idx - window), first_idx)
            if 0 <= i < len(keys)
        ]
        after = [
            (
                self.subtitle_rows[keys[i]].get("original_subtitle") or "",
                self.subtitle_rows[keys[i]].get("translated_subtitle") or "",
            )
            for i in range(last_idx + 1, min(len(keys), last_idx + 1 + window))
            if 0 <= i < len(keys)
        ]
        cur_tr = " ".join(
            (self.subtitle_rows[keys[i]].get("translated_subtitle") or "").strip()
            for i in sorted(source_rows)
            if 0 <= i < len(keys)
        ).strip()
        return before, after, cur_tr

    @cancellable_run
    def run(self):
        from app.core.bk_asr.row_retranscriber import (
            apply_multipass_context_ranking,
            extract_glossary_source_terms,
            multipass_retranscribe_rows,
        )

        try:
            protected_terms = extract_glossary_source_terms(self.custom_prompt)
            mp_results = multipass_retranscribe_rows(
                self.media_path,
                self.rows_payload,
                self.transcribe_config,
                progress=lambda pct, msg: self.progress.emit(min(85, int(pct * 0.85)), msg),
                include_merged=self.include_merged,
                include_wide=self.include_wide,
                **({"targets_override": self.targets_override} if self.targets_override is not None else {}),
            )
            check_cancelled()
            if self.auto_chinese_gloss and mp_results and self.subtitle_config is not None:
                reqs = []
                for idx, item in enumerate(mp_results):
                    cand_texts = item.texts_for_context()
                    if not cand_texts:
                        continue
                    before, after, cur_tr = self._context_for_rows(
                        item.source_rows or ([item.row_index] if item.row_index >= 0 else [])
                    )
                    reqs.append(
                        {
                            "id": str(idx),
                            "before": before,
                            "after": after,
                            "current_text": item.current_text,
                            "current_translation": cur_tr,
                            "candidates": cand_texts,
                        }
                    )
                if reqs:
                    self.progress.emit(88, f"正在为 {len(reqs)} 项重听候选生成中文语境参考…")
                    gloss_by_id = review_assistant.gloss_candidates_batch_in_chinese(
                        reqs,
                        subtitle_config=self.subtitle_config,
                        custom_prompt=self.custom_prompt,
                        target_language=self.target_language,
                        stop_event=self._stop_event,
                        progress=lambda done, total: self.progress.emit(
                            88 + int(10 * done / max(1, total)),
                            f"正在生成中文语境参考 ({done}/{total})…",
                        ),
                    )
                    for idx, item in enumerate(mp_results):
                        gmap = gloss_by_id.get(str(idx)) or {}
                        for cand in item.candidates:
                            entry = gmap.get(cand.text)
                            if entry:
                                cand.chinese_gloss = entry.get("chinese", "")
                                fit = entry.get("fit", "")
                                note = entry.get("note", "")
                                cand.fit = fit
                                fit_zh = {
                                    "good": "契合剧情",
                                    "possible": "可能",
                                    "unlikely": "不太通顺/疑幻觉",
                                }.get(fit, "")
                                cand.fit_note = " · ".join(p for p in (fit_zh, note) if p)
            check_cancelled()
            self.progress.emit(100, f"多路重听完成（共 {len(mp_results)} 项）")
            self.finished.emit([
                apply_multipass_context_ranking(item, protected_terms=protected_terms)
                for item in mp_results
            ])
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
            if not force and key == self._loaded:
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
