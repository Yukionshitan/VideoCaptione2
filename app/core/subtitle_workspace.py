"""Shared project workspace state connecting Subtitle Translation and Subtitle Review pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from uuid import uuid4

from PyQt5.QtCore import QObject, pyqtSignal

from app.core.bk_asr.asr_data import compute_row_content_hash
from app.core.entities import SubtitleConfig
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.translation_context import with_auto_glossary


@dataclass(frozen=True)
class SegmentRevision:
    """In-memory revision snapshot for a single subtitle segment."""

    segment_id: str
    source_revision: int = 0
    translation_revision: int = 0
    row_version: int = 0
    row_content_hash: str = ""


@dataclass(frozen=True)
class AsyncWriteGuard:
    """Immutable precondition captured before launching an async subtitle mutation."""

    project_generation: int
    segment_id: str
    expected_source_revision: int
    expected_translation_revision: int
    expected_row_content_hash: str
    expected_start_time: Optional[int] = None
    expected_end_time: Optional[int] = None
    snapshot_row_key: str = ""


@dataclass(frozen=True)
class StaleWriteRejection:
    """Diagnostic record emitted when a stale async task result is safely rejected."""

    operation: str
    segment_id: str
    reason: str
    candidate_text: str = ""
    expected_source_revision: int = 0
    actual_source_revision: int = 0


def row_dict_content_hash(segment: Dict[str, Any]) -> str:
    """Compute canonical content hash for an in-memory table row dict."""
    return compute_row_content_hash(
        text=str(segment.get("original_subtitle") or ""),
        corrected_text=str(segment.get("corrected_text") or ""),
        translated_text=str(segment.get("translated_subtitle") or ""),
        review_status=str(segment.get("review_status") or ""),
        translation_language=str(segment.get("translation_language") or ""),
    )


class SubtitleWorkspace(QObject):
    """Single source of truth for the active subtitle project shared across Home workflow stages.

    All subtitle stages bind to the same `SubtitleWorkspace` (and its shared `SubtitleTableModel`)
    when hosted inside `HomeInterface`, maintaining:
    - Live `segment_id -> row_key` indexing across inserts, deletes, and merges;
    - In-memory `source_revision`, `translation_revision`, and `evidence_revision` counters
      synchronized with `row_version` and `row_content_hash`;
    - Safe async writeback validation (`AsyncWriteGuard`) so stale retranslate/retranscribe/agent
      workers never overwrite newer user edits or shifted rows;
    - Isolated ephemeral ASR diagnostic storage (never persisted into Translation Core v2.2 cache).
    """

    project_switch_requested = pyqtSignal(object)
    batch_layout_changed = pyqtSignal()
    project_about_to_change = pyqtSignal()
    project_loaded = pyqtSignal(str)
    dirty_changed = pyqtSignal(bool)
    review_draft_recovered = pyqtSignal(str)
    review_draft_stale = pyqtSignal(str)
    processing_changed = pyqtSignal(bool)
    shadow_report_changed = pyqtSignal()
    media_link_changed = pyqtSignal()
    gap_scan_changed = pyqtSignal()
    review_state_changed = pyqtSignal()
    relisten_cache_changed = pyqtSignal()
    revisions_changed = pyqtSignal()
    source_revisions_changed = pyqtSignal()
    stale_write_rejected = pyqtSignal(object)  # StaleWriteRejection
    structural_edit_occurred = pyqtSignal()
    processing_rows_remapped = pyqtSignal(dict)
    processing_rows_restored = pyqtSignal(object)
    project_context_loaded = pyqtSignal(object)
    project_context_updated = pyqtSignal(object)

    def __init__(self, model=None, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._model = None
        self.subtitle_path: Optional[str] = None
        self.source_subtitle_layout: str = "仅原文"
        self.editing_source_subtitle = False
        self.task: Any = None
        self.audition_media_path: Optional[str] = None
        self.state_snapshot: Optional[Tuple[Any, int]] = None
        self._gap_records: List[dict] = []
        self.gap_scan_rows: List[Any] = []
        self.gap_review_revision = 0
        self.shadow_report: Any = None
        self.dismissed_review_ids: Set[str] = set()
        self.pending_synthesis: Optional[Tuple[str, str]] = None
        self.work_output_path: Optional[str] = None
        self.output_status = ""
        self.publish_output_path: Optional[str] = None
        self.batch_review_layout: Optional[str] = None
        self.batch_review_file_path: Optional[str] = None
        self.batch_review_config: Optional[SubtitleConfig] = None
        self.base_prompt_text: str = ""
        self.auto_glossary_prompt: str = ""
        self.target_language: str = ""
        self.active_project_context: Any = None
        self.last_agent_pack_dir: Optional[str] = None
        self.pending_audio_review: dict[str, dict] = {}
        self.review_receipts: dict[str, dict] = {}
        self.review_audit: dict[str, str] = {}
        self.agent_session_id = uuid4().hex
        self.agent_advisories: dict[str, dict] = {}
        self.semantic_report = None
        self.agent_undo_snapshot: Optional[dict] = None
        self.project_generation = 0
        self.replacing_project_rows = False
        self.evidence_revision = 0
        self._segment_index: Dict[str, str] = {}
        self._source_revisions: Dict[str, int] = {}
        self._translation_revisions: Dict[str, int] = {}
        self.stale_write_rejections: List[StaleWriteRejection] = []
        # Strictly ephemeral diagnostic data (e.g., temporary Chinese reference in ASR Review).
        # Never persisted to TranslationCache or SegmentTranslationCache.
        self.ephemeral_asr_diagnostics: Dict[str, dict] = {}
        self._dirty: bool = False
        self._review_metadata_dirty = False
        self._processing_owner: Optional[QObject] = None
        self._processing_snapshot_provider: Optional[Callable[[], dict]] = None
        self._edit_service: Any = None
        self._project_service: Any = None
        self._review_service: Any = None
        if model is not None:
            self.bind_model(model)

    @property
    def custom_prompt_text(self) -> str:
        return with_auto_glossary(self.base_prompt_text, self.auto_glossary_prompt)

    @custom_prompt_text.setter
    def custom_prompt_text(self, value: str):
        self.base_prompt_text = value or ""

    @property
    def edit_service(self):
        if self._edit_service is None:
            from app.application.subtitle_edit_service import SubtitleEditService

            self._edit_service = SubtitleEditService(self)
        return self._edit_service

    @property
    def project_service(self):
        if self._project_service is None:
            from app.application.project_service import ProjectService

            self._project_service = ProjectService(self)
        return self._project_service

    @property
    def review_service(self):
        if self._review_service is None:
            from app.application.review_service import ReviewService

            self._review_service = ReviewService(self, self.edit_service)
        return self._review_service

    def register_processing_snapshot_provider(self, provider: Optional[Callable[[], dict]]) -> None:
        self._processing_snapshot_provider = provider

    def snapshot_processing_rows(self) -> Optional[dict]:
        if self._processing_snapshot_provider is None:
            return None
        return self._processing_snapshot_provider()

    def effective_target_language(self) -> str:
        """Return the project's bound target language, falling back to segment state or global config."""
        if self.target_language:
            return self.target_language
        sub_cfg = getattr(self.task, "subtitle_config", None)
        if sub_cfg is not None and getattr(sub_cfg, "need_translate", False) and getattr(sub_cfg, "target_language", None):
            lang = sub_cfg.target_language
            text = str(getattr(lang, "value", lang) or "").strip()
            if text:
                return text
        if self._model is not None and getattr(self._model, "_data", None):
            counts: Dict[str, int] = {}
            for row in self._model._data.values():
                if not isinstance(row, dict):
                    continue
                lang = str(row.get("translation_language") or "").strip()
                if lang and (row.get("translated_subtitle") or "").strip():
                    counts[lang] = counts.get(lang, 0) + 1
            if counts:
                return max(counts.items(), key=lambda item: item[1])[0]
        from app.common.config import cfg

        lang = cfg.target_language.value
        return str(getattr(lang, "value", lang) or "")

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, value) -> None:
        self.bind_model(value)

    def bind_model(self, model) -> None:
        """Bind a `SubtitleTableModel` to this workspace and keep its segment index synchronized."""
        if self._model is model:
            return
        if self._model is not None:
            for sig_name in ("modelReset", "layoutChanged"):
                sig = getattr(self._model, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect(self.sync_segment_index)
                    except (TypeError, RuntimeError):
                        pass
            if getattr(self._model, "_workspace", None) is self:
                self._model._workspace = None
        self._model = model
        if model is not None:
            model._workspace = self
            for sig_name in ("modelReset", "layoutChanged"):
                sig = getattr(model, sig_name, None)
                if sig is not None:
                    sig.connect(self.sync_segment_index)
            self.sync_segment_index()
        else:
            self._segment_index.clear()

    @property
    def dirty(self) -> bool:
        return self._dirty

    @dirty.setter
    def dirty(self, value: bool) -> None:
        flag = bool(value)
        if self._dirty != flag:
            self._dirty = flag
            self.dirty_changed.emit(self.has_unsaved_changes)

    @property
    def review_metadata_dirty(self) -> bool:
        return self._review_metadata_dirty

    @review_metadata_dirty.setter
    def review_metadata_dirty(self, value: bool) -> None:
        if self._review_metadata_dirty != bool(value):
            self._review_metadata_dirty = bool(value)
            self.dirty_changed.emit(self.has_unsaved_changes)

    @property
    def has_unsaved_changes(self) -> bool:
        return self._dirty or self._review_metadata_dirty

    @property
    def is_processing(self) -> bool:
        return self._processing_owner is not None

    def is_processing_for(self, owner: QObject) -> bool:
        return self._processing_owner is owner

    def set_processing(self, owner: QObject, processing: bool) -> None:
        if processing and self._processing_owner is None:
            self._processing_owner = owner
            self.processing_changed.emit(True)
        elif not processing and self._processing_owner is owner:
            self._processing_owner = None
            self.processing_changed.emit(False)

    # ------------------------------------------------------------------ Identity & Revisions

    def ensure_row_segment_id(self, segment: Dict[str, Any]) -> str:
        """Guarantee that an in-memory subtitle row dict carries a stable `segment_id`."""
        sid = str(segment.get("segment_id") or "").strip()
        if not sid:
            sid = new_segment_id()
            segment["segment_id"] = sid
        return sid

    def sync_segment_index(self) -> Dict[str, str]:
        """Rebuild the live `segment_id -> row_key` map while preserving existing revision counters."""
        data = getattr(self._model, "_data", None)
        if not isinstance(data, dict):
            self._segment_index = {}
            return {}
        index: Dict[str, str] = {}
        seen_ids: Set[str] = set()
        for row_key, seg in data.items():
            if not isinstance(seg, dict):
                continue
            sid = self.ensure_row_segment_id(seg)
            if sid in seen_ids:
                sid = new_segment_id()
                seg["segment_id"] = sid
            seen_ids.add(sid)
            index[sid] = str(row_key)
            if sid not in self._source_revisions:
                self._source_revisions[sid] = 0
            if sid not in self._translation_revisions:
                self._translation_revisions[sid] = 0
        self._segment_index = index
        return dict(index)

    def row_key_for_segment(self, segment_id: str) -> Optional[str]:
        """Resolve a live 1-based table `row_key` from its stable `segment_id`."""
        sid = str(segment_id or "").strip()
        if not sid:
            return None
        data = getattr(self._model, "_data", None)
        if not isinstance(data, dict):
            return None
        cached = self._segment_index.get(sid)
        if cached and isinstance(data.get(cached), dict) and data[cached].get("segment_id") == sid:
            return cached
        self.sync_segment_index()
        return self._segment_index.get(sid)

    def row_index_for_segment(self, segment_id: str) -> int:
        """Resolve a live 0-based table row index from its stable `segment_id` (-1 if missing)."""
        key = self.row_key_for_segment(segment_id)
        if key and key.isdigit():
            return int(key) - 1
        return -1

    def segment_id_for_key(self, row_key: str) -> str:
        """Return (and lazily initialize) the stable `segment_id` for a 1-based `row_key`."""
        data = getattr(self._model, "_data", None)
        if not isinstance(data, dict):
            return ""
        seg = data.get(str(row_key))
        if not isinstance(seg, dict):
            return ""
        sid = self.ensure_row_segment_id(seg)
        self._segment_index[sid] = str(row_key)
        self._source_revisions.setdefault(sid, 0)
        self._translation_revisions.setdefault(sid, 0)
        return sid

    def segment_id_for_row(self, row_index: int) -> str:
        """Return the stable `segment_id` for a 0-based table row index."""
        if row_index < 0:
            return ""
        return self.segment_id_for_key(str(row_index + 1))

    def get_source_revision(self, segment_id: str) -> int:
        return int(self._source_revisions.get(str(segment_id or ""), 0))

    def get_translation_revision(self, segment_id: str) -> int:
        return int(self._translation_revisions.get(str(segment_id or ""), 0))

    def get_segment_revision(self, segment_id: str) -> Optional[SegmentRevision]:
        key = self.row_key_for_segment(segment_id)
        if not key:
            return None
        seg = self._model._data.get(key)
        if not isinstance(seg, dict):
            return None
        sid = str(segment_id)
        return SegmentRevision(
            segment_id=sid,
            source_revision=self.get_source_revision(sid),
            translation_revision=self.get_translation_revision(sid),
            row_version=int(seg.get("row_version") or 0),
            row_content_hash=row_dict_content_hash(seg),
        )

    def bump_source_revision(
        self,
        segment_id: str,
        *,
        row: Optional[Dict[str, Any]] = None,
        emit_signal: bool = True,
    ) -> int:
        """Increment in-memory `source_revision` after original text/timing edits."""
        sid = str(segment_id or "").strip()
        if not sid:
            return 0
        rev = self._source_revisions.get(sid, 0) + 1
        self._source_revisions[sid] = rev
        if emit_signal:
            self.source_revisions_changed.emit()
            self.revisions_changed.emit()
        return rev

    def bump_translation_revision(
        self,
        segment_id: str,
        *,
        row: Optional[Dict[str, Any]] = None,
        emit_signal: bool = True,
    ) -> int:
        """Increment in-memory `translation_revision` after translation edits."""
        sid = str(segment_id or "").strip()
        if not sid:
            return 0
        rev = self._translation_revisions.get(sid, 0) + 1
        self._translation_revisions[sid] = rev
        if emit_signal:
            self.revisions_changed.emit()
        return rev

    def bump_evidence_revision(self) -> int:
        """Increment workspace-wide `evidence_revision` whenever ASR/gap/shadow evidence changes."""
        self.evidence_revision += 1
        self.source_revisions_changed.emit()
        self.revisions_changed.emit()
        return self.evidence_revision

    def capture_write_guard(self, row_key_or_index: Any) -> Optional[AsyncWriteGuard]:
        """Capture an immutable `AsyncWriteGuard` for a 1-based `row_key` (str) or 0-based `row` (int)."""
        data = getattr(self._model, "_data", None)
        if not isinstance(data, dict):
            return None
        row_key = str(row_key_or_index + 1) if isinstance(row_key_or_index, int) else str(row_key_or_index)
        seg = data.get(row_key)
        if not isinstance(seg, dict):
            return None
        sid = self.segment_id_for_key(row_key)
        start_ms = seg.get("start_time")
        end_ms = seg.get("end_time")
        return AsyncWriteGuard(
            project_generation=self.project_generation,
            segment_id=sid,
            expected_source_revision=self.get_source_revision(sid),
            expected_translation_revision=self.get_translation_revision(sid),
            expected_row_content_hash=row_dict_content_hash(seg),
            expected_start_time=int(start_ms) if start_ms is not None else None,
            expected_end_time=int(end_ms) if end_ms is not None else None,
            snapshot_row_key=row_key,
        )

    def capture_write_guards(self, rows: Sequence[int]) -> Dict[str, AsyncWriteGuard]:
        """Capture `AsyncWriteGuard`s keyed by snapshot 1-based `row_key` for selected 0-based rows."""
        self.sync_segment_index()
        guards: Dict[str, AsyncWriteGuard] = {}
        for row in sorted(set(rows)):
            guard = self.capture_write_guard(int(row))
            if guard is not None:
                guards[guard.snapshot_row_key] = guard
        return guards

    def validate_write_guard(
        self,
        guard: AsyncWriteGuard,
        *,
        operation: str,
        check_translation_revision: bool = True,
        allow_frozen: bool = False,
        candidate_text: str = "",
    ) -> Tuple[Optional[str], Optional[StaleWriteRejection]]:
        """Validate an async writeback precondition and resolve the live `row_key` by `segment_id`.

        Returns `(live_row_key, None)` when safe to write, or `(None, StaleWriteRejection)` when
        the target segment switched projects, disappeared/merged, became frozen, or advanced in
        revision/timing/content since launch.
        """
        def _reject(reason: str) -> Tuple[None, StaleWriteRejection]:
            rejection = StaleWriteRejection(
                operation=operation,
                segment_id=guard.segment_id,
                reason=reason,
                candidate_text=candidate_text,
                expected_source_revision=guard.expected_source_revision,
                actual_source_revision=self.get_source_revision(guard.segment_id),
            )
            self.stale_write_rejections.append(rejection)
            self.stale_write_rejected.emit(rejection)
            return None, rejection

        if self.project_generation != guard.project_generation:
            return _reject("project_generation_mismatch")
        live_key = self.row_key_for_segment(guard.segment_id)
        if not live_key:
            return _reject("segment_missing")
        data = getattr(self._model, "_data", None)
        seg = data.get(live_key) if isinstance(data, dict) else None
        if not isinstance(seg, dict):
            return _reject("segment_missing")
        if not allow_frozen and seg.get("review_status") == "frozen":
            return _reject("row_frozen")
        if self.get_source_revision(guard.segment_id) != guard.expected_source_revision:
            return _reject("source_revision_changed")
        if check_translation_revision and self.get_translation_revision(guard.segment_id) != guard.expected_translation_revision:
            return _reject("translation_revision_changed")
        if guard.expected_start_time is not None and int(seg.get("start_time", -1)) != guard.expected_start_time:
            return _reject("timing_changed")
        if guard.expected_end_time is not None and int(seg.get("end_time", -1)) != guard.expected_end_time:
            return _reject("timing_changed")
        if guard.expected_row_content_hash and row_dict_content_hash(seg) != guard.expected_row_content_hash:
            return _reject("row_content_changed")
        return live_key, None

    # ------------------------------------------------------------------ Ephemeral & Evidence State

    def reset_review_ephemera(
        self, *, gap_records: Iterable[dict] = (), dismissed_ids: Iterable[str] = ()
    ) -> None:
        """Clear per-session review scans/dismissals/revisions when switching subtitle files."""
        self.project_generation += 1
        self.shadow_report = None
        self.dismissed_review_ids = set(dismissed_ids)
        self.last_agent_pack_dir = None
        self.pending_audio_review.clear()
        self.review_receipts.clear()
        self.review_audit.clear()
        self.agent_session_id = uuid4().hex
        self.agent_advisories.clear()
        self.semantic_report = None
        self.agent_undo_snapshot = None
        self._segment_index.clear()
        self._source_revisions.clear()
        self._translation_revisions.clear()
        self.stale_write_rejections.clear()
        self.ephemeral_asr_diagnostics.clear()
        self.set_gap_review_state(gap_records)
        self.shadow_report_changed.emit()

    def set_shadow_report(self, report: Any) -> None:
        self.shadow_report = report
        self.evidence_revision += 1
        self.shadow_report_changed.emit()
        self.source_revisions_changed.emit()
        self.revisions_changed.emit()

    @property
    def gap_records(self) -> List[dict]:
        return self._gap_records

    @gap_records.setter
    def gap_records(self, records: Iterable[dict]) -> None:
        self.set_gap_review_state(records)

    def set_gap_review_state(self, records: Iterable[dict], *, scan_rows: Iterable[Any] = ()) -> None:
        self._gap_records = list(records)
        self.gap_scan_rows = list(scan_rows)
        self.gap_review_revision += 1
        self.evidence_revision += 1
        self.gap_scan_changed.emit()
        self.revisions_changed.emit()

    def set_gap_scan_rows(self, rows: List[Any]) -> None:
        self.set_gap_review_state(self._gap_records, scan_rows=rows)

    @property
    def persistent_review_dismissals(self) -> Set[str]:
        return {key for key in self.dismissed_review_ids
                if key.startswith(("heur-", "verifier:", "semantic:", "tr-note:")) and "@" in key}

    def dismiss_review_item(self, item_id: str) -> None:
        if item_id and item_id not in self.dismissed_review_ids:
            self.dismissed_review_ids.add(item_id)
            self.review_state_changed.emit()

    def dismiss_review_items(self, item_ids: Iterable[str], *, notify: bool = True) -> int:
        added = {item_id for item_id in item_ids if item_id} - self.dismissed_review_ids
        if not added:
            return 0
        self.dismissed_review_ids.update(added)
        if notify:
            self.review_state_changed.emit()
        return len(added)

    def undismiss_review_item(self, item_id: str) -> None:
        if item_id in self.dismissed_review_ids:
            self.dismissed_review_ids.discard(item_id)
            self.review_state_changed.emit()
