"""Shared project workspace state connecting Subtitle Translation and Subtitle Review pages."""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Set, Tuple
from uuid import uuid4

from PyQt5.QtCore import QObject, pyqtSignal


class SubtitleWorkspace(QObject):
    """Single source of truth for the active subtitle project shared across Home workflow stages.

    Both `3 字幕翻译` (`SubtitleInterface`) and `4 字幕核查` (`SubtitleReviewInterface`)
    bind to the same `SubtitleWorkspace` (and its shared `SubtitleTableModel`) when hosted inside
    `HomeInterface`, eliminating stale in-memory copies and accidental `StateConflictError`s.
    """

    project_loaded = pyqtSignal(str)
    dirty_changed = pyqtSignal(bool)
    processing_changed = pyqtSignal(bool)
    shadow_report_changed = pyqtSignal()
    gap_scan_changed = pyqtSignal()
    review_state_changed = pyqtSignal()

    def __init__(self, model=None, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.model = model
        self.subtitle_path: Optional[str] = None
        self.task: Any = None
        self.audition_media_path: Optional[str] = None
        self.state_snapshot: Optional[Tuple[Any, int]] = None
        self._gap_records: List[dict] = []
        self.gap_scan_rows: List[Any] = []
        self.gap_review_revision = 0
        self.shadow_report: Any = None
        self.dismissed_review_ids: Set[str] = set()
        self.pending_synthesis: Optional[Tuple[str, str]] = None
        self.custom_prompt_text: str = ""
        self.last_agent_pack_dir: Optional[str] = None
        self.agent_session_id = uuid4().hex
        self.agent_advisories: dict[str, dict] = {}
        self.agent_undo_snapshot: Optional[dict] = None
        self.project_generation = 0
        self._dirty: bool = False
        self._processing_owner: Optional[QObject] = None

    @property
    def dirty(self) -> bool:
        return self._dirty

    @dirty.setter
    def dirty(self, value: bool) -> None:
        flag = bool(value)
        if self._dirty != flag:
            self._dirty = flag
            self.dirty_changed.emit(flag)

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

    def reset_review_ephemera(self, *, gap_records: Iterable[dict] = (), dismissed_ids: Iterable[str] = ()) -> None:
        """Clear per-session review scans/dismissals when switching to a different subtitle file."""
        self.project_generation += 1
        self.shadow_report = None
        self.dismissed_review_ids = set(dismissed_ids)
        self.last_agent_pack_dir = None
        self.agent_session_id = uuid4().hex
        self.agent_advisories.clear()
        self.agent_undo_snapshot = None
        self.set_gap_review_state(gap_records)
        self.shadow_report_changed.emit()

    def set_shadow_report(self, report: Any) -> None:
        self.shadow_report = report
        self.shadow_report_changed.emit()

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
        self.gap_scan_changed.emit()

    def set_gap_scan_rows(self, rows: List[Any]) -> None:
        self.set_gap_review_state(self._gap_records, scan_rows=rows)

    @property
    def persistent_review_dismissals(self) -> Set[str]:
        return {key for key in self.dismissed_review_ids if key.startswith(("heur-", "verifier:")) and "@" in key}

    def dismiss_review_item(self, item_id: str) -> None:
        if item_id and item_id not in self.dismissed_review_ids:
            self.dismissed_review_ids.add(item_id)
            self.review_state_changed.emit()

    def undismiss_review_item(self, item_id: str) -> None:
        if item_id in self.dismissed_review_ids:
            self.dismissed_review_ids.discard(item_id)
            self.review_state_changed.emit()
