# -*- coding: utf-8 -*-
"""Dedicated audio audition controller separating playback lifecycle from subtitle views.

Responsibilities:
- Own `AudioSegmentPlayer`, resolve audition media via `ProjectService`, play/stop segments/rows,
  manage active audition row tracking and toggle semantics.

Non-responsibilities:
- Never mutates subtitle text, timing, review state, or workspace revisions.
"""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import QObject, pyqtSignal

from app.common.signal_bus import signalBus
from app.components.audio_segment_player import AudioSegmentPlayer
from app.core.bk_asr.audio_clips import resolve_project_audio
from app.core.subtitle_workspace import SubtitleWorkspace


class AuditionController(QObject):
    """Reusable audio playback controller bound to a `SubtitleWorkspace`."""

    state_changed = pyqtSignal(str)
    playback_error = pyqtSignal(str)
    missing_audio = pyqtSignal()
    use_original_audio_changed = pyqtSignal(bool)

    def __init__(
        self,
        workspace: SubtitleWorkspace,
        parent: Optional[QObject] = None,
        *,
        prefix: str = "caption-audition-",
    ):
        super().__init__(parent)
        self.workspace = workspace
        self.player = AudioSegmentPlayer(self, prefix=prefix)
        self.active_row: int = -1
        self.active_segment_id: str = ""
        self._use_original_audio = False
        self.player.state_changed.connect(self._on_player_state_changed)
        self.player.playback_error.connect(self.playback_error.emit)

    @property
    def state(self) -> str:
        return self.player.state

    @property
    def is_playing(self) -> bool:
        return self.player.state != "idle"

    @property
    def use_original_audio(self) -> bool:
        return self._use_original_audio

    def resolve_media(self) -> Optional[str]:
        return self.workspace.project_service.resolve_media_path()

    def has_dialogue_track(self) -> bool:
        media = self.workspace.project_service.resolve_media_path(persist_to_workspace=False)
        source = resolve_project_audio(self.workspace.subtitle_path, media)
        return bool(source and source.audio_track == "bs_roformer")

    def set_use_original_audio(self, use_original: bool) -> None:
        use_original = bool(use_original)
        if self._use_original_audio != use_original:
            self.stop()
            self._use_original_audio = use_original
            self.use_original_audio_changed.emit(use_original)

    def resolve_audio(self) -> Optional[str]:
        media = self.resolve_media()
        source = resolve_project_audio(self.workspace.subtitle_path, media, prefer_dialogue=not self._use_original_audio)
        return source.path if source else media

    def prepare_first_row(self) -> None:
        model = self.workspace.model
        first = (model._data.get("1") or {}) if model is not None else {}
        self.player.prepare(self.resolve_audio(), int(first.get("start_time", 0) or 0))

    def play_span(
        self,
        start_ms: int,
        end_ms: int,
        *,
        row: int = -1,
        segment_id: str = "",
        pad_ms: int = 250,
        boost_audio: bool = False,
        prompt_if_missing: bool = True,
        prepare_after: bool = False,
    ) -> bool:
        signalBus.play_video_segment(int(start_ms), int(end_ms))
        media = self.resolve_audio()
        if not media:
            if prompt_if_missing:
                self.stop()
                self.missing_audio.emit()
            return False
        self.active_row = int(row)
        self.active_segment_id = str(segment_id or "")
        play_kwargs = {"pad_ms": int(pad_ms)}
        if boost_audio:
            play_kwargs["boost_audio"] = True
        started = bool(
            self.player.play_segment(
                media,
                int(start_ms),
                int(end_ms),
                **play_kwargs,
            )
        )
        if started and prepare_after:
            self.player.prepare(media, int(start_ms))
        return started

    def play_row(
        self,
        row: int,
        *,
        pad_ms: int = 250,
        boost_audio: bool = False,
        toggle: bool = True,
        prompt_if_missing: bool = True,
        prepare_after: bool = False,
    ) -> bool:
        model = self.workspace.model
        if model is None:
            return False
        if row < 0 and model.rowCount() > 0:
            row = 0
        seg = model._data.get(str(row + 1)) if row >= 0 else None
        if not seg:
            return False
        if toggle and self.is_playing and self.active_row == row:
            self.stop()
            return False
        return self.play_span(
            int(seg["start_time"]),
            int(seg["end_time"]),
            row=row,
            segment_id=str(seg.get("segment_id") or ""),
            pad_ms=pad_ms,
            boost_audio=boost_audio,
            prompt_if_missing=prompt_if_missing,
            prepare_after=prepare_after,
        )

    def stop(self) -> None:
        self.player.stop()

    def _on_player_state_changed(self, state: str) -> None:
        if state == "idle":
            self.active_row = -1
            self.active_segment_id = ""
        self.state_changed.emit(state)
