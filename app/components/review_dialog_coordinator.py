# -*- coding: utf-8 -*-
"""Coordinator for creating, executing, and wiring review-related dialogs.

Responsibilities:
- Construct and run `ShadowVerifierDialog`, `RowRetranscribeDialog`, `GapReviewDialog`,
  `AgentReviewConfigDialog`, and the media-link file picker.
- Hand accepted payloads back to `SubtitleEditService`, `ProjectService`, and `ReviewService`.

Non-responsibilities:
- Contains no verification heuristics, revision rules, or direct `model._data` mutations.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from PyQt5.QtCore import QObject, pyqtSlot
from PyQt5.QtWidgets import QFileDialog, QWidget
from qfluentwidgets import InfoBar, InfoBarPosition

from app.application.project_service import ProjectSwitchCancelled
from app.common.config import cfg
from app.components.audition_controller import AuditionController
from app.core.bk_asr.audio_clips import resolve_project_audio
from app.core.bk_asr.asr_data import ASRData, trim_subtitle_ending
from app.core.bk_asr.gap_review import replace_gap_scan_records
from app.core.subtitle_media import MEDIA_SUFFIXES
from app.core.subtitle_processor.review_assistant import is_chinese_target_language
from app.core.subtitle_processor.translation_alignment import same_wording
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory


@dataclass
class RetranscribeDialogOutcome:
    applied_rows: List[int] = field(default_factory=list)
    should_retranslate: bool = False
    stale_rejected: bool = False
    rows_to_retranslate: List[int] = field(default_factory=list)
    reused_translation_rows: List[int] = field(default_factory=list)


@dataclass
class GapDialogOutcome:
    inserted_rows: List[int] = field(default_factory=list)
    should_translate: bool = False
    stale_rejected: bool = False


class ReviewDialogCoordinator(QObject):
    """Thin UI dialog orchestrator shared across ASR Review, Translation, and Subtitle Review pages."""

    def __init__(
        self,
        parent: QWidget,
        workspace: SubtitleWorkspace,
        audition: AuditionController,
    ):
        super().__init__(parent if isinstance(parent, QWidget) else None)
        self._page = parent
        self.workspace = workspace
        self.audition = audition
        self._pending_shadow = None
        self._shadow_jobs = None

    def _audio_context(self, media):
        return (
            self.workspace.project_generation, self.workspace.subtitle_path,
            media, self.workspace.project_service.relisten_audio_signature(media),
        )

    def open_shadow_verifier_dialog(
        self,
        *,
        on_locate: Callable[..., object],
        refresh_if_missing: bool = False,
    ) -> bool:
        """Open read-only `ShadowVerifierDialog` for the active project."""
        if self.workspace.is_processing:
            return False
        if not self.workspace.subtitle_path:
            InfoBar.warning(
                self._page.tr("异常核查"),
                self._page.tr("请先加载对应的字幕文件"),
                parent=self._page,
            )
            return False
        report = self.workspace.shadow_report
        if report is None or refresh_if_missing:
            from app.thread.review_threads import ShadowVerifierJobs
            if self._shadow_jobs is None:
                self._shadow_jobs = ShadowVerifierJobs.for_workspace(self.workspace)
                self._shadow_jobs.completed.connect(self._shadow_ready)
            self._pending_shadow = (self.workspace.project_generation, on_locate)
            self._shadow_jobs.request(force=True)
            return False

        self._pending_shadow = None
        from app.components.shadow_verifier_dialog import ShadowVerifierDialog

        self.audition.stop()
        dialog = ShadowVerifierDialog(
            report,
            media_path=self.audition.resolve_audio(),
            parent=self._page,
        )
        dialog.locate_requested.connect(on_locate)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()
        return True

    def close(self):
        self._pending_shadow = None
        if self._shadow_jobs is not None:
            self._shadow_jobs.stop()

    @pyqtSlot(object, str)
    def _shadow_ready(self, result, error):
        pending, self._pending_shadow = self._pending_shadow, None
        if (not pending or pending[0] != self.workspace.project_generation
                or self.workspace.is_processing or not self._page.isVisible()):
            return
        if error or not result or not result.has_reliable_evidence or self.workspace.shadow_report is None:
            InfoBar.info(self._page.tr("异常核查"), error or self._page.tr("当前项目尚无可核对的词级 ASR 证据"),
                         parent=self._page)
            return
        self.open_shadow_verifier_dialog(on_locate=pending[1])

    def open_row_retranscribe_dialog(
        self,
        rows: Sequence[int],
        *,
        multipass_mode: bool = True,
        auto_chinese_gloss: bool = False,
        deep_whisper: bool = False,
    ) -> RetranscribeDialogOutcome:
        """Run `RowRetranscribeDialog` and apply accepted replacements via `SubtitleEditService`."""
        model = self.workspace.model
        if self.workspace.is_processing or model is None or not model._data:
            return RetranscribeDialogOutcome()
        valid_rows = sorted({int(r) for r in rows if 0 <= int(r) < model.rowCount()})
        if not valid_rows:
            InfoBar.warning(
                self._page.tr("重听识别"),
                self._page.tr("请先选中需要重听的字幕行"),
                duration=2500,
                parent=self._page,
            )
            return RetranscribeDialogOutcome()
        media = self.audition.resolve_media()
        if not media:
            self.audition.missing_audio.emit()
            InfoBar.warning(
                self._page.tr("找不到原音视频"),
                self._page.tr("请先右键字幕行选择「关联原音视频」后再使用重听功能"),
                duration=4000,
                parent=self._page,
            )
            return RetranscribeDialogOutcome()

        from app.components.row_retranscribe_dialog import RowRetranscribeDialog

        self.audition.stop()
        source_path = self.workspace.subtitle_path
        write_guards = self.workspace.capture_write_guards(valid_rows)
        snapshot = deepcopy(model._data)
        rows_payload = []
        for r in valid_rows:
            key = str(r + 1)
            seg = snapshot.get(key)
            if seg:
                rows_payload.append(
                    (r, key, int(seg["start_time"]), int(seg["end_time"]), str(seg.get("original_subtitle") or ""))
                )
        if not rows_payload:
            return RetranscribeDialogOutcome()

        config = TaskFactory.create_transcribe_task(media).transcribe_config
        sub_cfg = TaskFactory.create_subtitle_task(file_path=source_path or "subtitle.srt").subtitle_config
        audio = resolve_project_audio(source_path, media)
        audio_context = self._audio_context(media)
        verification_spans = self.workspace.project_service.relisten_verification_spans(media)
        cached_results = self.workspace.project_service.load_relisten_cache(
            media_path=media, verification_spans=verification_spans,
        )

        def _persist_relisten(raw_results: list, mode: str) -> None:
            if self._audio_context(self.audition.resolve_media()) != audio_context:
                return
            self.workspace.project_service.save_relisten_results(
                raw_results, mode=mode, media_path=media, audio_signature=audio_context[-1],
            )

        target_lang = self.workspace.effective_target_language() or "简体中文"
        dialog = RowRetranscribeDialog(
            audio.path if audio else media,
            rows_payload,
            config,
            self._page,
            subtitle_rows=snapshot,
            subtitle_config=sub_cfg,
            custom_prompt=self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            multipass_mode=multipass_mode,
            auto_chinese_gloss=auto_chinese_gloss,
            deep_whisper=deep_whisper,
            target_language=target_lang,
            cached_results=cached_results,
            verification_spans=verification_spans,
            on_results_ready=_persist_relisten,
            original_media_path=media if (audio and audio.audio_track == "bs_roformer") else None,
        )
        replacements: List[dict] = []
        should_retranslate = False
        try:
            if dialog.exec_():
                replacements = dialog.selected_replacements()
                should_retranslate = bool(getattr(dialog, "retranslate_after_accept", False))
        finally:
            dialog.deleteLater()

        if not replacements:
            return RetranscribeDialogOutcome()
        if self.workspace.is_processing or self._audio_context(self.audition.resolve_media()) != audio_context:
            InfoBar.warning(
                self._page.tr("重听识别"),
                self._page.tr("字幕项目或音轨已更新，请重新重听"),
                duration=3000,
                parent=self._page,
            )
            return RetranscribeDialogOutcome(stale_rejected=True)

        can_reuse_gloss = should_retranslate and is_chinese_target_language(target_lang)
        should_trim_punct = bool(cfg.needs_remove_punctuation.value)
        reused_pairs = set()
        pre_edit_by_sid = {
            str(seg.get("segment_id") or ""): dict(seg)
            for seg in snapshot.values()
            if isinstance(seg, dict) and seg.get("segment_id")
        }
        sanitized_replacements: List[dict] = []
        for item in replacements:
            entry = dict(item)
            if not can_reuse_gloss:
                entry.pop("translated_text", None)
                entry.pop("translation_language", None)
            elif (entry.get("translated_text") or "").strip():
                cleaned_gloss = str(entry["translated_text"]).strip()
                if should_trim_punct:
                    cleaned_gloss = trim_subtitle_ending(cleaned_gloss)
                entry["translated_text"] = cleaned_gloss
                entry["translation_language"] = target_lang
                reused_pairs.add((str(entry.get("text") or "").strip(), cleaned_gloss))
            sanitized_replacements.append(entry)

        applied_rows = self.workspace.edit_service.apply_retranscribed_rows(
            sanitized_replacements, write_guards=write_guards
        )
        if not applied_rows:
            InfoBar.warning(
                self._page.tr("重听识别"),
                self._page.tr("目标字幕行已被修改或删除，已安全放弃过期写回"),
                duration=3000,
                parent=self._page,
            )
            return RetranscribeDialogOutcome(stale_rejected=True)

        reused_rows: List[int] = []
        unchanged_aligned_rows: set[int] = set()
        _RETRANSLATE_NOTE_HINTS = ("漏翻", "漏译", "失败", "跳过", "不一致", "补翻", "重译")
        for r in applied_rows:
            seg = model._data.get(str(r + 1)) or {}
            cur_orig = str(seg.get("original_subtitle") or "").strip()
            cur_tr = str(seg.get("translated_subtitle") or "").strip()
            pair = (cur_orig, cur_tr)
            if reused_pairs and pair in reused_pairs and seg.get("review_status") == "frozen":
                reused_rows.append(r)
                continue
            sid = str(seg.get("segment_id") or "")
            prev = pre_edit_by_sid.get(sid) or snapshot.get(str(r + 1))
            if (
                prev is not None
                and cur_orig
                and cur_tr
                and cur_orig == str(prev.get("original_subtitle") or "").strip()
                and seg.get("basis_status", "") in ("", "aligned")
                and not same_wording(cur_orig, cur_tr)
                and not any(h in str(prev.get("translation_note") or "") for h in _RETRANSLATE_NOTE_HINTS)
            ):
                unchanged_aligned_rows.add(r)
        reused_set = set(reused_rows)
        rows_to_retranslate = (
            [r for r in applied_rows if r not in reused_set and r not in unchanged_aligned_rows]
            if should_retranslate
            else []
        )

        if not should_retranslate:
            InfoBar.success(
                self._page.tr("已更新重听原文"),
                self._page.tr(f"已替换 {len(applied_rows)} 行原声识别文本，可按 Ctrl+R 重新翻译"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self._page,
            )
        elif reused_rows and not rows_to_retranslate:
            InfoBar.success(
                self._page.tr("已直接复用中文参考译文"),
                self._page.tr(f"已写入 {len(reused_rows)} 行原文和中文译文（已省去重复调用翻译 API）"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self._page,
            )
        elif reused_rows and rows_to_retranslate:
            InfoBar.info(
                self._page.tr("部分复用中文参考译文"),
                self._page.tr(
                    f"已直接复用 {len(reused_rows)} 行参考译文，仅对其余 {len(rows_to_retranslate)} 行调用翻译 API"
                ),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self._page,
            )
        return RetranscribeDialogOutcome(
            applied_rows=applied_rows,
            should_retranslate=bool(rows_to_retranslate),
            rows_to_retranslate=rows_to_retranslate,
            reused_translation_rows=reused_rows,
        )

    def open_gap_review_dialog(self) -> GapDialogOutcome:
        """Run `GapReviewDialog` and commit accepted cues via `SubtitleEditService`."""
        if not self.workspace.subtitle_path:
            InfoBar.warning(
                self._page.tr("漏句复查"),
                self._page.tr("请先加载对应的字幕文件"),
                parent=self._page,
            )
            return GapDialogOutcome()
        if self.workspace.is_processing or self.workspace.model is None:
            return GapDialogOutcome()
        media = self.audition.resolve_media()
        if not media:
            self.audition.missing_audio.emit()
            return GapDialogOutcome()

        from app.components.gap_review_dialog import GapReviewDialog

        self.audition.stop()
        source_path = self.workspace.subtitle_path
        snapshot = deepcopy(self.workspace.model._data)
        data = ASRData.from_json(snapshot)
        config = TaskFactory.create_transcribe_task(media).transcribe_config
        previous_records = self.workspace.gap_records
        gap_revision = self.workspace.gap_review_revision
        audio_context = self._audio_context(media)
        dialog = GapReviewDialog(
            media, data.segments, config, self._page, previous_records=previous_records,
            subtitle_path=source_path,
        )
        inserted_rows: List[int] = []
        should_translate = False
        try:
            accepted = bool(dialog.exec_())
            additions = dialog.selected_cues() if accepted else []
            should_translate = accepted and getattr(dialog, "translate_after_accept", False) is True
            records = dialog.gap_records()
            if (
                self.workspace.is_processing
                or self._audio_context(self.audition.resolve_media()) != audio_context
                or self.workspace.model._data != snapshot
                or self.workspace.gap_review_revision != gap_revision
            ):
                InfoBar.warning(
                    self._page.tr("漏句复查"),
                    self._page.tr("字幕已更新，请重新复查"),
                    parent=self._page,
                )
                return GapDialogOutcome(stale_rejected=True)
            if additions:
                inserted_rows = self.workspace.edit_service.insert_gap_cues(
                    additions, base_snapshot=snapshot
                )
            if records or dialog.scan_completed is True:
                current = ASRData.from_json(self.workspace.model._data).segments
                updated_records = replace_gap_scan_records(previous_records, records, current)
                self.workspace.gap_records = updated_records
                if updated_records != previous_records:
                    self.workspace.dirty = True
        except (OSError, ValueError) as error:
            InfoBar.error(self._page.tr("漏句记录保存失败"), str(error), parent=self._page)
            return GapDialogOutcome()
        finally:
            dialog.deleteLater()
        return GapDialogOutcome(inserted_rows=inserted_rows, should_translate=should_translate)

    def link_media_interactive(self) -> bool:
        """Open file picker and link selected audio/video via `ProjectService`."""
        if self.workspace.is_processing or not self.workspace.subtitle_path:
            return False
        extensions = " ".join("*" + ext for ext in sorted(MEDIA_SUFFIXES))
        media, _ = QFileDialog.getOpenFileName(
            self._page,
            self._page.tr("关联原音视频"),
            str(Path(self.workspace.subtitle_path).parent),
            self._page.tr("音视频文件") + f" ({extensions})",
        )
        if not media or not Path(media).is_file():
            return False
        self.audition.stop()
        try:
            self.workspace.project_service.link_media(media)
        except ProjectSwitchCancelled:
            return False
        except Exception as error:
            InfoBar.error(
                self._page.tr("关联原音视频失败"),
                str(error),
                duration=8000,
                parent=self._page,
            )
            return False
        InfoBar.success(
            self._page.tr("已关联原音视频"),
            self._page.tr("点击「试听」播放当前行原声，或点击「重听」重新识别"),
            duration=2500,
            parent=self._page,
        )
        return True
