"""Project-scoped atomic state persistence, anti-collision project identity,
and strict cross-session segment_id / frozen status recovery.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from PyQt5.QtCore import QLockFile, QSettings

from app.config import CACHE_PATH, APPDATA_PATH
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    BASIS_STATUS_MISMATCH,
    BASIS_STATUS_SOURCE_CHANGED,
    compute_basis_status,
    compute_basis_text_hash,
    compute_row_content_hash,
    reserve_srt_output,
    translation_review_note,
)
from app.core.subtitle_processor.segment_identity import (
    IdentityRecoveryResult,
    PersistedSegmentAnchor,
    apply_recovered_identities,
    ensure_segment_ids,
)
from app.core.utils.atomic_io import atomic_write_json as _atomic_write_json, snapshot_file
from app.core.utils.logger import setup_logger

logger = setup_logger("translation_state")

STATE_SCHEMA_VERSION = 1
_SAMPLE_BYTES = 65536  # 64 KiB head / mid / tail fingerprint
LEGACY_UNTAGGED_VARIANT_KEY = "__legacy_untagged__"


class StateConflictError(RuntimeError):
    """Raised when disk state_revision advanced unexpectedly during concurrent writes."""


def compute_media_fingerprint(media_path: Optional[str]) -> str:
    """Legacy Fast v1 content fingerprint (size + head/mid/tail 64KiB SHA-256).

    Preserved unchanged so legacy project_id derivation and existing state files
    remain 100% backward compatible.
    """
    if not media_path:
        return ""
    path = Path(media_path)
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        hasher = hashlib.sha256()
        hasher.update(str(size).encode("utf-8"))
        with path.open("rb") as fh:
            if size <= _SAMPLE_BYTES * 3:
                hasher.update(fh.read())
            else:
                hasher.update(fh.read(_SAMPLE_BYTES))
                fh.seek(max(0, (size // 2) - (_SAMPLE_BYTES // 2)))
                hasher.update(fh.read(_SAMPLE_BYTES))
                fh.seek(max(0, size - _SAMPLE_BYTES))
                hasher.update(fh.read(_SAMPLE_BYTES))
        return hasher.hexdigest()[:24]
    except OSError:
        return ""


compute_fast_media_fingerprint = compute_media_fingerprint


def compute_fast_media_fingerprint_v2(media_path: Optional[str]) -> str:
    """Enhanced 5-point fast media fingerprint (size + 0/25/50/75/100% x 64KiB).

    Stored alongside legacy media_fingerprint without altering legacy project_id.
    """
    if not media_path:
        return ""
    path = Path(media_path)
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        hasher = hashlib.sha256()
        hasher.update(f"fast-v2:{size}:".encode("utf-8"))
        with path.open("rb") as fh:
            if size <= _SAMPLE_BYTES * 5:
                hasher.update(fh.read())
            else:
                offsets = (
                    0,
                    max(0, (size // 4) - (_SAMPLE_BYTES // 2)),
                    max(0, (size // 2) - (_SAMPLE_BYTES // 2)),
                    max(0, ((size * 3) // 4) - (_SAMPLE_BYTES // 2)),
                    max(0, size - _SAMPLE_BYTES),
                )
                for offset in offsets:
                    fh.seek(offset)
                    hasher.update(fh.read(_SAMPLE_BYTES))
        return f"fpv2:{hasher.hexdigest()[:24]}"
    except OSError:
        return ""


def compute_full_media_sha256(media_path: Optional[str]) -> str:
    """Streaming full-file SHA-256 of a media container (distinct from fast fingerprints)."""
    if not media_path:
        return ""
    path = Path(media_path)
    if not path.is_file():
        return ""
    try:
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return ""


def compute_audio_sha256(audio_path: Optional[str]) -> str:
    """Streaming SHA-256 of the actual recognized audio stream/file."""
    return compute_full_media_sha256(audio_path)


@dataclass(frozen=True)
class MediaIdentity:
    """Explicit separation of fast media fingerprint, full media hash, and ASR audio hash."""

    fast_media_fingerprint: str = ""
    fast_media_fingerprint_v2: str = ""
    full_media_sha256: str = ""
    audio_sha256: str = ""


def build_media_identity(
    media_path: Optional[str],
    *,
    include_full_sha256: bool = False,
    audio_path: Optional[str] = None,
) -> MediaIdentity:
    return MediaIdentity(
        fast_media_fingerprint=compute_fast_media_fingerprint(media_path),
        fast_media_fingerprint_v2=compute_fast_media_fingerprint_v2(media_path),
        full_media_sha256=compute_full_media_sha256(media_path) if include_full_sha256 else "",
        audio_sha256=compute_audio_sha256(audio_path) if audio_path else "",
    )


def _safe_stem(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (text or "").strip())
    return cleaned.strip("_")[:48] or "project"


def compute_project_identity(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Compute an anti-collision (project_id, project_label, media_fingerprint).

    Never relies solely on video filename so two distinct same-named videos
    do not collide in state or context stores.
    """
    from app.core.task_factory import clean_subtitle_stem

    media_fp = compute_media_fingerprint(video_path)
    if video_path:
        label = clean_subtitle_stem(subtitle_path or video_path, video_path)
        norm_path = str(Path(video_path).resolve()).lower()
        identity_seed = f"media:{media_fp}" if media_fp else f"media_path:{norm_path}"
    elif subtitle_path:
        label = clean_subtitle_stem(subtitle_path, None)
        p = Path(subtitle_path)
        norm_path = str(p.resolve()).lower() if p.exists() else str(p).lower()
        identity_seed = f"sub_path:{norm_path}"
    else:
        label = "default"
        identity_seed = "default"

    digest = hashlib.sha256(identity_seed.encode("utf-8")).hexdigest()[:12]
    project_id = f"{_safe_stem(label)}-{digest}"
    return project_id, label, media_fp


def resolve_project_store_dir(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
    *,
    subdir_name: str = "translation_states",
) -> Path:
    """Keep internal project metadata out of user video/export folders.

    - If subtitle_path lives under a work-dir ``.../subtitle/<file>`` folder,
      store internal metadata beside ``subtitle/`` (one level up, inside work-dir).
    - Otherwise store under ``CACHE_PATH / subdir_name``.
    """
    if subtitle_path:
        sub = Path(subtitle_path)
        if sub.parent.name.lower() == "subtitle":
            # Confirm it is not the user's video directory itself
            video_dir = Path(video_path).resolve().parent if video_path else None
            work_project_dir = sub.parent.parent
            if video_dir is None or work_project_dir.resolve() != video_dir:
                return work_project_dir
    return Path(CACHE_PATH) / subdir_name


def _project_link_key(subtitle_path, video_path):
    source = os.path.normcase(os.path.abspath(subtitle_path))
    media = os.path.normcase(os.path.abspath(video_path)) if video_path else ""
    return hashlib.sha256(f"{source}\n{media}".encode("utf-8")).hexdigest()


def resolve_project_source(subtitle_path, video_path):
    if not subtitle_path:
        return subtitle_path
    links = QSettings(str(APPDATA_PATH / "translation-projects.ini"), QSettings.IniFormat)
    return links.value(_project_link_key(subtitle_path, video_path), str(subtitle_path))


def remember_translation_project(output_path, source_path, video_path):
    if not source_path or Path(output_path).resolve() == Path(source_path).resolve():
        return
    links = QSettings(str(APPDATA_PATH / "translation-projects.ini"), QSettings.IniFormat)
    source = resolve_project_source(source_path, video_path)
    from app.core.subtitle_media import remember_path_link
    remember_path_link(links, _project_link_key(output_path, video_path), Path(source).resolve())


def project_state_path(
    subtitle_path: Optional[str],
    video_path: Optional[str] = None,
) -> Tuple[Path, str, str, str]:
    subtitle_path = resolve_project_source(subtitle_path, video_path)
    project_id, label, media_fp = compute_project_identity(subtitle_path, video_path)
    base_dir = resolve_project_store_dir(
        subtitle_path, video_path, subdir_name="translation_states"
    )
    if base_dir.parent == Path(CACHE_PATH):
        path = base_dir / f"{project_id}.json"
    else:
        path = base_dir / f"translation_state.{project_id}.json"
    return path, project_id, label, media_fp


@contextmanager
def project_file_lock(path: Path):
    """Serialize a project file's read-modify-write cycle across windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + ".lock")
    lock.setStaleLockTime(30000)
    if not lock.tryLock(1000):
        err = lock.error()
        if err == QLockFile.PermissionError:
            raise PermissionError(f"无法写入项目状态锁文件，请检查目录权限：{path.parent}")
        if err != QLockFile.LockFailedError:
            raise OSError(f"无法创建项目状态锁文件（错误码 {err}）：{path}")
        raise StateConflictError(f"项目正在被其他窗口保存，请稍后重试：{path}")
    try:
        yield
    finally:
        lock.unlock()


def atomic_write_json(path: Path, payload: Dict[str, Any], *, keep_backup: bool = True) -> None:
    """Crash-safe JSON write: temp file -> flush + fsync -> rotate .bak -> atomic os.replace."""
    _atomic_write_json(path, payload, indent=2, keep_backup=keep_backup, logger=logger)


def _read_json_with_backup(path: Path) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Read JSON from primary path, automatically falling back to .bak on corruption."""
    bak_path = Path(str(path) + ".bak")
    for candidate, is_backup in ((path, False), (bak_path, True)):
        if not candidate.is_file():
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("segments"), dict):
                if is_backup:
                    logger.warning("主状态文件损坏或不可读，已自动从备份恢复：%s", candidate)
                return data, is_backup
        except (OSError, ValueError) as exc:
            logger.warning("读取状态文件失败 %s: %s", candidate, exc)
    return None, False


@dataclass
class ProjectTranslationState:
    """Persistent per-project review, basis, and frozen state indexed by stable segment_id."""

    project_id: str
    project_label: str = ""
    media_fingerprint: str = ""
    fast_media_fingerprint_v2: str = ""
    full_media_sha256: str = ""
    audio_sha256: str = ""
    subtitle_path: str = ""
    schema_version: int = STATE_SCHEMA_VERSION
    state_revision: int = 0
    segments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    recovered_from_backup: bool = False
    agent_review_dismissals: Set[str] = field(default_factory=set)
    semantic_review: Dict[str, Any] = field(default_factory=dict)
    audio_review: Dict[str, Any] = field(default_factory=dict)
    reviewed_subtitle: Dict[str, Any] = field(default_factory=dict)
    target_language: str = ""
    auto_glossary_prompt: str = ""
    auto_glossary_fingerprint: str = ""
    deleted_segments: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "state_revision": self.state_revision,
            "project_id": self.project_id,
            "project_label": self.project_label,
            "media_fingerprint": self.media_fingerprint,
            "subtitle_path": self.subtitle_path,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "segments": self.segments,
        }
        if self.fast_media_fingerprint_v2:
            payload["fast_media_fingerprint_v2"] = self.fast_media_fingerprint_v2
        if self.full_media_sha256:
            payload["full_media_sha256"] = self.full_media_sha256
        if self.audio_sha256:
            payload["audio_sha256"] = self.audio_sha256
        if self.agent_review_dismissals:
            payload["agent_review_dismissals"] = sorted(self.agent_review_dismissals)
        if self.semantic_review:
            payload["semantic_review"] = self.semantic_review
        if self.audio_review:
            payload["audio_review"] = self.audio_review
        if self.reviewed_subtitle:
            payload["reviewed_subtitle"] = self.reviewed_subtitle
        if self.target_language:
            payload["target_language"] = self.target_language
        if self.auto_glossary_prompt:
            payload["auto_glossary_prompt"] = self.auto_glossary_prompt
        if self.auto_glossary_fingerprint:
            payload["auto_glossary_fingerprint"] = self.auto_glossary_fingerprint
        if self.deleted_segments:
            payload["deleted_segments"] = self.deleted_segments[-200:]
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, recovered_from_backup: bool = False) -> "ProjectTranslationState":
        version = int(data.get("schema_version", 1))
        # Forward migration hook for future schema versions
        if version > STATE_SCHEMA_VERSION:
            logger.warning("状态文件 schema_version=%s 高于当前版本 %s，按兼容模式读取", version, STATE_SCHEMA_VERSION)
        dismissals = data.get("agent_review_dismissals")
        reviewed_subtitle = data.get("reviewed_subtitle")
        raw_segments = dict(data.get("segments") or {})
        target_language = str(data.get("target_language") or "").strip()
        # One-time migration for legacy empty-key variants (`other_translations[""]`)
        inferred_lang = target_language
        if not inferred_lang:
            counts: Dict[str, int] = {}
            for rec in raw_segments.values():
                if isinstance(rec, dict):
                    lg = str(rec.get("translation_language") or "").strip()
                    if lg and rec.get("translated_text"):
                        counts[lg] = counts.get(lg, 0) + 1
            if counts:
                inferred_lang = max(counts.items(), key=lambda item: item[1])[0]
        migrated_segments: Dict[str, Dict[str, Any]] = {}
        for sid, rec in raw_segments.items():
            if not isinstance(rec, dict):
                migrated_segments[sid] = rec
                continue
            variants = rec.get("other_translations")
            if isinstance(variants, dict) and "" in variants:
                rec = dict(rec)
                cleaned = {k: v for k, v in variants.items() if str(k or "").strip()}
                orphan = variants.get("")
                if isinstance(orphan, dict) and str(orphan.get("translated_text") or "").strip():
                    rec_lang = str(rec.get("translation_language") or "").strip()
                    dest_lang = inferred_lang if (inferred_lang and inferred_lang != rec_lang) else ""
                    if dest_lang and dest_lang not in cleaned:
                        migrated_entry = dict(orphan)
                        migrated_entry["translation_language"] = dest_lang
                        cleaned[dest_lang] = migrated_entry
                    elif LEGACY_UNTAGGED_VARIANT_KEY not in cleaned:
                        # Preserve unclassifiable non-empty legacy translation instead of dropping it.
                        cleaned[LEGACY_UNTAGGED_VARIANT_KEY] = dict(orphan)
                rec["other_translations"] = cleaned
            migrated_segments[sid] = rec
        return cls(
            project_id=str(data.get("project_id", "")),
            project_label=str(data.get("project_label", "")),
            media_fingerprint=str(data.get("media_fingerprint", "")),
            fast_media_fingerprint_v2=str(data.get("fast_media_fingerprint_v2", "")),
            full_media_sha256=str(data.get("full_media_sha256", "")),
            audio_sha256=str(data.get("audio_sha256", "")),
            subtitle_path=str(data.get("subtitle_path", "")),
            schema_version=min(version, STATE_SCHEMA_VERSION),
            state_revision=int(data.get("state_revision", 0)),
            segments=migrated_segments,
            recovered_from_backup=recovered_from_backup,
            agent_review_dismissals={key for key in dismissals if isinstance(key, str)} if isinstance(dismissals, list) else set(),
            semantic_review=data["semantic_review"] if isinstance(data.get("semantic_review"), dict) else {},
            audio_review=data["audio_review"] if isinstance(data.get("audio_review"), dict) else {},
            reviewed_subtitle=reviewed_subtitle if isinstance(reviewed_subtitle, dict) else {},
            target_language=target_language,
            auto_glossary_prompt=str(data.get("auto_glossary_prompt") or "").strip(),
            auto_glossary_fingerprint=str(data.get("auto_glossary_fingerprint") or "").strip(),
            deleted_segments=[
                dict(item) for item in (data.get("deleted_segments") or ()) if isinstance(item, dict)
            ][-200:],
        )

    def resolved_target_language(self, segments: Optional[Sequence[ASRDataSeg]] = None) -> str:
        """Return persisted project target language, inferring from translated segments for legacy states."""
        if self.target_language:
            return self.target_language
        counts: Dict[str, int] = {}
        for seg in segments or ():
            lang = str(getattr(seg, "translation_language", "") or "").strip()
            if lang and getattr(seg, "translated_text", ""):
                counts[lang] = counts.get(lang, 0) + 1
        if counts:
            return max(counts.items(), key=lambda item: item[1])[0]
        for rec in self.segments.values():
            if not isinstance(rec, dict):
                continue
            lang = str(rec.get("translation_language") or "").strip()
            if lang and rec.get("translated_text"):
                counts[lang] = counts.get(lang, 0) + 1
        if counts:
            return max(counts.items(), key=lambda item: item[1])[0]
        return ""

    def record_reviewed_subtitle(self, source: Path, output: Path, segment_ids: Sequence[str],
                                 *, draft: bool = False) -> None:
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        output_sha = hashlib.sha256(output.read_bytes()).hexdigest()
        target = str(output.resolve())
        previous = self.reviewed_subtitle
        # Keep the latest edited snapshot for reopening, and independent, hash-bound
        # paths for the working copy and delivery. Never relabel a legacy file by guess.
        record = {
            "source_sha256": source_sha,
            "output_path": target,
            "output_sha256": output_sha,
            "segment_ids": list(segment_ids),
            "status": "draft" if draft else "published",
        }
        if previous.get("source_sha256") == source_sha:
            other = "published" if draft else "draft"
            saved = previous.get(other)
            if isinstance(saved, dict) and saved.get("path") != target:
                record[other] = saved
        record[record["status"]] = {"path": target, "sha256": output_sha}
        self.reviewed_subtitle = record
        logger.info("记录%s project=%s rows=%d output=%s sha256=%s",
                    "审校草稿" if draft else "成片发布", self.project_id, len(segment_ids), target, output_sha[:16])

    def recorded_outputs(self) -> Dict[str, Tuple[Path, str]]:
        """Keep destinations separate from the most recently saved row snapshot."""
        outputs = {}
        for role in ("draft", "published"):
            saved = self.reviewed_subtitle.get(role)
            if not isinstance(saved, dict):
                continue
            path, digest = saved.get("path"), saved.get("sha256")
            if (isinstance(path, str) and Path(path).is_absolute()
                    and isinstance(digest, str) and len(digest) == 64):
                outputs[role] = (Path(path), digest)
        return outputs

    def review_destinations_for(self, source: Path) -> Optional[Tuple[Path, Path]]:
        """Restore a distinct pair only for the input that created it."""
        outputs = self.recorded_outputs()
        if "draft" not in outputs or "published" not in outputs or not source.is_file():
            return None
        if self.reviewed_subtitle.get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
            return None
        draft, published = outputs["draft"][0], outputs["published"][0]
        if draft == published or source.resolve() in (draft, published):
            return None
        return draft, published

    def check_output_unchanged(self, path: Path) -> None:
        """Called under the project lock, before taking rollback snapshots or writing files."""
        target = path.resolve()
        for saved, digest in self.recorded_outputs().values():
            if saved == target and target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise StateConflictError(f"字幕已被外部修改，请打开该文件核对，或另存到其他位置：{target}")

    def check_reviewed_source(self, source: Path, output: Path) -> None:
        """Do not resume a saved draft against a different version of its original."""
        digest = self.reviewed_subtitle.get("source_sha256")
        if not digest or source.resolve() == output.resolve():
            return
        if output.resolve() in {path for path, _ in self.recorded_outputs().values()}:
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise StateConflictError("源字幕已被修改，请重新打开字幕并核对后再继续")

    def prepare_subtitle_output(
        self, requested: Path, source: Path, canonical: Path, snapshots: dict, *, draft: bool,
        explicit_export: bool = False,
    ) -> Path:
        """Under the project lock, claim a new SRT or validate a previously owned one."""
        target = requested.parent.resolve() / requested.name
        if target != source and target.suffix.lower() == ".srt" and not explicit_export:
            outputs = self.recorded_outputs()
            owned = {path for path, _ in outputs.values()}
            # A fresh task starts from the default name even after a collision
            # previously sent this project's output to a numbered sibling.
            saved = outputs.get("draft" if draft else "published")
            if saved:
                previous = saved[0]
                if (previous.parent == target.parent and previous.suffix.lower() == ".srt"
                        and re.fullmatch(re.escape(target.stem) + r" \(\d+\)", previous.stem, re.IGNORECASE)
                        and canonical.is_file() and self.reviewed_subtitle.get("source_sha256")
                        == hashlib.sha256(canonical.read_bytes()).hexdigest()):
                    target = previous
            if (target not in owned or target in (source, canonical) or target.is_symlink()
                    or not target.is_file() or Path(str(target) + ".layout.json").is_symlink()):
                target = reserve_srt_output(target, (source, canonical))
                # Record the reservation before another snapshot operation can fail.
                snapshots[target] = None
        if target != source and target not in snapshots:
            self.check_output_unchanged(target)
        for path in ASRData.output_files(target):
            if path not in snapshots:
                snapshots[path] = snapshot_file(path)
        return target

    def output_status(self, path) -> str:
        if not path:
            return ""
        target = Path(path).resolve()
        for role, (saved, digest) in self.recorded_outputs().items():
            if saved == target:
                if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
                    return role
        return ""

    def reviewed_output_for(self, source: Path) -> Optional[Path]:
        record = self.reviewed_subtitle
        output = record.get("output_path")
        if not isinstance(output, str) or not output or not source.is_file():
            return None
        if hashlib.sha256(source.read_bytes()).hexdigest() != record.get("source_sha256"):
            return None
        target = Path(output)
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == record.get("output_sha256"):
            return target
        return None

    def identity_matches(
        self,
        expected_media_fingerprint: str = "",
        *,
        expected_fast_v2: str = "",
        expected_full_sha256: str = "",
    ) -> bool:
        """Reject cross-project restoration across fast v1, fast v2, and full hashes.

        Backward-compatible with legacy projects that only recorded fast v1 media_fingerprint.
        """
        if self.full_media_sha256 and expected_full_sha256:
            if self.full_media_sha256 != expected_full_sha256:
                return False
        if self.fast_media_fingerprint_v2 and expected_fast_v2:
            if self.fast_media_fingerprint_v2 != expected_fast_v2:
                return False
        if self.media_fingerprint and expected_media_fingerprint:
            if self.media_fingerprint != expected_media_fingerprint:
                return False
        return True

    def can_apply_async_row_update(
        self,
        *,
        segment_id: str,
        expected_row_content_hash: str,
        expected_row_version: int,
        expected_state_revision: int,
    ) -> Tuple[bool, str]:
        """Triple optimistic-concurrency guard for async row writebacks (e.g. future Multimodal L3).

        Enforces:
        1. state_revision match
        2. row_version match
        3. row_content_hash match
        4. Never overwrite frozen or user-edited rows.
        """
        if int(expected_state_revision) != int(self.state_revision):
            return False, "state_revision_mismatch"
        rec = self.segments.get(segment_id)
        if not isinstance(rec, dict):
            return False, "segment_not_found"
        if rec.get("review_status") == "frozen":
            return False, "segment_frozen"
        if rec.get("edit_origin") in ("user_edited", "user_requested"):
            return False, "segment_user_edited"
        current_row_version = int(rec.get("row_version", 0) or 0)
        if int(expected_row_version) != current_row_version:
            return False, "row_version_mismatch"
        current_content_hash = str(rec.get("row_content_hash") or "") or compute_row_content_hash(
            text=str(rec.get("current_source_text", "")),
            corrected_text=str(rec.get("corrected_text", "")),
            translated_text=str(rec.get("translated_text", "")),
            review_status=str(rec.get("review_status", "")),
            translation_language=str(rec.get("translation_language", "")),
        )
        if expected_row_content_hash != current_content_hash:
            return False, "row_content_hash_mismatch"
        return True, "ok"

    @staticmethod
    def _anchor(sid, rec) -> PersistedSegmentAnchor:
        return PersistedSegmentAnchor(
            segment_id=str(rec.get("segment_id") or sid),
            start_ms=int(rec.get("start_ms", 0)),
            end_ms=int(rec.get("end_ms", 0)),
            original_asr_text=str(rec.get("original_asr_text", "")),
            current_source_text=str(rec.get("current_source_text", "")),
            translated_text=str(rec.get("translated_text", "")),
            corrected_text=str(rec.get("corrected_text") or ""),
            translation_note=translation_review_note(str(rec.get("translation_note") or ""), rec.get("translated_text")),
            translation_language=str(rec.get("translation_language") or ""),
            translation_basis=str(rec.get("translation_basis", "")),
            basis_text=str(rec.get("basis_text", "")),
            basis_text_hash=str(rec.get("basis_text_hash", "")),
            basis_status=str(rec.get("basis_status", "")),
            edit_origin=str(rec.get("edit_origin", "")),
            review_status=str(rec.get("review_status", "")),
            correction_decision=str(rec.get("correction_decision", "")),
            correction_decision_text=str(rec.get("correction_decision_text") or ""),
            source_gap_id=str(rec.get("source_gap_id", "")),
            revision_history=list(rec.get("revision_history") or []),
            row_version=int(rec.get("row_version", 0) or 0),
        )

    def anchors(self) -> List[PersistedSegmentAnchor]:
        return [self._anchor(sid, rec) for sid, rec in self.segments.items() if isinstance(rec, dict)]

    def frozen_segment_ids(self, language: Optional[str] = None) -> Set[str]:
        frozen = set()
        for sid, rec in self.segments.items():
            if not isinstance(rec, dict):
                continue
            if language is not None and rec.get("translation_language") != language:
                rec = rec.get("other_translations", {}).get(language, {})
            if rec.get("review_status") == "frozen" and str(rec.get("translated_text") or "").strip():
                frozen.add(sid)
        return frozen

    def restore_into_segments(
        self,
        segments: Sequence[ASRDataSeg],
        *,
        expected_media_fingerprint: str = "",
        restore_frozen_fields: bool = True,
        prefer_project_frozen: bool = False,
    ) -> IdentityRecoveryResult:
        for seg in segments:
            if not seg.original_asr_text:
                seg.original_asr_text = seg.text
        if not self.segments:
            ensure_segment_ids(segments, initial_project=self.project_id if self.subtitle_path else "")
            return IdentityRecoveryResult(unmatched_indices=list(range(len(segments))))
        if not self.identity_matches(expected_media_fingerprint):
            logger.warning(
                "项目媒体指纹不匹配（保存=%s，当前=%s），跳过旧状态恢复以防串片",
                self.media_fingerprint,
                expected_media_fingerprint,
            )
            ensure_segment_ids(segments)
            return IdentityRecoveryResult(unmatched_indices=list(range(len(segments))))
        recovery = apply_recovered_identities(
            segments,
            self.anchors(),
            restore_frozen_fields=False,
        )
        if not restore_frozen_fields:
            return recovery
        for idx, anchor in recovery.matched.items():
            seg = segments[idx]
            if seg.is_reviewed_ignored:
                continue
            variants = self.segments[anchor.segment_id].get("other_translations", {})
            if (prefer_project_frozen or seg.review_status == "ignored") and seg.translation_language:
                if seg.translation_language != anchor.translation_language:
                    variant = variants.get(seg.translation_language)
                    if not variant:
                        continue
                    anchor = self._anchor(anchor.segment_id, variant)
            elif seg.translated_text and seg.translated_text != anchor.translated_text:
                # An exported subtitle can belong to a previously saved language track.
                matches = [rec for rec in variants.values() if rec.get("current_source_text") == seg.text
                           and rec.get("translated_text") == seg.translated_text]
                if len(matches) == 1:
                    anchor = self._anchor(anchor.segment_id, matches[0])
                elif prefer_project_frozen and matches:
                    raise StateConflictError("当前译文对应多个已保存的语种，请核对后再关联")
            if prefer_project_frozen and anchor.review_status == "frozen" and anchor.translated_text:
                if compute_basis_text_hash(seg.text) not in anchor.text_hashes():
                    raise StateConflictError("字幕原文与所关联项目中的定稿冲突，请核对后再关联")
                seg.text = anchor.current_source_text or seg.text
                seg.translated_text = anchor.translated_text
            anchor.restore_translation(seg)
        return recovery


    def prepare_language(self, segments: Sequence[ASRDataSeg], language: str) -> None:
        """Switch existing rows to the requested translation track before translating.

        Preserves historical translations across source edits and expresses source
        divergence explicitly via independent ``basis_status='source_changed'`` instead
        of silently clearing historical translations.
        """
        resolved_lang = self.resolved_target_language(segments)
        for seg in segments:
            if seg.is_reviewed_ignored:
                continue
            if seg.translation_language == language:
                if seg.translated_text and not seg.basis_status:
                    seg.basis_status = compute_basis_status(
                        seg.text,
                        translated_text=seg.translated_text,
                        translation_basis=seg.translation_basis,
                        basis_text_hash=seg.basis_text_hash,
                        corrected_text=seg.corrected_text,
                    )
                continue
            was_persisted = seg.segment_id in self.segments
            if seg.translation_language or (seg.translated_text and not was_persisted):
                # Keep even a freshly edited draft when the user changes language.
                self.sync_from_segments([seg], action="switch_language")
            current = self.segments.get(seg.segment_id, {})
            if current.get("translation_language") == language:
                saved = current
            else:
                saved = current.get("other_translations", {}).get(language, {})
            seg.correction_decision = "pending"
            seg.correction_decision_text = ""
            if not saved and not seg.translation_language:
                if (
                    was_persisted
                    and seg.review_status == "frozen"
                    and (seg.translated_text or "").strip()
                    and resolved_lang == language
                ):
                    # Legacy persisted frozen row whose project target language matches: preserve frozen track.
                    seg.translation_language = language
                    if not seg.basis_status:
                        seg.basis_status = compute_basis_status(
                            seg.text,
                            translated_text=seg.translated_text,
                            translation_basis=seg.translation_basis,
                            basis_text_hash=seg.basis_text_hash,
                            corrected_text=seg.corrected_text,
                        )
                    continue
                if (
                    was_persisted
                    and isinstance(current, dict)
                    and (
                        current.get("review_status") == "frozen"
                        or current.get("edit_origin") in ("user_edited", "user_requested")
                    )
                    and str(current.get("translated_text") or "").strip()
                ):
                    # Unknown-language persisted frozen/manual row: never mislabel as the new language,
                    # archive the original entry losslessly, and let the new language translate cleanly.
                    variants = dict(current.get("other_translations") or {})
                    if LEGACY_UNTAGGED_VARIANT_KEY not in variants:
                        variants[LEGACY_UNTAGGED_VARIANT_KEY] = {
                            k: v for k, v in current.items() if k != "other_translations"
                        }
                        current["other_translations"] = variants
                # Untagged legacy/external bilingual row: never skip as frozen for an unverified
                # language, but keep translated_text as fallback if translation skips/fails.
                if seg.review_status == "frozen":
                    seg.review_status = "pending"
                if seg.translated_text and not seg.basis_status:
                    seg.basis_status = compute_basis_status(
                        seg.text,
                        translated_text=seg.translated_text,
                        translation_basis=seg.translation_basis,
                        basis_text_hash=seg.basis_text_hash,
                        corrected_text=seg.corrected_text,
                    )
                continue
            if not saved:
                seg.translated_text = ""
                seg.translation_note = ""
                seg.corrected_text = ""
                seg.translation_basis = ""
                seg.basis_text = ""
                seg.basis_text_hash = ""
                seg.basis_status = ""
                seg.edit_origin = ""
                seg.review_status = "pending"
                seg.translation_language = language
                continue

            saved_src_hash = compute_basis_text_hash(saved.get("current_source_text", ""))
            saved_basis_hash = str(saved.get("basis_text_hash", "") or "")
            cur_src_hash = compute_basis_text_hash(seg.text)
            saved_basis_kind = str(saved.get("translation_basis", "") or "source")
            source_changed = bool(
                (saved_src_hash and cur_src_hash != saved_src_hash)
                or (saved_basis_kind == "source" and saved_basis_hash and cur_src_hash != saved_basis_hash)
            )

            seg.translated_text = str(saved.get("translated_text", "") or "")
            seg.translation_basis = saved_basis_kind if seg.translated_text else ""
            seg.basis_text = str(saved.get("basis_text", "") or "")
            seg.basis_text_hash = saved_basis_hash
            seg.edit_origin = str(saved.get("edit_origin", "") or "")
            seg.relisten_choice = dict(saved.get("relisten_choice") or {})
            seg.review_status = str(saved.get("review_status", "") or "pending")
            seg.row_version = int(saved.get("row_version", 0) or 0)
            seg.translation_language = language

            if not source_changed and saved.get("correction_decision") in ("accepted", "rejected"):
                seg.correction_decision = saved["correction_decision"]
                seg.correction_decision_text = str(saved.get("correction_decision_text") or "")

            if source_changed and seg.translated_text:
                # Preserve historical translation & frozen protection; express source drift explicitly.
                seg.corrected_text = ""
                seg.basis_status = BASIS_STATUS_SOURCE_CHANGED
                alert = (
                    "原文已变更，已保留历史定稿译文，请核对或手动重译"
                    if seg.review_status == "frozen"
                    else "原文已变更，已保留历史译文，请核对或按当前原文重译"
                )
                notes = [
                    line
                    for line in translation_review_note(
                        str(saved.get("translation_note", "") or ""), seg.translated_text
                    ).splitlines()
                    if line.strip()
                ]
                if alert not in notes:
                    notes.append(alert)
                seg.translation_note = "\n".join(notes)
            else:
                seg.corrected_text = str(saved.get("corrected_text", "") or "")
                seg.translation_note = translation_review_note(
                    str(saved.get("translation_note", "") or ""), seg.translated_text
                )
                seg.basis_status = str(saved.get("basis_status", "") or "") or compute_basis_status(
                    seg.text,
                    translated_text=seg.translated_text,
                    translation_basis=seg.translation_basis,
                    basis_text_hash=seg.basis_text_hash,
                    corrected_text=seg.corrected_text,
                )

    def sync_from_segments(
        self,
        segments: Sequence[ASRDataSeg],
        *,
        freeze_all: bool = False,
        action: str = "sync",
        prune_missing: bool = False,
    ) -> None:
        """Update persisted segment entries without ever overwriting immutable original_asr_text."""
        ensure_segment_ids(segments)
        now = datetime.now().isoformat(timespec="seconds")
        active_ids: Set[str] = set()
        for seg in segments:
            sid = seg.segment_id
            active_ids.add(sid)
            prev = self.segments.get(sid) if isinstance(self.segments.get(sid), dict) else {}
            orig_asr = prev.get("original_asr_text") or seg.original_asr_text or seg.text
            history = list(prev.get("revision_history") or [])
            prev_tr = prev.get("translated_text", "")
            prev_src = prev.get("current_source_text", "")
            if prev and (prev_src != seg.text or prev_tr != seg.translated_text):
                history.append(
                    {
                        "action": action,
                        "at": now,
                        "from_source": prev_src,
                        "to_source": seg.text,
                        "from_translation": prev_tr,
                        "to_translation": seg.translated_text,
                    }
                )
                history = history[-20:]

            review_status = seg.review_status or prev.get("review_status") or "pending"
            if freeze_all and review_status != "ignored" and (seg.translated_text or "").strip():
                review_status = "frozen"
                seg.review_status = "frozen"

            explicit_stale_without_basis = (
                bool((seg.translated_text or "").strip())
                and seg.basis_status in (BASIS_STATUS_SOURCE_CHANGED, BASIS_STATUS_MISMATCH)
                and not seg.basis_text
                and not seg.basis_text_hash
            )
            if explicit_stale_without_basis:
                basis_text = ""
                basis_hash = ""
                basis_kind = seg.translation_basis or (
                    "proposed_correction" if seg.corrected_text else "source"
                )
                basis_status = seg.basis_status
            else:
                basis_text = seg.basis_text or (seg.corrected_text or seg.text)
                basis_hash = seg.basis_text_hash or compute_basis_text_hash(basis_text)
                basis_kind = seg.translation_basis or (
                    "proposed_correction" if seg.corrected_text else "source"
                )
                computed_basis_status = compute_basis_status(
                    seg.text,
                    translated_text=seg.translated_text,
                    translation_basis=basis_kind,
                    basis_text_hash=basis_hash,
                    corrected_text=seg.corrected_text,
                )
                if (seg.translated_text or "").strip() and seg.basis_status in (
                    BASIS_STATUS_SOURCE_CHANGED, BASIS_STATUS_MISMATCH,
                ):
                    # A metadata save cannot validate a retained historical translation.
                    basis_status = seg.basis_status
                else:
                    basis_status = computed_basis_status

            raw_variants = prev.get("other_translations") or {}
            variants = {
                k: v for k, v in raw_variants.items()
                if str(k or "").strip()
            }
            orphan_variant = raw_variants.get("")
            if (
                isinstance(orphan_variant, dict)
                and str(orphan_variant.get("translated_text") or "").strip()
                and LEGACY_UNTAGGED_VARIANT_KEY not in variants
            ):
                variants[LEGACY_UNTAGGED_VARIANT_KEY] = dict(orphan_variant)
            previous_language = str(prev.get("translation_language") or "").strip()
            if prev and previous_language and previous_language != seg.translation_language:
                variants[previous_language] = {k: v for k, v in prev.items() if k != "other_translations"}
            elif (
                prev
                and not previous_language
                and str(prev.get("translated_text") or "").strip()
                and (
                    prev.get("review_status") == "frozen"
                    or prev.get("edit_origin") in ("user_edited", "user_requested")
                )
                and (
                    (seg.translation_language and prev.get("translated_text") != seg.translated_text)
                    or (prev.get("review_status") == "frozen" and review_status != "frozen")
                )
                and LEGACY_UNTAGGED_VARIANT_KEY not in variants
            ):
                variants[LEGACY_UNTAGGED_VARIANT_KEY] = {
                    k: v for k, v in prev.items() if k != "other_translations"
                }
            variants.pop(seg.translation_language, None)

            prev_row_version = int(prev.get("row_version", 0) or 0)
            row_changed = (
                not prev
                or prev_src != seg.text
                or prev_tr != seg.translated_text
                or str(prev.get("corrected_text", "")) != seg.corrected_text
                or str(prev.get("review_status", "")) != review_status
                or str(prev.get("basis_status", "")) != basis_status
                or previous_language != seg.translation_language
                or str(prev.get("correction_decision") or "pending") != seg.correction_decision
                or str(prev.get("correction_decision_text") or "") != seg.correction_decision_text
            )
            row_version = max(1, prev_row_version + (1 if row_changed else 0))
            row_content_hash = compute_row_content_hash(
                text=seg.text,
                corrected_text=seg.corrected_text,
                translated_text=seg.translated_text,
                review_status=review_status,
                translation_language=seg.translation_language,
            )

            seg.basis_text = basis_text
            seg.basis_text_hash = basis_hash
            seg.basis_status = basis_status
            seg.translation_basis = basis_kind
            seg.review_status = review_status
            seg.row_version = row_version
            self.segments[sid] = {
                "other_translations": variants,
                "translation_language": seg.translation_language,
                "segment_id": sid,
                "start_ms": int(seg.start_time),
                "end_ms": int(seg.end_time),
                "original_asr_text": orig_asr,
                "current_source_text": seg.text,
                "translated_text": seg.translated_text,
                "corrected_text": seg.corrected_text,
                "translation_note": seg.translation_note,
                "translation_basis": basis_kind,
                "basis_text": basis_text,
                "basis_text_hash": basis_hash,
                "basis_status": basis_status,
                "row_version": row_version,
                "row_content_hash": row_content_hash,
                "edit_origin": seg.edit_origin or prev.get("edit_origin") or "llm",
                **({"relisten_choice": seg.relisten_choice} if seg.relisten_choice.get("text") == seg.text else {}),
                "review_status": review_status,
                "correction_decision": seg.correction_decision,
                "correction_decision_text": seg.correction_decision_text,
                "source_gap_id": seg.source_gap_id or prev.get("source_gap_id", ""),
                "timing_origin": seg.timing_origin or prev.get("timing_origin", ""),
                "source_word_ids": seg.source_word_ids or prev.get("source_word_ids", []),
                "updated_at": now,
                "revision_history": history,
            }
        if prune_missing and active_ids:
            stale_ids = [
                sid
                for sid, rec in self.segments.items()
                if sid not in active_ids
                and (
                    freeze_all
                    or (
                        isinstance(rec, dict)
                        and rec.get("review_status") != "frozen"
                        and rec.get("edit_origin") not in ("user_edited", "user_requested")
                    )
                )
            ]
            if stale_ids:
                for sid in stale_ids:
                    removed = self.segments.pop(sid, None)
                    if isinstance(removed, dict):
                        self.deleted_segments.append(
                            {
                                "segment_id": sid,
                                "start_ms": int(removed.get("start_ms", 0) or 0),
                                "end_ms": int(removed.get("end_ms", 0) or 0),
                                "original_asr_text": str(removed.get("original_asr_text") or ""),
                                "current_source_text": str(removed.get("current_source_text") or ""),
                                "action": action,
                                "deleted_at": now,
                            }
                        )
                self.deleted_segments = self.deleted_segments[-200:]
                logger.info(
                    "状态保存移除片段 project=%s action=%s count=%d sample_ids=%s",
                    self.project_id,
                    action,
                    len(stale_ids),
                    stale_ids[:10],
                )

    @contextmanager
    def saving(
        self,
        path: Path,
        *,
        force: bool = False,
        on_saved: Optional[Callable[[], None]] = None,
        on_rollback: Optional[Callable[[], None]] = None,
    ):
        """Commit state and run any publication or rollback hooks under the project lock."""
        with project_file_lock(path):
            disk, from_backup = _read_json_with_backup(path)
            if disk is None and (path.exists() or Path(str(path) + ".bak").exists()):
                raise StateConflictError(f"项目状态及备份均无法读取：{path}")
            revision = int(disk["state_revision"]) if disk and "state_revision" in disk else 0
            if not force and revision != self.state_revision:
                raise StateConflictError(f"项目已被其他窗口修改，请重新打开并核对后保存：{path}")
            try:
                yield
                payload = self.to_dict()
                payload["state_revision"] = revision + 1
                atomic_write_json(path, payload, keep_backup=not from_backup)
            except BaseException:
                if on_rollback is not None:
                    on_rollback()
                raise
            self.state_revision = revision + 1
            logger.info(
                "保存项目状态 project=%s rev=%d segments=%d path=%s",
                self.project_id,
                self.state_revision,
                len(self.segments),
                path,
            )
            if on_saved is not None:
                on_saved()

    def save(self, path: Path, *, force: bool = False) -> None:
        with self.saving(path, force=force):
            pass

    @classmethod
    def load(
        cls,
        subtitle_path: Optional[str],
        video_path: Optional[str] = None,
    ) -> Tuple["ProjectTranslationState", Path]:
        path, project_id, label, media_fp = project_state_path(subtitle_path, video_path)
        fast_v2 = compute_fast_media_fingerprint_v2(video_path) if video_path else ""
        data, from_backup = _read_json_with_backup(path)
        if data is not None:
            state = cls.from_dict(data, recovered_from_backup=from_backup)
            if (state.project_id and state.project_id != project_id) or not state.identity_matches(
                media_fp, expected_fast_v2=fast_v2
            ):
                raise StateConflictError(f"字幕与保存的项目身份不一致，请核对关联媒体：{path}")
            if not state.project_id:
                state.project_id = project_id
            if not state.project_label:
                state.project_label = label
            if media_fp and not state.media_fingerprint:
                state.media_fingerprint = media_fp
            if fast_v2 and not state.fast_media_fingerprint_v2:
                state.fast_media_fingerprint_v2 = fast_v2
            return state, path
        return (
            cls(
                project_id=project_id,
                project_label=label,
                media_fingerprint=media_fp,
                fast_media_fingerprint_v2=fast_v2,
                subtitle_path=str(subtitle_path or ""),
            ),
            path,
        )


def _restore_srt_orientation(data: ASRData, state: ProjectTranslationState) -> bool:
    """Use saved bilingual rows as direction evidence when opening an SRT without a layout override."""
    pairs = set()
    for rec in state.segments.values():
        if not isinstance(rec, dict):
            continue
        for variant in (rec, *rec.get("other_translations", {}).values()):
            source, translation = variant.get("current_source_text"), variant.get("translated_text")
            if source and translation and source != translation:
                pairs.add((rec.get("start_ms"), rec.get("end_ms"), source, translation))
    forward = reverse = False
    for seg in data.segments:
        if seg.translated_text and seg.review_status != "ignored":
            start, end = seg.start_time, seg.end_time
            forward |= (start, end, seg.text, seg.translated_text) in pairs
            reverse |= (start, end, seg.translated_text, seg.text) in pairs
    if reverse and not forward:
        for seg in data.segments:
            if seg.translated_text and seg.review_status != "ignored":
                seg.text, seg.translated_text = seg.translated_text, seg.text
        return True
    return False


def _legacy_reviewed_output(source: Path, video_path, state: ProjectTranslationState, raw: ASRData):
    """Recover old projects only when a linked final file matches the whole frozen set."""
    frozen = {sid for sid, rec in state.segments.items() if rec.get("review_status") == "frozen"}
    if not frozen or not frozen.issubset({seg.segment_id for seg in raw.segments}):
        return
    stem = source.with_name(source.name[:-len(".raw.srt")])
    locations = [stem.parent / f"{stem.name}{ext}" for ext in (".srt", ".ass")]
    if video_path:
        locations.insert(0, Path(video_path).with_suffix(".srt"))
    for output in dict.fromkeys(locations):
        if not output.is_file() or Path(resolve_project_source(str(output), video_path)).resolve() != source.resolve():
            continue
        try:
            data = ASRData.from_subtitle_file(output)
        except (OSError, ValueError):
            continue
        if output.suffix.lower() == ".srt":
            _restore_srt_orientation(data, state)
        active = [(seg.start_time, seg.end_time, seg.text, seg.translated_text) for seg in data.segments]
        frozen_rows = ((sid, state.segments[sid]) for sid in frozen)
        saved = {
            (rec["start_ms"], rec["end_ms"], rec["current_source_text"], rec["translated_text"]): sid
            for sid, rec in frozen_rows
        }
        if set(active) == saved.keys() and len(active) == len(frozen) == len(saved):
            ignored = [seg.segment_id for seg in raw.segments if seg.review_status == "ignored"]
            work_copy = bool(video_path and output.parent.resolve() != Path(video_path).resolve().parent)
            state.record_reviewed_subtitle(source, output, [saved[key] for key in active] + ignored, draft=work_copy)
            return


def _read_reviewed_rows(source: Path, state: ProjectTranslationState) -> Optional[ASRData]:
    record = state.reviewed_subtitle
    ids = record.get("segment_ids")
    if not isinstance(ids, list) or any(not isinstance(sid, str) or sid not in state.segments for sid in ids):
        return None
    if hashlib.sha256(source.read_bytes()).hexdigest() != record.get("source_sha256"):
        return None
    rows = []
    fields = ("corrected_text", "translation_note", "original_asr_text", "source_gap_id", "translation_basis",
              "basis_text", "basis_text_hash", "basis_status", "edit_origin", "review_status",
              "translation_language", "row_version", "timing_origin", "source_word_ids", "relisten_choice",
              "correction_decision", "correction_decision_text")
    for sid in ids:
        rec = state.segments[sid]
        rows.append(ASRDataSeg(
            rec["current_source_text"], rec["start_ms"], rec["end_ms"], rec["translated_text"],
            segment_id=sid, **{field: rec[field] for field in fields if field in rec},
        ))
    return ASRData(rows)


def load_review_subtitle(file_path, layout=None, *, video_path=None, include_source_layout=False, restore_reviewed=True):
    """Read the subtitle, gap sidecar, and saved revision under the same project lock."""
    from app.core.bk_asr.gap_review import is_saved_empty_subtitle, load_gap_store, restore_segment_links, sync_gap_records
    from app.core.subtitle_processor.subtitle_cleaner import recheck_ignored_cues

    path, _, _, _ = project_state_path(str(file_path), video_path)
    with project_file_lock(path):
        state, loaded_path = ProjectTranslationState.load(str(file_path), video_path)
        if loaded_path != path:
            raise StateConflictError("项目关联发生变化，请重新打开字幕")
        source = Path(file_path)
        is_raw = source.name.casefold().endswith(".raw.srt")
        data = ASRData.from_subtitle_file(file_path, layout=layout, include_ignored=True)
        store = load_gap_store(file_path)
        if not data.segments and not is_saved_empty_subtitle(file_path, store):
            raise ValueError("字幕文件中没有有效字幕")
        swapped = layout is None and not is_raw and source.suffix.casefold() == ".srt" and _restore_srt_orientation(data, state)
        detected_layout = data.file_layout if getattr(data, "file_layout", None) in ("原文在上", "译文在上") else None
        source_layout = (layout or detected_layout or ("译文在上" if swapped else "原文在上")) if any(
            (seg.translated_text or "").strip() for seg in data.segments
        ) else "仅原文"
        restore_segment_links(data.segments, store)
        state.restore_into_segments(data.segments)
        recheck_ignored_cues(data.segments)
        if restore_reviewed:
            if is_raw and not state.reviewed_subtitle:
                _legacy_reviewed_output(source, video_path, state, data)
            reviewed = _read_reviewed_rows(source, state)
            if reviewed is not None:
                data = reviewed
                output = state.reviewed_output_for(source)
                if output is not None:
                    store = load_gap_store(output)
    result = data, sync_gap_records(store["records"], data.segments), state, path
    if include_source_layout:
        return (*result, source_layout)
    return result
