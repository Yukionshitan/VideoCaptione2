import hashlib
import json
import logging
import os
import tempfile
import threading
import zlib
from typing import Optional, Union

from app.config import CACHE_PATH
from app.core.storage.cache_manager import CacheManager

from .asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_UNKNOWN
from .asr_evidence import (
    ASREvidenceTrack,
    build_from_segments,
    compute_config_hash,
)
from .segmentation_router import (
    SegmentationRoutingOutcome,
    apply_segmentation_backend,
    normalize_segmentation_backend,
)
from app.core.entities import SEGMENTATION_BACKEND_LEGACY
from app.core.utils.cancellation import check_cancelled


class BaseASR:
    requires_audio_bytes = True
    SUPPORTED_SOUND_FORMAT = ["flac", "m4a", "mp3", "wav"]
    _lock = threading.Lock()

    def __init__(
        self,
        audio_path: Optional[Union[str, bytes]] = None,
        use_cache: bool = False,
        need_word_time_stamp: bool = False,
        segmentation_backend: str = SEGMENTATION_BACKEND_LEGACY,
    ):
        self.audio_path = audio_path
        self.file_binary = None
        self.use_cache = use_cache
        self.audio_sha256 = ""
        self.segmentation_backend = normalize_segmentation_backend(segmentation_backend)
        self.last_evidence_track: Optional[ASREvidenceTrack] = None
        self.last_segmentation_outcome: Optional[SegmentationRoutingOutcome] = None
        self._set_data()
        self.cache_manager = CacheManager(str(CACHE_PATH))

    def _set_data(self):
        if isinstance(self.audio_path, bytes):
            self.file_binary = self.audio_path
        else:
            ext = self.audio_path.split(".")[-1].lower()
            assert (
                ext in self.SUPPORTED_SOUND_FORMAT
            ), f"Unsupported sound format: {ext}"
            assert os.path.exists(self.audio_path), f"File not found: {self.audio_path}"
            with open(self.audio_path, "rb") as f:
                if not self.requires_audio_bytes:
                    checksum = 0
                    sha = hashlib.sha256()
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        check_cancelled()
                        checksum = zlib.crc32(block, checksum)
                        sha.update(block)
                    self.crc32_hex = format(checksum & 0xFFFFFFFF, "08x")
                    self.audio_sha256 = sha.hexdigest()
                    return
                self.file_binary = f.read()
        crc32_value = zlib.crc32(self.file_binary) & 0xFFFFFFFF
        self.crc32_hex = format(crc32_value, "08x")
        self.audio_sha256 = hashlib.sha256(self.file_binary).hexdigest()

    def _config_hash(self) -> str:
        return compute_config_hash({"asr_type": self.__class__.__name__, "cache_key": self._get_key()})

    def _build_evidence_track(self, resp_data, segments: list[ASRDataSeg]) -> ASREvidenceTrack:
        return build_from_segments(
            segments=segments,
            timing_origin=TIMING_ORIGIN_UNKNOWN,
            audio_sha256=self.audio_sha256,
            audio_crc32=self.crc32_hex,
            config_hash=self._config_hash(),
            cache_key=self._get_key(),
            asr_engine=self.__class__.__name__,
            model_name=str(getattr(self, "model_path", "") or getattr(self, "model", "")),
            language=str(getattr(self, "language", "") or ""),
        )

    def _load_cached_evidence(self, cache_key: str) -> Optional[ASREvidenceTrack]:
        getter = getattr(self.cache_manager, "get_asr_evidence", None)
        if not callable(getter):
            return None
        payload = getter(cache_key, self.__class__.__name__)
        if not isinstance(payload, dict):
            return None
        if not payload.get("asr_run_id"):
            raise ValueError("Cached ASR evidence has no run ID")
        return ASREvidenceTrack.from_dict(payload, recovered_from_cache=True)

    def _save_cached_evidence(self, cache_key: str, track: ASREvidenceTrack) -> None:
        setter = getattr(self.cache_manager, "set_asr_evidence", None)
        if not callable(setter):
            return
        setter(
            cache_key,
            self.__class__.__name__,
            track.to_dict(),
            audio_sha256=track.audio_sha256,
            config_hash=track.config_hash,
            evidence_schema_version=track.evidence_schema_version,
        )

    def _apply_segmentation_projection(
        self,
        track: ASREvidenceTrack,
        raw_segments: list[ASRDataSeg],
    ) -> tuple[list[ASRDataSeg], ASREvidenceTrack]:
        segments, projected_track, outcome = apply_segmentation_backend(
            track,
            raw_segments,
            requested_backend=self.segmentation_backend,
            max_chars=int(getattr(self, "max_line_width", 30) or 30),
            need_word_time_stamp=bool(getattr(self, "need_word_time_stamp", False)),
            project_legacy_words=bool(getattr(self, "shared_split_input", False)),
        )
        self.last_segmentation_outcome = outcome
        self.last_evidence_track = projected_track
        return segments, projected_track

    def _restore_cached_data(self, cache_key: str) -> Optional[ASRData]:
        return self._read_cache_entry(cache_key, self._config_hash())

    def _read_cache_entry(
        self, cache_key: str, config_hash: str, *, require_word_evidence: bool = False,
    ) -> Optional[ASRData]:
        response = self.cache_manager.get_asr_result(cache_key, self.__class__.__name__)
        if response is None:
            return None
        try:
            track = self._load_cached_evidence(cache_key)
            segments = self._make_segments(response)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

        if track is not None:
            if (track.audio_sha256 != self.audio_sha256 or track.config_hash != config_hash
                    or track.cache_key != cache_key or not track.subtitle_projection.matches_segments(segments)):
                return None
            # The transcript and its identity match. Damaged word timings may only
            # supply plain subtitle text, never acoustic evidence.
            if not track.validate_cache_match():
                track = None
        if require_word_evidence and (track is None or not track.is_reliable_word_timing()):
            return None
        if track is None:
            track = build_from_segments(
                segments=segments,
                timing_origin=TIMING_ORIGIN_UNKNOWN,
                legacy_cache_degraded=True,
                recovered_from_cache=True,
                audio_sha256=self.audio_sha256,
                audio_crc32=self.crc32_hex,
                config_hash=config_hash,
                cache_key=cache_key,
                asr_engine=self.__class__.__name__,
                model_name=str(getattr(self, "model_path", "") or getattr(self, "model", "")),
                language=str(getattr(self, "language", "") or ""),
            )
        segments, projected = self._apply_segmentation_projection(track, segments)
        return ASRData(segments, evidence_track=projected, timing_origin=projected.timing_origin)

    def run(self, callback=None, **kwargs) -> ASRData:
        check_cancelled()
        self.last_segmentation_outcome = None
        if self.use_cache:
            cached = self._restore_cached_data(self._get_key())
            if cached is not None:
                return cached

        self.last_evidence_track = None
        resp_data = self._run(callback, **kwargs)
        check_cancelled()

        raw_segments = self._make_segments(resp_data)
        raw_track = self.last_evidence_track or self._build_evidence_track(resp_data, raw_segments)
        raw_track.apply_to_segments(raw_segments)

        # Persist raw ASR evidence BEFORE applying any experimental segmentation projection so
        # toggling `legacy` <-> `dp_experimental` reuses cached raw ASR without GPU re-execution.
        if self.use_cache and self._can_cache_result():
            # A fallback decoder may produce a different identity from the initial lookup.
            cache_key = raw_track.cache_key
            try:
                self.cache_manager.set_asr_result(
                    cache_key, self.__class__.__name__, resp_data
                )
            except Exception as exc:
                logging.getLogger(__name__).warning("Failed to persist ASR cache: %s", exc)
            self._save_cached_evidence(cache_key, raw_track)

        segments, projected_track = self._apply_segmentation_projection(raw_track, raw_segments)
        return ASRData(
            segments,
            evidence_track=projected_track,
            timing_origin=projected_track.timing_origin,
        )

    def _can_cache_result(self):
        return True

    def _get_key(self):
        """获取缓存key"""
        return self.crc32_hex

    def _make_segments(self, resp_data: dict) -> list[ASRDataSeg]:
        """将响应数据转换为ASRDataSeg列表"""
        raise NotImplementedError(
            "_make_segments method must be implemented in subclass"
        )

    def _run(self, callback=None, **kwargs) -> dict:
        """运行ASR服务并返回响应数据"""
        raise NotImplementedError("_run method must be implemented in subclass")
