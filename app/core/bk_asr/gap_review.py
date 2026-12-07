"""Find sustained speech in uncovered portions of a mono 16 kHz PCM track."""
from array import array
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import uuid
import wave

from .asr_data import ASRDataSeg
from app.core.utils.cancellation import check_cancelled

MIN_SPEECH_MS = 360
DEFAULT_VAD_AGGRESSIVENESS = 3
DEFAULT_VAD_HANGOVER_MS = 420
DETECTOR_VERSION = "gap-vad-v2"
GAP_STORE_SCHEMA_VERSION = 1


@dataclass
class GapRegion:
    """Persistent identity and provenance for an uncovered speech interval."""
    start_ms: int
    end_ms: int
    gap_id: str = ""
    audio_hash: str = ""
    audio_track: str = "original"
    detector_version: str = DETECTOR_VERSION
    resolution: str = "pending"
    linked_segment_id: str = ""
    match_status: str = "new"
    parent_gap_id: str = ""
    merged_from_gap_ids: List[str] = field(default_factory=list)
    track_bounds: Dict[str, List[List[int]]] = field(default_factory=dict)

    @property
    def span(self) -> Tuple[int, int]:
        return (self.start_ms, self.end_ms)

    def to_dict(self) -> dict:
        return {
            "gap_id": self.gap_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "audio_hash": self.audio_hash,
            "audio_track": self.audio_track,
            "detector_version": self.detector_version,
            "resolution": self.resolution,
            "linked_segment_id": self.linked_segment_id,
            "match_status": self.match_status,
            "parent_gap_id": self.parent_gap_id,
            "merged_from_gap_ids": list(self.merged_from_gap_ids),
            "track_bounds": self.track_bounds,
        }


def new_gap_id() -> str:
    return f"gap-{uuid.uuid4()}"


def new_segment_id() -> str:
    return f"seg-{uuid.uuid4()}"


def audio_sha256(wav_path) -> str:
    hasher = hashlib.sha256()
    with open(str(wav_path), "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _region_rms_db(audio, start: int, end: int) -> float:
    if end <= start:
        return -99.0
    audio.setpos(start * 16)
    pcm = array("h")
    pcm.frombytes(audio.readframes((end - start) * 16))
    if sys.byteorder != "little":
        pcm.byteswap()
    if not pcm:
        return -99.0
    mean_sq = sum(x * x for x in pcm) / len(pcm)
    if mean_sq <= 0:
        return -99.0
    return 20.0 * math.log10(math.sqrt(mean_sq) / 32768.0)


def _speech_in_gap(
    audio,
    start: int,
    end: int,
    *,
    aggressiveness: int = DEFAULT_VAD_AGGRESSIVENESS,
    min_speech_ms: int = MIN_SPEECH_MS,
    hangover_ms: int = DEFAULT_VAD_HANGOVER_MS,
):
    import webrtcvad

    detector = webrtcvad.Vad(aggressiveness)
    audio.setpos(start * 16)
    first = last = None
    voiced_ms = 0
    for position in range(start, end - 29, 30):
        check_cancelled()
        frame = audio.readframes(480)
        if len(frame) != 960:
            break
        if detector.is_speech(frame, 16000):
            if first is None:
                first = position
            last = position + 30
            voiced_ms += 30
        if first is None:
            continue
        if position - last >= hangover_ms or position + 60 > end or last - first >= 18000:
            if voiced_ms >= min_speech_ms:
                yield first, last
            first = last = None
            voiced_ms = 0


def find_speech_gaps(
    wav_path,
    subtitles,
    *,
    aggressiveness: int = DEFAULT_VAD_AGGRESSIVENESS,
    min_speech_ms: int = MIN_SPEECH_MS,
    min_rms_db: Optional[float] = None,
) -> List[Tuple[int, int]]:
    with wave.open(str(wav_path), "rb") as audio:
        if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1):
            raise ValueError("漏句检查需要 16 kHz 单声道 PCM 音频")
        duration = audio.getnframes() // 16
        cursor = 0
        regions: List[Tuple[int, int]] = []
        for cue in sorted(subtitles, key=lambda cue: cue.start_time):
            check_cancelled()
            if cue.end_time <= cue.start_time:
                continue
            start = min(cue.start_time, duration)
            if start - cursor >= min_speech_ms:
                regions.extend(
                    _speech_in_gap(
                        audio,
                        cursor,
                        start,
                        aggressiveness=aggressiveness,
                        min_speech_ms=min_speech_ms,
                    )
                )
            cursor = max(cursor, cue.end_time)
        if duration - cursor >= min_speech_ms:
            regions.extend(
                _speech_in_gap(
                    audio,
                    cursor,
                    duration,
                    aggressiveness=aggressiveness,
                    min_speech_ms=min_speech_ms,
                )
            )
        if min_rms_db is not None:
            regions = [
                (start, end)
                for start, end in regions
                if _region_rms_db(audio, start, end) >= min_rms_db
            ]
        return regions


def _crosses_subtitle(left_ms: int, right_ms: int, subtitle_intervals: Sequence[Tuple[int, int]]) -> bool:
    if right_ms <= left_ms:
        return False
    for sub_start, sub_end in subtitle_intervals:
        if sub_end <= left_ms:
            continue
        if sub_start >= right_ms:
            break
        return True
    return False


def merge_track_gaps(
    orig_regions: Sequence[Tuple[int, int]],
    mdx_regions: Sequence[Tuple[int, int]],
    *,
    gap_tolerance_ms: int = 250,
    subtitles: Optional[Sequence[ASRDataSeg]] = None,
    detector_version: str = DETECTOR_VERSION,
) -> List[GapRegion]:
    """Union original-mix and MDX-vocal VAD intervals with overlap deduplication."""
    subtitle_intervals = sorted(
        (cue.start_time, cue.end_time)
        for cue in (subtitles or ())
        if cue.end_time > cue.start_time
    )
    tagged: List[Tuple[int, int, str]] = []
    for start, end in orig_regions:
        if end > start:
            tagged.append((int(start), int(end), "original"))
    for start, end in mdx_regions:
        if end > start:
            tagged.append((int(start), int(end), "mdx"))
    tagged.sort(key=lambda item: (item[0], item[1], item[2]))

    clusters: List[dict] = []
    for start, end, track in tagged:
        if not clusters:
            clusters.append(
                {
                    "start": start,
                    "end": end,
                    "tracks": {track},
                    "bounds": {track: [[start, end]]},
                }
            )
            continue
        prev = clusters[-1]
        direct_overlap = start <= prev["end"]
        near_cross_track = (
            not direct_overlap
            and track not in prev["tracks"]
            and (start - prev["end"]) <= gap_tolerance_ms
            and (max(prev["end"], end) - prev["start"]) <= 18000
            and not _crosses_subtitle(prev["end"], start, subtitle_intervals)
        )
        if direct_overlap or near_cross_track:
            prev["end"] = max(prev["end"], end)
            prev["tracks"].add(track)
            prev["bounds"].setdefault(track, []).append([start, end])
        else:
            clusters.append(
                {
                    "start": start,
                    "end": end,
                    "tracks": {track},
                    "bounds": {track: [[start, end]]},
                }
            )

    merged: List[GapRegion] = []
    for item in clusters:
        tracks = item["tracks"]
        audio_track = "both" if len(tracks) > 1 else next(iter(tracks))
        merged.append(
            GapRegion(
                start_ms=item["start"],
                end_ms=item["end"],
                audio_track=audio_track,
                detector_version=detector_version,
                track_bounds=item["bounds"],
            )
        )
    return merged


def _interval_overlap_metrics(a_start: int, a_end: int, b_start: int, b_end: int) -> Tuple[float, float]:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0, 0.0
    len_a = max(1, a_end - a_start)
    len_b = max(1, b_end - b_start)
    union = max(1, len_a + len_b - inter)
    return inter / min(len_a, len_b), inter / union


def _extract_record_fields(record) -> dict:
    if isinstance(record, dict):
        start_ms = record.get("start_ms", record.get("start_time", 0))
        end_ms = record.get("end_ms", record.get("end_time", 0))
        return {
            "gap_id": record.get("gap_id", "") or "",
            "start_ms": int(start_ms),
            "end_ms": int(end_ms),
            "audio_hash": record.get("audio_hash", "") or "",
            "resolution": record.get("resolution", "pending") or "pending",
            "linked_segment_id": record.get("linked_segment_id", "") or "",
        }
    return {
        "gap_id": getattr(record, "gap_id", "") or getattr(record, "source_gap_id", "") or "",
        "start_ms": int(getattr(record, "start_ms", getattr(record, "start_time", 0))),
        "end_ms": int(getattr(record, "end_ms", getattr(record, "end_time", 0))),
        "audio_hash": getattr(record, "audio_hash", "") or "",
        "resolution": getattr(record, "resolution", "pending") or "pending",
        "linked_segment_id": getattr(record, "linked_segment_id", "") or "",
    }


def _is_reviewed_record(rec: dict) -> bool:
    return bool(rec.get("linked_segment_id") or (rec.get("resolution") not in ("", "pending")))


def assign_gap_ids(
    regions: Sequence[Union[Tuple[int, int], GapRegion]],
    *,
    audio_hash: str = "",
    audio_track: str = "original",
    detector_version: str = DETECTOR_VERSION,
    previous_records: Optional[Iterable] = None,
    min_overlap_ratio: float = 0.50,
    min_iou: float = 0.35,
) -> List[GapRegion]:
    """Attach persistent UUID gap_ids with strict 1-to-1 uniqueness and split/merge conflict tracking."""
    normalized: List[GapRegion] = []
    for item in regions:
        if isinstance(item, GapRegion):
            region = GapRegion(
                start_ms=int(item.start_ms),
                end_ms=int(item.end_ms),
                gap_id=item.gap_id,
                audio_hash=item.audio_hash or audio_hash,
                audio_track=item.audio_track or audio_track,
                detector_version=item.detector_version or detector_version,
                resolution=item.resolution or "pending",
                linked_segment_id=item.linked_segment_id or "",
                match_status=item.match_status or ("preserved" if item.gap_id else "new"),
                parent_gap_id=item.parent_gap_id or "",
                merged_from_gap_ids=list(item.merged_from_gap_ids),
                track_bounds={k: [list(b) for b in v] for k, v in item.track_bounds.items()},
            )
        else:
            start, end = item
            region = GapRegion(
                start_ms=int(start),
                end_ms=int(end),
                audio_hash=audio_hash,
                audio_track=audio_track,
                detector_version=detector_version,
                track_bounds={audio_track: [[int(start), int(end)]]},
            )
        normalized.append(region)

    prev_list: List[dict] = []
    seen_prev_ids = set()
    reserved_ids = {region.gap_id for region in normalized if region.gap_id}
    for raw in previous_records or ():
        rec = _extract_record_fields(raw)
        if not rec["gap_id"] or rec["end_ms"] <= rec["start_ms"]:
            continue
        if rec["gap_id"] in seen_prev_ids or rec["gap_id"] in reserved_ids:
            continue
        if audio_hash and rec["audio_hash"] and rec["audio_hash"] != audio_hash:
            continue
        seen_prev_ids.add(rec["gap_id"])
        signals = raw.get("signals", {}) if isinstance(raw, dict) else getattr(raw, "signals", {})
        rec["stub"] = signals.get("stub")
        bounds = signals.get("detector_span")
        if not bounds:  # Older review files already recorded the contributing VAD intervals.
            spans = [span for track in signals.get("track_bounds", {}).values() for span in track]
            bounds = (min(s for s, _ in spans), max(e for _, e in spans)) if spans else None
        rec["detector_span"] = bounds or (rec["start_ms"], rec["end_ms"])
        prev_list.append(rec)

    prevs_by_r: Dict[int, List[Tuple[int, float, float]]] = {}
    regions_by_p: Dict[int, List[Tuple[int, float, float]]] = {}
    for r_idx, region in enumerate(normalized):
        if region.gap_id:
            continue
        main_edges = []
        stub_edges = []
        for p_idx, prev in enumerate(prev_list):
            # A trimmed candidate cannot give its identity to a neighbouring empty stub.
            if min(region.end_ms, prev["end_ms"]) <= max(region.start_ms, prev["start_ms"]):
                continue
            overlap_min, iou = _interval_overlap_metrics(
                region.start_ms, region.end_ms, *prev["detector_span"]
            )
            if overlap_min >= min_overlap_ratio or iou >= min_iou:
                (stub_edges if prev["stub"] else main_edges).append((p_idx, iou, overlap_min))
        for p_idx, iou, overlap_min in main_edges or stub_edges:
            prevs_by_r.setdefault(r_idx, []).append((p_idx, iou, overlap_min))
            regions_by_p.setdefault(p_idx, []).append((r_idx, iou, overlap_min))

    matched_regions = set()
    matched_prevs = set()

    def _inherit(region: GapRegion, prev: dict, status: str) -> None:
        region.gap_id = prev["gap_id"]
        region.match_status = status
        if region.resolution == "pending" and prev["resolution"] != "pending":
            region.resolution = prev["resolution"]
        if not region.linked_segment_id and prev["linked_segment_id"]:
            region.linked_segment_id = prev["linked_segment_id"]

    # Phase 1: Clean 1-to-1 matches (zero ambiguity).
    for r_idx, edges in list(prevs_by_r.items()):
        if len(edges) != 1:
            continue
        p_idx, _iou, _ov = edges[0]
        if len(regions_by_p.get(p_idx, ())) != 1:
            continue
        _inherit(normalized[r_idx], prev_list[p_idx], "exact_1to1")
        matched_regions.add(r_idx)
        matched_prevs.add(p_idx)

    # Phase 2: Many-to-1 MERGES (one new region swallows >= 2 old records).
    for r_idx, edges in sorted(prevs_by_r.items()):
        if r_idx in matched_regions:
            continue
        avail = [(p_idx, iou, ov) for p_idx, iou, ov in edges if p_idx not in matched_prevs]
        if len(avail) < 2:
            continue
        avail.sort(
            key=lambda item: (
                1 if _is_reviewed_record(prev_list[item[0]]) else 0,
                item[1],
                item[2],
            ),
            reverse=True,
        )
        reviewed_count = sum(1 for p_idx, _, _ in avail if _is_reviewed_record(prev_list[p_idx]))
        best_p = avail[0][0]
        region = normalized[r_idx]
        region.merged_from_gap_ids = [prev_list[p_idx]["gap_id"] for p_idx, _, _ in avail]
        status = "merge_conflict" if reviewed_count >= 2 else "merged"
        _inherit(region, prev_list[best_p], status)
        matched_regions.add(r_idx)
        for p_idx, _, _ in avail:
            matched_prevs.add(p_idx)

    # Phase 3: 1-to-Many SPLITS (one old record splits into >= 2 new regions) and leftover 1-to-1 edges.
    for p_idx, edges in sorted(regions_by_p.items()):
        if p_idx in matched_prevs:
            continue
        avail = [(r_idx, iou, ov) for r_idx, iou, ov in edges if r_idx not in matched_regions]
        if not avail:
            continue
        avail.sort(key=lambda item: (item[1], item[2]), reverse=True)
        prev = prev_list[p_idx]
        best_r = avail[0][0]
        if len(avail) == 1:
            _inherit(normalized[best_r], prev, "exact_1to1")
            matched_regions.add(best_r)
            matched_prevs.add(p_idx)
        else:
            # Strict 1-to-1 ID ownership: only best-overlapping child inherits gap_id & reviewed state.
            _inherit(normalized[best_r], prev, "split_primary")
            matched_regions.add(best_r)
            matched_prevs.add(p_idx)
            for sib_r, _, _ in avail[1:]:
                sibling = normalized[sib_r]
                sibling.gap_id = new_gap_id()
                sibling.parent_gap_id = prev["gap_id"]
                sibling.match_status = "split_sibling"
                sibling.resolution = "pending"
                sibling.linked_segment_id = ""
                matched_regions.add(sib_r)

    # Phase 4: Unmatched new gaps get fresh UUIDs.
    used_ids = {r.gap_id for r in normalized if r.gap_id}
    for region in normalized:
        if not region.gap_id:
            gid = new_gap_id()
            while gid in used_ids:
                gid = new_gap_id()
            region.gap_id = gid
            region.match_status = "new"
            used_ids.add(gid)
    return normalized


def find_dual_track_speech_gaps(
    orig_wav,
    mdx_wav,
    subtitles,
    *,
    orig_aggressiveness: int = 3,
    mdx_aggressiveness: int = 2,
    mdx_min_rms_db: float = -45.0,
    min_speech_ms: int = MIN_SPEECH_MS,
    gap_tolerance_ms: int = 250,
    previous_records: Optional[Iterable] = None,
) -> Tuple[List[GapRegion], dict]:
    """Run recall-first VAD on both original mix and MDX vocals, deduplicate, and assign gap_ids."""
    t0 = time.perf_counter()
    orig_regions = find_speech_gaps(
        orig_wav,
        subtitles,
        aggressiveness=orig_aggressiveness,
        min_speech_ms=min_speech_ms,
    )
    t1 = time.perf_counter()
    mdx_regions = find_speech_gaps(
        mdx_wav,
        subtitles,
        aggressiveness=mdx_aggressiveness,
        min_speech_ms=min_speech_ms,
        min_rms_db=mdx_min_rms_db,
    )
    t2 = time.perf_counter()
    merged = merge_track_gaps(
        orig_regions,
        mdx_regions,
        gap_tolerance_ms=gap_tolerance_ms,
        subtitles=subtitles,
        detector_version=DETECTOR_VERSION,
    )
    assigned = assign_gap_ids(
        merged,
        audio_hash=audio_sha256(orig_wav),
        detector_version=DETECTOR_VERSION,
        previous_records=previous_records,
    )
    t3 = time.perf_counter()
    track_counts = {"both": 0, "original": 0, "mdx": 0}
    for region in assigned:
        track_counts[region.audio_track] = track_counts.get(region.audio_track, 0) + 1
    stats = {
        "detector_version": DETECTOR_VERSION,
        "orig_aggressiveness": orig_aggressiveness,
        "mdx_aggressiveness": mdx_aggressiveness,
        "mdx_min_rms_db": mdx_min_rms_db,
        "orig_region_count": len(orig_regions),
        "mdx_region_count": len(mdx_regions),
        "merged_region_count": len(assigned),
        "track_counts": track_counts,
        "orig_vad_seconds": round(t1 - t0, 4),
        "mdx_vad_seconds": round(t2 - t1, 4),
        "total_vad_seconds": round(t3 - t0, 4),
    }
    return assigned, stats


def sync_gap_records(records: Sequence[dict], subtitles: Sequence[ASRDataSeg]) -> List[dict]:
    """Synchronize gap review records against current subtitles by stable source_gap_id."""
    by_gap_id: Dict[str, ASRDataSeg] = {}
    for seg in subtitles:
        raw_gap_id = str(getattr(seg, "source_gap_id", "") or "")
        for source_gap_id in (part.strip() for part in raw_gap_id.split(",") if part.strip()):
            by_gap_id[source_gap_id] = seg

    synced: List[dict] = []
    for raw in records:
        rec = dict(raw) if isinstance(raw, dict) else raw.to_record()
        gap_id = rec.get("gap_id", "")
        matched_seg = by_gap_id.get(gap_id)
        if matched_seg is None and rec.get("linked_segment_id"):
            matched_seg = next((by_gap_id[gid] for gid in rec.get("merged_from_gap_ids", ())
                                if gid in by_gap_id and by_gap_id[gid].segment_id == rec["linked_segment_id"]), None)
        if matched_seg is not None:
            rec["resolution"] = "accepted"
            rec["linked_segment_id"] = getattr(matched_seg, "segment_id", "") or rec.get("linked_segment_id", "")
            rec["accepted_text"] = matched_seg.text
        elif rec.get("resolution") == "accepted":
            rec.update(resolution="pending", linked_segment_id="")
            rec.pop("accepted_text", None)
        synced.append(rec)
    return synced


def gap_store_path(subtitle_path) -> Path:
    """Sidecar JSON path that persists gap_ids & segment links across software restarts."""
    return Path(f"{subtitle_path}.gap_review.json")


def exported_gap_store_path(subtitle_path) -> Path:
    from app.config import CACHE_PATH

    identity = os.path.normcase(os.path.realpath(subtitle_path))
    digest = hashlib.sha256(os.fsencode(identity)).hexdigest()
    return CACHE_PATH / "exported_gap_reviews" / f"{digest}.json"


def replace_gap_scan_records(
    previous: Sequence[dict], scanned: Sequence[dict], subtitles: Sequence[ASRDataSeg],
) -> List[dict]:
    """Keep decisions for resolved gaps and replace pending candidates with this scan."""
    records = {r["gap_id"]: r for r in previous if r.get("resolution") in ("accepted", "dismissed")}
    records.update((r["gap_id"], r) for r in scanned if r.get("gap_id"))
    return sync_gap_records(records.values(), subtitles)


def save_gap_store(
    subtitle_path, records: Sequence[dict], *, subtitles: Optional[Sequence[ASRDataSeg]] = None,
    detached: bool = False,
) -> Path:
    """Persist project review data or cache it locally for a standalone export."""
    target = exported_gap_store_path(subtitle_path) if detached else gap_store_path(subtitle_path)
    synced_records = (
        sync_gap_records(records, subtitles)
        if subtitles is not None
        else [dict(r) if isinstance(r, dict) else r.to_record() for r in records]
    )
    linked_segments = []
    for seg in subtitles or ():
        seg_id = getattr(seg, "segment_id", "") or ""
        gap_id = getattr(seg, "source_gap_id", "") or ""
        if seg_id or gap_id:
            linked_segments.append(
                {
                    "segment_id": seg_id,
                    "source_gap_id": gap_id,
                    "start_ms": int(seg.start_time),
                    "end_ms": int(seg.end_time),
                    "text": seg.text,
                }
            )
    payload = {
        "schema_version": GAP_STORE_SCHEMA_VERSION,
        "subtitle_path": str(subtitle_path),
        "records": synced_records,
        "linked_segments": linked_segments,
    }
    if detached or (subtitles is not None and not subtitles and Path(subtitle_path).is_file()):
        digest = hashlib.sha256(Path(subtitle_path).read_bytes()).hexdigest()
        if detached:
            payload["export_sha256"] = digest
        if subtitles is not None and not subtitles:
            payload["empty_subtitle_sha256"] = digest
    from app.core.subtitle_processor.translation_state import atomic_write_json

    atomic_write_json(target, payload, keep_backup=False)
    return target


def load_gap_store(subtitle_path) -> dict:
    """Read project metadata, falling back to a content-matched local export."""
    empty = {
        "schema_version": GAP_STORE_SCHEMA_VERSION,
        "subtitle_path": str(subtitle_path),
        "records": [],
        "linked_segments": [],
    }
    sidecar = gap_store_path(subtitle_path)
    cached = exported_gap_store_path(subtitle_path)
    candidates = []
    for path in (sidecar, cached):
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, path in sorted(candidates, key=lambda entry: entry[0], reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if path == cached:
                current_hash = hashlib.sha256(Path(subtitle_path).read_bytes()).hexdigest()
                if data.get("export_sha256") != current_hash:
                    continue
            return {
                "schema_version": int(data.get("schema_version", GAP_STORE_SCHEMA_VERSION)),
                "subtitle_path": str(data.get("subtitle_path", subtitle_path)),
                "records": list(data.get("records") or []),
                "linked_segments": list(data.get("linked_segments") or []),
                "empty_subtitle_sha256": str(data.get("empty_subtitle_sha256") or ""),
            }
        except (OSError, ValueError, TypeError):
            continue
    return empty


def is_saved_empty_subtitle(subtitle_path, store: dict) -> bool:
    fingerprint = store.get("empty_subtitle_sha256")
    return bool(fingerprint and hashlib.sha256(Path(subtitle_path).read_bytes()).hexdigest() == fingerprint)


def restore_segment_links(subtitles: Sequence[ASRDataSeg], store_data: dict) -> int:
    """Re-attach persisted segment_id & source_gap_id to SRT segments reloaded after restart."""
    links = [item for item in (store_data or {}).get("linked_segments") or () if isinstance(item, dict)]
    if not links or not subtitles:
        return 0
    used_links = set()
    used_segs = set()
    restored = 0

    for idx, seg in enumerate(subtitles):
        if getattr(seg, "source_gap_id", "") or getattr(seg, "segment_id", ""):
            used_segs.add(idx)
            used_links.update(i for i, link in enumerate(links) if
                              (seg.segment_id and seg.segment_id == link.get("segment_id"))
                              or (seg.source_gap_id and seg.source_gap_id == link.get("source_gap_id")))

    # Pass 1: exact (start_ms, end_ms, text)
    for idx, seg in enumerate(subtitles):
        if idx in used_segs:
            continue
        seg_text = seg.text.strip()
        for l_idx, link in enumerate(links):
            if l_idx in used_links:
                continue
            if (
                int(link.get("start_ms", -1)) == seg.start_time
                and int(link.get("end_ms", -1)) == seg.end_time
                and str(link.get("text", "")).strip() == seg_text
            ):
                seg.segment_id = link.get("segment_id", "") or ""
                seg.source_gap_id = link.get("source_gap_id", "") or ""
                used_segs.add(idx)
                used_links.add(l_idx)
                restored += 1
                break

    # Pass 2: same text + overlapping time, or very tight IoU >= 0.70 (handles minor edits/shifts)
    candidates = []
    for idx, seg in enumerate(subtitles):
        if idx in used_segs:
            continue
        seg_text = seg.text.strip()
        for l_idx, link in enumerate(links):
            if l_idx in used_links:
                continue
            l_start = int(link.get("start_ms", 0))
            l_end = int(link.get("end_ms", 0))
            ov, iou = _interval_overlap_metrics(seg.start_time, seg.end_time, l_start, l_end)
            same_text = bool(seg_text) and seg_text == str(link.get("text", "")).strip()
            if (same_text and (ov >= 0.50 or abs(seg.start_time - l_start) <= 500)) or iou >= 0.70:
                candidates.append((1 if same_text else 0, iou, ov, idx, l_idx))
    candidates.sort(reverse=True)
    for _same, _iou, _ov, idx, l_idx in candidates:
        if idx in used_segs or l_idx in used_links:
            continue
        link = links[l_idx]
        subtitles[idx].segment_id = link.get("segment_id", "") or ""
        subtitles[idx].source_gap_id = link.get("source_gap_id", "") or ""
        used_segs.add(idx)
        used_links.add(l_idx)
        restored += 1
    return restored


def review_speech_gaps(
    engine,
    regions,
    progress,
    *,
    previous_records=None,
    audio_track: str = "original",
    detector_version: str = DETECTOR_VERSION,
    vad_seconds: Optional[float] = None,
):
    """Context outside the requested gap can inform decoding but cannot be inserted."""
    if engine.language == "ja":
        from .gap_verifier import review_japanese_gaps
        return review_japanese_gaps(
            engine,
            regions,
            progress,
            previous_records=previous_records,
            audio_track=audio_track,
            detector_version=detector_version,
            vad_seconds=vad_seconds,
        )

    gap_regions = assign_gap_ids(
        regions,
        audio_track=audio_track,
        detector_version=detector_version,
        previous_records=previous_records,
    )
    spans = [region.span for region in gap_regions]
    if engine.repair_model and engine._has_word_metadata:
        if "audio [audio ...]" in engine.program_info.help_text:
            answers = engine._retranscribe_many(spans, progress)
        else:
            answers = {span: engine._retranscribe(*span, progress) for span in spans}
    else:
        answers = {}
    rows = []
    for region in gap_regions:
        start, end = region.start_ms, region.end_ms
        candidates = answers.get((start, end))
        cursor = start
        for cue in sorted(candidates or (), key=lambda cue: cue.start_time):
            if not cue.text.strip():
                continue
            begin = max(cursor, cue.start_time)
            finish = min(end, cue.end_time)
            overlap = finish - begin
            if overlap > 0 and overlap >= (cue.end_time - cue.start_time) * .65:
                if begin - cursor >= MIN_SPEECH_MS:
                    rows.append(ASRDataSeg("", cursor, begin, source_gap_id=new_gap_id()))
                rows.append(ASRDataSeg(cue.text, begin, finish, source_gap_id=region.gap_id))
                cursor = finish
        if end - cursor >= MIN_SPEECH_MS:
            rows.append(ASRDataSeg("", cursor, end, source_gap_id=region.gap_id if cursor == start else new_gap_id()))
    return rows
