import codecs
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Union

from ..utils.logger import setup_logger
from ..utils.faster_whisper_runtime import inspect_program, resolve_program
from .asr_data import ASRDataSeg, ASRData, read_srt_cues
from .asr_evidence import ASREvidenceTrack, build_from_faster_whisper
from .audio_clips import extract_pcm16_clip
from .base import BaseASR
from .gpu_runtime import (
    app_temp_dir,
    gpu_worker_slot,
    resolve_ct2_cuda_python,
    resolve_cuda_python,
    worker_env,
)
from .whisper_gpu_worker import WORKER_VERSION as CT2_WORKER_VERSION
from .hallucination_filter import FILTER_VERSION, filter_hallucinations
from .hallucination_settings import FILTER_PRESETS, HallucinationConfig
from .hallucination_phrases import load_phrase_catalog
from .hallucination_audit import (
    AUDIT_DIRECTORY,
    CACHE_BLOCKING_VERIFICATION_REASONS,
    FAILED_VERIFICATION_REASONS,
    changed_boundaries,
    write_report,
)
from .japanese_segment_refiner import REFINER_VERSION, JapaneseSegmentRefiner
from .qwen_runner import QWEN_GPU_MODEL_FOLDER, QwenLocalRunner, preferred_qwen_dir, resolve_qwen_model_dir
from .segmentation_router import POST_FILTER_RAW_PROJECTION_VERSION
from app.config import APPDATA_PATH, BIN_PATH, MODEL_PATH
from app.core.entities import (
    SEGMENTATION_BACKEND_DP_EXPERIMENTAL,
    SEGMENTATION_BACKEND_LEGACY,
)
from app.core.utils.cancellation import check_cancelled, run_process, start_process

logger = setup_logger("faster_whisper")

_CJK_CHAR = r"\u3040-\u30ff\u3400-\u9fff\uf900-\ufaffー々〆ヵヶ"
_CJK_PUNCT = r"、。，．！？…・"
_NON_SPEECH_PREFIXES = ("【", "[", "(", "（")
_CJK_INLINE_SPACE_RE = re.compile(
    rf"(?<=[{_CJK_CHAR}{_CJK_PUNCT}])[ \t]+(?=[{_CJK_CHAR}])"
)
_MDX_PROGRESS_RE = re.compile(
    r"^\s*MDX\b[^:\r\n]*:\s*\d+(?:\.\d+)?\s*%\s*\|\s*(\d+)\s*/\s*(\d+)\s*\|",
    re.I,
)


def clean_cjk_inline_spaces(text: str) -> str:
    """Remove stray ASCII spaces injected between CJK characters by Faster-Whisper-XXL."""
    if not text or (" " not in text and "\t" not in text):
        return text
    return _CJK_INLINE_SPACE_RE.sub("", text)


def _join_zero_duration_words(srt, metadata):
    """Keep native word text at a shared boundary using the decoder's own segment and word order."""
    data = ASRData.from_srt(srt, layout="仅原文")
    cues = data.segments
    keys = [(c.start_time, c.end_time, c.text.strip()) for c in cues]
    if not any(start == end for start, end, _ in keys):
        return srt
    positions = {}
    for i, key in enumerate(keys):
        if key[0] < key[1]:
            positions.setdefault(key, []).append(i)
    changed = False
    first_unused = 0
    for segment in metadata:
        words = segment.get("words") if isinstance(segment, dict) else None
        if not isinstance(words, list):
            continue
        try:
            word_keys = [
                (round(w["start"] * 1000), round(w["end"] * 1000), w["word"].strip()) for w in words
            ]
        except (AttributeError, TypeError, ValueError, OverflowError, KeyError):
            continue
        if not any(a == b for a, b, _ in word_keys):
            continue
        # Use a positive-duration word as the anchor. Only modify complete, matching native word runs.
        anchor = next((i for i, (a, b, _) in enumerate(word_keys) if a < b), None)
        if anchor is None:
            continue
        for index in positions.get(word_keys[anchor], ()):
            start = index - anchor
            if start < first_unused or keys[start:start + len(words)] != word_keys:
                continue
            first_unused = start + len(words)
            previous = None
            prefix = ""
            prefix_time = None
            for j, (left, right, _) in enumerate(word_keys):
                text = words[j]["word"]
                if left == right and previous is not None and left == previous.end_time:
                    previous.text += text
                    changed = True
                elif left == right:
                    prefix = prefix + text if prefix_time == left else text
                    prefix_time = left
                else:
                    previous = cues[start + j] if left < right else None
                    if previous is not None and prefix and prefix_time == left:
                        previous.text = (prefix + text).strip()
                        changed = True
                    prefix = ""
                    prefix_time = None
            break
    return data.to_srt(layout="仅原文") if changed else srt


def _parse_progress(output):
    match = re.match(r"^\s*(?:progress:\s*)?(\d{1,3}(?:\.\d+)?)\s*%\s*(.*)$", output, re.I)
    if not match:
        return None
    details = match.group(2)
    # XXL reports processed audio, unlike model download progress bars.
    if details and "audio seconds/s" not in details:
        return None
    return max(0, min(float(match.group(1)), 100))


def _vocal_separation_status(output):
    match = _MDX_PROGRESS_RE.match(output)
    if not match:
        return None
    done, total = map(int, match.groups())
    if total <= 0 or done > total:
        return None
    return f"{100 * done // total}% 人声分离（{done}/{total}）"


def _read_output(stream):
    """Yield (text, complete) without waiting for another CR progress update."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    while chunk := stream.read1(4096):
        parts = re.split(r"[\r\n]+", pending + decoder.decode(chunk))
        pending = parts.pop()
        for line in parts:
            if line.strip():
                yield line.strip(), True
        # Some engines refresh with a leading CR and no trailing newline.
        if _MDX_PROGRESS_RE.match(pending) or (
            "audio seconds/s" in pending and _parse_progress(pending) is not None
        ):
            yield pending.strip(), False
    pending += decoder.decode(b"", final=True)
    if pending.strip():
        yield pending.strip(), True


class FasterWhisperASR(BaseASR):
    requires_audio_bytes = False

    def __init__(
        self,
        audio_path: str,
        faster_whisper_program: str,
        whisper_model: str,
        model_dir: str,
        language: str = "zh",
        device: str = "cpu",
        output_dir: str = None,
        output_format: str = "srt",
        use_cache: bool = False,
        need_word_time_stamp: bool = False,
        # VAD 相关参数
        vad_filter: bool = True,
        vad_threshold: float = 0.4,
        vad_method: str = "",  # https://github.com/Purfview/whisper-standalone-win/discussions/231
        # 音频处理
        ff_mdx_kim2: bool = False,
        ff_speechnorm: bool = False,
        # 文本处理参数
        one_word: int = 0,
        sentence: bool = False,
        max_line_width: int = 100,
        max_line_count: int = 1,
        max_comma: int = 20,
        max_comma_cent: int = 50,
        prompt: str = None,
        hallucination_filter: dict = None,
        source_name: str = "",
        audit_dir=None,
        segmentation_backend: str = SEGMENTATION_BACKEND_LEGACY,
        split_after_transcription: bool = False,
        prepared_dialogue: bool = False,
    ):
        super().__init__(audio_path, use_cache, segmentation_backend=segmentation_backend)

        # 基本参数
        self.model_path = getattr(whisper_model, "value", whisper_model)
        self.model_dir = model_dir
        self.faster_whisper_program = faster_whisper_program
        self.need_word_time_stamp = need_word_time_stamp
        self.language = language
        self.device = device
        self.output_dir = output_dir
        self.output_format = output_format
        self.prepared_dialogue = prepared_dialogue

        # VAD 参数
        self.vad_filter = vad_filter
        self.vad_threshold = vad_threshold
        self.vad_method = getattr(vad_method, "value", vad_method)

        # 音频处理参数
        self.ff_mdx_kim2 = ff_mdx_kim2
        self.ff_speechnorm = ff_speechnorm

        # 文本处理参数
        self.one_word = one_word
        self.sentence = sentence
        self.max_line_width = max_line_width
        self.max_line_count = max_line_count
        self.max_comma = max_comma
        self.max_comma_cent = max_comma_cent
        self.prompt = prompt
        self.last_run = {}
        self.hallucination_config = (hallucination_filter if isinstance(hallucination_filter, HallucinationConfig)
                                     else HallucinationConfig(**(hallucination_filter or {})))
        self.phrase_catalog = load_phrase_catalog(language)
        self.source_name = str(source_name or Path(audio_path).name)
        self.audit_dir = Path(audit_dir) if audit_dir is not None else AUDIT_DIRECTORY

        self.process = None

        # 断句宽度
        if self.language in ["zh", "ja", "ko"]:
            self.max_line_width = 30
        else:
            self.max_line_width = 90

        # 断句选项
        if self.need_word_time_stamp:
            self.one_word = 1
        else:
            self.one_word = 0
            self.sentence = True

        self.faster_whisper_program = resolve_program(faster_whisper_program, device)
        self.program_info = inspect_program(self.faster_whisper_program)
        # XXL's JSON keeps word probabilities and alignment, which SRT discards.
        self._has_word_metadata = self.output_format == "srt" and self.program_info.supports(
            "--word_timestamps"
        ) and bool(re.search(r"--output_format\s+\[\{", self.program_info.help_text))
        # A chained task can render legacy words or DP sentences from one recognition.
        # Older executables without JSON word evidence still produce native word SRT.
        self.shared_split_input = split_after_transcription and self._has_word_metadata
        if split_after_transcription:
            self.one_word = 0 if self._has_word_metadata else 1
            self.sentence = self._has_word_metadata
        if not self.program_info.supports("--vad_method"):
            self.vad_method = None
        model_root = Path(self.model_dir or MODEL_PATH)
        selected = Path(self.model_path).name.removeprefix("faster-whisper-")
        self.repair_model = next(
            (model for model in ("large-v3", selected)
             if (model_root / f"faster-whisper-{model}" / "model.bin").is_file()),
            None,
        )

    def _build_command(self, audio_path: str, *, repair_model=None, gap_review=False,
                       native_words=False, output_dir=None) -> List[str]:
        """构建命令行参数"""

        cmd = [
            str(self.faster_whisper_program),
            "-m",
            str(repair_model or self.model_path),
            # "--verbose", "true",
            "--print_progress",
        ]

        # 添加模型目录参数
        model_dir = self.model_dir or (MODEL_PATH if repair_model is not None else None)
        if model_dir:
            cmd.extend(["--model_dir", str(model_dir)])

        # 基本参数
        cmd.extend(
            [
                str(audio_path),
                "-l",
                self.language,
                "-d",
                self.device,
                "--output_format",
                self.output_format,
            ]
        )
        if self._has_word_metadata:
            cmd.extend(["json", "--word_timestamps", "true"])

        # 输出目录
        destination = output_dir or self.output_dir
        if destination and repair_model is None:
            cmd.extend(["-o", str(destination)])
        else:
            cmd.extend(["-o", "source"])

        # VAD 相关参数
        if self.vad_filter and not gap_review:
            cmd.extend(
                [
                    "--vad_filter",
                    "true",
                    "--vad_threshold",
                    f"{self.vad_threshold:.2f}",
                ]
            )
            if self.vad_method:
                cmd.extend(["--vad_method", self.vad_method])
        else:
            cmd.extend(["--vad_filter", "false"])

        # 人声分离（二次局部复查/核验切片不再重复冷启动 MDX，避免额外 90s+ 开销与超时）
        if self.ff_mdx_kim2 and not gap_review and repair_model is None:
            if self.program_info.supports("--ff_vocal_extract"):
                cmd.extend(["--ff_vocal_extract", "mdx_kim2"])
            elif self.program_info.supports("--ff_mdx_kim2"):
                cmd.append("--ff_mdx_kim2")
            else:
                raise ValueError("当前程序不支持人声分离，请关闭该选项或选择 XXL 程序。")

        if getattr(self, "ff_speechnorm", False) and not gap_review and repair_model is None:
            if self.program_info.supports("--ff_speechnorm"):
                cmd.append("--ff_speechnorm")
            else:
                raise ValueError("当前程序不支持轻声对白增强，请关闭该选项或选择 XXL 程序。")

        # 文本处理参数
        cmd.extend(["--one_word", str(int(native_words or bool(self.one_word)))])
        if self.sentence and not native_words:
            cmd.extend(
                [
                    "--sentence",
                    "--max_line_width",
                    str(self.max_line_width),
                    "--max_line_count",
                    str(self.max_line_count),
                    "--max_comma",
                    str(self.max_comma),
                    "--max_comma_cent",
                    str(self.max_comma_cent),
                ]
            )

        # 提示词
        if self.prompt and repair_model is None:
            cmd.extend(["--prompt", self.prompt])
        if repair_model is not None and self.program_info.supports("--condition_on_previous_text"):
            cmd.extend(["--condition_on_previous_text", "false"])
        if gap_review:
            for flag, value in (
                ("--temperature", "0"),
                ("--temperature_increment_on_fallback", "None"),
                ("--beam_size", "1"),
                ("--best_of", "1"),
            ):
                if self.program_info.supports(flag):
                    cmd.extend([flag, value])

        # 完成的提示音
        cmd.extend(["--beep_off"])

        if self.device == "cuda":
            cmd.extend(["--compute_type", "float16"])

        return cmd

    def _clean_decoder_spacing(self, srt: str, language: str) -> str:
        if (language or "").split("-")[0].lower() in ("ja", "zh") and not self.need_word_time_stamp:
            return clean_cjk_inline_spaces(srt)
        return srt

    def _make_segments(self, resp_data: str) -> list[ASRDataSeg]:
        asr_data = ASRData.from_srt(self._clean_decoder_spacing(resp_data, self.language), layout="仅原文")
        # 过滤掉纯音乐标记
        filtered_segments = []
        invalid_timing = 0
        for seg in asr_data.segments:
            if seg.end_time <= seg.start_time:
                invalid_timing += 1
                continue
            text = seg.text.strip()
            if not text.startswith(_NON_SPEECH_PREFIXES):
                filtered_segments.append(seg)
        if invalid_timing:
            logger.warning("跳过 %s 条零时长或倒序的识别片段", invalid_timing)
        return filtered_segments

    def _audio_duration(self):
        try:
            with wave.open(str(self.audio_path), "rb") as audio:
                return audio.getnframes() / audio.getframerate()
        except (OSError, EOFError, wave.Error):
            if not self.hallucination_config.tail_relaxation:
                return None
        # Direct callers may supply compressed audio; GUI tasks already use WAV.
        try:
            result = subprocess.run(
                [str(BIN_PATH / "ffmpeg.exe"), "-hide_banner", "-i", str(self.audio_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                timeout=10, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", result.stderr)
            if match:
                hours, minutes, seconds = map(float, match.groups())
                return hours * 3600 + minutes * 60 + seconds
        except (OSError, subprocess.TimeoutExpired):
            pass
        return None

    def _save_filter_report(self, status, decisions, removed, duration=None, refinement_events=None):
        repaired = sum(item["decision"] == "retranscribed" for item in decisions)
        unresolved = sum(bool(item.get("repair_candidate")) and item["decision"] == "kept"
                         for item in decisions)
        cache_blocking_repairs = sum(
            bool(item.get("repair_candidate"))
            and item["decision"] == "kept"
            and item.get("reason") != "repetition_retry_unconfirmed"
            for item in decisions
        )
        refinement_events = list(refinement_events or ())
        refined_count = changed_boundaries(refinement_events)
        failed_verifications = sum(item["reason"] in FAILED_VERIFICATION_REASONS for item in decisions)
        cache_blocking_verifications = sum(
            item["reason"] in CACHE_BLOCKING_VERIFICATION_REASONS for item in decisions
        )
        unmapped_regions = sum(bool(item.get("unmatched_cues")) for item in decisions)
        unresolved_regions = unresolved + failed_verifications + unmapped_regions
        cache_blocking_regions = cache_blocking_repairs + cache_blocking_verifications + unmapped_regions
        report_suffix = "-unresolved" if cache_blocking_regions else ""
        report_path = self.audit_dir / f"{self._get_key()}{report_suffix}.json"
        self.last_run["hallucination_check"] = {
            "version": FILTER_VERSION, "refiner_version": REFINER_VERSION,
            "status": status, "removed_cues": len(removed),
            "repaired_regions": repaired, "unresolved_repetitions": unresolved,
            "failed_phrase_verifications": failed_verifications,
            "unmapped_regions": unmapped_regions, "unresolved_regions": unresolved_regions,
            "cache_blocking_regions": cache_blocking_regions,
            "refined_boundaries": refined_count,
            "report_path": str(report_path),
        }
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(), "source": self.source_name,
            "model": str(self.model_path), "audio_crc32": self.crc32_hex,
            "rule_version": FILTER_VERSION, "refiner_version": REFINER_VERSION,
            "phrase_versions": self.phrase_catalog.versions,
            "phrase_fingerprint": self.phrase_catalog.fingerprint,
            "settings": self.hallucination_config.to_dict(), "status": status,
            "strength": next((name for name, values in FILTER_PRESETS.items()
                              if all(getattr(self.hallucination_config, key) == value
                                     for key, value in values.items())), "自定义"),
            "audio_duration_seconds": duration, "removed_cues": len(removed),
            "repaired_regions": repaired, "unresolved_repetitions": unresolved,
            "failed_phrase_verifications": failed_verifications,
            "unmapped_regions": unmapped_regions, "unresolved_regions": unresolved_regions,
            "cache_blocking_regions": cache_blocking_regions,
            "refined_boundaries": refined_count,
            "decisions": decisions, "refinement_events": refinement_events,
        }
        try:
            write_report(report_path, report)
        except OSError:
            logger.warning("无法保存防幻觉检查记录 %s", report_path, exc_info=True)

    def run(self, callback=None, **kwargs):
        self.last_run = {}
        data = super().run(callback=callback, **kwargs)
        if not self.last_run:
            self.last_run = {"cache_hit": True}
            report_key = self.last_evidence_track.cache_key if self.last_evidence_track else self._get_key()
            report_path = self.audit_dir / f"{report_key}.json"
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.last_run["hallucination_check"] = {
                    "version": report["rule_version"], "status": report["status"],
                    "removed_cues": report["removed_cues"], "report_path": str(report_path),
                    "repaired_regions": report.get("repaired_regions", 0),
                    "unresolved_repetitions": report.get("unresolved_repetitions", 0),
                    "unresolved_regions": report.get("unresolved_regions", 0),
                }
            except (OSError, ValueError, KeyError):
                pass
            if self.last_evidence_track is not None:
                self.last_run["evidence"] = {
                    "asr_run_id": self.last_evidence_track.asr_run_id,
                    "timing_origin": self.last_evidence_track.timing_origin,
                    "word_count": len(self.last_evidence_track.raw_evidence.words),
                    "recovered_from_cache": self.last_evidence_track.recovered_from_cache,
                    "legacy_cache_degraded": self.last_evidence_track.legacy_cache_degraded,
                }
        if self.last_segmentation_outcome is not None:
            self.last_run["segmentation"] = self.last_segmentation_outcome.to_dict()
        return data

    def _evidence_cache_path(self, cache_key: str) -> Path:
        from app.config import CACHE_PATH

        return Path(CACHE_PATH) / "asr_evidence_cache" / f"{cache_key}.evidence.json"

    def _legacy_evidence_cache_path(self, cache_key: str) -> Path:
        return self.audit_dir / f"{cache_key}.evidence.json"

    def _save_cached_evidence(self, cache_key: str, track: ASREvidenceTrack) -> None:
        super()._save_cached_evidence(cache_key, track)
        try:
            track.save(self._evidence_cache_path(cache_key), keep_backup=False)
        except OSError:
            logger.warning("保存 ASR 证据缓存侧车文件失败 %s", self._evidence_cache_path(cache_key), exc_info=True)

    def _load_cached_evidence(self, cache_key: str) -> Optional[ASREvidenceTrack]:
        track = super()._load_cached_evidence(cache_key)
        if track is not None:
            return track
        for candidate in (self._evidence_cache_path(cache_key), self._legacy_evidence_cache_path(cache_key)):
            sidecar = ASREvidenceTrack.load(candidate)
            if sidecar is not None:
                sidecar.recovered_from_cache = True
                return sidecar
        return None

    def _read_cache_entry(
        self, cache_key: str, config_hash: str, *, require_word_evidence: bool = False,
    ) -> Optional[ASRData]:
        data = super()._read_cache_entry(cache_key, config_hash, require_word_evidence=require_word_evidence)
        if data is None or data.evidence_track is None:
            return data
        # The cache key already carries both versions. This also rejects entries
        # reached through a fallback key, whose filter/refiner output is outdated.
        derived = data.evidence_track.derived_verification
        stale = (
            derived.hallucination_filter_version not in ("", FILTER_VERSION)
            or derived.refiner_version not in ("", REFINER_VERSION)
        )
        if stale:
            logger.info(
                "忽略旧版识别缓存（过滤 %s、分句 %s，当前 %s、%s），将重新识别",
                derived.hallucination_filter_version or "-", derived.refiner_version or "-",
                FILTER_VERSION, REFINER_VERSION,
            )
            return None
        return data

    def _restore_cached_data(self, cache_key: str) -> Optional[ASRData]:
        current = super()._restore_cached_data(cache_key)
        if not self.shared_split_input or (current is not None and current.evidence_track.is_reliable_word_timing()):
            return current
        # Before shared projections, one-click legacy split tasks cached native --one_word 1.
        payload = self._identity_payload(native_words=True).encode("utf-8")
        old_key = f"{self.crc32_hex}-{hashlib.md5(payload).hexdigest()}"
        previous = self._read_cache_entry(old_key, hashlib.sha256(payload).hexdigest(), require_word_evidence=True)
        return previous if previous is not None else current

    def _can_cache_result(self):
        check = self.last_run.get("hallucination_check", {})
        verification = self.last_run.get("phrase_verification", {})
        return not (verification.get("backend_fallback")
                    or check.get("cache_blocking_regions", check.get("unresolved_regions")))

    def _read_repair_clip(self, audio, clip_start, start_ms, end_ms, *, completed):
        metadata = json.loads(audio.with_suffix(".json").read_text(encoding="utf-8-sig"))
        segments = metadata.get("segments") if isinstance(metadata, dict) else None
        if not isinstance(segments, list):
            raise ValueError("复查输出缺少识别片段列表")
        language = metadata.get("language") or self.language
        srt = audio.with_suffix(".srt").read_text(encoding="utf-8-sig")
        cues = read_srt_cues(self._clean_decoder_spacing(srt, language))
        if not cues:
            return [] if completed and not segments else None

        decisions = []
        kept, _ = filter_hallucinations(
            [cue for cue in cues if not cue.text.lstrip().startswith(_NON_SPEECH_PREFIXES)],
            segments, self.hallucination_config, language=language, catalog=self.phrase_catalog,
            decisions=decisions,
        )
        if any(item.get("repair_candidate")
               and item["start_ms"] + clip_start < end_ms and item["end_ms"] + clip_start > start_ms
               for item in decisions):
            return None
        result = [ASRDataSeg(cue.text, cue.start_time + clip_start, cue.end_time + clip_start) for cue in kept]
        if not completed and not any(cue.start_time < end_ms and start_ms < cue.end_time for cue in result):
            return None
        return result

    def _retranscribe(self, start_ms, end_ms, callback):
        context_ms = 8000
        clip_start = max(0, start_ms - context_ms)
        clip_end = end_ms + context_ms
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = worker_env()
        if callback is not None:
            callback(99, "复转写异常重复片段")
        try:
            with tempfile.TemporaryDirectory(prefix="faster-whisper-repair-", dir=app_temp_dir()) as folder:
                audio = Path(folder) / "repair.wav"
                extract_pcm16_clip(self.audio_path, clip_start, clip_end, audio, runner=run_process)
                with gpu_worker_slot(getattr(self, "device", None) == "cuda"):
                    result = run_process(
                        self._build_command(audio, repair_model=self.repair_model),
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        encoding="utf-8", errors="replace",
                        timeout=120, creationflags=creationflags, env=env,
                        heartbeat=(lambda elapsed: callback(99, f"复查异常片段（已用 {int(elapsed)} 秒）")) if callback else None,
                    )
                if result.returncode:
                    logger.warning("片段复转写未生成字幕（退出码 %s）：%s",
                                   result.returncode, result.stdout.strip()[-600:])
                    return None
                return self._read_repair_clip(audio, clip_start, start_ms, end_ms, completed=True)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
            logger.warning("片段复转写失败，保留原文（%s–%s 毫秒）", start_ms, end_ms, exc_info=True)
            return None

    def _retranscribe_many(self, regions, callback):
        """Decode separate clips in one XXL process, reusing its loaded model."""
        regions = list(dict.fromkeys(regions))
        answers = {region: None for region in regions}
        if not regions:
            return answers
        started = time.monotonic()
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = worker_env()
        batches = 0
        for offset in range(0, len(regions), 32):
            check_cancelled()
            with tempfile.TemporaryDirectory(prefix="faster-whisper-repair-", dir=app_temp_dir()) as folder:
                clips = []
                for index, (start_ms, end_ms) in enumerate(regions[offset:offset + 32], offset):
                    clip_start = max(0, start_ms - 8000)
                    audio = Path(folder) / f"repair-{index:04d}.wav"
                    if callback:
                        callback(99, f"准备复查片段 {index + 1}/{len(regions)}")
                    try:
                        extract_pcm16_clip(self.audio_path, clip_start, end_ms + 8000, audio, runner=run_process)
                        clips.append((audio, start_ms, end_ms, clip_start))
                    except (OSError, subprocess.SubprocessError):
                        logger.warning("无法提取复查片段 %s，保留原文", index + 1, exc_info=True)
                if not clips:
                    continue
                cmd = self._build_command(clips[0][0], repair_model=self.repair_model)
                position = cmd.index(str(clips[0][0]))
                cmd[position:position + 1] = [str(clip[0]) for clip in clips]

                def heartbeat(elapsed):
                    if callback:
                        written = sum(audio.with_suffix(".srt").is_file() and audio.with_suffix(".json").is_file()
                                      for audio, *_ in clips)
                        callback(99, f"复查异常片段 {offset + written}/{len(regions)}（已用 {int(time.monotonic() - started)} 秒）")

                batches += 1
                completed = False
                try:
                    with gpu_worker_slot(getattr(self, "device", None) == "cuda"):
                        result = run_process(
                            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", env=env,
                            creationflags=creationflags, timeout=min(900, 120 * len(clips)),
                            heartbeat=heartbeat,
                        )
                    completed = result.returncode == 0
                    if not completed:
                        logger.warning("复查进程退出码 %s，保留未完成片段的原文", result.returncode)
                except (OSError, subprocess.SubprocessError):
                    logger.warning("复查未全部完成，保留未确认片段的原文", exc_info=True)
                # Completed clips remain usable even if a later clip times out.
                for audio, start_ms, end_ms, clip_start in clips:
                    check_cancelled()
                    try:
                        answers[(start_ms, end_ms)] = self._read_repair_clip(
                            audio, clip_start, start_ms, end_ms, completed=completed,
                        )
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        logger.warning("复查片段输出不可用，保留原文（%s–%s 毫秒）", start_ms, end_ms)
                heartbeat(time.monotonic() - started)
        self.last_run["repair"] = {"regions": len(regions), "model_loads": batches,
                                   "seconds": round(time.monotonic() - started, 3)}
        logger.info("异常片段复查耗时 %s", json.dumps(self.last_run["repair"], ensure_ascii=False))
        return answers

    def _resolve_verify_qwen_dir(self) -> Optional[Path]:
        """Resolve local Qwen3-ASR directory while respecting isolated custom `model_dir`."""
        model = preferred_qwen_dir(self.model_dir)
        if model is not None and model.name == QWEN_GPU_MODEL_FOLDER and resolve_cuda_python() is None:
            return resolve_qwen_model_dir(self.model_dir or MODEL_PATH, include_defaults=False)
        return model

    def _verify_phrases_many(self, regions, callback, language=None, *, sources=None):
        """Run fast independent decoding on short clips around suspicious phrases.

        For Japanese, prefers local Qwen3-ASR for cross-model verification so Whisper
        does not echo its own hallucinated outros, falling back to Faster-Whisper if
        Qwen3-ASR is unavailable or fails on any clip.
        """
        regions = list(dict.fromkeys(regions))
        answers = {region: None for region in regions}
        if sources is None:
            sources = {}
        lang_code = (language or self.language or "").split("-")[0].lower()
        qwen_dir = self._resolve_verify_qwen_dir() if lang_code == "ja" else None
        if not regions or (not self.repair_model and qwen_dir is None):
            return answers
        started = time.monotonic()
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = worker_env()
        group_size = 24 if (qwen_dir is not None or "audio [audio ...]" in self.program_info.help_text) else 1
        qwen_verified = 0
        whisper_verified = 0
        qwen_backends = set()
        for offset in range(0, len(regions), group_size):
            check_cancelled()
            with tempfile.TemporaryDirectory(prefix="faster-whisper-verify-", dir=app_temp_dir()) as folder:
                clips = []
                for index, (start_ms, end_ms) in enumerate(regions[offset:offset + group_size], offset):
                    # Qwen returns one untimed reading for the entire file. A padded
                    # clip would attribute the neighboring dialogue to this interval.
                    pad = 0 if qwen_dir is not None else (500 if end_ms - start_ms >= 25000 else 1500)
                    clip_start = max(0, start_ms - pad)
                    clip_end = end_ms + pad
                    audio = Path(folder) / f"verify-{index:04d}.wav"
                    try:
                        extract_pcm16_clip(self.audio_path, clip_start, clip_end, audio, runner=run_process)
                        clips.append((audio, start_ms, end_ms, clip_start))
                    except (OSError, subprocess.SubprocessError):
                        logger.warning("无法提取套话核验片段 %s，保守保留原文", index + 1, exc_info=True)
                if not clips:
                    continue
                whisper_clips = clips
                if qwen_dir is not None:
                    if callback:
                        callback(99, f"跨模型核验疑似幻觉（{len(clips)} 处）")
                    manifest = [
                        {"index": idx, "path": str(audio), "whisper": ""}
                        for idx, (audio, *_rest) in enumerate(clips)
                    ]
                    qwen_results = {}
                    try:
                        qwen_results = QwenLocalRunner(model_dir=qwen_dir).run_manifest(
                            manifest,
                            Path(folder),
                            timeout_base=90,
                            timeout_per_clip=20,
                            max_timeout=300,
                        )
                    except (OSError, subprocess.SubprocessError, ValueError):
                        logger.warning("Qwen 跨模型核验未完成，回退 Whisper 核验", exc_info=True)
                    whisper_clips = []
                    for idx, clip in enumerate(clips):
                        audio, start_ms, end_ms, clip_start = clip
                        row = qwen_results.get(idx)
                        if isinstance(row, dict) and isinstance(row.get("text"), str):
                            qwen_backends.add(str(row.get("backend") or "qwen3_0.6b_cpu"))
                            q_text = row["text"].strip()
                            answers[(start_ms, end_ms)] = (
                                [ASRDataSeg(q_text, start_ms, end_ms)] if q_text else []
                            )
                            sources[(start_ms, end_ms)] = "qwen"
                            qwen_verified += 1
                        else:
                            whisper_clips.append(clip)
                if not whisper_clips or not self.repair_model:
                    continue
                whisper_batch = len(whisper_clips) if "audio [audio ...]" in self.program_info.help_text else 1
                for w_offset in range(0, len(whisper_clips), whisper_batch):
                    sub_clips = whisper_clips[w_offset:w_offset + whisper_batch]
                    cmd = self._build_command(sub_clips[0][0], repair_model=self.repair_model)
                    for flag, value in (("--temperature", "0"), ("--beam_size", "1"), ("--best_of", "1")):
                        if self.program_info.supports(flag) and flag not in cmd:
                            cmd.extend([flag, value])
                    position = cmd.index(str(sub_clips[0][0]))
                    cmd[position:position + 1] = [str(clip[0]) for clip in sub_clips]
                    if callback:
                        callback(99, f"二次核验疑似幻觉套话（{len(sub_clips)} 处）")
                    try:
                        with gpu_worker_slot(getattr(self, "device", None) == "cuda"):
                            result = run_process(
                                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace", env=env,
                                creationflags=creationflags, timeout=min(300, 90 + 20 * len(sub_clips)),
                            )
                        if result.returncode:
                            logger.warning("套话核验进程退出码 %s，保留未完成片段原文", result.returncode)
                            continue
                    except (OSError, subprocess.SubprocessError):
                        logger.warning("套话核验未全部完成，保守保留原文", exc_info=True)
                        continue
                    for audio, start_ms, end_ms, clip_start in sub_clips:
                        check_cancelled()
                        srt_file = audio.with_suffix(".srt")
                        try:
                            srt = srt_file.read_text(encoding="utf-8-sig") if srt_file.is_file() else ""
                            if not srt.strip():
                                metadata = json.loads(audio.with_suffix(".json").read_text(encoding="utf-8-sig"))
                                if isinstance(metadata, dict) and metadata.get("segments") == []:
                                    answers[(start_ms, end_ms)] = []
                                    sources[(start_ms, end_ms)] = "whisper"
                                    whisper_verified += 1
                                continue
                            # A malformed or truncated SRT cannot establish silence.
                            cues = read_srt_cues(srt)
                            answers[(start_ms, end_ms)] = [
                                ASRDataSeg(cue.text, cue.start_time + clip_start, cue.end_time + clip_start)
                                for cue in cues
                            ]
                            sources[(start_ms, end_ms)] = "whisper"
                            whisper_verified += 1
                        except (OSError, ValueError):
                            logger.warning("套话核验结果解析失败，保留原文（%s–%s 毫秒）", start_ms, end_ms)
        engines = [name for name, count in (("qwen", qwen_verified), ("whisper", whisper_verified)) if count]
        self.last_run["phrase_verification"] = {
            "regions": len(regions),
            "engine": "+".join(engines) if engines else ("qwen" if qwen_dir is not None else "whisper"),
            "qwen_verified": qwen_verified,
            "qwen_backends": sorted(qwen_backends),
            "backend_fallback": qwen_dir is not None and (
                whisper_verified > 0 or (
                    qwen_dir.name == QWEN_GPU_MODEL_FOLDER and "qwen3_0.6b_cpu" in qwen_backends
                )
            ),
            "whisper_verified": whisper_verified,
            "seconds": round(time.monotonic() - started, 3),
        }
        return answers

    def _filter_output(self, output_path: Path, callback=None) -> str:
        srt = output_path.read_text(encoding="utf-8-sig")
        duration = self._audio_duration()
        raw_metadata_segments = None
        raw_vad_spans = None
        detected_language = self.language
        if self._has_word_metadata:
            json_path = output_path.with_suffix(".json")
            if json_path.is_file():
                try:
                    raw_meta = json.loads(json_path.read_text(encoding="utf-8-sig"))
                    if isinstance(raw_meta, dict) and isinstance(raw_meta.get("segments"), list):
                        raw_metadata_segments = raw_meta["segments"]
                        detected_language = raw_meta.get("language") or self.language
                        if isinstance(raw_meta.get("vad_speech_spans"), list):
                            raw_vad_spans = raw_meta["vad_speech_spans"]
                except (OSError, ValueError, TypeError):
                    raw_metadata_segments = None
                    raw_vad_spans = None

        display_srt = self._clean_decoder_spacing(srt, detected_language)
        if self.one_word and raw_metadata_segments:
            display_srt = _join_zero_duration_words(display_srt, raw_metadata_segments)
        if not self.hallucination_config.enabled or raw_metadata_segments is None:
            status = "disabled" if not self.hallucination_config.enabled else "metadata_unavailable"
            if status == "metadata_unavailable" and self._has_word_metadata:
                logger.warning("识别结果缺少可用的词级信息，跳过幻觉检查")
            self._save_filter_report(status, [], [], duration)
            self.last_evidence_track = build_from_faster_whisper(
                metadata_segments=raw_metadata_segments,
                kept_segments=self._make_segments(display_srt),
                raw_srt=srt,
                filter_status=status,
                hallucination_filter_version=FILTER_VERSION,
                refiner_version=REFINER_VERSION,
                audio_sha256=self.audio_sha256,
                audio_crc32=self.crc32_hex,
                config_hash=self._config_hash(),
                cache_key=self._get_key(),
                model_name=str(self.model_path),
                language=self.language,
                detected_language=detected_language,
                audio_duration_seconds=duration,
                vad_speech_spans=raw_vad_spans,
            )
            return display_srt
        decisions = []
        refinement_events = []
        try:
            original = ASRData.from_srt(display_srt, layout="仅原文")
            retranscribe = (lambda start, end: self._retranscribe(start, end, callback)) if self.repair_model else None
            verify_phrase = None
            verify_repair = None
            verification_sources = {}
            can_crosscheck = (
                (detected_language or "").split("-")[0].lower() == "ja"
                and self._resolve_verify_qwen_dir() is not None
            )
            if self.repair_model or can_crosscheck:
                repair_regions = []
                verify_regions = []
                filter_hallucinations(
                    original.segments, raw_metadata_segments, self.hallucination_config,
                    language=detected_language, duration=duration,
                    catalog=self.phrase_catalog,
                    retranscribe=(lambda start, end: repair_regions.append((start, end))) if self.repair_model else None,
                    verify_phrase=lambda start, end: verify_regions.append((start, end)),
                )
                if self.repair_model and "audio [audio ...]" in self.program_info.help_text:
                    answers = self._retranscribe_many(repair_regions, callback)
                    retranscribe = lambda start, end: answers.get((start, end))
                if can_crosscheck:
                    verify_regions.extend(repair_regions)
                if verify_regions:
                    verified = self._verify_phrases_many(verify_regions, callback, language=detected_language,
                                                         sources=verification_sources)
                    verify_phrase = lambda start, end: verified.get((start, end))
                    if can_crosscheck and repair_regions:
                        def verify_repair(start, end):
                            if verification_sources.get((start, end)) == "qwen":
                                return verified.get((start, end))
                            return None
            check_cancelled()
            kept, removed = filter_hallucinations(
                original.segments, raw_metadata_segments, self.hallucination_config,
                language=detected_language, duration=duration,
                catalog=self.phrase_catalog, decisions=decisions,
                retranscribe=retranscribe, verify_phrase=verify_phrase, verification_sources=verification_sources,
                verify_repair=verify_repair,
            )
            skip_legacy_refiner = (
                self.segmentation_backend == SEGMENTATION_BACKEND_DP_EXPERIMENTAL or self.shared_split_input
            )
            if detected_language == "ja" and not self.need_word_time_stamp and not skip_legacy_refiner:
                kept, refinement_events = JapaneseSegmentRefiner(
                    max_chars=self.max_line_width
                ).refine(kept, raw_metadata_segments)
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("识别结果缺少可用的词级信息，跳过幻觉检查", exc_info=True)
            self._save_filter_report("metadata_unavailable", [], [], duration)
            self.last_evidence_track = build_from_faster_whisper(
                metadata_segments=None,
                kept_segments=self._make_segments(display_srt),
                raw_srt=srt,
                filter_status="metadata_unavailable",
                hallucination_filter_version=FILTER_VERSION,
                refiner_version=REFINER_VERSION,
                audio_sha256=self.audio_sha256,
                audio_crc32=self.crc32_hex,
                config_hash=self._config_hash(),
                cache_key=self._get_key(),
                model_name=str(self.model_path),
                language=self.language,
                detected_language=detected_language,
                audio_duration_seconds=duration,
                vad_speech_spans=raw_vad_spans,
            )
            return display_srt
        self._save_filter_report("checked", decisions, removed, duration, refinement_events=refinement_events)
        for item in removed:
            if item["decision"] != "retranscribed":
                logger.warning("跳过疑似识别幻觉 %s", json.dumps(item, ensure_ascii=False))
        for item in decisions:
            if item.get("repair_candidate"):
                logger.info("复转写判定 %s", json.dumps(item, ensure_ascii=False))
        if refinement_events:
            changed = self.last_run["hallucination_check"]["refined_boundaries"]
            logger.info("日语断句边界重整 %s 处，另标记 %s 处未调整", changed, len(refinement_events) - changed)
        if self.hallucination_config.diagnostics:
            kept_diag = [
                item for item in decisions
                if item["decision"] == "kept" and not item.get("repair_candidate")
            ]
            if kept_diag:
                logger.info("幻觉检查保留识别候选 %d 条（明细见审计报告）", len(kept_diag))
                for item in kept_diag:
                    logger.debug("保留识别候选 %s", json.dumps(item, ensure_ascii=False))
        final_srt = (self._clean_decoder_spacing(ASRData(kept).to_srt(), detected_language)
                     if removed or refinement_events else display_srt)
        self.last_evidence_track = build_from_faster_whisper(
            metadata_segments=raw_metadata_segments,
            kept_segments=self._make_segments(final_srt),
            raw_srt=srt,
            decisions=decisions,
            refinement_events=refinement_events,
            filter_status="checked",
            hallucination_filter_version=FILTER_VERSION,
            refiner_version="" if skip_legacy_refiner else REFINER_VERSION,
            audio_sha256=self.audio_sha256,
            audio_crc32=self.crc32_hex,
            config_hash=self._config_hash(),
            cache_key=self._get_key(),
            model_name=str(self.model_path),
            language=self.language,
            detected_language=detected_language,
            audio_duration_seconds=duration,
            vad_speech_spans=raw_vad_spans,
        )
        if skip_legacy_refiner:
            self.last_evidence_track.subtitle_projection.projection_version = (
                POST_FILTER_RAW_PROJECTION_VERSION
            )
        return final_srt

    def _resolve_local_ct2_model_dir(self) -> Optional[Path]:
        raw_model = str(self.model_path or "")
        if not raw_model:
            return None
        path = Path(raw_model)
        selected = path.name.removeprefix("faster-whisper-")
        model_root = Path(self.model_dir) if self.model_dir else Path(MODEL_PATH)
        for candidate in (
            path,
            model_root / f"faster-whisper-{selected}",
            model_root / path.name,
        ):
            if (candidate / "model.bin").is_file():
                return candidate.resolve()
        return None

    def _resolve_silero_v4_onnx(self) -> Optional[Path]:
        candidates = []
        if self.faster_whisper_program:
            candidates.append(
                Path(self.faster_whisper_program).resolve().parent
                / "_xxl_data" / "faster_whisper" / "assets" / "silero_v4" / "files" / "silero_vad.onnx"
            )
        if self.model_dir:
            candidates.append(Path(self.model_dir) / "silero_vad_v4.onnx")
        candidates.append(Path(MODEL_PATH) / "silero_vad_v4.onnx")
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        return None

    def _resolve_ct2_worker_spec(self) -> Optional[tuple[Path, Path, Optional[Path]]]:
        if (
            self.device != "cuda"
            or self.ff_mdx_kim2
            or self.ff_speechnorm
            or self.output_format != "srt"
        ):
            return None
        model_dir = self._resolve_local_ct2_model_dir()
        if model_dir is None:
            return None
        silero_v4 = None
        if self.vad_filter:
            if (self.vad_method or "") not in ("", "silero_v4", "silero_v4_fw"):
                return None
            silero_v4 = self._resolve_silero_v4_onnx()
            if silero_v4 is None:
                return None
        python = resolve_ct2_cuda_python()
        if python is None:
            return None
        return python, model_dir, silero_v4

    def _run_ct2_worker(
        self,
        spec: tuple[Path, Path, Optional[Path]],
        wav_path: Path,
        output_path: Path,
        temp_dir: Path,
        callback,
        run_started: float,
    ) -> Optional[str]:
        python, model_dir, silero_v4 = spec
        output_path.unlink(missing_ok=True)
        json_path = output_path.with_suffix(".json") if self._has_word_metadata else None
        if json_path is not None:
            json_path.unlink(missing_ok=True)
        cfg_path = temp_dir / "ct2-worker-config.json"
        cfg_payload = {
            "model_dir": str(model_dir),
            "audio_path": str(wav_path),
            "output_srt": str(output_path),
            "output_json": str(json_path) if json_path is not None else None,
            "compute_type": "float16",
            "language": self.language,
            "vad_filter": bool(self.vad_filter),
            "vad_threshold": float(self.vad_threshold),
            "silero_v4_onnx": str(silero_v4) if silero_v4 is not None else None,
            "one_word": bool(self.one_word),
            "sentence": bool(self.sentence),
            "max_line_width": int(self.max_line_width),
            "max_comma": int(self.max_comma),
            "max_comma_cent": int(self.max_comma_cent),
            "prompt": self.prompt or "",
            "word_timestamps": bool(self._has_word_metadata or self.one_word or self.sentence),
            "beam_size": 5,
            "patience": 1.0,
        }
        cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False), encoding="utf-8")
        cmd = [str(python), "-s", str(Path(__file__).with_name("whisper_gpu_worker.py")), str(cfg_path)]
        logger.info("Faster Whisper 原生 CUDA 12.8 顺序执行命令: %s", subprocess.list2cmdline(cmd))
        label = "CUDA 12.8 顺序解码"
        callback(0, f"准备识别（{label}）")
        started = time.perf_counter()
        tail = deque(maxlen=100)
        first_progress = None
        last_progress = None
        oom = False
        try:
            self.process = start_process(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env=worker_env(cpu_threads=2),
            )
        except OSError as exc:
            check_cancelled()
            logger.warning("原生 CUDA 顺序后端启动失败，回退 Faster-Whisper-XXL：%s", exc)
            return None
        try:
            for output, complete in _read_output(self.process.stdout):
                check_cancelled()
                if complete:
                    tail.append(output)
                    oom = oom or self._is_oom(output)
                    logger.info(output)
                value = _parse_progress(output)
                if value is not None:
                    if first_progress is None:
                        first_progress = time.perf_counter() - started
                    progress = min(int(value), 99)
                    if progress != last_progress:
                        callback(progress, f"语音识别（{label}）")
                        last_progress = progress
                elif last_progress is None:
                    lowered = output.lower()
                    if "loading model" in lowered:
                        callback(0, f"加载模型（{label}）")
                    elif "starting" in lowered and "inference" in lowered:
                        callback(0, f"初始化与预处理（{label}）")
            return_code = self.process.wait()
            check_cancelled()
        finally:
            self.process.stdout.close()
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait()
        success = return_code == 0 and output_path.is_file()
        if not success:
            output_path.unlink(missing_ok=True)
            if json_path is not None:
                json_path.unlink(missing_ok=True)
            reason = "\n".join(tail)[-1000:]
            logger.warning("原生 CUDA 12.8 顺序后端未完成（退出码 %s），回退 Faster-Whisper-XXL：%s", return_code, reason)
            return None
        self.last_run = {
            "engine_release": CT2_WORKER_VERSION,
            "engine_fingerprint": f"{CT2_WORKER_VERSION}:{self.program_info.fingerprint}",
            "engine_backend": CT2_WORKER_VERSION,
            "model": str(self.model_path),
            "device": self.device,
            "vad_threshold": self.vad_threshold,
            "attempts": [{
                "return_code": return_code,
                "seconds": round(time.perf_counter() - started, 3),
                "first_progress_seconds": first_progress, "oom": oom,
            }],
            "seconds": round(time.perf_counter() - run_started, 3),
            "success": True,
        }
        result = self._filter_output(output_path, callback)
        self.last_run["seconds"] = round(time.perf_counter() - run_started, 3)
        logger.info("识别性能 %s", json.dumps(self.last_run, ensure_ascii=False))
        check = self.last_run.get("hallucination_check", {})
        message = f"识别完成（{label}，过滤 {check.get('removed_cues', 0)} 条"
        if check.get("repaired_regions"):
            message += f"，复转写 {check['repaired_regions']} 处"
        if check.get("unresolved_regions"):
            message += f"，{check['unresolved_regions']} 处待人工复核"
        callback(100, message + "）")
        return result

    def _run(self, callback=None) -> str:
        if callback is None:
            callback = lambda x, y: None

        with gpu_worker_slot(self.device == "cuda"), tempfile.TemporaryDirectory(
            prefix="bk-asr-", dir=app_temp_dir()
        ) as temp_path:
            temp_dir = Path(temp_path)
            wav_path = Path(self.audio_path) if self.prepared_dialogue else temp_dir / "audio.wav"
            if not self.prepared_dialogue:
                shutil.copy2(self.audio_path, wav_path)
            destination = Path(self.output_dir) if self.output_dir and self.output_dir != "source" else temp_dir
            output_path = destination / wav_path.with_suffix(".srt").name
            run_started = time.perf_counter()
            if (ct2_spec := self._resolve_ct2_worker_spec()) is not None:
                worker_result = self._run_ct2_worker(ct2_spec, wav_path, output_path, temp_dir, callback, run_started)
                if worker_result is not None:
                    return worker_result

            # Clear stale output before handing the audio to XXL.
            output_path.unlink(missing_ok=True)
            if self._has_word_metadata:
                output_path.with_suffix(".json").unlink(missing_ok=True)
            cmd = self._build_command(wav_path, **(
                {"output_dir": destination} if self.prepared_dialogue else {}
            ))
            logger.info("Faster Whisper 执行命令: %s", subprocess.list2cmdline(cmd))
            label = "顺序解码"
            callback(0, f"准备识别（{label}）")
            started = time.perf_counter()
            tail = deque(maxlen=100)
            oom = False
            first_progress = None
            last_progress = None
            last_separation_status = None
            self.process = start_process(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env=worker_env(),
            )
            # Drain stdout through EOF, including output produced just before exit.
            try:
                for output, complete in _read_output(self.process.stdout):
                    check_cancelled()
                    if complete:
                        tail.append(output)
                        oom = oom or self._is_oom(output)
                        logger.info(output)
                    separation_status = _vocal_separation_status(output)
                    if separation_status is not None:
                        if separation_status != last_separation_status:
                            # The percentage in the message is local to MDX. Recognition has not started.
                            callback(0, separation_status)
                            last_separation_status = separation_status
                        continue
                    value = _parse_progress(output)
                    if value is not None:
                        if first_progress is None:
                            first_progress = time.perf_counter() - started
                        progress = min(int(value), 99)
                        if progress != last_progress:
                            callback(progress, f"语音识别（{label}）")
                            last_progress = progress
                    elif last_progress is None:
                        lowered = output.lower()
                        if "audio filtering is in progress" in lowered:
                            callback(0, "音频预处理中")
                        elif "loading model" in lowered:
                            callback(0, f"加载模型（{label}）")
                        elif "vad" in lowered:
                            callback(0, f"检测语音（{label}）")
                        elif "starting" in lowered and "inference" in lowered:
                            callback(0, f"初始化与预处理（{label}）")
                return_code = self.process.wait()
                check_cancelled()
            finally:
                self.process.stdout.close()
                if self.process.poll() is None:
                    self.process.terminate()
                    self.process.wait()
            self.last_run = {
                "engine_release": self.program_info.release,
                "engine_fingerprint": self.program_info.fingerprint,
                "engine_backend": "xxl",
                "model": str(self.model_path), "device": self.device,
                "vad_threshold": self.vad_threshold,
                "attempts": [{
                    "return_code": return_code,
                    "seconds": round(time.perf_counter() - started, 3),
                    "first_progress_seconds": first_progress, "oom": oom,
                }],
                "seconds": round(time.perf_counter() - run_started, 3),
                "success": return_code == 0 and output_path.is_file(),
            }
            if self.last_run["success"]:
                result = self._filter_output(output_path, callback)
                self.last_run["seconds"] = round(time.perf_counter() - run_started, 3)
                logger.info("识别性能 %s", json.dumps(self.last_run, ensure_ascii=False))
                check = self.last_run.get("hallucination_check", {})
                message = f"识别完成（{label}，过滤 {check.get('removed_cues', 0)} 条"
                if check.get("repaired_regions"):
                    message += f"，复转写 {check['repaired_regions']} 处"
                if check.get("unresolved_regions"):
                    message += f"，{check['unresolved_regions']} 处待人工复核"
                callback(100, message + "）")
                return result
            logger.error("识别性能 %s", json.dumps(self.last_run, ensure_ascii=False))
            reason = "\n".join(tail)[-4000:]
            raise RuntimeError(
                f"Faster Whisper 失败（退出码 {return_code}，{label}）\n"
                + (reason or f"输出文件不存在: {output_path}")
            )

    @staticmethod
    def _is_oom(text: str) -> bool:
        lowered = text.lower()
        return any(token in lowered for token in (
            "out of memory", "out_of_memory", "cublas_status_alloc_failed",
            "cuda_error_memory_allocation",
        ))

    @staticmethod
    def _file_content_fingerprint(path: Path) -> str:
        """Fast content fingerprint (size + head/tail 64KB SHA-256) immune to mtime-only touches."""
        try:
            if not path.is_file():
                return ""
            size = path.stat().st_size
            h = hashlib.sha256()
            chunk = 65536
            with path.open("rb") as fh:
                h.update(fh.read(chunk))
                if size > chunk:
                    fh.seek(max(chunk, size - chunk))
                    h.update(fh.read(chunk))
            return f"{size}:{h.hexdigest()[:16]}"
        except OSError:
            return ""

    def _model_file_fingerprint(self) -> str:
        """Return fast content fingerprint of model.bin when available on disk."""
        raw_model = str(self.model_path or "")
        if not raw_model:
            return ""
        p = Path(raw_model)
        selected = p.name.removeprefix("faster-whisper-")
        model_root = Path(self.model_dir or MODEL_PATH)
        for candidate in (
            p / "model.bin",
            model_root / f"faster-whisper-{selected}" / "model.bin",
            model_root / p.name / "model.bin",
        ):
            fp = self._file_content_fingerprint(candidate)
            if fp:
                return fp
        return ""

    @classmethod
    def _qwen_dir_fingerprint(cls, qwen_dir: Optional[Path]) -> str:
        """Fingerprint all Qwen3-ASR ONNX weights and tokenizer files used by qwen_gap_worker."""
        if qwen_dir is None:
            return ""
        root = Path(qwen_dir)
        parts: List[str] = []
        if root.name == QWEN_GPU_MODEL_FOLDER:
            assets = [*sorted(root.glob("*.safetensors")), *sorted(root.glob("*.json")), root / "merges.txt"]
            return "|".join(f"{asset.name}={cls._file_content_fingerprint(asset)}" for asset in assets)
        for rel in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx"):
            fp = cls._file_content_fingerprint(root / rel)
            if fp:
                parts.append(f"{rel}={fp}")
        tok_dir = root / "tokenizer"
        if tok_dir.is_dir():
            try:
                tok_files = sorted(p for p in tok_dir.rglob("*") if p.is_file())
            except OSError:
                tok_files = []
            for p in tok_files:
                fp = cls._file_content_fingerprint(p)
                if fp:
                    parts.append(f"{p.relative_to(root).as_posix()}={fp}")
        elif tok_dir.is_file():
            fp = cls._file_content_fingerprint(tok_dir)
            if fp:
                parts.append(f"tokenizer={fp}")
        return "|".join(parts)

    def _identity_payload(self, *, native_words=False) -> str:
        cmd = self._build_command("", native_words=native_words)
        language = (self.language or "").split("-")[0].lower()
        qwen_dir = (self._resolve_verify_qwen_dir()
                    if self.hallucination_config.enabled and language in ("", "auto", "ja") else None)
        qwen_fp = self._qwen_dir_fingerprint(qwen_dir)
        if qwen_dir is not None and qwen_dir.name == QWEN_GPU_MODEL_FOLDER:
            qwen_fp = "gpu-verification-v2|" + qwen_fp
        has_pykakasi = (
            importlib.util.find_spec("pykakasi") is not None
            or (Path(APPDATA_PATH) / "gap-review-runtime" / "pykakasi").is_dir()
        )
        repair_version = "multi-file-repair-v2"
        if native_words or self.one_word:
            repair_version += ":native-word-boundaries-v2"
        payload = [
            cmd, self.program_info.fingerprint, FILTER_VERSION, REFINER_VERSION,
            self.hallucination_config.to_dict(), self.phrase_catalog.fingerprint,
            str(self.repair_model), str(qwen_dir or ""), qwen_fp,
            self._model_file_fingerprint(), has_pykakasi,
            repair_version,
        ]
        backend = self.last_run.get("engine_backend")
        if backend == CT2_WORKER_VERSION or (backend is None and self._resolve_ct2_worker_spec() is not None):
            payload.append(CT2_WORKER_VERSION)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _config_hash(self) -> str:
        return hashlib.sha256(self._identity_payload().encode("utf-8")).hexdigest()

    def _get_key(self):
        """获取缓存key"""
        cmd_hash = hashlib.md5(self._identity_payload().encode()).hexdigest()
        return f"{self.crc32_hex}-{cmd_hash}"
