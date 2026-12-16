import hashlib
from itertools import count
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple
import os
import platform
import html

TIMING_ORIGIN_REAL_WORD = "real_word_timestamp"
TIMING_ORIGIN_ESTIMATED = "estimated_timestamp"
TIMING_ORIGIN_UNKNOWN = "unknown_timestamp"
VALID_TIMING_ORIGINS = (
    TIMING_ORIGIN_REAL_WORD,
    TIMING_ORIGIN_ESTIMATED,
    TIMING_ORIGIN_UNKNOWN,
)

BASIS_STATUS_ALIGNED = "aligned"
BASIS_STATUS_PROPOSED_CORRECTION = "proposed_correction"
BASIS_STATUS_SOURCE_CHANGED = "source_changed"
BASIS_STATUS_MISMATCH = "mismatch"
BASIS_STATUS_UNKNOWN = "unknown"
VALID_BASIS_STATUSES = (
    BASIS_STATUS_ALIGNED,
    BASIS_STATUS_PROPOSED_CORRECTION,
    BASIS_STATUS_SOURCE_CHANGED,
    BASIS_STATUS_MISMATCH,
    BASIS_STATUS_UNKNOWN,
)


def handle_long_path(path: str) -> str:
    """处理Windows系统中的长路径问题

    Args:
        path: 原始路径

    Returns:
        处理后的路径
    """
    # 检查是否是Windows系统
    path = os.fspath(path)
    if platform.system() == "Windows":
        # 如果路径长度超过260个字符，添加\\?\前缀
        if len(path) > 260 and not path.startswith("\\\\?\\"):
            # 转换为绝对路径
            abs_path = os.path.abspath(path)
            return f"\\\\?\\{abs_path}"
    return path


SUBTITLE_LAYOUTS = ("原文在上", "译文在上", "仅原文", "仅译文")
UNCERTAIN_FLAG_MARKER = "人工试听存疑"


def is_manual_review_flag(line: str) -> bool:
    line = line.strip()
    return line == UNCERTAIN_FLAG_MARKER or line.startswith((f"{UNCERTAIN_FLAG_MARKER}：", f"{UNCERTAIN_FLAG_MARKER}:"))


def trim_subtitle_ending(
    text: str, *, do_not_translate_rules: Sequence[Any] = (), source_text: str = "",
) -> str:
    # Remove trailing commas/periods/colons/semicolons while keeping ?!… and closing quotes/brackets.
    # Never trims characters inside any Do-Not-Translate protected span (e.g. "U.S.A.", "Co., Ltd.").
    if do_not_translate_rules:
        from app.core.subtitle_processor.term_rules import trim_subtitle_ending_protected

        return trim_subtitle_ending_protected(text, do_not_translate_rules, source_text=source_text)
    return re.sub(r"""[，。；：、,.;:]+(?=[”’」』）)】\]"']*\s*$)""", "", text) or text


def normalize_basis_text(text: str) -> str:
    """Canonical normalization for comparing subtitle text against basis_text_hash."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    return re.sub(r"\s+", " ", normalized)


def compute_basis_text_hash(text: str) -> str:
    """Deterministic SHA-256 fingerprint of the source text version used to generate a translation."""
    canonical = normalize_basis_text(text)
    if not canonical:
        return ""
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_translation_basis_mismatched(current_source: str, basis_text_hash: str) -> bool:
    """Return True when current source text no longer matches the recorded translation basis hash."""
    if not basis_text_hash:
        return False
    return compute_basis_text_hash(current_source) != basis_text_hash


def compute_basis_status(
    current_source: str,
    *,
    translated_text: str = "",
    translation_basis: str = "",
    basis_text_hash: str = "",
    corrected_text: str = "",
) -> str:
    """Compute canonical independent basis_status for a subtitle row."""
    if not str(translated_text or "").strip():
        return ""
    if translation_basis == "proposed_correction" and str(corrected_text or "").strip():
        if basis_text_hash and is_translation_basis_mismatched(corrected_text, basis_text_hash):
            return BASIS_STATUS_MISMATCH
        return BASIS_STATUS_PROPOSED_CORRECTION
    if basis_text_hash:
        if is_translation_basis_mismatched(current_source, basis_text_hash):
            return BASIS_STATUS_SOURCE_CHANGED
        return BASIS_STATUS_ALIGNED
    return BASIS_STATUS_UNKNOWN


def compute_row_content_hash(
    *,
    text: str,
    corrected_text: str = "",
    translated_text: str = "",
    review_status: str = "",
    translation_language: str = "",
) -> str:
    """Deterministic SHA-256 fingerprint of a single subtitle row's editable content."""
    payload = {
        "text": normalize_basis_text(text),
        "corrected_text": normalize_basis_text(corrected_text),
        "translated_text": normalize_basis_text(translated_text),
        "review_status": str(review_status or "").strip(),
        "translation_language": str(translation_language or "").strip(),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def matches_trimmed_correction(correction: str, basis_text: str, basis_hash: str) -> bool:
    """Recognize only the display trim of a recorded, verifiable correction."""
    return bool(
        basis_text and basis_hash
        and compute_basis_text_hash(basis_text) == basis_hash
        and trim_subtitle_ending(basis_text) == correction
    )


def translation_review_note(note, translated):
    """Discard historical optimizer skip messages on successfully translated rows."""
    if not translated or not note:
        return note
    return "\n".join(line for line in note.splitlines() if not line.startswith("已保留校正前原文："))


def _writing_system(line):
    for name, pattern in (("kana", r"[ぁ-ヿ]"), ("hangul", r"[가-힣]"),
                          ("han", r"[一-鿿]"), ("latin", r"[a-zA-Z]"),
                          ("cyrillic", r"[А-я]")):
        if re.search(pattern, line):
            return name
    return None


def _srt_layout_path(path):
    return Path(str(path) + ".layout.json")


def reserve_srt_output(requested: Path, protected: Sequence[Path] = ()) -> Path:
    """Atomically claim an unused .srt path (and matching .srt.layout.json), avoiding collisions."""
    protected_keys = {
        os.path.normcase(os.path.realpath(p))
        for p in protected
        if p is not None and str(p)
    }
    requested = Path(requested)
    requested.parent.mkdir(parents=True, exist_ok=True)
    for version in count(1):
        path = requested if version == 1 else requested.with_stem(f"{requested.stem} ({version})")
        sidecar = _srt_layout_path(path)
        if (
            path.exists()
            or path.is_symlink()
            or sidecar.exists()
            or sidecar.is_symlink()
            or os.path.normcase(os.path.realpath(path)) in protected_keys
        ):
            continue
        try:
            path.touch(exist_ok=False)
        except FileExistsError:
            continue
        return path


def _publish_subtitle_text(path: str, content: str) -> None:
    from app.core.utils.atomic_io import atomic_write_text

    atomic_write_text(path, content, encoding="utf-8")


def _srt_layout_cache_path(content_sha256: str) -> Path:
    from app.config import CACHE_PATH

    return Path(CACHE_PATH) / "srt_layouts" / f"{content_sha256}.json"


def _save_srt_layout(path, content, layout, breaks):
    from app.core.utils.atomic_io import atomic_write_json

    digest = hashlib.sha256(content.encode()).hexdigest()
    metadata = {"sha256": digest, "layout": layout, "breaks": breaks}
    atomic_write_json(_srt_layout_path(path), metadata, keep_backup=False)
    try:
        atomic_write_json(_srt_layout_cache_path(digest), metadata, keep_backup=False)
    except OSError:
        pass


class ASRDataSeg:
    def __init__(
        self, text: str, start_time: int, end_time: int, translated_text: str = "",
        *, corrected_text: str = "", translation_note: str = "", original_asr_text: str = "",
        segment_id: str = "", source_gap_id: str = "",
        translation_basis: str = "", basis_text: str = "",
        basis_text_hash: str = "", basis_status: str = "",
        edit_origin: str = "", review_status: str = "",
        translation_language: str = "", row_version: int = 0,
        timing_origin: str = "", source_word_ids: Optional[List[str]] = None,
        relisten_choice: Optional[dict] = None,
        correction_decision: str = "pending", correction_decision_text: str = "",
    ):
        self.text = text
        self.original_asr_text = original_asr_text
        self.translated_text = translated_text
        self.corrected_text = corrected_text
        self.translation_note = translation_review_note(translation_note, translated_text)
        self.segment_id = segment_id
        self.source_gap_id = source_gap_id
        self.translation_basis = translation_basis
        self.basis_text = basis_text
        self.basis_text_hash = basis_text_hash
        self.basis_status = basis_status
        self.relisten_choice = dict(relisten_choice) if isinstance(relisten_choice, dict) else {}
        self.edit_origin = edit_origin
        self.review_status = review_status
        self.correction_decision = correction_decision if correction_decision in ("accepted", "rejected") else "pending"
        self.correction_decision_text = str(correction_decision_text or "") if self.correction_decision != "pending" else ""
        self.translation_language = translation_language
        self.row_version = int(row_version or 0)
        self.timing_origin = timing_origin if timing_origin in VALID_TIMING_ORIGINS else ""
        self.source_word_ids = [str(wid) for wid in (source_word_ids or ()) if wid]
        self.start_time = start_time
        self.end_time = end_time

    def copy_with(self, **changes) -> "ASRDataSeg":
        """Return a copy of this segment preserving all lineage and review metadata."""
        fields = {
            "text": self.text,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "translated_text": self.translated_text,
            "corrected_text": self.corrected_text,
            "translation_note": self.translation_note,
            "original_asr_text": self.original_asr_text,
            "segment_id": self.segment_id,
            "source_gap_id": self.source_gap_id,
            "translation_basis": self.translation_basis,
            "basis_text": self.basis_text,
            "basis_text_hash": self.basis_text_hash,
            "basis_status": self.basis_status,
            "edit_origin": self.edit_origin,
            "relisten_choice": dict(self.relisten_choice),
            "review_status": self.review_status,
            "correction_decision": self.correction_decision,
            "correction_decision_text": self.correction_decision_text,
            "translation_language": self.translation_language,
            "row_version": self.row_version,
            "timing_origin": self.timing_origin,
            "source_word_ids": list(self.source_word_ids),
        }
        unknown = set(changes) - set(fields)
        if unknown:
            raise TypeError(
                f"ASRDataSeg.copy_with() got unexpected keyword arguments: {sorted(unknown)}"
            )
        fields.update(changes)
        return ASRDataSeg(**fields)

    @property
    def has_stale_translation(self) -> bool:
        if not (self.translated_text or "").strip():
            return False
        stale = (BASIS_STATUS_SOURCE_CHANGED, BASIS_STATUS_MISMATCH)
        return self.basis_status in stale or compute_basis_status(
            self.text, translated_text=self.translated_text, translation_basis=self.translation_basis,
            basis_text_hash=self.basis_text_hash or compute_basis_text_hash(self.basis_text),
            corrected_text=self.corrected_text,
        ) in stale

    def to_srt_ts(self) -> str:
        """Convert to SRT timestamp format"""
        return f"{self._ms_to_srt_time(self.start_time)} --> {self._ms_to_srt_time(self.end_time)}"

    def to_lrc_ts(self) -> str:
        """Convert to LRC timestamp format"""
        return f"[{self._ms_to_lrc_time(self.start_time)}]"

    def to_ass_ts(self) -> Tuple[str, str]:
        """Convert to ASS timestamp format"""
        return self._ms_to_ass_ts(self.start_time), self._ms_to_ass_ts(self.end_time)

    def _ms_to_lrc_time(self, ms: int) -> str:
        seconds = ms / 1000
        minutes, seconds = divmod(seconds, 60)
        return f"{int(minutes):02}:{seconds:.2f}"

    @staticmethod
    def _ms_to_srt_time(ms: int) -> str:
        """Convert milliseconds to SRT time format (HH:MM:SS,mmm)"""
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02},{int(milliseconds):03}"

    @staticmethod
    def _ms_to_ass_ts(ms: int) -> str:
        """Convert milliseconds to ASS timestamp format (H:MM:SS.cc)"""
        total_seconds, milliseconds = divmod(ms, 1000)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        centiseconds = int(milliseconds / 10)
        return f"{int(hours):01}:{int(minutes):02}:{int(seconds):02}.{centiseconds:02}"

    @property
    def transcript(self) -> str:
        """Return segment text"""
        return self.text

    @property
    def is_manually_ignored(self) -> bool:
        return self.review_status == "ignored" and self.edit_origin == "user_edited"

    @property
    def is_reviewed_ignored(self) -> bool:
        return self.review_status == "ignored" and self.edit_origin in ("user_edited", "agent_reviewed")

    def __str__(self) -> str:
        return f"ASRDataSeg({self.text}, {self.start_time}, {self.end_time})"


_SRT_STAMP = r"(\d{2,}):([0-5]\d):([0-5]?\d)[,.](\d{3})"
_SRT_INTERVAL = re.compile(_SRT_STAMP + r"[ \t]+-->[ \t]+" + _SRT_STAMP)


def read_srt_cues(content: str) -> List[ASRDataSeg]:
    """Read numbered, monolingual SRT in file order for strict artifact checks."""
    def milliseconds(parts):
        h, m, s, ms = map(int, parts)
        return ((h * 60 + m) * 60 + s) * 1000 + ms

    content = content.removeprefix("\ufeff").strip()
    result = []
    for index, block in enumerate(re.split(r"\n\s*\n", content) if content else [], 1):
        lines = block.splitlines()
        if len(lines) < 3 or lines[0].strip() != str(index):
            raise ValueError(f"SRT 第 {index} 块缺少正文或序号错位")
        stamp = _SRT_INTERVAL.fullmatch(lines[1].strip())
        if not stamp:
            raise ValueError(f"SRT 第 {index} 块时间戳格式错误")
        if any(_SRT_INTERVAL.fullmatch(line.strip()) for line in lines[2:]):
            raise ValueError(f"SRT 第 {index} 块含多个时间戳，缺少分隔行")
        start = milliseconds(stamp.groups()[:4])
        end = milliseconds(stamp.groups()[4:])
        if end <= start or (result and start < result[-1].start_time):
            raise ValueError(f"SRT 第 {index} 块时间戳无效或倒序")
        result.append(ASRDataSeg("\n".join(lines[2:]), start, end))
    return result


class ASRData:
    def __init__(
        self,
        segments: List[ASRDataSeg],
        *,
        evidence_track: Any = None,
        timing_origin: str = "",
    ):
        # 去除 segments.text 为空的
        filtered_segments = [seg for seg in segments if seg.text and seg.text.strip()]
        filtered_segments.sort(key=lambda x: x.start_time)
        self.segments = filtered_segments
        self.file_layout = None
        self.evidence_track = evidence_track
        if timing_origin in VALID_TIMING_ORIGINS:
            self.timing_origin = timing_origin
        elif evidence_track is not None and getattr(evidence_track, "timing_origin", "") in VALID_TIMING_ORIGINS:
            self.timing_origin = evidence_track.timing_origin
        elif any(seg.timing_origin == TIMING_ORIGIN_ESTIMATED for seg in filtered_segments):
            self.timing_origin = TIMING_ORIGIN_ESTIMATED
        elif filtered_segments and all(seg.timing_origin == TIMING_ORIGIN_REAL_WORD for seg in filtered_segments):
            self.timing_origin = TIMING_ORIGIN_REAL_WORD
        else:
            self.timing_origin = TIMING_ORIGIN_UNKNOWN

    def has_reliable_word_timestamps(self) -> bool:
        """Return True ONLY when timestamps come from verified real word-level ASR output."""
        if self.timing_origin == TIMING_ORIGIN_ESTIMATED:
            return False
        if any(seg.timing_origin == TIMING_ORIGIN_ESTIMATED for seg in self.segments):
            return False
        if self.evidence_track is not None:
            return bool(self.evidence_track.is_reliable_word_timing())
        return self.timing_origin == TIMING_ORIGIN_REAL_WORD

    def __iter__(self):
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)

    def has_data(self) -> bool:
        """Check if there are any utterances"""
        return len(self.segments) > 0

    def is_word_timestamp(self) -> bool:
        """
        判断是否是字级时间戳
        规则：
        1. 对于英文，每个segment应该只包含一个单词
        2. 对于中文，每个segment应该只包含一个汉字
        3. 允许20%的误差率
        """
        if not self.segments:
            return False

        valid_segments = 0
        total_segments = len(self.segments)

        for seg in self.segments:
            text = seg.text.strip()
            # 检查是否只包含一个英文单词或一个汉字
            if (len(text.split()) == 1 and text.isascii()) or len(text.strip()) <= 2:
                valid_segments += 1
        return (valid_segments / total_segments) >= 0.8

    def split_to_word_segments(self) -> "ASRData":
        """
        将当前ASRData中的每个segment按字词分割，并按音素计算时间戳
        每4个字符视为一个音素单位进行时间分配

        Returns:
            ASRData: 包含分割后字词级别segments的新ASRData实例
        """
        CHARS_PER_PHONEME = 4  # 每个音素包含的字符数
        new_segments = []

        for seg in self.segments:
            text = seg.text
            duration = seg.end_time - seg.start_time

            # 匹配所有有效字符（包括数字和各种语言）
            pattern = (
                # 以单词形式出现的语言(连续提取)
                r"[a-zA-Z\u00c0-\u00ff\u0100-\u017f']+"  # 拉丁字母及其变体(英语、德语、法语等)
                r"|[\u0400-\u04ff]+"  # 西里尔字母(俄语等)
                r"|[\u0370-\u03ff]+"  # 希腊语
                r"|[\u0600-\u06ff]+"  # 阿拉伯语
                r"|[\u0590-\u05ff]+"  # 希伯来语
                r"|\d+"  # 数字
                # 以单字形式出现的语言(单字提取)
                r"|[\u4e00-\u9fff]"  # 中文
                r"|[\u3040-\u309f]"  # 日文平假名
                r"|[\u30a0-\u30ff]"  # 日文片假名
                r"|[\uac00-\ud7af]"  # 韩文
                r"|[\u0e00-\u0e7f][\u0e30-\u0e3a\u0e47-\u0e4e]*"  # 泰文基字符及其音标组合
                r"|[\u0900-\u097f]"  # 天城文(印地语等)
                r"|[\u0980-\u09ff]"  # 孟加拉语
                r"|[\u0e80-\u0eff]"  # 老挝文
                r"|[\u1000-\u109f]"  # 缅甸文
            )
            words = re.finditer(pattern, text)
            words_list = list(words)

            if not words_list:
                continue

            # 计算总音素数
            total_phonemes = sum(
                math.ceil(len(w.group()) / CHARS_PER_PHONEME) for w in words_list
            )
            time_per_phoneme = duration / max(total_phonemes, 1)  # 防止除零

            current_time = seg.start_time
            for word_match in words_list:
                word = word_match.group()
                # 计算当前词的音素数
                word_phonemes = math.ceil(len(word) / CHARS_PER_PHONEME)
                word_duration = int(time_per_phoneme * word_phonemes)

                # 创建新的字词级segment（显式标记为估算时间戳，禁止作为可靠声学证据）
                word_end_time = min(current_time + word_duration, seg.end_time)
                new_segments.append(
                    ASRDataSeg(
                        text=word,
                        start_time=current_time,
                        end_time=word_end_time,
                        timing_origin=TIMING_ORIGIN_ESTIMATED,
                    )
                )

                current_time = word_end_time

        self.segments = new_segments
        self.timing_origin = TIMING_ORIGIN_ESTIMATED
        return self

    def remove_punctuation(
        self,
        *,
        clean_monolingual_source=False,
        do_not_translate_rules: Sequence[Any] = (),
    ) -> "ASRData":
        """Trim editable columns and optionally the only text in a Chinese monolingual file."""
        clean_source = clean_monolingual_source and not any(
            seg.translated_text or re.search(r"[ぁ-ヿ가-힣]", seg.text) for seg in self.segments
        )
        for seg in self.segments:
            if seg.review_status in ("frozen", "ignored"):
                continue
            seg.translated_text = trim_subtitle_ending(
                seg.translated_text, do_not_translate_rules=do_not_translate_rules, source_text=seg.text
            )
            correction = seg.corrected_text
            seg.corrected_text = trim_subtitle_ending(
                correction, do_not_translate_rules=do_not_translate_rules, source_text=seg.text
            )
            if (
                seg.corrected_text != correction
                and seg.translation_basis == "proposed_correction"
                and matches_trimmed_correction(seg.corrected_text, seg.basis_text or correction, seg.basis_text_hash)
            ):
                seg.basis_text = seg.corrected_text
                seg.basis_text_hash = compute_basis_text_hash(seg.corrected_text)
            # A monolingual Chinese subtitle has only the source column.
            if clean_source and not seg.corrected_text and _writing_system(seg.text) == "han":
                seg.text = trim_subtitle_ending(
                    seg.text, do_not_translate_rules=do_not_translate_rules
                )
        return self

    def save(
        self, save_path: str, ass_style: str = None, layout: str = "原文在上"
    ) -> None:
        """
        Save the ASRData to a file

        Args:
            save_path: 保存路径
            ass_style: ASS样式字符串,为空则使用默认样式
            layout: 字幕布局,可选值["原文在上", "译文在上", "仅原文", "仅译文"]
        """
        # 处理Windows长路径问题
        save_path = handle_long_path(save_path)

        # 创建目录
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        if save_path.endswith(".srt"):
            self.to_srt(save_path=save_path, layout=layout)
        elif save_path.endswith(".txt"):
            self.to_txt(save_path=save_path, layout=layout)
        elif save_path.endswith(".json"):
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(self.to_json(), f, ensure_ascii=False)
        elif save_path.endswith(".ass"):
            self.to_ass(save_path=save_path, style_str=ass_style, layout=layout)
        elif save_path.lower().endswith(".vtt"):
            self.to_vtt(save_path=save_path, layout=layout)
        else:
            raise ValueError(f"Unsupported file extension: {save_path}")

    def _visible_segments(self, layout=None):
        return (
            seg for seg in self.segments
            if seg.review_status != "ignored"
            and (layout != "仅译文" or (seg.translated_text or "").strip())
        )

    @staticmethod
    def output_files(path):
        """Files that must be rolled back together when saving a subtitle."""
        output = Path(path)
        yield output
        yield ASRData._ignored_rows_path(output)
        if output.suffix.lower() == ".srt":
            yield _srt_layout_path(output)

    @staticmethod
    def _ignored_rows_path(path):
        from app.config import CACHE_PATH

        identity = os.path.normcase(os.path.realpath(path))
        return Path(CACHE_PATH) / "ignored_subtitle_rows" / (hashlib.sha256(os.fsencode(identity)).hexdigest() + ".json")

    def _save_ignored_rows(self, path, content, layout=None):
        """Keep editor rows associated with this exact exported file."""
        target = self._ignored_rows_path(path)
        translation_only = layout == "仅译文"
        hidden = self.segments if translation_only else [
            seg for seg in self.segments if seg.review_status == "ignored"
        ]
        if not hidden:
            target.unlink(missing_ok=True)
            return
        from app.core.subtitle_processor.translation_state import atomic_write_json

        atomic_write_json(target, {
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
            "mtime_ns": Path(path).stat().st_mtime_ns,
            "rows": ASRData(hidden).to_json(),
            "translation_only": translation_only,
        }, keep_backup=False)

    def to_txt(self, save_path=None, layout: str = "原文在上") -> str:
        """Convert to plain text subtitle format (without timestamps)"""
        result = []
        for seg in self._visible_segments(layout):
            # 检查是否有换行符
            original = seg.text
            translated = seg.translated_text

            # 根据字幕类型组织文本
            if layout == "原文在上":
                text = f"{original}\n{translated}" if translated else original
            elif layout == "译文在上":
                text = f"{translated}\n{original}" if translated else original
            elif layout == "仅原文":
                text = original
            elif layout == "仅译文":
                text = translated
            else:
                text = seg.transcript
            result.append(text)
        text = "\n".join(result)
        if save_path:
            # 处理Windows长路径问题
            save_path = handle_long_path(save_path)

            with open(save_path, "w", encoding="utf-8") as f:
                f.write("\n".join(result))
        return text

    def to_srt(self, layout: str = "原文在上", save_path=None) -> str:
        """Convert to SRT subtitle format"""
        srt_lines = []
        breaks = []
        multiline = False
        visible_segments = (seg for seg in self._visible_segments(layout) if seg.end_time > seg.start_time)
        for n, seg in enumerate(visible_segments, 1):
            # 检查是否有换行符
            original = seg.text
            translated = seg.translated_text

            # 根据字幕类型组织文本
            if layout == "原文在上":
                text = f"{original}\n{translated}" if translated else original
            elif layout == "译文在上":
                text = f"{translated}\n{original}" if translated else original
            elif layout == "仅原文":
                text = original
            elif layout == "仅译文":
                text = translated
            else:
                text = seg.transcript

            multiline |= "\n" in text
            first = translated if layout == "译文在上" else original
            breaks.append(first.count("\n") + 1 if translated and layout in SUBTITLE_LAYOUTS[:2] else 0)
            srt_lines.append(f"{n}\n{seg.to_srt_ts()}\n{text}\n")

        srt_text = "\n".join(srt_lines)
        if save_path:
            # 处理Windows长路径问题
            save_path = handle_long_path(save_path)

            _publish_subtitle_text(save_path, srt_text)
            self._save_ignored_rows(save_path, srt_text, layout)
            if multiline:
                _save_srt_layout(save_path, srt_text, layout, breaks)
            else:
                _srt_layout_path(save_path).unlink(missing_ok=True)
        return srt_text

    def to_lrc(self, save_path=None) -> str:
        """Convert to LRC subtitle format"""
        raise NotImplementedError("LRC format is not supported")

    def to_json(self) -> dict:
        result_json = {}
        for i, segment in enumerate(self.segments, 1):
            # 检查是否有换行符
            original = segment.text
            translated = segment.translated_text

            result_json[str(i)] = {
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "original_subtitle": original,
                "translated_subtitle": translated,
            }
            if segment.corrected_text and segment.corrected_text != original:
                result_json[str(i)]["corrected_text"] = segment.corrected_text
            if segment.translation_note:
                result_json[str(i)]["translation_note"] = segment.translation_note
            if segment.original_asr_text:
                result_json[str(i)]["original_asr_text"] = segment.original_asr_text
            if segment.segment_id:
                result_json[str(i)]["segment_id"] = segment.segment_id
            if segment.source_gap_id:
                result_json[str(i)]["source_gap_id"] = segment.source_gap_id
            if segment.translation_basis:
                result_json[str(i)]["translation_basis"] = segment.translation_basis
            if segment.basis_text:
                result_json[str(i)]["basis_text"] = segment.basis_text
            if segment.basis_text_hash:
                result_json[str(i)]["basis_text_hash"] = segment.basis_text_hash
            if segment.basis_status:
                result_json[str(i)]["basis_status"] = segment.basis_status
            if segment.correction_decision != "pending":
                result_json[str(i)]["correction_decision"] = segment.correction_decision
                result_json[str(i)]["correction_decision_text"] = segment.correction_decision_text
            if segment.relisten_choice:
                result_json[str(i)]["relisten_choice"] = dict(segment.relisten_choice)
            if segment.edit_origin:
                result_json[str(i)]["edit_origin"] = segment.edit_origin
            if segment.translation_language:
                result_json[str(i)]["translation_language"] = segment.translation_language
            if segment.review_status:
                result_json[str(i)]["review_status"] = segment.review_status
            if segment.row_version:
                result_json[str(i)]["row_version"] = segment.row_version
            if segment.timing_origin:
                result_json[str(i)]["timing_origin"] = segment.timing_origin
            if segment.source_word_ids:
                result_json[str(i)]["source_word_ids"] = list(segment.source_word_ids)
        return result_json

    def to_ass(
        self, style_str: str = None, layout: str = "原文在上", save_path: str = None,
        *, video_width: int = 1280, video_height: int = 720,
    ) -> str:
        """转换为ASS字幕格式

        Args:
            style_str: ASS样式字符串,为空则使用默认样式
            layout: 字幕布局,可选值["译文在上", "原文在上", "仅原文", "仅译文"]

        Returns:
            ASS格式字幕内容
        """
        if not style_str:
            style_str = (
                "[V4+ Styles]\n"
                "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
                "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
                "Alignment,MarginL,MarginR,MarginV,Encoding\n"
                "Style: Default,MicrosoftYaHei-Bold,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,"
                "0,0,1,2,0,2,10,10,15,1\n"
                "Style: Secondary,MicrosoftYaHei-Bold,30,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,"
                "0,0,1,2,0,2,10,10,15,1"
            )

        ass_content = (
            "[Script Info]\n"
            "; Script generated by VideoCaptioner\n"
            f"; VideoCaptioner Layout: {layout}\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {video_width}\n"
            f"PlayResY: {video_height}\n\n"
            f"{style_str}\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )

        dialogue_template = "Dialogue: 0,{},{},{},,0,0,0,,{}\n"
        for seg in self._visible_segments(layout):
            if seg.end_time <= seg.start_time:
                continue
            start_time, end_time = seg.to_ass_ts()
            if start_time == end_time:
                continue
            original = seg.text.replace("\n", r"\N")
            translated = seg.translated_text.replace("\n", r"\N")

            # 检查是否有译文
            has_translation = bool(translated and translated.strip())

            if layout == "译文在上":
                if has_translation:
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Secondary", original
                    )
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", translated
                    )
                else:
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", original
                    )
            elif layout == "原文在上":
                if has_translation:
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Secondary", translated
                    )
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", original
                    )
                else:
                    ass_content += dialogue_template.format(
                        start_time, end_time, "Default", original
                    )
            elif layout == "仅原文":
                ass_content += dialogue_template.format(
                    start_time, end_time, "Default", original
                )
            elif layout == "仅译文":
                ass_content += dialogue_template.format(
                    start_time, end_time, "Default", translated
                )

        if save_path:
            # 处理Windows长路径问题
            save_path = handle_long_path(save_path)

            _publish_subtitle_text(save_path, ass_content)
            self._save_ignored_rows(save_path, ass_content, layout)
        return ass_content

    def to_vtt(self, save_path=None, layout: str = "原文在上") -> str:
        """转换为WebVTT字幕格式

        Args:
            save_path: 可选的保存路径

        Returns:
            str: WebVTT格式的字幕内容
        """
        cues = ["WEBVTT\n"]
        for seg in self._visible_segments(layout):
            if seg.end_time <= seg.start_time:
                continue
            text = ASRData([seg]).to_txt(layout=layout)
            text = "\n".join(line for line in text.splitlines() if line.strip())
            start = seg._ms_to_srt_time(seg.start_time).replace(",", ".")
            end = seg._ms_to_srt_time(seg.end_time).replace(",", ".")
            cues.append(f"{len(cues)}\n{start} --> {end}\n{html.escape(text, quote=False)}\n")
        result = "\n".join(cues)
        if save_path:
            Path(handle_long_path(str(save_path))).write_text(result, encoding="utf-8")
            self._save_ignored_rows(save_path, result, layout)
        return result

    def merge_segments(self, start_index: int, end_index: int, merged_text: str = None):
        """合并从 start_index 到 end_index 的段（包含）。"""
        if (
            start_index < 0
            or end_index >= len(self.segments)
            or start_index > end_index
        ):
            raise IndexError("无效的段索引。")
        merged_start_time = self.segments[start_index].start_time
        merged_end_time = self.segments[end_index].end_time
        if merged_text is None:
            merged_text = "".join(
                seg.text for seg in self.segments[start_index : end_index + 1]
            )
        merged_seg = ASRDataSeg(merged_text, merged_start_time, merged_end_time)
        # 替换 segments[start_index:end_index+1] 为 merged_seg
        self.segments[start_index : end_index + 1] = [merged_seg]

    def merge_with_next_segment(self, index: int) -> None:
        """合并指定索引的段与下一个段。"""
        if index < 0 or index >= len(self.segments) - 1:
            raise IndexError("索引超出范围或没有下一个段可合并。")
        current_seg = self.segments[index]
        next_seg = self.segments[index + 1]
        merged_text = f"{current_seg.text} {next_seg.text}"
        merged_seg = ASRDataSeg(merged_text, current_seg.start_time, next_seg.end_time)
        self.segments[index] = merged_seg
        # 删除下一个段
        del self.segments[index + 1]

    def optimize_timing(self, threshold_ms: int = 1000) -> "ASRData":
        """优化字幕显示时间，如果相邻字幕段之间的时间间隔小于阈值，
        则将交界点设置为两段字幕的中间时间点

        Args:
            threshold_ms: 时间间隔阈值(毫秒)，默认800ms

        Returns:
            返回自身以支持链式调用
        """
        if self.is_word_timestamp():
            return self

        if not self.segments:
            return self

        for i in range(len(self.segments) - 1):
            current_seg = self.segments[i]
            next_seg = self.segments[i + 1]

            # 计算时间间隔
            time_gap = next_seg.start_time - current_seg.end_time

            # 如果间隔小于阈值，将交界点设置为 3/4 时间点
            if (
                0 <= time_gap < threshold_ms
                and current_seg.end_time > current_seg.start_time
                and next_seg.end_time > next_seg.start_time
            ):
                mid_time = (
                    current_seg.end_time + next_seg.start_time
                ) // 2 + time_gap // 4
                current_seg.end_time = mid_time
                next_seg.start_time = mid_time

        if self.evidence_track is not None and hasattr(self.evidence_track, "sync_projection_timings"):
            self.evidence_track.sync_projection_timings(self.segments, adjusted_by="optimize_timing")

        return self

    def __str__(self):
        return self.to_txt()

    @staticmethod
    def from_subtitle_file(
        file_path: str, layout: str = None, *, include_ignored: bool = False,
        srt_fallback_layout: str | None = None,
    ) -> "ASRData":
        """从文件路径加载ASRData实例

        Args:
            file_path: 字幕文件路径，支持.srt、.vtt、.ass、.json格式

        Returns:
            ASRData: 解析后的ASRData实例

        Raises:
            ValueError: 不支持的文件格式或文件读取错误
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="gbk")

        suffix = file_path.suffix.lower()

        name_layout = next((name for name in SUBTITLE_LAYOUTS if file_path.stem.endswith("-" + name)), None)
        if suffix == ".srt":
            breaks = None
            digest = hashlib.sha256(content.encode()).hexdigest()
            # Identical SRT bytes may have different source/translation boundaries.
            for meta_path in (_srt_layout_path(file_path), _srt_layout_cache_path(digest)):
                try:
                    if not meta_path.is_file():
                        continue
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (isinstance(meta, dict) and meta.get("sha256") == digest
                            and meta.get("layout") in SUBTITLE_LAYOUTS and layout in (None, meta["layout"])
                            and isinstance(meta.get("breaks"), list)
                            and all(type(n) is int and n >= 0 for n in meta["breaks"])):
                        layout, breaks = meta["layout"], meta["breaks"]
                        break
                except (OSError, ValueError):
                    pass
            file_layout = layout or name_layout or srt_fallback_layout
            data = ASRData.from_srt(content, file_layout, breaks)
            data.file_layout = file_layout
        elif suffix == ".vtt":
            data = ASRData.from_vtt(content)
        elif suffix == ".ass":
            data = ASRData.from_ass(content, layout=layout, filename_layout=name_layout)
        elif suffix == ".json":
            return ASRData.from_json(json.loads(content))
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")

        if include_ignored:
            target = ASRData._ignored_rows_path(file_path)
            if target.is_file():
                try:
                    saved = json.loads(target.read_text(encoding="utf-8"))
                    if (saved.get("mtime_ns") == file_path.stat().st_mtime_ns
                            and saved["sha256"] == hashlib.sha256(content.encode()).hexdigest()):
                        hidden = ASRData.from_json(saved["rows"])
                        if saved.get("translation_only") is True:
                            data = hidden
                        else:
                            data = ASRData(data.segments + [seg for seg in hidden if seg.review_status == "ignored"])
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    pass
        return data

    @staticmethod
    def from_json(json_data: dict) -> "ASRData":
        """从JSON数据创建ASRData实例"""
        segments = []
        for i in sorted(json_data.keys(), key=int):
            segment_data = json_data[i]
            segment = ASRDataSeg(
                text=segment_data["original_subtitle"],
                translated_text=segment_data["translated_subtitle"],
                start_time=segment_data["start_time"],
                end_time=segment_data["end_time"],
                corrected_text=segment_data.get("corrected_text", ""),
                translation_note=segment_data.get("translation_note", ""),
                original_asr_text=segment_data.get("original_asr_text", ""),
                segment_id=segment_data.get("segment_id", ""),
                source_gap_id=segment_data.get("source_gap_id", ""),
                translation_basis=segment_data.get("translation_basis", ""),
                basis_text=segment_data.get("basis_text", ""),
                basis_text_hash=segment_data.get("basis_text_hash", ""),
                basis_status=segment_data.get("basis_status", ""),
                edit_origin=segment_data.get("edit_origin", ""),
                relisten_choice=segment_data.get("relisten_choice"),
                correction_decision=segment_data.get("correction_decision", "pending"),
                correction_decision_text=segment_data.get("correction_decision_text", ""),
                review_status=segment_data.get("review_status", ""),
                translation_language=segment_data.get("translation_language", ""),
                row_version=segment_data.get("row_version", 0),
                timing_origin=segment_data.get("timing_origin", ""),
                source_word_ids=segment_data.get("source_word_ids"),
            )
            segments.append(segment)
        return ASRData(segments)

    @staticmethod
    def from_srt(srt_str: str, layout: str = None, breaks=None) -> "ASRData":
        """Read cues independently so untranslated cues do not flatten bilingual ones."""
        segments = []
        for block in re.split(r"\n\s*\n", srt_str.strip()):
            lines = block.splitlines()
            if len(lines) < 3:
                continue
            stamp = _SRT_INTERVAL.match(lines[1].strip())
            if not stamp:
                continue
            parts = list(map(int, stamp.groups()))
            units = (3600000, 60000, 1000, 1)
            start = sum(v * unit for v, unit in zip(parts[:4], units))
            end = sum(v * unit for v, unit in zip(parts[4:], units))
            segments.append(ASRDataSeg("\n".join(lines[2:]), start, end))

        has_kana = any(
            _writing_system(line) == "kana"
            for seg in segments
            for line in seg.text.splitlines()
        )

        _chinese_only_trad_chars = frozenset("們麼這沒裡怎")

        def _looks_non_japanese_han(line: str) -> bool:
            if _writing_system(line) != "han":
                return False
            if any(ch in _chinese_only_trad_chars for ch in line):
                return True
            try:
                line.encode("cp932")
                return False
            except UnicodeEncodeError:
                return True

        def _script(line: str):
            ws = _writing_system(line)
            if has_kana and ws == "han":
                return "zh_han" if _looks_non_japanese_han(line) else "ja_cjk"
            if has_kana and ws == "kana":
                return "ja_cjk"
            return ws

        single_scripts = {_writing_system(seg.text) for seg in segments if "\n" not in seg.text} - {None}
        all_pairs = bool(segments) and all(seg.text.count("\n") == 1 for seg in segments)
        has_file_bilingual_evidence = False
        if layout is None:
            pair_lines = [seg.text.splitlines() for seg in segments if seg.text.count("\n") == 1]
            if any(
                (s1 := _script(lines[0])) and (s2 := _script(lines[1])) and s1 != s2
                for lines in pair_lines
            ):
                has_file_bilingual_evidence = True
            elif all_pairs and not has_kana:
                has_file_bilingual_evidence = True

        for index, seg in enumerate(segments):
            lines = seg.text.splitlines()
            if breaks is not None and len(breaks) == len(segments):
                split = breaks[index]
            elif layout in SUBTITLE_LAYOUTS[:2]:
                split = 1
            elif layout is None and len(lines) == 2:
                # Without metadata, mixed files need evidence of two languages in this cue.
                first, second = _script(lines[0]), _script(lines[1])
                split = int(
                    (all_pairs and has_file_bilingual_evidence)
                    or bool(first and second and first != second)
                )
            else:
                split = 0
            if 0 < split < len(lines):
                upper, lower = "\n".join(lines[:split]), "\n".join(lines[split:])
                lower_is_source = layout == "译文在上"
                if layout is None and len(single_scripts) == 1:
                    lower_is_source = _writing_system(lower) in single_scripts and _writing_system(upper) not in single_scripts
                seg.text, seg.translated_text = (lower, upper) if lower_is_source else (upper, lower)
        return ASRData(segments)

    @staticmethod
    def from_vtt(vtt_str: str) -> "ASRData":
        """Read WebVTT cues with optional identifiers and MM:SS timestamps."""
        segments = []
        timestamp = r"(?:(\d{2,}):)?(\d{2}):(\d{2})\.(\d{3})"
        pattern = re.compile(timestamp + r"\s*-->\s*" + timestamp)
        for block in re.split(r"\n\s*\n", vtt_str.lstrip("\ufeff").replace("\r\n", "\n")):
            lines = block.strip().splitlines()
            if not lines or re.match(r"^(WEBVTT|NOTE|STYLE|REGION)(?:\s|$)", lines[0]):
                continue
            for index, line in enumerate(lines):
                match = pattern.match(line)
                if match:
                    parts = [int(value or 0) for value in match.groups()]
                    start = sum(v * unit for v, unit in zip(parts[:4], (3600000, 60000, 1000, 1)))
                    end = sum(v * unit for v, unit in zip(parts[4:], (3600000, 60000, 1000, 1)))
                    if end <= start:
                        break
                    body = "\n".join(lines[index + 1:])
                    # Rolling YouTube cues may repeat the previous line before
                    # the new line containing inline word timestamps.
                    inline = re.compile(r"<((?:\d{2,}:)?\d{2}:\d{2}\.\d{3})>")
                    body_lines = body.splitlines()
                    if (len(body_lines) > 1 and inline.search(body_lines[-1]) and segments
                            and segments[-1].end_time >= start):
                        previous = "".join(seg.text for seg in segments[-64:])
                        prefix = html.unescape(re.sub(r"<[^>]+>", "", "".join(body_lines[:-1])))
                        if prefix.strip() and "".join(previous.split()).endswith("".join(prefix.split())):
                            body = body_lines[-1]
                    cursor = start
                    parts = inline.split(body)
                    for offset in range(0, len(parts), 2):
                        boundary = end
                        if offset + 1 < len(parts):
                            stamp = parts[offset + 1].replace(".", ":").split(":")
                            boundary = sum(int(v) * unit for v, unit in
                                           zip(reversed(stamp), (1, 1000, 60000, 3600000)))
                            boundary = max(cursor, min(end, boundary))
                        text = html.unescape(re.sub(r"<[^>]+>", "", parts[offset])).strip()
                        if text and boundary > cursor:
                            segments.append(ASRDataSeg(text, cursor, boundary))
                        cursor = boundary
                    break
        return ASRData(segments)

    @staticmethod
    def from_youtube_vtt(vtt_str: str) -> "ASRData":
        return ASRData.from_vtt(vtt_str)

    @staticmethod
    def from_ass(ass_str: str, layout: str = None, filename_layout: str = None) -> "ASRData":
        """
        从ASS格式的字符串创建ASRData实例。

        :param ass_str: 包含ASS格式字幕的字符串
        :return: ASRData实例
        """
        segments = []
        ass_time_pattern = re.compile(
            r"Dialogue: \d+,(\d+:\d{2}:\d{2}\.\d{2}),(\d+:\d{2}:\d{2}\.\d{2}),(.*?),.*?,\d+,\d+,\d+,.*?,(.*?)$"
        )

        def parse_ass_time(time_str: str) -> int:
            """将ASS时间戳转换为毫秒"""
            hours, minutes, seconds = time_str.split(":")
            seconds, centiseconds = seconds.split(".")
            return (
                int(hours) * 3600000
                + int(minutes) * 60000
                + int(seconds) * 1000
                + int(centiseconds) * 10
            )

        generated = "; Script generated by VideoCaptioner" in ass_str
        marker = re.search(r"^; VideoCaptioner Layout: (.+)$", ass_str, re.MULTILINE)
        saved_layout = marker.group(1).strip() if marker else None
        layout = layout or (saved_layout if saved_layout in SUBTITLE_LAYOUTS else filename_layout) or "原文在上"
        # Our writer emits Secondary followed immediately by Default for a bilingual cue.
        previous_secondary = None
        for line in ass_str.splitlines():
            match = ass_time_pattern.match(line)
            if not match:
                continue
            start, end = map(parse_ass_time, match.groups()[:2])
            style = match.group(3).strip()
            text = re.sub(r"\{[^}]*\}", "", match.group(4)).replace(r"\N", "\n").strip()
            if not text:
                previous_secondary = None
                continue
            if (previous_secondary and style == "Default"
                    and (start, end) == (previous_secondary.start_time, previous_secondary.end_time)):
                if layout == "译文在上":
                    previous_secondary.translated_text = text
                else:
                    previous_secondary.translated_text, previous_secondary.text = previous_secondary.text, text
                previous_secondary = None
                continue
            seg = ASRDataSeg(text, start, end)
            segments.append(seg)
            previous_secondary = seg if generated and layout in SUBTITLE_LAYOUTS[:2] and style == "Secondary" else None

        return ASRData(segments)


if __name__ == "__main__":
    from pathlib import Path

    # 示例：从SRT文件创建ASRData并转换为ASS格式
    srt_file_path = "示例路径/字幕文件.srt"
    asr_data = ASRData.from_srt(Path(srt_file_path).read_text(encoding="utf-8"))
    print(
        asr_data.to_ass(
            style_str="示例样式字符串", save_path=srt_file_path.replace(".srt", ".ass")
        )
    )
