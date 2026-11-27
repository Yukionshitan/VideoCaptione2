from dataclasses import asdict, dataclass
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


_NON_VERBAL_RE = re.compile(
    r"^(?:[\s\W_]+|[笑哈呵嘻嘿呜嗯啊哦呃唔唉诶欸哎呀哟喂wW]+|"
    r"[はふうあえおんっー〜～・…]+|\([^)]{1,12}\)|\[[^\]]{1,12}\]|\*[^*]{1,12}\*)$"
)


def truncate_preview(text: str, limit: int = 240) -> str:
    """Compact single-line preview for UI labels and log lines."""
    compact = re.sub(r"\s+", " ", (text or "")).strip()
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)] + "…"


def looks_like_nonverbal_or_filler(text: str) -> bool:
    """Heuristic check for laughter, filler utterances, or punctuation-only lines."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if "笑" in stripped and len(stripped.replace("笑", "").strip("。！!？?、,.… ")) == 0:
        return True
    if len(stripped) <= 2 and not re.search(r"[0-9A-Za-z]", stripped):
        return True
    return bool(_NON_VERBAL_RE.fullmatch(stripped))


def format_row_keys(keys: Sequence[str], max_items: int = 6) -> str:
    """Format 1-based row keys cleanly, e.g. '第 34 行' or '第 31–40 行（共 10 行）'."""
    unique: List[str] = []
    seen = set()
    for key in keys:
        k = str(key).strip()
        if k and k not in seen:
            seen.add(k)
            unique.append(k)
    if not unique:
        return ""
    if len(unique) == 1:
        return f"第 {unique[0]} 行"
    if all(k.isdigit() for k in unique):
        nums = sorted(int(k) for k in unique)
        if nums[-1] - nums[0] + 1 == len(nums):
            return f"第 {nums[0]}–{nums[-1]} 行（共 {len(nums)} 行）"
        ordered = [str(n) for n in nums]
    else:
        ordered = unique
    if len(ordered) <= max_items:
        return f"第 {'、'.join(ordered)} 行（共 {len(ordered)} 行）"
    head = "、".join(ordered[:max_items])
    return f"第 {head} 等 {len(ordered)} 行"


def stage_display_name(stage: str) -> str:
    return {
        "optimize": "字幕校正",
        "translate": "字幕翻译",
        "split": "字幕断句",
    }.get(stage, "字幕处理")


@dataclass
class RowFailure:
    """Structured diagnostic information for a single subtitle row."""

    row_key: str
    stage: str
    reason: str
    original_text: str = ""
    returned_value: str = ""
    suggestion: str = ""

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


class SubtitleValidationError(ValueError):
    """ValueError subclass preserving backward compatibility while carrying row diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "optimize",
        failed_rows: Optional[Iterable[RowFailure]] = None,
        raw_response: str = "",
        suggestion: str = "",
    ):
        super().__init__(message)
        self.stage = stage
        self.failed_rows: List[RowFailure] = list(failed_rows or [])
        self.raw_response = raw_response
        self.suggestion = suggestion


class SubtitleProcessError(RuntimeError):
    """RuntimeError subclass carrying structured failure details for UI highlighting and skipping."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "optimize",
        failed_rows: Optional[Iterable[RowFailure]] = None,
        chunk_range: Optional[Tuple[str, str]] = None,
        raw_response: str = "",
        suggestion: str = "",
        skippable: bool = True,
    ):
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.failed_rows: List[RowFailure] = list(failed_rows or [])
        self.chunk_range = chunk_range
        self.raw_response = raw_response
        self.suggestion = suggestion
        self.skippable = skippable

    @property
    def failed_keys(self) -> List[str]:
        return [item.row_key for item in self.failed_rows]

    def to_payload(self) -> Dict:
        return {
            "stage": self.stage,
            "message": self.message,
            "failed_rows": [item.to_dict() for item in self.failed_rows],
            "chunk_range": list(self.chunk_range) if self.chunk_range else [],
            "raw_response": self.raw_response,
            "suggestion": self.suggestion,
            "skippable": bool(self.skippable and self.failed_rows),
        }
