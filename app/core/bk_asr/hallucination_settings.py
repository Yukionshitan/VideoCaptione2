"""Serializable settings shared by tasks, the filter and its UI."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class HallucinationConfig:
    enabled: bool = True
    gap_seconds: float = 2.0
    long_gap_seconds: float = 3.0
    low_probability: float = 0.15
    weak_word_ratio: float = 0.5
    anomaly_threshold: float = 3.0
    known_only: bool = False
    tail_relaxation: bool = False
    tail_window_seconds: float = 60.0
    tail_gap_seconds: float = 1.0
    supplementary_signals: bool = False
    compression_ratio_threshold: float = 2.4
    repeat_min_count: int = 3
    japanese_timing_boost: bool = False
    japanese_long_word_seconds: float = 6.0
    diagnostics: bool = False

    def __post_init__(self):
        ranges = {
            "gap_seconds": (0.1, 10), "long_gap_seconds": (0.1, 30),
            "low_probability": (0.01, 0.99), "weak_word_ratio": (0.1, 1),
            "anomaly_threshold": (0.5, 20), "tail_window_seconds": (1, 300),
            "tail_gap_seconds": (0.1, 10), "compression_ratio_threshold": (1, 10),
            "repeat_min_count": (2, 10), "japanese_long_word_seconds": (3, 15),
        }
        for name, (minimum, maximum) in ranges.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"防幻觉参数 {name} 必须在 {minimum}–{maximum} 之间")

    def to_dict(self):
        return asdict(self)


_DEFAULTS = {key: value for key, value in HallucinationConfig().to_dict().items()
             if key not in ("enabled", "diagnostics")}
FILTER_PRESETS = {
    "保守": dict(_DEFAULTS),
    "均衡": {**_DEFAULTS, "gap_seconds": 1.5, "tail_relaxation": True,
             "tail_gap_seconds": 1.5, "supplementary_signals": True},
    "积极": {**_DEFAULTS, "gap_seconds": 1.0, "low_probability": 0.2,
             "anomaly_threshold": 2.5, "tail_relaxation": True,
             "tail_window_seconds": 120.0, "supplementary_signals": True,
             "japanese_timing_boost": True},
}
