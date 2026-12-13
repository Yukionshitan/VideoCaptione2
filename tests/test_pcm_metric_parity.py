"""Audio aggregates must remain exact for incomplete frames and edge amplitudes."""
from array import array
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import isolated_app_data  # noqa: F401
from app.core.bk_asr.audio_clips import pcm16_metrics


def reference(pcm, rate):
    def db(x):
        return 20 * math.log10(x / 32768) if x else -99.0
    frame = int(.03 * rate)
    rms = math.sqrt(sum(v * v for v in pcm) / len(pcm)) if pcm else 0
    n = len(pcm) // frame
    levels = sorted(sum(v * v for v in pcm[i:i+frame]) / frame for i in range(0, n*frame, frame))
    spread = (db(math.sqrt(levels[int(.9*(n-1))])) - db(math.sqrt(levels[int(.1*(n-1))]))) if n >= 4 else 0.0
    return dict(raw_rms=round(rms, 2), rms_db=round(db(rms), 1), peak_db=round(db(max(map(abs, pcm), default=0)), 1),
                voiced_frame_ratio=round(sum(x >= 33956 for x in levels) / n, 3) if n else 0.0,
                dynamic_range_db=round(spread, 1))


class PCMMetricParityTests(unittest.TestCase):
    def test_mixed_rate_and_incomplete_frames(self):
        rng = random.Random(51)
        for rate in (8000, 16000, 22050, 44100, 48000):
            frame = int(.03 * rate)
            for length in (0, 1, frame-1, frame, frame+1, 4*frame-1, 4*frame, 7*frame+9):
                pcm = array("h", (rng.choice([0, 185, 184, -32768, 32767, -1900]) for _ in range(length)))
                self.assertEqual(pcm16_metrics(pcm, rate), reference(pcm, rate))
