"""Opt-in GPU release check. Run separately from GUI tests with the bundled Python."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("VIDEOCAPTIONER_TEST_OCR_GPU") == "1",
                     "requires NVIDIA NVENC, NVDEC, CUDA and local MangaOCR weights")
class GpuVideoTests(unittest.TestCase):
    def test_video_matrix(self):
        from scripts.ocr_runtime import model_path, package_path
        from scripts import ocr_worker as worker
        from scripts.ocr_layout import OcrOptions
        from scripts.ocr_export import consolidate

        root = Path(__file__).resolve().parents[1]
        ffmpeg = root / "resource/bin/ffmpeg.exe"
        model = model_path(root, root / "AppData/models")
        font = Path(os.environ["WINDIR"]) / "Fonts/msgothic.ttc"
        with tempfile.TemporaryDirectory() as folder, self.subTest(runtime="gpu"):
            from unittest.mock import patch
            with patch.object(sys, "path", [str(package_path(root)), *sys.path]):
                from PIL import Image, ImageDraw, ImageFont

                first = "今日はいい天気です。"
                second = "散歩に行きましょう。"
                reader = None
                for name, w, h, style, region, codec in (
                    ("480", 854, 480, "left", "auto", "h264"),
                    ("540", 960, 540, "left", "auto", "h264"),
                    ("720", 1280, 720, "left", "legacy", "h264"),
                    ("1080", 1920, 1080, "left", "auto", "h264"),
                    ("1440", 2560, 1440, "left", "auto", "h264"),
                    ("2160", 3840, 2160, "left", "auto", "h264"),
                    ("portrait", 720, 1280, "center", "auto", "h264"),
                    ("top", 1920, 1080, "top", "top", "h264"),
                    ("light", 1920, 1080, "light", "center", "h264"),
                    ("lower", 1280, 720, "lower", "left", "h264"),
                    ("two", 1280, 720, "double", "bottom", "h264"),
                    ("10bit", 1280, 720, "left", "auto", "hevc"),
                    ("av1", 1280, 720, "left", "auto", "av1"),
                    ("one", 1280, 720, "single", "auto", "h264"),
                    ("small", 1280, 720, "small", "auto", "h264"),
                    ("custom", 1920, 1080, "light", "custom", "h264"),
                    ("empty", 1280, 720, "empty", "auto", "h264"),
                ):
                    with self.subTest(sample=name):
                        path = Path(folder) / (name + ".mp4")
                        scale = min(h / 720, w / 840)
                        extra = style in ("small", "single")
                        image = Image.new("RGB", (w, h), (95, 80, 110) if extra else (99, 105, 111))
                        draw = ImageDraw.Draw(image)
                        size = round((21 if style == "small" else 32) * scale)
                        face = ImageFont.truetype(str(font), size)
                        center = extra or style in ("top", "light", "center")
                        light = style in ("light", "single")
                        y = {"top": 83, "lower": 650, "center": h / scale - 90}.get(style, 540 if extra else 610)
                        lines = [(y, {"small": "字幕の読み取りテスト", "single": "あ"}.get(style, first))]
                        if style == "double":
                            lines.append((650, second))
                        for pos, line in lines if style != "empty" else []:
                            draw.text((round(w/2 if center else 85*scale), round(pos*scale)), line,
                                      font=face, fill="white" if light else "black",
                                      stroke_fill="black" if light else "white",
                                      stroke_width=2 if style == "small" else round(3*scale),
                                      anchor="mm" if center else "lm")
                        png = path.with_suffix(".png")
                        image.save(png)
                        subprocess.run([str(ffmpeg), "-nostdin", "-loglevel", "error", "-loop", "1",
                                        "-framerate", "10", "-i", str(png), "-frames:v", "12", "-an",
                                        "-pix_fmt", "p010le" if name == "10bit" else "yuv420p",
                                        "-c:v", codec + "_nvenc", "-preset", "p3", "-rc", "constqp",
                                        "-qp", "18", str(path)], check=True, timeout=60)
                        settings = OcrOptions(region=region, style="light" if style == "light" else "auto")
                        if region == "custom":
                            settings = OcrOptions(region="custom", box=(.2, .7, .8, .95), lines=1)
                        clips = list(worker._stable_clips(worker._clips(str(path), settings)))
                        if style == "empty":
                            self.assertEqual(clips, [])
                            continue
                        self.assertTrue(clips)
                        if reader is None:
                            reader = worker._manga_reader(model)
                        rows = consolidate(worker._filter_manga_transitions(worker._batch_cues(clips, reader)))
                        self.assertEqual([(r["start"], r["end"], r["text"]) for r in rows],
                                         [(0, 1200, "\n".join(line for _, line in lines))])
