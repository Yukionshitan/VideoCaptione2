"""Validate and publish OCR results without model dependencies in the GUI process."""
import json
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


def consolidate(rows):
    cues = []
    last_end = 0
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError("OCR 返回数据格式错误")
        row = raw.copy()
        if (type(row.get("start")) is not int or type(row.get("end")) is not int
                or row["start"] < 0 or row["end"] <= row["start"]
                or not isinstance(row.get("text"), str) or not row["text"].strip()):
            raise ValueError("无效的 OCR 时间轴或空字幕")
        if type(row.get("confidence")) not in (float, int) or not 0 <= row["confidence"] <= 1:
            raise ValueError("OCR 评分必须在 0 到 1 之间")
        if row["start"] < last_end:
            raise ValueError("OCR 时间轴重叠")
        last_end = row["end"]
        if row["text"].strip() in ("(", "（", "「", "『", "【"):
            continue
        if cues and 0 < row["start"] - cues[-1]["end"] <= 800:
            prev = cues[-1]
            # A single flash before a stable duplicate. Don't fill the blank gap.
            if (prev["text"] == row["text"] and len(row["text"]) >= 6
                    and prev["end"] - prev["start"] <= 210 and row["end"] - row["start"] >= 1000):
                cues[-1] = row
                continue
        if cues and row["start"] == cues[-1]["end"]:
            prev = cues[-1]
            short, long = sorted((prev, row), key=lambda x: x["end"] - x["start"])
            # Collapse a transition frame only when the longer reading contains it.
            partial = (short["end"] - short["start"] <= 400
                       and long["end"] - long["start"] >= 600
                       and len(short["text"]) >= 5
                       and long["text"].startswith(short["text"]))
            equivalent = (unicodedata.normalize("NFC", prev["text"]).translate(_PARENS)
                          == unicodedata.normalize("NFC", row["text"]).translate(_PARENS))
            fade = (short["end"] - short["start"] <= 210
                    and long["end"] - long["start"] >= 1000
                    and min(len(short["text"]), len(long["text"])) >= 16
                    and short["confidence"] < 0.85 and long["confidence"] >= 0.97
                    and short["text"][:4] == long["text"][:4]
                    and SequenceMatcher(None, short["text"], long["text"]).ratio() >= 0.78)
            if partial or equivalent or fade:
                cues[-1] = dict(long, start=prev["start"], end=row["end"])
                continue
        cues.append(row)
    if not cues:
        raise ValueError("未识别到字幕。请在有字幕的片段试识别，检查选区和文字样式")
    # A transient second-line digit over an otherwise unchanged cue can come
    # from the moving background. Require matching text on both sides.
    merged = []
    for row in cues:
        if len(merged) >= 2:
            left, middle = merged[-2:]
            if (left["end"] == middle["start"] and middle["end"] == row["start"]
                    and left["text"] == row["text"]
                    and middle["end"] - middle["start"] <= 200
                    and middle["confidence"] < 0.9
                    and middle["text"][:-1] == left["text"] + "\n"
                    and middle["text"][-1].isdigit()):
                merged.pop()
                left["end"] = row["end"]
                continue
        merged.append(row)
    return merged


_PARENS = str.maketrans("()", "（）")


def export(rows, requested, *, backend="manga", gpu="", options=None):
    from app.core.bk_asr.asr_data import ASRData, ASRDataSeg, reserve_srt_output

    if backend != "manga":
        raise ValueError("仅支持 MangaOCR CUDA")
    model, device = "MangaOCR", "CUDA FP16"
    cues = consolidate(rows)
    segments = [ASRDataSeg(r["text"], r["start"], r["end"]) for r in cues]
    data = ASRData(segments)
    review = sum(r["confidence"] < 0.9 for r in cues)
    # A previous run may have left only the evidence file. Claim both
    # names exclusively and release only the reservation made by this run.
    protected = []
    while True:
        output = reserve_srt_output(Path(requested), protected)
        evidence = output.with_suffix(".srt.ocr.json")
        try:
            file = evidence.open("x", encoding="utf8")
        except FileExistsError:
            output.unlink(missing_ok=True)
            protected.append(output)
            continue
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        break
    try:
        with file:
            json.dump(dict(model=model, device=device, gpu=gpu, decoder="NVDEC", sample_ms=200,
                           settings=json.loads(options.encode()) if options else {}, cues=cues),
                      file, ensure_ascii=False, indent=2)
        data.to_srt(layout="仅原文", save_path=str(output))
    except BaseException:
        evidence.unlink(missing_ok=True)
        for path in ASRData.output_files(output):
            Path(path).unlink(missing_ok=True)
        raise
    return output, len(cues), review
