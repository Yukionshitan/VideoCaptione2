"""Japanese hard subtitles. NVDEC and MangaOCR must both run on NVIDIA."""
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ocr_runtime import package_path
from scripts.ocr_layout import OcrOptions, detect_rows, stroke_masks, working_size


def _gpu_crop(frame, torch, options=None):
    if frame.format.name != "cuda":
        raise RuntimeError("NVDEC 未返回 GPU 视频帧，已停止识别")
    # PyAV 18 does not accept a CUDA stream in __dlpack__. NVDEC shares
    # torch's primary context. Synchronize before borrowing the Y plane.
    torch.cuda.synchronize()
    plane = torch.from_dlpack(frame.planes[0].__dlpack__())
    if not plane.is_cuda or plane.ndim != 2 or plane.dtype not in (torch.uint8, torch.uint16):
        raise RuntimeError("需要 NVDEC 的 8 位或 10 位亮度平面")
    if plane.shape != (frame.height, frame.width):
        raise RuntimeError("硬解帧尺寸与视频不匹配")
    rotation = frame.rotation
    if rotation % 90:
        raise RuntimeError("请先将视频旋转到正向")
    if rotation:
        plane = plane.rot90(rotation // 90)
    options = options or OcrOptions()
    height, width = plane.shape
    x, y, right, bottom = options.bounds(width, height)
    if options.region == "legacy":
        out_w, out_h = 1160, 80
    else:
        w, h = working_size(width, height)
        out_w, out_h = round((right-x)*w/width), round((bottom-y)*h/height)
    if min(out_w, out_h, right-x, bottom-y) < 10:
        raise ValueError("字幕选区太小，请重新框选")
    gray = plane[y:bottom, x:right].float()
    # NVDEC P010 stores 10-bit Y in the high bits of uint16.
    if plane.dtype == torch.uint16:
        gray.mul_(1 / 256 if frame.color_range != 2 else 255 / 65472)
    if frame.color_range != 2:
        gray = (gray - 16) * (255 / 219)
    if gray.shape != (out_h, out_w):
        gray = torch.nn.functional.interpolate(
            gray[None, None], (out_h, out_w), mode="bilinear", align_corners=False
        )[0, 0]
    gray = gray.clamp_(0, 255).byte()
    if options.region != "legacy":
        masks = stroke_masks(gray, options, torch)
        return detect_rows(gray.cpu().numpy(), [(s, m.cpu().numpy()) for s, m in masks], options)
    return _classic_rows(gray.reshape(2, 40, -1), torch)


def _classic_rows(gray, torch):
    """Keep the original two fixed strips and thresholds for existing projects."""
    import numpy as np

    white = gray > 214
    mask = torch.zeros_like(white)
    mask[:, :, 3:-3] = white[:, :, :-6] & white[:, :, 6:]
    mask[:, 3:-3] |= white[:, :-6] & white[:, 6:]
    mask &= gray < 182
    rows, masks = [], []
    for row, stroke in zip(gray.cpu().numpy(), mask.cpu().numpy()):
        cols = np.flatnonzero(stroke.sum(0) >= 2)
        if not len(cols) or cols[0] > 65:
            break
        gaps = np.flatnonzero(np.diff(cols) > 50)
        end = int(cols[gaps[0] if len(gaps) else -1]) + 9
        stroke[:, end:] = False
        if stroke.sum() < 32:
            break
        rows.append(row[:, :end])
        masks.append(stroke)
    return rows, masks


def _video_stream(container):
    for stream in container.streams.video:
        if not stream.disposition & type(stream.disposition).attached_pic:
            return stream
    raise ValueError("未找到视频流，请选择视频文件")


def _frames(video, options):
    import av
    from av.codec.hwaccel import HWAccel

    accel = HWAccel("cuda", allow_software_fallback=False, is_hw_owned=True,
                    options={"primary_ctx": "1"})
    # PyAV chooses libdav1d by default for AV1. Select the hardware-capable
    # native decoder explicitly, preserving the container's original PTS.
    with av.open(video) as probe:
        source = _video_stream(probe)
        native_av1 = source.codec_context.codec.id == av.Codec("av1", "r").id
    with av.open(video, hwaccel=None if native_av1 else accel) as container:
        stream = _video_stream(container)
        context = stream.codec_context
        if native_av1:
            decoder = av.CodecContext.create("av1", "r", hwaccel=accel)
            decoder.extradata = context.extradata
            decoder.width, decoder.height = stream.width, stream.height
            decoder.pix_fmt = context.pix_fmt
            decoder.thread_count = 1
            context = decoder
        if not context.is_hwaccel:
            raise RuntimeError("该视频无法使用 NVIDIA NVDEC 硬解，已停止 OCR")
        origin = stream.start_time or 0
        time_base = stream.time_base
        if options.preview_ms:
            container.seek(origin + int(options.preview_ms / 1000 / time_base), stream=stream)
        duration = max(1, round(1000 / (stream.average_rate or 30)))
        for packet in container.demux(stream):
            for frame in context.decode(packet):
                if frame.pts is None:
                    continue
                ms = round((frame.pts - origin) * time_base * 1000)
                if ms >= (options.preview_ms or 0):
                    yield ms, duration, frame


def _samples(video, options):
    import torch

    reported = -1
    target = options.preview_ms or 0
    last = None
    stop = options.preview_ms + 8000 if options.preview_ms is not None else None
    for ms, duration, frame in _frames(video, options):
        if stop is not None and ms >= stop:
            last = stop
            break
        last = ms + duration
        if ms < target:
            continue
        target = ms // 200 * 200 + 200
        if ms // 5000 != reported:
            reported = ms // 5000
            print(f"NVDEC {ms}", file=sys.stderr, flush=True)
        rows, masks = _gpu_crop(frame, torch, options)
        yield ms, rows, masks
    if last is None:
        raise ValueError("未读取到有效视频帧，请检查时间轴或试识别起点")
    yield last, [], []


def _clips(video, options=None):
    start = 0
    previous = []
    frames = []
    for last, rows, masks in _samples(video, options or OcrOptions()):
        same = len(masks) == len(previous) and all(
            m.shape == p.shape and (m ^ p).sum() < 0.27 * (m | p).sum()
            for m, p in zip(masks, previous)
        )
        if not same:
            if frames and last > start:
                yield start, last, frames, previous
            previous, start, frames = masks, last, []
        if rows and (not same or len(frames) == 1):
            frames.append(rows)


def _stable_clips(clips):
    """Use a stable neighbour for a one-sample fade with matching stroke locations."""
    pending = None
    for current in clips:
        if pending is not None:
            a, b, frames, masks = pending
            c, d, next_frames, next_masks = current
            if (b == c and min(b - a, d - c) <= 210 and max(b - a, d - c) >= 600
                    and len(masks) == len(next_masks)):
                short, stable = (masks, next_masks) if b - a < d - c else (next_masks, masks)
                if all(x.shape == y.shape and (x & y).sum() >= 0.60 * x.sum() and x.sum() < 0.94 * y.sum()
                       for x, y in zip(short, stable)):
                    pending = (a, d, next_frames if b - a < d - c else frames, stable)
                    continue
            yield pending[:3]
        pending = current
    if pending is not None:
        yield pending[:3]


def _prepare_manga(row, np, fill_holes):
    # White outlines enclose foreground strokes even against a busy background.
    white = row > 215
    ink = fill_holes(white) & ~white
    glyphs = 255 - np.clip((230 - row.astype("int16")) * 3, 0, 255).astype("uint8")
    glyphs[~ink] = 255
    if ink.sum() < 25:
        return None
    # Fold the very wide row at low-ink columns for the square ViT input.
    width = glyphs.shape[1]
    cuts = [0]
    while width - cuts[-1] > 8 * 33:
        center = cuts[-1] + 7 * 33
        band = glyphs[:, center - 16:center + 17]
        cost = (255 - band).sum(0) + np.abs(np.arange(-16, 17)) * 12
        cuts.append(center - 16 + int(cost.argmin()))
    cuts.append(width)
    out = np.full(((len(cuts) - 1) * 44 + 4, max(np.diff(cuts)) + 8), 255, "uint8")
    for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
        out[4 + i * 44:44 + i * 44, 4:4 + right - left] = glyphs[:, left:right]
    return out


def _manga_reader(model):
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_fill_holes
    if not torch.cuda.is_available():
        raise RuntimeError("MangaOCR 需要可用的 NVIDIA CUDA 显卡，已停止识别，不会回退到 CPU")
    from transformers import VisionEncoderDecoderModel

    torch.set_num_threads(4)
    net = VisionEncoderDecoderModel.from_pretrained(
        str(model), local_files_only=True, weights_only=True, trust_remote_code=False
    ).eval().to("cuda", dtype=torch.float16)
    if any(not p.is_cuda for p in net.parameters()):
        raise RuntimeError("MangaOCR 未完整加载至 GPU")
    vocab = (model / "vocab.txt").read_text(encoding="utf8").splitlines()
    cfg = net.generation_config
    if (len(vocab) != net.config.decoder.vocab_size or
            vocab[:5] != ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] or
            (cfg.decoder_start_token_id, cfg.eos_token_id) != (2, 3)):
        raise ValueError("MangaOCR 模型与日文字典不匹配")
    print("MangaOCR CUDA FP16: " + torch.cuda.get_device_name(), file=sys.stderr, flush=True)

    @torch.inference_mode()
    def read(rows):
        images, indices = [], []
        results = [("", 0.0)] * len(rows)
        for i, row in enumerate(rows):
            gray = _prepare_manga(row, np, binary_fill_holes)
            if gray is not None:
                indices.append(i)
                images.append(np.asarray(Image.fromarray(gray).resize((224, 224), Image.Resampling.BILINEAR)))
        if not images:
            return results
        x = torch.from_numpy(np.stack(images)).to("cuda", dtype=torch.float16)
        x = x.unsqueeze(1).repeat(1, 3, 1, 1) / 127.5 - 1
        generated = net.generate(x, max_new_tokens=64, num_beams=4, do_sample=False,
                                 return_dict_in_generate=True, output_scores=True)
        if not generated.sequences.is_cuda:
            raise RuntimeError("MangaOCR 未在 CUDA 上推理")
        scores = net.compute_transition_scores(generated.sequences, generated.scores,
                                               generated.beam_indices, normalize_logits=True)
        for idx, seq, probs in zip(indices, generated.sequences.tolist(), scores.exp().tolist()):
            tokens = [(vocab[k], p) for k, p in zip(seq[1:], probs) if k >= 15]
            if tokens:
                text = "".join(t for t, _ in tokens).replace("...", "…")
                score = sum(p for _, p in tokens) / len(tokens)
                if 1 in seq or 3 not in seq:
                    score = 0.0
                if score >= 0.55:
                    results[idx] = (text, round(score, 4))
        return results
    return read


def _filter_manga_transitions(rows):
    """Reject isolated punctuation on a one-frame fade; keep short spoken text."""
    import re
    dots = re.compile(r"[.・…]+")
    pending = []
    for row in rows:
        if (row["end"] - row["start"] <= 210 and row["confidence"] < 0.8
                and dots.fullmatch(row["text"])):
            continue
        pending.append(row)
        if len(pending) == 3:
            a, b, c = pending
            if (a["end"] == b["start"] and b["end"] == c["start"]
                    and b["end"] - b["start"] <= 210 and a["text"] == c["text"]
                    and dots.sub("…", a["text"]) == dots.sub("…", b["text"])):
                pending = [dict(a, end=c["end"])]
            else:
                yield pending.pop(0)
    yield from pending


def _batch_cues(clips, read):
    predictions = iter(read([row for _, _, frames in clips for rows in frames for row in rows]))
    for start, end, frames in clips:
        # Frames in a stable clip share a stroke mask per line. Prefer one
        # complete frame, but don't discard the row positions on partial reads.
        readings = [[next(predictions) for _ in rows] for rows in frames]
        complete = [frame for frame in readings if all(text for text, _ in frame)]
        if complete:
            lines = max(complete, key=lambda frame: min(score for _, score in frame))
        else:
            lines = []
            for column in zip(*readings, strict=True):
                valid = [pair for pair in column if pair[0]]
                if valid:
                    lines.append(max(valid, key=lambda pair: pair[1]))
        if lines:
            yield dict(start=start, end=end, text="\n".join(t for t, _ in lines),
                       confidence=min(p for _, p in lines))


def _scan(video, model, backend, options=None):
    sys.path.insert(0, str(package_path(Path(__file__).resolve().parents[1])))
    if backend != "manga":
        raise ValueError("仅支持 MangaOCR CUDA，已禁用 CPU 引擎")
    # Open NVDEC before PyTorch initializes the primary context with
    # incompatible flags. Keep the decoder alive throughout inference.
    from itertools import chain
    clips = _stable_clips(_clips(video) if options is None else _clips(video, options))
    first = next(clips, None)
    if first is None:
        return
    read = _manga_reader(model)
    limit = 16
    pending = []
    for clip in chain((first,), clips):
        pending.append(clip)
        if sum(len(rows) for _, _, frames in pending for rows in frames) >= limit:
            yield from _batch_cues(pending, read)
            pending.clear()
    if pending:
        yield from _batch_cues(pending, read)


def scan(video, model, backend="manga", options=None):
    rows = _scan(video, model, backend) if options is None else _scan(video, model, backend, options)
    yield from _filter_manga_transitions(rows)


if __name__ == "__main__":
    options = OcrOptions(**json.loads(sys.argv[4])) if len(sys.argv) > 4 else OcrOptions()
    try:
        for cue in scan(sys.argv[1], Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "manga", options):
            print(json.dumps(cue, ensure_ascii=False), flush=True)
    except ImportError as exc:
        raise RuntimeError(f"OCR GPU 组件缺失或版本不匹配，请检查运行环境（{exc}）") from exc
