"""Per-video OCR settings and layout detection. Importable without GPU dependencies."""
from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class OcrOptions:
    region: str = "auto"
    style: str = "auto"
    lines: int = 2
    box: tuple = (0., 0., 1., 1.)
    preview_ms: int | None = None

    def __post_init__(self):
        if self.region not in ("auto", "bottom", "left", "center", "top", "custom", "legacy"):
            raise ValueError("未知的 OCR 位置")
        if self.style not in ("auto", "light", "dark") or self.lines not in (1, 2):
            raise ValueError("未知的 OCR 样式或行数")
        if self.preview_ms is not None and (type(self.preview_ms) is not int or self.preview_ms < 0):
            raise ValueError("试识别起点无效")
        x, y, right, bottom = self.box
        if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
            raise ValueError("字幕区域超出画面")
        if self.region == "custom" and (right - x < .03 or bottom - y < .015):
            raise ValueError("选区太小，请框住整行字幕并留出边距")

    def encode(self):
        return json.dumps(asdict(self), separators=(",", ":"))

    def bounds(self, width, height):
        if self.region == "custom":
            a, b, c, d = self.box
        elif self.region in ("bottom", "left", "center"):
            a, b, c, d = 0., .60, 1., 1.
        elif self.region == "top":
            a, b, c, d = 0., 0., 1., .40
        elif self.region == "legacy":
            a, b, c, d = 70/1280, 590/720, 1230/1280, 670/720
        else:
            a, b, c, d = 0., 0., 1., 1.
        return round(a*width), round(b*height), round(c*width), round(d*height)


def working_size(width, height):
    """Limit detection cost on UHD without stretching vertical or ultrawide video."""
    scale = min(1280 / width, 1600 / height, max(720 / height, 800 / width))
    return max(1, round(width * scale)), max(1, round(height * scale))


def stroke_masks(gray, options, torch):
    """Find strokes between contrasting neighbours, separately for each polarity."""
    result = []
    for style in ("dark", "light"):
        if options.style not in ("auto", style):
            continue
        # Canonical polarity is dark ink on a light outline.
        pixels = gray if style == "dark" else 255 - gray
        mask = torch.zeros_like(gray, dtype=torch.bool)
        threshold = pixels.clamp_min(64 if style == "light" else 98).add(85)
        valid = pixels <= (92 if style == "light" else 154)
        for gap in (2, 3, 5):
            span = gap * 2
            mask[:, gap:-gap] |= (
                torch.minimum(pixels[:, :-span], pixels[:, span:]) >= threshold[:, gap:-gap]
            )
            mask[gap:-gap] |= (
                torch.minimum(pixels[:-span], pixels[span:]) >= threshold[gap:-gap]
            )
        result.append((style, mask & valid))
    return result


def _runs(indices, gap, np):
    if len(indices):
        for cluster in np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1):
            yield int(cluster[0]), int(cluster[-1]) + 1


def _short_bounds(mask, x, y, right, end, np):
    # A narrow kana can have only two vertical strokes above the main body.
    # Extend against local evidence without lowering the whole frame's threshold.
    h = end - y
    top = max(0, y-h)
    strip = mask[top:end+h, max(0, x-3):right+3]
    for a, b in _runs(np.flatnonzero(strip.sum(axis=1) >= 2), 2, np):
        if top+a <= y and top+b >= end and b-a <= 2*h:
            return top+a, top+b
    return y, end


def _candidates(mask, options, np):
    height, width = mask.shape
    counts = mask.sum(axis=1)
    active = np.flatnonzero(counts >= max(4, width // 200))
    for y, end in _runs(active, 2, np):
        h = end - y
        if not 9 <= h <= 100:
            continue
        band = mask[y:end]
        columns = np.flatnonzero(band.sum(axis=0) >= 2)
        for x, right in _runs(columns, max(15, round(h * 1.25)), np):
            w = right - x
            if w < h * .48 or w < 8:
                continue
            if options.region == "left" and x > width * .25:
                continue
            if options.region == "center" and abs((x + right) / 2 - width / 2) > width * .17:
                continue
            ink = band[:, x:right]
            count = int(ink.sum())
            if count < 36 or not .035 <= count / (h * w) <= .52:
                continue
            # Reject sparse scenery and horizontal rules. Text occupies most
            # scan lines and has many changes between ink and background.
            if (ink.any(axis=1).sum() < h * .7 or ink.any(axis=0).sum() < w * .38
                    or (ink[:, 1:] ^ ink[:, :-1]).sum() < max(h * 2, w * 1.5)):
                continue
            score = count * (1.4 if end >= height * .65 else 1.)
            a, b = _short_bounds(mask, x, y, right, end, np) if w <= 2*h else (y, end)
            yield score, (x, a, right, b)


def detect_rows(gray, masks, options):
    """Return upright 40px high rows and position-stable masks for temporal grouping."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation, binary_fill_holes, maximum_filter

    candidates = []
    for style, mask in masks:
        for score, rect in _candidates(mask, options, np):
            x, y, right, end = rect
            area = np.s_[max(0, y-6):end+6, max(0, x-6):right+6]
            crop = gray[area] if style == "dark" else 255 - gray[area]
            # An outline can itself look like opposite-polarity ink. Prefer
            # the strokes enclosed by that outline over its outside edge.
            enclosed = binary_fill_holes(crop >= 185) & mask[area]
            candidates.append((score + 3 * int(enclosed.sum()), rect, style, mask))
    chosen = []
    for score, rect, style, mask in sorted(candidates, key=lambda c: -c[0]):
        x, y, right, end = rect
        h = end - y
        if chosen:
            _, (_, y0, _, y1), _, _ = chosen[0]
            # Opposite-polarity holes in the same glyphs are not a second line.
            if min(y1, end) > max(y0, y) or max(y0, y) - min(y1, end) > max(h, y1-y0):
                continue
            if not .45 <= h / (y1-y0) <= 2.2:
                continue
        chosen.append((score, rect, style, mask))
        if len(chosen) >= options.lines:
            break

    rows, signatures = [], []
    for _, (x, y, right, end), style, mask in sorted(chosen, key=lambda c: c[1][1]):
        h = end - y
        pad = max(3, round(h * .19))
        area = np.s_[max(0, y-pad):end+pad, max(0, x-pad):right+pad]
        crop = gray[area]
        if style == "light":
            crop = 255 - crop
        # Preserve thin strokes and punctuation that don't span the full
        # outline. Only include foreground close to a detected stroke.
        nearby = binary_dilation(mask[area], iterations=max(2, round(h * .12)))
        # Small dark glyphs have fewer pure white border pixels after resizing.
        small = h <= 25 and style == "dark"
        outline = crop >= (130 if small else 183)
        enclosed = binary_fill_holes(outline) & ~outline
        if (enclosed & mask[area]).sum() >= (.5 if small else .75) * mask[area].sum():
            ink = enclosed & nearby
        else:
            contrast = maximum_filter(crop, size=7) - crop
            ink = nearby & (((contrast >= 100) & (crop <= 110)) | (crop < 58))
        glyphs = np.where(ink, np.minimum(crop, 95), 255).astype(np.uint8)
        out_w = max(1, round(glyphs.shape[1] * 40 / glyphs.shape[0]))
        row = Image.fromarray(glyphs).resize((out_w, 40), Image.Resampling.BILINEAR)
        rows.append(np.pad(np.asarray(row), ((0, 0), (2, 2)), constant_values=255))
        signature = np.zeros_like(mask)
        signature[area] = mask[area]
        signatures.append(signature)
    return rows, signatures
