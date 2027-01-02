"""Stage 4: OCR of node labels and free text (edge labels such as "Yes" / "No").

Two engines, chosen with CFG.ocr_engine (or the OCR_ENGINE environment variable):
"tesseract" (default) and "trocr" (handwriting). All cleaning steps below are shared.

Owner: Nell. Adapted from the initial Tesseract version (20 Nov).
What changed, and why (measured on dataset/tuning, see README):
  1. Shape-aware mask: only the inside of the ellipse / diamond / rectangle is read,
     shrunk a little so the outline itself is excluded.
  2. Outline remnants removed: ink blobs that touch the edge of the mask are pieces of
     the shape's border, not letters, so they are erased before OCR.
  3. Line by line: the text block is split into lines (class name, attributes); each line
     is cropped tightly, scaled to ~40 px letters and read in single-line mode (--psm 7),
     with a single-word fall-back (--psm 8).
  4. Junk tokens dropped: words without any letter or digit ("|", "~", "—") are noise.
  5. Free text filtered: a blob counts as text only if it has several separate marks
     (letters) and the OCR returns real characters. Arrow stubs read as "I" are dropped.
"""
import cv2
import numpy as np
import pytesseract

from config import CFG
from schemas import TextRecord
from s3_shapes import connector_mask

# Short labels that are legitimate even with a single character (ER cardinalities).
SHORT_OK = {"1", "n", "m", "*", "0..1", "0..*", "1..*", "0", "N", "M"}


# ---------------------------------------------------------------- helpers

def _shape_mask(shape_type, w, h, shrink):
    """White (255) where text may be, black elsewhere. Same size as the shape's box."""
    mask = np.zeros((h, w), np.uint8)
    if shape_type == "ellipse":
        cv2.ellipse(mask, (w // 2, h // 2), (max(1, w // 2 - shrink), max(1, h // 2 - shrink)),
                    0, 0, 360, 255, -1)
    elif shape_type == "diamond":
        poly = np.array([[w / 2, shrink], [w - shrink, h / 2], [w / 2, h - shrink], [shrink, h / 2]], np.int32)
        cv2.fillPoly(mask, [poly], 255)
    else:                                            # rectangle, rounded_rect, unknown
        mask[shrink:h - shrink, shrink:w - shrink] = 255
    return mask


def _clean_text_image(crop_gray, mask):
    """Keep only the ink that belongs to the text: inside the mask and not touching its edge.
    Returns (clean grey image with white background, tight box of the text) or (None, None)."""
    region = crop_gray.copy()
    region[mask == 0] = 255
    _, ink = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink[mask == 0] = 0

    # A thin ring along the inside of the mask: border remnants always cross it, letters do not.
    ring = cv2.subtract(mask, cv2.erode(mask, np.ones((5, 5), np.uint8)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    H, W = ink.shape
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 4:                                 # specks
            continue
        comp = labels == i
        on_ring = cv2.countNonZero(ring[comp].astype(np.uint8))
        if on_ring:
            cw, ch = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            long_piece = cw >= 0.35 * W or ch >= 0.35 * H   # an arc or a line of the outline
            mostly_edge = on_ring >= 0.3 * area             # a crumb sitting on the edge
            if long_piece or mostly_edge:
                continue                                    # outline piece; a letter that only grazes the edge stays
        keep[comp] = 255
    ys, xs = np.nonzero(keep)
    if len(xs) == 0:
        return None, None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

    # Grey pixels near kept ink stay (anti-aliasing helps Tesseract); everything else becomes white.
    near = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    clean = np.where(near > 0, crop_gray, 255).astype(np.uint8)
    return clean, (x0, y0, x1, y1)


def _tesseract(img, psm, lang):
    data = pytesseract.image_to_data(img, lang=lang, config=f"--psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for word, conf in zip(data["text"], data["conf"]):
        word, conf = word.strip(), float(conf)
        if not word or conf < 0:
            continue
        if not any(ch.isalnum() for ch in word):     # "|", "~", "—": noise, not a word
            continue
        words.append(word)
        confs.append(conf)
    text = " ".join(words)
    score = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return text, score


def _split_lines(clean, box, min_gap=3):
    """Split the text block into lines using the horizontal ink profile (class name, attributes...)."""
    x0, y0, x1, y1 = box
    ink = clean[y0:y1, x0:x1] < 128
    rows = ink.sum(axis=1) > 0
    lines, start, blank = [], None, 0
    for r, has in enumerate(rows):
        if has:
            start = r if start is None else start
            blank = 0
        elif start is not None:
            blank += 1
            if blank >= min_gap:
                lines.append((start, r - blank + 1))
                start, blank = None, 0
    if start is not None:
        lines.append((start, len(rows)))
    if not lines:
        return [box]
    # Accents and umlaut dots (é, í, ä, ü) sit a few pixels above their letter and look like
    # a very thin line of their own. Glue every thin line to the line below it instead of dropping it.
    tallest = max(b - a for a, b in lines)
    merged = []
    pending = None
    for a, b in lines:
        if pending is not None:
            a, pending = pending, None
        if b - a < 0.45 * tallest:
            pending = a                                       # thin: wait for the next line
            continue
        merged.append((a, b))
    if pending is not None and merged:
        merged[-1] = (merged[-1][0], len(rows))               # thin mark below the last line
    return [(x0, y0 + a, x1, y0 + b) for a, b in merged] or [box]


def _read(clean, box, lang):
    """Read a cleaned text block line by line and join the lines with a space."""
    texts, confs = [], []
    for line_box in _split_lines(clean, box):
        t, c = _read_line(clean, line_box, lang)
        if t:
            texts.append(t)
            confs.append(c)
    return " ".join(texts), (sum(confs) / len(confs) if confs else 0.0)


def _read_line(clean, box, lang):
    """OCR one line: tight crop, scale text to ~40 px high, white margin."""
    x0, y0, x1, y1 = box
    pad = 6
    H, W = clean.shape
    block = clean[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    scale = max(1.0, 40.0 / max(1, y1 - y0))         # Tesseract likes letters 30-50 px high
    scale = min(scale, 4.0)
    if scale > 1.05:
        block = cv2.resize(block, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    block = cv2.copyMakeBorder(block, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    if CFG.ocr_engine == "trocr":
        return _trocr(block)
    text, conf = _tesseract(block, 7, lang)          # --psm 7: exactly one line of text
    if not text:
        text, conf = _tesseract(block, 8, lang)      # --psm 8: one single word (second try)
    return text, conf


# ---------------------------------------------------------------- TrOCR (handwriting)

_TROCR = {}


def _trocr(block):
    """Read one text line with TrOCR (Transformer trained on handwritten lines, IAM dataset).
    Returns (text, confidence 0..1). The model is loaded once, on first use.
    Confidence = geometric mean of the probabilities of the generated tokens."""
    if not _TROCR:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        _TROCR["torch"] = torch
        _TROCR["processor"] = TrOCRProcessor.from_pretrained(CFG.trocr_model)
        _TROCR["model"] = VisionEncoderDecoderModel.from_pretrained(CFG.trocr_model).eval()
    torch, processor, model = _TROCR["torch"], _TROCR["processor"], _TROCR["model"]
    from PIL import Image
    image = Image.fromarray(block).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    with torch.no_grad():
        out = model.generate(pixel_values, max_new_tokens=24, num_beams=1,
                             output_scores=True, return_dict_in_generate=True)
    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    conf = float(torch.exp(scores[0].mean())) if scores.numel() else 0.0
    words = [w for w in text.split() if any(ch.isalnum() for ch in w)]   # same noise rule as Tesseract
    return " ".join(words), conf


# ---------------------------------------------------------------- kept for compatibility

def ocr_crop(gray, box, lang):
    """Run Tesseract on one rectangular region. Returns (text, confidence 0..1)."""
    x, y, w, h = [int(v) for v in box]
    H, W = gray.shape
    crop = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
    if crop.size == 0:
        return "", 0.0
    mask = np.full(crop.shape, 255, np.uint8)
    clean, tbox = _clean_text_image(crop, mask)
    if clean is None:
        return "", 0.0
    return _read(clean, tbox, lang)


# ---------------------------------------------------------------- node labels

def ocr_node_labels(gray, shapes):
    records = []
    H, W = gray.shape
    for s in shapes:
        x, y, w, h = [int(v) for v in s.bbox]
        crop = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
        text, conf, where = "", 0.0, None
        if crop.size:
            shrink = max(3, int(0.06 * min(w, h)))   # stay clear of the outline
            mask = _shape_mask(s.shape_type, crop.shape[1], crop.shape[0], shrink)
            clean, tbox = _clean_text_image(crop, mask)
            if clean is not None:
                text, conf = _read(clean, tbox, CFG.ocr_lang)
                x0, y0, x1, y1 = (int(v) for v in tbox)  # text box inside the crop
                where = [max(0, x) + x0, max(0, y) + y0, x1 - x0, y1 - y0]
        records.append(TextRecord(s.shape_id, "node_label", text, text, round(conf, 3), bbox=where))
    return records


# ---------------------------------------------------------------- free text

def find_free_text(binary, shapes):
    mask = connector_mask(binary, shapes)
    # Remove long straight connector lines first, so a label written right next to an arrow
    # ("Yes" beside the arrow leaving a decision) is not merged with it into one tall blob.
    vert = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 45)))
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1)))
    lines = cv2.dilate(cv2.bitwise_or(vert, horiz), np.ones((3, 3), np.uint8))
    mask = cv2.subtract(mask, lines)
    # A wide, short kernel joins letters of the same word into one blob.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    joined = cv2.dilate(mask, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 25 or h < 10 or w / h > 10 or h > 120:
            continue                                 # too small, or a long connector line
        fill = cv2.countNonZero(mask[y:y + h, x:x + w]) / (w * h)
        if fill < 0.08:
            continue                                 # mostly empty: a diagonal line, not text
        # Words are made of several separate marks (letters); an arrow stub is one mark.
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask[y:y + h, x:x + w], connectivity=8)
        marks = sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6)
        if marks < 2:
            continue
        # An arrowhead is symmetric around its line, so the removed line runs through the
        # middle of the blob. A label sits beside the line, so the middle stays free.
        cx0, cx1 = x + int(0.3 * w), x + max(int(0.7 * w), int(0.3 * w) + 1)
        cy0, cy1 = y + int(0.3 * h), y + max(int(0.7 * h), int(0.3 * h) + 1)
        if cv2.countNonZero(lines[cy0:cy1, cx0:cx1]) > 0:
            continue
        boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: (b[1] // 40, b[0]))


def ocr_free_text(gray, boxes):
    out = []
    for i, box in enumerate(boxes, 1):
        x, y, w, h = box
        text, conf = ocr_crop(gray, (x - 4, y - 4, w + 8, h + 8), CFG.ocr_lang)
        letters = sum(ch.isalpha() for ch in text)
        if not (letters >= 2 or text in SHORT_OK):
            continue                                 # not a real word: arrow piece or noise
        if conf < 0.40:
            continue                                 # Tesseract itself is unsure: likely noise
        out.append((TextRecord(f"T{i:03d}", "free_text", text, text, round(conf, 3),
                               bbox=[int(x), int(y), int(w), int(h)]), box))
    return out
