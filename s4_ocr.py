import cv2
import numpy as np
import pytesseract
from config import CFG
from schemas import TextRecord
from s3_shapes import connector_mask


def _mask_outside_diamond(gray, bbox):
    """Paint everything outside a diamond's outline white, so only the text inside is read."""
    x, y, w, h = bbox
    H, W = gray.shape
    poly = np.array([[x + w / 2, y], [x + w, y + h / 2],
                     [x + w / 2, y + h], [x, y + h / 2]], np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    out = gray.copy()
    out[mask == 0] = 255
    return out


def ocr_crop(gray, box, lang):
    """Run Tesseract on one region. Returns (text, confidence between 0 and 1)."""
    x, y, w, h = box
    H, W = gray.shape
    crop = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
    if crop.size == 0:
        return "", 0.0
    # Tesseract works better on larger text with a white margin.
    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    data = pytesseract.image_to_data(big, lang=lang, config="--psm 6",
                                     output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for word, conf in zip(data["text"], data["conf"]):
        conf = float(conf)
        if word.strip() and conf >= 0:
            words.append(word.strip())
            confs.append(conf)
    text = " ".join(words)
    score = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return text, score


def ocr_node_labels(gray, shapes):
    records = []
    for s in shapes:
        x, y, w, h = s.bbox
        pad = max(6, int(0.1 * min(w, h)))      # stay inside the outline
        source = _mask_outside_diamond(gray, s.bbox) if s.shape_type == "diamond" else gray
        text, conf = ocr_crop(source, (x + pad, y + pad, w - 2 * pad, h - 2 * pad), CFG.ocr_lang)
        records.append(TextRecord(s.shape_id, "node_label", text, text, round(conf, 3)))
    return records


def find_free_text(binary, shapes):
    mask = connector_mask(binary, shapes)
    # A wide, short kernel joins letters of the same word into one blob.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    joined = cv2.dilate(mask, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 25 or h < 10 or w / h > 10 or h > 120:
            continue                             # too small, or a long connector line
        fill = cv2.countNonZero(mask[y:y + h, x:x + w]) / (w * h)
        if fill < 0.08:
            continue                             # mostly empty: a diagonal line, not text
        boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: (b[1] // 40, b[0]))


def ocr_free_text(gray, boxes):
    out = []
    for i, box in enumerate(boxes, 1):
        x, y, w, h = box
        text, conf = ocr_crop(gray, (x - 4, y - 4, w + 8, h + 8), CFG.ocr_lang)
        if text:
            out.append((TextRecord(f"T{i:03d}", "free_text", text, text, round(conf, 3)), box))
    return out
 