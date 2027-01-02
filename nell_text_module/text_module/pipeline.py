"""Nell's module end to end: image + shape records  ->  text records (JSON).

    python -m text_module.pipeline --image examples/shop_01.png --shapes examples/shop_01_shapes.json \
        --out out/shop_01_texts.json --engine tesseract --debug out/shop_01_debug.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .associate import link_region
from .normalise import Normaliser
from .ocr_backends import get_engine
from .regions import free_text_regions, regions_from_text_shapes, regions_inside_shapes, to_gray
from .schema import UNCERTAIN_THRESHOLD, UNKNOWN, TextModuleOutput, TextRecord, load_shapes


def run(image_path, shapes_path, engine_name="tesseract", normaliser=None, engine=None) -> TextModuleOutput:
    image_id, shapes = load_shapes(shapes_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    gray = to_gray(img)
    engine = engine or get_engine(engine_name)
    normaliser = normaliser or Normaliser()

    regions = regions_inside_shapes(gray, shapes)
    given = regions_from_text_shapes(gray, shapes)
    regions += given if given else free_text_regions(gray, shapes)

    out = TextModuleOutput(image_id=image_id)
    for r in regions:
        res = engine.read(r.image)
        raw = res.text.strip()
        if r.source_shape_id is None and not any(ch.isalnum() for ch in raw):
            x0, y0, x1, y1 = r.bbox
            looks_like_text = 12 <= (y1 - y0) <= 60 and (x1 - x0) >= 1.5 * (y1 - y0)
            if not looks_like_text:
                continue   # a free blob with no letters and no word shape is a stroke or noise
            raw = ""       # keep it: a label we could not read is reported as <unknown>, not dropped
        shape_id, method = link_region(r, shapes)
        if raw:
            norm, note = normaliser.normalise(raw)
        else:
            raw, norm, note = UNKNOWN, UNKNOWN, "nothing read"
        out.texts.append(TextRecord(
            text_id=r.region_id, shape_id=shape_id, raw_text=raw, normalised_text=norm,
            confidence=round(res.confidence, 3), normalisation_note=note, bbox=r.bbox,
            line_index=r.line_index, link_method=method, ocr_engine=engine.name,
            uncertain=(res.confidence < UNCERTAIN_THRESHOLD or shape_id is None or raw == UNKNOWN)))
    return out


def draw_debug(image_path, shapes_path, output: TextModuleOutput, path):
    """Overlay for screenshots on Discord: shapes in blue, text boxes green (orange = uncertain)."""
    _, shapes = load_shapes(shapes_path)
    img = cv2.imread(str(image_path))
    centers = {s.shape_id: tuple(int(v) for v in s.center) for s in shapes}
    for s in shapes:
        x0, y0, x1, y1 = [int(v) for v in s.bbox]
        cv2.rectangle(img, (x0, y0), (x1, y1), (219, 111, 47), 1)
        cv2.putText(img, s.shape_id, (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (219, 111, 47), 1, cv2.LINE_AA)
    for t in output.texts:
        x0, y0, x1, y1 = [int(v) for v in t.bbox]
        col = (59, 105, 232) if t.uncertain else (113, 169, 31)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
        label = f"{t.raw_text} -> {t.normalised_text} ({t.confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x0, y1 + 3), (x0 + tw + 4, y1 + th + 9), (255, 255, 255), -1)
        cv2.putText(img, label, (x0 + 2, y1 + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        if t.shape_id in centers and t.link_method != "inside_shape":
            cv2.line(img, ((x0 + x1) // 2, (y0 + y1) // 2), centers[t.shape_id], col, 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description="Handwriting OCR + normalisation module")
    ap.add_argument("--image", required=True)
    ap.add_argument("--shapes", required=True, help="shape records from the detection module (JSON)")
    ap.add_argument("--out", required=True, help="where to write the text records (JSON)")
    ap.add_argument("--engine", default="tesseract", choices=["tesseract", "trocr", "easyocr"])
    ap.add_argument("--debug", help="optional path for an annotated PNG")
    a = ap.parse_args()
    output = run(a.image, a.shapes, a.engine)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    output.to_json(a.out)
    if a.debug:
        draw_debug(a.image, a.shapes, output, a.debug)
    for t in output.texts:
        mark = "?" if t.uncertain else " "
        print(f"{mark} {t.text_id:<12} {str(t.shape_id):<5} {t.link_method:<14} '{t.raw_text}' -> '{t.normalised_text}'  [{t.normalisation_note}]  conf={t.confidence}")


if __name__ == "__main__":
    main()