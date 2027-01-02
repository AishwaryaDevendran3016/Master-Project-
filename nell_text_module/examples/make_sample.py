"""Generate a synthetic test diagram + matching shape records + ground truth.

This is ONLY for testing the plumbing until real photos exist. Real evaluation
must use the team's own hand-drawn, photographed diagrams.

    python examples/make_sample.py
"""
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
# handwriting-like fonts first, then any common font (Windows, macOS, Linux)
FONT_CANDIDATES = [
    "C:/Windows/Fonts/Inkfree.ttf", "C:/Windows/Fonts/segoepr.ttf", "C:/Windows/Fonts/timesi.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf", "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_font(size):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
random.seed(4)


def wobbly_line(d, p0, p1, width=3):
    n = 30
    pts = []
    for i in range(n + 1):
        u = i / n
        off = 1.8 * math.sin(u * 7 + p0[0] * 0.01) * math.sin(math.pi * u)
        nx, ny = -(p1[1] - p0[1]), p1[0] - p0[0]
        L = math.hypot(nx, ny) or 1
        pts.append((p0[0] + (p1[0] - p0[0]) * u + nx / L * off, p0[1] + (p1[1] - p0[1]) * u + ny / L * off))
    d.line(pts, fill=(25, 25, 30), width=width, joint="curve")


def main():
    W, H = 1100, 420
    img = Image.new("RGB", (W, H), (250, 249, 244))
    d = ImageDraw.Draw(img)
    big, small = load_font(34), load_font(26)

    boxes = {  # id: (bbox, class name, attribute line)
        "s1": ((60, 120, 300, 260), "Cust.", "name"),
        "s2": ((430, 120, 670, 260), "Bestellung", "date"),
        "s3": ((800, 120, 1040, 260), "Prod.", "price"),
    }
    shapes, truth = [], []
    for sid, (b, name, attr) in boxes.items():
        x0, y0, x1, y1 = b
        for p0, p1 in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
            wobbly_line(d, p0, p1)
        wobbly_line(d, (x0 + 6, y0 + 62), (x1 - 6, y0 + 62), width=2)       # compartment separator
        d.text(((x0 + x1) / 2, y0 + 32), name, font=big, fill=(25, 25, 30), anchor="mm")
        d.text((x0 + 22, y0 + 98), attr, font=small, fill=(25, 25, 30), anchor="lm")
        shapes.append({"shape_id": sid, "shape_type": "class_box", "bbox": list(b),
                       "center": [(x0 + x1) / 2, (y0 + y1) / 2], "confidence": 0.95})

    arrows = {"a1": ((300, 190), (430, 190), "places"), "a2": ((670, 190), (800, 190), "contains")}
    for aid, (p0, p1, label) in arrows.items():
        wobbly_line(d, p0, p1)
        for s in (+1, -1):
            a = math.pi + s * 0.45
            d.line([p1, (p1[0] + 16 * math.cos(a), p1[1] + 16 * math.sin(a))], fill=(25, 25, 30), width=3)
        d.text(((p0[0] + p1[0]) / 2, p0[1] - 30), label, font=small, fill=(25, 25, 30), anchor="mm")
        shapes.append({"shape_id": aid, "shape_type": "arrow", "bbox": [p0[0], p0[1] - 10, p1[0], p1[1] + 10],
                       "center": [(p0[0] + p1[0]) / 2, p0[1]], "confidence": 0.85,
                       "start_point": list(p0), "end_point": list(p1)})

    truth = [
        {"shape_id": "s1", "text": "Cust. name", "normalised": "Customer name"},
        {"shape_id": "s2", "text": "Bestellung date", "normalised": "Order date"},
        {"shape_id": "s3", "text": "Prod. price", "normalised": "Product price"},
        {"shape_id": "a1", "text": "places", "normalised": "places"},
        {"shape_id": "a2", "text": "contains", "normalised": "contains"},
    ]
    img.save(HERE / "shop_01.png")
    (HERE / "shop_01_shapes.json").write_text(json.dumps({"image_id": "shop_01", "shapes": shapes}, indent=2))
    (HERE / "shop_01_ground_truth.json").write_text(json.dumps({"image_id": "shop_01", "texts": truth}, indent=2))
    print("wrote shop_01.png, shop_01_shapes.json, shop_01_ground_truth.json")


if __name__ == "__main__":
    main()