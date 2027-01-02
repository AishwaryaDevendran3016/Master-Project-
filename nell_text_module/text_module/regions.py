"""Find where the text is: inside detected shapes, and free text outside them
(e.g. arrow labels such as "places" or "contains").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .schema import ShapeRecord

NON_TEXT_CONTAINERS = {"arrow", "line", "edge"}


@dataclass
class TextRegion:
    region_id: str
    bbox: List[int]                  # [x0, y0, x1, y1] in original image pixels
    image: np.ndarray                # grayscale crop, dark ink on white
    source_shape_id: Optional[str]   # set when the region was cut out of a shape
    line_index: int = 0


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def binarise(gray: np.ndarray) -> np.ndarray:
    """Ink = 255, paper = 0. Adaptive threshold copes with shadows on phone photos."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)


def _remove_long_lines(ink: np.ndarray) -> np.ndarray:
    """Remove box borders and compartment separators so only letters stay."""
    h, w = ink.shape
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 3), 1)))
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 2))))
    return cv2.subtract(ink, cv2.bitwise_or(horiz, vert))


def split_lines(ink: np.ndarray, min_height: int = 6, gap: int = 3) -> List[tuple[int, int]]:
    """Return (y_start, y_end) of each text line using the horizontal ink profile.
    Needed because TrOCR reads one line at a time (a UML class box has several)."""
    profile = (ink > 0).sum(axis=1)
    rows = profile > max(1, 0.01 * ink.shape[1])
    lines, start, blank = [], None, 0
    for y, has_ink in enumerate(rows):
        if has_ink:
            if start is None:
                start = y
            blank = 0
        elif start is not None:
            blank += 1
            if blank > gap:
                if y - blank - start + 1 >= min_height:
                    lines.append((start, y - blank + 1))
                start, blank = None, 0
    if start is not None and len(rows) - start >= min_height:
        lines.append((start, len(rows)))
    return lines


def regions_inside_shapes(gray: np.ndarray, shapes: List[ShapeRecord], margin: float = 0.06, pad: int = 4) -> List[TextRegion]:
    regions: List[TextRegion] = []
    H, W = gray.shape
    for s in shapes:
        if s.shape_type in NON_TEXT_CONTAINERS:
            continue
        x0, y0, x1, y1 = s.bbox
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        cx0, cy0 = int(max(0, x0 + mx)), int(max(0, y0 + my))
        cx1, cy1 = int(min(W, x1 - mx)), int(min(H, y1 - my))
        if cx1 - cx0 < 8 or cy1 - cy0 < 8:
            continue
        crop = gray[cy0:cy1, cx0:cx1]
        ink = _remove_long_lines(binarise(crop))
        for i, (ly0, ly1) in enumerate(split_lines(ink)):
            cols = np.where((ink[ly0:ly1] > 0).any(axis=0))[0]
            if len(cols) == 0:
                continue
            lx0, lx1 = max(0, cols[0] - pad), min(ink.shape[1], cols[-1] + pad + 1)
            ty0, ty1 = max(0, ly0 - pad), min(ink.shape[0], ly1 + pad)
            line_ink = ink[ty0:ty1, lx0:lx1]
            line_img = 255 - line_ink          # clean dark-on-white image for the OCR
            regions.append(TextRegion(
                region_id=f"t_{s.shape_id}_{i}",
                bbox=[int(cx0 + lx0), int(cy0 + ty0), int(cx0 + lx1), int(cy0 + ty1)],
                image=line_img, source_shape_id=s.shape_id, line_index=i))
    return regions


def free_text_regions(gray: np.ndarray, shapes: List[ShapeRecord], min_h: int = 8, max_h: int = 80) -> List[TextRegion]:
    """Text that is not inside a box: mask the boxes, then group ink blobs into words.
    Baseline only: an arrow touching its label can merge with it (document as limitation)."""
    ink = binarise(gray)
    for s in shapes:
        if s.shape_type not in NON_TEXT_CONTAINERS:
            x0, y0, x1, y1 = [int(v) for v in s.bbox]
            ink[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = 0
        elif s.start_point and s.end_point:
            # erase the arrow stroke and its head so they are not read as text
            p0 = tuple(int(v) for v in s.start_point)
            p1 = tuple(int(v) for v in s.end_point)
            cv2.line(ink, p0, p1, 0, thickness=11)
            cv2.circle(ink, p1, 18, 0, thickness=-1)
    ink = _remove_long_lines(ink)
    # drop isolated specks by size only (a morphological opening would also erase thin pen strokes)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < 6)[0]
    ink[np.isin(labels, small[small > 0])] = 0
    merged = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for i, c in enumerate(sorted(contours, key=lambda c: cv2.boundingRect(c)[:2])):
        x, y, w, h = cv2.boundingRect(c)
        if not (min_h <= h <= max_h) or w < h * 0.8:
            continue
        crop = ink[y:y + h, x:x + w]
        if (crop > 0).mean() < 0.05:            # mostly empty: not text
            continue
        # give the OCR the original grey pixels: thin handwriting survives better than in the binarised mask
        H, W = gray.shape
        gx0, gy0, gx1, gy1 = max(0, x - 4), max(0, y - 4), min(W, x + w + 4), min(H, y + h + 4)
        regions.append(TextRegion(region_id=f"t_free_{i}", bbox=[int(x), int(y), int(x + w), int(y + h)],
                                  image=gray[gy0:gy1, gx0:gx1].copy(), source_shape_id=None))
    return regions


def regions_from_text_shapes(gray: np.ndarray, shapes: List[ShapeRecord]) -> List[TextRegion]:
    """If Aishwarya's detector already returns shape_type == "text_region", use those boxes directly."""
    out = []
    for s in shapes:
        if s.shape_type == "text_region":
            x0, y0, x1, y1 = [int(v) for v in s.bbox]
            out.append(TextRegion(region_id=f"t_{s.shape_id}", bbox=[x0, y0, x1, y1],
                                  image=gray[y0:y1, x0:x1], source_shape_id=None))
    return out