"""Decide which shape (box or arrow) each piece of text belongs to."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from .regions import NON_TEXT_CONTAINERS, TextRegion
from .schema import ShapeRecord


def _center(b) -> Tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _inside(p, b) -> bool:
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def _dist_point_segment(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dist_point_box(p, b) -> float:
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return math.hypot(dx, dy)


def link_region(region: TextRegion, shapes: List[ShapeRecord], max_dist: float = 60) -> Tuple[Optional[str], str]:
    """Return (shape_id, link_method). Order of preference:
    1. cut out of a shape                -> that shape ("inside_shape")
    2. centre lies inside a shape        -> that shape ("inside_shape")
    3. close to an arrow                 -> the arrow ("near_arrow"), typical for relation labels
    4. close to another shape            -> that shape ("nearest_shape")
    5. otherwise                         -> None ("unlinked"); never guess further away
    """
    if region.source_shape_id:
        return region.source_shape_id, "inside_shape"
    c = _center(region.bbox)
    boxes = [s for s in shapes if s.shape_type not in NON_TEXT_CONTAINERS and s.shape_type != "text_region"]
    arrows = [s for s in shapes if s.shape_type in NON_TEXT_CONTAINERS]
    for s in boxes:
        if _inside(c, s.bbox):
            return s.shape_id, "inside_shape"
    best_arrow = None
    for a in arrows:
        if a.start_point and a.end_point:
            d = _dist_point_segment(c, a.start_point, a.end_point)
        else:
            d = _dist_point_box(c, a.bbox)
        if d <= max_dist and (best_arrow is None or d < best_arrow[0]):
            best_arrow = (d, a.shape_id)
    if best_arrow:
        return best_arrow[1], "near_arrow"
    best_box = None
    for s in boxes:
        d = _dist_point_box(c, s.bbox)
        if d <= max_dist and (best_box is None or d < best_box[0]):
            best_box = (d, s.shape_id)
    if best_box:
        return best_box[1], "nearest_shape"
    return None, "unlinked"
