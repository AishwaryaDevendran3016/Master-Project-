import cv2
import numpy as np
from config import CFG
from schemas import ShapeRecord


def _interior_ink_ratio(binary, contour, box):
    """Share of ink inside the shape, ignoring its outline. Text blobs are dense; empty boxes are not."""
    x, y, w, h = box
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour - np.array([x, y])], -1, 255, thickness=-1)
    inner = cv2.erode(mask, np.ones((15, 15), np.uint8))   # remove the outline band
    area = np.count_nonzero(inner)
    if area == 0:
        return 1.0
    ink = np.count_nonzero(cv2.bitwise_and(binary[y:y + h, x:x + w], inner))
    return ink / area


def _four_corner_fit(hull):
    """How well the best four-cornered outline covers the shape: about 1.0 for a box, 0.64 for an oval."""
    peri = cv2.arcLength(hull, True)
    for eps in np.arange(0.02, 0.2, 0.01):
        quad = cv2.approxPolyDP(hull, eps * peri, True)
        if len(quad) <= 4:
            return cv2.contourArea(quad) / cv2.contourArea(hull) if len(quad) == 4 else 0.0
    return 0.0


def _classify(contour):
    """Shape type from the overall form. Wavy lines, slanted sides and open corners are expected."""
    hull = cv2.convexHull(contour)
    x, y, w, h = cv2.boundingRect(contour)
    if cv2.contourArea(hull) == 0:
        return "unknown", 0.0
    fill = cv2.contourArea(contour) / (w * h)          # oval about 0.78, rectangle about 1.0, diamond about 0.5
    corners = _four_corner_fit(hull)

    if fill < 0.66:
        # A diamond has its corners in the middle of the box sides.
        pts = hull.reshape(-1, 2).astype(float)
        tips = np.array([pts[pts[:, 1].argmin()], pts[pts[:, 0].argmax()],
                         pts[pts[:, 1].argmax()], pts[pts[:, 0].argmin()]])
        off = [abs(tips[0][0] - x - w / 2) / w, abs(tips[1][1] - y - h / 2) / h,
               abs(tips[2][0] - x - w / 2) / w, abs(tips[3][1] - y - h / 2) / h]
        if max(off) < 0.3:
            return "diamond", 0.7
        return ("rectangle", 0.5) if corners >= 0.88 else ("ellipse", 0.5)   # slanted box or oval
    if corners >= 0.88:
        return "rectangle", 0.8
    if fill > 0.88:
        return "rounded_rect", 0.5
    if corners < 0.80:
        return "ellipse", 0.8
    return ("rectangle" if fill > 0.82 else "ellipse"), 0.5


def _remove_specks(binary):
    """Drop dots of dotted paper and other specks, so gap closing cannot join them to a shape."""
    limit = CFG.speck_side_ratio * min(binary.shape)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) > limit
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _remove_inner_text(ink):
    """Drop ink that lies completely inside the outline of another stroke, usually the label of a node.
    Otherwise closing the gaps would glue the letters to the outline and split the shape."""
    side = min(ink.shape)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hulls = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if min(w, h) < 2 * CFG.min_shape_side_ratio * side:
            continue                                   # too small to be a node outline
        if w * h > CFG.max_shape_area_ratio * ink.size:
            continue                                   # page border
        contours, _ = cv2.findContours((labels[y:y + h, x:x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE, offset=(int(x), int(y)))
        hulls.append((i, w * h, cv2.convexHull(np.vstack(contours))))
    keep = np.ones(n, bool)
    keep[0] = False
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        box = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        for j, size, hull in hulls:
            if j != i and w * h < 0.5 * size and all(
                    cv2.pointPolygonTest(hull, (float(px), float(py)), False) >= 0 for px, py in box):
                keep[i] = False
                break
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _remove_letters(ink):
    """Drop strokes that are too small to be part of a node outline."""
    limit = CFG.letter_side_ratio * min(ink.shape)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) > limit
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _closed_areas(ink, original, gap):
    """Areas enclosed by ink after closing gaps of up to `gap` pixels in the outlines."""
    H, W = ink.shape
    side = min(H, W)
    pad = gap + 2
    work = cv2.copyMakeBorder(ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if gap:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)
    # Every empty region that is not the background is the inside of something.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(work), connectivity=4)
    outside = labels[0, 0]
    areas = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if i == outside or min(w, h) < CFG.min_shape_side_ratio * side:
            continue                                   # letters and thin strokes
        if max(w, h) / min(w, h) > CFG.max_aspect_ratio or w * h > CFG.max_shape_area_ratio * H * W:
            continue
        region = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                       offset=(int(x) - pad, int(y) - pad))
        c = max(contours, key=cv2.contourArea)         # filled outline: text inside is ignored
        hull = cv2.convexHull(c)
        solidity = cv2.contourArea(c) / max(cv2.contourArea(hull), 1)
        x, y, w, h = cv2.boundingRect(c)
        box = (x - 1, y - 1, w + 2, h + 2)             # include the inner edge of the pen line; stage 6 relies on it
        if solidity < CFG.min_solidity or cv2.contourArea(c) < CFG.min_shape_area:
            continue                                   # space between shapes, not a shape
        x, y, w, h = box
        if x < 0 or y < 0 or x + w > W or y + h > H:
            continue
        if _interior_ink_ratio(original, c, box) > 0.35:
            continue                                   # filled blob: a word or noise
        areas.append({"contour": c, "box": box, "area": cv2.contourArea(c), "gap": gap})
    return areas


def _is_space_between(area, others):
    """True if a gap-closed area is bordered mostly by the outlines of other shapes: the space
    between two nodes, an arrow and its label can look like a closed shape once gaps are closed."""
    if area["gap"] == 0:
        return False
    x, y, w, h = area["box"]
    near = area["gap"] + 6
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.drawContours(mask, [area["contour"] - np.array([x, y])], -1, 255, 1)
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs + x, ys + y])[::4]
    shared = np.zeros(len(pts), bool)
    for o in others:
        if o is area or o["area"] < area["area"]:
            continue
        ox, oy, ow, oh = o["box"]
        if ox > x + w + near or ox + ow < x - near or oy > y + h + near or oy + oh < y - near:
            continue
        shared |= np.array([cv2.pointPolygonTest(o["contour"], (float(px), float(py)), True) > -near
                            for px, py in pts])
    return shared.mean() > CFG.max_shared_outline


def _overlap(a, b):
    """Shared area of two boxes, as a fraction of the smaller box."""
    ax, ay, aw, ah = a["box"]
    bx, by, bw, bh = b["box"]
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    return max(0, iw) * max(0, ih) / min(aw * ah, bw * bh)


def find_shapes(binary):
    side = min(binary.shape)
    ink = _remove_specks(binary)
    # Hand-drawn outlines rarely close exactly. Try small gaps first, then larger ones.
    outlines = _remove_letters(_remove_inner_text(ink))
    candidates = []
    for ratio in CFG.gap_ratios:
        gap = int(ratio * side) | 1 if ratio else 0
        candidates += _closed_areas(ink, binary, gap)
        candidates += _closed_areas(outlines, binary, gap)
    # One area per place. A clearly larger area wins (it contains the smaller one, for example a
    # letter); for about the same area, the one that needed the smallest gap wins.
    candidates.sort(key=lambda a: -a["area"])
    kept = []
    for a in candidates:
        rivals = [k for k in kept if _overlap(a, k) > 0.5]
        if not rivals:
            kept.append(a)
        elif len(rivals) == 1 and a["area"] > 0.8 * rivals[0]["area"] and a["gap"] < rivals[0]["gap"]:
            kept[kept.index(rivals[0])] = a

    kept = [a for a in kept if not _is_space_between(a, kept)]

    # Nodes of one diagram have similar sizes. Much smaller areas are letters or printed page symbols.
    if len(kept) >= 3:
        typical = np.median(sorted((a["area"] for a in kept), reverse=True)[:5])
        kept = [a for a in kept if a["area"] > CFG.min_relative_area * typical]

    found = [(*a["box"], *_classify(a["contour"])) for a in kept]
    found.sort(key=lambda r: (r[1] // 40, r[0]))       # reading order: top to bottom, left to right
    shapes = []
    for n, (x, y, w, h, stype, conf) in enumerate(found, 1):
        shapes.append(ShapeRecord(
            shape_id=f"S{n:03d}", shape_type=stype, bbox=[int(x), int(y), int(w), int(h)],
            center=[round(x + w / 2, 1), round(y + h / 2, 1)], confidence=round(conf, 2)))
    return shapes


def connector_mask(binary, shapes):
    """Copy of the binary image with node regions erased, so only connectors remain."""
    mask = binary.copy()
    m = CFG.connector_margin_px
    for s in shapes:
        x, y, w, h = s.bbox
        mask[max(0, y - m):y + h + m, max(0, x - m):x + w + m] = 0
    return mask


def _touches_own_node(p1, p2, shapes, tol=10):
    """True if both ends of a segment lie on the same node. That is a piece of the node's outline, not a connector."""
    for s in shapes:
        x, y, w, h = s.bbox

        def near(p):
            return (x - tol <= p[0] <= x + w + tol) and (y - tol <= p[1] <= y + h + tol)

        if near(p1) and near(p2):
            return True
    return False


def _near_node(p, shapes, tol):
    """True if point p lies inside a node's box, or within tol pixels of it."""
    for s in shapes:
        x, y, w, h = s.bbox
        if x - tol <= p[0] <= x + w + tol and y - tol <= p[1] <= y + h + tol:
            return True
    return False


def find_segments(binary, shapes):
    H, W = binary.shape
    tol = 0.03 * min(H, W)                      # how close a line end must be to a node box
    mask = connector_mask(binary, shapes)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=40,
                            minLineLength=CFG.min_segment_px, maxLineGap=15)
    segments = []
    if lines is None:
        return segments
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        if _touches_own_node(p1, p2, shapes):
            continue
        # A real connector joins two nodes, so both ends must be near a node box.
        if not (_near_node(p1, shapes, tol) and _near_node(p2, shapes, tol)):
            continue
        segments.append({"p1": p1, "p2": p2})
    return segments


def _ink_near(binary, p, r=12):
    x, y = p
    H, W = binary.shape
    patch = binary[max(0, y - r):min(H, y + r), max(0, x - r):min(W, x + r)]
    return int(np.count_nonzero(patch))


def add_arrowheads(binary, segments, ratio=1.6):
    """The end with clearly more ink is treated as the arrowhead. This is a heuristic."""
    for s in segments:
        a = _ink_near(binary, s["p1"])
        b = _ink_near(binary, s["p2"])
        s["arrow_point"] = None
        if a > ratio * max(b, 1):
            s["arrow_point"] = s["p1"]
        elif b > ratio * max(a, 1):
            s["arrow_point"] = s["p2"]
    return segments
