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


def _classify(contour):
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri == 0 or area == 0:
        return "unknown", 0.0
    x, y, w, h = cv2.boundingRect(contour)
    bbox_fill = area / (w * h)                     # oval about 0.78, rectangle about 1.0, diamond about 0.5
    aspect = max(w, h) / min(w, h)
    approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
    v = len(approx)

    ell_ratio = None
    if len(contour) >= 5:
        (_, _), (MA, ma), _ = cv2.fitEllipse(contour)
        ell_area = np.pi * MA * ma / 4
        if ell_area > 0:
            ell_ratio = area / ell_area

    # Oval: matches its fitted ellipse AND fills about 78% of its bounding box
    if ell_ratio is not None and 0.88 <= ell_ratio <= 1.12 and 0.72 <= bbox_fill <= 0.85:
        return "ellipse", 0.8

    if v == 4:
        # Diamonds are roughly square; a wide four-sided shape is a box, not a decision
        if aspect > 2.5:
            return "rectangle", 0.7
        pts = approx.reshape(-1, 2).astype(float)
        mids = np.array([[x + w / 2, y], [x + w, y + h / 2],
                         [x + w / 2, y + h], [x, y + h / 2]])
        d = np.min(np.linalg.norm(pts[:, None, :] - mids[None, :, :], axis=2), axis=1).mean()
        if d < 0.15 * max(w, h):
            return "diamond", 0.7
        return "rectangle", 0.8

    if 6 <= v <= 10:
        return "rounded_rect", 0.5
    return "unknown", 0.3


def find_shapes(binary):
    H, W = binary.shape
    # RETR_CCOMP returns outer edges and holes. A node's inside is a hole,
    # so we use holes whose parent is a top-level outline.
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hierarchy = hierarchy[0]
    found = []
    for idx, c in enumerate(contours):
        parent = hierarchy[idx][3]
        if parent == -1 or hierarchy[parent][3] != -1:
            continue                                   # keep only holes directly inside an outline
        if cv2.contourArea(c) < CFG.min_shape_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w * h > CFG.max_shape_area_ratio * H * W:
            continue                                   # page border or whole-image blob
        if min(w, h) < CFG.min_shape_side_px or max(w, h) / min(w, h) > CFG.max_aspect_ratio:
            continue                                   # thin strokes and long connectors
        if _interior_ink_ratio(binary, c, (x, y, w, h)) > 0.25:
            continue                                   # filled blob: a word or noise
        stype, conf = _classify(c)
        found.append((x, y, w, h, stype, conf))

    found.sort(key=lambda r: (r[1] // 40, r[0]))       # reading order: top to bottom, left to right
    shapes = []
    for n, (x, y, w, h, stype, conf) in enumerate(found, 1):
        shapes.append(ShapeRecord(
            shape_id=f"S{n:03d}", shape_type=stype, bbox=[x, y, w, h],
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
