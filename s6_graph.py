import math

import networkx as nx
import numpy as np
from config import CFG
from schemas import EdgeRecord, Issue

SHORT_EDGE_LABELS = {"1", "n", "m", "*"}   # one-character labels that are real (ER cardinalities)


def _box_distance(p, bbox):
    x, y, w, h = bbox
    dx = max(x - p[0], 0, p[0] - (x + w))
    dy = max(y - p[1], 0, p[1] - (y + h))
    return math.hypot(dx, dy)


def nearest_node(p, shapes):
    best_id, best_d = None, float("inf")
    for s in shapes:
        d = _box_distance(p, s.bbox)
        if d < best_d:
            best_id, best_d = s.shape_id, d
    return best_id if best_d <= CFG.max_endpoint_gap_px else None


def _cluster(segments, tol=12):
    """Group line fragments whose endpoints touch (union-find)."""
    n = len(segments)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            pi = (segments[i]["p1"], segments[i]["p2"])
            pj = (segments[j]["p1"], segments[j]["p2"])
            if any(math.dist(p, q) <= tol for p in pi for q in pj):
                parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(segments[i])
    return list(groups.values())


def _chain_ends(group):
    """The two points farthest apart form the outer ends of the connector."""
    pts = [s[k] for s in group for k in ("p1", "p2")]
    best, best_d = (pts[0], pts[0]), -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.dist(pts[i], pts[j])
            if d > best_d:
                best_d, best = d, (pts[i], pts[j])
    return best


def _end_axis(group, end):
    """Unit vector pointing along the connector towards `end`, taken from the segment that owns this end."""
    best, best_d = None, float("inf")
    for s in group:
        for here, other in ((s["p1"], s["p2"]), (s["p2"], s["p1"])):
            d = math.dist(here, end)
            if d < best_d:
                best_d, best = d, (other, here)
    (ox, oy), (hx, hy) = best
    length = math.hypot(hx - ox, hy - oy) or 1.0
    return (hx - ox) / length, (hy - oy) / length


def _stroke_width(binary, px, py, nx_, ny_, limit):
    """Width of the ink run that crosses the point (px, py), measured along the normal (nx_, ny_).
    Only ink connected to the point counts, so nearby text or other lines are ignored."""
    H, W = binary.shape

    def ink(x, y):
        xi, yi = int(round(x)), int(round(y))
        return 0 <= xi < W and 0 <= yi < H and binary[yi, xi] > 0

    # The axis may be off by a pixel or two: search for ink close to the axis first.
    start = None
    for k in (0, 1, -1, 2, -2, 3, -3):
        if ink(px + k * nx_, py + k * ny_):
            start = k
            break
    if start is None:
        return 0
    width = 1
    for sign in (1, -1):
        k, gap = start, 0
        while abs(k - start) < limit:
            k += sign
            if ink(px + k * nx_, py + k * ny_):
                width += 1 + gap
                gap = 0
            else:
                gap += 1
                if gap > 1:                       # allow one missing pixel, stop after two
                    break
    return width


def _inside_node(x, y, shapes, margin):
    for s in shapes:
        bx, by, bw, bh = s.bbox
        if bx - margin <= x <= bx + bw + margin and by - margin <= y <= by + bh + margin:
            return True
    return False


def _side_extent(binary, px, py, nx_, ny_, limit):
    """Farthest ink pixel on each side of the line axis, within `limit` pixels.

    An open arrowhead ("V" drawn as two strokes) puts ink on BOTH sides of the shaft near its tip.
    A text label next to a line is usually on one side only, so we use the smaller of the two sides.
    """
    H, W = binary.shape
    ext = []
    for sign in (1, -1):
        far = 0
        for k in range(1, limit + 1):
            x, y = int(round(px + sign * k * nx_)), int(round(py + sign * k * ny_))
            if 0 <= x < W and 0 <= y < H and binary[y, x] > 0:
                far = k
        ext.append(far)
    return min(ext)


def _head_width(binary, end, axis, shapes, outline):
    """How far an arrowhead's wings reach out from the shaft near one connector end.

    The line detector often stops a few pixels before the arrow tip, so we look a little past the
    end as well as behind it. Points on or inside a node outline are skipped, because the outline
    itself would look like very wide wings.
    """
    ux, uy = axis
    nx_, ny_ = -uy, ux
    r = CFG.arrow_window_px
    best = 0
    for t in range(-CFG.arrow_lookahead_px, r):
        px, py = end[0] - t * ux, end[1] - t * uy
        if _inside_node(px, py, shapes, outline):
            continue
        best = max(best, _side_extent(binary, px, py, nx_, ny_, CFG.arrow_max_wing_px))
    return best


def _shaft_width(binary, group):
    """Typical stroke width in the middle of the connector."""
    widths = []
    for s in group:
        (x1, y1), (x2, y2) = s["p1"], s["p2"]
        length = math.hypot(x2 - x1, y2 - y1) or 1.0
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        for f in (0.35, 0.5, 0.65):
            w = _stroke_width(binary, x1 + f * (x2 - x1), y1 + f * (y2 - y1), -uy, ux, 15)
            if w:
                widths.append(w)
    return float(np.median(widths)) if widths else 3.0


def arrow_direction(binary, group, a, b, shapes=None):
    """Return ('a' | 'b' | None, width_a, width_b): which end carries the arrowhead, if it is clear.

    Compares how far the arrowhead wings reach out from the shaft at each end. Returns None when
    neither end clearly has wings, so the caller reports the direction as unconfirmed instead of guessing.
    """
    shapes = shapes or []
    shaft = _shaft_width(binary, group)
    outline = max(1, int(shaft))                      # the node outline is about as thick as the pen
    wa = _head_width(binary, a, _end_axis(group, a), shapes, outline)
    wb = _head_width(binary, b, _end_axis(group, b), shapes, outline)
    need = CFG.arrow_min_head_px
    if wa >= need and wa > CFG.arrow_ratio * wb:
        return "a", wa, wb
    if wb >= need and wb > CFG.arrow_ratio * wa:
        return "b", wa, wb
    return None, wa, wb


def build_graph(shapes, segments, binary=None):
    G = nx.DiGraph()
    for s in shapes:
        G.add_node(s.shape_id, shape_type=s.shape_type)

    edges, issues = [], []
    for k, group in enumerate(_cluster(segments), 1):
        eid = f"E{k:03d}"
        a, b = _chain_ends(group)
        na, nb = nearest_node(a, shapes), nearest_node(b, shapes)
        arrows = [s["arrow_point"] for s in group if s.get("arrow_point")]
        mid = [round((a[0] + b[0]) / 2, 1), round((a[1] + b[1]) / 2, 1)]

        if na is not None and na == nb:
            # Both ends at the same shape: in hand drawings this is almost always a piece of the
            # shape's own outline (a corner that overshoots, a wavy edge), not a real self-loop.
            continue
        if na is None or nb is None:
            # Kept in the edge list so the validator can report it as dangling.
            edges.append(EdgeRecord(eid, na, nb, False, len(group), mid, 0.2))
            continue

        src, tgt = na, nb
        head = None
        if binary is not None:
            head, _, _ = arrow_direction(binary, group, a, b, shapes)
        if binary is None and arrows:                   # no image given: use the simple ink-density heuristic
            ap = arrows[0]
            head = "a" if math.dist(ap, a) <= math.dist(ap, b) else "b"
        if head == "a":                                 # arrowhead is at end a, so a is the target
            src, tgt = nb, na
        arrows = [True] if head else []
        confidence = 0.8 if head else 0.5               # without an arrowhead, direction is a guess

        G.add_edge(src, tgt, edge_id=eid)
        edges.append(EdgeRecord(eid, src, tgt, bool(arrows), len(group), mid, confidence))

    if binary is not None and shapes:
        known = {frozenset((e.source, e.target)) for e in edges if e.source and e.target}
        extra = find_leftover_connectors(binary, shapes, known, start_index=len(edges) + 1)
        for e in extra:
            if e.source and e.target:
                G.add_edge(e.source, e.target, edge_id=e.edge_id)
        edges += extra
    return G, edges, issues


def find_leftover_connectors(binary, shapes, known_pairs=(), start_index=1):
    """Find connectors that the line detector of stage 3 missed.

    Stage 3 keeps only straight line pieces whose BOTH ends are near a shape. Two kinds of
    connectors are lost that way:
      - dangling connectors that touch one shape or none (for example an arrow into empty space);
      - long connectors that the line detector breaks into pieces.
    Here we erase every shape (with its outline) and look at the ink that is left. A long, thin
    piece of ink is a connector. If it touches two shapes that are not yet linked, it is added as an
    edge; if it touches at most one shape, it is added with an open end (the validator reports it).
    Short pieces (edge labels such as "Yes") and compact blobs (words) are ignored.
    """
    import cv2

    H, W = binary.shape
    mask = binary.copy()
    m = CFG.dangling_erase_px
    for s in shapes:
        x, y, w, h = s.bbox
        mask[max(0, y - m):y + h + m, max(0, x - m):x + w + m] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    edges = []
    k = start_index
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if max(w, h) < CFG.dangling_min_len_px:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        pts = np.column_stack([xs + x, ys + y]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        if min(rw, rh) > 0 and max(rw, rh) / min(rw, rh) < CFG.dangling_min_elongation:
            continue                                   # compact blob: text or noise
        if x <= 2 or y <= 2 or x + w >= W - 3 or y + h >= H - 3:
            continue                                   # runs into the image border: page edge or margin line
        touched = set()
        r = m + CFG.dangling_touch_px
        for s in shapes:
            bx, by, bw, bh = s.bbox
            near = (xs + x >= bx - r) & (xs + x <= bx + bw + r) & (ys + y >= by - r) & (ys + y <= by + bh + r)
            if near.any():
                touched.add(s.shape_id)
        mid = [round(x + w / 2, 1), round(y + h / 2, 1)]
        if len(touched) == 2:
            pair = frozenset(touched)
            if pair in known_pairs:
                continue                               # already found as an edge
            a, b = _farthest_pair(pts)
            na, nb = nearest_node(a, shapes) or sorted(touched)[0], nearest_node(b, shapes) or sorted(touched)[1]
            if na == nb:
                na, nb = sorted(touched)
            head, _, _ = arrow_direction(binary, [{"p1": a, "p2": b}], a, b, shapes)
            src, tgt = (nb, na) if head == "a" else (na, nb)
            edges.append(EdgeRecord(f"E{k:03d}", src, tgt, head is not None, 1, mid, 0.5 if head else 0.4))
        elif len(touched) < 2:
            # A loose connector must reach well away from the shapes; ink that hugs a shape's box is
            # a piece of its outline (hand-drawn shapes are rarely closed or straight).
            gx, gy = xs + x, ys + y
            away = np.full(len(gx), np.inf)
            for s in shapes:
                bx, by, bw, bh = s.bbox
                dx = np.maximum(np.maximum(bx - gx, 0), gx - (bx + bw))
                dy = np.maximum(np.maximum(by - gy, 0), gy - (by + bh))
                away = np.minimum(away, np.hypot(dx, dy))
            if away.max() < CFG.dangling_min_len_px:
                continue
            src = next(iter(touched)) if touched else None
            edges.append(EdgeRecord(f"E{k:03d}", src, None, False, 1, mid, 0.3))
        else:
            continue                                   # touches three or more shapes: unclear, leave it
        k += 1
    return edges


def _farthest_pair(pts, sample=400):
    """Approximate the two ink pixels farthest apart (the ends of a connector)."""
    if len(pts) > sample:
        pts = pts[np.linspace(0, len(pts) - 1, sample).astype(int)]
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return (float(pts[i][0]), float(pts[i][1])), (float(pts[j][0]), float(pts[j][1]))


def attach_edge_labels(edges, free_texts, max_dist=None):
    max_dist = max_dist or CFG.label_max_dist_px
    for rec, box in free_texts:
        text = rec.normalised_text.strip()
        if not text:
            continue
        # One-character "labels" are usually an arrowhead or line end read as a letter by OCR.
        # Keep only the one-character labels that are meaningful on connectors (cardinalities).
        if len(text) < 2 and text.lower() not in SHORT_EDGE_LABELS:
            continue
        x, y, w, h = box
        center = (x + w / 2, y + h / 2)
        best, best_d = None, max_dist
        for e in edges:
            d = math.dist(center, e.midpoint)
            if d <= best_d:
                best, best_d = e, d
        if best is not None:
            best.label = (best.label + " " + rec.normalised_text).strip()
