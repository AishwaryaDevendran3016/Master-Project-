import math
import networkx as nx
from config import CFG
from schemas import EdgeRecord, Issue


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


def build_graph(shapes, segments):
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

        if na is None or nb is None or na == nb:
            issues.append(Issue("unlinked_connector",
                                f"connector {eid} does not join two different nodes", eid))
            edges.append(EdgeRecord(eid, na, nb, bool(arrows), len(group), mid, 0.2))
            continue

        src, tgt = na, nb
        if arrows:
            ap = arrows[0]
            if math.dist(ap, a) <= math.dist(ap, b):   # arrowhead is at end a, so a is the target
                src, tgt = nb, na
        confidence = 0.8 if arrows else 0.6            # without an arrowhead, direction is a guess

        G.add_edge(src, tgt, edge_id=eid)
        edges.append(EdgeRecord(eid, src, tgt, bool(arrows), len(group), mid, confidence))
    return G, edges, issues


def attach_edge_labels(edges, free_texts, max_dist=None):
    max_dist = max_dist or CFG.label_max_dist_px
    for rec, box in free_texts:
        if not rec.normalised_text:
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
