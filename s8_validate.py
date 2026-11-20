import networkx as nx
from schemas import Issue


def validate(G, shapes, edges, texts, diagram_type):
    issues = []
    if not shapes:
        return [Issue("no_nodes", "no shapes detected; check image quality and thresholds")]

    text_by_id = {t.shape_id: t for t in texts if t.kind == "node_label"}
    flow_like = diagram_type in ("flowchart", "uml_activity")

    # 1. A flowchart needs a start: a node with no incoming connector
    if flow_like and G.number_of_edges() > 0:
        if not [n for n in G.nodes if G.in_degree(n) == 0]:
            issues.append(Issue("no_start", "every node has an incoming connector; no start node found"))

    # 2. Decision nodes need at least two outgoing branches
    if flow_like:
        for s in shapes:
            if s.shape_type == "diamond" and G.out_degree(s.shape_id) < 2:
                issues.append(Issue("decision_branches",
                                    f"decision has {G.out_degree(s.shape_id)} outgoing branch(es), expected at least 2",
                                    s.shape_id))

    # 3. Disconnected parts
    parts = list(nx.weakly_connected_components(G))
    if len(parts) > 1:
        issues.append(Issue("disconnected", f"diagram splits into {len(parts)} separate parts"))

    # 4. Labels: missing or uncertain
    for s in shapes:
        t = text_by_id.get(s.shape_id)
        if t is None or not t.normalised_text.strip():
            issues.append(Issue("missing_label", "node has no readable label", s.shape_id))
        elif t.confidence < 0.5:
            issues.append(Issue("uncertain_label",
                                f"label '{t.raw_text}' has low OCR confidence ({t.confidence})", s.shape_id))

    # 5. Shapes that could not be classified
    for s in shapes:
        if s.shape_type == "unknown":
            issues.append(Issue("unknown_shape", "shape could not be classified", s.shape_id))

    # 6. Two nodes with the same normalised label may be the same concept
    seen = {}
    for sid, t in text_by_id.items():
        key = t.normalised_text.lower()
        if key:
            if key in seen:
                issues.append(Issue("possible_duplicate",
                                    f"'{t.normalised_text}' appears in {seen[key]} and {sid}", sid))
            seen.setdefault(key, sid)

    # 7. Edges that could not be linked at both ends
    for e in edges:
        if e.source is None or e.target is None:
            issues.append(Issue("dangling_edge", f"connector {e.edge_id} has an unlinked end", e.edge_id))
    return issues
