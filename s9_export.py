"""Stage 9: the final graph, in the format agreed in the team plan, plus GraphML and DOT export.

Interface from the project plan (Miriam -> team):
    Final graph: diagram_type, nodes, edges, validation_warnings

Every node keeps both the raw OCR text and the normalised label, so nothing the person wrote is
lost. The validator's warnings are attached, never applied: the graph shows what was drawn.
"""
import networkx as nx

from shape_legend import LEGEND


def build_final_graph(result):
    """Turn the full pipeline result into the compact final graph agreed in the team plan."""
    notation = result["diagram_type"]
    legend = LEGEND.get(notation, {})
    labels = {t["shape_id"]: t for t in result["texts"] if t["kind"] == "node_label"}

    nodes = []
    for s in result["shapes"]:
        t = labels.get(s["shape_id"])
        nodes.append({
            "id": s["shape_id"],
            "shape_type": s["shape_type"],
            "role": legend.get(s["shape_type"], ("unknown", ""))[0] if legend else "unknown",
            "label": (t["normalised_text"] if t else "") or "",
            "raw_label": t["raw_text"] if t else "",
            "label_confidence": t["confidence"] if t else 0.0,
            "bbox": s["bbox"],
            "confidence": s["confidence"],
        })

    edges = []
    for e in result["edges"]:
        edges.append({
            "id": e["edge_id"],
            "source": e["source"],
            "target": e["target"],
            # ER lines have no direction; for flow diagrams, direction is only confirmed if an
            # arrowhead was found.
            "directed": notation != "er_diagram" and e["has_arrowhead"],
            "label": e["label"],
            "confidence": e["confidence"],
        })

    warnings = [{"code": i["code"], "severity": i.get("severity", "warning"),
                 "message": i["message"], "element": i["location"]} for i in result["issues"]]

    return {
        "schema_version": result["schema_version"],
        "diagram_type": notation,
        "diagram_type_confidence": result["diagram_type_confidence"],
        "nodes": nodes,
        "edges": edges,
        "validation_warnings": warnings,
    }


def to_networkx(final):
    """NetworkX graph with only simple attribute values, so it can be saved as GraphML."""
    G = nx.MultiDiGraph(diagram_type=final["diagram_type"])
    for n in final["nodes"]:
        x, y, w, h = n["bbox"]
        G.add_node(n["id"], shape_type=n["shape_type"], role=n["role"], label=n["label"],
                   raw_label=n["raw_label"], x=float(x + w / 2), y=float(y + h / 2))
    for e in final["edges"]:
        G.add_edge(e["source"], e["target"], key=e["id"], label=e["label"],
                   directed=bool(e["directed"]), confidence=float(e["confidence"]))
    return G


def save_graphml(final, path):
    nx.write_graphml(to_networkx(final), path)


_DOT_SHAPES = {"rectangle": "box", "rounded_rect": "box", "diamond": "diamond",
               "ellipse": "ellipse", "unknown": "plaintext"}


def _q(text):
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_dot(final):
    """Graphviz DOT text of the recognised diagram. Elements with an error are drawn in red."""
    flagged = {w["element"] for w in final["validation_warnings"] if w["severity"] == "error"}
    lines = ["digraph diagram {", "  rankdir=TB;", '  node [fontname="Helvetica"];']
    for n in final["nodes"]:
        attrs = [f"label={_q(n['label'] or n['id'])}", f"shape={_DOT_SHAPES.get(n['shape_type'], 'box')}"]
        if n["shape_type"] == "rounded_rect":
            attrs.append('style="rounded"')
        if n["id"] in flagged:
            attrs.append('color="red"')
            attrs.append("penwidth=2")
        lines.append(f"  {n['id']} [{', '.join(attrs)}];")
    for e in final["edges"]:
        if not e["source"] or not e["target"]:
            continue                                   # dangling connectors are listed as warnings
        attrs = [f"label={_q(e['label'])}"] if e["label"] else []
        if not e["directed"]:
            attrs.append("dir=none")
        if e["id"] in flagged:
            attrs.append('color="red"')
        lines.append(f"  {e['source']} -> {e['target']}" + (f" [{', '.join(attrs)}]" if attrs else "") + ";")
    lines.append("}")
    return "\n".join(lines)
