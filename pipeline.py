import json
import os
import sys
from dataclasses import asdict

import cv2

from schemas import SCHEMA_VERSION, EdgeRecord, Issue, ShapeRecord, TextRecord
from s1_input import load_image
from s2_preprocess import preprocess
from s3_shapes import find_shapes, find_segments, add_arrowheads
from s4_ocr import ocr_node_labels, find_free_text, ocr_free_text
from s5_normalise import normalise_all
from s6_graph import build_graph, attach_edge_labels
from s7_diagram_type import identify_diagram
from s8_validate import validate
from s9_export import build_final_graph, save_graphml, to_dot


def save_overlay(img, shapes, edges, path):
    canvas = img.copy()
    for s in shapes:
        x, y, w, h = s.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 200, 0), 3)
        cv2.putText(canvas, s.shape_id, (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    for e in edges:
        mx, my = int(e.midpoint[0]), int(e.midpoint[1])
        cv2.circle(canvas, (mx, my), 8, (0, 0, 255), -1)
        cv2.putText(canvas, e.edge_id, (mx + 10, my), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(path, canvas)


def run(image_path, out_dir="out"):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    issues = []

    # Stage 1: input check (warnings only; blocking checks happen in beta_run.py)
    img, quality_warnings = load_image(image_path)
    issues += [Issue("input_quality", w) for w in quality_warnings]

    # Stage 2: preprocessing
    pre = preprocess(img)
    gray, binary = pre["gray"], pre["binary"]

    # Stage 3: shapes and connectors
    shapes = find_shapes(binary)
    # Only look for connectors when nodes were found; otherwise every line becomes a false edge.
    segments = add_arrowheads(binary, find_segments(binary, shapes)) if shapes else []

    # Stage 4: OCR
    node_texts = ocr_node_labels(gray, shapes)
    free_texts = ocr_free_text(gray, find_free_text(binary, shapes))
    texts = node_texts + [rec for rec, _ in free_texts]

    # Stage 5: normalisation (modifies the same record objects)
    normalise_all(texts)

    # Stage 6: graph
    G, all_edges, graph_issues = build_graph(shapes, segments, binary)
    attach_edge_labels(all_edges, free_texts)
    issues += graph_issues

    # Only connectors that join two different nodes become edges. The others are passed to the
    # validator, which reports them as dangling connectors or self-loops.
    edges = [e for e in all_edges if e.source is not None and e.target is not None and e.source != e.target]

    # Stages 7 and 8: diagram type and validation
    diagram_type, dtype_conf, evidence = identify_diagram(shapes, texts, edges)
    issues += validate(G, shapes, all_edges, texts, diagram_type)

    result = {
        "schema_version": SCHEMA_VERSION,
        "source_image": os.path.basename(image_path),
        "skew_deg": pre["skew_deg"],
        "diagram_type": diagram_type,
        "diagram_type_confidence": dtype_conf,
        "diagram_type_evidence": evidence,
        "shapes": [asdict(s) for s in shapes],
        "texts": [asdict(t) for t in texts],
        "edges": [asdict(e) for e in edges],
        "unlinked_edges": [asdict(e) for e in all_edges if e not in edges],
        "graph": {"nodes": list(G.nodes), "edges": [[u, v] for u, v in G.edges]},
        "issues": [asdict(i) for i in issues],
    }

    # Stage 9: final graph in the agreed team format, plus GraphML and DOT for other tools
    final = build_final_graph(result)
    result["final_graph"] = final
    result["dot"] = to_dot(final)

    with open(os.path.join(out_dir, base + ".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, base + "_graph.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    save_graphml(final, os.path.join(out_dir, base + ".graphml"))
    with open(os.path.join(out_dir, base + ".dot"), "w", encoding="utf-8") as f:
        f.write(result["dot"])
    save_overlay(img, shapes, edges, os.path.join(out_dir, base + "_overlay.png"))
    return result


def revalidate(result, diagram_type):
    """Check the same recognised diagram against the rules of another notation.

    Used by the demo when the person corrects the detected diagram type. Recognition is not
    repeated; only stage 8 (validation) and stage 9 (final graph) are run again.
    """
    shapes = [ShapeRecord(**s) for s in result["shapes"]]
    texts = [TextRecord(**t) for t in result["texts"]]
    edges = [EdgeRecord(**e) for e in result["edges"] + result.get("unlinked_edges", [])]
    kept = [i for i in result["issues"] if i["code"] == "input_quality"]
    new = dict(result, diagram_type=diagram_type,
               diagram_type_evidence=result["diagram_type_evidence"] + [f"type set by the user to {diagram_type}"])
    new["issues"] = kept + [asdict(i) for i in validate(None, shapes, edges, texts, diagram_type)]
    new["final_graph"] = build_final_graph(new)
    new["dot"] = to_dot(new["final_graph"])
    return new


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python pipeline.py <image> [out_dir]")
    res = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "out")
    print(f"Diagram type : {res['diagram_type']} (confidence {res['diagram_type_confidence']})")
    print(f"Nodes        : {len(res['shapes'])}")
    print(f"Edges        : {len(res['edges'])}")
    print(f"Issues       : {len(res['issues'])}")
    for i in res["issues"]:
        print(f"  - {i['severity']:7} [{i['code']}] {i['message']} {i['location'] or ''}")
