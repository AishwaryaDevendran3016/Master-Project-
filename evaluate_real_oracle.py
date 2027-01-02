"""Evaluate stages 6-8 on real hand-drawn photos, independently of shape detection and OCR.

Shape detection (stage 3) and OCR (stage 4) are replaced by the hand-annotated ground truth
("oracle" input): the annotated boxes become the shapes, and the annotated labels become the texts.
Line detection (stage 3) and everything from stage 6 on run as in the real pipeline. This measures
what the graph, diagram type and validation modules can do on real handwriting once the shapes
are known.

With --full, stages 3-5 run as in the real pipeline instead (end-to-end result); detected shapes
are named after the annotated shape they overlap, so edges can still be compared.

Usage:  python evaluate_real_oracle.py [split] [set] [--full]
        split: tuning | test | digital | all (default all)
        set:   real    -> data/real_photos/<ID>.jpg      + groundtruth/real/<ID>.json (paper photos)
               digital -> data/digital_sketches/<ID>.png + groundtruth/digital/<ID>.json
                          (drawn by hand with mouse/touch in a paint program)
"""
import csv
import glob
import json
import os
import sys

from s1_input import load_image
from s2_preprocess import preprocess
from s3_shapes import add_arrowheads, find_segments
from s6_graph import build_graph
from s7_diagram_type import identify_diagram
from s8_validate import TEXT_CODES, validate
from schemas import ShapeRecord, TextRecord

IGNORED = TEXT_CODES | {"input_quality"}


def oracle_inputs(gt):
    shapes, texts = [], []
    for i, s in enumerate(gt["shapes"], start=1):
        x, y, w, h = s["bbox"]
        sid = f"S{i:03d}"
        shapes.append(ShapeRecord(sid, s["shape_type"], [x, y, w, h], [x + w / 2, y + h / 2], 1.0))
        texts.append(TextRecord(sid, "node_label", s["label"], s["label"], 1.0, "oracle label"))
    return shapes, texts


def full_inputs(img, binary, gt):
    """Shapes from stage 3 and labels from stage 4/5, as in the real pipeline. Each detected shape is
    given the label of the annotated shape it overlaps most (IoU >= 0.3), so edges can be compared."""
    from evaluate import iou
    from s3_shapes import find_shapes
    from s4_ocr import ocr_node_labels
    from s5_normalise import normalise_all
    shapes = find_shapes(binary)
    texts = ocr_node_labels(preprocess(img)["gray"], shapes)
    normalise_all(texts)
    names = {}
    for s in shapes:
        best = max(gt["shapes"], key=lambda g: iou(s.bbox, g["bbox"]))
        names[s.shape_id] = best["label"] if iou(s.bbox, best["bbox"]) >= 0.3 else f"(extra {s.shape_id})"
    return shapes, texts, names


def run_one(photo, gt, use_text=True, full=False):
    img, _ = load_image(photo)
    binary = preprocess(img)["binary"]
    if full:
        shapes, texts, names = full_inputs(img, binary, gt)
    else:
        shapes, texts = oracle_inputs(gt)
        names = None
    segments = add_arrowheads(binary, find_segments(binary, shapes))
    _, all_edges, _ = build_graph(shapes, segments, binary)
    edges = [e for e in all_edges if e.source and e.target and e.source != e.target]
    dtype, _, evidence = identify_diagram(shapes, texts if use_text else [], edges)
    issues = validate(None, shapes, all_edges, texts, dtype)
    return shapes, edges, dtype, evidence, issues, names


def edge_scores(shapes, edges, gt, directed, names=None):
    label = names or {s.shape_id: g["label"] for s, g in zip(shapes, gt["shapes"])}
    norm = (lambda a, b: (a, b)) if directed else (lambda a, b: frozenset((a, b)))
    pred = {norm(label[e.source], label[e.target]) for e in edges}
    true = {norm(a, b) for a, b in gt["edges"]}
    tp = len(pred & true)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(true) if true else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1, sorted(map(str, true - pred)), sorted(map(str, pred - true))


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "all"
    dataset = sys.argv[2] if len(sys.argv) > 2 else "real"
    full = "--full" in sys.argv          # full pipeline: shapes from stage 3, labels from OCR
    folder, ext = {"real": ("real_photos", ".jpg"), "digital": ("digital_sketches", ".png")}[dataset]
    rows = []
    for gpath in sorted(glob.glob(f"groundtruth/{dataset}/*.json")):
        gt = json.load(open(gpath, encoding="utf-8"))
        photo = os.path.join("data", folder, os.path.splitext(os.path.basename(gpath))[0] + ext)
        if not os.path.exists(photo) or (split != "all" and gt["split"] != split):
            continue
        if any(s["bbox"] is None for s in gt["shapes"]):
            continue
        shapes, edges, dtype, evidence, issues, names = run_one(photo, gt, full=full)
        dtype_notext = run_one(photo, gt, use_text=False, full=full)[2]
        directed = gt["diagram_type"] == "flowchart"
        p, r, f1, missing, extra = edge_scores(shapes, edges, gt, directed, names)
        codes = sorted({i.code for i in issues if i.code not in IGNORED and i.severity in ("error", "warning")})
        expected = gt["expected_issue"] or []
        rows.append({
            "id": os.path.splitext(os.path.basename(photo))[0], "split": gt["split"], "type": gt["diagram_type"],
            "defect": gt["defect"], "predicted_type": dtype, "type_ok": dtype == gt["diagram_type"],
            "type_ok_without_text": dtype_notext == gt["diagram_type"],
            "edge_precision": round(p, 3), "edge_recall": round(r, 3), "edge_f1": round(f1, 3),
            "missing_edges": "; ".join(missing), "extra_edges": "; ".join(extra),
            "expected_issue": "/".join(expected), "reported": " ".join(codes),
            "defect_found": any(c in codes for c in expected) if expected else "",
            "false_alarm": bool(codes) if not expected else "",
        })

    for r in rows:
        print(f"{r['id']} [{r['split']:6}] type {r['predicted_type']:12} {'ok ' if r['type_ok'] else 'NO '}"
              f"edgeF1 {r['edge_f1']:.2f}  reported: {r['reported'] or '-'}"
              + (f"  | expected {r['expected_issue']}: {'found' if r['defect_found'] else 'MISSED'}" if r['expected_issue'] else ""))
        if r["missing_edges"] or r["extra_edges"]:
            print(f"      missing: {r['missing_edges'] or '-'}   extra: {r['extra_edges'] or '-'}")

    if rows:
        n = len(rows)
        valid = [r for r in rows if not r["expected_issue"]]
        broken = [r for r in rows if r["expected_issue"]]
        print(f"\nPhotos: {n}  (valid {len(valid)}, with a deliberate error {len(broken)})")
        print(f"Diagram type correct: {sum(r['type_ok'] for r in rows)}/{n}"
              f"  (without any text: {sum(r['type_ok_without_text'] for r in rows)}/{n})")
        print(f"Edge F1 (mean): {sum(r['edge_f1'] for r in rows) / n:.3f}")
        if broken:
            print(f"Deliberate errors found: {sum(bool(r['defect_found']) for r in broken)}/{len(broken)}")
        if valid:
            print(f"Valid diagrams with a false alarm: {sum(bool(r['false_alarm']) for r in valid)}/{len(valid)}")
        os.makedirs("out", exist_ok=True)
        out = os.path.join("out", f"{dataset}_{'full' if full else 'oracle'}_{split}.csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
