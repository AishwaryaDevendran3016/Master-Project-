import json
import sys


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    return round(edit_distance(ref, hyp) / max(len(ref), 1), 3)


def evaluate(pred, gt, iou_thr=0.5):
    report = {}

    # 1. Shape detection: greedy matching by IoU
    used, matches = set(), []
    for s in pred["shapes"]:
        best, best_i = 0.0, None
        for i, g in enumerate(gt["shapes"]):
            if i in used:
                continue
            v = iou(s["bbox"], g["bbox"])
            if v > best:
                best, best_i = v, i
        if best_i is not None and best >= iou_thr:
            used.add(best_i)
            matches.append((s, gt["shapes"][best_i]))
    tp = len(matches)
    fp = len(pred["shapes"]) - tp
    fn = len(gt["shapes"]) - tp
    p, r, f = prf(tp, fp, fn)
    report["shape_detection"] = {"precision": p, "recall": r, "f1": f, "iou_threshold": iou_thr}
    type_ok = sum(1 for s, g in matches if s["shape_type"] == g["shape_type"])
    report["shape_type_accuracy_on_matches"] = round(type_ok / len(matches), 3) if matches else None

    # 2. OCR: CER on matched node labels (raw OCR text vs ground truth)
    text_by_id = {t["shape_id"]: t for t in pred["texts"] if t["kind"] == "node_label"}
    cers = [cer(g["label"], text_by_id[s["shape_id"]]["raw_text"])
            for s, g in matches if s["shape_id"] in text_by_id and g.get("label")]
    report["ocr_cer_mean"] = round(sum(cers) / len(cers), 3) if cers else None

    # 3. Edge relations on normalised labels
    id_to_label = {sid: t["normalised_text"] for sid, t in text_by_id.items()}
    pred_pairs = set()
    for e in pred["edges"]:
        a, b = id_to_label.get(e["source"]), id_to_label.get(e["target"])
        if a and b:
            pred_pairs.add((a, b))
    gt_pairs = {tuple(e) for e in gt["edges"]}
    tp = len(pred_pairs & gt_pairs)
    fp = len(pred_pairs - gt_pairs)
    fn = len(gt_pairs - pred_pairs)
    p, r, f = prf(tp, fp, fn)
    report["edge_relations"] = {"precision": p, "recall": r, "f1": f}

    # 4. Diagram type
    report["diagram_type"] = {"predicted": pred["diagram_type"], "expected": gt.get("diagram_type"),
                              "correct": pred["diagram_type"] == gt.get("diagram_type")}
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python evaluate.py <pipeline_output.json> <groundtruth.json>")
    with open(sys.argv[1], encoding="utf-8") as f:
        pred = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f:
        gt = json.load(f)
    rep = evaluate(pred, gt)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
