"""Run the pipeline on every image in a dataset folder and report average scores.

Usage:  python run_dataset.py dataset/tuning
"""
import csv
import glob
import json
import os
import statistics
import sys

import cv2

from evaluate import evaluate
from pipeline import run
from s1_input import load_image

KEYS = ["shape_F1", "type_acc", "OCR_CER", "edge_F1", "diagram_ok"]


def score(rep):
    return {
        "shape_F1": rep["shape_detection"]["f1"],
        "type_acc": rep["shape_type_accuracy_on_matches"],
        "OCR_CER": rep["ocr_cer_mean"],
        "edge_F1": rep["edges_by_node_identity"]["f1"],
        "diagram_ok": 1.0 if rep["diagram_type"]["correct"] else 0.0,
    }


def avg(rows, key):
    vals = [r["scores"][key] for r in rows if r["scores"][key] is not None]
    return round(statistics.mean(vals), 3) if vals else None


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python run_dataset.py <folder>")
    folder = sys.argv[1].rstrip("/")
    out_dir = os.path.join("out", "dataset_" + os.path.basename(folder))
    paths = sorted(glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")))
    if not paths:
        sys.exit(f"no images found in {folder}")

    rows = []
    for img_path in paths:
        name = os.path.basename(img_path)
        with open(os.path.splitext(img_path)[0] + ".json", encoding="utf-8") as f:
            gt = json.load(f)
        sh, sw = cv2.imread(img_path).shape[:2]
        wh, ww = load_image(img_path)[0].shape[:2]     # the size the pipeline works at
        try:
            res = run(img_path, out_dir)
        except Exception as e:
            rows.append({"name": name, "scores": None, "error": str(e)})
            continue
        for s in res["shapes"]:                         # predicted boxes -> saved-image pixels
            x, y, w, h = s["bbox"]
            s["bbox"] = [x * sw / ww, y * sh / wh, w * sw / ww, h * sh / wh]
        rep = evaluate(res, gt)
        rows.append({"name": name, "scores": score(rep), "kind": gt["diagram_type"],
                     "pred_shapes": len(res["shapes"]), "gt_shapes": len(gt["shapes"])})

    print(f"{'image':30} {'shapes p/gt':>11} {'shapeF1':>8} {'type':>6} {'CER':>6} {'edgeF1':>7} {'dtype':>6}")
    for r in rows:
        if r["scores"] is None:
            print(f"{r['name']:30} ERROR: {r['error']}")
            continue
        s = r["scores"]
        print(f"{r['name']:30} {str(r['pred_shapes']) + '/' + str(r['gt_shapes']):>11} "
              f"{str(s['shape_F1']):>8} {str(s['type_acc']):>6} {str(s['OCR_CER']):>6} "
              f"{str(s['edge_F1']):>7} {int(s['diagram_ok']):>6}")

    ok = [r for r in rows if r["scores"] is not None]
    print(f"\nImages: {len(rows)}, processed: {len(ok)}")
    for kind in ["flowchart", "er_diagram", None]:
        grp = [r for r in ok if kind is None or r["kind"] == kind]
        if grp:
            label = kind or "all"
            print(f"{label:12} " + "  ".join(f"{k}={avg(grp, k)}" for k in KEYS))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "pred_shapes", "gt_shapes"] + KEYS)
        for r in ok:
            w.writerow([r["name"], r["pred_shapes"], r["gt_shapes"]] + [r["scores"][k] for k in KEYS])
    print(f"Saved {out_dir}/summary.csv")


if __name__ == "__main__":
    main()
