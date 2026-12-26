"""Measure shape detection (stage 3) on real hand-drawn diagrams against the annotated boxes.

A detected shape matches an annotated one if their boxes overlap with IoU >= 0.5 (also reported
for 0.3, because annotated boxes include overshooting strokes while detected boxes follow the
inside of the outline). Each annotation is matched at most once.

Usage:  python evaluate_real_shapes.py [split] [set]     (same arguments as evaluate_real_oracle.py)
"""
import glob
import json
import os
import sys

from evaluate import iou
from s1_input import load_image
from s2_preprocess import preprocess
from s3_shapes import find_shapes


def match(pred, gt, thr):
    used, tp, type_ok = set(), 0, 0
    for p in sorted(pred, key=lambda s: -s.bbox[2] * s.bbox[3]):
        best, bi = 0.0, None
        for i, g in enumerate(gt):
            if i in used:
                continue
            v = iou(p.bbox, g["bbox"])
            if v > best:
                best, bi = v, i
        if bi is not None and best >= thr:
            used.add(bi)
            tp += 1
            type_ok += p.shape_type == gt[bi]["shape_type"]
    return tp, type_ok


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "all"
    dataset = sys.argv[2] if len(sys.argv) > 2 else "real"
    folder, ext = {"real": ("real_photos", ".jpg"), "digital": ("digital_sketches", ".png")}[dataset]
    tot = {0.5: [0, 0, 0, 0], 0.3: [0, 0, 0, 0]}
    for gpath in sorted(glob.glob(f"groundtruth/{dataset}/*.json")):
        gt = json.load(open(gpath, encoding="utf-8"))
        if split != "all" and gt["split"] != split:
            continue
        name = os.path.splitext(os.path.basename(gpath))[0]
        path = os.path.join("data", folder, name + ext)
        if not os.path.exists(path) or any(s["bbox"] is None for s in gt["shapes"]):
            continue
        img, _ = load_image(path)
        pred = find_shapes(preprocess(img)["binary"])
        line = f"{name}: found {len(pred):2d}, annotated {len(gt['shapes'])}"
        for thr in (0.5, 0.3):
            tp, tok = match(pred, gt["shapes"], thr)
            t = tot[thr]
            t[0] += tp; t[1] += len(pred); t[2] += len(gt["shapes"]); t[3] += tok
            line += f" | IoU>={thr}: {tp} matched"
        print(line)
    for thr, (tp, np_, ng, tok) in tot.items():
        p = tp / np_ if np_ else 0.0
        r = tp / ng if ng else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        print(f"IoU>={thr}: precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}  type correct on matches {tok}/{tp}")


if __name__ == "__main__":
    main()
