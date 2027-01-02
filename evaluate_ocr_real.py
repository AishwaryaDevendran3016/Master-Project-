"""Stage 4-5 evaluation on real hand-drawn images, with annotated ("oracle") shapes.

Owner: Nell. The hand-annotated boxes in groundtruth/real and groundtruth/digital replace
shape detection, so the numbers measure the OCR and the normalisation only, not stage 3.

    python evaluate_ocr_real.py                    # engine from config.py (default tesseract)
    python evaluate_ocr_real.py --engine trocr     # handwriting model

Metrics per set and split (tuning / test / digital):
    CER            character edit distance / characters of the true label (0 = perfect)
    exact          labels read with no error at all
    normalised ok  normalise(read) == normalise(truth): the label ends on the right canonical term
    s/label        average time per label
A CSV with every label (truth, read, normalised) is written to out/ for the error analysis.
"""
import argparse
import csv
import glob
import json
import os
import statistics
import time

from config import CFG

SETS = [("real_photos", "data/real_photos", "groundtruth/real"),
        ("digital_sketches", "data/digital_sketches", "groundtruth/digital")]


def find_image(img_dir, gt_path, gt):
    if gt.get("image") and os.path.exists(os.path.join(img_dir, gt["image"])):
        return os.path.join(img_dir, gt["image"])
    stem = os.path.splitext(os.path.basename(gt_path))[0]
    hits = glob.glob(os.path.join(img_dir, stem + ".*"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["tesseract", "trocr"], default=None)
    args = ap.parse_args()
    if args.engine:
        CFG.ocr_engine = args.engine

    # imported after the engine is set
    from evaluate import cer
    from s1_input import load_image
    from s2_preprocess import preprocess
    from s4_ocr import ocr_node_labels
    from s5_normalise import normalise
    from schemas import ShapeRecord

    os.makedirs("out", exist_ok=True)
    csv_path = os.path.join("out", f"ocr_real_{CFG.ocr_engine}.csv")
    rows, groups = [], {}
    for set_name, img_dir, gt_dir in SETS:
        for gt_path in sorted(glob.glob(os.path.join(gt_dir, "*.json"))):
            with open(gt_path, encoding="utf-8") as f:
                gt = json.load(f)
            path = find_image(img_dir, gt_path, gt)
            if not path:
                continue
            img, _ = load_image(path)
            gray = preprocess(img)["gray"]
            shapes = [ShapeRecord(f"S{i:03d}", s["shape_type"], s["bbox"],
                                  [s["bbox"][0] + s["bbox"][2] / 2, s["bbox"][1] + s["bbox"][3] / 2], 1.0)
                      for i, s in enumerate(gt["shapes"], 1)]
            t0 = time.time()
            texts = ocr_node_labels(gray, shapes)
            per_label = (time.time() - t0) / max(1, len(shapes))
            split = gt.get("split", "digital" if set_name == "digital_sketches" else "-")
            for s, t in zip(gt["shapes"], texts):
                truth = s.get("label", "")
                if not truth:
                    continue
                c = cer(truth, t.raw_text)
                norm_ok = normalise(t.raw_text)[0].lower() == normalise(truth)[0].lower()
                rows.append({"set": set_name, "split": split, "image": os.path.basename(path),
                             "shape_type": s["shape_type"], "truth": truth, "read": t.raw_text,
                             "normalised": normalise(t.raw_text)[0], "cer": round(c, 3),
                             "exact": int(c == 0), "normalised_ok": int(norm_ok),
                             "confidence": t.confidence, "seconds": round(per_label, 3)})
                groups.setdefault((set_name, split), []).append(rows[-1])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"OCR engine: {CFG.ocr_engine}" + (f"  ({CFG.trocr_model})" if CFG.ocr_engine == "trocr" else f"  ({CFG.ocr_lang})"))
    print(f"{'set':<18}{'split':<9}{'labels':>7}{'CER mean':>10}{'CER median':>12}{'exact':>9}{'normalised ok':>15}{'s/label':>9}")
    order = sorted(groups) + [("ALL", "")]
    for key in order:
        g = rows if key == ("ALL", "") else groups[key]
        n = len(g)
        print(f"{key[0]:<18}{key[1]:<9}{n:>7}{statistics.mean(r['cer'] for r in g):>10.3f}"
              f"{statistics.median(r['cer'] for r in g):>12.3f}{sum(r['exact'] for r in g):>5}/{n:<3}"
              f"{sum(r['normalised_ok'] for r in g):>10}/{n:<4}{statistics.mean(r['seconds'] for r in g):>9.2f}")
    print(f"\nEvery label: {csv_path}")


if __name__ == "__main__":
    main()
