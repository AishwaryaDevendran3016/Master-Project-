"""Measure how well the validator (stage 8) finds real errors without false alarms.

Runs the full pipeline on dataset/validation (made by make_validation_set.py) and reports:
  - detection rate per defect: share of broken diagrams where the expected issue code was reported
  - false alarm rate: share of VALID diagrams with at least one structural error or warning
  - diagram-level precision / recall for "this diagram is invalid"

Only structural issues are scored. Label issues depend on OCR (stage 4) and input warnings on
image quality, so they are excluded here and evaluated elsewhere.

Usage:  python evaluate_validation.py [dataset/validation]
"""
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

from pipeline import run
from s8_validate import TEXT_CODES

IGNORED = TEXT_CODES | {"input_quality"}


def structural(issues):
    """Issue codes that count as 'the validator says something is wrong'."""
    return {i["code"] for i in issues
            if i["code"] not in IGNORED and i.get("severity", "warning") in ("error", "warning")}


def main():
    folder = (sys.argv[1] if len(sys.argv) > 1 else "dataset/validation").rstrip("/")
    out_dir = os.path.join("out", os.path.basename(folder))
    paths = sorted(glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")))
    if not paths:
        sys.exit(f"no images in {folder}; run make_validation_set.py first")

    rows = []
    for p in paths:
        with open(os.path.splitext(p)[0] + ".json", encoding="utf-8") as f:
            gt = json.load(f)
        res = run(p, out_dir)
        codes = structural(res["issues"])
        expected = gt["expected_issue"]
        if isinstance(expected, str):
            expected = [expected]
        rows.append({
            "image": os.path.basename(p),
            "kind": gt["diagram_type"],
            "defect": gt["defect"],
            "expected": "/".join(expected) if expected else "",
            "predicted_type": res["diagram_type"],
            "reported": sorted(codes),
            "detected": any(c in codes for c in expected) if expected else None,
            "flagged": bool(codes),
        })

    # Detection rate per defect
    print(f"{'diagram':11} {'defect':18} {'expected code':38} {'detected':>9}")
    by_defect = defaultdict(list)
    for r in rows:
        by_defect[(r["kind"], r["defect"])].append(r)
    for (kind, defect), grp in sorted(by_defect.items()):
        if defect == "none":
            continue
        hit = sum(r["detected"] for r in grp)
        print(f"{kind:11} {defect:18} {grp[0]['expected']:38} {hit:>4}/{len(grp):<4}")

    # False alarms on valid diagrams
    valid = [r for r in rows if r["defect"] == "none"]
    invalid = [r for r in rows if r["defect"] != "none"]
    fa = [r for r in valid if r["flagged"]]
    print(f"\nValid diagrams with a false alarm: {len(fa)}/{len(valid)}")
    fa_codes = Counter(c for r in fa for c in r["reported"])
    if fa_codes:
        print("  false-alarm codes: " + ", ".join(f"{c} x{n}" for c, n in fa_codes.most_common()))

    # Diagram-level precision / recall for the class "invalid"
    tp = sum(r["flagged"] for r in invalid)
    fp = len(fa)
    fn = len(invalid) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    exact = sum(r["detected"] for r in invalid) / len(invalid) if invalid else 0.0
    type_ok = sum(r["predicted_type"] == r["kind"] for r in rows) / len(rows)
    print(f"\nDiagram level ('is invalid'): precision {precision:.3f}, recall {recall:.3f}")
    print(f"Right issue code for the injected defect: {exact:.3f}")
    print(f"Diagram type correct on this set: {type_ok:.3f}")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "validation_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "reported": " ".join(r["reported"])})
    print(f"Saved {out_dir}/validation_results.csv")


if __name__ == "__main__":
    main()
