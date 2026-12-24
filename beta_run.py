import os
import sys

import cv2

from pipeline import run

MAX_MB = 25                 # phone photos can be large
MIN_SHORT_SIDE_HARD = 200   # below this the drawing cannot be recovered at all
ALLOWED = {".png", ".jpg", ".jpeg"}


def check_input(path):
    """Return blocking problems only. An empty list means the file can be processed.
    Blur and low resolution are not blocking; the pipeline reports them as warnings."""
    if not os.path.isfile(path):
        return ["file not found"]

    problems = []
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED:
        problems.append(f"format '{ext}' not supported; use PNG or JPG")

    size_mb = os.path.getsize(path) / 1_000_000
    if size_mb > MAX_MB:
        problems.append(f"file is {size_mb:.1f} MB; the limit is {MAX_MB} MB")

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return problems + ["file could not be read as an image"]

    h, w = img.shape[:2]
    if min(h, w) < MIN_SHORT_SIDE_HARD:
        problems.append(f"image is {w}x{h} px; too small to recover the drawing "
                        f"(shorter side must be at least {MIN_SHORT_SIDE_HARD} px)")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.std() < 10:
        problems.append("image is almost uniform; no drawing found")

    return problems


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python beta_run.py <image>")
    path = sys.argv[1]

    problems = check_input(path)
    if problems:
        print("REJECTED: this file cannot be processed.")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    result = run(path, "out")
    nodes, edges = len(result["shapes"]), len(result["edges"])

    print(f"Source       : {os.path.basename(path)}")
    print(f"Diagram type : {result['diagram_type']}")
    print(f"Nodes        : {nodes}")
    print(f"Edges        : {edges}")
    print(f"Warnings     : {len(result['issues'])}")
    if nodes == 0:
        print("RESULT: NOT USABLE. No nodes were detected. Files in out/ are for debugging only.")
    else:
        print("RESULT: PARTIAL. Check the warnings and the overlay in out/ before using the output.")
    for i in result["issues"]:
        print(f"  - {i.get('severity', 'warning'):7} [{i['code']}] {i['message']} {i['location'] or ''}")


if __name__ == "__main__":
    main()
