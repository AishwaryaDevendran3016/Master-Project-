import os
import sys

import cv2

from pipeline import run

MAX_MB = 10                 # file size limit
MIN_SHORT_SIDE = 1000       # pixels, shorter side of the image
MIN_SHARPNESS = 100         # variance of the Laplacian; below this the image is blurry
ALLOWED = {".png", ".jpg", ".jpeg"}


def check_input(path):
    """Return a list of problems. An empty list means the image is accepted."""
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
    if min(h, w) < MIN_SHORT_SIDE:
        problems.append(f"resolution is {w}x{h} px; the shorter side must be at least {MIN_SHORT_SIDE} px")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness < MIN_SHARPNESS:
        problems.append(f"image looks blurry (sharpness {sharpness:.0f}); hold the camera steady or rescan")

    return problems


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv        # testing only: skips the input checks
    if not args:
        sys.exit("usage: python beta_run.py <image> [--force]")
    path = args[0]

    problems = check_input(path)
    if problems and not force:
        print("REJECTED: this image cannot be processed yet.")
        for p in problems:
            print(f"  - {p}")
        print("Scan or photograph the diagram again following the input guide, then rerun.")
        sys.exit(1)
    if problems:
        print("Forced run, input checks skipped:")
        for p in problems:
            print(f"  - {p}")
        print()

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
        print(f"  - [{i['code']}] {i['message']} {i['location'] or ''}")


if __name__ == "__main__":
    main()
