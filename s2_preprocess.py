import cv2
import numpy as np


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _odd(n):
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


def normalise_lighting(gray):
    """Remove shadows and uneven light so the paper becomes close to white everywhere."""
    side = min(gray.shape[:2])
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10)
    # The background is a heavy blur, scaled to the image size.
    background = cv2.GaussianBlur(denoised, (0, 0), sigmaX=side / 30)
    return cv2.divide(denoised, background, scale=255)


def _ink_map(norm, block, C, close_px):
    binary = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block, C)
    if close_px:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def _score(binary):
    """Count closed, box-like outlines. More of them means the pen lines were captured well."""
    H, W = binary.shape
    contours, hier = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    hier = hier[0]
    good = 0
    for i, c in enumerate(contours):
        parent = hier[i][3]
        if parent == -1 or hier[parent][3] != -1:
            continue                                  # only the inside of a top-level outline
        area = cv2.contourArea(c)
        if not (0.002 * H * W < area < 0.2 * H * W):
            continue
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 0.03 * min(H, W) or max(w, h) / min(w, h) > 6:
            continue
        approx = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        if 4 <= len(approx) <= 10:
            good += 1
    return good if good <= 40 else 0                  # many outlines usually means noise


def robust_binarise(norm):
    """Try several settings and keep the one that finds the most closed outlines."""
    side = min(norm.shape[:2])
    best_bin, best_score, best_cfg = None, -1, None
    for block_frac in (0.02, 0.035, 0.05):
        for C in (8, 15):
            for close_px in (0, 3, 5):
                block = _odd(side * block_frac)
                b = _ink_map(norm, block, C, close_px)
                s = _score(b)
                if s > best_score:
                    best_bin, best_score = b, s
                    best_cfg = {"block": block, "C": C, "close_px": close_px, "outlines": s}
    return best_bin, best_cfg


def rotate(img, angle, border):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def _line_angles(binary, max_angle):
    """Angles of long, nearly horizontal strokes in degrees, one per stroke."""
    side = min(binary.shape[:2])
    lines = cv2.HoughLinesP(binary, 1, np.pi / 360, threshold=80,
                            minLineLength=int(0.12 * side), maxLineGap=int(0.01 * side))
    if lines is None:
        return []
    # Several Hough lines can lie on one stroke: keep the longest line per place.
    kept = []
    for x1, y1, x2, y2 in sorted(lines.reshape(-1, 4).tolist(),
                                 key=lambda l: -np.hypot(l[2] - l[0], l[3] - l[1])):
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) > max_angle:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if all(abs(cy - k[2]) > 0.02 * side or abs(cx - k[1]) > 0.12 * side for k in kept):
            kept.append((angle, cx, cy))
    return [k[0] for k in kept]


def estimate_skew(binary, max_angle=10.0, min_lines=4, max_spread=1.5):
    """Page rotation in degrees, measured on long strokes only.

    Handwriting and sloping hand-drawn boxes must not rotate the page. The angle is used only if
    several long horizontal lines agree on it and the vertical lines are turned the same way
    (a really rotated page turns both). Otherwise the page is left as it is (0.0).
    """
    horizontal = _line_angles(binary, max_angle)
    if len(horizontal) < min_lines:
        return 0.0
    middle = float(np.median(horizontal))
    spread = float(np.median(np.abs(np.array(horizontal) - middle)))
    if spread > max_spread or abs(middle) < 1.0:
        return 0.0
    vertical = _line_angles(cv2.rotate(binary, cv2.ROTATE_90_CLOCKWISE), max_angle)
    if len(vertical) >= 2 and abs(float(np.median(vertical)) - middle) > 2.5:
        return 0.0
    return round(middle, 1)


def preprocess(img):
    gray = to_gray(img)
    norm = normalise_lighting(gray)
    binary, cfg = robust_binarise(norm)

    angle = estimate_skew(binary)
    if angle != 0.0:
        norm = rotate(norm, angle, 255)
        binary = rotate(binary, angle, 0)
    _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    return {"gray": norm, "binary": binary, "skew_deg": angle, "config": cfg}
