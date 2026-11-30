import cv2
import numpy as np


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalise_lighting(gray):
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10)
    # A large median blur estimates the background (paper + shadows).
    background = cv2.medianBlur(denoised, 51)
    # Dividing by the background flattens shadows: paper becomes ~255 everywhere.
    return cv2.divide(denoised, background, scale=255)


def binarise(norm):
    # THRESH_BINARY_INV: dark ink becomes white (255) on a black background.
    binary = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 15)
    # Closing bridges small gaps where the pen line broke, so outlines become closed contours.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def rotate(img, angle, border):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)



def _alignment_score(binary):
    # Horizontal strokes make strong peaks in the row sums.
    # A well-aligned page has the most "peaky" row profile, which means the highest variance.
    return float(np.var(binary.sum(axis=1, dtype=np.float64)))


def estimate_skew(binary, max_angle=10.0, step=0.5):
    best_angle, best_score = 0.0, _alignment_score(binary)
    for angle in np.arange(-max_angle, max_angle + step, step):
        score = _alignment_score(rotate(binary, float(angle), 0))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def preprocess(img):
    gray = to_gray(img)
    norm = normalise_lighting(gray)
    binary = binarise(norm)

    angle = estimate_skew(binary)
    if angle != 0.0:
        norm = rotate(norm, angle, 255)
        binary = rotate(binary, angle, 0)
    _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    return {"gray": norm, "binary": binary, "skew_deg": angle}
