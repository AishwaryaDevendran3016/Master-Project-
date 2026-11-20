import cv2


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = img.shape[:2]
    warnings = []
    if min(h, w) < 800:
        warnings.append(f"low resolution ({w}x{h}); aim for at least about 1000 px on the short side")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Variance of the Laplacian: sharp images have many edges, so high variance.
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness < 100:
        warnings.append(f"image may be blurry (sharpness score {sharpness:.0f})")

    return img, warnings
