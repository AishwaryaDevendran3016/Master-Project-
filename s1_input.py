import cv2

WORK_SIDE = 1400   # every image is scaled to this shorter side, so one set of settings works for all photos


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = img.shape[:2]
    warnings = []
    # Check sharpness on the original photo, before any resizing.
    sharpness = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    if min(h, w) < 800:
        warnings.append(f"low resolution ({w}x{h}); results may be less reliable")
    if sharpness < 100:
        warnings.append(f"image is blurry (sharpness {sharpness:.0f}); results may be less reliable")

    scale = WORK_SIDE / min(h, w)
    if abs(scale - 1) > 0.05:
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)

    return img, warnings
