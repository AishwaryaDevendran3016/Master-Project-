"""Generate synthetic flowchart and ER diagrams with exact ground truth.

Writes two splits:
  dataset/tuning/  use this to adjust thresholds
  dataset/test/    use this once, at the end, to report results
Each image has a matching .json file with its ground truth.
"""
import json
import os
import sys

import cv2
import numpy as np

FLOW_LABELS = ["Customer", "Product", "Cart", "Order", "Payment", "Delivery"]
DECISION_LABELS = ["Paid", "Valid", "Stock", "Login"]
ER_ENTITIES = ["Customer", "Order", "Product", "Payment"]
ER_RELATIONS = ["places", "contains", "pays"]
ER_ATTRS = ["name", "price", "date", "email", "total", "qty"]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def pt(p):
    return (int(round(p[0])), int(round(p[1])))


class Canvas:
    def __init__(self, W, H, rng):
        self.W, self.H, self.rng = W, H, rng
        self.img = np.full((H, W, 3), 255, np.uint8)
        self.thick = int(rng.integers(2, 5))
        self.gt_shapes, self.gt_edges = [], []

    def text(self, s, cx, cy, maxw, maxh):
        scale = 1.0
        while scale > 0.35:
            (tw, th), _ = cv2.getTextSize(s, FONT, scale, 2)
            if tw <= maxw and th <= maxh:
                break
            scale -= 0.05
        (tw, th), _ = cv2.getTextSize(s, FONT, scale, 2)
        cv2.putText(self.img, s, (int(cx - tw / 2), int(cy + th / 2)), FONT, scale, (0, 0, 0), 2, cv2.LINE_AA)

    def _jitter(self, pts, amt=2.5):
        p = np.array(pts, float)
        return (p + self.rng.normal(0, amt, p.shape)).astype(np.int32)

    def box(self, x, y, w, h, label, kind):
        if kind == "rectangle":
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
            cv2.polylines(self.img, [self._jitter(pts)], True, (0, 0, 0), self.thick)
            self.text(label, x + w / 2, y + h / 2, w * 0.8, h * 0.6)
        elif kind == "diamond":
            pts = [[x + w / 2, y], [x + w, y + h / 2], [x + w / 2, y + h], [x, y + h / 2]]
            cv2.polylines(self.img, [self._jitter(pts)], True, (0, 0, 0), self.thick)
            self.text(label, x + w / 2, y + h / 2, w * 0.5, h * 0.4)
        else:  # ellipse
            cv2.ellipse(self.img, pt((x + w / 2, y + h / 2)), (int(w / 2), int(h / 2)),
                        0, 0, 360, (0, 0, 0), self.thick)
            self.text(label, x + w / 2, y + h / 2, w * 0.6, h * 0.5)
        self.gt_shapes.append({"bbox": [int(x), int(y), int(w), int(h)], "shape_type": kind, "label": label})
        return x, y, w, h

    def arrow(self, p1, p2):
        cv2.arrowedLine(self.img, pt(p1), pt(p2), (0, 0, 0), self.thick, tipLength=0.15)

    def line(self, p1, p2):
        cv2.line(self.img, pt(p1), pt(p2), (0, 0, 0), self.thick)


def make_flowchart(rng):
    W, H = 1300, 1700
    c = Canvas(W, H, rng)
    n_mid = int(rng.integers(3, 6))
    names = ["Start"] + [str(s) for s in rng.choice(FLOW_LABELS, n_mid, replace=False)] + ["End"]
    kinds = ["ellipse"] + ["rectangle"] * n_mid + ["ellipse"]
    d = int(rng.integers(1, n_mid + 1))           # the decision is one of the middle steps
    kinds[d] = "diamond"
    names[d] = str(rng.choice(DECISION_LABELS))

    sizes = []
    for k in kinds:
        if k == "diamond":
            sizes.append((rng.uniform(300, 360), rng.uniform(140, 170)))
        elif k == "ellipse":
            sizes.append((rng.uniform(220, 280), rng.uniform(80, 100)))
        else:
            sizes.append((rng.uniform(260, 320), rng.uniform(80, 110)))
    gap = 70
    total = sum(h for _, h in sizes) + gap * (len(sizes) - 1)
    y = (H - total) / 2
    cx = W / 2 + rng.uniform(-40, 40)
    placed = []
    for (w, h), k, nm in zip(sizes, kinds, names):
        placed.append(c.box(cx - w / 2, y, w, h, nm, k))
        y += h + gap

    for i in range(len(placed) - 1):
        _, y0, _, h = placed[i]
        _, ny, _, _ = placed[i + 1]
        c.arrow((cx, y0 + h), (cx, ny))
        c.gt_edges.append([names[i], names[i + 1]])
    _, y0, _, h = placed[d]
    cv2.putText(c.img, "Yes", (int(cx + 12), int(y0 + h + 40)), FONT, 0.7, (0, 0, 0), 2)

    # The decision also has a "No" branch to a side box, so it has two outgoing arrows
    x, y0, w, h = placed[d]
    sx = cx + w / 2 + 130
    sy = y0 + h / 2 - 40
    c.box(sx, sy, 200, 80, "Notify", "rectangle")
    c.arrow((x + w, y0 + h / 2), (sx, sy + 40))
    c.gt_edges.append([names[d], "Notify"])
    cv2.putText(c.img, "No", (int(x + w + 10), int(y0 + h / 2 - 15)), FONT, 0.7, (0, 0, 0), 2)

    return c.img, {"diagram_type": "flowchart", "shapes": c.gt_shapes, "edges": c.gt_edges}


def make_er(rng):
    W, H = 1400, 1000
    c = Canvas(W, H, rng)

    def j():
        return float(rng.integers(-30, 31))

    e1, e2 = [str(s) for s in rng.choice(ER_ENTITIES, 2, replace=False)]
    rel = str(rng.choice(ER_RELATIONS))
    a1, a2, a3 = [str(s) for s in rng.choice(ER_ATTRS, 3, replace=False)]
    ew, eh = 280, 110
    x1, y1 = 90 + j(), 430 + j()
    x2, y2 = 1030 + j(), 430 + j()
    rx, ry, rw, rh = 570 + j(), 410 + j(), 260, 150

    c.box(x1, y1, ew, eh, e1, "rectangle")
    c.box(x2, y2, ew, eh, e2, "rectangle")
    c.box(rx, ry, rw, rh, rel, "diamond")
    c.line((x1 + ew, y1 + eh / 2), (rx, ry + rh / 2))
    c.line((rx + rw, ry + rh / 2), (x2, y2 + eh / 2))
    c.gt_edges += [[e1, rel], [rel, e2]]

    aw, ah = 220, 90
    attrs = [
        (x1 + 20 + j(), 150 + j(), "above", x1, y1, a1, e1),
        (x1 + 20 + j(), 740 + j(), "below", x1, y1, a2, e1),
        (x2 + 60 + j(), 150 + j(), "above", x2, y2, a3, e2),
    ]
    for ax, ay, side, ex, ey, name, owner in attrs:
        c.box(ax, ay, aw, ah, name, "ellipse")
        ecx = ex + ew / 2
        if side == "above":
            c.line((ax + aw / 2, ay + ah), (ecx, ey))
        else:
            c.line((ax + aw / 2, ay), (ecx, ey + eh))
        c.gt_edges.append([name, owner])

    return c.img, {"diagram_type": "er_diagram", "shapes": c.gt_shapes, "edges": c.gt_edges}


def degrade(img, rng):
    f = img.astype(np.float32)
    a = rng.uniform(0.7, 1.0)                     # uneven lighting
    ramp = np.linspace(a, 1.0, f.shape[1], dtype=np.float32)
    if rng.random() < 0.5:
        ramp = ramp[::-1].copy()
    f *= ramp[None, :, None]
    f += rng.normal(0, rng.uniform(0, 6), f.shape).astype(np.float32)   # sensor noise
    img = np.clip(f, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.3)                   # focus blur
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    return img


def save_sample(out_dir, name, img, gt, rng):
    H0, W0 = img.shape[:2]
    target = int(rng.choice([700, 900, 1100, 1400]))   # different phone and scanner resolutions
    s = target / min(H0, W0)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    as_jpg = rng.random() < 0.33
    path = os.path.join(out_dir, name + (".jpg" if as_jpg else ".png"))
    params = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 91))] if as_jpg else []
    cv2.imwrite(path, img, params)

    H1, W1 = cv2.imread(path).shape[:2]
    fx, fy = W1 / W0, H1 / H0
    for sh in gt["shapes"]:                       # ground truth follows the saved image size
        x, y, w, h = sh["bbox"]
        sh["bbox"] = [x * fx, y * fy, w * fx, h * fy]
    gt["image"] = os.path.basename(path)
    gt["image_size"] = [W1, H1]
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2, ensure_ascii=False)


def main():
    n_tune = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    for split, n, seed0 in [("tuning", n_tune, 1000), ("test", n_test, 90000)]:
        out_dir = os.path.join("dataset", split)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(n):
            rng = np.random.default_rng(seed0 + i)
            kind = "flowchart" if i % 2 == 0 else "er"
            img, gt = make_flowchart(rng) if kind == "flowchart" else make_er(rng)
            img = degrade(img, rng)
            save_sample(out_dir, f"{split}_{kind}_{i:03d}", img, gt, rng)
        print(f"Wrote {n} samples to {out_dir}")


if __name__ == "__main__":
    main()
