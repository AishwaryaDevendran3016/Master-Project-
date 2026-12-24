"""Generate valid and deliberately invalid diagrams to test the validator (stage 8).

Every image gets a JSON file with:
    diagram_type     flowchart | er_diagram
    defect           "none" for a valid diagram, otherwise the name of the injected defect
    expected_issue   issue code(s) the validator should report for that defect (None if valid);
                     a list means any one of these codes counts as detected

Defects
    flowchart:  missing_branch   the decision's "No" arrow is removed      -> decision_branches
                missing_end      the End terminator and its arrow removed  -> dead_end
                                 (or decision_branches if the decision was the last step)
                missing_start    the Start terminator and its arrow removed -> unreachable
                                 (or decision_no_input if the decision was the first step)
                broken_link      one arrow in the main chain removed       -> disconnected
                dangling_arrow   an extra arrow that points into empty space -> dangling_edge
    er_diagram: loose_attribute  one attribute line removed                -> isolated_node
                half_relationship one relationship line removed            -> relationship_entities
                direct_link      relationship removed, entities linked directly -> direct_entity_link

Usage:  python make_validation_set.py [copies_per_case] [split]
Writes  dataset/<split>/   split "validation" (default) is for tuning the rules,
                           split "validation_test" uses other random seeds and is for the final report
The drawing code is reused from make_dataset.py, so images look like the main dataset.
"""
import json
import os
import sys

import cv2
import numpy as np

from make_dataset import (Canvas, DECISION_LABELS, ER_ATTRS, ER_ENTITIES, ER_RELATIONS,
                          FLOW_LABELS, FONT, degrade, save_sample)

FLOW_DEFECTS = {
    "none": None,
    "missing_branch": "decision_branches",
    "missing_end": ["dead_end", "decision_branches"],          # flow now stops at a box or at the decision
    "missing_start": ["unreachable", "decision_no_input"],     # flow now begins at a box or at the decision
    "broken_link": "disconnected",
    "dangling_arrow": "dangling_edge",
}
ER_DEFECTS = {
    "none": None,
    "loose_attribute": "isolated_node",
    "half_relationship": "relationship_entities",
    "direct_link": "direct_entity_link",
}


def arrow(c, p1, p2, head_px=16):
    """Arrow with a fixed head size (Canvas.arrow scales the head with the line length)."""
    length = max(float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])), 1.0)
    cv2.arrowedLine(c.img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 0, 0),
                    c.thick, tipLength=min(0.3, head_px / length))


def flowchart(rng, defect):
    """A valid flowchart: Start -> steps (one is a decision) -> End, and the decision's
    'No' branch goes to a second terminator, Cancel. Then one defect is applied."""
    W, H = 1300, 1700
    c = Canvas(W, H, rng)
    n_mid = int(rng.integers(3, 5))
    names = ["Start"] + [str(s) for s in rng.choice(FLOW_LABELS, n_mid, replace=False)] + ["End"]
    kinds = ["ellipse"] + ["rectangle"] * n_mid + ["ellipse"]
    d = int(rng.integers(1, n_mid + 1))
    kinds[d], names[d] = "diamond", str(rng.choice(DECISION_LABELS))

    sizes = []
    for k in kinds:
        if k == "diamond":
            sizes.append((rng.uniform(300, 360), rng.uniform(140, 170)))
        elif k == "ellipse":
            sizes.append((rng.uniform(220, 280), rng.uniform(80, 100)))
        else:
            sizes.append((rng.uniform(260, 320), rng.uniform(80, 110)))
    gap = 90
    total = sum(h for _, h in sizes) + gap * (len(sizes) - 1)
    y = (H - total) / 2
    cx = W / 2 - 120 + rng.uniform(-30, 30)

    skip_first = defect == "missing_start"
    skip_last = defect == "missing_end"
    # broken_link removes a chain arrow that does not touch the decision or a terminator
    chain_ok = [i for i in range(1, len(names) - 2) if i != d and i + 1 != d]
    broken = int(rng.choice(chain_ok)) if defect == "broken_link" and chain_ok else None
    if defect == "broken_link" and broken is None:
        broken = 1 if d != 1 else len(names) - 3

    placed = []
    for i, ((w, h), k, nm) in enumerate(zip(sizes, kinds, names)):
        if (i == 0 and skip_first) or (i == len(names) - 1 and skip_last):
            placed.append((cx - w / 2, y, w, h))        # keep the layout, but do not draw it
        else:
            placed.append(c.box(cx - w / 2, y, w, h, nm, k))
        y += h + gap

    for i in range(len(placed) - 1):
        if (i == 0 and skip_first) or (i + 1 == len(placed) - 1 and skip_last) or i == broken:
            continue
        _, y0, _, h = placed[i]
        _, ny, _, _ = placed[i + 1]
        arrow(c, (cx, y0 + h), (cx, ny))
        c.gt_edges.append([names[i], names[i + 1]])
    _, y0, _, h = placed[d]
    cv2.putText(c.img, "Yes", (int(cx + 12), int(y0 + h + 40)), FONT, 0.7, (0, 0, 0), 2)

    # Side branch: decision --No--> Cancel (a second end terminator; flowcharts may have several ends).
    # Joining it back to End would enclose an empty area that the shape detector reads as a shape.
    x, y0, w, h = placed[d]
    sx, sy = cx + w / 2 + 140, y0 + h / 2 - 45
    c.box(sx, sy, 230, 90, "Cancel", "ellipse")
    if defect != "missing_branch":
        arrow(c, (x + w, y0 + h / 2), (sx, sy + 45))
        c.gt_edges.append([names[d], "Cancel"])
        cv2.putText(c.img, "No", (int(x + w + 10), int(y0 + h / 2 - 15)), FONT, 0.7, (0, 0, 0), 2)

    if defect == "dangling_arrow":
        # An arrow from a process box into empty space on the left
        i = next(i for i in range(1, len(names) - 1) if i != d)
        bx, by, bw, bh = placed[i]
        arrow(c, (bx, by + bh / 2), (bx - 180, by + bh / 2 + 40))

    return c.img, {"diagram_type": "flowchart", "shapes": c.gt_shapes, "edges": c.gt_edges}


def er(rng, defect):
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
    if defect == "direct_link":
        c.line((x1 + ew, y1 + eh / 2), (x2, y2 + eh / 2))
        c.gt_edges.append([e1, e2])
    else:
        c.box(rx, ry, rw, rh, rel, "diamond")
        c.line((x1 + ew, y1 + eh / 2), (rx, ry + rh / 2))
        c.gt_edges.append([e1, rel])
        if defect != "half_relationship":
            c.line((rx + rw, ry + rh / 2), (x2, y2 + eh / 2))
            c.gt_edges.append([rel, e2])

    aw, ah = 220, 90
    attrs = [
        (x1 + 20 + j(), 150 + j(), "above", x1, y1, a1, e1),
        (x1 + 20 + j(), 740 + j(), "below", x1, y1, a2, e1),
        (x2 + 60 + j(), 150 + j(), "above", x2, y2, a3, e2),
    ]
    loose = int(rng.integers(0, 3)) if defect == "loose_attribute" else -1
    for k, (ax, ay, side, ex, ey, name, owner) in enumerate(attrs):
        c.box(ax, ay, aw, ah, name, "ellipse")
        if k == loose:
            continue
        ecx = ex + ew / 2
        if side == "above":
            c.line((ax + aw / 2, ay + ah), (ecx, ey))
        else:
            c.line((ax + aw / 2, ay), (ecx, ey + eh))
        c.gt_edges.append([name, owner])
    return c.img, {"diagram_type": "er_diagram", "shapes": c.gt_shapes, "edges": c.gt_edges}


def main():
    copies = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    split = sys.argv[2] if len(sys.argv) > 2 else "validation"
    out_dir = os.path.join("dataset", split)
    os.makedirs(out_dir, exist_ok=True)
    seed = 70000 if split == "validation_test" else 50000
    n = 0
    for kind, defects, make in [("flowchart", FLOW_DEFECTS, flowchart), ("er", ER_DEFECTS, er)]:
        for defect, code in defects.items():
            for k in range(copies):
                rng = np.random.default_rng(seed)
                seed += 1
                img, gt = make(rng, defect)
                gt["defect"], gt["expected_issue"] = defect, code
                img = degrade(img, rng)
                save_sample(out_dir, f"{split}_{kind}_{defect}_{k:02d}", img, gt, rng)
                n += 1
    print(f"Wrote {n} samples to {out_dir}")


if __name__ == "__main__":
    main()
