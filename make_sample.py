import json
import os

import cv2
import numpy as np

os.makedirs("groundtruth", exist_ok=True)
os.makedirs("samples", exist_ok=True)

img = np.full((700, 700, 3), 255, np.uint8)


def rect(x, y, w, h, text):
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 4)
    cv2.putText(img, text, (x + 25, y + h // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)


rect(230, 40, 240, 90, "Customer")
rect(230, 190, 240, 90, "Product")
rect(230, 540, 240, 90, "Order")

diamond = np.array([[350, 330], [480, 395], [350, 460], [220, 395]], np.int32)
cv2.polylines(img, [diamond], True, (0, 0, 0), 4)
cv2.putText(img, "Cart?", (310, 405), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

cv2.arrowedLine(img, (350, 130), (350, 190), (0, 0, 0), 3, tipLength=0.25)
cv2.arrowedLine(img, (350, 280), (350, 330), (0, 0, 0), 3, tipLength=0.25)
cv2.arrowedLine(img, (350, 460), (350, 540), (0, 0, 0), 3, tipLength=0.25)
cv2.putText(img, "yes", (362, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

cv2.imwrite("samples/flowchart_01.png", img)

gt = {
    "image": "flowchart_01.png",
    "diagram_type": "flowchart",
    "shapes": [
        {"bbox": [230, 40, 240, 90], "shape_type": "rectangle", "label": "Customer"},
        {"bbox": [230, 190, 240, 90], "shape_type": "rectangle", "label": "Product"},
        {"bbox": [220, 330, 260, 130], "shape_type": "diamond", "label": "Cart"},
        {"bbox": [230, 540, 240, 90], "shape_type": "rectangle", "label": "Order"},
    ],
    "edges": [["Customer", "Product"], ["Product", "Cart"], ["Cart", "Order"]],
}
with open("groundtruth/flowchart_01.json", "w", encoding="utf-8") as f:
    json.dump(gt, f, indent=2, ensure_ascii=False)
print("Wrote samples/flowchart_01.png and groundtruth/flowchart_01.json")
