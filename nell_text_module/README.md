# Text module: handwriting OCR, text-to-shape linking, normalisation

Owner: Nell. Part of the project *Automatic Recognition of Handwritten Graphic Models* (Aishwarya · Nell · Miriam).

The module takes **an image + Aishwarya's shape records** and returns **text records linked to shape IDs**, which Miriam's module turns into the final graph.

```
image.png + shapes.json  ──►  find text regions  ──►  OCR  ──►  link to shape  ──►  normalise  ──►  texts.json
                              (inside boxes +           (tesseract /   (box, arrow     (dictionary +
                               free labels)              TrOCR /        or unlinked)    fuzzy match)
                                                         EasyOCR)
```

## Interface (schema v0.1)

Input from Aishwarya (`shapes.json`):
```json
{"image_id": "shop_01", "shapes": [
  {"shape_id": "s1", "shape_type": "class_box", "bbox": [60,120,300,260], "center": [180,190], "confidence": 0.95},
  {"shape_id": "a1", "shape_type": "arrow", "bbox": [300,180,430,200], "center": [365,190], "confidence": 0.85,
   "start_point": [300,190], "end_point": [430,190]}
]}
```
Output for Miriam (`texts.json`), one record per text line:
```json
{"text_id": "t_s1_0", "shape_id": "s1", "raw_text": "Cust.", "normalised_text": "Customer",
 "confidence": 0.95, "normalisation_note": "abbreviation", "bbox": [143,136,217,169],
 "line_index": 0, "link_method": "inside_shape", "uncertain": false, "ocr_engine": "tesseract"}
```
Rules: `bbox = [x_min, y_min, x_max, y_max]` in original-image pixels, origin top-left. `raw_text` is never overwritten. Nothing readable → `"<unknown>"`. Text far from every shape → `shape_id: null`, `link_method: "unlinked"` (no guessing). `uncertain: true` when confidence < 0.60, unlinked, or unknown. `line_index` 0 is the first line of a box (the class name in UML), 1+ are attributes.

Two requests for Aishwarya's shape records: arrows need `start_point` and `end_point` (head = end), and free text may be sent as `shape_type: "text_region"` if her detector finds it (then the module uses those boxes instead of its own search).

## Install and run

```bash
pip install -r requirements.txt          # plus the tesseract program for the baseline engine
python examples/make_sample.py            # synthetic test diagram (plumbing test only)
python -m text_module.pipeline --image examples/shop_01.png --shapes examples/shop_01_shapes.json \
       --out out/shop_01_texts.json --engine tesseract --debug out/shop_01_debug.png
python -m text_module.evaluate out/shop_01_texts.json examples/shop_01_ground_truth.json
python -m pytest -q
```
Switch engine with `--engine trocr` (handwriting model, ~1.3 GB download on first run) or `--engine easyocr`.

## Files

| File | What it does |
| --- | --- |
| `text_module/schema.py` | Shared records (ShapeRecord, TextRecord), coordinate convention |
| `text_module/regions.py` | Crops text inside boxes (removes borders, splits lines), finds free labels outside boxes, masks arrow strokes |
| `text_module/ocr_backends.py` | Tesseract, TrOCR and EasyOCR behind one `read(image)` interface |
| `text_module/associate.py` | Links each text to a box, an arrow, or nothing |
| `text_module/normalise.py` | Dictionary + fuzzy matching (rapidfuzz), keeps a note of how each label was mapped |
| `text_module/evaluate.py` | CER, WER, link accuracy, normalisation accuracy against ground truth |
| `data/shop_dictionary.json` | Online-shop vocabulary (English + German), to extend |

## Status and known limitations

- Tested end to end with Tesseract on a **synthetic, printed-style** sample: CER 0.0, 5/5 shapes linked. This says nothing about real handwriting; the real test needs the team's photos.
- TrOCR and EasyOCR wrappers are written but **not yet run** (model download was not possible in the environment where the code was written). First thing to check locally.
- An arrow label touching its arrow can merge with the stroke; a label exactly between two arrows goes to the nearest one.
- Line splitting assumes roughly horizontal text; skew must be corrected upstream (Aishwarya's preprocessing).
