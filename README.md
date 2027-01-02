# Automatic Recognition of Handwritten Graphic Models

Master project, Topic 4 · Prof. Dr. Markus Siepermann · THM · Winter semester 2026/27
**Team:** Aishwarya · Nell · Miriam

The pipeline turns a photo, scan or screenshot of a hand-drawn diagram (flowchart or ER diagram, online-shop use case) into a structured model: shapes, labels, connections, diagram type, and a list of issues it is unsure about. Only free, open-source tools are used (OpenCV, Tesseract, TrOCR, NetworkX, Streamlit).

## Pipeline and owners

```
image → s1 input → s2 preprocess → s3 shapes → s4 OCR → s5 normalise → s6 graph → s7 diagram type → s8 validate → s9 export
```

| Stage | File | What it does | Owner |
| --- | --- | --- | --- |
| 1 | `s1_input.py` | Loads the image, warns about low resolution or blur, rescales to a 1400 px short side | Aishwarya |
| 2 | `s2_preprocess.py` | Removes shadows, binarises (several settings, keeps the best), corrects skew and rotation | Aishwarya |
| 3 | `s3_shapes.py` | Finds shapes (rectangle, diamond, ellipse, rounded rectangle), tolerant to gaps in hand-drawn outlines; connector lines and arrowheads | Aishwarya |
| 4 | `s4_ocr.py` | Reads text inside shapes and next to connectors; Tesseract (default) or TrOCR for handwriting; keeps the position of each text | Nell |
| 5 | `s5_normalise.py` | Maps abbreviations, synonyms, OCR errors and lost accents to canonical terms (`data/vocabulary.json`, EN/DE/FR/ES) | Nell |
| 6 | `s6_graph.py` | Joins line pieces into connectors, links them to shapes, finds arrow direction, attaches edge labels | Miriam |
| 7 | `s7_diagram_type.py` | Identifies the notation (flowchart, UML activity, ER) from structure, connectors and keywords | Miriam |
| 8 | `s8_validate.py` | Checks the diagram against the rules of its notation; reports issues, never changes the diagram | Miriam |
| 9 | `s9_export.py` | Final graph in the team format; GraphML and Graphviz DOT export | Miriam |
| demo | `app.py`, `shape_legend.py` | Streamlit app: recognised graph, rule check, downloads | Miriam (first version: Aishwarya) |

**Module documentation:** [stages 4–5, Nell](docs/text_module/NELL_README.md) · [stages 6–9, Miriam](docs/graph_type_validation.md)

The first version of every stage was set up by Aishwarya on 20 Nov 2026 so that the pipeline ran end to end; each owner then developed their stages.

## Install

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Tesseract is installed separately, with English, German, French and Spanish (Windows: "Tesseract at UB Mannheim" installer, tick the languages; macOS: `brew install tesseract tesseract-lang`).

Optional, for handwriting OCR (TrOCR, ~1.3 GB model downloaded on first use):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
```
Switch engine with `ocr_engine` in `config.py`, or for one session with the environment variable `OCR_ENGINE=trocr`.

## Run

```bash
python pipeline.py path/to/image.jpg out/          # one image -> JSON, final graph, GraphML, DOT, overlay
streamlit run app.py                               # demo app in the browser
python make_dataset.py 30 30                       # generated tuning + test sets with ground truth
python run_dataset.py dataset/tuning               # shape, OCR, edge and type metrics
python evaluate_ocr_real.py --engine trocr         # OCR on the real hand-drawn images
python evaluate_real_oracle.py                     # stages 6-8 on the real images with annotated shapes
python make_validation_set.py 6                    # validator tuning set
python evaluate_validation.py dataset/validation_test
python tests/test_normalise.py                     # normalisation regression tests
```
Tune only on tuning sets. Test sets are run once, for the reported results.

## Data

| Folder | Content | By |
| --- | --- | --- |
| `dataset/` (generated, not in Git) | 30 tuning + 30 test synthetic diagrams with ground truth (`make_dataset.py`) | Aishwarya |
| `data/real_photos/`, `groundtruth/real/` | 11 hand-drawn diagrams on paper, phone photos, annotated boxes and labels | Miriam |
| `data/digital_sketches/`, `groundtruth/digital/` | 8 diagrams drawn by hand in a paint program, annotated | Miriam |
| `data/vocabulary.json` | Online-shop vocabulary for normalisation, EN/DE/FR/ES | Nell |

## Shared conventions

- `bbox = [x, y, w, h]` in pixels of the **rescaled working image** (short side 1400 px), origin top-left, for shapes and for texts. `run_dataset.py` converts back to original-image pixels for evaluation.
- IDs: shapes `S001…`, free texts `T001…`, edges `E001…`, stable within one image.
- Text records keep `raw_text` exactly as read; `normalised_text` and `normalisation_note` explain any change. Unreadable or uncertain values are reported, never invented.
- Schema version: `schemas.SCHEMA_VERSION` (currently 0.2.0). Any field change is agreed by the team first.

## Results (2 Jan 2027)

**Generated diagrams, full pipeline, test set (30 images, run once):**

| Shape F1 | Shape type | OCR CER | Edge F1 | Diagram type correct |
| --- | --- | --- | --- | --- |
| 1.0 | 1.0 | 0.0 (was 1.043 before stages 4–5 were reworked) | 0.995 | 1.0 |

The generated diagrams use printed text and straight lines; the real images below are the harder case.

**Real hand-drawn images, full pipeline** (from `docs/graph_type_validation.md`, 27 Dec 2026):

| | Paper photos, test (7) | Digital sketches (8) |
| --- | --- | --- |
| Shape F1 | 0.94 | 0.99 |
| Diagram type correct | 4/7 | 7/8 |
| Edge F1 | 0.81 | 0.95 |
| Deliberate errors found | 2/3 | 4/4 |

**Real handwriting, OCR only** (101 labels, annotated shapes; `docs/text_module/results/error_analysis.md`):

| | Tesseract | TrOCR |
| --- | --- | --- |
| Labels read exactly | 4 | 19 |
| Right canonical term after normalisation | 8 | 27 |
| Median CER | 0.857 | 0.667 |

Main limits: handwriting OCR (about one label in four correct with TrOCR), short arrows and small arrowheads on paper. Diagram type and structure are therefore decided without relying on text.

## Branches and workflow

- `main`: the shared, working version. Changes arrive through pull requests reviewed by another team member.
- One branch per member and topic (`nell/ocr`, `miriam/graph-validation`). Module documentation lives in `docs/` so it never conflicts with this README.

## Deliverables

- Paper: .doc, Times New Roman 12 pt, Prof. Siepermann's template
- Presentation: 30 minutes, 10 minutes per member
- Code: this repository
- Deadline: mid-January 2027 (exact date to confirm)
