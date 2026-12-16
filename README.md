# Automatic Recognition of Handwritten Graphic Models
 
Master project, Topic 4 · Prof. Dr. Markus Siepermann · THM · Winter semester 2026/27
**Team:** Aishwarya · Nell · Miriam
 
The pipeline turns a photo, scan or screenshot of a hand-drawn diagram (flowchart or ER diagram, online-shop use case) into a structured model: shapes, labels, connections, diagram type, and a list of issues it is unsure about. Only free, open-source tools are used (OpenCV, Tesseract, NetworkX, Streamlit).
 
## Pipeline and owners
 
```
image → s1 input → s2 preprocess → s3 shapes → s4 OCR → s5 normalise → s6 graph → s7 diagram type → s8 validate → JSON + overlay
```
 
| Stage | File | What it does | Owner (role) |
| --- | --- | --- | --- |
| 1 | `s1_input.py` | Loads the image, warns about low resolution or blur, rescales to a 1400 px short side | Aishwarya |
| 2 | `s2_preprocess.py` | Removes shadows, binarises (several settings, keeps the best), corrects skew | Aishwarya |
| 3 | `s3_shapes.py` | Finds shapes (rectangle, diamond, ellipse, rounded rectangle), connector lines and arrowheads | Aishwarya |
| 4 | `s4_ocr.py` | Reads text inside shapes and next to connectors (Tesseract, English, German, French, Spanish); keeps the position of each text | Nell |
| 5 | `s5_normalise.py` | Maps abbreviations, synonyms, OCR errors and lost accents to canonical terms (`data/vocabulary.json`, EN/DE/FR/ES) | Nell |
| 6 | `s6_graph.py` | Builds the directed graph, links connectors to nodes, attaches edge labels | Miriam |
| 7 | `s7_diagram_type.py` | Identifies the notation: flowchart, UML activity or ER diagram | Miriam |
| 8 | `s8_validate.py` | Reports issues: no start node, decision with < 2 branches, missing or uncertain labels, duplicates, dangling connectors | Miriam |
| – | `app.py`, `shape_legend.py`, `beta_run.py` | Streamlit demo, shape meaning per notation, input checks | Demo integration (Miriam); initial version by Aishwarya |
| – | `evaluate.py`, `make_dataset.py`, `run_dataset.py` | Ground-truth evaluation and generated test data | Shared |
 
The first version of every stage was set up by Aishwarya on 20 Nov so the pipeline runs end to end; each owner then develops their stages.
 
## Install
 
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Tesseract must be installed separately, with English and German (Windows: "Tesseract at UB Mannheim" installer, tick German; macOS: `brew install tesseract tesseract-lang`).
 
## Run
 
```bash
python pipeline.py path/to/image.jpg        # one image -> out/<name>.json + out/<name>_overlay.png
streamlit run app.py                        # demo app in the browser
python make_dataset.py 30 30                # generated tuning + test sets with ground truth
python run_dataset.py dataset/tuning        # scores on the tuning set
```
Tune only on `dataset/tuning`. Run `dataset/test` once, at the end, for the reported results.
 
## Shared conventions
 
- `bbox = [x, y, w, h]` in pixels of the **rescaled working image** (short side 1400 px), origin top-left. `run_dataset.py` converts back to original-image pixels for evaluation.
- IDs: shapes `S001…`, free texts `T001…`, edges `E001…`, stable within one image.
- Text records keep `raw_text` exactly as read; `normalised_text` and `normalisation_note` explain any change. Unreadable or uncertain values are reported, never invented.
- Schema version: `schemas.SCHEMA_VERSION` (currently 0.1.0). Any field change is agreed by the team first.
- - Text records also carry a `bbox` (`[x, y, w, h]`, same convention as shapes): the position of the text itself.
- OCR languages: English, German, French, Spanish (`config.py`, `ocr_lang`). The vocabulary in `data/vocabulary.json` covers the same four languages and can be extended without touching the code.
 
## Current results (`dataset/tuning`, 30 generated images, 16 Dec 2026)
 
| Metric | `main` | `nell/ocr` |
| --- | --- | --- |
| Shape detection F1 | 0.989 | 0.989 |
| Shape type accuracy | 1.0 | 1.0 |
| OCR CER (node labels) | 1.028 | 0.0 |
| Normalisation accuracy (71 test cases, EN/DE/FR/ES) | 0.366 | 1.0 |
| Edge F1 | 0.841 | 0.841 |
| Diagram type correct | 0.30 | 0.433 |
 
The generated images use printed text; tests on real hand-drawn photos are still to come.
 
## Branches and workflow
 
- `main`: the shared, working version. No direct pushes; changes arrive through pull requests reviewed by another team member.
- One branch per member and topic, e.g. `nell/ocr`. Module documentation lives in `docs/` (e.g. `docs/TEXT_MODULE.md`) so it never conflicts with this README.
 
## Deliverables
 
- Paper: .doc, Times New Roman 12 pt, Prof. Siepermann's template
- Presentation: 30 minutes, 10 minutes per member
- Code: this repository
- Deadline: mid-January 2027 (exact date to confirm)
 
