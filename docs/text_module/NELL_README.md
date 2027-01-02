# Text module: OCR and normalisation (stages 4 and 5)

**Owner:** Nell · **Branch:** `nell/ocr` · **Last update:** 2 Jan 2027

This module reads the text in a diagram (inside every shape, and the labels next to arrows such as "Yes" / "No") and maps abbreviations, synonyms and small OCR errors to one canonical term. Stage 3 (shapes) feeds it; stage 6 (graph) and stage 8 (validation) use its output.

```
image → s1 input → s2 preprocess → s3 shapes → [ s4 OCR → s5 normalise ] → s6 graph → s7 type → s8 validate → s9 export
```

## Results

### Generated diagrams (printed text), full pipeline

`python run_dataset.py dataset/<split>`, 30 images per split. "Before" = `main` without this module's changes.

| Metric | Tuning: before | Tuning: after | **Test (run once): before** | **Test: after** |
| --- | --- | --- | --- | --- |
| OCR CER, node labels | 1.048 | 0.0 | **1.043** | **0.0** |
| Shape F1 / edge F1 / diagram type | 1.0 / 0.982 / 1.0 | unchanged | 1.0 / 0.995 / 1.0 | unchanged |

On the tuning set (initial version of the other stages, 14 Dec) the same changes also raised "Yes"/"No" edge labels from a few among ~84 junk reads to 28/30 with no junk, and flowchart type recognition from 0.60 to 0.867.

### Real handwriting: 19 hand-drawn images, 101 labels

`python evaluate_ocr_real.py --engine tesseract|trocr`. Annotated ("oracle") shapes replace stage 3, so only the OCR is measured. Images and ground truth by Miriam (`data/real_photos`, `data/digital_sketches`, `groundtruth/real`, `groundtruth/digital`).

| 101 handwritten labels | Initial OCR | Tesseract (this module) | **TrOCR (this module)** |
| --- | --- | --- | --- |
| Exact labels | 0 | 4 | **19** |
| Right canonical term after stage 5 | – | 8 | **27** |
| Median CER | – | 0.857 | **0.667** |
| Mean CER | 1.234 ¹ | 0.835 | 0.813 |
| Time per label (CPU) | – | 2.1 s | 3.0 s |

¹ paper photos only (59 labels).

Handwriting remains the weakest part of the pipeline: even with TrOCR about one label in four ends on the right term. TrOCR's confidence is a reliable warning: no label below 0.5 was read correctly, and stage 8 already reports those as `uncertain_label`. Full analysis: [`results/error_analysis.md`](results/error_analysis.md); every label: `results/ocr_real_*.csv`.

### Normalisation

71 regression cases (English, German, French, Spanish, abbreviations, OCR errors, lost accents, multi-line labels, words that must not change): **71/71**, initial version 26/71. The cases were written from the vocabulary: they check the code, not real handwriting (see the "right term" row above for that).

## Choosing the OCR engine

Default: **Tesseract** (light, nothing extra to install). For handwriting, use **TrOCR**:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
```
Then either set `ocr_engine: str = "trocr"` in `config.py`, or leave the file unchanged and set the environment variable for one session (PowerShell: `$env:OCR_ENGINE="trocr"`; macOS/Linux: `export OCR_ENGINE=trocr`). The model (`microsoft/trocr-base-handwritten`, ~1.3 GB) is downloaded on first use. The warnings "unauthenticated requests" and "MISSING encoder.pooler" are normal.

## What changed

### `s4_ocr.py`: reading the text (stage 4)

Problem in the initial version: the crop around each shape was passed to Tesseract as it was, so the shape outline was read as letters (an ellipse with "name" gave `nn N name N =`), and arrow pieces outside shapes were read as `I` or `|`.

| Function | What it does |
| --- | --- |
| `_shape_mask` | Builds a stencil of the shape (ellipse, diamond or rectangle), shrunk a little, so only the inside is read. |
| `_clean_text_image` | Erases ink blobs that are outline pieces (long arcs or lines, or crumbs on the edge) and keeps letters, even those grazing the edge. Crops tightly around the text. |
| `_split_lines` | Splits the text into lines (class name, then attributes). A very thin "line" (an accent or umlaut dot) is glued to the line below instead of being dropped. |
| `_read`, `_read_line` | Reads each line separately: text scaled to ~40 px letters, then Tesseract (single-line mode `--psm 7`, single-word mode `--psm 8` as a second try) or TrOCR. |
| `_tesseract` | Calls Tesseract and drops "words" with no letter or digit (`\|`, `~`, `—`). |
| `_trocr` | Reads one line with TrOCR (model loaded once); confidence = geometric mean of the token probabilities. |
| `find_free_text` | Finds text outside shapes: removes long straight connector lines first, then rejects blobs crossed through their middle by a line (arrowheads) and blobs made of a single mark (arrow stubs). |
| `ocr_free_text` | Keeps a free text only if it has 2+ letters (or is an ER cardinality) and confidence ≥ 0.40. |
| `ocr_node_labels`, `ocr_crop` | Same names and outputs as before, so the rest of the pipeline is unchanged. Each text record also gets its `bbox`. |

### `s5_normalise.py`: normalisation (stage 5)

Rules: `raw_text` is never changed, nothing is invented (unknown words are kept as written), every decision is explained in `normalisation_note`.

| Function | What it does |
| --- | --- |
| `load_vocabulary` | Reads the vocabulary from `data/vocabulary.json`. |
| `_strip_accents`, `_key` | Lower case, no accents, no useless punctuation or final dot (`Cust.` → `cust`, `Käufer` → `kaufer`). Accents are ignored because multi-language OCR often loses or swaps them. |
| `_match` | Looks a word or phrase up; otherwise a fuzzy match fixes an OCR error (`Bestelung` → Order), only for words of 4+ letters and similarity ≥ 0.85 (`CFG.fuzzy_cutoff`). |
| `normalise` | Whole label first, then the longest known phrases inside it (`shopping cart` before `cart`), then single words: `Cust. name` → `Customer name`. |
| `normalise_all` | Same name as before; called by the pipeline for every text record. |

### Other files

| File | Change |
| --- | --- |
| `data/vocabulary.json` (new) | 15 canonical terms with abbreviations and synonyms in English, German, French and Spanish: shop concepts (Customer, Product, Cart, Order, Payment, Delivery, Invoice, Address), flowchart words (Start, End, Yes, No), ER relations (places, contains, pays). Single letters (N, M, 1) are left out on purpose (ER cardinalities). Anyone can extend it without touching the code. |
| `schemas.py` | `TextRecord.bbox = [x, y, w, h]` (optional, same convention as shapes): where the text itself is. |
| `config.py` | `ocr_lang = "eng+deu+fra+spa"`; `ocr_engine` (`tesseract` / `trocr`, or env `OCR_ENGINE`); `trocr_model`. |
| `evaluate_ocr_real.py` (new) | OCR evaluation on the real images with annotated shapes; CSV of every label in `out/`. |
| `tests/` (new) | `normalisation_cases.json` (71 cases) and `test_normalise.py`. |
| `docs/text_module/results/` (new) | Result CSVs of both engines and the error analysis. |

Finding on languages: with four languages, quality on the generated set is unchanged (CER 0.0) and the OCR is ~33 % slower; Tesseract drops or swaps accents when it reads several languages at once (`Käufer` → `Kaufer`), while each language alone reads its own accents.

## How to run

```bash
python tests/test_normalise.py                       # ~1 s, expect 71/71
python make_dataset.py 30 30                         # once: generated tuning + test sets
python run_dataset.py dataset/tuning                 # full pipeline, expect OCR_CER=0.0
python evaluate_ocr_real.py --engine tesseract       # real handwriting, ~4 min
python evaluate_ocr_real.py --engine trocr           # needs TrOCR installed, ~5 min
```
Tune only on `dataset/tuning`; `dataset/test` was run once (2 Jan 2027) for the reported results.

## Status

- [x] OCR rewritten (shape masks, outline removal, line splitting, free-text filtering)
- [x] Normalisation with an external vocabulary in four languages
- [x] `bbox` in text records
- [x] TrOCR as second engine, compared with Tesseract on 19 real images
- [x] Error analysis
- [x] Final evaluation on `dataset/test`
- [x] Prototype `nell_text_module/` removed (its ideas are now in `s4_ocr.py` and `s5_normalise.py`)

Not done (ideas for future work): drop isolated digits in node labels (dotted paper produces them), fine-tune TrOCR on labels written by the team, vocabulary-constrained decoding.
