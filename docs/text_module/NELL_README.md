# Text module: OCR and normalisation (stages 4 and 5)

**Owner:** Nell · **Branch:** `nell/ocr` · **Last update:** 16 Dec 2026

This module reads the text in a diagram (inside every shape, and the labels next to arrows such as "Yes" / "No") and maps abbreviations, synonyms and small OCR errors to one canonical term. It plugs into the shared pipeline: stage 3 (shapes) feeds it, stage 6 (graph) uses its output.

```
image → s1 input → s2 preprocess → s3 shapes → [ s4 OCR → s5 normalise ] → s6 graph → s7 type → s8 validate
```

## Results so far (`dataset/tuning`, 30 generated images)

| Metric | Before (initial version, 20 Nov) | After (`nell/ocr`) |
| --- | --- | --- |
| OCR CER, all node labels | 1.028 | **0.0** |
| OCR CER by shape: ellipse / diamond / rectangle | 2.20 / 0.93 / 0.003 | **0.0 / 0.0 / 0.0** |
| "Yes" / "No" edge labels found | few, among ~84 junk reads | **28 / 30, 0 junk** |
| Flowchart type recognised (stage 7, side effect) | 0.60 | **0.867** |
| Normalisation accuracy (71 test cases, EN/DE/FR/ES) | 0.366 (26/71) | **1.000 (71/71)** |
| Position of each text kept in the output (`bbox`) | no | **yes** |

**Limits.** The generated images use printed text, so CER 0.0 does not mean handwriting is solved. The 71 normalisation cases were written from the vocabulary itself: they check the code, not real handwriting. Real hand-drawn photos and a TrOCR comparison are the next steps.

## What changed

### `s4_ocr.py`: reading the text (stage 4)

Problem in the initial version: the crop around each shape was passed to Tesseract as it was, so the shape outline was read as letters (an ellipse with "name" gave `nn N name N =`), and arrow pieces outside shapes were read as `I` or `|`.

| Function | What it does |
| --- | --- |
| `_shape_mask` | Builds a stencil of the shape (ellipse, diamond or rectangle), shrunk a little, so only the inside is read. |
| `_clean_text_image` | Erases ink blobs that are outline pieces (long arcs or lines, or crumbs on the edge) and keeps letters, even those grazing the edge. Crops tightly around the text. |
| `_split_lines` | Splits the text into lines (class name, then attributes). A very thin "line" (an accent or umlaut dot above the letters) is glued to the line below instead of being dropped. |
| `_read`, `_read_line` | Reads each line separately: text scaled to ~40 px letters, Tesseract in single-line mode (`--psm 7`), single-word mode (`--psm 8`) as a second try. |
| `_tesseract` | Calls Tesseract and drops "words" with no letter or digit (`|`, `~`, `—`). |
| `find_free_text` | Finds text outside shapes: removes long straight connector lines first, then rejects blobs crossed through their middle by a line (arrowheads) and blobs made of a single mark (arrow stubs). |
| `ocr_free_text` | Keeps a free text only if it has 2+ letters (or is an ER cardinality) and Tesseract confidence ≥ 0.40. |
| `ocr_node_labels`, `ocr_crop` | Same names and outputs as before, so the rest of the pipeline is unchanged. Each text record now also gets its `bbox`. |

### `s5_normalise.py`: normalisation (stage 5)

Rules: `raw_text` is never changed, nothing is invented (unknown words are kept as written), every decision is explained in `normalisation_note`.

| Function | What it does |
| --- | --- |
| `load_vocabulary` | Reads the vocabulary from `data/vocabulary.json` instead of having it in the code. |
| `_key` | Lower case, no accents, drops useless punctuation and the final dot (`Cust.` → `cust`, `Käufer` → `kaufer`). |
| `_strip_accents` | Removes accents before matching (é → e, ä → a, ñ → n): Tesseract often loses or swaps accents when it reads several languages at once, so `Kaufer`, `Envio` or `Direcciön` still match. |
| `_match` | Looks a word or phrase up in the vocabulary; otherwise tries a fuzzy match to fix an OCR error (`Bestelung` → Order), only for words of 4+ letters and similarity ≥ 0.85 (`CFG.fuzzy_cutoff`). |
| `normalise` | Tries the whole label first, then the longest known phrases inside it (`shopping cart` before `cart`), then single words. Multi-line labels work: `Cust. name` → `Customer name`. |
| `normalise_all` | Same name as before; called by the pipeline for every text record. |

### `data/vocabulary.json` (new)

The online-shop vocabulary (version 1.1): 15 canonical terms, each with abbreviations and synonyms in **English, German, French and Spanish** (`Cust.`, `Kd.`, `Client`, `Kunde`, `Käufer`, `Cliente` → Customer; `Commande`, `Pedido`, `Bestellung` → Order). It covers shop concepts (Customer, Product, Cart, Order, Payment, Delivery, Invoice, Address), flowchart words (Start, End, Yes, No) and ER relations (places, contains, pays). Single letters (N, M, 1) are left out on purpose: they are ER cardinalities. **Anyone can extend this file without touching the code.** Adding a language means adding its words here and the Tesseract language in `config.py` (`ocr_lang`, now `eng+deu+fra+spa`).

### `tests/` (new)

| File | Role |
| --- | --- |
| `normalisation_cases.json` | 71 cases (input → expected output): abbreviations, synonyms, German, French, Spanish, OCR errors, lost accents, multi-line labels, and words that must **not** change (`Stock`, `Paid`, `Login`, `Final`, `Pagado`). |
| `test_normalise.py` | Runs every case through stage 5 and prints OK/ERR and the accuracy. |

## How to run

```bash
python tests/test_normalise.py          # stage 5 tests, ~1 s, expect 71/71
python make_dataset.py 30 30            # once: generated tuning + test sets
python run_dataset.py dataset/tuning    # full pipeline, ~5 min, expect OCR_CER=0.0
```
Never tune on `dataset/test`: it is run once, at the end, for the reported results.

### `schemas.py`: `bbox` in text records

`TextRecord` has a new optional field `bbox = [x, y, w, h]`, same convention as `ShapeRecord`: the position of the text itself in the working image. It is added at the end with default `None`, so the other stages are unchanged. It lets the demo draw a box around every word read and makes the OCR error analysis possible (which word was misread, and where).

### `config.py`: OCR languages

`ocr_lang` is now `eng+deu+fra+spa`. Measured on `dataset/tuning`: same quality as `eng+deu` (CER 0.0, Yes/No 28/30), about 33 % slower (105 s instead of 79 s for 30 images). Finding: with several languages at once, Tesseract drops or swaps accents (`Käufer` → `Kaufer`, `Dirección` → `Direcciön`); each language alone reads its own accents correctly. Stage 5 therefore matches without accents.

## Next steps

- [ ] 10 hand-drawn online-shop diagrams (photos) + ground truth
- [ ] TrOCR as a second OCR engine, compared with Tesseract on the photos
- [ ] Extra metrics: WER, normalisation accuracy on real labels
- [x] `bbox` field for text records (`schemas.py`)
- [x] French and Spanish in OCR and vocabulary
- [ ] Final evaluation on `dataset/test` + error analysis
- [ ] Remove the `nell_text_module/` prototype before merging into `main` (its dictionary, TrOCR code and metrics are being moved into the pipeline)
