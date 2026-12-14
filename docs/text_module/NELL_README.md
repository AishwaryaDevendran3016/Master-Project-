# Text module: OCR and normalisation (stages 4 and 5)

**Owner:** Nell · **Branch:** `nell/ocr` · **Last update:** 14 Dec 2026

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
| Normalisation accuracy (41 test cases) | 0.512 (21/41) | **1.000 (41/41)** |

**Limits.** The generated images use printed text, so CER 0.0 does not mean handwriting is solved. The 41 normalisation cases were written from the vocabulary itself: they check the code, not real handwriting. Real hand-drawn photos and a TrOCR comparison are the next steps.

## What changed

### `s4_ocr.py`: reading the text (stage 4)

Problem in the initial version: the crop around each shape was passed to Tesseract as it was, so the shape outline was read as letters (an ellipse with "name" gave `nn N name N =`), and arrow pieces outside shapes were read as `I` or `|`.

| Function | What it does |
| --- | --- |
| `_shape_mask` | Builds a stencil of the shape (ellipse, diamond or rectangle), shrunk a little, so only the inside is read. |
| `_clean_text_image` | Erases ink blobs that are outline pieces (long arcs or lines, or crumbs on the edge) and keeps letters, even those grazing the edge. Crops tightly around the text. |
| `_split_lines` | Splits the text into lines (class name, then attributes). |
| `_read`, `_read_line` | Reads each line separately: text scaled to ~40 px letters, Tesseract in single-line mode (`--psm 7`), single-word mode (`--psm 8`) as a second try. |
| `_tesseract` | Calls Tesseract and drops "words" with no letter or digit (`|`, `~`, `—`). |
| `find_free_text` | Finds text outside shapes: removes long straight connector lines first, then rejects blobs crossed through their middle by a line (arrowheads) and blobs made of a single mark (arrow stubs). |
| `ocr_free_text` | Keeps a free text only if it has 2+ letters (or is an ER cardinality) and Tesseract confidence ≥ 0.40. |
| `ocr_node_labels`, `ocr_crop` | Same names and outputs as before, so the rest of the pipeline is unchanged. |

### `s5_normalise.py`: normalisation (stage 5)

Rules: `raw_text` is never changed, nothing is invented (unknown words are kept as written), every decision is explained in `normalisation_note`.

| Function | What it does |
| --- | --- |
| `load_vocabulary` | Reads the vocabulary from `data/vocabulary.json` instead of having it in the code. |
| `_key` | Lower case, drops useless punctuation and the final dot (`Cust.` → `cust`); keeps accented letters (ä, é, ß). |
| `_match` | Looks a word or phrase up in the vocabulary; otherwise tries a fuzzy match to fix an OCR error (`Bestelung` → Order), only for words of 4+ letters and similarity ≥ 0.85 (`CFG.fuzzy_cutoff`). |
| `normalise` | Tries the whole label first, then the longest known phrases inside it (`shopping cart` before `cart`), then single words. Multi-line labels work: `Cust. name` → `Customer name`. |
| `normalise_all` | Same name as before; called by the pipeline for every text record. |

### `data/vocabulary.json` (new)

The online-shop vocabulary: 15 canonical terms, each with abbreviations and synonyms in English and German (`Cust.`, `Kd.`, `Client`, `Kunde`, `Käufer` → Customer). It covers shop concepts (Customer, Product, Cart, Order, Payment, Delivery, Invoice, Address), flowchart words (Start, End, Yes, No) and ER relations (places, contains, pays). Single letters (N, M, 1) are left out on purpose: they are ER cardinalities. **Anyone can extend this file without touching the code.** Adding a language (e.g. French) means adding its words here and the Tesseract language in `config.py` (`ocr_lang`).

### `tests/` (new)

| File | Role |
| --- | --- |
| `normalisation_cases.json` | 41 cases (input → expected output): abbreviations, synonyms, German, OCR errors, multi-line labels, and words that must **not** change (`Stock`, `Paid`, `Login`). |
| `test_normalise.py` | Runs every case through stage 5 and prints OK/ERR and the accuracy. |

## How to run

```bash
python tests/test_normalise.py          # stage 5 tests, ~1 s, expect 41/41
python make_dataset.py 30 30            # once: generated tuning + test sets
python run_dataset.py dataset/tuning    # full pipeline, ~5 min, expect OCR_CER=0.0
```
Never tune on `dataset/test`: it is run once, at the end, for the reported results.

## Next steps

- [ ] 10 hand-drawn online-shop diagrams (photos) + ground truth
- [ ] TrOCR as a second OCR engine, compared with Tesseract on the photos
- [ ] Extra metrics: WER, normalisation accuracy on real labels
- [ ] Propose `uncertain` and `bbox` fields for text records (`schemas.py`), with the team
- [ ] Final evaluation on `dataset/test` + error analysis
- [ ] Remove the `nell_text_module/` prototype before merging into `main` (its dictionary, TrOCR code and metrics are being moved into the pipeline)
