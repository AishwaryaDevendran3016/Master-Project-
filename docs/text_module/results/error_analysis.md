# OCR error analysis on real hand-drawn diagrams (stage 4)

**Author:** Nell · **Date:** 2 Jan 2027 · **Data:** `ocr_real_tesseract.csv`, `ocr_real_trocr.csv` (this folder), produced by `python evaluate_ocr_real.py --engine tesseract|trocr`

Setup: 19 images with hand-annotated boxes (11 paper photos in `data/real_photos`, 8 digital sketches in `data/digital_sketches`), 101 labels. The annotated boxes replace shape detection ("oracle" shapes), so the numbers measure the OCR only. Both engines share the same cleaning (shape mask, outline removal, line splitting). Tesseract: `eng+deu+fra+spa`; TrOCR: `microsoft/trocr-base-handwritten`, CPU.

## Main result

| 101 handwritten labels | Tesseract | TrOCR |
| --- | --- | --- |
| Exact labels | 4 | **19** |
| Exact ignoring upper/lower case | 6 | **21** |
| Right canonical term after stage 5 | 8 | **27** |
| Median CER | 0.857 | **0.667** |
| Mean CER | 0.835 | 0.813 |
| Time per label (CPU) | 2.1 s | 3.0 s |

TrOCR reads about five times more labels exactly. The mean CER hardly moves because of a few very long wrong outputs (below); the median and the exact count describe the typical label better. Tesseract was exact on only 2 labels that TrOCR missed, so combining the two engines would add little (best of both: 21 exact).

## Where TrOCR works and fails

| By shape | Labels | TrOCR median CER | TrOCR exact | Tesseract exact |
| --- | --- | --- | --- | --- |
| Rectangle | 45 | 0.50 | 7 | 1 |
| Ellipse | 44 | 0.80 | 10 | 3 |
| Diamond | 12 | 0.75 | 2 | 0 |

| By image set | Labels | TrOCR median CER | Exact | Right term |
| --- | --- | --- | --- | --- |
| Paper photos | 59 | 0.60 | 12 | 18 |
| Digital sketches | 42 | 0.70 | 7 | 9 |

- **Diamonds are hardest**: their labels are long questions ("Customer registered?", "Payment OK?") squeezed into a narrow shape, often on two lines.
- **Multi-word labels** are rarely exact (1 of 23, median CER 0.73): "Buyer places order", "Browse Products".
- Digital sketches (thin 1–2 px mouse strokes) are read worse than paper photos, although they are cleaner: TrOCR was trained on pen handwriting.

## Error types (TrOCR, 101 labels)

| Type | Count | Examples (truth → read) |
| --- | --- | --- |
| Exact | 19 | Customer, places, date, Start |
| Case only | 2 | End → END, Start → START |
| Near miss (CER ≤ 0.25) | 10 | email → mail, Start → Star, Add to Cart → Add to car, Deliver → peliver |
| Partly right (0.25–0.6) | 19 | Order → Border, Checkout → Cheekoeef, Browse Products → brouse rodents |
| Wrong word (0.6–1) | 35 | contains → 1., price → spi a, Payment OK? → Poypunqu |
| Empty | 3 | Cancel, Start, amount |
| Invented text (CER > 1) | 13 | Order → "0 1 2 s.", Start → "of all you got up to", email → "6 External links" |

- **Invented text**: TrOCR is a language model; on a crop that still contains noise (paper dots, outline pieces, letters of a neighbouring label) it writes plausible English words or numbers. These 13 cases explain why the mean CER stays high.
- **Digits**: 20 reads contain digits although no true label does, and none of them is correct. They come from dotted notebook paper, ring-binder holes and small marks left inside the crop.
- **Near misses are fixed by stage 5**: "peliver" → Delivery, "Pelivery" → Delivery, "declivers" → Delivery, "Star" → Start, "START" → Start. This is why "right term" (27) is higher than "exact" (19).

## TrOCR confidence flags its own errors

| TrOCR confidence | Labels | Median CER | Exact |
| --- | --- | --- | --- |
| ≥ 0.7 | 34 | 0.13 | 16 |
| 0.5 – 0.7 | 37 | 0.67 | 3 |
| < 0.5 | 30 | 1.00 | 0 |

No label below 0.5 confidence was read correctly, and 10 of the 13 invented texts are below 0.55. Stage 8 already reports labels with confidence < 0.5 as `uncertain_label`, so with TrOCR these warnings point at real errors.

## Conclusions

1. For handwriting, TrOCR is clearly better than Tesseract (19 vs 4 exact, 27 vs 8 right terms) at ~1.5× the time.
2. Handwriting OCR remains the weakest stage: about one label in four ends on the right term. Diagram type and structure should not depend on text (as stage 7 already does).
3. Confidence < 0.5 is a reliable "do not trust" signal; it should be shown to the user.
4. Possible next steps (not done): drop isolated digit tokens in node labels; fine-tune TrOCR on a few hundred labels written by the team; a vocabulary-constrained decoding using `data/vocabulary.json`.
