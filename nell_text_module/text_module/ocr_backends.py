"""Interchangeable OCR engines behind one interface, so they can be compared on the same test set.

    engine.read(line_image) -> OCRResult(text, confidence in [0, 1])

- "tesseract": classic OCR, weak on handwriting. Baseline / sanity check.
- "trocr":     microsoft/trocr-base-handwritten (Transformer, trained on handwritten lines).
               Reads ONE line per call -> regions.split_lines() is used first.
- "easyocr":   CRNN-based detector + recogniser, multi-language (en, de).
All three are free and run locally. Model weights are downloaded once on first use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OCRResult:
    text: str
    confidence: float


class TesseractEngine:
    name = "tesseract"

    def __init__(self, lang: str = "eng+deu"):
        import pytesseract
        self.pt = pytesseract
        self.lang = lang

    def read(self, img: np.ndarray) -> OCRResult:
        img = np.pad(img, 10, constant_values=255)       # tesseract dislikes text touching the edge
        for psm in (7, 8):                                 # 7 = one text line, 8 = one word (second try)
            d = self.pt.image_to_data(img, lang=self.lang, config=f"--psm {psm}", output_type=self.pt.Output.DICT)
            words = [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
            if any(ch.isalnum() for w, _ in words for ch in w):
                return OCRResult(" ".join(w for w, _ in words), sum(c for _, c in words) / len(words) / 100)
        return OCRResult("", 0.0)


class TrOCREngine:
    name = "trocr"

    def __init__(self, model_name: str = "microsoft/trocr-base-handwritten", device: str | None = None):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device).eval()

    def read(self, img: np.ndarray) -> OCRResult:
        from PIL import Image
        pil = Image.fromarray(img).convert("RGB")
        pixel_values = self.processor(images=pil, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(pixel_values, max_new_tokens=32, num_beams=1,
                                      output_scores=True, return_dict_in_generate=True)
        text = self.processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
        # confidence = geometric mean of the probabilities of the generated tokens
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        conf = float(self.torch.exp(scores[0].mean())) if scores.numel() else 0.0
        return OCRResult(text, conf)


class EasyOCREngine:
    name = "easyocr"

    def __init__(self, langs=("en", "de")):
        import easyocr
        self.reader = easyocr.Reader(list(langs), gpu=False)

    def read(self, img: np.ndarray) -> OCRResult:
        res = self.reader.readtext(img)
        if not res:
            return OCRResult("", 0.0)
        res.sort(key=lambda r: r[0][0][0])               # left to right
        return OCRResult(" ".join(r[1] for r in res), float(sum(r[2] for r in res) / len(res)))


def get_engine(name: str):
    engines = {"tesseract": TesseractEngine, "trocr": TrOCREngine, "easyocr": EasyOCREngine}
    if name not in engines:
        raise ValueError(f"unknown OCR engine '{name}', choose from {list(engines)}")
    return engines[name]()