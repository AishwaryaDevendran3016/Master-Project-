"""OCR evaluation against a hand-labelled ground truth.

Ground-truth file format (one per image):
    {"image_id": "...", "texts": [{"shape_id": "s1", "text": "Kd.", "normalised": "Customer"}, ...]}
Several lines of the same shape are joined with a space, in reading order.

Metrics:
    CER  = character edit distance / number of ground-truth characters
    WER  = word edit distance / number of ground-truth words
    link accuracy          = share of ground-truth shapes that received text
    normalisation accuracy = share of shapes whose normalised label is correct
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence


def edit_distance(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(pred: str, truth: str) -> float:
    return edit_distance(pred, truth) / max(1, len(truth))


def wer(pred: str, truth: str) -> float:
    return edit_distance(pred.split(), truth.split()) / max(1, len(truth.split()))


def _by_shape(records: List[dict], text_key: str) -> Dict[str, str]:
    groups = defaultdict(list)
    for r in records:
        if r.get("shape_id"):
            groups[r["shape_id"]].append((r.get("line_index", 0), r[text_key]))
    return {k: " ".join(t for _, t in sorted(v)) for k, v in groups.items()}


def evaluate(pred_path: str | Path, truth_path: str | Path) -> dict:
    pred = json.loads(Path(pred_path).read_text(encoding="utf-8"))["texts"]
    truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))["texts"]
    p_raw, p_norm = _by_shape(pred, "raw_text"), _by_shape(pred, "normalised_text")
    t_raw, t_norm = _by_shape(truth, "text"), _by_shape(truth, "normalised")
    rows, chars, char_err, words, word_err, linked, norm_ok = [], 0, 0, 0, 0, 0, 0
    for sid, truth_text in t_raw.items():
        got = p_raw.get(sid, "")
        linked += sid in p_raw
        norm_ok += p_norm.get(sid, "").lower() == t_norm.get(sid, "").lower()
        char_err += edit_distance(got, truth_text); chars += len(truth_text)
        word_err += edit_distance(got.split(), truth_text.split()); words += len(truth_text.split())
        rows.append({"shape_id": sid, "truth": truth_text, "ocr": got, "cer": round(cer(got, truth_text), 3),
                     "normalised": p_norm.get(sid, ""), "expected": t_norm.get(sid, "")})
    n = max(1, len(t_raw))
    return {"shapes": len(t_raw), "CER": round(char_err / max(1, chars), 3), "WER": round(word_err / max(1, words), 3),
            "link_accuracy": round(linked / n, 3), "normalisation_accuracy": round(norm_ok / n, 3), "details": rows}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m text_module.evaluate <texts.json> <ground_truth.json>")
    res = evaluate(sys.argv[1], sys.argv[2])
    for r in res.pop("details"):
        flag = "OK " if r["cer"] == 0 else "ERR"
        print(f"{flag} {r['shape_id']:>4}  truth='{r['truth']}'  ocr='{r['ocr']}'  CER={r['cer']}  -> {r['normalised']} (expected {r['expected']})")
    print(json.dumps(res, indent=2))
