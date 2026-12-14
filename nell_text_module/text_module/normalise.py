"""Map abbreviations and synonyms to canonical online-shop labels.

The raw OCR text is never changed; this module only proposes a normalised label
and explains how it got there (normalisation_note).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Tuple

from rapidfuzz import fuzz, process

DEFAULT_DICT = Path(__file__).resolve().parent.parent / "data" / "shop_dictionary.json"


def _key(s: str) -> str:
    """Lower-case, strip punctuation at the ends, collapse spaces."""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;-_")


class Normaliser:
    def __init__(self, dictionary_path: str | Path = DEFAULT_DICT, fuzzy_threshold: int = 85):
        data = json.loads(Path(dictionary_path).read_text(encoding="utf-8"))
        self.fuzzy_threshold = fuzzy_threshold
        self.lookup: Dict[str, Tuple[str, str]] = {}   # variant -> (canonical, kind)
        for canonical, entry in data["concepts"].items():
            self.lookup[_key(canonical)] = (canonical, "exact")
            for a in entry.get("abbreviations", []):
                self.lookup[_key(a)] = (canonical, "abbreviation")
            for s in entry.get("synonyms", []):
                self.lookup[_key(s)] = (canonical, "synonym")

    def normalise(self, raw_text: str) -> Tuple[str, str]:
        """Return (normalised_text, normalisation_note)."""
        k = _key(raw_text)
        if not k:
            return raw_text, "empty"
        if k in self.lookup:
            canonical, kind = self.lookup[k]
            return canonical, kind
        # fuzzy match catches small OCR errors, e.g. "Bestelung" -> "Bestellung"
        match = process.extractOne(k, list(self.lookup.keys()), scorer=fuzz.ratio)
        if match and match[1] >= self.fuzzy_threshold:
            canonical, kind = self.lookup[match[0]]
            return canonical, f"fuzzy {kind} (score {match[1]:.0f}, matched '{match[0]}')"
        return raw_text.strip(), "no match"
