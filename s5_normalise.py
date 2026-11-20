import difflib
import re
from config import CFG

# Controlled vocabulary from the project plan. Extend it with the team.
VOCAB = {
    "Customer": ["client", "buyer", "cust", "cust."],
    "Product":  ["prod", "prod.", "item"],
    "Cart":     ["basket", "shopping cart"],
    "Order":    ["ord", "ord."],
    "Payment":  ["pay", "pay."],
    "Delivery": ["deliver", "shipping"],
}

LOOKUP = {}
for canonical, variants in VOCAB.items():
    for v in [canonical] + variants:
        LOOKUP[v.lower()] = canonical


def _clean(text):
    # Keep letters, digits, spaces and dots (dots mark abbreviations). Drop other punctuation.
    return re.sub(r"[^\w\s.]", "", text).strip().lower()


def normalise(raw):
    cleaned = _clean(raw)
    if not cleaned:
        return "", "empty label"
    if cleaned in LOOKUP:
        return LOOKUP[cleaned], "dictionary match"
    close = difflib.get_close_matches(cleaned, list(LOOKUP), n=1, cutoff=CFG.fuzzy_cutoff)
    if close:
        return LOOKUP[close[0]], f"fuzzy match to '{close[0]}'"
    return raw.strip(), "no match; original wording kept"


def normalise_all(texts):
    for t in texts:
        t.normalised_text, t.normalisation_note = normalise(t.raw_text)
