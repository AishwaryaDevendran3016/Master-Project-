"""Stage 5: map abbreviations, synonyms and small OCR errors to one canonical term.

Owner: Nell. Adapted from the initial version (20 Nov).
Rules:
  - raw_text is never changed; only normalised_text and normalisation_note are set.
  - nothing is invented: a word that matches nothing is kept as written.
  - every decision is explained in normalisation_note.
What changed, and why:
  1. The vocabulary lives in data/vocabulary.json (English + German), so the team can
     extend it without touching the code.
  2. Labels are normalised phrase by phrase: the OCR now reads multi-line boxes such as
     "Cust. name" (class name + attribute). The whole label is tried first, then the
     longest known phrases inside it ("shopping cart", "gibt auf"), then single words.
  3. Fuzzy matching only for words of 4+ letters: short words ("No", "Pay") are too easy
     to confuse with each other.
  4. Accents are ignored when matching (é = e, ä = a): the multi-language OCR often drops
     or swaps them. The vocabulary covers English, German, French and Spanish.
"""
import difflib
import json
import os
import re
import unicodedata

from config import CFG

VOCAB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "vocabulary.json")
MIN_FUZZY_LEN = 4      # words shorter than this are matched exactly or not at all
MAX_PHRASE = 3         # longest multi-word variant in the vocabulary ("shopping cart")


def _strip_accents(text):
    """é -> e, ä -> a, ñ -> n. Tesseract often loses or swaps accents when it reads several
    languages at once ("Käufer" read as "Kaufer", "Dirección" as "Direcciön"), so matching ignores them."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def _key(text):
    """Lower case, no accents, keep letters, digits, spaces and dots; drop trailing dots."""
    text = re.sub(r"[^\w\s.]", "", _strip_accents(text.lower()))
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip(".").strip()


def load_vocabulary(path=VOCAB_PATH):
    """Return {variant key: (canonical term, kind)}, kind = exact | abbreviation | synonym."""
    with open(path, encoding="utf-8") as f:
        concepts = json.load(f)["concepts"]
    lookup = {}
    for canonical, entry in concepts.items():
        lookup[_key(canonical)] = (canonical, "exact")
        for a in entry.get("abbreviations", []):
            lookup.setdefault(_key(a), (canonical, "abbreviation"))
        for s in entry.get("synonyms", []):
            lookup.setdefault(_key(s), (canonical, "synonym"))
    return lookup


LOOKUP = load_vocabulary()


def _match(phrase):
    """Match one word or phrase. Returns (canonical, note) or None."""
    k = _key(phrase)
    if not k:
        return None
    if k in LOOKUP:
        canonical, kind = LOOKUP[k]
        return canonical, kind
    if len(k.replace(" ", "")) >= MIN_FUZZY_LEN:
        candidates = [v for v in LOOKUP if len(v) >= MIN_FUZZY_LEN]
        close = difflib.get_close_matches(k, candidates, n=1, cutoff=CFG.fuzzy_cutoff)
        if close:
            canonical, kind = LOOKUP[close[0]]
            score = difflib.SequenceMatcher(None, k, close[0]).ratio()
            return canonical, f"fuzzy {kind} ('{close[0]}', {score:.2f})"
    return None


def normalise(raw):
    """Return (normalised_text, normalisation_note) for one OCR label."""
    if not _key(raw):
        return "", "empty label"

    whole = _match(raw)
    if whole:
        canonical, note = whole
        return canonical, ("exact match" if note == "exact" else note)

    # Phrase by phrase, longest known phrase first.
    words = raw.split()
    out, notes, i = [], [], 0
    while i < len(words):
        for n in range(min(MAX_PHRASE, len(words) - i), 0, -1):
            piece = " ".join(words[i:i + n])
            m = _match(piece)
            if m:
                canonical, kind = m
                out.append(canonical)
                if kind != "exact":
                    notes.append(f"'{piece}' -> {canonical} ({kind})")
                i += n
                break
        else:
            out.append(words[i])                     # unknown word: kept exactly as read
            i += 1

    text = " ".join(out)
    if notes:
        return text, "; ".join(notes)
    if text.lower() != raw.strip().lower():
        return text, "exact match (case)"
    if any(_match(w) for w in words):
        return text, "exact match"
    return raw.strip(), "no match; original wording kept"


def normalise_all(texts):
    for t in texts:
        t.normalised_text, t.normalisation_note = normalise(t.raw_text)
