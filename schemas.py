from dataclasses import dataclass
from typing import List, Optional

SCHEMA_VERSION = "0.2.0"


@dataclass
class ShapeRecord:
    shape_id: str          # "S001", stable within one image
    shape_type: str        # rectangle | diamond | ellipse | rounded_rect | unknown
    bbox: List[int]        # [x, y, w, h] in pixels, origin at top-left
    center: List[float]    # [cx, cy]
    confidence: float      # heuristic score 0..1 (NOT a calibrated probability)


@dataclass
class TextRecord:
    shape_id: str          # "S###" for node labels, "T###" for free text (edge labels)
    kind: str              # "node_label" or "free_text"
    raw_text: str          # exactly what OCR read; never overwritten
    normalised_text: str   # canonical vocabulary form, or the raw text if no match
    confidence: float      # OCR confidence 0..1
    normalisation_note: str = ""
    bbox: Optional[List[int]] = None   # [x, y, w, h] of the text itself, same convention as shapes


@dataclass
class EdgeRecord:
    edge_id: str           # "E001"
    source: Optional[str]  # node id or None if unlinked
    target: Optional[str]
    has_arrowhead: bool
    segments: int          # how many line fragments were merged into this edge
    midpoint: List[float]
    confidence: float
    label: str = ""


@dataclass
class Issue:
    code: str              # machine-readable, e.g. "no_start"
    message: str           # human-readable
    location: Optional[str] = None   # shape_id or edge_id the issue refers to
    severity: str = "warning"        # error | warning | info
