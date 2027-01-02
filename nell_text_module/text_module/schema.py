"""Shared data structures between the three modules (schema v0.1).

Coordinate convention (to be agreed with Aishwarya and Miriam):
    bbox = [x_min, y_min, x_max, y_max] in pixels of the ORIGINAL input image,
    origin at the top-left corner, x to the right, y downwards.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

SCHEMA_VERSION = "0.1"

UNKNOWN = "<unknown>"          # explicit value when nothing could be read
UNCERTAIN_THRESHOLD = 0.60      # below this confidence a text is flagged as uncertain


@dataclass
class ShapeRecord:
    """Produced by Aishwarya (image processing / shape detection)."""
    shape_id: str
    shape_type: str                      # e.g. "class_box", "action", "decision", "arrow", "text_region"
    bbox: List[float]                    # [x_min, y_min, x_max, y_max]
    center: List[float]                  # [x, y]
    confidence: float
    start_point: Optional[List[float]] = None   # arrows only: tail
    end_point: Optional[List[float]] = None     # arrows only: head


@dataclass
class TextRecord:
    """Produced by Nell (OCR + normalisation). One record per text region."""
    text_id: str
    shape_id: Optional[str]              # shape the text belongs to; None if it could not be linked
    raw_text: str                        # exactly what the OCR returned, never overwritten
    normalised_text: str                 # canonical label (or raw_text if nothing matched)
    confidence: float                    # OCR confidence in [0, 1]
    normalisation_note: str = ""         # "exact", "abbreviation", "synonym", "fuzzy (score 91)", "no match"
    bbox: Optional[List[float]] = None   # where the text was read
    line_index: int = 0                  # 0 = first line in the shape (e.g. class name), 1.. = attributes
    link_method: str = ""                # "inside_shape", "near_arrow", "nearest_shape", "unlinked"
    uncertain: bool = False
    ocr_engine: str = ""


@dataclass
class TextModuleOutput:
    image_id: str
    texts: List[TextRecord] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")


def load_shapes(path: str | Path) -> tuple[str, List[ShapeRecord]]:
    """Read Aishwarya's file: {"image_id": ..., "shapes": [ShapeRecord, ...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    shapes = [ShapeRecord(**s) for s in data["shapes"]]
    return data.get("image_id", Path(path).stem), shapes
