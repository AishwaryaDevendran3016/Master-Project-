import os
from dataclasses import dataclass


@dataclass
class Config:
    # Stage 3: shapes and connectors
    min_shape_area: int = 800           # ignore specks and dots (pixels)
    max_shape_area_ratio: float = 0.5   # ignore blobs covering half the page (page border)
    min_shape_side_ratio: float = 0.045 # smallest node side, as a share of the image's short side (letters are smaller)
    speck_side_ratio: float = 0.012     # ink smaller than this is a speck or a paper dot
    letter_side_ratio: float = 0.06     # single strokes smaller than this are letters, not outlines
    min_relative_area: float = 0.15     # nodes much smaller than the other nodes are letters or page symbols
    gap_ratios: tuple = (0.0, 0.006, 0.012, 0.02, 0.03, 0.045, 0.06)  # outline gaps to close, share of the short side
    min_solidity: float = 0.80          # nodes are nearly convex; spaces between nodes are not
    max_shared_outline: float = 0.35    # a gap-closed area bordered by other shapes more than this is a space between them
    max_aspect_ratio: float = 6.0       # long thin shapes are connectors, not nodes
    min_segment_px: int = 15            # ignore short line fragments
    connector_margin_px: int = 6
        # erase this much around nodes before line detection

    # Stage 4: OCR
    ocr_lang: str = "eng+deu+fra+spa"   # Tesseract languages
    # "tesseract" (printed text, fast) or "trocr" (handwriting model, slower, ~1.3 GB download once).
    # Can also be set without editing this file: environment variable OCR_ENGINE=trocr
    ocr_engine: str = os.environ.get("OCR_ENGINE", "tesseract")
    trocr_model: str = "microsoft/trocr-base-handwritten"

    # Stage 5: normalisation
    fuzzy_cutoff: float = 0.85          # how similar a label must be to a vocabulary word

    # Stage 6: graph
    max_endpoint_gap_px: int = 40       # how far a connector end may be from a node
    label_max_dist_px: int = 80         # how far an edge label may be from its edge
    arrow_window_px: int = 20           # how far behind each connector end to look for an arrowhead
    arrow_lookahead_px: int = 15        # also look this far past the detected line end
    arrow_max_wing_px: int = 14         # wings farther than this from the shaft are ignored
    arrow_ref_stroke_px: float = 5.0    # stroke width the arrow sizes above are set for; thicker pens scale them up
    arrow_head_shaft_factor: float = 0.65  # on thick pens the wings must also reach this share of the pen width
    arrow_min_head_px: int = 5          # wings must reach at least this far from the shaft
    arrow_ratio: float = 1.5            # if both ends look wide, one must be this much wider
    dangling_erase_px: int = 14         # erase shapes plus this margin (their outline) before looking for loose lines
    dangling_touch_px: int = 10         # a loose line this close to the erased area touches that shape
    dangling_touch_ratio: float = 0.03  # ... or this share of the shorter image side, if larger (photos)
    join_halves_ratio: float = 0.06     # join two half-connectors whose free ends are this close (share of image side)
    border_margin_ratio: float = 0.01   # ink this close to the image border is page edge or margin
    dangling_max_width_factor: float = 2.5  # a dangling arrow's ink area / length stays below this many stroke widths
    dangling_max_bend: float = 1.5      # a dangling arrow's pieces add up to at most this times its end-to-end length
    connector_min_len_px: int = 25      # a leftover line joining two shapes may be this short (short arrows on paper)
    dangling_min_len_px: int = 60       # shorter leftovers are labels or noise
    dangling_min_elongation: float = 4.0  # a line is at least this many times longer than wide


CFG = Config()
