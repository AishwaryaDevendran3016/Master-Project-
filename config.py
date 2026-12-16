from dataclasses import dataclass


@dataclass
class Config:
    # Stage 3: shapes and connectors
    min_shape_area: int = 800           # ignore specks and dots (pixels)
    max_shape_area_ratio: float = 0.5   # ignore blobs covering half the page (page border)
    min_shape_side_px: int = 25         # ignore thin strokes
    max_aspect_ratio: float = 6.0       # long thin shapes are connectors, not nodes
    min_segment_px: int = 15            # ignore short line fragments
    connector_margin_px: int = 6
        # erase this much around nodes before line detection

    # Stage 4: OCR
    ocr_lang: str = "eng+deu+fra+spa"

    # Stage 5: normalisation
    fuzzy_cutoff: float = 0.85          # how similar a label must be to a vocabulary word

    # Stage 6: graph
    max_endpoint_gap_px: int = 40       # how far a connector end may be from a node
    label_max_dist_px: int = 80         # how far an edge label may be from its edge


CFG = Config()
