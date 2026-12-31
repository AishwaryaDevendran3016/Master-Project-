"""Stage 7: identify the diagram notation (flowchart, UML activity diagram or ER diagram).

The decision is rule-based and explainable: every rule that fires adds points to one notation
and writes a short reason into the evidence list. The notation with the most points wins, but
only if it is clearly ahead; otherwise the result is "unknown".

Three kinds of evidence are used:
1. Connectors: flowcharts and activity diagrams use arrows; Chen ER diagrams use plain lines.
2. Structure: which shape types are connected to which (for example, an ellipse attached to
   exactly one rectangle by a plain line is an ER attribute; a diamond with one incoming and two
   outgoing arrows is a flowchart decision).
3. Text: a few keywords (yes/no, start/end, PK/FK, cardinalities such as 1 or N).
OCR is unreliable, so text evidence has a lower weight than structure.
"""
import re
from collections import Counter

NOTATIONS = ("flowchart", "uml_activity", "er_diagram")

# Keyword evidence. "start"/"end" written INSIDE a shape is a flowchart terminator (ISO 5807);
# UML activity diagrams use an unlabeled black dot for the initial node, so these words are not
# UML evidence.
KEYWORDS = {
    "flowchart":    {"yes": 1, "no": 1, "ja": 1, "nein": 1, "start": 1, "end": 1, "ende": 1},
    "uml_activity": {"fork": 2, "join": 2, "activity": 2},
    "er_diagram":   {"pk": 2, "fk": 2, "id": 1},
}
CARDINALITY = {"1", "n", "m", "*", "0..1", "0..*", "1..*", "1..n", "0..n"}

MIN_SCORE = 3        # below this there is too little evidence
MIN_MARGIN = 2       # the winner must beat the runner-up by at least this much


def _words(texts):
    words = Counter()
    for t in texts:
        for w in re.findall(r"[a-zA-ZäöüÄÖÜ]+", t.raw_text.lower()):
            words[w] += 1
    return words


def identify_diagram(shapes, texts, edges):
    """Return (diagram_type, confidence, evidence).

    `edges` should contain only connectors that join two different nodes. Confidence is the
    winner's share of all points (0..1); it is a heuristic score, not a calibrated probability.
    """
    score = {k: 0.0 for k in NOTATIONS}
    evidence = {k: [] for k in NOTATIONS}

    def add(notation, points, msg):
        score[notation] += points
        evidence[notation].append(f"+{points:g} {msg}")

    kind = {s.shape_id: s.shape_type for s in shapes}
    counts = Counter(kind.values())

    # ---- 1. Connectors: arrows or plain lines ----
    n_edges = len(edges)
    n_arrows = sum(1 for e in edges if e.has_arrowhead)
    if n_edges >= 2:
        share = n_arrows / n_edges
        if share >= 0.5:
            add("flowchart", 3, f"{n_arrows}/{n_edges} connectors have arrowheads")
            add("uml_activity", 3, f"{n_arrows}/{n_edges} connectors have arrowheads")
        elif share <= 0.2:
            add("er_diagram", 4, f"{n_edges - n_arrows}/{n_edges} connectors are plain lines")

    # ---- 2. Structure: which shapes are connected to which ----
    neighbours = {s.shape_id: [] for s in shapes}
    out_arrows, in_arrows = Counter(), Counter()
    for e in edges:
        neighbours.setdefault(e.source, []).append(e.target)
        neighbours.setdefault(e.target, []).append(e.source)
        if e.has_arrowhead:
            out_arrows[e.source] += 1
            in_arrows[e.target] += 1

    # The rules below use only which shapes touch which, not arrowheads: on paper photos arrowheads
    # are often missed or imagined, while the structure is found reliably.
    rect_links = sum(1 for e in edges if kind.get(e.source) == "rectangle" and kind.get(e.target) == "rectangle")

    # ER attribute: an ellipse attached to exactly one rectangle that links to at most one other box
    attributes = [sid for sid, t in kind.items()
                  if t == "ellipse" and len(neighbours[sid]) == 1
                  and kind.get(neighbours[sid][0]) == "rectangle"
                  and sum(kind.get(n) == "rectangle" for n in neighbours[neighbours[sid][0]]) <= 1]
    if attributes:
        add("er_diagram", min(len(attributes), 3), f"{len(attributes)} ellipse(s) attached to one box (attributes)")

    # ER relationship: a diamond whose neighbours are all rectangles, without a branching arrow pattern
    relationships = [sid for sid, t in kind.items()
                     if t == "diamond" and len(neighbours[sid]) >= 2
                     and all(kind.get(n) == "rectangle" for n in neighbours[sid])
                     and out_arrows[sid] < 2]
    if relationships:
        add("er_diagram", 2, f"{len(relationships)} diamond(s) joining boxes (relationships)")

    # Boxes linked directly to boxes: a process chain; Chen ER links entities only through relationships
    # One plain box-to-box line also occurs in an ER diagram drawn wrongly (entities linked directly),
    # so it counts only as part of a longer chain or together with arrowheads.
    if rect_links >= 2 or (rect_links and n_arrows):
        add("flowchart", min(2 * rect_links, 4), f"{rect_links} box-to-box connector(s) (process chain)")
        add("uml_activity", min(2 * rect_links, 4), f"{rect_links} box-to-box connector(s) (action chain)")

    # Flowchart decision: a diamond with one way in and at least two arrows out, or with 3+ lines
    decisions = [sid for sid, t in kind.items()
                 if t == "diamond" and ((out_arrows[sid] >= 2 and in_arrows[sid] >= 1) or len(neighbours[sid]) >= 3)]
    if decisions:
        add("flowchart", 2, f"{len(decisions)} diamond(s) with three or more branches (decisions)")
        add("uml_activity", 1, f"{len(decisions)} decision diamond(s)")

    # Terminators: ellipses at the ends of an arrow chain (start has no input, end has no output)
    terminators = [sid for sid, t in kind.items()
                   if t == "ellipse" and (in_arrows[sid] + out_arrows[sid]) == 1]
    if terminators:
        add("flowchart", 1, f"{len(terminators)} ellipse(s) at the start or end of the flow (terminators)")

    # Action boxes: rounded rectangles are typical for UML activity diagrams
    if counts["rounded_rect"] >= 2 and counts["rounded_rect"] > counts["rectangle"]:
        add("uml_activity", 3, "most boxes are rounded (UML actions)")
    elif counts["rectangle"] >= 2 and counts["rectangle"] > counts["rounded_rect"]:
        add("flowchart", 1, "most boxes are plain rectangles (process steps)")

    # ---- 3. Text ----
    words = _words(texts)
    for notation, kw in KEYWORDS.items():
        for word, points in kw.items():
            if words[word]:
                add(notation, points, f"keyword '{word}' found")
    cards = sum(1 for e in edges if e.label.strip().lower() in CARDINALITY)
    if cards:
        add("er_diagram", 3, f"{cards} cardinality label(s) on connectors")

    # ---- Decision ----
    ranked = sorted(score.items(), key=lambda kv: kv[1], reverse=True)
    (best, top), (_, second) = ranked[0], ranked[1]
    if top < MIN_SCORE or top - second < MIN_MARGIN:
        reason = f"too little or ambiguous evidence ({best} {top:g} vs next {second:g})"
        return "unknown", 0.0, evidence[best] + [reason]

    total = sum(score.values())
    return best, round(top / total, 2), evidence[best]
