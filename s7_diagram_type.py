import re
from collections import Counter

# Each keyword adds points to a notation. Weights are heuristic and should be tuned on the test set.
KEYWORDS = {
    "flowchart":    {"yes": 2, "no": 2, "if": 1, "else": 1},
    "uml_activity": {"start": 2, "end": 2, "fork": 2, "join": 2, "activity": 2},
    "er_diagram":   {"pk": 2, "fk": 2, "entity": 2, "attributes": 1},
}
CARDINALITY = {"1", "n", "m", "*", "0..1", "0..*", "1..*"}
MIN_SCORE = 3       # below this there is too little evidence
MIN_MARGIN = 1      # the winner must beat the runner-up by at least this much


def identify_diagram(shapes, texts, edges):
    counts = Counter(s.shape_type for s in shapes)
    words = Counter()
    for t in texts:
        for w in re.findall(r"[a-zA-Z]+", t.raw_text.lower()):
            words[w] += 1

    score = {"flowchart": 0.0, "uml_activity": 0.0, "er_diagram": 0.0}
    evidence = {k: [] for k in score}

    def add(notation, points, msg):
        score[notation] += points
        evidence[notation].append(msg)

    # Shape evidence
    if counts["diamond"] > 0:
        add("flowchart", 2, "decision diamonds present")
        add("uml_activity", 1, "decision diamonds present")
    if counts["rectangle"] > counts["rounded_rect"] + counts["ellipse"]:
        add("flowchart", 1, "mostly plain rectangles")
    if counts["rounded_rect"] > 0:
        add("uml_activity", 2, "rounded boxes (actions) present")
    if counts["ellipse"] > 0:
        add("uml_activity", 1, "ellipses present (possible start/end)")

    # Connector evidence
    arrows = sum(1 for e in edges if e.has_arrowhead)
    if arrows > 0:
        add("flowchart", 1, "directed arrows present")
        add("uml_activity", 1, "directed arrows present")
    if edges and arrows == 0:
        add("er_diagram", 1, "connectors without arrowheads")

    # Keyword evidence
    for notation, kw in KEYWORDS.items():
        for word, points in kw.items():
            if word in words:
                add(notation, points, f"keyword '{word}' found")

    # Cardinality labels on edges (1, N, 0..*) are typical for ER diagrams
    cards = sum(1 for e in edges if e.label.strip().lower() in CARDINALITY)
    if cards:
        add("er_diagram", 3, f"{cards} cardinality label(s) on edges")

    ranked = sorted(score.items(), key=lambda kv: kv[1], reverse=True)
    (best, top), (_, second) = ranked[0], ranked[1]
    if top < MIN_SCORE or top - second < MIN_MARGIN:
        return "unknown", 0.0, evidence[best] + ["too little or ambiguous evidence"]

    total = sum(score.values())
    return best, round(top / total, 2), evidence[best]
