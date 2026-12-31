"""Stage 8: check the recognised diagram against the rules of its notation.

The validator never changes the diagram. It only reports issues, each with a machine-readable
code, a severity, a human-readable message and the ID of the element concerned.

Severities
    error    the diagram breaks a rule of its notation (for example, a decision with one branch)
    warning  something is probably wrong or could not be recognised reliably
    info     worth a look, but often harmless

Rules are grouped:
    general      apply to every diagram (connectivity, labels, unknown shapes)
    flow         flowcharts and UML activity diagrams (start, end, decisions, dead ends)
    er           Chen ER diagrams (attributes, relationships, entity links)

Connectors whose direction could not be confirmed (no arrowhead found) are treated as possibly
going both ways in the flow rules. This avoids false alarms caused by a missed arrowhead.
"""
import networkx as nx

from schemas import Issue

FLOW_TYPES = ("flowchart", "uml_activity")

# Codes that depend on OCR quality rather than on diagram structure.
TEXT_CODES = {"missing_label", "uncertain_label", "possible_duplicate"}


def _issue(code, severity, message, location=None):
    return Issue(code=code, message=message, location=location, severity=severity)


# ---------------------------------------------------------------- general rules

def _general_rules(shapes, linked, all_edges, texts):
    issues = []
    ids = [s.shape_id for s in shapes]

    # Connectivity (direction does not matter here)
    U = nx.Graph()
    U.add_nodes_from(ids)
    U.add_edges_from((e.source, e.target) for e in linked)
    isolated = [n for n in ids if U.degree(n) == 0]
    for n in isolated:
        issues.append(_issue("isolated_node", "error", "shape is not connected to anything", n))
    parts = [p for p in nx.connected_components(U) if len(p) > 1]
    if len(parts) > 1:
        issues.append(_issue("disconnected", "error",
                             f"diagram splits into {len(parts)} separate groups of connected shapes"))

    # Connectors that do not join two different shapes
    for e in all_edges:
        if e.source is None or e.target is None:
            issues.append(_issue("dangling_edge", "error", f"connector {e.edge_id} has an end that touches no shape", e.edge_id))
        elif e.source == e.target:
            issues.append(_issue("self_loop", "warning", f"connector {e.edge_id} starts and ends at the same shape", e.edge_id))

    # Shapes that could not be classified
    for s in shapes:
        if s.shape_type == "unknown":
            issues.append(_issue("unknown_shape", "warning", "shape could not be classified", s.shape_id))

    # Labels (depend on OCR)
    text_by_id = {t.shape_id: t for t in texts if t.kind == "node_label"}
    for s in shapes:
        t = text_by_id.get(s.shape_id)
        if t is None or not t.normalised_text.strip():
            issues.append(_issue("missing_label", "warning", "shape has no readable label", s.shape_id))
        elif t.confidence < 0.5:
            issues.append(_issue("uncertain_label", "info",
                                 f"label '{t.raw_text}' was read with low confidence ({t.confidence})", s.shape_id))
    seen = {}
    for sid, t in text_by_id.items():
        key = t.normalised_text.strip().lower()
        if key:
            if key in seen:
                issues.append(_issue("possible_duplicate", "info",
                                     f"'{t.normalised_text}' appears in {seen[key]} and {sid}; same concept?", sid))
            seen.setdefault(key, sid)
    return issues


# ---------------------------------------------------------------- flow rules

def _flow_rules(shapes, linked):
    issues = []
    kind = {s.shape_id: s.shape_type for s in shapes}
    ins = {n: 0 for n in kind}       # confirmed incoming arrows + unconfirmed connectors
    outs = {n: 0 for n in kind}
    for e in linked:
        if e.has_arrowhead:
            outs[e.source] += 1
            ins[e.target] += 1
        else:                         # direction unknown: could be either way
            for n in (e.source, e.target):
                ins[n] += 1
                outs[n] += 1
    connected = [n for n in kind if ins[n] + outs[n] > 0]
    if not connected:
        return issues

    starts = [n for n in connected if ins[n] == 0]
    ends = [n for n in connected if outs[n] == 0]
    if not starts:
        issues.append(_issue("no_start", "error",
                             "no shape without incoming arrows, so the flow has no start"))
    if not ends:
        issues.append(_issue("no_end", "error",
                             "no shape without outgoing arrows, so the flow has no end"))

    for n in connected:
        t = kind[n]
        if t == "diamond":
            if outs[n] < 2:
                issues.append(_issue("decision_branches", "error",
                                     f"decision has {outs[n]} outgoing branch(es); expected at least 2", n))
            if ins[n] == 0:
                issues.append(_issue("decision_no_input", "error", "decision has no incoming arrow", n))
        elif t != "ellipse":
            # A process box should be passed through: something leads in and something leads out.
            if outs[n] == 0:
                issues.append(_issue("dead_end", "warning",
                                     "flow stops at a process box; flows should end at a terminator (ellipse)", n))
            if ins[n] == 0:
                issues.append(_issue("unreachable", "warning",
                                     "process box has no incoming arrow; flows should begin at a terminator (ellipse)", n))
        else:
            if ins[n] > 0 and outs[n] > 0 and kind[n] == "ellipse":
                issues.append(_issue("terminator_in_middle", "info",
                                     "ellipse (start/end symbol) has both incoming and outgoing arrows", n))
    return issues


# ---------------------------------------------------------------- ER rules

def _er_rules(shapes, linked):
    issues = []
    kind = {s.shape_id: s.shape_type for s in shapes}
    nbrs = {n: [] for n in kind}
    for e in linked:
        nbrs[e.source].append(e.target)
        nbrs[e.target].append(e.source)

    for n, t in kind.items():
        nb = nbrs[n]
        if t == "ellipse" and nb:                  # attribute (isolated ones are reported already)
            owners = [m for m in nb if kind[m] in ("rectangle", "diamond")]
            if len(nb) != 1 or len(owners) != 1:
                issues.append(_issue("attribute_link", "error",
                                     f"attribute should belong to exactly one entity or relationship; "
                                     f"it is connected to {len(nb)} shape(s)", n))
        elif t == "diamond" and nb:                # relationship
            entities = [m for m in nb if kind[m] == "rectangle"]
            if len(entities) < 2:
                issues.append(_issue("relationship_entities", "error",
                                     f"relationship connects {len(entities)} entity(ies); expected at least 2", n))
        elif t == "rectangle":                     # entity
            for m in nb:
                if kind[m] == "rectangle" and n < m:
                    issues.append(_issue("direct_entity_link", "error",
                                         f"entities {n} and {m} are linked directly; Chen notation links "
                                         f"entities through a relationship (diamond)", n))
    if any(e.has_arrowhead for e in linked):
        issues.append(_issue("arrow_in_er", "info",
                             "some connectors look like arrows; Chen ER diagrams normally use plain lines"))
    return issues


# ---------------------------------------------------------------- entry point

def validate(G, shapes, edges, texts, diagram_type):
    """Return a list of Issue objects.

    `edges` may include connectors that are not linked to two different shapes; they are reported
    as dangling or self-loops and otherwise ignored. `G` is kept for compatibility and not needed.
    """
    if not shapes:
        return [_issue("no_nodes", "error", "no shapes detected; check image quality and thresholds")]

    linked = [e for e in edges if e.source is not None and e.target is not None and e.source != e.target]
    issues = _general_rules(shapes, linked, edges, texts)
    if diagram_type in FLOW_TYPES:
        issues += _flow_rules(shapes, linked)
    elif diagram_type == "er_diagram":
        issues += _er_rules(shapes, linked)
    else:
        issues.append(_issue("type_unknown", "info",
                             "diagram type unknown, so notation-specific rules were not checked"))
    return issues
