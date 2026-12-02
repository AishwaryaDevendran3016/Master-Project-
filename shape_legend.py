"""Meaning of each shape per notation, plus a plain-language walk through the diagram.

Sources for the standard definitions:
- Flowchart symbols: ISO 5807
- Activity diagrams: UML 2.5 specification
- ER diagrams: Chen (1976) entity-relationship notation
The legend is built into this file. It is not a live web lookup.
"""

NOTATION_NAMES = {
    "flowchart": "Flowchart (ISO 5807)",
    "uml_activity": "UML activity diagram",
    "er_diagram": "ER diagram (Chen notation)",
}

LEGEND = {
    "flowchart": {
        "ellipse": ("Start or end", "Terminator: where the flow begins or ends."),
        "rectangle": ("Process", "An operation or action."),
        "rounded_rect": ("Process", "Usually treated as a process box."),
        "diamond": ("Decision", "A condition with one outgoing branch per answer, such as yes or no."),
        "unknown": ("Not classified", "The shape did not match a known symbol."),
    },
    "uml_activity": {
        "ellipse": ("Start or end node", "Initial node (start) or final node (end)."),
        "rounded_rect": ("Action", "A task performed in the activity."),
        "rectangle": ("Object or note", "Less common in activity diagrams."),
        "diamond": ("Decision or merge", "A branch point, or a point where branches join."),
        "unknown": ("Not classified", "The shape did not match a known symbol."),
    },
    "er_diagram": {
        "rectangle": ("Entity", "Something data is stored about, such as Customer."),
        "diamond": ("Relationship", "How two entities are linked, such as Customer places Order."),
        "ellipse": ("Attribute", "A property of an entity, such as name or price."),
        "rounded_rect": ("Not standard", "Rounded boxes are not used in Chen notation."),
        "unknown": ("Not classified", "The shape did not match a known symbol."),
    },
}


def describe_flow(result, notation):
    """Walk the graph from the start shape and describe each step in plain language."""
    legend = LEGEND.get(notation, {})
    shapes = {s["shape_id"]: s for s in result["shapes"]}
    if not shapes:
        return ["No shapes were detected, so there is nothing to describe."]

    labels = {t["shape_id"]: (t["normalised_text"] or t["raw_text"]).strip()
              for t in result["texts"] if t["kind"] == "node_label"}

    def describe(sid):
        meaning = legend.get(shapes[sid]["shape_type"], ("Unknown", ""))[0]
        text = labels.get(sid) or "text not read"
        return f'{meaning} "{text}"'

    outgoing, incoming = {}, {sid: 0 for sid in shapes}
    for e in result["edges"]:
        if e["source"] in shapes and e["target"] in shapes:
            outgoing.setdefault(e["source"], []).append(e)
            incoming[e["target"]] += 1

    lines = [f"Overall: {len(shapes)} shapes and {len(result['edges'])} connections."]
    starts = [sid for sid, n in incoming.items() if n == 0]
    if not starts:
        lines.append("No starting shape was found, so the order of the flow is unknown.")
        return lines

    current, seen, step = starts[0], set(), 1
    while current is not None and step <= 30:
        if current in seen:
            lines.append(f"{step}. Loops back to an earlier step.")
            break
        seen.add(current)
        lines.append(f"{step}. {describe(current)}")
        step += 1
        outs = outgoing.get(current, [])
        if not outs:
            break
        if len(outs) > 1:
            for e in outs:
                lines.append(f"   - branch '{e['label'] or 'no label'}' leads to: {describe(e['target'])}")
            lines.append("   (the walk stops at a branch point in this beta)")
            break
        e = outs[0]
        note = "" if e["has_arrowhead"] else " (direction not confirmed)"
        if e["label"]:
            lines.append(f"   - '{e['label']}'{note}")
        elif note:
            lines.append(f"   -{note}")
        current = e["target"]
    return lines
