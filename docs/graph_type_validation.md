# Graph reconstruction, diagram type and validation (stages 6–9)

Owner: Miriam Melamed. This document describes the modules for graph reconstruction (s6),
diagram type identification (s7), validation (s8) and the final graph export (s9), how they were
evaluated, and their limitations. It builds on the first full pipeline version by Aishwarya
(commit `9529818`).

## Files

| File | Stage | What it does |
|---|---|---|
| `s6_graph.py` | 6 | Joins line pieces into connectors, links them to shapes, finds arrow direction, recovers connectors the line detector missed |
| `s7_diagram_type.py` | 7 | Decides flowchart / UML activity / ER diagram from structure, connectors and keywords |
| `s8_validate.py` | 8 | Checks the diagram against the rules of its notation; reports issues, never changes the diagram |
| `s9_export.py` | 9 | Final graph in the agreed team format; GraphML and Graphviz DOT export |
| `make_validation_set.py` | – | Generates valid and deliberately broken diagrams with labelled defects |
| `evaluate_validation.py` | – | Measures the validator on such a set |
| `app.py` | demo | Shows the recognised graph, the rule check, and downloads |

## How to run

```bash
python pipeline.py image.png out/              # one image -> out/<name>.json, _graph.json, .graphml, .dot
python make_dataset.py 30 30                    # shape/edge/type dataset (Aishwarya)
python run_dataset.py dataset/test              # shape, OCR, edge and type metrics
python make_validation_set.py 6                 # validator tuning set  -> dataset/validation/
python make_validation_set.py 10 validation_test  # validator test set -> dataset/validation_test/
python evaluate_validation.py dataset/validation_test
streamlit run app.py                            # demo
```

## Final graph (interface to the team)

`out/<name>_graph.json`, schema version 0.2.0:

```json
{
  "schema_version": "0.2.0",
  "diagram_type": "flowchart",
  "diagram_type_confidence": 0.7,
  "nodes": [{"id": "S001", "shape_type": "ellipse", "role": "Start or end",
             "label": "Start", "raw_label": "Start", "label_confidence": 0.66,
             "bbox": [434, 432, 274, 102], "confidence": 0.8}],
  "edges": [{"id": "E001", "source": "S001", "target": "S002", "directed": true,
             "label": "", "confidence": 0.8}],
  "validation_warnings": [{"code": "decision_branches", "severity": "error",
             "message": "decision has 1 outgoing branch(es); expected at least 2", "element": "S003"}]
}
```

`directed` is true only when an arrowhead was actually found. ER edges are always undirected.
The full pipeline result (`out/<name>.json`) is unchanged for existing tools and additionally contains
`final_graph`, `dot` and `unlinked_edges`. `Issue` has a new field `severity` (`error`, `warning`, `info`).

## Method

### Stage 6: arrow direction
The first version decided direction by comparing the amount of ink around both line ends. Node
outlines and nearby text also add ink there, so directions were often reversed. The new method looks
at the stroke **across** the line axis near each end. An open arrowhead (a "V") puts ink on **both**
sides of the shaft; a label next to a line is usually on one side only. The score of an end is the
smaller of the two side extents, measured within 20 px behind and 15 px past the detected line end,
skipping points on a node outline. An end is an arrowhead if its score is at least 5 px and 1.5 times
the score of the other end. Otherwise the direction is reported as **not confirmed**, not guessed.

### Stage 6: connectors missed by the line detector
Stage 3 keeps only straight line pieces whose both ends are near a shape. This loses dangling
connectors and some long connectors that the Hough transform breaks into pieces. After erasing all
shapes (plus 14 px for the outline), stage 6 inspects the remaining ink: a long (≥ 60 px), thin
(length/width ≥ 4) component that touches two unlinked shapes becomes an edge; one that touches one
shape or none becomes a dangling connector that the validator reports.

### Stage 7: diagram type
A transparent points system. Every rule that fires adds points and writes a reason, which the demo
shows ("Why this diagram type?").

| Evidence | Flowchart | UML activity | ER |
|---|---|---|---|
| ≥ 50 % of connectors have arrowheads | +3 | +3 | |
| ≤ 20 % of connectors have arrowheads | | | +4 |
| ellipse attached to exactly one rectangle by a plain line (attribute) | | | +1 each, max 3 |
| diamond joining rectangles by plain lines (relationship) | | | +2 |
| diamond with ≥ 1 input and ≥ 2 output arrows (decision) | +2 | +1 | |
| ellipse at the start or end of the arrow chain (terminator) | +1 | | |
| mostly rounded boxes | | +3 | |
| mostly plain rectangles | +1 | | |
| keywords (yes/no/start/end; fork/join; PK/FK) | +1 | +2 | +2 |
| cardinality labels (1, N, 0..*) on connectors | | | +3 |

The winner needs at least 3 points and a lead of at least 2; otherwise the type is `unknown`.
"Start"/"End" written inside a shape counts for flowcharts (ISO 5807 terminators), not for UML,
because UML activity diagrams mark the initial node with an unlabelled black dot. Structure carries
most of the weight because OCR is currently unreliable: with all text removed, the type was still
correct on 30/30 tuning images.

### Stage 8: rules

| Group | Code | Severity | Rule |
|---|---|---|---|
| general | `isolated_node` | error | a shape with no connector |
| general | `disconnected` | error | the diagram splits into several connected groups |
| general | `dangling_edge` | error | a connector with an end that touches no shape |
| general | `self_loop` | warning | a connector that starts and ends at the same shape |
| general | `unknown_shape` | warning | shape type not recognised |
| general | `missing_label` / `uncertain_label` / `possible_duplicate` | warning / info / info | depend on OCR |
| flow | `no_start` / `no_end` | error | no shape without incoming / outgoing arrows |
| flow | `decision_branches` | error | a decision with fewer than 2 outgoing branches |
| flow | `decision_no_input` | error | a decision with no incoming arrow |
| flow | `dead_end` | warning | the flow stops at a process box instead of a terminator |
| flow | `unreachable` | warning | a process box with no incoming arrow |
| flow | `terminator_in_middle` | info | an ellipse with both incoming and outgoing arrows |
| ER | `attribute_link` | error | an attribute not attached to exactly one entity or relationship |
| ER | `relationship_entities` | error | a relationship linked to fewer than 2 entities |
| ER | `direct_entity_link` | error | two entities linked without a relationship |
| ER | `arrow_in_er` | info | arrows in a Chen ER diagram |
| – | `type_unknown` | info | type unknown, notation rules not checked |

A connector with an unconfirmed direction is treated as possibly going both ways in the flow
rules, so a missed arrowhead does not cause a false `no_start` or `decision_branches`.
If the user corrects the diagram type in the demo, only stages 8 and 9 are run again (`pipeline.revalidate`).

## Evaluation

All numbers come from synthetic diagrams (`make_dataset.py`, `make_validation_set.py`). Thresholds
were tuned only on `dataset/tuning` and `dataset/validation`. The test sets below were generated
with different random seeds and run once.

### Graph and type (`dataset/test`, 30 images, 15 flowcharts + 15 ER)

| Metric | Before (`9529818`) | After |
|---|---|---|
| Edge F1, flowcharts (directed) | 0.659 | **1.000** |
| Edge F1, ER (undirected) | 0.978 | **1.000** |
| Diagram type accuracy, flowcharts | 0.40 | **1.00** |
| Diagram type accuracy, ER | 0.00 | **1.00** |
| Shape F1 / OCR CER (stages 3–4, unchanged) | 1.000 / 1.045 | 1.000 / 1.045 |

### Validator (`dataset/validation_test`, 100 images: 20 valid, 80 with one defect each)

| Defect | Expected code | Before | After |
|---|---|---|---|
| flowchart: decision branch missing | `decision_branches` | 7/10 | **10/10** |
| flowchart: End missing | `dead_end` or `decision_branches` | 5/10 | **9/10** |
| flowchart: Start missing | `unreachable` or `decision_no_input` | 0/10 | **10/10** |
| flowchart: arrow in the chain missing | `disconnected` | 10/10 | **10/10** |
| flowchart: arrow into empty space | `dangling_edge` | 0/10 | **10/10** |
| ER: attribute not attached | `isolated_node` | 0/10 | **10/10** |
| ER: relationship with one entity | `relationship_entities` | 0/10 | **10/10** |
| ER: entities linked directly | `direct_entity_link` | 0/10 | **10/10** |
| Valid diagrams with a false alarm | – | 6/20 | **1/20** |
| Diagram level "invalid": precision / recall | – | 0.897 / 0.650 | **0.988 / 0.988** |

Note on fairness: the first version had no ER rules and no dangling detection, so those rows
measure added features, not a tuned threshold. Rows that existed before (`decision_branches`,
`disconnected`, false alarms) are the direct comparison.

### Error analysis (test sets)
- **False dangling connector (1 valid ER diagram).** The line detector returned two pieces of the
  same attribute line; one piece was linked, the other had a free end and was reported as dangling.
- **Missed missing End (1 flowchart).** The decision was the last step. A duplicated line piece made
  the decision appear to have two outgoing arrows to the same shape, so `decision_branches` did not fire.
- Both come from duplicated line pieces. A fix would merge pieces that lie on the same connector
  before linking (planned next step, to be measured on the tuning set only).

## First test on real hand-drawn photos (21 Dec 2026)

11 photos drawn by Miriam from the templates in `groundtruth/real/` (`make_sheet.py` draws the
templates and writes the ground truth; bounding boxes are still `null` and must be annotated).
Photos: `data/real_photos/` (own drawings, free to use in this project).

Result: **no diagram was recognised correctly.** The cause is upstream of stages 6–9:

- **Stage 2 (preprocessing) works:** lines are clean after binarisation.
- **Stage 3 (shapes) finds almost no shapes.** It looks for *closed* outlines (holes). Hand-drawn
  boxes almost always have small gaps at the corners, so e.g. in `E01.jpg` the entities Customer and
  Order are not found at all. Instead, holes inside letters (o, a, d) and the printed notebook icon
  are reported as shapes.
- A simple morphological closing (kernels 9–27 px) does not fix it: it closes letters too and
  creates more false shapes.
- Without shapes, stages 6–8 have nothing to connect, so the type is wrong and almost every shape is
  reported as `isolated_node`.

Other observations: some boxes were drawn as parallelograms or with a wavy edge (in ISO 5807 these
are input/output and document symbols); dotted notebook paper, ring binding, a printed corner icon,
shadows, and `E02.jpg` is rotated by 90°. These belong in a "hard" subset; a "clean" subset on plain
paper with closed rectangles is still needed.

### Stages 6–8 with annotated shapes ("oracle" input)

To measure stages 6–8 independently of stage 3, `evaluate_real_oracle.py` replaces shape detection
and OCR with the hand-annotated boxes and labels in `groundtruth/real/` (boxes in working-image
pixels). Line detection and stages 6–8 run unchanged. Split: tuning = F01, F05, F09, E01
(used to adjust stage 6); test = F02–F04, F06–F08, E02 (run once).

| Real photos, oracle shapes | Tuning (4) | Test (7) |
|---|---|---|
| Diagram type correct | 3/4 | 5/7 |
| Diagram type correct without any text | 2/4 | 4/7 |
| Edge F1 (mean) | 0.67 | 0.62 |
| Deliberate errors found | 1/1 | 2/3 |
| Valid diagrams with a false alarm | 3/3 | 4/4 |

Changes made on the tuning photos (stage 6): connectors whose both ends touch the same shape are
dropped as outline fragments (hand-drawn corners overshoot); leftover ink that runs into the image
border (page edge, margin line) or stays close to a shape's box is no longer reported as a dangling
connector. The synthetic results above are unchanged by this.

Error analysis:
- **Short arrows are lost (main cause of missing edges and false alarms).** On paper, arrows between
  shapes are short (often 20–60 px), shapes are slanted, and the rectangular boxes of neighbouring
  shapes overlap. The arrow then lies inside the boxes and is erased together with the shapes. The
  pipeline describes a shape only by its bounding box; stage 3 would need to provide the shape's
  outline (contour or polygon) so that stages 3 and 6 can erase exactly the shape and keep the arrow.
- **Missing edges cause most false alarms:** a lost arrow makes a valid flowchart look disconnected
  (`isolated_node`, `dead_end`, `no_start`).
- **Arrow direction** is sometimes reversed when a label ("Yes") or an outline corner sits next to
  the line end; the arrowheads on paper are also small and drawn in one stroke with the line.
- ER diagrams work much better (E01: all edges correct; E02: one of five missing), because their
  connectors are long and have no direction.
- Diagram type fails when too few connectors are found (F09, F06, E02 → `unknown`): the decision
  correctly says "not sure" instead of guessing.

### Digital hand-drawn sketches (22 Dec 2026)

8 further diagrams (E03–E07, and F01, F02, F05 drawn again) were drawn by hand with mouse/touch
in a paint program, not on paper: `data/digital_sketches/`, ground truth with annotated boxes in
`groundtruth/digital/`. Clean white background, thin 1–2 px strokes, no photo effects. Nothing was
tuned on this set; it was run once.

| Digital sketches, oracle shapes (8) | Result |
|---|---|
| Diagram type correct | 8/8 (also 8/8 without any text) |
| Edge F1 (mean) | 0.87 (ER 0.93, flowcharts 0.77) |
| Deliberate errors found | 4/4 (`isolated_node`, `relationship_entities`, `direct_entity_link`, `decision_branches`) |
| Valid diagrams with a false alarm | 3/4 |

Compared with the paper photos (test split: type 5/7, edge F1 0.62, errors 2/3), the same modules do
much better on clean strokes: the remaining gap on paper is caused mainly by the image (short
arrows, overlapping boxes, page artefacts), not by the graph, type or validation logic.

Remaining errors on the sketches: flowchart arrow directions are reversed in 3 cases (the
arrowheads are a few pixels wide and merge into the target shape's outline), and 3 short ER lines
that end inside an annotated box are lost; each lost edge then causes the false alarm on that
diagram (for example `no_start` or `isolated_node`).

In the full pipeline (with stage 3), shape detection also misses most shapes on these sketches
(for example the diamond and both ellipses in `E04.png`), although the strokes are clean and the
outlines almost closed.

### Full pipeline after the new stages 2–3 (27 Dec 2026)

Aishwarya's commit `8139a0a` (gap-tolerant shape detection, rotation fix) raised shape F1 on the real
photos to 0.94 (test split) and 0.99 (digital sketches). Stages 6–7 were then adjusted on the
tuning photos only:

- Arrowhead search grows with the pen width (thick markers draw larger heads); the minimum wing
  size is max(5 px, 0.65 × pen width).
- Two halves of a curved connector are joined; half-connectors next to a recovered full connector
  are dropped; leftover ink that touches no shape, runs into the page border, or curls (ring
  binding) is not reported as a dangling connector; leftover lines joining two shapes may be short.
- Diagram type uses structure that does not depend on arrowheads: box-to-box chains (flowchart),
  attributes and relationships (ER), diamonds with three or more lines (decision).

| Full pipeline (real images) | Paper photos, test (7) | Digital sketches (8) |
|---|---|---|
| Diagram type correct | 4/7 | 7/8 |
| Edge F1 (mean) | 0.81 | 0.95 |
| Deliberate errors found | 2/3 | 4/4 |
| Valid diagrams with a false alarm | 3/4 | 1/4 |

Synthetic results are unchanged: test set diagram_ok 1.0, validator 79/80 defects found with
1/20 false alarms. Remaining errors on paper: arrowheads that look like shape corners (so some
flowcharts stay "unknown"), and short arrows lost where the detected boxes touch.

Next steps: shape outlines instead of boxes from stage 3 (team decision, affects the shared schema);
then re-run `evaluate_real_oracle.py` and the full pipeline on all 16 photos.

## Limitations
- **Synthetic data only.** Straight lines, printed font, one diagram per image. Real handwriting
  (curved lines, filled arrowheads, crossing lines) has not been measured yet; a small set of real
  photos with ground truth is needed before the final report.
- **Arrowheads.** Tuned for open "V" heads. Filled triangles should also work (ink on both sides) but
  were not tested. Very small heads that merge into a node outline are reported as "not confirmed".
- **Loops enclose areas.** When connectors form a closed loop (for example a branch that joins the
  main flow again), stage 3 can detect the empty area inside the loop as an extra shape. Reported to
  stage 3; the validation set therefore ends the "No" branch at its own terminator.
- **UML activity diagrams** have rules and scoring, but no generated test data yet; their black-dot
  start node is not detected by stage 3 (it is filled, not a hole).
- **Label rules** depend on OCR quality and are not scored here.
- Confidence values are heuristic scores, not calibrated probabilities.
