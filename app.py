import hashlib
import os

import streamlit as st

from beta_run import check_input
from pipeline import revalidate, run
from shape_legend import LEGEND, NOTATION_NAMES

UPLOAD_DIR = "uploads"
OUT_DIR = "out"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="Diagram Reader (beta)", layout="centered")
st.title("Diagram Reader")
st.caption("Beta. Upload a photo or scan of a flowchart or ER diagram to see its type, its structure and possible errors.")

with st.expander("Photo tips for the best result"):
    st.markdown(
        "- Photograph or scan straight above the page, in good light.\n"
        "- Use a dark pen on plain white paper, with no shadows.\n"
        "- Send the original file, not a WhatsApp copy."
    )


@st.cache_data(show_spinner=False)
def analyse(path):
    """Run the pipeline once per file. Cached so changing the dropdown does not reprocess the image."""
    return run(path, OUT_DIR)


# ---------- 1. Provide the diagram ----------
st.subheader("1. Provide the diagram")
tab_cam, tab_file = st.tabs(["Take a photo", "Choose from gallery"])
with tab_cam:
    cam = st.camera_input("Photograph the diagram")
with tab_file:
    upl = st.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"])

source = cam if cam is not None else upl
if source is None:
    st.info("Add a photo to start.")
    st.stop()

data = source.getvalue()
ext = ".png" if cam is not None else os.path.splitext(upl.name)[1].lower()
digest = hashlib.sha1(data).hexdigest()[:12]
path = os.path.join(UPLOAD_DIR, f"upload_{digest}{ext}")
if not os.path.exists(path):
    with open(path, "wb") as f:
        f.write(data)

problems = check_input(path)
if problems:
    st.error("This file cannot be processed:")
    for p in problems:
        st.write(f"- {p}")
    st.stop()

# ---------- 2. Result ----------
st.subheader("2. Result")
try:
    with st.spinner("Reading the diagram..."):
        result = analyse(path)
except Exception as e:
    st.error(f"The diagram could not be processed: {e}")
    st.stop()

base = os.path.splitext(os.path.basename(path))[0]
shapes = result["shapes"]

if not shapes:
    st.error("NOT USABLE: no shapes were detected. Try a clearer photo with darker lines.")
    st.stop()
st.success(f"Found {len(shapes)} shapes.")

# Diagram type
st.markdown("**Diagram type**")
options = list(NOTATION_NAMES.keys())
detected = result["diagram_type"]
default = options.index(detected) if detected in options else 0
notation = st.selectbox(
    "Detected automatically. Change it if this is wrong.",
    options, index=default, format_func=lambda k: NOTATION_NAMES[k])
legend = LEGEND[notation]
if notation != detected:
    # The person corrected the type: check the same diagram against the rules of that notation.
    result = revalidate(result, notation)

# Shapes used
counts = {}
for s in shapes:
    counts[s["shape_type"]] = counts.get(s["shape_type"], 0) + 1

st.markdown("**Shapes used**")
st.table([
    {"Shape": k, "Count": v, "Meaning": legend.get(k, ("Unknown", ""))[0]}
    for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
])
st.write(f"Total shapes: **{sum(counts.values())}**")

# Diagram type evidence
with st.expander("Why this diagram type?"):
    st.write(f"Confidence score: {result['diagram_type_confidence']} (heuristic, not a probability)")
    for line in result["diagram_type_evidence"]:
        st.write(f"- {line}")

# ---------- 3. Recognised structure ----------
st.subheader("3. Recognised structure")
final = result["final_graph"]
st.caption("Shapes and connections as they were drawn. Shapes and connectors with an error are red. "
           "Lines without an arrowhead are drawn without direction.")
st.graphviz_chart(result["dot"])

with st.expander(f"Nodes ({len(final['nodes'])}) and connections ({len(final['edges'])})"):
    st.markdown("**Nodes**")
    st.table([{"ID": n["id"], "Shape": n["shape_type"], "Meaning": n["role"],
               "Label": n["label"], "OCR text": n["raw_label"]} for n in final["nodes"]])
    st.markdown("**Connections**")
    st.table([{"ID": e["id"], "From": e["source"] or "-", "To": e["target"] or "-",
               "Direction": "confirmed" if e["directed"] else "not confirmed",
               "Label": e["label"]} for e in final["edges"]])

# Optional check image
overlay = os.path.join(OUT_DIR, base + "_overlay.png")
if os.path.exists(overlay) and st.checkbox("Show detected shapes on the image"):
    st.image(overlay, caption="Green boxes mark the detected shapes, red dots the connectors.")

# ---------- 4. Check against the notation rules ----------
st.subheader("4. Check against the notation rules")
st.caption("The diagram is not changed. These are only hints about possible problems.")
by_sev = {"error": [], "warning": [], "info": []}
for w in final["validation_warnings"]:
    by_sev.setdefault(w["severity"], []).append(w)

if not by_sev["error"] and not by_sev["warning"]:
    st.success("No rule violations found.")
for w in by_sev["error"]:
    st.error(f"{w['message']}" + (f" ({w['element']})" if w["element"] else ""))
for w in by_sev["warning"]:
    st.warning(f"{w['message']}" + (f" ({w['element']})" if w["element"] else ""))
if by_sev["info"]:
    with st.expander(f"Notes ({len(by_sev['info'])})"):
        for w in by_sev["info"]:
            st.write(f"- {w['message']}" + (f" ({w['element']})" if w["element"] else ""))

# ---------- 5. Downloads ----------
st.subheader("5. Downloads")
col1, col2, col3 = st.columns(3)
for col, suffix, name, mime in [
    (col1, "_graph.json", "Final graph (JSON)", "application/json"),
    (col2, ".graphml", "Graph (GraphML)", "application/xml"),
    (col3, ".json", "Full result (JSON)", "application/json"),
]:
    p = os.path.join(OUT_DIR, base + suffix)
    if os.path.exists(p):
        with open(p, "rb") as f:
            col.download_button(name, f.read(), file_name=base + suffix, mime=mime)

st.info("Everything is detected automatically. Check the result against the drawing before using it.")
