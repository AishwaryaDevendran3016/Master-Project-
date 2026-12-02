import hashlib
import os

import streamlit as st

from beta_run import check_input
from pipeline import run
from shape_legend import LEGEND, NOTATION_NAMES

UPLOAD_DIR = "uploads"
OUT_DIR = "out"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="Diagram Reader (beta)", layout="centered")
st.title("Diagram Reader")
st.caption("Beta. Upload a photo or scan of a flowchart or ER diagram to see its type and the shapes used.")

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

# Optional check image
overlay = os.path.join(OUT_DIR, base + "_overlay.png")
if os.path.exists(overlay) and st.checkbox("Show detected shapes on the image"):
    st.image(overlay, caption="Green boxes mark the detected shapes.")

# Team output
json_path = os.path.join(OUT_DIR, base + ".json")
if os.path.exists(json_path):
    with open(json_path, "rb") as f:
        st.download_button("Download full result (JSON, for the team)", f.read(),
                           file_name=base + ".json", mime="application/json")
st.caption("The JSON also contains the text read inside the shapes and the connections.")

st.info("Shape types are detected automatically. Check them against the diagram before using the result.")

# Warnings, grouped by type
with st.expander(f"Warnings ({len(result['issues'])})"):
    if not result["issues"]:
        st.write("No warnings.")
    else:
        groups = {}
        for i in result["issues"]:
            groups.setdefault(i["code"], []).append(i)
        for code, items in groups.items():
            st.markdown(f"**{code}**: {len(items)}")
            for i in items[:5]:
                st.write(f"- {i['message']} {i['location'] or ''}")
            if len(items) > 5:
                st.write(f"- ...and {len(items) - 5} more (see the JSON download)")
