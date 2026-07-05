"""
app.py
------
Streamlit front-end for the existing face clustering pipeline.

This file does NOT reimplement any backend logic. It imports and
calls `run_pipeline` directly from main.py, exactly like running
`python main.py --input ... --output ... --eps ...` from the
terminal would - just with a UI wrapped around it, and the results
(report.json + output folders) rendered inline.

Run with:
    streamlit run app.py
"""

import json
import os

import streamlit as st
from PIL import Image

from main import run_pipeline  # <-- the existing backend, untouched

st.set_page_config(page_title="Person Identification & Clustering", layout="wide")

st.title("Person Identification & Clustering")

# ---------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------
col1, col2, col3 = st.columns(3)
with col1:
    input_dir = st.text_input("Input Folder", value="data/raw")
with col2:
    output_dir = st.text_input("Output Folder", value="output")
with col3:
    eps = st.number_input("EPS Value", value=0.35, step=0.01, format="%.2f")

run_clicked = st.button("Run Clustering", type="primary")

# ---------------------------------------------------------------
# Run the existing pipeline (unchanged) and remember we've run it,
# so results stay visible across reruns/widget interactions.
# ---------------------------------------------------------------
if run_clicked:
    if not os.path.isdir(input_dir):
        st.error(f"Input folder not found: {input_dir}")
    else:
        with st.spinner("Running detection, embedding, and clustering..."):
            run_pipeline(input_dir, output_dir, eps, min_samples=1)
        st.session_state["last_output_dir"] = output_dir
        st.success("Clustering completed successfully.")

# ---------------------------------------------------------------
# Display results (reads whatever main.py already wrote to disk -
# report.json and the person_X / unclustered folders)
# ---------------------------------------------------------------
result_dir = st.session_state.get("last_output_dir", output_dir)
report_path = os.path.join(result_dir, "report.json")

if os.path.exists(report_path):
    with open(report_path) as f:
        report = json.load(f)

    clusters = {}
    for entry in report:
        clusters.setdefault(entry["cluster"], []).append(entry)

    n_identities = len([c for c in clusters if c != "unclustered"])
    st.markdown(f"### Number of identities detected: **{n_identities}**")

    st.divider()

    # One section per cluster, images shown in Streamlit columns
    for cluster_name in sorted(clusters.keys()):
        items = clusters[cluster_name]
        display_name = (
            cluster_name.replace("_", " ").title()
            if cluster_name != "unclustered"
            else "Unclustered"
        )
        st.subheader(display_name)

        cols = st.columns(len(items)) if items else []
        for col, entry in zip(cols, items):
            img_path = os.path.join(result_dir, cluster_name, entry["file"])
            with col:
                if os.path.exists(img_path):
                    st.image(Image.open(img_path), use_container_width=True)
                st.caption(f"{entry['file']}  \nConfidence: {entry['confidence']}%")

        st.markdown("---")

    # Full report as a table
    st.subheader("Report")
    st.dataframe(
        [{"Image": e["file"], "Cluster": e["cluster"], "Confidence": e["confidence"]}
         for e in report],
        use_container_width=True,
        hide_index=True,
    )

    # Download button for the raw report.json
    with open(report_path, "rb") as f:
        st.download_button(
            "Download report.json",
            data=f,
            file_name="report.json",
            mime="application/json",
        )
else:
    st.info("Run clustering to see results here.")
