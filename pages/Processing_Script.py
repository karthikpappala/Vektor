import shlex

import streamlit as st

from modules.datasets import SAMPLE_TARGET
from modules.script_generator import generate_preprocessing_script
from modules.workspace import page

data = page("Export pipeline", "Download a standalone Python template that fits preprocessing on the training rows.")
result = st.session_state.get("train_result")
sample = st.session_state["dataset_id"] == "sample-v1"
filename = "vektor_sample.csv" if sample else st.session_state["dataset_name"]
target = result["target"] if result else SAMPLE_TARGET if sample else ""
classification = result["task"] == "classification" if result else sample
excluded = set(data["id_cols"])
if result:
    excluded.update(result["settings"][2])
    excluded.update(result["leaky_cols"])
script = generate_preprocessing_script(filename, target, sorted(excluded.difference([target])))

with st.container(border=True):
    st.subheader("Python template")
    st.write("Includes a train/holdout split, median imputation, scaling and bounded one-hot encoding.")
    st.download_button("Download preprocessing.py", script, "preprocessing.py", "text/x-python", type="primary")
    if sample:
        st.download_button("Download sample CSV", data["df"].to_csv(index=False), filename, "text/csv")
    st.caption("Place the dataset next to the script, then run:")
    command = "python preprocessing.py"
    if not target:
        command += " --target " + shlex.quote("your target column")
    if classification:
        command += " --classification"
    st.code(command, language="bash")
with st.expander("Preview preprocessing.py"):
    st.code(script, language="python", line_numbers=True)
