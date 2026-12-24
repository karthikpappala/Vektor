"""Shared Streamlit dataset lifecycle and page layout."""
import hashlib

import streamlit as st

from modules.datasets import SAMPLE_NAME, load_dataset, profile_dataset, sample_dataset

DATASET_KEYS = ("dataset_id", "dataset_name", "vektor_data", "train_result",
                "ai_narrative", "chat_history", "computed_evidence")


def reset_dataset():
    for key in list(st.session_state):
        if key in DATASET_KEYS or key.startswith("dataset_widget_"):
            st.session_state.pop(key, None)


def clear_dataset():
    reset_dataset()
    st.session_state.pop("load_sample", None)
    st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1


def start_sample():
    clear_dataset()
    st.session_state["load_sample"] = True


def open_dataset(upload):
    use_sample = st.session_state.pop("load_sample", False)
    if upload is None and not use_sample:
        return
    if use_sample:
        identity, name = "sample-v1", SAMPLE_NAME
    else:
        identity = (upload.name, hashlib.sha256(upload.getbuffer()).hexdigest())
        name = upload.name
    if identity == st.session_state.get("dataset_id"):
        return
    with st.spinner("Preparing the workspace…"):
        frame = sample_dataset() if use_sample else load_dataset(upload.getbuffer(), name)
        profile = profile_dataset(frame)
    reset_dataset()
    st.session_state.update(dataset_id=identity, dataset_name=name, vektor_data=profile)
    st.rerun()


def page(title, description):
    st.title(title)
    st.write(description)
    if "vektor_data" not in st.session_state:
        st.info("Open a dataset in Overview to use this page.")
        st.page_link("pages/Overview.py", label="Open Overview", icon=":material/arrow_back:")
        st.stop()
    st.caption(st.session_state["dataset_name"])
    return st.session_state["vektor_data"]


def dataset_widget(name):
    # Include the active identity so replaced inputs never inherit old values.
    return f"dataset_widget_{st.session_state['dataset_id']}_{name}"
