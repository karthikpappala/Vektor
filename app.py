"""Entry point for the Vektor tabular data workspace."""
from pathlib import Path

import streamlit as st

from modules.workspace import clear_dataset

st.set_page_config(page_title="Vektor", page_icon="V", layout="wide", initial_sidebar_state="auto")
css = Path(__file__).with_name("styles").joinpath("main.css").read_text(encoding="utf-8")
st.html(f"<style>{css}</style>")

navigation_groups = {
    "Workspace": [
        st.Page("pages/Overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/1_EDA.py", title="Data explorer", icon=":material/monitoring:", url_path="explore"),
        st.Page("pages/2_ML_Readiness.py", title="Data readiness", icon=":material/checklist:", url_path="readiness"),
    ],
    "Models & insights": [
        st.Page("pages/3_Baseline_Models.py", title="Model benchmark", icon=":material/model_training:", url_path="benchmark"),
        st.Page("pages/4_AI_Narrative.py", title="AI report", icon=":material/summarize:", url_path="report"),
        st.Page("pages/5_Chat.py", title="Ask the data", icon=":material/chat:", url_path="ask"),
        st.Page("pages/Processing_Script.py", title="Export pipeline", icon=":material/code:", url_path="export"),
    ],
}
active_page = st.navigation(navigation_groups, position="hidden")
with st.sidebar:
    st.html('<div class="vektor-brand"><span class="vektor-mark" aria-hidden="true">V</span>Vektor</div>')
    st.divider()
    for section, links in navigation_groups.items():
        st.caption(section)
        for link in links:
            st.page_link(link)
    if "dataset_name" in st.session_state:
        st.divider()
        st.caption("Active dataset")
        st.text(st.session_state["dataset_name"])
        st.button("Close dataset", on_click=clear_dataset, width="stretch")
active_page.run()
