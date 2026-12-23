import streamlit as st

from modules.context_builder import build_dataset_context
from modules.groq_client import generate_narrative
from modules.workspace import page

data = page("AI report", "Generate a written brief from the quality checks, column summaries and latest benchmark.")
api_key = st.text_input(
    "Groq API key", type="password", value=st.session_state.get("groq_api_key_saved", ""),
    key="groq_key_input",
)
st.session_state["groq_api_key_saved"] = api_key.strip()
st.caption("The key stays in this session. Generating a report sends dataset summaries and column names to Groq.")

if st.button("Generate report", type="primary", disabled=not api_key.strip()):
    with st.spinner("Writing the report…"):
        try:
            context = build_dataset_context(data, st.session_state.get("train_result"))
            report, model = generate_narrative(api_key.strip(), context)
            st.session_state["ai_narrative"] = (report, model)
        except Exception:
            st.error("Groq couldn’t generate a report. Check the API key and try again.")
if "ai_narrative" in st.session_state:
    with st.container(border=True):
        st.subheader("Dataset brief")
        report, model = st.session_state["ai_narrative"]
        st.caption(f"Generated with {model} via Groq")
        st.markdown(report)
