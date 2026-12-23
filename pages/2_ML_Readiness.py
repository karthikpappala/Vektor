import pandas as pd
import streamlit as st

from modules.workspace import page

data = page("Data readiness", "Review the preparation steps Vektor identified for this dataset.")
left, right = st.columns([1, 2], gap="medium")
with left:
    st.metric("Readiness score", f"{data['ml_score']} / 100")
    st.caption(data["ml_verdict"])
with right, st.container(border=True):
    st.subheader("Suggested problem type")
    st.markdown(f"**{data['problem_type']}**")
    st.write(data["problem_reason"])
    st.caption("Choose the target and task explicitly when you run a benchmark.")

checks, scores = st.tabs(["Preparation checklist", "Score breakdown"])
with checks:
    table = pd.DataFrame(
        [(priority.title(), title, detail) for priority, _, title, detail in data["prep_steps"]],
        columns=["Priority", "Check", "Action"],
    )
    st.dataframe(table, width="stretch", hide_index=True)
with scores:
    for label, value in data["score_breakdown"].items():
        st.progress(value, text=f"{label} · {value}/100")
    if data["feat_importance"]:
        st.subheader("Column variability")
        st.caption("Relative variance and category diversity. Use these values to guide exploration.")
        activity = pd.DataFrame(data["feat_importance"], columns=["Column", "Relative score"])
        st.bar_chart(activity, x="Relative score", y="Column", horizontal=True, color="#196b52", height=320)
