import streamlit as st

from modules.context_builder import build_chat_system_prompt, build_dataset_context
from modules.data_questions import compute_summary
from modules.groq_client import chat_turn
from modules.workspace import dataset_widget, page

data = page("Ask the data", "Calculate a result from the active dataset, then ask AI to explain it.")
df = data["df"]
compute, chat = st.tabs(["Calculate", "AI chat"])
with compute:
    with st.container(border=True):
        options = ["Count rows"]
        if data["anal_num"]:
            options += ["Average", "Median", "Sum", "Minimum", "Maximum"]
        operation = st.selectbox("Operation", options, key=dataset_widget("operation"))
        value = None
        if operation != "Count rows":
            value = st.selectbox("Numeric column", data["anal_num"], key=dataset_widget("aggregate_value"))
        groups = [col for col in df if col != value and 2 <= data["unique"][col] <= 200]
        group = st.selectbox(
            "Group by", groups, index=None, placeholder="Entire dataset", key=dataset_widget("aggregate_group"),
        )
        if st.button("Calculate", type="primary"):
            table, group_count = compute_summary(df, operation, value, group)
            st.session_state["computed_evidence"] = (operation, value, group, table, group_count)
            st.session_state.pop("chat_history", None)
    if "computed_evidence" in st.session_state:
        calc, col, grouping, evidence, group_count = st.session_state["computed_evidence"]
        label = calc + (f" of {col}" if col else "") + (f" by {grouping}" if grouping else "")
        st.subheader(label)
        st.dataframe(evidence, hide_index=True, width="stretch")
        if evidence.isna().to_numpy().any():
            st.caption("Blank cells indicate a missing group label or an aggregate with no observed values.")
        st.caption(f"Computed from {len(df):,} dataset rows. Showing {len(evidence):,} of {group_count:,} results.")

with chat:
    key = st.session_state.get("groq_api_key_saved")
    if not key:
        st.info("Add a Groq API key in AI report to start a chat. Calculations are available without a key.")
        st.page_link("pages/4_AI_Narrative.py", label="Open AI report", icon=":material/arrow_forward:")
    else:
        st.caption("Messages send dataset summaries and up to eight calculated rows, including group labels, to Groq.")
        history = st.session_state.setdefault("chat_history", [])
        if st.button("Clear conversation", disabled=not history):
            history.clear()
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        prompt = st.chat_input("Ask about the dataset or your latest calculation", max_chars=1200)
        if prompt:
            with st.chat_message("user"):
                st.markdown(prompt)
            evidence_entry = st.session_state.get("computed_evidence")
            context = build_dataset_context(
                data, st.session_state.get("train_result"),
                evidence_entry[3] if evidence_entry else None,
            )
            if evidence_entry:
                context += f"\nAggregate operation: {evidence_entry[0]} on {evidence_entry[1]}, grouped by {evidence_entry[2]}."
            user_message = {"role": "user", "content": prompt}
            with st.chat_message("assistant"):
                with st.spinner("Reading the computed results…"):
                    try:
                        response = chat_turn(key, build_chat_system_prompt(context), history[-10:] + [user_message])
                    except Exception:
                        st.error("Groq couldn’t answer. Check the API key and try again.")
                    else:
                        st.markdown(response)
                        history.extend([user_message, {"role": "assistant", "content": response}])
                        del history[:-12]
