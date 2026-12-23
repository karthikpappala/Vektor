import pandas as pd
import streamlit as st

from modules.baseline_models import MAX_TRAIN_ROWS, infer_task, train_models
from modules.datasets import SAMPLE_TARGET
from modules.workspace import dataset_widget, page

data = page("Model benchmark", "Compare tabular models using cross-validation and a separate holdout.")
df = data["df"]
options = [col for col in df if col not in data["const_cols"]]
if len(options) < 2:
    st.info("A benchmark needs a target and at least one variable feature.")
    st.stop()

suggested = SAMPLE_TARGET if st.session_state["dataset_id"] == "sample-v1" else None
with st.container(border=True):
    target = st.selectbox(
        "Target column", options, index=options.index(suggested) if suggested in options else None,
        placeholder="Choose what to predict", key=dataset_widget("target"),
    )
    if target is None:
        st.stop()
    task_options = ["classification", "regression"]
    task = st.radio(
        "Task", task_options, index=task_options.index(infer_task(df[target])),
        format_func=str.title, horizontal=True, key=dataset_widget(("task", target)),
    )
    suggested_exclusions = [col for col in data["id_cols"] if col != target]
    excluded = st.multiselect(
        "Exclude predictors", [col for col in df if col != target],
        default=suggested_exclusions, key=dataset_widget(("exclusions", target)),
        help="Exclude identifiers and fields that would be unavailable at prediction time.",
    )
    st.caption(f"Uses up to {MAX_TRAIN_ROWS:,} unique labeled rows and a random split. Use a time- or group-aware evaluation for dependent rows.")
    if st.button("Run benchmark", type="primary"):
        st.session_state.pop("train_result", None)
        st.session_state.pop("ai_narrative", None)
        st.session_state.pop("chat_history", None)
        with st.spinner("Fitting training folds and evaluating the selected model…"):
            try:
                result = train_models(df, target, excluded, task)
                result["settings"] = (target, task, tuple(excluded))
                st.session_state["train_result"] = result
            except ValueError as exc:
                st.error(str(exc))

result = st.session_state.get("train_result")
if not result or result["settings"] != (target, task, tuple(excluded)):
    st.stop()

is_classification = task == "classification"
metric = "Macro F1" if is_classification else "MAE"
winner, baseline = result["winner"], result["baseline"]
scores = result["results"]
left, middle, right = st.columns(3)
left.metric("Selected model", winner)
middle.metric(f"Holdout {metric}", f"{scores[winner][metric]:.3f}")
right.metric("Dummy holdout" if winner != baseline else "Holdout rows",
             f"{scores[baseline][metric]:.3f}" if winner != baseline else f"{result['n_test']:,}")
st.caption(f"{result['cv_folds']} training folds · {result['n_total']:,} of {result['n_available']:,} eligible rows evaluated · {result['n_test']:,} holdout rows")

st.subheader("Cross-validation results")
st.caption(f"Model selection uses training-fold {metric}. {'Higher' if is_classification else 'Lower'} is better.")
comparison = pd.DataFrame([
    {"Model": name, "Mean": values["cv_mean"], "Fold SD": values["cv_std"]}
    for name, values in scores.items()
]).sort_values("Mean", ascending=not is_classification)
st.dataframe(comparison.round(3), hide_index=True, width="stretch")

st.subheader("Holdout results")
st.dataframe(pd.DataFrame.from_dict({
    name: {key: value for key, value in scores[name].items() if not key.startswith("cv_")}
    for name in dict.fromkeys([winner, baseline])
}, orient="index").round(3), width="stretch")
if result["leaky_cols"]:
    st.warning("Excluded apparent target copies from the final training partition.")
    st.write(result["leaky_cols"])
if result["confusion_matrix"] is not None:
    with st.expander("Confusion matrix"):
        st.caption("Rows are actual labels. Columns are predicted labels.")
        st.dataframe(result["confusion_matrix"], width="stretch")
