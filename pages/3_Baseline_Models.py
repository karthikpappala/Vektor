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

def invalidate_results():
    for key in ("train_result", "ai_narrative", "chat_history"):
        st.session_state.pop(key, None)


previous = st.session_state.get("train_result")
previous_settings = previous["settings"] if previous else None
suggested = SAMPLE_TARGET if st.session_state["dataset_id"] == "sample-v1" else None
if previous_settings:
    suggested = previous_settings[0]
with st.container(border=True):
    target = st.selectbox(
        "Target column", options, index=options.index(suggested) if suggested in options else None,
        placeholder="Choose what to predict", key=dataset_widget("target"), on_change=invalidate_results,
    )
    if target is None:
        st.stop()
    task_options = ["classification", "regression"]
    same_target = previous_settings and previous_settings[0] == target
    suggested_task = previous_settings[1] if same_target else infer_task(df[target])
    task = st.radio(
        "Task", task_options, index=task_options.index(suggested_task),
        format_func=str.title, horizontal=True, key=dataset_widget(("task", target)), on_change=invalidate_results,
    )
    suggested_exclusions = [col for col in data["id_cols"] if col != target]
    if same_target:
        suggested_exclusions = list(previous_settings[2])
    excluded = st.multiselect(
        "Exclude predictors", [col for col in df if col != target],
        default=suggested_exclusions, key=dataset_widget(("exclusions", target)), on_change=invalidate_results,
        help="Exclude identifiers and fields that would be unavailable at prediction time.",
    )
    st.caption(f"Uses up to {MAX_TRAIN_ROWS:,} unique labeled rows. Rows with identical selected predictors stay together. Time-ordered data and repeated entities may need a different split.")
    if st.button("Run benchmark", type="primary"):
        invalidate_results()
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
    st.warning("Excluded likely target copies, including near-perfect recodings, based on the training data.")
    st.write(result["leaky_cols"])
with st.expander("Predictors used by the selected model"):
    st.write(result["feature_cols"])
if result["confusion_matrix"] is not None:
    with st.expander("Confusion matrix"):
        st.caption("Rows are actual labels. Columns are predicted labels.")
        st.dataframe(result["confusion_matrix"], width="stretch")
