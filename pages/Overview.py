import streamlit as st

from modules.datasets import MAX_CELLS, MAX_COLUMNS, MAX_ROWS, MAX_UPLOAD_MB
from modules.workspace import open_dataset, start_sample

st.html("""
<section class="vektor-hero">
    <h1>Explore your data.<br>Test your models.</h1>
    <p>Profile a spreadsheet, compare ML baselines and inspect the evidence behind your results in one workspace.</p>
</section>
""")

upload_panel, sample_panel = st.columns([1.2, 1], gap="medium")
with upload_panel, st.container(border=True):
    st.subheader("Open a dataset")
    file = st.file_uploader(
        "Upload CSV or Excel", type=["csv", "xlsx", "xls"],
        key=f"vektor_upload_{st.session_state.get('upload_version', 0)}",
        label_visibility="collapsed",
    )
    st.caption(f"CSV, XLSX or XLS · {MAX_UPLOAD_MB} MB · up to {MAX_ROWS:,} rows, {MAX_COLUMNS} columns and {MAX_CELLS:,} cells")
with sample_panel, st.container(border=True):
    st.subheader("Try a sample")
    st.write("Explore 569 records with numeric features and a binary classification target.")
    st.button("Load sample dataset", type="primary", width="stretch", on_click=start_sample)

try:
    open_dataset(file)
except (ValueError, ImportError, OSError) as error:
    st.error(f"Couldn’t open this dataset. {error}")
except Exception:
    st.error("Couldn’t read the spreadsheet. Check that the file opens normally and has a header row.")

data = st.session_state.get("vektor_data")
if data is None:
    st.subheader("From spreadsheet to benchmark")
    explore, validate, train = st.columns(3, gap="medium")
    with explore, st.container(border=True):
        st.markdown("#### Explore")
        st.write("Find missing values, duplicates and unusual distributions.")
    with validate, st.container(border=True):
        st.markdown("#### Check readiness")
        st.write("Review column types and decide what belongs in training.")
    with train, st.container(border=True):
        st.markdown("#### Compare models")
        st.write("Measure against a dummy baseline and evaluate on held-out rows.")
    st.stop()

st.subheader("Dataset overview")
st.caption(st.session_state["dataset_name"])
for column, (label, value) in zip(st.columns(4), [
    ("Rows", f"{data['n_rows']:,}"), ("Columns", f"{data['n_cols']:,}"),
    ("Missing cells", f"{data['n_nulls']:,}"), ("Quality score", f"{data['qs']:.1f} / 100"),
]):
    column.metric(label, value)
with st.container(border=True):
    st.subheader("Data preview")
    st.dataframe(data["df"].head(10), hide_index=True, width="stretch")
left, right = st.columns(2)
left.page_link("pages/1_EDA.py", label="Explore the dataset", icon=":material/monitoring:", width="stretch")
right.page_link("pages/3_Baseline_Models.py", label="Run a benchmark", icon=":material/arrow_forward:", width="stretch")

with st.expander("More workspace pages"):
    first, second = st.columns(2)
    first.page_link("pages/2_ML_Readiness.py", label="Data readiness", icon=":material/checklist:")
    first.page_link("pages/4_AI_Narrative.py", label="AI report", icon=":material/summarize:")
    second.page_link("pages/5_Chat.py", label="Ask the data", icon=":material/chat:")
    second.page_link("pages/Processing_Script.py", label="Export pipeline", icon=":material/code:")
