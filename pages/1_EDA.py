import numpy as np
import pandas as pd
import streamlit as st

from modules.datasets import CORRELATION_COLUMNS
from modules.workspace import dataset_widget, page

data = page("Data explorer", "Inspect column types, missing values and relationships before training.")
df = data["df"]
profile = pd.DataFrame({
    "Column": df.columns,
    "Type": df.dtypes.astype(str).to_numpy(),
    "Missing": data["missing"].to_numpy(),
    "Unique": data["unique"].to_numpy(),
    "Identifier": df.columns.isin(data["id_cols"]),
    "Constant": df.columns.isin(data["const_cols"]),
})
overview, distributions, relationships = st.tabs(["Column profile", "Distributions", "Correlations"])
with overview:
    left, center, right = st.columns(3)
    left.metric("Duplicate rows", f"{data['n_dupes']:,}")
    center.metric("Constant columns", len(data["const_cols"]))
    right.metric("Columns over 30% missing", len(data["high_null"]))
    st.dataframe(profile, width="stretch", hide_index=True, column_config={
        "Missing": st.column_config.NumberColumn(format="percent"),
    })
with distributions:
    column = st.selectbox("Column", df.columns, key=dataset_widget("distribution"))
    observed = data["chart_df"][column].dropna()
    st.caption(f"{len(observed):,} non-missing chart values from {len(data['chart_df']):,} rows.")
    if observed.empty:
        st.info("This column has no values to plot.")
    elif column in data["anal_num"] and observed.nunique() > 1:
        counts, edges = np.histogram(observed.to_numpy(dtype=float), bins=24)
        midpoints = (edges[:-1] + edges[1:]) / 2
        st.bar_chart(pd.DataFrame({column: midpoints, "Rows": counts}), x=column, y="Rows", color="#196b52", height=320)
    else:
        counts = observed.astype(str).value_counts().head(15)
        chart = counts.rename_axis("Value").reset_index(name="Rows")
        st.bar_chart(chart, x="Rows", y="Value", horizontal=True, color="#196b52", height=320)
with relationships:
    if len(data["anal_num"]) < 2:
        st.info("Choose a dataset with at least two usable numeric columns.")
    else:
        selected = st.multiselect(
            "Numeric columns", data["anal_num"], default=data["anal_num"][:6],
            max_selections=CORRELATION_COLUMNS, key=dataset_widget("correlations"),
        )
        if len(selected) >= 2:
            st.caption(f"Pearson correlations from {len(data['chart_df']):,} rows.")
            correlation = data["chart_df"][selected].corr().round(2)
            st.dataframe(correlation, width="stretch")
        else:
            st.info("Select at least two columns to compare.")
