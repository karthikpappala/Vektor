import altair as alt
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
            st.subheader("Pearson correlation heatmap")
            st.caption(
                f"Based on {len(data['chart_df']):,} rows. Gray cells indicate a correlation "
                "that could not be calculated."
            )
            correlation = data["chart_df"][selected].corr()
            cells = pd.DataFrame({
                "row_feature": np.repeat(selected, len(selected)),
                "column_feature": np.tile(selected, len(selected)),
                "coefficient": correlation.to_numpy().ravel(),
            })
            chart = alt.Chart(cells).encode(
                x=alt.X("column_feature:N", sort=selected, title=None,
                        axis=alt.Axis(labelAngle=-40, labelLimit=155)),
                y=alt.Y("row_feature:N", sort=selected, title=None,
                        axis=alt.Axis(labelLimit=155)),
                tooltip=[
                    alt.Tooltip("row_feature:N", title="Row"),
                    alt.Tooltip("column_feature:N", title="Column"),
                    alt.Tooltip("coefficient:Q", title="Pearson r", format=".3f"),
                ],
            )
            heatmap = chart.mark_rect(stroke="white", strokeWidth=1, invalid=None).encode(
                color=alt.condition(
                    "isValid(datum.coefficient)",
                    alt.Color(
                        "coefficient:Q", title="Pearson r",
                        scale=alt.Scale(
                            domain=[-1, 0, 1], range=["#99502a", "#fbfaf3", "#196b52"],
                        ),
                        legend=alt.Legend(orient="bottom", values=[-1, -.5, 0, .5, 1]),
                    ),
                    alt.value("#d6dcd8"),
                ),
            )
            if len(selected) <= 8:
                labels = chart.mark_text(fontSize=12, fontWeight="bold").encode(
                    text=alt.Text("coefficient:Q", format=".2f"),
                    color=alt.condition("abs(datum.coefficient) > 0.64", alt.value("white"), alt.value("#162d25")),
                ).transform_filter("isValid(datum.coefficient)")
                heatmap += labels
            st.altair_chart(heatmap.properties(height=min(42 * len(selected), 520)), width="stretch", theme=None)
            with st.expander("View correlation values"):
                st.dataframe(correlation.round(3), width="stretch")
        else:
            st.info("Select at least two columns to compare.")
