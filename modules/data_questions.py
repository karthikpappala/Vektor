"""Deterministic aggregate queries for the Ask the data page."""
import pandas as pd


def compute_summary(df, operation, value=None, group=None):
    name = "Rows" if operation == "Count rows" else operation
    operations = {"Average": "mean", "Median": "median", "Sum": "sum", "Minimum": "min", "Maximum": "max"}
    if group is None:
        number = len(df) if operation == "Count rows" else df[value].agg(operations[operation])
        return pd.DataFrame({name: [number]}), 1
    series = df[group].astype("string").fillna("(missing)")
    grouped = df.groupby(series, sort=False)
    result = grouped.size() if operation == "Count rows" else grouped[value].agg(operations[operation])
    return result.sort_values(ascending=False).head(30).rename_axis("Group").reset_index(name=name), len(result)
