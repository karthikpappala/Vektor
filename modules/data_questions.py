"""Deterministic aggregate queries for the Ask the data page."""
import pandas as pd


def compute_summary(df, operation, value=None, group=None):
    name = "Rows" if operation == "Count rows" else operation
    operations = {"Average": "mean", "Median": "median", "Sum": "sum", "Minimum": "min", "Maximum": "max"}
    if group is None:
        if operation == "Count rows":
            return pd.DataFrame({name: [len(df)]}), 1
        data = df[value]
        number = data.sum(min_count=1) if operation == "Sum" else data.agg(operations[operation])
        return pd.DataFrame({name: [number]}), 1

    series = df[group].astype("string")
    grouped = df.groupby(series, sort=False, dropna=False)
    if operation == "Count rows":
        result = grouped.size()
    elif operation == "Sum":
        result = grouped[value].sum(min_count=1)
    else:
        result = grouped[value].agg(operations[operation])
    table = result.sort_values(ascending=False).head(30).rename_axis("Group").reset_index(name=name)
    return table, len(result)
