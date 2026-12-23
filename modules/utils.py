"""Dataset statistics shared by the profiling and model workflows."""
import re

import pandas as pd


def is_id_column(series: pd.Series, name: str, unique_count=None) -> bool:
    observed = series.dropna()
    count = observed.nunique() if unique_count is None else unique_count
    tokens = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    has_id_name = (
        bool({"id", "uid", "uuid", "key", "index", "serial"}.intersection(re.findall(r"[a-z]+", tokens)))
        or tokens in {"rowid", "recordid"}
    )
    return has_id_name and count > 1 and count == len(observed)


def compute_quality_score(df: pd.DataFrame) -> float:
    completeness = 1 - df.isna().mean().mean()
    uniqueness = 1 - df.duplicated().mean()
    usable = (df.nunique() > 1).mean()
    return round((completeness * 0.5 + uniqueness * 0.3 + usable * 0.2) * 100, 1)
