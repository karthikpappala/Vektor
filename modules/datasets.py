"""Bounded dataset ingestion and reusable workspace statistics."""
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from modules.eda import get_strong_correlations
from modules.ml_readiness import (
    compute_ml_readiness, detect_problem_type, get_feature_importance,
    get_preprocessing_steps,
)
from modules.utils import compute_quality_score, is_id_column

MAX_UPLOAD_MB = 25
MAX_ROWS = 100_000
MAX_COLUMNS = 150
MAX_CELLS = 2_000_000
CHART_ROWS = 10_000
CORRELATION_COLUMNS = 16
SAMPLE_NAME = "Breast cancer features · sample"
SAMPLE_TARGET = "diagnosis"


def load_dataset(raw, filename):
    if len(raw) > MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"Choose a file of {MAX_UPLOAD_MB} MB or less.")
    suffix = filename.rsplit(".", 1)[-1].lower()
    if suffix == "csv":
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                header = pd.read_csv(BytesIO(raw), encoding=encoding, nrows=0)
                row_limit = _row_limit(len(header.columns))
                df = pd.read_csv(BytesIO(raw), encoding=encoding, nrows=row_limit + 1)
                break
            except UnicodeDecodeError:
                continue
    elif suffix in {"xls", "xlsx"}:
        with pd.ExcelFile(BytesIO(raw)) as workbook:
            header = workbook.parse(nrows=0)
            row_limit = _row_limit(len(header.columns))
            df = workbook.parse(nrows=row_limit + 1)
    else:
        raise ValueError("Choose a CSV, XLSX, or XLS file.")
    if df.empty:
        raise ValueError("The file needs at least one data row and one column.")
    if len(df) > row_limit:
        raise ValueError(f"This file exceeds the {row_limit:,}-row limit for its column count.")
    df.columns = df.columns.map(str)
    return df.replace([np.inf, -np.inf], np.nan)


def _row_limit(columns):
    if not 1 <= columns <= MAX_COLUMNS:
        raise ValueError(f"Choose a file with 1–{MAX_COLUMNS} columns.")
    return min(MAX_ROWS, MAX_CELLS // columns)


def sample_dataset():
    source = load_breast_cancer(as_frame=True)
    df = source.data.iloc[:, :10].copy()
    df[SAMPLE_TARGET] = source.target.map(dict(enumerate(source.target_names)))
    for col in ("mean texture", "mean smoothness"):
        missing = df.sample(frac=0.05, random_state=42).index
        df.loc[missing, col] = np.nan
    return df


def profile_dataset(df):
    missing = df.isna().mean()
    unique = df.nunique()
    repeated = df.duplicated()
    duplicates = int(repeated.sum())
    distinct_rows = df.loc[~repeated] if duplicates else df
    numeric = df.select_dtypes(include="number").columns
    ids = [col for col in df if is_id_column(distinct_rows[col], col, int(unique[col]))]
    constants = unique[unique <= 1].index.tolist()
    analytical = [col for col in numeric if col not in ids and col not in constants]
    categories = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    categories = [col for col in categories if col not in ids and col not in constants]
    chart_df = df.sample(n=CHART_ROWS, random_state=42) if len(df) > CHART_ROWS else df
    skew = chart_df[analytical].skew()
    problem, reason, icon, _ = detect_problem_type(chart_df, categories, analytical, ids)
    score, breakdown = compute_ml_readiness(df, analytical, categories, constants, ids)
    verdict = "Ready for training" if score >= 75 else "Needs preprocessing" if score >= 50 else "Significant cleanup needed"
    return {
        "df": df, "chart_df": chart_df, "n_rows": len(df), "n_cols": len(df.columns),
        "n_nulls": int(df.isna().sum().sum()), "n_dupes": duplicates,
        "qs": compute_quality_score(df), "missing": missing, "unique": unique,
        "anal_num": analytical, "cat_cols": categories, "id_cols": ids, "const_cols": constants,
        "high_null": missing[missing > 0.3].index.tolist(),
        "high_skew": skew[skew.abs() > 1.5].index.tolist(),
        "strong_corr": get_strong_correlations(chart_df, analytical[:CORRELATION_COLUMNS]),
        "problem_type": problem, "problem_reason": reason, "problem_icon": icon,
        "ml_score": score, "ml_verdict": verdict, "score_breakdown": breakdown,
        "feat_importance": get_feature_importance(chart_df, analytical, categories),
        "prep_steps": get_preprocessing_steps(df, analytical, categories, constants, ids, problem),
    }
