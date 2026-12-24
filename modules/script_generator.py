"""Export a standalone preprocessing example for the active dataset."""


def generate_preprocessing_script(filename, suggested_target, excluded):
    defaults = f"DEFAULT_FILE = {filename!r}\nDEFAULT_TARGET = {suggested_target!r}\nEXCLUDED_COLUMNS = {list(excluded)!r}\n"
    return '''"""Vektor preprocessing template. Install pandas, scikit-learn, and your Excel reader if needed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

''' + defaults + '''

def prepare_features(path, target, classification=False):
    if Path(path).suffix.lower() == ".csv":
        for encoding in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                frame = pd.read_csv(path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
    else:
        frame = pd.read_excel(path)
    frame.columns = frame.columns.map(str)
    if target not in frame:
        raise ValueError("Select an existing target using --target.")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    predictors = [name for name in frame if name != target and name not in EXCLUDED_COLUMNS]
    frame = frame[[*predictors, target]].dropna(subset=[target]).drop_duplicates()
    y = frame.pop(target)
    groups = pd.util.hash_pandas_object(frame, index=False)
    if groups.duplicated().any():
        splitter = GroupShuffleSplit(n_splits=24, test_size=0.2, random_state=42)
        for train, test in splitter.split(frame, y, groups):
            if not classification or y.iloc[train].nunique() == y.iloc[test].nunique() == y.nunique():
                X_train, X_test, y_train, y_test = frame.iloc[train], frame.iloc[test], y.iloc[train], y.iloc[test]
                break
        else:
            raise ValueError("Can't split identical predictor groups while preserving all target classes.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            frame, y, test_size=0.2, random_state=42, stratify=y if classification else None,
        )
    kept = [name for name in X_train if X_train[name].nunique() > 1 and X_train[name].isna().mean() < 0.5]
    if not kept:
        raise ValueError("No usable predictors remain.")
    numeric = X_train[kept].select_dtypes(include="number").columns.tolist()
    categorical = [name for name in kept if name not in numeric]

    def normalize(partition):
        other = partition[categorical].astype("string").fillna("(missing)").astype(object)
        return pd.concat([partition[numeric].astype(float), other], axis=1)

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), make_column_selector(dtype_include=np.number)),
        ("categorical", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=3, max_categories=24,
        ), make_column_selector(dtype_exclude=np.number)),
    ], sparse_threshold=1.0)
    return (
        preprocessor.fit_transform(normalize(X_train)),
        preprocessor.transform(normalize(X_test)),
        y_train, y_test, preprocessor,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=DEFAULT_FILE)
    parser.add_argument("--target", default=DEFAULT_TARGET, required=not DEFAULT_TARGET)
    parser.add_argument("--classification", action="store_true")
    args = parser.parse_args()
    X_train, X_test, y_train, y_test, preprocessor = prepare_features(
        args.file, args.target, args.classification,
    )
    print(f"Train features: {X_train.shape} | holdout features: {X_test.shape}")
'''
