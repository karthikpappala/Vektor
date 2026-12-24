"""Bounded tabular evaluation with independently fitted fold pipelines."""
from threading import BoundedSemaphore

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold, StratifiedKFold,
    cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except (ImportError, OSError):
    LGBMClassifier = LGBMRegressor = None

MAX_TRAIN_ROWS = 12_000
TRAIN_SLOTS = BoundedSemaphore(1)
SEED = 42


class FeatureScreen(BaseEstimator, TransformerMixin):
    """Learn feature exclusions exclusively from the current training partition."""

    def fit(self, X, y):
        self.feature_names_ = []
        self.target_copies_ = []
        target = pd.Series(y, index=X.index)
        for col in X:
            values = X[col]
            if values.isna().mean() >= 0.5 or values.nunique() <= 1:
                continue
            if _is_target_copy(values, target):
                self.target_copies_.append(col)
            else:
                self.feature_names_.append(col)
        if not self.feature_names_:
            raise ValueError("No usable predictors remain in a training fold. Choose different features or collect more data.")
        return self

    def transform(self, X):
        data = X[self.feature_names_]
        numeric = data.select_dtypes(include="number").astype(float)
        categorical = data.drop(columns=numeric.columns).astype("string").fillna("(missing)").astype(object)
        return pd.concat([numeric, categorical], axis=1)


def _is_target_copy(values, target):
    observed = values.notna()
    if not observed.any():
        return False
    target_labels = target.nunique()
    values, target = values[observed], target[observed]
    if pd.api.types.is_numeric_dtype(values) and pd.api.types.is_numeric_dtype(target):
        if np.array_equal(values.to_numpy(dtype=float), target.to_numpy(dtype=float)):
            return True
    if values.astype(str).eq(target.astype(str)).all():
        return True
    # Require a one-to-one mapping with high agreement for every label. This
    # avoids confusing a majority-class predictor with a copy of the target.
    count = values.nunique()
    if not 2 <= count <= 20 or count != target_labels or target.nunique() != target_labels:
        return False
    table = pd.crosstab(values, target).to_numpy()
    dominant = table.argmax(axis=1)
    if np.unique(dominant).size != count:
        return False
    matched = table[np.arange(count), dominant]
    predictor_totals = table.sum(axis=1)
    target_totals = table.sum(axis=0)[dominant]
    if (matched == predictor_totals).all() and (matched >= 3).all():
        return True
    return bool(
        (matched >= 10).all()
        and matched.sum() / table.sum() >= 0.97
        and (matched / predictor_totals >= 0.95).all()
        and (matched / target_totals >= 0.95).all()
    )


def build_pipeline(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    features = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3, max_categories=24),
         make_column_selector(dtype_exclude=np.number)),
    ], sparse_threshold=1.0)
    return Pipeline([("screen", FeatureScreen()), ("preprocess", features), ("model", model)])


def infer_task(y):
    values = y.dropna()
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return "classification"
    unique = values.unique()
    return "classification" if 2 <= len(unique) <= 10 and np.equal(unique, np.round(unique)).all() else "regression"


def split_data(df, target, feature_cols, task):
    clean = df.loc[:, [*feature_cols, target]].dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    if len(clean) < 24:
        raise ValueError("Use at least 24 unique rows with a known target.")
    classification = task == "classification"
    if classification:
        y = clean[target].astype(str)
        counts = y.value_counts()
        if len(counts) < 2 or len(counts) > 30 or counts.min() < 5:
            raise ValueError("Classification needs 2–30 classes with at least 5 rows per class after removing exact duplicates.")
    else:
        try:
            y = pd.to_numeric(clean[target], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError("Regression requires a numeric target.") from exc
        if y.nunique() < 2:
            raise ValueError("Choose a target with at least two distinct values.")
    available = len(clean)
    if available > MAX_TRAIN_ROWS:
        if classification:
            reserved = y.groupby(y, group_keys=False).sample(n=5, random_state=SEED)
            remainder = y.drop(reserved.index).sample(n=MAX_TRAIN_ROWS - len(reserved), random_state=SEED)
            keep = reserved.index.append(remainder.index)
        else:
            keep = clean.sample(n=MAX_TRAIN_ROWS, random_state=SEED).index
        clean, y = clean.loc[keep], y.loc[keep]
    stratify = y if classification else None
    if classification:
        test_size = max(int(np.ceil(len(y) * 0.2)), len(counts))
    else:
        test_size = 0.2
    X = clean[feature_cols]
    groups = _predictor_groups(X)
    if not groups.duplicated().any():
        train, test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=SEED, stratify=stratify,
        )
        if classification and (y_test.nunique() < len(counts) or y_train.value_counts().min() < 2):
            raise ValueError("Some classes are too rare for this split. Collect more examples or combine sparse labels.")
        return train, test, y_train, y_test, available

    if groups.nunique() < 4:
        raise ValueError("Use at least four distinct predictor rows for a separate holdout and training folds.")
    splitter = GroupShuffleSplit(n_splits=24, test_size=0.2, random_state=SEED)
    candidates = []
    if classification:
        proportions = y.value_counts(normalize=True)
    for train_rows, test_rows in splitter.split(X, y, groups):
        if len(train_rows) < 12 or len(test_rows) < 4 or groups.iloc[train_rows].nunique() < 3:
            continue
        score = abs(len(test_rows) / len(y) - 0.2)
        if classification:
            train_classes = pd.DataFrame({"label": y.iloc[train_rows], "group": groups.iloc[train_rows]})
            test_proportions = y.iloc[test_rows].value_counts(normalize=True)
            groups_per_class = train_classes.groupby("label")["group"].nunique()
            groups_per_class = groups_per_class.reindex(proportions.index, fill_value=0)
            if len(test_proportions) != len(proportions) or groups_per_class.min() < 2:
                continue
            score += (proportions - test_proportions).abs().sum()
        candidates.append((score, train_rows, test_rows))
    if not candidates:
        raise ValueError("Can't create a reliable holdout without splitting identical predictor rows. Add distinct training examples.")
    _, train_rows, test_rows = min(candidates, key=lambda candidate: candidate[0])
    return X.iloc[train_rows], X.iloc[test_rows], y.iloc[train_rows], y.iloc[test_rows], available


def _predictor_groups(frame):
    return pd.util.hash_pandas_object(frame, index=False)


def _training_folds(X, y, classification):
    groups = _predictor_groups(X)
    if not groups.duplicated().any():
        if classification:
            folds = min(3, int(y.value_counts().min()))
            return StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
        return KFold(n_splits=3, shuffle=True, random_state=SEED)
    if not classification:
        return list(GroupKFold(n_splits=3).split(X, y, groups))

    classes = y.nunique()
    for folds in (3, 2):
        if y.value_counts().min() < folds:
            continue
        for seed in (SEED, SEED + 1, SEED + 2):
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y, groups))
            if all(y.iloc[train].nunique() == classes and y.iloc[val].nunique() == classes for train, val in splits):
                return splits
    raise ValueError("Can't preserve all labels in separate training folds. Add distinct examples for each class.")


def train_models(df, target_col, excluded_cols=(), task=None):
    feature_cols = [col for col in df if col != target_col and col not in excluded_cols]
    if not feature_cols:
        raise ValueError("Select at least one predictor column.")
    task = task or infer_task(df[target_col])
    if not TRAIN_SLOTS.acquire(blocking=False):
        raise ValueError("The benchmark worker is busy. Try again once the current run finishes.")
    try:
        return _evaluate(df, target_col, feature_cols, task)
    finally:
        TRAIN_SLOTS.release()


def _evaluate(df, target, features, task):
    X_train, X_test, y_train, y_test, available = split_data(df, target, features, task)
    classification = task == "classification"
    if classification:
        models = {
            "Dummy · majority class": DummyClassifier(strategy="most_frequent"),
            "Logistic regression": LogisticRegression(max_iter=600, class_weight="balanced", random_state=SEED),
            "Random forest": RandomForestClassifier(n_estimators=80, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=SEED),
        }
        if LGBMClassifier is not None:
            models["LightGBM"] = LGBMClassifier(n_estimators=100, verbosity=-1, n_jobs=1, random_state=SEED, class_weight="balanced")
        scoring = "f1_macro"
    else:
        models = {
            "Dummy · median": DummyRegressor(strategy="median"),
            "Ridge regression": Ridge(solver="lsqr"),
            "Random forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=2, n_jobs=1, random_state=SEED),
        }
        if LGBMRegressor is not None:
            models["LightGBM"] = LGBMRegressor(n_estimators=100, verbosity=-1, n_jobs=1, random_state=SEED)
        scoring = "neg_mean_absolute_error"

    cv = _training_folds(X_train, y_train, classification)
    results = {}
    for name, model in models.items():
        scores = cross_val_score(build_pipeline(model), X_train, y_train, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        results[name] = {
            "cv_mean": float(scores.mean() if classification else -scores.mean()),
            "cv_std": float(scores.std()),
        }
    pick = max if classification else min
    winner = pick(results, key=lambda name: results[name]["cv_mean"])
    baseline = next(iter(models))
    # Freeze the model choice before opening the holdout.
    for name in dict.fromkeys([baseline, winner]):
        fitted = build_pipeline(models[name]).fit(X_train, y_train)
        predictions = fitted.predict(X_test)
        if classification:
            results[name].update({"Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
                                  "Accuracy": accuracy_score(y_test, predictions)})
        else:
            results[name].update({"MAE": mean_absolute_error(y_test, predictions),
                                  "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
                                  "R²": r2_score(y_test, predictions)})
        if name == winner:
            screen = fitted.named_steps["screen"]
            matrix = None
            if classification:
                labels = sorted(y_train.unique())
                matrix = pd.DataFrame(confusion_matrix(y_test, predictions, labels=labels), index=labels, columns=labels)
    return {
        "results": results, "task": task, "target": target, "winner": winner, "baseline": baseline,
        "n_available": available, "n_total": len(X_train) + len(X_test), "n_test": len(X_test),
        "cv_folds": cv.get_n_splits() if hasattr(cv, "get_n_splits") else len(cv), "leaky_cols": screen.target_copies_,
        "feature_cols": screen.feature_names_, "confusion_matrix": matrix,
    }
