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
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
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
    if values.isna().any():
        return False
    if pd.api.types.is_numeric_dtype(values) and pd.api.types.is_numeric_dtype(target):
        if np.array_equal(values.to_numpy(dtype=float), target.to_numpy(dtype=float)):
            return True
    if values.astype(str).eq(target.astype(str)).all():
        return True
    # Catch recoded copies only where all labels have repeat support. Unique IDs
    # and continuous measurements cannot pass this test.
    if not 2 <= target.nunique() <= 20 or values.nunique() != target.nunique():
        return False
    pairs = pd.DataFrame({"predictor": values, "target": target})
    return pairs.groupby("predictor", observed=True).size().min() >= 3 and len(pairs.drop_duplicates()) == target.nunique()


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
    train, test, y_train, y_test = train_test_split(
        clean[feature_cols], y, test_size=test_size, random_state=SEED, stratify=stratify,
    )
    if classification and (y_test.nunique() < len(counts) or y_train.value_counts().min() < 2):
        raise ValueError("Some classes are too rare for this split. Collect more examples or combine sparse labels.")
    return train, test, y_train, y_test, available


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
        folds = min(3, int(y_train.value_counts().min()))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
        scoring = "f1_macro"
    else:
        models = {
            "Dummy · median": DummyRegressor(strategy="median"),
            "Ridge regression": Ridge(solver="lsqr"),
            "Random forest": RandomForestRegressor(n_estimators=80, min_samples_leaf=2, n_jobs=1, random_state=SEED),
        }
        if LGBMRegressor is not None:
            models["LightGBM"] = LGBMRegressor(n_estimators=100, verbosity=-1, n_jobs=1, random_state=SEED)
        cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
        scoring = "neg_mean_absolute_error"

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
        "cv_folds": cv.n_splits, "leaky_cols": screen.target_copies_,
        "feature_cols": screen.feature_names_, "confusion_matrix": matrix,
    }
