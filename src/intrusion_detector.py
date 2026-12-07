"""
intrusion_detector.py
=====================
Random Forest intrusion detection (binary Normal/Malicious or multiclass attack type).

All metrics are computed on a held-out test split that the model never saw during training.
Nothing in this file contains hard-coded or pretend performance numbers.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from .data_processor import (BINARY_COL, ID_COLS, LABEL_LIKE, MODEL_DIR, TARGET_COL,
                             clean_labels_pandas, detect_label_column, is_benign_value,
                             prepare_inference_frame)

MODE_MULTI = "multiclass"
MODE_BINARY = "binary"
MAX_CATEGORIES = 30
RF_MODEL_PATH = MODEL_DIR / "random_forest.joblib"
RF_METRICS_PATH = MODEL_DIR / "rf_metrics.json"


# --------------------------------------------------------------------------------------
# Feature preparation (shared with the anomaly detector)
# --------------------------------------------------------------------------------------
def build_feature_meta(df: pd.DataFrame, exclude=()) -> dict:
    """Decide which columns are features and remember how to encode / impute them."""
    excluded = set(LABEL_LIKE) | set(ID_COLS) | set(exclude)
    numeric, categorical, medians = [], {}, {}
    for c in df.columns:
        if c in excluded:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(int)
        if pd.api.types.is_numeric_dtype(s):
            s = s.replace([np.inf, -np.inf], np.nan)
            if s.nunique(dropna=True) <= 1:
                continue                                   # constant column carries no information
            numeric.append(c)
            med = s.median()
            medians[c] = float(med) if pd.notna(med) else 0.0
        else:
            n = s.nunique(dropna=True)
            if 1 < n <= MAX_CATEGORIES:                    # protocol, service, state ...
                categorical[c] = sorted(map(str, s.dropna().unique()))
            # high-cardinality text (IP addresses, timestamps) is not usable as a feature
    return {"features": numeric + list(categorical), "numeric": numeric,
            "categorical": categorical, "medians": medians}


def transform(df: pd.DataFrame, meta: dict):
    """Turn a dataframe into a float matrix using the stored meta. Returns (X, missing_features)."""
    X, missing = {}, []
    for c in meta["numeric"]:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            X[c] = s.fillna(meta["medians"][c]).to_numpy(dtype="float32")
        else:
            missing.append(c)
            X[c] = np.full(len(df), meta["medians"][c], dtype="float32")
    for c, cats in meta["categorical"].items():
        if c in df.columns:
            mapping = {v: i for i, v in enumerate(cats)}
            X[c] = df[c].astype(str).map(mapping).fillna(-1).to_numpy(dtype="float32")
        else:
            missing.append(c)
            X[c] = np.full(len(df), -1, dtype="float32")
    return pd.DataFrame(X, columns=meta["features"]), missing


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
    labels = sorted(set(y_true) | set(y_pred)) if labels is None else list(labels)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return _py({
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": p, "recall_weighted": r, "f1_weighted": f,
        "precision_macro": pm, "recall_macro": rm, "f1_macro": fm,
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "n_samples": len(y_true),
    })


def _binary_view(y_true, y_pred) -> dict:
    """Normal-vs-malicious metrics derived from (possibly multiclass) labels."""
    t = np.array([0 if is_benign_value(v) else 1 for v in y_true])
    p = np.array([0 if is_benign_value(v) else 1 for v in y_pred])
    pr, rc, f1, _ = precision_recall_fscore_support(t, p, average="binary", pos_label=1, zero_division=0)
    fp = int(((p == 1) & (t == 0)).sum())
    tn = int(((p == 0) & (t == 0)).sum())
    return _py({"accuracy": accuracy_score(t, p), "precision": pr, "recall": rc, "f1": f1,
                "false_positive_rate": fp / max(fp + tn, 1)})


def _targets(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == MODE_BINARY:
        return np.where(df[BINARY_COL].astype(int) == 1, "Malicious", "Normal")
    return df[TARGET_COL].astype(str).to_numpy()


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_random_forest(df: pd.DataFrame, mode: str = MODE_MULTI, n_estimators: int = 100,
                        max_depth: int | None = None, test_size: float = 0.2,
                        max_rows: int | None = 150_000, data_source: str = "user_dataset",
                        save: bool = True, random_state: int = 42):
    """Train a Random Forest and evaluate it on a held-out split. Returns (bundle, metrics)."""
    if TARGET_COL not in df.columns or BINARY_COL not in df.columns:
        raise ValueError("Data must be the cleaned output of the Big Data Processing step.")
    work = df
    if max_rows and len(work) > max_rows:
        strat_col = work[TARGET_COL] if work[TARGET_COL].value_counts().min() >= 2 else None
        work, _ = train_test_split(work, train_size=max_rows, random_state=random_state, stratify=strat_col)
    y = _targets(work, mode)
    counts = pd.Series(y).value_counts()
    if len(counts) < 2:
        raise ValueError("The data contains only one class, so a classifier cannot be trained.")
    dropped = counts[counts < 2].index.tolist()
    if dropped:
        keep = ~np.isin(y, dropped)
        work, y = work[keep], y[keep]

    meta = build_feature_meta(work)
    if not meta["features"]:
        raise ValueError("No usable feature columns were found.")
    X, _ = transform(work, meta)
    strat = y if pd.Series(y).value_counts().min() >= 2 and len(set(y)) > 1 else None
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat)
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state)

    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1,
                                   class_weight="balanced_subsample", random_state=random_state)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = compute_metrics(y_te, pred, labels=list(model.classes_))
    metrics["feature_importance"] = [
        {"feature": f, "importance": float(i)}
        for f, i in sorted(zip(meta["features"], model.feature_importances_), key=lambda t: -t[1])[:25]]
    if mode == MODE_MULTI:
        metrics["binary_view"] = _binary_view(y_te, pred)
    metrics.update({
        "mode": mode, "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "n_features": len(meta["features"]),
        "n_estimators": n_estimators, "max_depth": max_depth, "data_source": data_source,
        "classes_dropped_too_rare": dropped, "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation": "held-out test split of the training data",
    })
    bundle = {"model": model, "meta": meta, "classes": list(model.classes_), "mode": mode,
              "data_source": data_source, "trained_at": metrics["trained_at"]}
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, RF_MODEL_PATH)
        RF_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return bundle, metrics


def load_model():
    """Load a previously saved model and its metrics (or (None, None))."""
    if RF_MODEL_PATH.exists() and RF_METRICS_PATH.exists():
        try:
            return joblib.load(RF_MODEL_PATH), json.loads(RF_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None, None
    return None, None


# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
def predict(raw_df: pd.DataFrame, bundle: dict):
    """Predict on an uploaded CSV (already read into pandas).
    Returns (dataframe_with_predictions, info). If the file contains a label column, a real
    evaluation against it is added to info['evaluation']."""
    df = prepare_inference_frame(raw_df)
    X, missing = transform(df, bundle["meta"])
    model = bundle["model"]
    proba = model.predict_proba(X)
    idx = proba.argmax(axis=1)
    pred = np.asarray(model.classes_)[idx]

    out = df.copy()
    out.insert(0, "confidence", np.round(proba.max(axis=1), 4))
    out.insert(0, "predicted_malicious", [0 if is_benign_value(p) else 1 for p in pred])
    out.insert(0, "predicted_label", pred)

    info = {"missing_features": missing, "n_rows": len(out), "evaluation": None, "note": None}
    lab = detect_label_column(df.columns)
    if lab is not None:
        col = df[lab]
        if lab == "attack_cat":                 # UNSW-NB15 leaves attack_cat empty for normal traffic (same rule as the Polars pipeline)
            col = col.where(col.notna() & (col.astype(str).str.strip() != ""), "Normal")
        actual = clean_labels_pandas(col)
        if bundle["mode"] == MODE_BINARY:
            actual = actual.map(lambda v: None if v is None else ("Normal" if is_benign_value(v) else "Malicious"))
        valid = actual.notna().to_numpy()
        if valid.any() and set(actual[valid]) & set(bundle["classes"]):
            info["evaluation"] = compute_metrics(actual[valid].to_numpy(), pred[valid])
            info["evaluation"]["label_column"] = lab
        else:
            info["note"] = (f"Column '{lab}' was found but its values do not match the classes the model was trained on "
                            f"({', '.join(map(str, bundle['classes'][:6]))} ...), so it was not used for evaluation.")
    return out, info
