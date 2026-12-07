"""
anomaly_detector.py
===================
Unsupervised anomaly detection with Isolation Forest.

anomaly_score is the original Isolation Forest score s(x) = -score_samples(x):
values close to 1 are very unusual, values around 0.5 or below are typical.
If the data carries ground-truth labels, the agreement between "flagged as anomaly" and
"labelled malicious" is measured for real (precision / recall / ROC-AUC) - never assumed.
"""
from __future__ import annotations

from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from .data_processor import BINARY_COL, MODEL_DIR
from .intrusion_detector import build_feature_meta, transform

ISO_MODEL_PATH = MODEL_DIR / "isolation_forest.joblib"


def train_isolation_forest(df: pd.DataFrame, contamination: float = 0.05, n_estimators: int = 100,
                           normal_only: bool = False, max_train_rows: int = 200_000,
                           save: bool = True, random_state: int = 42) -> dict:
    """Fit an Isolation Forest. With normal_only=True it learns only from normal traffic
    (semi-supervised: anything unlike normal behaviour becomes suspicious)."""
    meta = build_feature_meta(df)
    if not meta["features"]:
        raise ValueError("No usable feature columns were found.")
    X, _ = transform(df, meta)
    mask = np.ones(len(df), dtype=bool)
    if normal_only and BINARY_COL in df.columns and (df[BINARY_COL] == 0).any():
        mask = (df[BINARY_COL] == 0).to_numpy()
    X_fit = X[mask]
    if len(X_fit) > max_train_rows:
        X_fit = X_fit.sample(max_train_rows, random_state=random_state)
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=random_state, n_jobs=-1).fit(X_fit)
    bundle = {"model": model, "meta": meta, "contamination": contamination, "normal_only": normal_only,
              "n_train": int(len(X_fit)), "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, ISO_MODEL_PATH)
    return bundle


def score_anomalies(df: pd.DataFrame, bundle: dict):
    """Score every row. Returns (dataframe with anomaly_score / is_anomaly, evaluation dict)."""
    X, _ = transform(df, bundle["meta"])
    model = bundle["model"]
    scores = -model.score_samples(X)
    flagged = model.predict(X) == -1
    out = df.copy()
    out.insert(0, "is_anomaly", flagged)
    out.insert(0, "anomaly_score", np.round(scores, 5))
    # decision threshold in score space: the smallest score that is still flagged
    threshold = float(scores[flagged].min()) if flagged.any() else float(scores.max())

    result = {"n_rows": len(out), "n_anomalies": int(flagged.sum()),
              "anomaly_rate": float(flagged.mean()), "threshold": threshold,
              "against_labels": None}
    if BINARY_COL in df.columns and df[BINARY_COL].nunique() == 2:
        y = df[BINARY_COL].astype(int).to_numpy()
        p, r, f, _ = precision_recall_fscore_support(y, flagged.astype(int), average="binary", pos_label=1, zero_division=0)
        result["against_labels"] = {
            "precision": float(p), "recall": float(r), "f1": float(f),
            "roc_auc": float(roc_auc_score(y, scores)),
            "malicious_share": float(y.mean()),
        }
    return out, result
