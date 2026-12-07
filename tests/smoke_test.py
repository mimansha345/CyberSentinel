"""
End-to-end smoke test (no browser needed).  Run from the project root:

    python tests/smoke_test.py

It exercises the whole pipeline on both synthetic sample styles and prints the REAL numbers it
computes. It does not assert any particular accuracy - it only checks that everything runs and
that the outputs are structurally sane.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import analytics as an
from src import anomaly_detector as adet
from src import data_processor as dp
from src import intrusion_detector as idet

ok = []


def check(name, cond):
    ok.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + name)


samples = dp.ensure_samples()
for style, label_choice in [("cicids", None), ("unsw", None), ("unsw", "label")]:
    sample, test = samples[style]
    print(f"\n=== {style} / target={label_choice or 'auto'} ===")
    cols = dp.get_column_names(sample)
    auto = dp.detect_label_column(cols)
    check("label auto-detected", auto is not None)

    ex = dp.explore_dataset(sample)
    check("explore: rows/cols/missing/dups", ex["total_rows"] > 0 and ex["total_columns"] > 0 and ex["duplicates"] >= 0)

    s = dp.process_dataset(sample, label_choice, is_synthetic=True)
    check("Polars pipeline wrote parquet", Path(s["output_path"]).exists())
    check("duplicates removed (cicids sample has injected ones)", style != "cicids" or s["duplicates_removed"] > 0)
    check("invalid values repaired", style != "cicids" or s["invalid_values_replaced"] > 0)
    check("rows reduce or stay", s["final_rows"] <= s["raw_rows"])

    df, total = dp.load_processed()
    check("load_processed", len(df) == total == s["final_rows"])
    check("no NaN/inf left in numerics", not df.select_dtypes("number").isin([float("inf"), float("-inf")]).any().any()
          and df.select_dtypes("number").isna().sum().sum() == 0)

    k = an.compute_kpis(df)
    check("kpis consistent", k["normal"] + k["malicious"] == k["total"] == total)
    check("attack distribution", an.attack_distribution(df)["count"].sum() == total)
    check("summary tables", len(an.summary_tables(df)) >= 4)

    mode = idet.MODE_MULTI if df[dp.TARGET_COL].nunique() > 2 else idet.MODE_BINARY
    bundle, m = idet.train_random_forest(df, mode, n_estimators=60, data_source="synthetic_sample")
    print(f"      RF ({mode}) test accuracy={m['accuracy']:.4f}  weighted F1={m['f1_weighted']:.4f}  n_test={m['n_test']}")
    check("RF metrics computed", 0 <= m["accuracy"] <= 1 and len(m["confusion_matrix"]) == len(m["labels"]))
    check("no label leakage in features", not ({"label", "attack_cat", dp.TARGET_COL, dp.BINARY_COL} & set(bundle["meta"]["features"])))

    raw_test = pd.read_csv(test, low_memory=False)
    pred, info = idet.predict(raw_test, bundle)
    check("predict adds columns", {"predicted_label", "confidence", "predicted_malicious"} <= set(pred.columns) and len(pred) == len(raw_test))
    check("confidence in [0,1]", pred["confidence"].between(0, 1).all())
    if info["evaluation"]:
        print(f"      prediction on labelled test file: accuracy={info['evaluation']['accuracy']:.4f}")
    check("test file evaluated against its labels", info["evaluation"] is not None or info["note"] is not None)
    # prediction without a label column
    nolabel = raw_test.drop(columns=[c for c in raw_test.columns if dp.normalize_name(c) in ("label", "attack_cat")])
    pred2, info2 = idet.predict(nolabel, bundle)
    check("predict works on unlabeled upload", len(pred2) == len(nolabel) and info2["evaluation"] is None)

    iso = adet.train_isolation_forest(df, contamination=0.05, n_estimators=60)
    scored, r = adet.score_anomalies(df, iso)
    lab = r["against_labels"]
    print(f"      IsolationForest flagged {r['n_anomalies']} / {r['n_rows']}; ROC-AUC vs labels={lab['roc_auc']:.3f}")
    check("anomaly scores in (0,1) and ~5% flagged", scored["anomaly_score"].between(0, 1).all() and abs(r["anomaly_rate"] - 0.05) < 0.02)

    out_csv = dp.OUTPUT_DIR / "cleaned_dataset.csv"
    rows = dp.export_cleaned_csv(s["output_path"], out_csv)
    check("cleaned CSV export", rows == total and out_csv.exists())

# model persistence
b, mm = idet.load_model()
check("model reload from disk", b is not None and mm is not None)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
