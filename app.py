"""
CyberSentinel - Big Data-Based Cybersecurity Analytics and Intrusion Detection System
Run with:  streamlit run app.py
"""
import io
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import analytics as an
from src import anomaly_detector as adet
from src import data_processor as dp
from src import intrusion_detector as idet
from src import visualizations as viz

st.set_page_config(page_title="CyberSentinel", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

# ======================================================================================
# Styling
# ======================================================================================
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #070E22; border-right: 1px solid rgba(0,229,255,.15);}
h1, h2, h3 {letter-spacing: .2px;}
.cs-brand {font-size: 1.45rem; font-weight: 800; color: #E6F1FF; margin-bottom: 0;}
.cs-brand span {color: #00E5FF;}
.cs-tag {color: #8FA3C7; font-size: .78rem; margin-bottom: 1rem;}
.cs-header {border-left: 4px solid #00E5FF; padding: .2rem 0 .2rem .9rem; margin-bottom: 1.2rem;}
.cs-header h1 {margin: 0; font-size: 1.9rem; color: #E6F1FF;}
.cs-header p {margin: .1rem 0 0 0; color: #8FA3C7;}
.kpi {background: linear-gradient(145deg, #111B3A, #0D1631); border: 1px solid rgba(143,163,199,.18);
      border-radius: 14px; padding: 1rem 1.1rem; height: 100%; box-shadow: 0 4px 18px rgba(0,0,0,.25);}
.kpi .l {color: #8FA3C7; font-size: .76rem; text-transform: uppercase; letter-spacing: .08em;}
.kpi .v {font-size: 1.85rem; font-weight: 800; line-height: 1.25; margin-top: .15rem;}
.kpi .s {color: #8FA3C7; font-size: .78rem; margin-top: .1rem;}
.kpi.cyan .v {color: #00E5FF;} .kpi.green .v {color: #00FF9C;} .kpi.red .v {color: #FF4D5E;} .kpi.amber .v {color: #FFC24C;}
.kpi.cyan {border-top: 3px solid #00E5FF;} .kpi.green {border-top: 3px solid #00FF9C;}
.kpi.red {border-top: 3px solid #FF4D5E;} .kpi.amber {border-top: 3px solid #FFC24C;}
.banner {border-radius: 10px; padding: .7rem 1rem; margin: .4rem 0 1rem 0; font-size: .9rem;}
.banner.synthetic {background: rgba(255,194,76,.10); border: 1px solid rgba(255,194,76,.5); color: #FFD98A;}
.banner.real {background: rgba(0,255,156,.08); border: 1px solid rgba(0,255,156,.4); color: #8CFFCB;}
.pill {display:inline-block; padding: .1rem .6rem; border-radius: 999px; font-size: .72rem; font-weight: 700;}
.pill.on {background: rgba(0,255,156,.15); color: #00FF9C;} .pill.off {background: rgba(143,163,199,.15); color: #8FA3C7;}
div[data-testid="stMetric"] {background: #111B3A; border-radius: 12px; padding: .6rem .9rem; border: 1px solid rgba(143,163,199,.15);}
.stButton > button, .stDownloadButton > button {border-radius: 9px; font-weight: 600;}
.stButton > button[kind="primary"] {background: linear-gradient(90deg, #00B8D4, #00E5FF); color: #04101F; border: none;}
</style>
""", unsafe_allow_html=True)


def header(title, subtitle):
    st.markdown(f'<div class="cs-header"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi(label, value, sub="", color="cyan"):
    st.markdown(f'<div class="kpi {color}"><div class="l">{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def show_plot(fig, **kw):
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, **kw)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def fmt(n):
    return f"{int(n):,}"


# ======================================================================================
# Session state
# ======================================================================================
ss = st.session_state
for key, default in {"source": None, "explore": None, "proc": None, "rf_bundle": None, "rf_metrics": None,
                     "iso_bundle": None, "iso_df": None, "iso_result": None, "pred_df": None, "pred_info": None,
                     "booted": False}.items():
    ss.setdefault(key, default)

if not ss.booted:                       # restore persisted work from a previous run
    ss.proc = dp.load_summary()
    ss.rf_bundle, ss.rf_metrics = idet.load_model()
    ss.booted = True


@st.cache_data(show_spinner=False)
def cached_info(path, stamp):
    return dp.dataset_info(path)           # header is read with the csv module


@st.cache_data(show_spinner="Loading cleaned data from Parquet ...")
def cached_processed(path, stamp, max_rows):
    return dp.load_processed(path, max_rows=max_rows)


def path_stamp(path):
    p = Path(path)
    if not p.exists():
        import glob
        return max([os.path.getmtime(f) for f in glob.glob(str(path))] or [0])
    if p.is_dir():
        return max([f.stat().st_mtime for f in p.rglob("*") if f.is_file()] or [0])
    return p.stat().st_mtime


def require_processed():
    if not ss.proc or not Path(ss.proc["output_path"]).exists():
        st.info("No cleaned dataset yet. Go to **Data Source** → choose a dataset, then run **Big Data Processing**.")
        st.stop()
    return ss.proc


def load_clean(max_rows=500_000):
    s = require_processed()
    df, total = cached_processed(s["output_path"], path_stamp(s["output_path"]), max_rows)
    return df, total


def data_banner(synthetic):
    if synthetic:
        st.markdown('<div class="banner synthetic">⚠️ <b>SYNTHETIC SAMPLE DATA</b> - randomly generated for testing the '
                    'application. It is <b>not</b> a genuine benchmark (CICIDS2017 / UNSW-NB15). Any metric shown for it '
                    'describes the toy data only.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="banner real">✅ <b>User-supplied dataset</b> - results below are computed from your '
                    'data (for example CICIDS2017 or UNSW-NB15).</div>', unsafe_allow_html=True)


# ======================================================================================
# Sidebar
# ======================================================================================
PAGES = {
    "Data Source": "📂", "Dataset Explorer": "🔎", "Big Data Processing": "⚙️", "Security Dashboard": "📊",
    "Intrusion Detection": "🛡️", "Anomaly Detection": "🚨", "Model Evaluation": "🎯", "Reports": "📄",
}
with st.sidebar:
    st.markdown('<div class="cs-brand">🛡️ Cyber<span>Sentinel</span></div>'
                '<div class="cs-tag">Big Data Cybersecurity Analytics &amp; IDS</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}", label_visibility="collapsed")
    st.divider()
    src = ss.source
    st.caption("DATASET")
    st.write(f"**{src['name']}**" if src else "_none selected_")
    if ss.proc:
        st.caption(f"Cleaned: {fmt(ss.proc['final_rows'])} rows · {'synthetic' if ss.proc['is_synthetic'] else 'user data'}")
    st.caption("MODELS")
    st.markdown(f'Random Forest <span class="pill {"on" if ss.rf_bundle else "off"}">{"trained" if ss.rf_bundle else "not trained"}</span><br>'
                f'Isolation Forest <span class="pill {"on" if ss.iso_bundle else "off"}">{"trained" if ss.iso_bundle else "not trained"}</span>',
                unsafe_allow_html=True)
    st.divider()
    ei = dp.engine_info()
    with st.expander("⚙️ Data Processing Engine"):
        st.markdown("**Polars + DuckDB**")
        st.caption(f"Polars {ei['polars']} · DuckDB {ei['duckdb']} · Python {ei['python']}")
        st.caption("Pure Python - no Java / JVM required.")
    st.caption("Data Processing Engine: Polars + DuckDB · scikit-learn · Plotly")


# ======================================================================================
# Page: Data Source
# ======================================================================================
def page_source():
    header("Data Source", "Choose the network-traffic dataset to analyse and confirm its target (label) column.")
    options = ["Synthetic sample - CICIDS2017 style", "Synthetic sample - UNSW-NB15 style",
               "Upload CSV file(s)", "Local file / folder path (very large datasets)"]
    choice = st.radio("Dataset", options, horizontal=True)
    path, synthetic, name = None, False, None

    if choice.startswith("Synthetic"):
        samples = dp.ensure_samples()
        key = "cicids" if "CICIDS" in choice else "unsw"
        path, synthetic, name = samples[key][0], True, samples[key][0].name
        st.markdown('<div class="banner synthetic">⚠️ Synthetic data generated by CyberSentinel with CICIDS/UNSW-like '
                    'column names, injected missing values, duplicates and invalid rows to exercise the pipeline. '
                    'It is <b>not</b> real benchmark data.</div>', unsafe_allow_html=True)
    elif choice.startswith("Upload"):
        files = st.file_uploader("Upload one or more CSV files (several CICIDS2017 day-files are treated as one dataset)",
                                 type=["csv"], accept_multiple_files=True)
        if files:
            path = dp.save_uploads(files)
            name = files[0].name if len(files) == 1 else f"{len(files)} CSV files"
        st.caption("Files over ~2 GB: use the *local path* option instead - Polars and DuckDB read them lazily from disk.")
    else:
        txt = st.text_input("Path to a CSV file, a folder of CSVs, or a glob (e.g. C:/data/CICIDS2017/*.csv)")
        if txt:
            try:
                dp.check_input_path(txt.strip().strip('"'))
                path, name = txt.strip().strip('"'), Path(txt.strip().strip('"')).name or txt
            except FileNotFoundError as e:
                st.error(str(e))

    if path is None:
        st.info("Select or upload a dataset to continue.")
        return
    try:
        info = cached_info(str(path), path_stamp(path))
    except FileNotFoundError as e:
        st.error(f"{e}. Check the path and that the file still exists.")
        return
    except Exception as e:
        st.error(f"Could not read the dataset header: {e}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return
    cols = info["columns"]
    st.success(f"Dataset located: `{info['first_file']}` · {info['files']} file(s) · {info['size_mb']} MB · {len(cols)} columns "
               "(header read instantly).")

    auto = dp.detect_label_column(cols)
    if auto:
        st.success(f"Target column automatically detected: **{auto}**")
    else:
        st.warning("The target column could not be detected automatically - please select it below.")
    label = st.selectbox("Target (label) column", cols, index=cols.index(auto) if auto in cols else 0,
                         help="Column names are shown in standardised form (lower-case, underscores).")
    if choice.startswith("Synthetic UNSW") or ("UNSW" in choice):
        st.caption("Tip: `attack_cat` gives multiclass attack types; `label` gives binary Normal/Malicious.")
    st.caption(f"{len(cols)} columns detected.")
    if st.button("Use this dataset", type="primary"):
        ss.source = {"path": str(path), "name": name, "label_col": label, "synthetic": synthetic,
                     "n_columns": len(cols), "size_mb": info["size_mb"], "files": info["files"], "columns": cols}
        ss.explore = ss.proc = ss.iso_df = ss.iso_result = ss.pred_df = ss.pred_info = None
        st.success("Dataset selected. Continue with **Dataset Explorer** or **Big Data Processing**.")
        st.rerun()
    if ss.source:
        st.markdown(f"**Current selection:** `{ss.source['name']}` · target `{ss.source['label_col']}` · "
                    f"{ss.source['n_columns']} columns · {ss.source['size_mb']} MB")
        data_banner(ss.source["synthetic"])


# ======================================================================================
# Page: Dataset Explorer
# ======================================================================================
def page_explorer():
    header("Dataset Explorer", "Preview, data quality and statistics of the raw dataset - computed lazily with Polars.")
    if not ss.source:
        st.info("Select a dataset on the **Data Source** page first.")
        return
    data_banner(ss.source["synthetic"])
    if st.button("Run exploration", type="primary") or ss.explore is not None:
        if ss.explore is None or ss.explore["path"] != ss.source["path"]:
            try:
                with st.spinner("Scanning the dataset ..."):
                    ss.explore = dp.explore_dataset(ss.source["path"])
            except Exception as e:
                st.error(f"Exploration failed: {e}")
                with st.expander("Technical details"):
                    st.code(traceback.format_exc())
                return
        ex = ss.explore
        st.caption("Data Processing Engine: Polars + DuckDB")
        c = st.columns(4)
        with c[0]: kpi("Rows", fmt(ex["total_rows"]), "raw records")
        with c[1]: kpi("Columns", ex["total_columns"], "standardised names", "green")
        with c[2]: kpi("Missing / invalid cells", fmt(ex["missing_total"]), "empty, NaN, Infinity", "amber")
        with c[3]: kpi("Duplicate rows", fmt(ex["duplicates"]), "exact duplicates", "red")
        st.write("")
        t1, t2, t3, t4 = st.tabs(["Preview", "Data types", "Missing values", "Statistics"])
        with t1:
            st.caption("First 100 rows")
            show_df(ex["preview"])
        with t2:
            show_df(ex["dtypes"])
        with t3:
            if ex["missing_total"]:
                show_plot(viz.missing_bar(ex["missing"]))
            else:
                st.success("No missing or invalid values found.")
            show_df(ex["missing"])
        with t4:
            st.caption(f"Statistics of numeric columns (first {fmt(ex['sample_rows'])} rows, Infinity/NaN ignored)")
            show_df(ex["stats"])


# ======================================================================================
# Page: Big Data Processing
# ======================================================================================
def page_processing():
    header("Big Data Processing", "Polars + DuckDB pipeline: lazy cleaning, de-duplication, feature engineering, Parquet export and SQL analytics.")
    if not ss.source:
        st.info("Select a dataset on the **Data Source** page first.")
        return
    data_banner(ss.source["synthetic"])
    st.write(f"Dataset: **{ss.source['name']}** · target column: **{ss.source['label_col']}**")
    st.caption(f"Data Processing Engine: Polars + DuckDB. Inputs up to {dp.EAGER_MB} MB are parsed once in memory; larger files are processed lazily/streaming.")
    if st.button("▶ Run processing pipeline", type="primary"):
        with st.spinner("Processing the dataset - this can take a while for very large files ..."):
            try:
                ss.proc = dp.process_dataset(ss.source["path"], ss.source["label_col"], is_synthetic=ss.source["synthetic"])
                ss.iso_df = ss.iso_result = None
            except Exception as e:
                st.error(f"Processing failed: {e}")
                with st.expander("Technical details"):
                    st.code(traceback.format_exc())
                return
        st.success("Processing finished.")
    s = ss.proc
    if not s:
        return
    c = st.columns(5)
    with c[0]: kpi("Rows in", fmt(s["raw_rows"]), f"{s['raw_cols']} columns")
    with c[1]: kpi("Rows out", fmt(s["final_rows"]), f"{s['final_cols']} columns", "green")
    with c[2]: kpi("Duplicates removed", fmt(s["duplicates_removed"]), "", "amber")
    with c[3]: kpi("Invalid values fixed", fmt(s["invalid_values_replaced"]), "NaN / Infinity → median", "amber")
    with c[4]: kpi("Rows dropped (invalid)", fmt(s["rows_removed_negative"] + s["rows_removed_no_label"]), "negative counters / no label", "red")
    st.write("")
    st.caption(f"Finished {s['processed_at']} in {s['seconds']} s · output: `{s['output_path']}` (written by {s['parquet_writer']})")
    t1, t2, t3, t4, t5 = st.tabs(["Pipeline log", "Class & protocol counts", "Engineered features", "Summary statistics", "SQL analytics (DuckDB)"])
    with t1:
        show_df(pd.DataFrame(s["steps"]))
    with t2:
        a, b = st.columns(2)
        with a:
            lc = pd.DataFrame(s["label_counts"]).rename(columns={"count": "count"})
            lc["percent"] = (lc["count"] / lc["count"].sum() * 100).round(2)
            show_plot(viz.attack_bar(lc))
        with b:
            if s["protocol_counts"]:
                pc = pd.DataFrame(s["protocol_counts"])
                st.caption("Protocol values (raw)")
                show_df(pc)
            else:
                st.info("No protocol column in this dataset.")
    with t3:
        if s["engineered_features"]:
            st.write("New columns created with Polars: " + ", ".join(f"`{f}`" for f in s["engineered_features"]))
        else:
            st.info("No engineered features - the required base columns were not found.")
        if s["columns_dropped"]:
            st.write("Dropped columns: " + ", ".join(f"`{f}`" for f in s["columns_dropped"]))
    with t4:
        show_df(pd.DataFrame(s["summary_stats"]))
    with t5:
        pq = s["output_path"]
        st.caption("Exact results over the full cleaned dataset, computed by DuckDB SQL on the Parquet file (view name: `traffic`).")
        a, b = st.columns(2)
        with a:
            st.markdown("**Attack distribution**")
            show_df(an.sql_attack_distribution(pq))
        with b:
            st.markdown("**Protocol-wise statistics**")
            ps = an.sql_protocol_stats(pq)
            show_df(ps) if ps is not None else st.info("No protocol column in this dataset.")
        st.markdown("**Traffic summary: normal vs malicious (mean values)**")
        show_df(an.sql_traffic_summary(pq))
        st.markdown("**SQL console** (read-only SELECT)")
        default_q = f"SELECT {dp.TARGET_COL}, COUNT(*) AS flows FROM traffic GROUP BY 1 ORDER BY 2 DESC"
        q = st.text_area("Query", default_q, height=90, label_visibility="collapsed")
        if st.button("Run SQL"):
            try:
                show_df(an.sql_run(pq, q))
            except Exception as e:
                st.error(f"SQL error: {e}")


# ======================================================================================
# Page: Security Dashboard
# ======================================================================================
def page_dashboard():
    header("Security Analytics Dashboard", "Live view of the cleaned traffic: volumes, attack mix, protocols and behaviour.")
    s = require_processed()
    data_banner(s["is_synthetic"])
    df, total = load_clean()
    if len(df) < total:
        st.caption(f"Analysing a stratified sample of {fmt(len(df))} of {fmt(total)} rows (rare attack classes kept in full). "
                   "Exact totals are on the Big Data Processing page.")

    with st.expander("🔧 Dataset filters", expanded=False):
        f1, f2, f3 = st.columns(3)
        labels = f1.multiselect("Traffic class", sorted(df[dp.TARGET_COL].unique()))
        ps = an.protocol_series(df)
        protocols = f2.multiselect("Protocol", sorted(ps.unique())) if ps is not None else []
        traffic = f3.selectbox("Traffic type", ["All", "Normal", "Malicious"])
        feats = an.numeric_columns(df)
        feat, rng = None, None
        if feats:
            g1, g2 = st.columns([1, 3])
            feat = g1.selectbox("Numeric filter column", ["(none)"] + feats)
            if feat != "(none)":
                lo, hi = float(df[feat].min()), float(df[feat].max())
                if lo < hi:
                    rng = g2.slider("Range", lo, hi, (lo, hi))
                else:
                    feat = None
            else:
                feat = None
    fdf = an.apply_filters(df, labels, protocols, traffic, feat, rng)
    if fdf.empty:
        st.warning("No records match the selected filters.")
        return
    k = an.compute_kpis(fdf)
    fdf = an.add_traffic_type(fdf)
    filtered = len(fdf) != len(df)

    c = st.columns(5)
    with c[0]: kpi("Total records", fmt(total if not filtered else k["total"]), "filtered view" if filtered else "in cleaned dataset")
    with c[1]: kpi("Normal traffic", fmt(k["normal"]), f"{100 - k['malicious_pct']:.1f}% of view", "green")
    with c[2]: kpi("Malicious traffic", fmt(k["malicious"]), f"{k['malicious_pct']:.1f}% of view", "red")
    with c[3]: kpi("Attack types", k["attack_types"], "distinct classes", "amber")
    with c[4]: kpi("Top attack", k["top_attack"], f"{fmt(k['top_attack_count'])} flows", "red")
    st.write("")

    a, b = st.columns([1, 1.4])
    with a:
        show_plot(viz.donut_traffic(k["normal"], k["malicious"]))
    with b:
        show_plot(viz.attack_bar(an.attack_distribution(fdf)))
    a, b = st.columns(2)
    with a:
        proto = an.protocol_distribution(fdf)
        if proto is not None:
            show_plot(viz.protocol_stacked(proto))
        else:
            st.info("No protocol column in this dataset.")
    with b:
        cols = an.key_numeric_columns(fdf, 15)
        if cols:
            sel = st.selectbox("Feature distribution", cols)
            show_plot(viz.feature_histogram(fdf, sel))

    a, b = st.columns(2)
    with a:
        st.subheader("Top attack categories")
        ta = an.top_attacks(fdf)
        show_df(ta) if len(ta) else st.info("No malicious traffic in the current view.")
    with b:
        ips = an.top_source_ips(fdf)
        if ips is not None:
            show_plot(viz.top_ips_bar(ips))
        else:
            st.subheader("Traffic profile: normal vs malicious (mean values)")
            show_df(an.class_profile(fdf))
    if ips is not None:
        st.subheader("Traffic profile: normal vs malicious (mean values)")
        show_df(an.class_profile(fdf))
    st.subheader("Traffic statistics")
    show_df(an.traffic_statistics(fdf))


# ======================================================================================
# Page: Intrusion Detection
# ======================================================================================
def page_intrusion():
    header("Intrusion Detection", "Random Forest classifier: Normal vs Malicious, or multiclass attack type.")
    s = require_processed()
    data_banner(s["is_synthetic"])
    df, total = load_clean()
    n_classes = df[dp.TARGET_COL].nunique()

    st.subheader("1 · Train")
    modes = [idet.MODE_MULTI, idet.MODE_BINARY] if n_classes > 2 else [idet.MODE_BINARY]
    c = st.columns(4)
    mode = c[0].radio("Classification mode", modes, format_func=lambda m: "Multiclass (attack type)" if m == idet.MODE_MULTI else "Binary (Normal / Malicious)")
    n_est = c[1].slider("Trees", 20, 400, 100, 10)
    depth = c[2].slider("Max depth (0 = unlimited)", 0, 40, 0)
    test = c[3].slider("Test split", 0.1, 0.4, 0.2, 0.05)
    max_rows = st.slider("Max rows used for training", 5_000, 500_000, min(max(len(df), 5_000), 150_000), 5_000)
    if n_classes <= 2:
        st.caption("The dataset only has two classes, so binary classification is used.")
    if st.button("🌲 Train Random Forest", type="primary"):
        with st.spinner("Training Random Forest ..."):
            try:
                ss.rf_bundle, ss.rf_metrics = idet.train_random_forest(
                    df, mode, n_est, depth or None, test, max_rows,
                    data_source="synthetic_sample" if s["is_synthetic"] else "user_dataset")
                ss.pred_df = ss.pred_info = None
            except Exception as e:
                st.error(f"Training failed: {e}")
                return
        st.success("Model trained and saved to models/random_forest.joblib. See **Model Evaluation** for the full report.")
    if ss.rf_metrics:
        m = ss.rf_metrics
        st.caption(f"Current model: {m['mode']} · {m['n_train']:,} training / {m['n_test']:,} test rows · trained {m['trained_at']} · "
                   f"data: {'SYNTHETIC sample' if m['data_source'] == 'synthetic_sample' else 'user dataset'}")
        c = st.columns(4)
        with c[0]: kpi("Accuracy", f"{m['accuracy']:.4f}", "held-out test set", "cyan")
        with c[1]: kpi("Precision", f"{m['precision_weighted']:.4f}", "weighted", "green")
        with c[2]: kpi("Recall", f"{m['recall_weighted']:.4f}", "weighted", "green")
        with c[3]: kpi("F1-score", f"{m['f1_weighted']:.4f}", "weighted", "cyan")

    st.divider()
    st.subheader("2 · Predict on test traffic")
    if not ss.rf_bundle:
        st.info("Train a model first.")
        return
    bundled = {"(upload my own file)": None}
    dp.ensure_samples()
    for f in sorted(dp.SAMPLE_DIR.glob("*_test.csv")):
        bundled[f"Synthetic test file: {f.name}"] = f
    default_idx = 0
    if ss.source and ss.source["synthetic"]:      # pre-select the bundled test file that matches the synthetic dataset
        prefix = ss.source["name"].split("_sample")[0]
        default_idx = next((i for i, k in enumerate(bundled) if prefix in k), 0)
    pick = st.selectbox("Test data", list(bundled), index=default_idx)
    up = st.file_uploader("Upload network traffic CSV to classify (same format as the training data)", type=["csv"]) if bundled[pick] is None else None
    raw = None
    if bundled[pick] is not None:
        raw = pd.read_csv(bundled[pick])
        st.caption("Use the test file that matches your training dataset style (CICIDS-style vs UNSW-style).")
    elif up is not None:
        raw = pd.read_csv(up, low_memory=False)
    if raw is not None and st.button("🔮 Classify traffic", type="primary"):
        with st.spinner("Predicting ..."):
            try:
                ss.pred_df, ss.pred_info = idet.predict(raw, ss.rf_bundle)
                dp.OUTPUT_DIR.mkdir(exist_ok=True)
                ss.pred_df.to_csv(dp.OUTPUT_DIR / "intrusion_predictions.csv", index=False)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                return
    if ss.pred_df is not None:
        p, info = ss.pred_df, ss.pred_info
        mal = int(p["predicted_malicious"].sum())
        c = st.columns(4)
        with c[0]: kpi("Records classified", fmt(len(p)), "", "cyan")
        with c[1]: kpi("Predicted normal", fmt(len(p) - mal), "", "green")
        with c[2]: kpi("Predicted malicious", fmt(mal), f"{mal / len(p) * 100:.1f}%", "red")
        with c[3]: kpi("Mean confidence", f"{p['confidence'].mean():.3f}", "max class probability", "amber")
        if info["missing_features"]:
            st.warning("Columns missing in the test file (filled with training medians): " + ", ".join(info["missing_features"][:10]))
        if info["note"]:
            st.info(info["note"])
        if info["evaluation"]:
            ev = info["evaluation"]
            st.success(f"The test file contains labels (`{ev['label_column']}`): accuracy {ev['accuracy']:.4f}, "
                       f"weighted precision {ev['precision_weighted']:.4f}, recall {ev['recall_weighted']:.4f}, "
                       f"F1 {ev['f1_weighted']:.4f} on {ev['n_samples']:,} rows.")
        dist = p["predicted_label"].value_counts().rename_axis("label").reset_index(name="count")
        dist["percent"] = (dist["count"] / len(p) * 100).round(2)
        a, b = st.columns([1.3, 1])
        with a:
            show_plot(viz.attack_bar(dist))
        with b:
            st.caption("Lowest-confidence predictions (worth a manual look)")
            show_df(p.nsmallest(10, "confidence")[["predicted_label", "confidence"]])
        st.caption("Prediction preview (sorted by confidence of malicious predictions first)")
        show_df(p.sort_values(["predicted_malicious", "confidence"], ascending=False).head(200))
        st.download_button("⬇ Download predictions (CSV)", an.to_csv_bytes(p), "intrusion_predictions.csv", "text/csv")


# ======================================================================================
# Page: Anomaly Detection
# ======================================================================================
def page_anomaly():
    header("Anomaly Detection", "Isolation Forest highlights unusual traffic - no labels required.")
    s = require_processed()
    data_banner(s["is_synthetic"])
    df, total = load_clean(300_000)
    c = st.columns(4)
    contamination = c[0].slider("Expected anomaly rate", 0.005, 0.30, 0.05, 0.005)
    n_est = c[1].slider("Trees", 50, 400, 100, 10)
    normal_only = c[2].checkbox("Learn from normal traffic only", value=False,
                                help="Semi-supervised: uses labels only to choose training rows.")
    if c[3].button("🚨 Run Isolation Forest", type="primary"):
        with st.spinner("Training Isolation Forest and scoring all records ..."):
            try:
                ss.iso_bundle = adet.train_isolation_forest(df, contamination, n_est, normal_only)
                ss.iso_df, ss.iso_result = adet.score_anomalies(df, ss.iso_bundle)
                dp.OUTPUT_DIR.mkdir(exist_ok=True)
                ss.iso_df.to_csv(dp.OUTPUT_DIR / "anomaly_results.csv", index=False)
            except Exception as e:
                st.error(f"Anomaly detection failed: {e}")
                return
    if ss.iso_df is None:
        st.info("Configure the parameters and run the detector.")
        return
    r, out = ss.iso_result, ss.iso_df
    c = st.columns(4)
    with c[0]: kpi("Records scored", fmt(r["n_rows"]), "", "cyan")
    with c[1]: kpi("Anomalies flagged", fmt(r["n_anomalies"]), f"{r['anomaly_rate'] * 100:.2f}%", "red")
    with c[2]: kpi("Score threshold", f"{r['threshold']:.3f}", "higher = more unusual", "amber")
    with c[3]: kpi("Mean score", f"{out['anomaly_score'].mean():.3f}", "", "green")
    lab = r["against_labels"]
    if lab:
        st.markdown("**Agreement with the ground-truth labels** (computed, not assumed): "
                    f"ROC-AUC **{lab['roc_auc']:.3f}** · precision **{lab['precision']:.3f}** · recall **{lab['recall']:.3f}** · "
                    f"F1 **{lab['f1']:.3f}** (malicious share of data: {lab['malicious_share'] * 100:.1f}%)")
    a, b = st.columns(2)
    with a:
        show_plot(viz.anomaly_hist(out["anomaly_score"], r["threshold"], out[dp.BINARY_COL] if dp.BINARY_COL in out else None))
    with b:
        nums = an.key_numeric_columns(out, 15)
        if len(nums) >= 2:
            x = st.selectbox("X axis", nums, index=0)
            y = st.selectbox("Y axis", nums, index=1)
            show_plot(viz.anomaly_scatter(out, x, y))
    st.subheader("Most suspicious records")
    top = out.sort_values("anomaly_score", ascending=False).head(100)
    first = ["anomaly_score", "is_anomaly", dp.TARGET_COL] + [c for c in an.key_numeric_columns(out, 6)]
    view = top[[c for c in dict.fromkeys(first) if c in top.columns]]
    st.dataframe(view.style.apply(lambda row: ["background-color: rgba(255,77,94,.22)" if row["is_anomaly"] else "" for _ in row], axis=1),
                 hide_index=True)
    st.download_button("⬇ Download anomaly results (CSV)", an.to_csv_bytes(out), "anomaly_results.csv", "text/csv")


# ======================================================================================
# Page: Model Evaluation
# ======================================================================================
def page_evaluation():
    header("Model Evaluation", "Metrics of the Random Forest on a held-out test split - all values are computed, none are fixed.")
    m = ss.rf_metrics
    if not m:
        st.info("Train a model on the **Intrusion Detection** page first.")
        return
    data_banner(m["data_source"] == "synthetic_sample")
    st.caption(f"Mode: {m['mode']} · {m['n_train']:,} training rows · {m['n_test']:,} test rows · {m['n_features']} features · "
               f"{m['n_estimators']} trees · trained {m['trained_at']}")
    c = st.columns(4)
    with c[0]: kpi("Accuracy", f"{m['accuracy']:.4f}", "", "cyan")
    with c[1]: kpi("Precision", f"{m['precision_weighted']:.4f}", f"macro {m['precision_macro']:.4f}", "green")
    with c[2]: kpi("Recall", f"{m['recall_weighted']:.4f}", f"macro {m['recall_macro']:.4f}", "green")
    with c[3]: kpi("F1-score", f"{m['f1_weighted']:.4f}", f"macro {m['f1_macro']:.4f}", "cyan")
    st.caption("Precision / recall / F1 are support-weighted averages over all classes; macro averages treat every class equally.")
    if "binary_view" in m:
        bv = m["binary_view"]
        st.markdown(f"**Normal-vs-malicious view of the multiclass model:** accuracy {bv['accuracy']:.4f} · precision {bv['precision']:.4f} · "
                    f"detection rate (recall) {bv['recall']:.4f} · F1 {bv['f1']:.4f} · false-positive rate {bv['false_positive_rate']:.4f}")
    a, b = st.columns([1.2, 1])
    with a:
        norm = st.toggle("Normalise confusion matrix by row", value=False)
        show_plot(viz.confusion_heatmap(m["confusion_matrix"], m["labels"], norm))
    with b:
        show_plot(viz.importance_bar(m["feature_importance"]))
    st.subheader("Classification report")
    rep = pd.DataFrame(m["report"]).T.reset_index().rename(columns={"index": "class"})
    rep[["precision", "recall", "f1-score"]] = rep[["precision", "recall", "f1-score"]].round(4)
    rep["support"] = rep["support"].round(0).astype(int)
    show_df(rep)
    st.download_button("⬇ Download classification report (CSV)", an.to_csv_bytes(rep), "classification_report.csv", "text/csv")
    if m["classes_dropped_too_rare"]:
        st.warning("Classes with fewer than 2 samples were excluded: " + ", ".join(m["classes_dropped_too_rare"]))
    if ss.iso_result and ss.iso_result["against_labels"]:
        st.subheader("Isolation Forest vs labels")
        st.json(ss.iso_result["against_labels"])


# ======================================================================================
# Page: Reports
# ======================================================================================
def page_reports():
    header("Reports & Exports", "Download cleaned data, predictions and analytical summaries as CSV.")
    st.subheader("Cleaned dataset")
    s = ss.proc
    if s and Path(s["output_path"]).exists():
        csv_path = dp.OUTPUT_DIR / "cleaned_dataset.csv"
        st.write(f"{fmt(s['final_rows'])} rows · {s['final_cols']} columns · Parquet: `{s['output_path']}`")
        if st.button("Create cleaned CSV"):
            with st.spinner("Streaming Parquet to CSV ..."):
                rows = dp.export_cleaned_csv(s["output_path"], csv_path)
            st.success(f"Wrote {fmt(rows)} rows to {csv_path}")
        pq_file = Path(s["output_path"])
        if pq_file.is_file() and pq_file.stat().st_size < 300 * 1024 * 1024:
            st.download_button("⬇ Download cleaned dataset (Parquet)", pq_file.read_bytes(), "cleaned_dataset.parquet",
                               "application/octet-stream", key="dl_parquet")
        if csv_path.exists():
            if csv_path.stat().st_size < 300 * 1024 * 1024:
                st.download_button("⬇ Download cleaned dataset (CSV)", csv_path.read_bytes(), "cleaned_dataset.csv", "text/csv")
            else:
                st.info(f"The file is large - take it directly from `{csv_path}`.")
    else:
        st.info("Run **Big Data Processing** to create a cleaned dataset.")

    st.subheader("Intrusion detection predictions")
    if ss.pred_df is not None:
        st.download_button("⬇ Download predictions (CSV)", an.to_csv_bytes(ss.pred_df), "intrusion_predictions.csv", "text/csv", key="dl_pred")
    else:
        st.caption("No predictions yet - classify a test file on the Intrusion Detection page.")

    st.subheader("Anomaly detection results")
    if ss.iso_df is not None:
        st.download_button("⬇ Download anomaly results (CSV)", an.to_csv_bytes(ss.iso_df), "anomaly_results.csv", "text/csv", key="dl_iso")
    else:
        st.caption("No anomaly results yet - run Isolation Forest on the Anomaly Detection page.")

    st.subheader("Analytical summaries")
    if s and Path(s["output_path"]).exists():
        tables = an.sql_summary_tables(s["output_path"])      # exact, full dataset, DuckDB SQL
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, t in tables.items():
                z.writestr(f"{name}.csv", an.to_csv_bytes(t))
        dp.OUTPUT_DIR.mkdir(exist_ok=True)
        for name, t in tables.items():
            (dp.OUTPUT_DIR / f"summary_{name}.csv").write_bytes(an.to_csv_bytes(t))
        st.download_button("⬇ Download all summaries (ZIP of CSVs)", buf.getvalue(), "cybersentinel_summaries.zip", "application/zip")
        for i, (name, t) in enumerate(tables.items()):
            with st.expander(name.replace("_", " ").title()):
                show_df(t)
                st.download_button(f"⬇ {name}.csv", an.to_csv_bytes(t), f"{name}.csv", "text/csv", key=f"dl_{i}")
        st.caption("Computed by DuckDB over the full cleaned dataset. Files are also saved in the project's outputs/ folder.")
    else:
        st.info("Summaries are created from the cleaned dataset.")


# ======================================================================================
# Router
# ======================================================================================
{"Data Source": page_source, "Dataset Explorer": page_explorer, "Big Data Processing": page_processing,
 "Security Dashboard": page_dashboard, "Intrusion Detection": page_intrusion, "Anomaly Detection": page_anomaly,
 "Model Evaluation": page_evaluation, "Reports": page_reports}[page]()
