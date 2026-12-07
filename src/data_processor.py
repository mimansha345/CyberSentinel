"""
data_processor.py
=================
Data-processing layer of CyberSentinel: Polars (lazy CSV ingestion, cleaning, feature
engineering, Parquet export) + DuckDB (SQL analytics on the cleaned Parquet file).
Pure Python wheels - no Java / JVM is required anywhere.

Responsibilities
----------------
* Read (possibly very large) CSV files / folders / globs lazily with Polars.
* Standardise column names (CICIDS2017 and UNSW-NB15 use very different naming).
* Detect the target (label) column automatically.
* Clean the data (empty strings, NaN / Infinity, missing values, negative counters,
  duplicates), engineer features and save the result as Parquet.
* Generate small SYNTHETIC sample datasets so the app can be tried immediately.
* A few pandas helpers so that test files uploaded for prediction get exactly the same
  treatment as the training data.
"""
from __future__ import annotations

import glob
import json
import os
import re
import csv
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "data" / "sample"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

CLEAN_PARQUET = PROCESSED_DIR / "cleaned.parquet"
SUMMARY_JSON = PROCESSED_DIR / "processing_summary.json"

TARGET_COL = "target_label"   # cleaned class name (e.g. "DDoS", "Normal")
BINARY_COL = "is_malicious"   # 0 = normal, 1 = malicious

BENIGN_VALUES = ["benign", "normal", "0", "legitimate", "none", "background", "false", "no attack", "-"]

# Candidate label columns in order of preference (names are already normalised).
LABEL_CANDIDATES = ["attack_cat", "attack_category", "label", "class", "attack",
                    "attack_type", "target", "category", "type"]

# Column names that are (or contain) the answer, so they must never be used as features.
LABEL_LIKE = {"label", "attack_cat", "attack_category", "class", "attack", "attack_type",
              "target", "category", "type", "target_label", "is_malicious"}

ID_COLS = {"id", "flow_id", "unnamed_0", "index"}

# Counters that cannot be negative (a negative value is invalid, not just unusual).
NONNEG_REGEX = re.compile(r"^(flow_duration|dur|total_fwd_packets|total_backward_packets|spkts|dpkts|sbytes|dbytes)$")

PROTOCOL_COLS = ["protocol", "proto", "protocol_type"]
SOURCE_IP_COLS = ["source_ip", "src_ip", "srcip"]

# Aliases used for feature engineering (CICIDS2017 name first, UNSW-NB15 name second).
FE_ALIASES = {
    "duration": ["flow_duration", "dur"],
    "fwd_pkts": ["total_fwd_packets", "spkts"],
    "bwd_pkts": ["total_backward_packets", "dpkts"],
    "fwd_bytes": ["total_length_of_fwd_packets", "sbytes"],
    "bwd_bytes": ["total_length_of_bwd_packets", "dbytes"],
}


# --------------------------------------------------------------------------------------
# Name helpers
# --------------------------------------------------------------------------------------
def normalize_name(name) -> str:
    """' Flow Bytes/s' -> 'flow_bytes_s'; 'Label' -> 'label'."""
    s = re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")
    return s or "col"


def dedupe_names(names):
    seen, out = {}, []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 1
            out.append(n)
    return out


def detect_label_column(columns):
    """Return the most likely target column from a list of (normalised) column names."""
    cols = [normalize_name(c) for c in columns]
    for cand in LABEL_CANDIDATES:
        if cand in cols:
            return cand
    for c in cols:
        if c.endswith("label"):
            return c
    return None


def is_benign_value(v) -> bool:
    return str(v).strip().lower() in BENIGN_VALUES


def _resolve_aliases(columns):
    cols = set(columns)
    return {k: next((a for a in v if a in cols), None) for k, v in FE_ALIASES.items()}


# --------------------------------------------------------------------------------------
# Dataset header / path helpers
# --------------------------------------------------------------------------------------
def resolve_csv_files(path):
    """List the CSV files a path (file, folder or glob) refers to."""
    p = str(path)
    if os.path.isdir(p):
        files = sorted(glob.glob(os.path.join(p, "*.csv"))) or sorted(f for f in glob.glob(os.path.join(p, "*")) if os.path.isfile(f))
    elif os.path.isfile(p):
        files = [p]
    else:
        files = sorted(f for f in glob.glob(p) if os.path.isfile(f))
    if not files:
        raise FileNotFoundError(f"No CSV file found at: {p}")
    return files


def read_header(path):
    """Raw header of the first CSV file, read with the csv module (instant)."""
    f = resolve_csv_files(path)[0]
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(f, "r", encoding=enc, newline="") as fh:
                return next(csv.reader(fh))
        except UnicodeDecodeError as e:
            last = e
        except StopIteration:
            raise ValueError(f"The file is empty: {f}")
    raise last


def get_column_names(path):
    """Standardised column names of a CSV dataset (header only)."""
    return dedupe_names([normalize_name(c) for c in read_header(path)])


def dataset_info(path) -> dict:
    files = resolve_csv_files(path)
    cols = get_column_names(path)
    return {"files": len(files), "first_file": os.path.basename(files[0]), "columns": cols,
            "size_mb": round(sum(os.path.getsize(f) for f in files) / 1_048_576, 2),
            "suggested_label": detect_label_column(cols)}


# --------------------------------------------------------------------------------------
# Processing engine: Polars (lazy cleaning) + DuckDB (SQL analytics). No Java / JVM needed.
# --------------------------------------------------------------------------------------
ENGINE_NAME = "Polars + DuckDB"
EAGER_MB = 300          # inputs up to this size are parsed once and kept in memory; bigger ones stay lazy / streaming
BAD_TEXT = ["", "nan", "infinity", "-infinity", "inf", "-inf"]


def engine_info() -> dict:
    import duckdb
    import polars
    return {"name": ENGINE_NAME, "polars": polars.__version__, "duckdb": duckdb.__version__,
            "python": sys.version.split()[0]}


def _sql_str(p) -> str:
    return Path(p).as_posix().replace("'", "''")


def duck_connect(parquet_path):
    """In-memory DuckDB connection with the cleaned Parquet file exposed as the view `traffic`."""
    import duckdb
    con = duckdb.connect()
    con.execute(f"CREATE VIEW traffic AS SELECT * FROM read_parquet('{_sql_str(parquet_path)}')")
    return con


def _collect(lf):
    """Collect a LazyFrame with the streaming engine when available."""
    try:
        return lf.collect(engine="streaming")
    except Exception:
        return lf.collect()


def _n(lf) -> int:
    import polars as pl
    return int(lf.select(pl.len()).collect().item())


def check_input_path(path):
    resolve_csv_files(path)


def scan_csv_polars(path):
    """Lazy scan of CSV file(s). Everything is read as text first so that 'Infinity', 'NaN' and other
    dirty values never break type inference; numeric repair happens explicitly afterwards."""
    import polars as pl
    files = resolve_csv_files(path)
    lf = pl.scan_csv(files if len(files) > 1 else files[0], infer_schema_length=0,
                     encoding="utf8-lossy", truncate_ragged_lines=True)
    old = lf.collect_schema().names()
    new = dedupe_names([normalize_name(c) for c in old])
    if old != new:
        lf = lf.rename(dict(zip(old, new)))
    return lf, files


def _detect_numeric(sample, exclude=()):
    """Text columns where >=95% of the non-empty values parse as numbers."""
    import polars as pl
    out = []
    for c in sample.columns:
        if c in exclude:
            continue
        s = sample[c]
        nn = s.drop_nulls().len()
        if nn and s.cast(pl.Float64, strict=False).drop_nulls().len() / nn >= 0.95:
            out.append(c)
    return out


def _engineer_polars(lf):
    """Add traffic features if the base columns exist. Returns (lazyframe, [new columns])."""
    import polars as pl
    r = _resolve_aliases(lf.collect_schema().names())
    new = []
    first = []
    if r["fwd_pkts"] and r["bwd_pkts"]:
        f, b = pl.col(r["fwd_pkts"]).cast(pl.Float64), pl.col(r["bwd_pkts"]).cast(pl.Float64)
        first += [(f + b).alias("total_packets"), (f / (b + 1.0)).alias("fwd_bwd_packet_ratio")]
    if r["fwd_bytes"] and r["bwd_bytes"]:
        f, b = pl.col(r["fwd_bytes"]).cast(pl.Float64), pl.col(r["bwd_bytes"]).cast(pl.Float64)
        first += [(f + b).alias("total_bytes"), (f / (b + 1.0)).alias("fwd_bwd_byte_ratio")]
    existing = set(lf.collect_schema().names())
    first = [e for e in first if e.meta.output_name() not in existing]
    if first:
        lf = lf.with_columns(first)
        new += [e.meta.output_name() for e in first]
    names = set(lf.collect_schema().names())
    second = []
    if {"total_packets", "total_bytes"} <= names and "bytes_per_packet" not in names:
        second.append((pl.col("total_bytes") / pl.max_horizontal(pl.col("total_packets"), pl.lit(1.0))).alias("bytes_per_packet"))
    if r["duration"] and "total_packets" in names and "packets_per_duration" not in names:
        d = pl.col(r["duration"]).cast(pl.Float64)
        second.append(pl.when(d > 0).then(pl.col("total_packets") / d).otherwise(0.0).alias("packets_per_duration"))
    if second:
        lf = lf.with_columns(second)
        new += [e.meta.output_name() for e in second]
    return lf, new


# --------------------------------------------------------------------------------------
# Loading / exporting the cleaned Parquet (DuckDB)
# --------------------------------------------------------------------------------------
def _remove(path: Path):
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def load_processed(path=CLEAN_PARQUET, max_rows: int | None = 500_000, seed: int = 42):
    """Load the cleaned Parquet data as pandas through DuckDB. Large data is stratified-sampled
    (rare attack classes are kept in full). Returns (dataframe, total_rows_in_parquet)."""
    con = duck_connect(path)
    try:
        total = int(con.execute("SELECT COUNT(*) FROM traffic").fetchone()[0])
        if max_rows is None or total <= max_rows:
            return con.execute("SELECT * FROM traffic").df(), total
        counts = con.execute(f"SELECT {TARGET_COL}, COUNT(*) FROM traffic GROUP BY 1").fetchall()
        frac = max_rows / total
        cases = " ".join("WHEN '%s' THEN %s" % (str(l).replace("'", "''"), 1.0 if c * frac < 2000 else frac) for l, c in counts)
        con.execute(f"SELECT setseed({(seed % 100) / 100.0})")
        df = con.execute(f"SELECT * FROM traffic WHERE random() < CASE {TARGET_COL} {cases} ELSE 1.0 END").df()
        return df, total
    finally:
        con.close()


def export_cleaned_csv(parquet_path, csv_path) -> int:
    """Stream the cleaned Parquet data into a CSV file with DuckDB (works for datasets larger than RAM)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    con = duck_connect(parquet_path)
    try:
        con.execute(f"COPY (SELECT * FROM traffic) TO '{_sql_str(csv_path)}' (HEADER, DELIMITER ',')")
        return int(con.execute("SELECT COUNT(*) FROM traffic").fetchone()[0])
    finally:
        con.close()


# --------------------------------------------------------------------------------------
# Dataset exploration (Polars lazy)
# --------------------------------------------------------------------------------------
def explore_dataset(path, preview_rows: int = 100, sample_rows: int = 50_000) -> dict:
    """Row/column counts, missing values, duplicates, dtypes and statistics, computed with Polars."""
    import polars as pl

    lf, files = scan_csv_polars(path)
    names = lf.collect_schema().names()
    total_rows = _n(lf)
    miss = lf.select([(pl.col(c).is_null() | pl.col(c).str.strip_chars().str.to_lowercase().is_in(BAD_TEXT)).sum().alias(c)
                      for c in names]).collect().row(0, named=True)
    missing_df = (pd.DataFrame({"column": list(miss), "missing_or_invalid": [int(v or 0) for v in miss.values()]})
                  .assign(percent=lambda d: (d["missing_or_invalid"] / max(total_rows, 1) * 100).round(3))
                  .sort_values("missing_or_invalid", ascending=False).reset_index(drop=True))
    duplicates = total_rows - _n(lf.unique())

    sample = lf.head(sample_rows).collect()
    num = _detect_numeric(sample)
    typed = sample.with_columns([pl.col(c).str.strip_chars().cast(pl.Float64, strict=False) for c in num])
    dtypes_df = pd.DataFrame({"column": names, "data_type": [str(typed.schema[c]) for c in names]})
    stats_src = typed.select(num).to_pandas().replace([np.inf, -np.inf], np.nan) if num else pd.DataFrame()
    stats = stats_src.describe().T.round(4).reset_index().rename(columns={"index": "column"}) if not stats_src.empty else pd.DataFrame()
    return {
        "path": str(path), "engine": ENGINE_NAME, "total_rows": int(total_rows), "total_columns": len(names),
        "missing_total": int(missing_df["missing_or_invalid"].sum()), "duplicates": int(duplicates),
        "missing": missing_df, "dtypes": dtypes_df, "preview": typed.head(preview_rows).to_pandas(),
        "stats": stats, "sample_rows": int(sample.height), "suggested_label": detect_label_column(names),
    }


# --------------------------------------------------------------------------------------
# The Polars cleaning / feature-engineering pipeline
# --------------------------------------------------------------------------------------
def process_dataset(input_path, label_col: str | None = None, output_dir=PROCESSED_DIR,
                    is_synthetic: bool = False, max_null_ratio: float = 0.6, log=None) -> dict:
    """Full cleaning pipeline (Polars lazy + DuckDB statistics). Saves Parquet and returns a JSON-safe summary."""
    import polars as pl

    t0 = time.time()
    steps = []

    def note(step, detail):
        steps.append({"step": step, "detail": detail})
        if log:
            log(f"{step}: {detail}")

    lf, files = scan_csv_polars(input_path)
    cols = lf.collect_schema().names()
    label_col = normalize_name(label_col) if label_col else detect_label_column(cols)
    if not label_col or label_col not in cols:
        raise ValueError("Target column not found. Please select the label column manually.")
    size_mb = sum(os.path.getsize(f) for f in files) / 1_048_576
    eager = size_mb <= EAGER_MB

    raw_rows, raw_cols = _n(lf), len(cols)
    note("1. Load CSV (Polars lazy scan)", f"{raw_rows:,} rows x {raw_cols} columns from {len(files)} file(s); column names standardised")

    # ---- Standardise: drop id columns, trim text, empty -> null, numeric repair
    drop_ids = [c for c in cols if c in ID_COLS and c != label_col]
    if drop_ids:
        lf = lf.drop(drop_ids)
    names = lf.collect_schema().names()
    lf = lf.with_columns([pl.when(pl.col(c).str.strip_chars() == "").then(None).otherwise(pl.col(c).str.strip_chars()).alias(c) for c in names])
    sample = lf.head(100_000).collect()
    num_cols = _detect_numeric(sample, {label_col})
    if num_cols:
        lf = lf.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in num_cols])
    note("2. Type repair", f"{len(num_cols)} column(s) converted from text to numbers (e.g. 'Infinity', 'NaN' strings handled)"
         + (f"; identifier columns dropped: {', '.join(drop_ids)}" if drop_ids else ""))

    # ---- Target column -> target_label + is_malicious
    lab = pl.col(label_col).str.replace_all(r"[^\x20-\x7E]", "-").str.replace(r"^(-?\d+)\.0+$", "${1}")
    if label_col == "attack_cat":          # UNSW-NB15 leaves attack_cat empty for normal traffic
        lab = lab.fill_null("Normal")
    lf = lf.with_columns(lab.alias(TARGET_COL))
    if label_col != TARGET_COL:
        lf = lf.drop(label_col)
    if eager:                               # parse the CSV once, then every later step is fast
        lf = _collect(lf).lazy()
    no_label_removed = _n(lf.filter(pl.col(TARGET_COL).is_null()))
    lf = lf.filter(pl.col(TARGET_COL).is_not_null())
    distinct = lf.select(pl.col(TARGET_COL).unique()).head(201).collect()[TARGET_COL].to_list()
    if len(distinct) > 100:
        raise ValueError(f"Column '{label_col}' has more than 100 distinct values - it does not look like a class label. "
                         "Please choose another target column.")
    if distinct and set(distinct) <= {"0", "1"}:
        lf = lf.with_columns(pl.when(pl.col(TARGET_COL) == "0").then(pl.lit("Normal"))
                             .when(pl.col(TARGET_COL) == "1").then(pl.lit("Malicious")).otherwise(pl.col(TARGET_COL)).alias(TARGET_COL))
    lf = lf.with_columns((~pl.col(TARGET_COL).str.to_lowercase().is_in(BENIGN_VALUES)).cast(pl.Int8).alias(BINARY_COL))
    note("3. Target column", f"'{label_col}' -> '{TARGET_COL}' ({len(distinct)} classes) and binary '{BINARY_COL}'")

    # ---- Quality scan: NaN/Infinity -> null, count missing per column
    feat = [c for c in lf.collect_schema().names() if c not in (TARGET_COL, BINARY_COL)]
    float_feats = [c for c in feat if c in num_cols]
    invalid_cells = 0
    if float_feats:
        row = lf.select([(pl.col(c).is_nan() | pl.col(c).is_infinite()).fill_null(False).sum().alias(c) for c in float_feats]).collect().row(0)
        invalid_cells = int(sum(row))
        lf = lf.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in float_feats])
    bad = {k: int(v or 0) for k, v in lf.select([pl.col(c).null_count().alias(c) for c in feat]).collect().row(0, named=True).items()}
    missing_before = int(sum(bad.values()))
    note("4. Quality scan", f"{missing_before:,} missing/invalid cells ({invalid_cells:,} are NaN/Infinity)")

    # ---- Drop very sparse columns, invalid rows, duplicates
    sparse = [c for c in feat if bad[c] / max(raw_rows, 1) > max_null_ratio]
    if sparse:
        lf = lf.drop(sparse)
        feat = [c for c in feat if c not in sparse]
        float_feats = [c for c in float_feats if c not in sparse]
    note("5. Invalid values", f"NaN/Infinity -> null; {len(sparse)} column(s) dropped for >{int(max_null_ratio*100)}% missing"
         + (f" ({', '.join(sparse)})" if sparse else ""))

    neg_cols = [c for c in float_feats if NONNEG_REGEX.match(c)]
    neg_removed = 0
    if neg_cols:
        before = _n(lf)
        lf = lf.filter(pl.all_horizontal([(pl.col(c).is_null() | (pl.col(c) >= 0)) for c in neg_cols]))
        neg_removed = before - _n(lf)
    note("6. Invalid rows", f"{no_label_removed:,} rows without label and {neg_removed:,} rows with negative counters/durations removed")

    before = _n(lf)
    lf = lf.unique(maintain_order=True)
    after = _n(lf)
    dup_removed = before - after
    note("7. Duplicates", f"{dup_removed:,} duplicate rows removed")

    # ---- Impute
    num_missing = [c for c in float_feats if bad[c] > 0]
    str_missing = [c for c in feat if c not in num_cols and bad[c] > 0]
    if num_missing:
        meds = lf.select([pl.col(c).median().alias(c) for c in num_missing]).collect().row(0, named=True)
        lf = lf.with_columns([pl.col(c).fill_null(float(meds[c]) if meds[c] is not None else 0.0) for c in num_missing])
    if str_missing:
        lf = lf.with_columns([pl.col(c).fill_null("unknown") for c in str_missing])
    note("8. Imputation", f"{len(num_missing)} numeric column(s) filled with median, {len(str_missing)} text column(s) with 'unknown'")

    # ---- Whole-number columns become integers again (ports, protocol codes, packet counts ...)
    if float_feats:
        chk = lf.select([((pl.col(c) == pl.col(c).round(0)) & (pl.col(c).abs() < 9e15)).all().alias(c) for c in float_feats]).collect().row(0, named=True)
        ints = [c for c, ok in chk.items() if ok]
        if ints:
            lf = lf.with_columns([pl.col(c).cast(pl.Int64) for c in ints])

    # ---- Feature engineering
    lf, new_feats = _engineer_polars(lf)
    note("9. Feature engineering", f"added: {', '.join(new_feats) if new_feats else 'none (required base columns not present)'}")

    # ---- Save Parquet
    out_path = Path(output_dir) / "cleaned.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _remove(out_path)
    if eager:
        _collect(lf).write_parquet(out_path)
    else:
        try:
            lf.sink_parquet(out_path)           # streaming write: never holds the whole dataset in memory
        except Exception:
            _remove(out_path)
            _collect(lf).write_parquet(out_path)

    # ---- Traffic statistics with DuckDB SQL
    from . import analytics as an
    kp = an.sql_kpis(out_path)
    label_counts = [{"label": str(r["label"]), "count": int(r["count"])} for r in an.sql_attack_distribution(out_path).to_dict("records")]
    proto = an.sql_protocol_counts(out_path)
    stats = an.sql_numeric_summary(out_path, 15)
    final_rows = kp["total"]
    final_cols = len(lf.collect_schema().names())
    note("10. Save Parquet", f"{out_path.name} ({final_rows:,} rows x {final_cols} columns, written by Polars)")
    note("11. Traffic statistics (DuckDB SQL)", f"{len(label_counts)} classes, {len(proto)} protocol values, {len(stats[0]) - 1 if stats else 0} numeric columns summarised")

    summary = {
        "input_path": str(input_path), "label_col": label_col, "is_synthetic": bool(is_synthetic), "engine": ENGINE_NAME,
        "raw_rows": int(raw_rows), "raw_cols": int(raw_cols), "final_rows": int(final_rows), "final_cols": int(final_cols),
        "duplicates_removed": int(dup_removed), "missing_cells_before": missing_before,
        "invalid_values_replaced": invalid_cells, "rows_removed_negative": int(neg_removed),
        "rows_removed_no_label": int(no_label_removed), "columns_dropped": sparse + drop_ids,
        "engineered_features": new_feats, "normal_count": kp["normal"], "malicious_count": kp["malicious"],
        "label_counts": label_counts, "protocol_counts": proto, "summary_stats": stats, "steps": steps,
        "output_path": str(out_path), "parquet_writer": "polars", "seconds": round(time.time() - t0, 2),
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(Path(output_dir) / "processing_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def load_summary(path=SUMMARY_JSON):
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------------------
# pandas helpers (used for uploaded test data so it matches the training pipeline)
# --------------------------------------------------------------------------------------
def coerce_numeric_pandas(df: pd.DataFrame, exclude=()) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in exclude or pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
            continue
        s = out[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
        conv = pd.to_numeric(s, errors="coerce")
        nn = s.notna().sum()
        if nn > 0 and conv.notna().sum() / nn >= 0.95:
            out[c] = conv
    return out


def engineer_features_pandas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    r = _resolve_aliases(out.columns)
    if r["fwd_pkts"] and r["bwd_pkts"]:
        f, b = out[r["fwd_pkts"]].astype(float), out[r["bwd_pkts"]].astype(float)
        out["total_packets"] = f + b
        out["fwd_bwd_packet_ratio"] = f / (b + 1.0)
    if r["fwd_bytes"] and r["bwd_bytes"]:
        f, b = out[r["fwd_bytes"]].astype(float), out[r["bwd_bytes"]].astype(float)
        out["total_bytes"] = f + b
        out["fwd_bwd_byte_ratio"] = f / (b + 1.0)
    if "total_packets" in out and "total_bytes" in out:
        out["bytes_per_packet"] = out["total_bytes"] / out["total_packets"].clip(lower=1.0)
    if r["duration"] and "total_packets" in out:
        d = out[r["duration"]].astype(float)
        out["packets_per_duration"] = np.where(d > 0, out["total_packets"] / d.where(d > 0, 1.0), 0.0)
    return out


def prepare_inference_frame(df: pd.DataFrame, add_features: bool = True) -> pd.DataFrame:
    """Normalise names, repair numeric columns, replace Infinity and add engineered features."""
    out = df.copy()
    out.columns = dedupe_names([normalize_name(c) for c in out.columns])
    label = detect_label_column(out.columns)
    out = coerce_numeric_pandas(out, exclude=set(LABEL_LIKE) | ({label} if label else set()))
    num = out.select_dtypes(include="number").columns
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    return engineer_features_pandas(out) if add_features else out


def clean_labels_pandas(series: pd.Series) -> pd.Series:
    """Same label cleaning as the Polars pipeline, for pandas data."""
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s):
        s = s.dropna().astype("int64").astype(str).reindex(series.index)
    s = s.astype(object).where(s.notna(), None)
    s = s.map(lambda v: re.sub(r"[^\x20-\x7E]", "-", str(v).strip()) if v is not None else None)
    s = s.map(lambda v: None if v in (None, "", "nan", "None") else v)
    vals = set(s.dropna().unique())
    if vals and vals <= {"0", "1"}:
        s = s.map({"0": "Normal", "1": "Malicious"})
    return s


# --------------------------------------------------------------------------------------
# Uploads
# --------------------------------------------------------------------------------------
def save_uploads(files) -> Path:
    """Persist Streamlit uploaded files. One file -> that file's path; several -> a folder that is read as one dataset."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if len(files) == 1:
        target_dir = UPLOAD_DIR
    else:
        first = normalize_name(Path(files[0].name).stem)
        target_dir = UPLOAD_DIR / f"{first}_plus{len(files) - 1}"
        target_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = target_dir / re.sub(r"[^\w.\-]", "_", f.name)
        if not dest.exists() or dest.stat().st_size != f.size:
            with open(dest, "wb") as out:
                out.write(f.getbuffer())
    return (target_dir / re.sub(r"[^\w.\-]", "_", files[0].name)) if len(files) == 1 else target_dir


# --------------------------------------------------------------------------------------
# SYNTHETIC sample data generators
# --------------------------------------------------------------------------------------
def _ip(rng, n, prefix="192.168.10."):
    return np.char.add(prefix, rng.integers(2, 250, n).astype(str))


def _cicids_style(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    classes = ["BENIGN", "DDoS", "PortScan", "DoS Hulk", "Bot", "FTP-Patator", "Web Attack - Brute Force"]
    probs = [0.62, 0.12, 0.10, 0.07, 0.04, 0.03, 0.02]
    labels = rng.choice(classes, size=n, p=probs)
    prof = labels.copy()
    prof[(labels != "BENIGN") & (rng.random(n) < 0.06)] = "BENIGN"                     # stealthy attacks
    odd = (labels == "BENIGN") & (rng.random(n) < 0.015)                                # unusual normal flows
    prof[odd] = rng.choice(classes[1:], size=int(odd.sum()))

    common = [80, 443, 53, 22, 8080, 123, 3389]
    P = {
        "BENIGN": dict(dur=(11.5, 2.2), fwd=6, bwd=5, fl=(4.5, .9), bl=(5.5, 1.0), syn=.1, ack=.6, psh=.35,
                       ports=lambda k: np.where(rng.random(k) < .85, rng.choice(common, k), rng.integers(1024, 65535, k))),
        "DDoS": dict(dur=(10.5, 1.5), fwd=3, bwd=.6, fl=(3.8, .5), bl=(4.5, .6), syn=.1, ack=.3, psh=.8,
                     ports=lambda k: np.full(k, 80)),
        "PortScan": dict(dur=(6, 1.2), fwd=.4, bwd=.3, fl=(2.5, .7), bl=(2.0, .8), syn=.9, ack=.05, psh=.01,
                         ports=lambda k: rng.integers(1, 65535, k)),
        "DoS Hulk": dict(dur=(14, 1.5), fwd=8, bwd=6, fl=(5.0, .6), bl=(7.2, .6), syn=.1, ack=.8, psh=.6,
                         ports=lambda k: np.full(k, 80)),
        "Bot": dict(dur=(13, 1.0), fwd=3, bwd=2, fl=(4.2, .4), bl=(4.8, .4), syn=.1, ack=.7, psh=.5,
                    ports=lambda k: rng.choice([8080, 6667, 443, 8443], k)),
        "FTP-Patator": dict(dur=(12, .8), fwd=12, bwd=10, fl=(3.9, .3), bl=(4.2, .3), syn=.1, ack=.8, psh=.9,
                            ports=lambda k: np.full(k, 21)),
        "Web Attack - Brute Force": dict(dur=(13.2, .9), fwd=14, bwd=12, fl=(5.3, .5), bl=(5.6, .5), syn=.1, ack=.8, psh=.7,
                                         ports=lambda k: np.full(k, 80)),
    }
    dur, fwd, bwd = np.zeros(n), np.zeros(n), np.zeros(n)
    fl, bl, port = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    syn, ack, psh = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for cls, p in P.items():
        idx = np.where(prof == cls)[0]
        k = len(idx)
        if k == 0:
            continue
        dur[idx] = rng.lognormal(*p["dur"], k)
        fwd[idx] = rng.poisson(p["fwd"], k) + 1
        bwd[idx] = rng.poisson(p["bwd"], k)
        fl[idx] = rng.lognormal(*p["fl"], k)
        bl[idx] = rng.lognormal(*p["bl"], k) * (bwd[idx] > 0)
        port[idx] = p["ports"](k)
        syn[idx] = rng.random(k) < p["syn"]
        ack[idx] = rng.random(k) < p["ack"]
        psh[idx] = rng.random(k) < p["psh"]
    dur = np.round(dur)
    dur[rng.random(n) < 0.004] = 0
    fwd_len = np.round(fwd * fl * rng.uniform(.8, 1.2, n))
    bwd_len = np.round(bwd * bl * rng.uniform(.8, 1.2, n))
    secs = dur / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        bytes_s = (fwd_len + bwd_len) / secs
        pkts_s = (fwd + bwd) / secs
    tot = fwd + bwd
    proto = np.where(np.isin(port, [53, 123]) | (rng.random(n) < .05), 17, 6)
    attacker = rng.choice(["172.16.0.1", "205.174.165.73", "192.168.10.50", "10.0.0.66", "45.33.32.156"], n)
    src_ip = np.where(labels == "BENIGN", _ip(rng, n), attacker)

    df = pd.DataFrame({
        "Source IP": src_ip,
        "Destination Port": port,
        "Protocol": proto,
        "Flow Duration": dur.astype("int64"),
        "Total Fwd Packets": fwd.astype(int),
        "Total Backward Packets": bwd.astype(int),
        "Total Length of Fwd Packets": fwd_len,
        "Total Length of Bwd Packets": bwd_len,
        "Fwd Packet Length Max": np.round(fl * rng.uniform(1.2, 3, n)),
        "Fwd Packet Length Mean": np.round(fl, 3),
        "Bwd Packet Length Mean": np.round(bl, 3),
        "Flow Bytes/s": bytes_s,
        "Flow Packets/s": pkts_s,
        "Flow IAT Mean": np.round(dur / np.maximum(tot, 1), 3),
        "Fwd IAT Mean": np.round(dur / np.maximum(fwd, 1), 3),
        "SYN Flag Count": syn, "ACK Flag Count": ack, "PSH Flag Count": psh,
        "Packet Length Mean": np.round((fwd_len + bwd_len) / np.maximum(tot, 1), 3),
        "Average Packet Size": np.round((fwd_len + bwd_len) / np.maximum(tot, 1) * 1.02, 3),
        "Init_Win_bytes_forward": rng.choice([8192, 29200, 65535, -1], n, p=[.2, .4, .3, .1]),
        "Label": labels,
    })
    for c in ("Flow Bytes/s", "Flow Packets/s"):                       # CICIDS stores these as text "Infinity"
        col = df[c].astype(object)
        col[np.isinf(df[c].to_numpy())] = "Infinity"
        df[c] = col
    df.loc[rng.random(n) < 0.003, "Flow Packets/s"] = np.nan             # genuine missing values
    neg = rng.random(n) < 0.002
    df.loc[neg, "Flow Duration"] = -df.loc[neg, "Flow Duration"].abs() - 1  # invalid negative durations
    df = pd.concat([df, df.sample(int(0.01 * n), random_state=seed)], ignore_index=True)   # exact duplicates
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.columns = [" " + c for c in df.columns]                           # CICIDS columns start with a space
    return df


def _unsw_style(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    classes = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Backdoor"]
    probs = [0.55, 0.12, 0.12, 0.08, 0.05, 0.05, 0.03]
    labels = rng.choice(classes, size=n, p=probs)
    prof = labels.copy()
    prof[(labels != "Normal") & (rng.random(n) < 0.06)] = "Normal"
    odd = (labels == "Normal") & (rng.random(n) < 0.015)
    prof[odd] = rng.choice(classes[1:], size=int(odd.sum()))

    P = {  # dur ~ lognormal(seconds), packets ~ poisson, bytes/pkt ~ lognormal, protocol / state / service mixes
        "Normal": dict(dur=(-3, 2.0), s=8, d=7, sb=(5.0, .9), db=(5.8, 1.0), proto=[.6, .35, .05],
                       state=[.55, .3, .1, .05], svc=[.3, .3, .25, .05, .05, .05], ttl=[.6, .3, .1]),
        "Generic": dict(dur=(-6, .8), s=1, d=1, sb=(4.2, .4), db=(4.2, .4), proto=[.03, .95, .02],
                        state=[.05, .05, .9, 0], svc=[.03, .02, .95, 0, 0, 0], ttl=[.05, .9, .05]),
        "Exploits": dict(dur=(-2, 1.5), s=14, d=11, sb=(5.5, .8), db=(6.3, .8), proto=[.9, .08, .02],
                         state=[.5, .4, .05, .05], svc=[.5, .4, 0, .05, .0, .05], ttl=[.2, .7, .1]),
        "Fuzzers": dict(dur=(-1.5, 1.2), s=10, d=8, sb=(5.2, .5), db=(5.0, .5), proto=[.9, .08, .02],
                        state=[.5, .45, .05, 0], svc=[.2, .4, 0, 0, .1, .3], ttl=[.3, .5, .2]),
        "DoS": dict(dur=(-3.5, 1.2), s=8, d=2, sb=(4.8, .5), db=(3.0, .5), proto=[1, 0, 0],
                    state=[.4, .3, .1, .2], svc=[.4, .6, 0, 0, 0, 0], ttl=[.2, .7, .1]),
        "Reconnaissance": dict(dur=(-4.5, 1.0), s=3, d=2, sb=(4.0, .5), db=(4.0, .5), proto=[.8, .2, 0],
                               state=[.5, 0, .5, 0], svc=[.5, .1, .2, .1, 0, .1], ttl=[.3, .6, .1]),
        "Backdoor": dict(dur=(0, 1.2), s=9, d=8, sb=(5.0, .6), db=(5.2, .6), proto=[1, 0, 0],
                         state=[.8, .2, 0, 0], svc=[.9, .1, 0, 0, 0, 0], ttl=[.1, .85, .05]),
    }
    protos, states = ["tcp", "udp", "icmp"], ["FIN", "CON", "INT", "REQ"]
    svcs, ttls = ["-", "http", "dns", "ssh", "smtp", "ftp"], [62, 254, 31]
    dur, sp, dp_ = np.zeros(n), np.zeros(n), np.zeros(n)
    sbp, dbp = np.zeros(n), np.zeros(n)
    proto, state, svc, ttl = (np.empty(n, dtype=object) for _ in range(4))
    for cls, p in P.items():
        idx = np.where(prof == cls)[0]
        k = len(idx)
        if k == 0:
            continue
        dur[idx] = rng.lognormal(*p["dur"], k)
        sp[idx] = rng.poisson(p["s"], k) + 1
        dp_[idx] = rng.poisson(p["d"], k)
        sbp[idx] = rng.lognormal(*p["sb"], k)
        dbp[idx] = rng.lognormal(*p["db"], k) * (dp_[idx] > 0)
        proto[idx] = rng.choice(protos, k, p=p["proto"])
        state[idx] = rng.choice(states, k, p=p["state"])
        svc[idx] = rng.choice(svcs, k, p=p["svc"])
        ttl[idx] = rng.choice(ttls, k, p=p["ttl"])
    sbytes, dbytes = np.round(sp * sbp), np.round(dp_ * dbp)
    dur = np.round(np.maximum(dur, 1e-6), 6)
    df = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "dur": dur, "proto": proto, "service": svc, "state": state,
        "spkts": sp.astype(int), "dpkts": dp_.astype(int), "sbytes": sbytes, "dbytes": dbytes,
        "rate": np.round((sp + dp_ - 1) / dur, 3),
        "sttl": ttl.astype(int), "dttl": np.where(dp_ > 0, ttl.astype(int), 0),
        "sload": np.round(sbytes * 8 / dur, 3), "dload": np.round(dbytes * 8 / dur, 3),
        "sloss": rng.poisson(0.3, n), "dloss": rng.poisson(0.2, n),
        "sinpkt": np.round(dur * 1000 / np.maximum(sp, 1), 3), "dinpkt": np.round(dur * 1000 / np.maximum(dp_, 1), 3),
        "smean": np.round(sbytes / np.maximum(sp, 1)), "dmean": np.round(dbytes / np.maximum(dp_, 1)),
        "ct_srv_src": rng.poisson(np.where(labels == "Normal", 4, 12)),
        "attack_cat": np.where(labels == "Normal", None, labels),
        "label": (labels != "Normal").astype(int),
    })
    return df


SAMPLE_FILES = {
    "cicids": ("cicids_style_sample.csv", "cicids_style_test.csv"),
    "unsw": ("unsw_style_sample.csv", "unsw_style_test.csv"),
}


def ensure_samples(force: bool = False):
    """Create the synthetic sample + test CSV files in data/sample/ if they do not exist."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("cicids", 0, _cicids_style, 20000, 11), ("cicids", 1, _cicids_style, 3000, 29),
            ("unsw", 0, _unsw_style, 15000, 13), ("unsw", 1, _unsw_style, 3000, 31)]
    for style, i, fn, n, seed in jobs:
        path = SAMPLE_DIR / SAMPLE_FILES[style][i]
        if force or not path.exists():
            fn(n, seed).to_csv(path, index=False)
    return {k: [SAMPLE_DIR / f for f in v] for k, v in SAMPLE_FILES.items()}


if __name__ == "__main__":
    ensure_samples(force=True)
    for p in sorted(SAMPLE_DIR.glob("*.csv")):
        print("created", p.relative_to(BASE_DIR), f"({p.stat().st_size / 1024:.0f} KB)")
