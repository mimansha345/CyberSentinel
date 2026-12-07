"""
analytics.py
============
Pandas-based security analytics used by the dashboard and the report exports.
Every number is computed from the data that is passed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_processor import (BINARY_COL, PROTOCOL_COLS, SOURCE_IP_COLS, TARGET_COL, is_benign_value)

PROTOCOL_NAMES = {0: "HOPOPT", 1: "ICMP", 2: "IGMP", 6: "TCP", 17: "UDP", 41: "IPv6", 47: "GRE",
                  50: "ESP", 58: "ICMPv6", 89: "OSPF"}

KEY_FEATURES = ["total_packets", "total_bytes", "bytes_per_packet", "packets_per_duration",
                "flow_duration", "dur", "flow_bytes_s", "flow_packets_s", "rate", "sload", "dload"]


def add_traffic_type(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["traffic_type"] = np.where(out[BINARY_COL] == 1, "Malicious", "Normal")
    return out


def find_protocol_col(df):
    return next((c for c in PROTOCOL_COLS if c in df.columns), None)


def protocol_series(df: pd.DataFrame):
    """Readable protocol names (6 -> TCP) or None when the dataset has no protocol column."""
    col = find_protocol_col(df)
    if col is None:
        return None
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        return s.map(lambda v: PROTOCOL_NAMES.get(int(v), f"proto {int(v)}") if pd.notna(v) else "unknown")
    return s.astype(str).str.upper()


def numeric_columns(df: pd.DataFrame):
    return [c for c in df.select_dtypes(include="number").columns if c != BINARY_COL]


def key_numeric_columns(df: pd.DataFrame, limit: int = 10):
    cols = [c for c in KEY_FEATURES if c in df.columns]
    rest = [c for c in numeric_columns(df) if c not in cols]
    return (cols + rest)[:limit]


def compute_kpis(df: pd.DataFrame) -> dict:
    total = len(df)
    mal = int((df[BINARY_COL] == 1).sum())
    attacks = df.loc[df[BINARY_COL] == 1, TARGET_COL]
    top = attacks.value_counts()
    return {"total": total, "normal": total - mal, "malicious": mal,
            "malicious_pct": mal / total * 100 if total else 0.0,
            "attack_types": int(attacks.nunique()),
            "top_attack": top.index[0] if len(top) else "-",
            "top_attack_count": int(top.iloc[0]) if len(top) else 0}


def attack_distribution(df: pd.DataFrame) -> pd.DataFrame:
    vc = df[TARGET_COL].value_counts().rename_axis("label").reset_index(name="count")
    vc["percent"] = (vc["count"] / max(len(df), 1) * 100).round(2)
    vc["type"] = vc["label"].map(lambda v: "Normal" if is_benign_value(v) else "Malicious")
    return vc


def top_attacks(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    d = attack_distribution(df)
    d = d[d["type"] == "Malicious"].head(n).reset_index(drop=True)
    d["share_of_attacks_%"] = (d["count"] / max(d["count"].sum(), 1) * 100).round(2)
    return d


def protocol_distribution(df: pd.DataFrame):
    ps = protocol_series(df)
    if ps is None:
        return None
    t = pd.DataFrame({"protocol": ps.to_numpy(), "malicious": df[BINARY_COL].to_numpy()})
    g = t.groupby("protocol")["malicious"].agg(total="size", malicious="sum").reset_index()
    g["normal"] = g["total"] - g["malicious"]
    g["malicious_%"] = (g["malicious"] / g["total"] * 100).round(2)
    return g.sort_values("total", ascending=False).reset_index(drop=True)


def class_profile(df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Mean of key traffic features for normal vs malicious traffic."""
    cols = key_numeric_columns(df, limit)
    if not cols:
        return pd.DataFrame()
    prof = (add_traffic_type(df).groupby("traffic_type")[cols].mean().T.round(3))
    prof.index.name = "feature"
    return prof.reset_index()


def traffic_statistics(df: pd.DataFrame, limit: int = 12) -> pd.DataFrame:
    cols = key_numeric_columns(df, limit)
    if not cols:
        return pd.DataFrame()
    return df[cols].describe().T.round(3).reset_index().rename(columns={"index": "feature"})


def top_source_ips(df: pd.DataFrame, n: int = 10):
    col = next((c for c in SOURCE_IP_COLS if c in df.columns), None)
    if col is None:
        return None
    m = df[df[BINARY_COL] == 1]
    if m.empty:
        return None
    t = m[col].value_counts().head(n).rename_axis("source_ip").reset_index(name="malicious_flows")
    return t


def apply_filters(df: pd.DataFrame, labels=None, protocols=None, traffic=None, feature=None, value_range=None):
    mask = pd.Series(True, index=df.index)
    if labels:
        mask &= df[TARGET_COL].isin(labels)
    if protocols:
        ps = protocol_series(df)
        if ps is not None:
            mask &= ps.isin(protocols)
    if traffic and traffic != "All":
        mask &= df[BINARY_COL] == (1 if traffic == "Malicious" else 0)
    if feature and value_range and feature in df.columns:
        mask &= df[feature].between(value_range[0], value_range[1])
    return df[mask]


def summary_tables(df: pd.DataFrame) -> dict:
    """All analytical summaries that can be exported as CSV."""
    k = compute_kpis(df)
    tables = {
        "kpi_summary": pd.DataFrame([
            ("Total records", k["total"]), ("Normal traffic", k["normal"]), ("Malicious traffic", k["malicious"]),
            ("Malicious %", round(k["malicious_pct"], 3)), ("Distinct attack types", k["attack_types"]),
            ("Most frequent attack", k["top_attack"])], columns=["metric", "value"]),
        "attack_distribution": attack_distribution(df),
        "top_attack_categories": top_attacks(df, 10),
        "class_profile": class_profile(df),
        "traffic_statistics": traffic_statistics(df),
    }
    proto = protocol_distribution(df)
    if proto is not None:
        tables["protocol_distribution"] = proto
    ips = top_source_ips(df)
    if ips is not None:
        tables["top_malicious_source_ips"] = ips
    return {k: v for k, v in tables.items() if v is not None and len(v)}


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ======================================================================================
# DuckDB SQL analytics - exact results over the FULL cleaned Parquet file
# ======================================================================================
def _duck(parquet):
    from .data_processor import duck_connect
    return duck_connect(parquet)


def _columns(con):
    return [r[0] for r in con.execute("DESCRIBE traffic").fetchall()]


def _numeric_cols(con):
    kinds = ("INT", "BIGINT", "SMALLINT", "TINYINT", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT", "UBIGINT", "UINTEGER")
    return [r[0] for r in con.execute("DESCRIBE traffic").fetchall()
            if r[1].upper().startswith(kinds) and r[0] != BINARY_COL]


def sql_run(parquet, query: str, limit: int = 1000) -> pd.DataFrame:
    """Run a read-only SELECT against the view `traffic` (the cleaned dataset)."""
    q = query.strip().rstrip(";").strip()
    if not q.lower().startswith(("select", "with")) or ";" in q:
        raise ValueError("Only a single SELECT (or WITH ... SELECT) statement is allowed.")
    con = _duck(parquet)
    try:
        return con.execute(f"SELECT * FROM ({q}) LIMIT {int(limit)}").df()
    finally:
        con.close()


def sql_kpis(parquet) -> dict:
    con = _duck(parquet)
    try:
        t, m = con.execute(f"SELECT COUNT(*), COALESCE(SUM({BINARY_COL}), 0) FROM traffic").fetchone()
        return {"total": int(t), "normal": int(t - m), "malicious": int(m)}
    finally:
        con.close()


def sql_attack_distribution(parquet) -> pd.DataFrame:
    con = _duck(parquet)
    try:
        d = con.execute(f"""SELECT {TARGET_COL} AS label, COUNT(*) AS count,
                                   ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS percent,
                                   CASE WHEN MAX({BINARY_COL}) = 1 THEN 'Malicious' ELSE 'Normal' END AS type
                            FROM traffic GROUP BY 1 ORDER BY 2 DESC""").df()
        return d
    finally:
        con.close()


def sql_top_attacks(parquet, n: int = 10) -> pd.DataFrame:
    d = sql_attack_distribution(parquet)
    d = d[d["type"] == "Malicious"].head(n).reset_index(drop=True)
    d["share_of_attacks_%"] = (d["count"] / max(d["count"].sum(), 1) * 100).round(2)
    return d


def sql_protocol_counts(parquet, limit: int = 30) -> list:
    """Raw protocol values with counts (JSON-friendly list of dicts); [] when there is no protocol column."""
    con = _duck(parquet)
    try:
        col = next((c for c in PROTOCOL_COLS if c in _columns(con)), None)
        if not col:
            return []
        rows = con.execute(f'SELECT CAST("{col}" AS VARCHAR), COUNT(*) FROM traffic GROUP BY 1 ORDER BY 2 DESC LIMIT {limit}').fetchall()
        return [{"protocol": r[0], "count": int(r[1])} for r in rows]
    finally:
        con.close()


def sql_protocol_stats(parquet):
    """Protocol-wise statistics (total / normal / malicious / mean bytes) or None if no protocol column."""
    con = _duck(parquet)
    try:
        cols = _columns(con)
        col = next((c for c in PROTOCOL_COLS if c in cols), None)
        if not col:
            return None
        numeric_proto = any(r[0] == col and not r[1].upper().startswith("VARCHAR") for r in con.execute("DESCRIBE traffic").fetchall())
        if numeric_proto:
            cases = " ".join(f"WHEN {k} THEN '{v}'" for k, v in PROTOCOL_NAMES.items())
            name = f'CASE CAST("{col}" AS BIGINT) {cases} ELSE \'proto \' || CAST("{col}" AS VARCHAR) END'
        else:
            name = f'UPPER(CAST("{col}" AS VARCHAR))'
        extra = ", ROUND(AVG(total_bytes), 2) AS avg_total_bytes" if "total_bytes" in cols else ""
        return con.execute(f"""SELECT {name} AS protocol, COUNT(*) AS total, SUM({BINARY_COL})::BIGINT AS malicious,
                                      COUNT(*) - SUM({BINARY_COL})::BIGINT AS normal,
                                      ROUND(100.0 * SUM({BINARY_COL}) / COUNT(*), 2) AS "malicious_%"{extra}
                               FROM traffic GROUP BY 1 ORDER BY total DESC""").df()
    finally:
        con.close()


def sql_traffic_summary(parquet, limit: int = 10) -> pd.DataFrame:
    """Mean of key traffic features for normal vs malicious traffic."""
    con = _duck(parquet)
    try:
        nums = _numeric_cols(con)
        cols = [c for c in KEY_FEATURES if c in nums]
        cols = (cols + [c for c in nums if c not in cols])[:limit]
        if not cols:
            return pd.DataFrame()
        sel = ", ".join(f'AVG("{c}") AS "{c}"' for c in cols)
        t = con.execute(f"SELECT CASE WHEN {BINARY_COL}=1 THEN 'Malicious' ELSE 'Normal' END AS traffic_type, {sel} FROM traffic GROUP BY 1").df()
        t = t.set_index("traffic_type").T.round(3)
        t.index.name = "feature"
        return t.reset_index()
    finally:
        con.close()


def sql_numeric_summary(parquet, limit: int = 15) -> list:
    """count / mean / stddev / min / median / max for the first numeric columns (list of dicts)."""
    con = _duck(parquet)
    try:
        cols = _numeric_cols(con)[:limit]
        if not cols:
            return []
        stats = {"count": "COUNT", "mean": "AVG", "stddev": "STDDEV_SAMP", "min": "MIN", "50%": "MEDIAN", "max": "MAX"}
        rows = []
        for label, fn in stats.items():
            vals = con.execute("SELECT " + ", ".join(f'{fn}("{c}")' for c in cols) + " FROM traffic").fetchone()
            rows.append({"summary": label, **{c: (None if v is None else round(float(v), 4)) for c, v in zip(cols, vals)}})
        return rows
    finally:
        con.close()


def sql_traffic_statistics(parquet, limit: int = 12) -> pd.DataFrame:
    con = _duck(parquet)
    try:
        nums = _numeric_cols(con)
        cols = [c for c in KEY_FEATURES if c in nums]
        cols = (cols + [c for c in nums if c not in cols])[:limit]
        out = []
        for c in cols:
            r = con.execute(f'SELECT COUNT("{c}"), AVG("{c}"), STDDEV_SAMP("{c}"), MIN("{c}"), '
                            f'QUANTILE_CONT("{c}", 0.25), MEDIAN("{c}"), QUANTILE_CONT("{c}", 0.75), MAX("{c}") FROM traffic').fetchone()
            out.append([c] + [None if v is None else round(float(v), 3) for v in r])
        return pd.DataFrame(out, columns=["feature", "count", "mean", "std", "min", "25%", "50%", "75%", "max"])
    finally:
        con.close()


def sql_top_source_ips(parquet, n: int = 10):
    con = _duck(parquet)
    try:
        col = next((c for c in SOURCE_IP_COLS if c in _columns(con)), None)
        if not col:
            return None
        d = con.execute(f'SELECT "{col}" AS source_ip, COUNT(*) AS malicious_flows FROM traffic WHERE {BINARY_COL}=1 '
                        f"GROUP BY 1 ORDER BY 2 DESC LIMIT {n}").df()
        return d if len(d) else None
    finally:
        con.close()


def sql_summary_tables(parquet) -> dict:
    """All exportable analytical summaries, computed by DuckDB over the full dataset."""
    k = sql_kpis(parquet)
    top = sql_top_attacks(parquet)
    tables = {
        "kpi_summary": pd.DataFrame([
            ("Total records", k["total"]), ("Normal traffic", k["normal"]), ("Malicious traffic", k["malicious"]),
            ("Malicious %", round(k["malicious"] / max(k["total"], 1) * 100, 3)), ("Distinct attack types", len(top)),
            ("Most frequent attack", top["label"].iloc[0] if len(top) else "-")], columns=["metric", "value"]),
        "attack_distribution": sql_attack_distribution(parquet),
        "top_attack_categories": top,
        "protocol_distribution": sql_protocol_stats(parquet),
        "class_profile": sql_traffic_summary(parquet),
        "traffic_statistics": sql_traffic_statistics(parquet),
        "top_malicious_source_ips": sql_top_source_ips(parquet),
    }
    return {k2: v for k2, v in tables.items() if v is not None and len(v)}
