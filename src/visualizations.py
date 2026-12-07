"""
visualizations.py
=================
Plotly charts with a consistent dark-navy / cyan / green / red security theme.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .data_processor import is_benign_value

NAVY, CARD = "#0A1128", "#111B3A"
CYAN, GREEN, RED = "#00E5FF", "#00FF9C", "#FF4D5E"
TEXT, MUTED, GRID = "#E6F1FF", "#8FA3C7", "rgba(143,163,199,0.15)"
ATTACK_PALETTE = ["#FF4D5E", "#FF8A4C", "#FFC24C", "#C77DFF", "#FF6FB5", "#B5543C", "#E85D75", "#F7B267"]


def color_map(labels) -> dict:
    cmap, i = {}, 0
    for l in labels:
        if is_benign_value(l):
            cmap[l] = GREEN
        else:
            cmap[l] = ATTACK_PALETTE[i % len(ATTACK_PALETTE)]
            i += 1
    return cmap


def _style(fig, title=None, height=360, legend=True):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT)) if title else None,
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"), showlegend=legend,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(font=dict(color=MUTED), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=MUTED)
    return fig


def donut_traffic(normal: int, malicious: int):
    fig = go.Figure(go.Pie(labels=["Normal", "Malicious"], values=[normal, malicious], hole=0.65,
                           marker=dict(colors=[GREEN, RED], line=dict(color=NAVY, width=3)),
                           textinfo="percent", sort=False))
    return _style(fig, "Normal vs malicious traffic", 340)


def attack_bar(dist: pd.DataFrame):
    d = dist.sort_values("count")
    cmap = color_map(list(dist["label"]))
    fig = go.Figure(go.Bar(x=d["count"], y=d["label"], orientation="h",
                           marker_color=[cmap[l] for l in d["label"]],
                           text=d["percent"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_xaxes(type="log" if d["count"].max() / max(d["count"].min(), 1) > 200 else "linear")
    return _style(fig, "Traffic class distribution", max(340, 34 * len(d) + 80), legend=False)


def protocol_stacked(proto: pd.DataFrame):
    p = proto.head(12)
    fig = go.Figure([go.Bar(name="Normal", x=p["protocol"], y=p["normal"], marker_color=GREEN),
                     go.Bar(name="Malicious", x=p["protocol"], y=p["malicious"], marker_color=RED)])
    fig.update_layout(barmode="stack")
    return _style(fig, "Protocol distribution", 340)


def feature_histogram(df: pd.DataFrame, col: str, by: str = "traffic_type"):
    s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
    hi = s.quantile(0.99)
    d = df.loc[s.index][df.loc[s.index, col] <= hi] if hi > s.min() else df.loc[s.index]
    fig = px.histogram(d, x=col, color=by, nbins=50, barmode="overlay", opacity=0.65,
                       color_discrete_map={"Normal": GREEN, "Malicious": RED})
    return _style(fig, f"Distribution of {col} (up to 99th percentile)", 340)


def top_ips_bar(ips: pd.DataFrame):
    d = ips.sort_values("malicious_flows")
    fig = go.Figure(go.Bar(x=d["malicious_flows"], y=d["source_ip"], orientation="h", marker_color=RED))
    return _style(fig, "Top source IPs of malicious flows", 340, legend=False)


def missing_bar(missing: pd.DataFrame):
    d = missing[missing["missing_or_invalid"] > 0].head(20).sort_values("missing_or_invalid")
    fig = go.Figure(go.Bar(x=d["missing_or_invalid"], y=d["column"], orientation="h", marker_color=CYAN))
    return _style(fig, "Columns with missing / invalid values", max(300, 28 * len(d) + 80), legend=False)


def label_bar(label_counts: pd.DataFrame):
    return attack_bar(label_counts)


def confusion_heatmap(cm, labels, normalize: bool = False):
    z = np.array(cm, dtype=float)
    if normalize:
        z = z / np.maximum(z.sum(axis=1, keepdims=True), 1)
    text = [[f"{v:.1%}" if normalize else f"{int(v):,}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, text=text, texttemplate="%{text}",
                               colorscale=[[0, "#0F1B3D"], [0.5, "#0A7E9A"], [1, CYAN]], showscale=False,
                               hovertemplate="actual %{y}<br>predicted %{x}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Actual")
    fig.update_xaxes(title="Predicted", tickangle=-30)
    return _style(fig, "Confusion matrix" + (" (row-normalised)" if normalize else ""), 460, legend=False)


def importance_bar(items, top: int = 15):
    d = pd.DataFrame(items).head(top).sort_values("importance")
    fig = go.Figure(go.Bar(x=d["importance"], y=d["feature"], orientation="h", marker_color=CYAN))
    return _style(fig, f"Top {len(d)} feature importances", max(320, 26 * len(d) + 80), legend=False)


def anomaly_hist(scores, threshold: float, labels=None):
    d = pd.DataFrame({"score": np.asarray(scores)})
    if labels is not None:
        d["traffic"] = np.where(np.asarray(labels) == 1, "Malicious", "Normal")
        fig = px.histogram(d, x="score", color="traffic", nbins=60, barmode="overlay", opacity=0.65,
                           color_discrete_map={"Normal": GREEN, "Malicious": RED})
    else:
        fig = px.histogram(d, x="score", nbins=60, color_discrete_sequence=[CYAN])
    fig.add_vline(x=threshold, line_dash="dash", line_color="#FFC24C",
                  annotation_text="anomaly threshold", annotation_font_color="#FFC24C")
    return _style(fig, "Anomaly score distribution", 340)


def anomaly_scatter(df: pd.DataFrame, x: str, y: str, max_points: int = 6000):
    d = df.sample(min(len(df), max_points), random_state=1) if len(df) > max_points else df
    d = d.assign(status=np.where(d["is_anomaly"], "Anomaly", "Normal behaviour"))
    fig = px.scatter(d, x=x, y=y, color="status", opacity=0.7, hover_data=["anomaly_score"],
                     color_discrete_map={"Anomaly": RED, "Normal behaviour": CYAN},
                     category_orders={"status": ["Normal behaviour", "Anomaly"]})
    fig.update_traces(marker=dict(size=5))
    fig.update_xaxes(type="log" if (d[x] > 0).all() and d[x].max() / max(d[x].min(), 1e-9) > 1e3 else "linear")
    fig.update_yaxes(type="log" if (d[y] > 0).all() and d[y].max() / max(d[y].min(), 1e-9) > 1e3 else "linear")
    return _style(fig, f"{y} vs {x}", 420)
