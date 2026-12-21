"""Shared page parts: banner, safely escaped text boxes, charts."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from . import data

# One colour per model family, in a fixed colour-blind-checked order. Values are always labelled as text too.
COLORS = {"base": "#257de0", "ft": "#f47230", "rag": "#00b894"}
GRID = "rgba(128,128,128,0.22)"
PLOT_CONFIG = {"displayModeBar": False}


def page(title: str) -> None:
    st.title(title)
    st.info(f"Recorded outputs: base and fine-tuned answers from a Colab T4 run ({data.run_date()}); RAG answers saved "
            "from the separate RAG project. No model runs on this page.",
            icon=":material/inventory_2:")


def text_box(text: str, accent: str | None = None) -> None:
    """Show saved text exactly as written: escaped, so nothing in an answer is treated as Markdown or HTML."""
    edge = f"border-left:4px solid {accent};" if accent else ""
    st.html(f'<div style="white-space:pre-wrap;overflow-wrap:anywhere;padding:.6rem .8rem;border-radius:.4rem;'
            f'background:rgba(128,128,128,.10);{edge}">{html.escape(text)}</div>')


def show(fig: go.Figure, key: str, title: str | None = None) -> None:
    if title:
        st.markdown(f"**{title}**")   # outside the figure, so long titles wrap on narrow screens
    st.plotly_chart(fig, key=key, width="stretch", config=PLOT_CONFIG)


def bars(labels: list[str], values: list[float], texts: list[str], colors: list[str] | str,
         x_max: float) -> go.Figure:
    """Horizontal bars, first item on top, each with its value written next to it."""
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker={"color": colors, "cornerradius": 4},
                           text=texts, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_layout(height=20 + 38 * len(labels),
                      margin={"l": 8, "r": 56, "t": 4, "b": 8}, bargap=0.38, showlegend=False)
    fig.update_xaxes(range=[0, x_max], visible=False)
    fig.update_yaxes(autorange="reversed", automargin=True, ticksuffix="  ")
    return fig


def benchmark_bars(metric: str) -> go.Figure:
    summary = data.benchmark_summary()
    texts = [summary[k][metric] for k in data.SYSTEMS]
    return bars([s["label"] for s in data.SYSTEMS.values()], [data.count(t) for t in texts], texts,
                [COLORS[s["family"]] for s in data.SYSTEMS.values()], x_max=int(texts[0].split("/")[1]))


def loss_points() -> tuple[list[dict], list[dict]]:
    """(training, validation) points. The log ends with a re-evaluation of the kept checkpoint, also stamped with the
    last step; only the first evaluation of each step belongs to the curve."""
    train, val, seen = [], [], set()
    for row in data.load_json("log_history.json"):
        if "loss" in row:
            train.append({"step": row["step"], "loss": row["loss"]})
        elif "eval_loss" in row and row["step"] not in seen:
            seen.add(row["step"])
            val.append({"step": row["step"], "loss": row["eval_loss"]})
    return train, val


def loss_figure() -> go.Figure:
    train, val = loss_points()
    fig = go.Figure()
    for name, pts, color, mode in (("Training loss", train, COLORS["base"], "lines"),
                                   ("Validation loss", val, COLORS["ft"], "lines+markers")):
        fig.add_scatter(x=[p["step"] for p in pts], y=[p["loss"] for p in pts], name=name, mode=mode,
                        line={"width": 2, "color": color}, marker={"size": 8},
                        hovertemplate="%{y:.4f}")
    best = min(val, key=lambda p: p["loss"])
    fig.add_annotation(x=best["step"], y=best["loss"], text=f"Kept: step {best['step']}, {best['loss']:.4f}",
                       showarrow=True, arrowhead=0, ax=0, ay=-56)
    fig.update_layout(height=400, hovermode="x unified", margin={"l": 8, "r": 16, "t": 40, "b": 8},
                      legend={"orientation": "h", "y": 1.12, "x": 0})
    fig.update_xaxes(title="Optimizer step", showgrid=False, range=[0, 74])
    fig.update_yaxes(title="Loss", gridcolor=GRID, range=[0, 1.05 * max(p["loss"] for p in train + val)])
    return fig
