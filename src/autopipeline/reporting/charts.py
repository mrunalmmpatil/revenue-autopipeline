"""Plotly figures for the HTML report.

Colors come from the validated theme palettes in themes.py (every theme's
series/emphasis pair passes the dataviz checks for its surface; the blue↔red
diverging pair with a neutral midpoint is fixed across themes so correlation
polarity always reads the same). Every chart here is single-series, so bar
color carries no meaning beyond identity with the report's accent — values
live in bar length and direct labels.

Each function accepts a ``palette`` dict (a ``themes.theme_colors()`` result)
so the report can render light and dark variants of every chart; ``PALETTE``
(classic light) is the default for direct callers and tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from autopipeline.reporting.labels import humanize_label, humanize_model_name
from autopipeline.reporting.themes import (
    CATEGORICAL,
    DEFAULT_THEME,
    SEQUENTIAL,
    theme_colors,
)
from autopipeline.schemas import EDAResult, ModelResults

PALETTE = theme_colors(DEFAULT_THEME, "light")
FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Fixed slot per model NAME (color follows the entity, never its rank) —
# a model keeps its color across runs, themes, and leaderboard orderings.
MODEL_SLOTS = {"linear_regression": 0, "ridge": 1, "random_forest": 2, "xgboost": 3}


def _interpolate(anchors: list[str], n: int) -> list[str]:
    """n colors sampled along the ramp anchors (linear sRGB interpolation)."""
    if n <= 0:
        return []
    if n == 1:
        return [anchors[len(anchors) // 2]]
    out = []
    for i in range(n):
        t = i * (len(anchors) - 1) / (n - 1)
        j = int(t)
        j_next = min(j + 1, len(anchors) - 1)
        frac = t - j
        a = [int(anchors[j][k : k + 2], 16) for k in (1, 3, 5)]
        b = [int(anchors[j_next][k : k + 2], 16) for k in (1, 3, 5)]
        out.append(
            "#" + "".join(f"{round(x + (y - x) * frac):02x}" for x, y in zip(a, b, strict=True))
        )
    return out


def ramp_colors(n: int, p: dict[str, str]) -> list[str]:
    """n sequential shades of the theme hue, light -> dark."""
    return _interpolate(SEQUENTIAL[p["theme"]][p["mode"]], n)


def level_color_map(levels: list[str], p: dict[str, str]) -> dict[str, str]:
    """Level -> color for a categorical dimension. Distinct slot hues while
    they fit (nominal identity); a value-ordered shading ramp beyond that
    (the levels arrive sorted by revenue, so shading reads as rank)."""
    slots = CATEGORICAL[p["mode"]]
    if len(levels) <= len(slots):
        colors = slots[: len(levels)]
    else:
        colors = list(reversed(ramp_colors(len(levels), p)))  # darkest = top level
    return dict(zip(levels, colors, strict=True))


def _colorscale(p: dict[str, str]) -> list[list]:
    return [
        [0.0, p["diverging_neg"]],
        [0.5, p["diverging_mid"]],
        [1.0, p["diverging_pos"]],
    ]


# Kept for direct importers; equals the classic-light diverging scale.
CORRELATION_COLORSCALE = _colorscale(PALETTE)


def _base_layout(
    title: str, height: int = 420, p: dict[str, str] | None = None, showlegend: bool = False
) -> go.Layout:
    p = p or PALETTE
    return go.Layout(
        title={"text": title, "font": {"size": 15, "color": p["ink"]}, "x": 0.0},
        font={"family": FONT_FAMILY, "size": 12, "color": p["ink_secondary"]},
        paper_bgcolor=p["surface"],
        plot_bgcolor=p["surface"],
        height=height,
        margin={"l": 64, "r": 24, "t": 56, "b": 56},
        xaxis={
            "showgrid": False,  # business-clean: no gridlines
            "linecolor": p["baseline"],
            "title": {"font": {"color": p["ink_secondary"], "size": 12}},
            "tickfont": {"color": p["muted"]},
            "zeroline": False,
        },
        yaxis={
            "showgrid": False,
            "linecolor": p["baseline"],
            "title": {"font": {"color": p["ink_secondary"], "size": 12}},
            "tickfont": {"color": p["muted"]},
            "zeroline": False,
        },
        bargap=0.35,
        showlegend=showlegend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"color": p["ink_secondary"]},
        },
    )


def correlation_heatmap(eda: EDAResult, palette: dict[str, str] | None = None) -> go.Figure:
    p = palette or PALETTE
    columns = list(eda.correlation_matrix)
    labels = [humanize_label(c) for c in columns]
    z = [[eda.correlation_matrix[row].get(col) for col in columns] for row in columns]
    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=_colorscale(p),
            colorbar={"title": "r", "outlinewidth": 0, "tickfont": {"color": p["muted"]}},
            hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>",
        ),
        layout=_base_layout("Feature correlation matrix", height=560, p=p),
    )
    figure.update_xaxes(tickangle=45)
    figure.update_yaxes(autorange="reversed")
    return figure


def group_revenue_bars(
    eda: EDAResult, dim: str, target_column: str, palette: dict[str, str] | None = None
) -> go.Figure:
    p = palette or PALETTE
    levels = eda.group_revenue[dim]
    colors = level_color_map(list(levels), p)
    htarget, hdim = humanize_label(target_column), humanize_label(dim)
    figure = go.Figure(
        go.Bar(
            x=list(levels),
            y=list(levels.values()),
            marker={"color": [colors[level] for level in levels], "cornerradius": 4},
            text=[f"{v:,.0f}" for v in levels.values()],
            textposition="outside",
            textfont={"color": p["ink_secondary"], "size": 11},
            hovertemplate="%{x}<br>average " + htarget + " = %{y:,.2f}<extra></extra>",
        ),
        layout=_base_layout(f"{htarget} by {hdim}", p=p),
    )
    figure.update_xaxes(title_text=hdim)
    figure.update_yaxes(title_text=f"Average {htarget}")
    return figure


def box_by_dimension(
    df: pd.DataFrame,
    dim: str,
    target_column: str,
    palette: dict[str, str] | None = None,
    level_colors: dict[str, str] | None = None,
) -> go.Figure:
    """``level_colors`` keeps a level's color identical to the bar chart's
    (color follows the entity across charts); when omitted, colors are
    assigned from this chart's own median ordering."""
    p = palette or PALETTE
    htarget, hdim = humanize_label(target_column), humanize_label(dim)
    figure = go.Figure(layout=_base_layout(f"{htarget} by {hdim}", p=p))
    order = (
        df.groupby(dim, observed=True)[target_column]
        .median()
        .sort_values(ascending=False)
        .index
    )
    if level_colors is None:
        level_colors = level_color_map([str(level) for level in order], p)
    for level in order:
        color = level_colors.get(str(level), p["series"])
        figure.add_trace(
            go.Box(
                y=df.loc[df[dim] == level, target_column],
                name=str(level),
                marker={"color": color, "size": 3},
                line={"width": 1.5, "color": color},
                boxpoints="outliers",
            )
        )
    figure.update_xaxes(title_text=hdim)
    figure.update_yaxes(title_text=htarget)
    return figure


def monthly_revenue_trend(
    eda: EDAResult, target_column: str, palette: dict[str, str] | None = None
) -> go.Figure:
    """Total target per calendar month. Callers guard on >= 2 months."""
    p = palette or PALETTE
    monthly = eda.business.monthly_revenue
    months = list(monthly)
    htarget = humanize_label(target_column)
    figure = go.Figure(
        go.Scatter(
            x=months,
            y=[monthly[m] for m in months],
            mode="lines+markers",
            line={"color": p["series"], "width": 2},
            marker={"color": p["series"], "size": 8},
            hovertemplate="%{x}<br>" + htarget + " = %{y:,.2f}<extra></extra>",
        ),
        layout=_base_layout(f"Monthly {htarget}", p=p),
    )
    figure.update_xaxes(type="category", title_text="Month")
    figure.update_yaxes(title_text=htarget, rangemode="tozero")
    return figure


def leaderboard_chart(results: ModelResults, palette: dict[str, str] | None = None) -> go.Figure:
    p = palette or PALETTE
    names = [humanize_model_name(s.model.value) for s in results.scores]
    means = [s.cv_metrics["r2_mean"] for s in results.scores]
    stds = [s.cv_metrics["r2_std"] for s in results.scores]
    slots = CATEGORICAL[p["mode"]]
    colors = [
        slots[MODEL_SLOTS.get(s.model.value, len(MODEL_SLOTS)) % len(slots)]
        for s in results.scores
    ]
    figure = go.Figure(
        go.Bar(
            x=names,
            y=means,
            error_y={"type": "data", "array": stds, "color": p["muted"]},
            marker={"color": colors, "cornerradius": 4},
            text=[
                f"{m:.3f}" + (" ★" if s.model == results.best_model else "")
                for m, s in zip(means, results.scores, strict=True)
            ],
            textposition="outside",
            textfont={"color": p["ink_secondary"], "size": 11},
            hovertemplate="%{x}<br>CV R² = %{y:.4f}<extra></extra>",
        ),
        layout=_base_layout("Model leaderboard — cross-validated R²", p=p),
    )
    figure.update_yaxes(title="CV R² (mean ± std)", range=[0, 1.05 * max(means + [1.0])])
    return figure


def predicted_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    palette: dict[str, str] | None = None,
    target_column: str = "",
) -> go.Figure:
    p = palette or PALETTE
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    htarget = humanize_label(target_column) if target_column else ""
    figure = go.Figure(
        layout=_base_layout("Predicted vs actual (holdout)", p=p, showlegend=True)
    )
    figure.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Perfect prediction",
            line={"color": p["baseline"], "width": 1, "dash": "dot"},
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Predictions",
            marker={"color": p["series"], "size": 8, "opacity": 0.65},
            hovertemplate="actual %{x:,.0f}<br>predicted %{y:,.0f}<extra></extra>",
        )
    )
    figure.update_xaxes(title_text=f"Actual {htarget}".strip())
    figure.update_yaxes(title_text=f"Predicted {htarget}".strip())
    return figure


def importance_bars(
    results: ModelResults, top_n: int = 15, palette: dict[str, str] | None = None
) -> go.Figure:
    p = palette or PALETTE
    items = list(results.feature_importances.items())[:top_n][::-1]  # top at the top
    shades = ramp_colors(len(items), p)  # light -> dark; last item = most important
    figure = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[humanize_label(k) for k, _ in items],
            orientation="h",
            marker={"color": shades, "cornerradius": 4},
            hovertemplate="%{y}<br>importance %{x:.3f}<extra></extra>",
        ),
        layout=_base_layout(
            "Feature importances (winning model)", height=max(300, 26 * len(items)), p=p
        ),
    )
    figure.update_xaxes(title="importance")
    return figure


def figure_html(figure: go.Figure, include_js: bool = False) -> str:
    """Render a figure as an HTML fragment. The report embeds the plotly
    runtime once in <head>, so fragments default to include_js=False."""
    return figure.to_html(
        full_html=False,
        include_plotlyjs="inline" if include_js else False,
        config={"displayModeBar": False, "responsive": True},
    )
