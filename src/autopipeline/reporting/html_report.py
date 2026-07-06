"""Assemble the single self-contained report.html (two tabs: Business
Insights first, Pipeline Report second; light/dark theme with live toggle).

Jinja2 runs with autoescape on, so every piece of LLM-authored text (executive
summary, insight bodies, business findings, KPI labels) is HTML-escaped
(NFR-5). Plotly chart fragments are generated locally by charts.py and are the
only content marked safe. The plotly runtime is embedded once in <head> so the
file has no external dependencies and can be shared by email or Slack.

Theming: every chart is rendered twice (light + dark palette of the selected
theme); CSS shows the variant matching the current mode and the toggle just
flips ``data-mode`` — no client-side Plotly restyling needed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from autopipeline.business import select_kpis_rules
from autopipeline.reporting import charts
from autopipeline.reporting.themes import DEFAULT_THEME, THEMES, theme_colors
from autopipeline.schemas import (
    BusinessReport,
    CleaningLog,
    DataProfile,
    EDAResult,
    Fact,
    FactSheet,
    InsightsReport,
    ModelResults,
    PlanProvenance,
)

logger = logging.getLogger(__name__)

MAX_GROUP_CHARTS = 3
BOX_PLOT_MAX_LEVELS = 8

FigureBuilder = Callable[[dict[str, str]], go.Figure]

_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent),
    autoescape=select_autoescape(default=True, default_for_string=True),
)


def _plotly_js() -> Markup:
    from plotly.offline import get_plotlyjs

    return Markup(f"<script>{get_plotlyjs()}</script>")


def _eda_chart_builders(
    eda: EDAResult, target_column: str, clean_df: pd.DataFrame | None
) -> list[tuple[FigureBuilder, bool]]:
    """(builder, wide) pairs — wide charts span the full chart grid."""
    builders: list[tuple[FigureBuilder, bool]] = []
    if eda.correlation_matrix:
        builders.append((lambda p: charts.correlation_heatmap(eda, palette=p), True))
    if clean_df is not None:
        box_dims = [
            dim
            for dim in eda.group_revenue
            if dim in clean_df.columns and len(eda.group_revenue[dim]) <= BOX_PLOT_MAX_LEVELS
        ]
        if box_dims:
            builders.append(
                (
                    # Share the bar chart's level->color map so a level keeps
                    # its color across charts (color follows the entity).
                    lambda p, dim=box_dims[0]: charts.box_by_dimension(
                        clean_df,
                        dim,
                        target_column,
                        palette=p,
                        level_colors=charts.level_color_map(
                            list(eda.group_revenue[dim]), p
                        ),
                    ),
                    True,
                )
            )
    return builders


def _business_chart_builders(
    eda: EDAResult, target_column: str
) -> list[tuple[FigureBuilder, bool]]:
    builders: list[tuple[FigureBuilder, bool]] = []
    if eda.business is not None and len(eda.business.monthly_revenue) >= 2:
        builders.append(
            (lambda p: charts.monthly_revenue_trend(eda, target_column, palette=p), True)
        )
    for dim in list(eda.group_revenue)[:MAX_GROUP_CHARTS]:
        builders.append(
            (
                lambda p, dim=dim: charts.group_revenue_bars(
                    eda, dim, target_column, palette=p
                ),
                False,
            )
        )
    return builders


def _model_chart_builders(
    results: ModelResults | None, predictions: tuple | None, target_column: str = ""
) -> list[tuple[FigureBuilder, bool]]:
    if results is None:
        return []
    builders: list[tuple[FigureBuilder, bool]] = [
        (lambda p: charts.leaderboard_chart(results, palette=p), False)
    ]
    if predictions is not None:
        y_true, y_pred = predictions
        builders.append(
            (
                lambda p: charts.predicted_vs_actual(
                    y_true, y_pred, palette=p, target_column=target_column
                ),
                False,
            )
        )
    if results.feature_importances:
        builders.append((lambda p: charts.importance_bars(results, palette=p), False))
    return builders


def _dual_fragments(
    builders: list[tuple[FigureBuilder, bool]],
    light: dict[str, str],
    dark: dict[str, str],
) -> list[dict]:
    """Each chart twice — the CSS mode switch shows exactly one variant."""
    fragments = []
    for build, wide in builders:
        light_html = charts.figure_html(build(light))
        dark_html = charts.figure_html(build(dark))
        fragments.append(
            {
                "html": Markup(
                    f'<div class="chart-light">{light_html}</div>'
                    f'<div class="chart-dark">{dark_html}</div>'
                ),
                "wide": wide,
            }
        )
    return fragments


_KPI_ICONS = (
    ("biz_total_revenue", "💰"),
    ("biz_transactions", "🧾"),
    ("biz_avg_transaction", "🛒"),
    ("biz_mom_growth", "📈"),
    ("biz_share_", "🧩"),
    ("biz_best_month", "🏆"),
    ("biz_worst_month", "🗓️"),
    ("model_best", "🤖"),
    ("corr_", "🔗"),
)


def _kpi_icon(fact_id: str) -> str:
    for prefix, icon in _KPI_ICONS:
        if fact_id.startswith(prefix):
            return icon
    return "📊"


# KPI tiles sit in narrow columns; a long title truncates with an ellipsis in
# the app. Keep the tile title short and legible — the full label rides along as
# a tooltip (see webapp `_render_tiles`), so nothing is lost.
CONCISE_LABEL_MAX = 18

_SHORT_LABEL_BY_FACT = {
    "biz_total_revenue": "Total revenue",
    "biz_transactions": "Transactions",
    "biz_avg_transaction": "Avg. sale",
    "biz_mom_growth": "MoM growth",
    "biz_best_month": "Peak month",
    "biz_worst_month": "Slow month",
    "model_best": "Best model",
}
_SHORT_LABEL_BY_PREFIX = (("biz_share_", "Top segment"), ("corr_", "Top driver"))


def _concise_label(fact_id: str, label: str) -> str:
    """A short, clear tile title. Keep a label that is already concise; replace a
    long one with a canonical short name (never a mid-word ``…`` truncation)."""
    label = (label or "").strip()
    if 0 < len(label) <= CONCISE_LABEL_MAX:
        return label
    if fact_id in _SHORT_LABEL_BY_FACT:
        return _SHORT_LABEL_BY_FACT[fact_id]
    for prefix, short in _SHORT_LABEL_BY_PREFIX:
        if fact_id.startswith(prefix):
            return short
    if not label:
        return "KPI"
    # Fall back to whole words that fit — no dangling ellipsis.
    fitted = ""
    for word in label.split():
        candidate = f"{fitted} {word}".strip()
        if fitted and len(candidate) > CONCISE_LABEL_MAX:
            break
        fitted = candidate
    return fitted or label[:CONCISE_LABEL_MAX]


def _compact_number(value: float) -> str:
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= threshold:
            return f"{value / threshold:,.2f}{suffix}"
    return f"{value:,.2f}"


def _format_fact_value(fact: Fact) -> str:
    """Human KPI-tile formatting. No currency symbol: the pipeline is
    dataset-generic and the currency is unknown."""
    value = fact.value
    if isinstance(value, str):
        return value
    if value is None:
        return "—"
    if fact.id == "biz_total_revenue":
        return _compact_number(value)
    if fact.id == "biz_transactions":
        return f"{value:,.0f}"
    if fact.id == "biz_mom_growth":
        return f"{value:+.1%}"
    if fact.id.startswith("biz_share_"):
        return f"{value:.1%}"
    if fact.id.startswith("corr_"):
        return f"{value:+.2f}"
    return f"{value:,.2f}"


def _kpi_tiles(
    business_report: BusinessReport | None, fact_sheet: FactSheet | None
) -> list[dict[str, str | None]]:
    """KPI tiles: the LLM's picks when there is a business report, otherwise
    the adaptive rule-based selection. Values always come from the facts.
    Growth-like tiles carry a trend direction for the ▲/▼ marker."""
    if fact_sheet is None:
        return []
    facts = {f.id: f for f in fact_sheet.facts}
    kpis = (
        business_report.kpis
        if business_report is not None
        else select_kpis_rules(fact_sheet)
    )
    tiles: list[dict[str, str | None]] = []
    for kpi in kpis:
        fact = facts.get(kpi.fact_id)
        if fact is None:  # defensive against stale saved artifacts
            continue
        direction = None
        if fact.id == "biz_mom_growth" and isinstance(fact.value, float):
            direction = "up" if fact.value > 0 else "down" if fact.value < 0 else None
        tiles.append(
            {
                "label": _concise_label(fact.id, kpi.label),
                "full_label": kpi.label,
                "value": _format_fact_value(fact),
                "direction": direction,
                "icon": _kpi_icon(fact.id),
            }
        )
    return tiles


def _dataset_tags(
    profile: DataProfile, cleaning_log: CleaningLog, eda: EDAResult
) -> list[str]:
    tags = [
        f"{profile.n_rows:,} rows in",
        f"{cleaning_log.rows_after:,} rows kept",
        f"{profile.n_columns} columns",
    ]
    monthly = eda.business.monthly_revenue if eda.business else {}
    if monthly:
        months = list(monthly)
        tags.append(f"{months[0]} → {months[-1]}")
    return tags


def render_report(
    *,
    run_id: str,
    target_column: str,
    profile: DataProfile,
    cleaning_log: CleaningLog,
    eda: EDAResult,
    insights: InsightsReport,
    provenances: dict[str, PlanProvenance],
    results: ModelResults | None = None,
    clean_df: pd.DataFrame | None = None,
    predictions: tuple | None = None,
    generated_at: str | None = None,
    fact_sheet: FactSheet | None = None,
    business_report: BusinessReport | None = None,
    theme: str = DEFAULT_THEME,
    theme_source: str | None = None,
) -> str:
    """Render the full report as an HTML string."""
    if theme not in THEMES:
        logger.warning("Unknown theme '%s'; using '%s'", theme, DEFAULT_THEME)
        theme = DEFAULT_THEME
    light = theme_colors(theme, "light")
    dark = theme_colors(theme, "dark")

    template = _env.get_template("report.html.j2")
    html = template.render(
        run_id=run_id,
        target_column=target_column,
        profile=profile,
        cleaning_log=cleaning_log,
        insights=insights,
        provenances=provenances,
        results=results,
        generated_at=generated_at,
        business=business_report,
        business_kpis=_kpi_tiles(business_report, fact_sheet),
        business_charts=_dual_fragments(
            _business_chart_builders(eda, target_column), light, dark
        ),
        eda_charts=_dual_fragments(
            _eda_chart_builders(eda, target_column, clean_df), light, dark
        ),
        model_charts=_dual_fragments(
            _model_chart_builders(results, predictions, target_column), light, dark
        ),
        dataset_tags=_dataset_tags(profile, cleaning_log, eda),
        colors_light=light,
        colors_dark=dark,
        theme_name=theme,
        theme_label=THEMES[theme]["label"],
        theme_source=theme_source,
        plotly_js=_plotly_js(),
    )
    logger.info("Report rendered (%.1f MB, theme=%s)", len(html) / 1e6, theme)
    return html


def write_report(path: Path | str, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(**kwargs), encoding="utf-8")
    logger.info("Report written to %s", path)
    return path
