"""EDA stage: deterministic statistics plus the FactSheet that grounds insights.

Every number the insights LLM may cite is computed here by pandas and given a
stable, readable fact id (``target_mean``, ``corr_passenger_count``,
``group_region_top`` …). Insights must cite these ids; unknown ids are
rejected downstream. The LLM narrates, it never calculates.

EDA runs on the *cleaned* frame, before any encoding, so categorical
dimensions are still human-readable.
"""

from __future__ import annotations

import logging
import math

import pandas as pd

from autopipeline.schemas import (
    BusinessMetrics,
    CleaningLog,
    EDAResult,
    Fact,
    FactSheet,
    TopSegmentShare,
)

logger = logging.getLogger(__name__)

TOP_CORRELATION_FACTS = 5
MAX_GROUP_LEVELS = 12
MAX_CORR_MATRIX_COLUMNS = 30
SKEW_NOTE_THRESHOLD = 2.0
MAX_SKEW_FACTS = 5


def _finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _summary_stats(series: pd.Series) -> dict[str, float]:
    values = series.astype(float)
    raw = {
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "min": values.min(),
        "max": values.max(),
        "skewness": values.skew(),
    }
    return {k: f for k, v in raw.items() if (f := _finite(v)) is not None}


def _monthly_revenue(df: pd.DataFrame, target_column: str) -> dict[str, float]:
    """Total target per calendar month, from the year/month columns the cleaner
    derives (the raw date column is dropped during cleaning). A prefix counts as
    a date only if all three of _year/_month/_quarter exist as numeric columns."""
    numeric = {name for name in df.columns if pd.api.types.is_numeric_dtype(df[name])}
    prefixes = sorted(
        name[: -len("_year")]
        for name in numeric
        if name.endswith("_year")
        and f"{name[: -len('_year')]}_month" in numeric
        and f"{name[: -len('_year')]}_quarter" in numeric
    )
    if not prefixes:
        return {}
    year_col, month_col = f"{prefixes[0]}_year", f"{prefixes[0]}_month"
    frame = df[[year_col, month_col, target_column]].dropna()
    if frame.empty:
        return {}
    sums = frame.groupby([year_col, month_col], observed=True)[target_column].sum()
    monthly: dict[str, float] = {}
    for (year, month), value in sums.sort_index().items():
        v = _finite(value)
        if v is not None:
            monthly[f"{int(year):04d}-{int(month):02d}"] = v
    return monthly


def _business_metrics(df: pd.DataFrame, target_column: str) -> BusinessMetrics | None:
    target = df[target_column].astype(float)
    total, avg = _finite(target.sum()), _finite(target.mean())
    if total is None or avg is None:  # empty frame or degenerate target
        return None

    # Top segment's share of TOTAL target per categorical dimension (sums, not
    # the per-level means group_revenue holds). Meaningless for non-positive
    # totals, and a share outside [0, 1] (negative segments) is skipped.
    revenue_share: dict[str, TopSegmentShare] = {}
    if total > 0:
        for name in df.columns:
            if name == target_column or pd.api.types.is_numeric_dtype(df[name]):
                continue
            if not 2 <= df[name].nunique(dropna=True) <= MAX_GROUP_LEVELS:
                continue
            sums = df.groupby(name, observed=True)[target_column].sum()
            top = sorted(sums.index, key=lambda lv: (-sums[lv], str(lv)))[0]
            share = _finite(sums[top] / total)
            if share is not None and 0.0 <= share <= 1.0:
                revenue_share[name] = TopSegmentShare(level=str(top), share=share)

    monthly = _monthly_revenue(df, target_column)
    mom_growth = best_month = worst_month = None
    if len(monthly) >= 2:
        months = list(monthly)  # chronological
        previous, latest = monthly[months[-2]], monthly[months[-1]]
        if previous > 0:
            mom_growth = (latest - previous) / previous
        best_month = max(months, key=lambda m: (monthly[m], m))
        worst_month = min(months, key=lambda m: (monthly[m], m))

    return BusinessMetrics(
        total_revenue=total,
        n_transactions=len(df),
        avg_transaction=avg,
        revenue_share=revenue_share,
        monthly_revenue=monthly,
        mom_growth=mom_growth,
        best_month=best_month,
        worst_month=worst_month,
    )


def run_eda(df: pd.DataFrame, target_column: str) -> EDAResult:
    """Compute summary stats, Pearson correlations, and per-dimension mean revenue."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the cleaned dataset.")
    if not pd.api.types.is_numeric_dtype(df[target_column]):
        raise ValueError(f"Target column '{target_column}' must be numeric for EDA.")

    numeric = df.select_dtypes(include="number")
    summary_stats = {name: _summary_stats(numeric[name]) for name in numeric.columns}

    # Correlations with the target, sorted by |r| descending (deterministic ties by name).
    target_series = numeric[target_column]
    correlations: dict[str, float] = {}
    for name in numeric.columns:
        if name == target_column or numeric[name].std() == 0:
            continue
        r = _finite(numeric[name].corr(target_series))
        if r is not None:
            correlations[name] = r
    ordered = sorted(correlations, key=lambda c: (-abs(correlations[c]), c))
    correlations_with_target = {name: correlations[name] for name in ordered}

    # Full matrix over the target plus the strongest features (capped for wide data).
    matrix_columns = [target_column] + ordered[: MAX_CORR_MATRIX_COLUMNS - 1]
    if len(ordered) > MAX_CORR_MATRIX_COLUMNS - 1:
        logger.info(
            "Correlation matrix capped at %d of %d numeric columns",
            MAX_CORR_MATRIX_COLUMNS,
            len(ordered) + 1,
        )
    raw_matrix = numeric[matrix_columns].corr()
    correlation_matrix = {
        row: {
            col: f
            for col in matrix_columns
            if (f := _finite(raw_matrix.loc[row, col])) is not None
        }
        for row in matrix_columns
    }

    # Mean target per level of each low-cardinality categorical dimension,
    # sorted by mean descending (deterministic ties by level name).
    group_revenue: dict[str, dict[str, float]] = {}
    for name in df.columns:
        if name == target_column or pd.api.types.is_numeric_dtype(df[name]):
            continue
        n_levels = df[name].nunique(dropna=True)
        if not 2 <= n_levels <= MAX_GROUP_LEVELS:
            continue
        means = df.groupby(name, observed=True)[target_column].mean()
        levels = sorted(means.index, key=lambda lv: (-means[lv], str(lv)))
        group_revenue[name] = {
            str(lv): f for lv in levels if (f := _finite(means[lv])) is not None
        }

    logger.info(
        "EDA: %d numeric columns, %d correlations, %d categorical dimensions",
        len(summary_stats),
        len(correlations_with_target),
        len(group_revenue),
    )
    return EDAResult(
        summary_stats=summary_stats,
        correlations_with_target=correlations_with_target,
        correlation_matrix=correlation_matrix,
        group_revenue=group_revenue,
        business=_business_metrics(df, target_column),
    )


# ---------------------------------------------------------------------------
# FactSheet builder
# ---------------------------------------------------------------------------


def _target_facts(eda: EDAResult, target: str) -> list[Fact]:
    stats = eda.summary_stats.get(target, {})
    facts: list[Fact] = []
    if "mean" in stats:
        facts.append(
            Fact(
                id="target_mean",
                kind="target",
                statement=f"Mean {target} is {stats['mean']:,.2f} per row.",
                value=stats["mean"],
            )
        )
    if "median" in stats:
        facts.append(
            Fact(
                id="target_median",
                kind="target",
                statement=f"Median {target} is {stats['median']:,.2f}.",
                value=stats["median"],
            )
        )
    if "std" in stats:
        facts.append(
            Fact(
                id="target_std",
                kind="target",
                statement=f"Standard deviation of {target} is {stats['std']:,.2f}.",
                value=stats["std"],
            )
        )
    if "min" in stats and "max" in stats:
        facts.append(
            Fact(
                id="target_range",
                kind="target",
                statement=(
                    f"{target} ranges from {stats['min']:,.2f} to {stats['max']:,.2f}."
                ),
                value=stats["max"] - stats["min"],
            )
        )
    return facts


def _correlation_facts(eda: EDAResult, target: str) -> list[Fact]:
    facts: list[Fact] = []
    for name, r in list(eda.correlations_with_target.items())[:TOP_CORRELATION_FACTS]:
        facts.append(
            Fact(
                id=f"corr_{name}",
                kind="correlation",
                statement=f"'{name}' has a Pearson correlation of {r:+.2f} with {target}.",
                value=r,
            )
        )
    return facts


def _group_facts(eda: EDAResult, target: str) -> list[Fact]:
    facts: list[Fact] = []
    for dim, levels in eda.group_revenue.items():
        if not levels:
            continue
        names = list(levels)  # already sorted by mean descending
        top, bottom = names[0], names[-1]
        facts.append(
            Fact(
                id=f"group_{dim}_top",
                kind="group_revenue",
                statement=(
                    f"'{top}' is the top-performing {dim} by average {target} "
                    f"({levels[top]:,.2f})."
                ),
                value=levels[top],
            )
        )
        if bottom != top:
            facts.append(
                Fact(
                    id=f"group_{dim}_bottom",
                    kind="group_revenue",
                    statement=(
                        f"'{bottom}' is the lowest {dim} by average {target} "
                        f"({levels[bottom]:,.2f})."
                    ),
                    value=levels[bottom],
                )
            )
            if levels[bottom] > 0:
                ratio = levels[top] / levels[bottom]
                facts.append(
                    Fact(
                        id=f"group_{dim}_ratio",
                        kind="group_revenue",
                        statement=(
                            f"The top {dim} ('{top}') is about {ratio:.2f}x the "
                            f"bottom ('{bottom}')."
                        ),
                        value=ratio,
                    )
                )
    return facts


def _skew_facts(eda: EDAResult) -> list[Fact]:
    skewed = [
        (name, stats["skewness"])
        for name, stats in eda.summary_stats.items()
        if abs(stats.get("skewness", 0.0)) >= SKEW_NOTE_THRESHOLD
    ]
    skewed.sort(key=lambda item: (-abs(item[1]), item[0]))
    return [
        Fact(
            id=f"skew_{name}",
            kind="data_quality",
            statement=(
                f"'{name}' is highly skewed (skewness {skew:.1f}); "
                "mean-based summaries may mislead."
            ),
            value=skew,
        )
        for name, skew in skewed[:MAX_SKEW_FACTS]
    ]


def _cleaning_facts(log: CleaningLog) -> list[Fact]:
    facts: list[Fact] = [
        Fact(
            id="dq_rows",
            kind="data_quality",
            statement=(
                f"Cleaning reduced the dataset from {log.rows_before:,} "
                f"to {log.rows_after:,} rows."
            ),
            value=float(log.rows_after),
        )
    ]
    totals = {
        "dq_duplicates": ("drop_duplicates", "{n} duplicate rows were removed."),
        "dq_outliers_removed": ("outlier_remove", "{n} rows were removed as outliers."),
        "dq_outliers_clipped": ("outlier_clip", "{n} outlier values were clipped."),
        "dq_nulls_imputed": ("impute", "{n} missing values were imputed."),
    }
    for fact_id, (step, template) in totals.items():
        n = sum(a.rows_affected for a in log.actions if a.step == step)
        if n > 0:
            facts.append(
                Fact(
                    id=fact_id,
                    kind="data_quality",
                    statement=template.format(n=f"{n:,}"),
                    value=float(n),
                )
            )
    dropped = sorted(a.column for a in log.actions if a.step == "drop_column" and a.column)
    if dropped:
        facts.append(
            Fact(
                id="dq_columns_dropped",
                kind="data_quality",
                statement=(
                    f"{len(dropped)} columns were dropped during cleaning: "
                    f"{', '.join(dropped)}."
                ),
                value=float(len(dropped)),
            )
        )
    return facts


def _business_facts(eda: EDAResult, target: str) -> list[Fact]:
    biz = eda.business
    if biz is None:
        return []
    facts = [
        Fact(
            id="biz_total_revenue",
            kind="business",
            statement=(
                f"Total {target} is {biz.total_revenue:,.2f} across "
                f"{biz.n_transactions:,} cleaned rows."
            ),
            value=biz.total_revenue,
        ),
        Fact(
            id="biz_transactions",
            kind="business",
            statement=f"The cleaned dataset contains {biz.n_transactions:,} transactions.",
            value=float(biz.n_transactions),
        ),
        Fact(
            id="biz_avg_transaction",
            kind="business",
            statement=f"The average {target} per transaction is {biz.avg_transaction:,.2f}.",
            value=biz.avg_transaction,
        ),
    ]
    for dim in sorted(biz.revenue_share):
        segment = biz.revenue_share[dim]
        facts.append(
            Fact(
                id=f"biz_share_{dim}",
                kind="business",
                statement=(
                    f"{dim}='{segment.level}' contributes the largest share of "
                    f"total {target}: {segment.share:.1%}."
                ),
                value=segment.share,
            )
        )
    if biz.mom_growth is not None:
        latest = list(biz.monthly_revenue)[-1]
        facts.append(
            Fact(
                id="biz_mom_growth",
                kind="business",
                statement=(
                    f"{target} in {latest} changed {biz.mom_growth:+.1%} versus "
                    "the previous month."
                ),
                value=biz.mom_growth,
            )
        )
    if biz.best_month is not None:
        facts.append(
            Fact(
                id="biz_best_month",
                kind="business",
                statement=(
                    f"The strongest month was {biz.best_month} with total {target} "
                    f"of {biz.monthly_revenue[biz.best_month]:,.2f}."
                ),
                value=biz.best_month,
            )
        )
    if biz.worst_month is not None:
        facts.append(
            Fact(
                id="biz_worst_month",
                kind="business",
                statement=(
                    f"The weakest month was {biz.worst_month} with total {target} "
                    f"of {biz.monthly_revenue[biz.worst_month]:,.2f}."
                ),
                value=biz.worst_month,
            )
        )
    return facts


def build_fact_sheet(
    eda: EDAResult, target_column: str, log: CleaningLog | None = None
) -> FactSheet:
    """Turn EDA output (and optionally the cleaning log) into id'd, citable facts."""
    facts = (
        _target_facts(eda, target_column)
        + _correlation_facts(eda, target_column)
        + _group_facts(eda, target_column)
        + _business_facts(eda, target_column)
        + _skew_facts(eda)
        + (_cleaning_facts(log) if log is not None else [])
    )
    sheet = FactSheet(facts=facts)
    ids = [f.id for f in sheet.facts]
    if len(ids) != len(set(ids)):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"Duplicate fact ids generated: {duplicates}")
    logger.info("FactSheet built with %d facts", len(sheet.facts))
    return sheet
