"""Whitelisted transform registry.

These are the ONLY operations the cleaning stage can execute. Plans reference
them by enum member; the executor dispatches ``IMPUTERS[strategy](series)``.
There is no code path from plan text to execution — no eval, no exec, no
getattr-by-string.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from autopipeline.schemas import ImputationStrategy, OutlierMethod, OutlierSpec

MISSING_LABEL = "missing"


def _impute_median(s: pd.Series) -> pd.Series:
    return s.fillna(s.median())


def _impute_mean(s: pd.Series) -> pd.Series:
    return s.fillna(s.mean())


def _impute_mode(s: pd.Series) -> pd.Series:
    mode = s.mode(dropna=True)
    return s.fillna(mode.iloc[0]) if not mode.empty else s


def _impute_zero(s: pd.Series) -> pd.Series:
    return s.fillna(0)


def _impute_missing_label(s: pd.Series) -> pd.Series:
    return s.fillna(MISSING_LABEL)


def _identity(s: pd.Series) -> pd.Series:
    return s


IMPUTERS: dict[ImputationStrategy, Callable[[pd.Series], pd.Series]] = {
    ImputationStrategy.median: _impute_median,
    ImputationStrategy.mean: _impute_mean,
    ImputationStrategy.mode: _impute_mode,
    ImputationStrategy.constant_zero: _impute_zero,
    ImputationStrategy.constant_missing: _impute_missing_label,
    ImputationStrategy.none: _identity,
    # ImputationStrategy.drop_rows is a whole-frame operation handled by the executor.
}


def outlier_bounds(s: pd.Series, spec: OutlierSpec) -> tuple[float, float]:
    """Compute (low, high) bounds per the spec. Series must be numeric."""
    if spec.method == OutlierMethod.iqr:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        return float(q1 - spec.iqr_multiplier * iqr), float(q3 + spec.iqr_multiplier * iqr)
    if spec.method == OutlierMethod.zscore:
        mean, std = s.mean(), s.std()
        return (
            float(mean - spec.zscore_threshold * std),
            float(mean + spec.zscore_threshold * std),
        )
    raise ValueError(f"outlier_bounds called with method={spec.method}")


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse mixed-format date strings, normalizing everything to UTC.

    Ambiguous slash dates (e.g. 05/07/2025) are treated day-first; ISO dates
    are unaffected by the dayfirst flag. ``utc=True`` is required because
    real-world columns (e.g. scraped ``posting_date`` values across US
    regions) mix timezone offsets, which ``format="mixed"`` otherwise refuses
    to parse ("Mixed timezones detected"). Naive timestamps are tagged UTC
    without shifting their wall-clock, so the derived year/month/quarter
    features are unchanged; tz-aware ones are converted to a common UTC.
    """
    return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True, utc=True)


def derive_date_features(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, list[str]]:
    """Replace a parsed datetime column with year/month/quarter numeric features."""
    parsed = parse_dates(df[column])
    derived = {
        f"{column}_year": parsed.dt.year,
        f"{column}_month": parsed.dt.month,
        f"{column}_quarter": parsed.dt.quarter,
    }
    df = df.drop(columns=[column])
    for name, values in derived.items():
        df[name] = values
    return df, list(derived.keys())
