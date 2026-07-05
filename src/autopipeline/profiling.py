"""Data profiling: the compact, aggregate-only summary the planner sees.

The profile is deliberately privacy-lean: per-column aggregates plus at most
MAX_SAMPLE_VALUES truncated example values. Raw rows never enter the profile.
"""

from __future__ import annotations

import logging
import warnings

import pandas as pd

from autopipeline.schemas import (
    MAX_SAMPLE_VALUES,
    SAMPLE_VALUE_MAX_LEN,
    ColumnProfile,
    DataProfile,
)

logger = logging.getLogger(__name__)

DATE_DETECTION_SAMPLE = 50
DATE_DETECTION_THRESHOLD = 0.9


def _looks_like_date(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(DATE_DETECTION_SAMPLE)
    if sample.empty:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=False)
        except (ValueError, TypeError):
            return False
    return parsed.notna().mean() >= DATE_DETECTION_THRESHOLD


def _sample_values(series: pd.Series) -> list[str]:
    values = series.dropna().unique()[:MAX_SAMPLE_VALUES]
    return [str(v)[:SAMPLE_VALUE_MAX_LEN] for v in values]


def build_profile(df: pd.DataFrame) -> DataProfile:
    columns: list[ColumnProfile] = []
    for name in df.columns:
        series = df[name]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        profile = ColumnProfile(
            name=name,
            dtype=str(series.dtype),
            null_fraction=float(series.isna().mean()),
            n_unique=int(series.nunique(dropna=True)),
            sample_values=_sample_values(series),
            is_numeric=is_numeric,
            looks_like_date=(not is_numeric) and _looks_like_date(series),
        )
        if is_numeric and series.notna().any():
            described = series.astype(float)
            profile.min = float(described.min())
            profile.max = float(described.max())
            profile.mean = float(described.mean())
            profile.median = float(described.median())
            profile.std = float(described.std())
            profile.skewness = float(described.skew())
        columns.append(profile)

    result = DataProfile(
        n_rows=len(df),
        n_columns=df.shape[1],
        n_duplicate_rows=int(df.duplicated().sum()),
        columns=columns,
    )
    logger.info(
        "Profiled %d rows x %d columns (%d duplicate rows)",
        result.n_rows,
        result.n_columns,
        result.n_duplicate_rows,
    )
    return result
