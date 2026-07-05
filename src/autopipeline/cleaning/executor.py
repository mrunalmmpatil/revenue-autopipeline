"""Cleaning plan executor with a FIXED operation order.

Order (the plan cannot reorder or add steps):
  1. drop columns (roles: drop, identifier)
  2. parse dates + derive year/month/quarter (role: datetime, parse_as_date)
  3. drop duplicate rows
  4. drop rows with nulls where imputation == drop_rows (e.g. the target)
  5. impute per column via the whitelisted registry
  6. outlier treatment: removals first (row masks), then clipping
  7. target dtype coercion (guards against string-typed numbers)

Returns the cleaned frame plus a CleaningLog recording every action.
"""

from __future__ import annotations

import logging

import pandas as pd

from autopipeline.cleaning.operations import (
    IMPUTERS,
    derive_date_features,
    outlier_bounds,
)
from autopipeline.schemas import (
    CleaningLog,
    CleaningPlan,
    ColumnRole,
    ImputationStrategy,
    OutlierAction,
    OutlierMethod,
)

logger = logging.getLogger(__name__)


def apply_cleaning_plan(df: pd.DataFrame, plan: CleaningPlan) -> tuple[pd.DataFrame, CleaningLog]:
    df = df.copy()
    log = CleaningLog(rows_before=len(df))

    # 1. Drop columns
    to_drop = [
        s.column
        for s in plan.columns
        if s.role in (ColumnRole.drop, ColumnRole.identifier) and s.column in df.columns
    ]
    if to_drop:
        df = df.drop(columns=to_drop)
        for spec in plan.columns:
            if spec.column in to_drop:
                log.add("drop_column", spec.reason or "Dropped by plan.", column=spec.column)

    # 2. Dates
    derived_columns: list[str] = []
    for spec in plan.columns:
        if spec.role == ColumnRole.datetime and spec.parse_as_date and spec.column in df.columns:
            n_unparsed_before = df[spec.column].isna().sum()
            df, derived = derive_date_features(df, spec.column)
            derived_columns.extend(derived)
            n_unparsed = int(df[derived[0]].isna().sum() - n_unparsed_before)
            log.add(
                "parse_dates",
                f"Parsed and replaced with {', '.join(derived)}"
                + (f" ({n_unparsed} unparseable values)." if n_unparsed > 0 else "."),
                column=spec.column,
                rows_affected=n_unparsed,
            )

    # 3. Duplicates
    if plan.drop_duplicate_rows:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)
        if removed:
            log.add("drop_duplicates", f"Removed {removed} duplicate rows.", rows_affected=removed)

    # 4. drop_rows imputation (null rows removed for these columns)
    for spec in plan.columns:
        if spec.imputation == ImputationStrategy.drop_rows and spec.column in df.columns:
            before = len(df)
            df = df[df[spec.column].notna()].reset_index(drop=True)
            removed = before - len(df)
            if removed:
                log.add(
                    "drop_null_rows",
                    f"Removed {removed} rows with null '{spec.column}'.",
                    column=spec.column,
                    rows_affected=removed,
                )

    # 5. Imputation
    for spec in plan.columns:
        if spec.column not in df.columns:
            continue
        if spec.imputation in (ImputationStrategy.none, ImputationStrategy.drop_rows):
            continue
        n_null = int(df[spec.column].isna().sum())
        if n_null == 0:
            continue
        df[spec.column] = IMPUTERS[spec.imputation](df[spec.column])
        log.add(
            "impute",
            f"Imputed {n_null} nulls with strategy '{spec.imputation.value}'.",
            column=spec.column,
            rows_affected=n_null,
        )

    # 6a. Outlier removal (masks computed on current data, then applied together)
    removal_mask = pd.Series(False, index=df.index)
    for spec in plan.columns:
        if (
            spec.outlier.action == OutlierAction.remove
            and spec.outlier.method != OutlierMethod.none
            and spec.column in df.columns
            and pd.api.types.is_numeric_dtype(df[spec.column])
        ):
            low, high = outlier_bounds(df[spec.column].dropna(), spec.outlier)
            mask = (df[spec.column] < low) | (df[spec.column] > high)
            removal_mask |= mask.fillna(False)
            log.add(
                "outlier_remove",
                f"{int(mask.sum())} rows outside [{low:,.2f}, {high:,.2f}] "
                f"({spec.outlier.method.value}).",
                column=spec.column,
                rows_affected=int(mask.sum()),
            )
    if removal_mask.any():
        df = df[~removal_mask].reset_index(drop=True)

    # 6b. Outlier clipping
    for spec in plan.columns:
        if (
            spec.outlier.action == OutlierAction.clip
            and spec.outlier.method != OutlierMethod.none
            and spec.column in df.columns
            and pd.api.types.is_numeric_dtype(df[spec.column])
        ):
            low, high = outlier_bounds(df[spec.column].dropna(), spec.outlier)
            n_clipped = int(((df[spec.column] < low) | (df[spec.column] > high)).sum())
            if n_clipped:
                df[spec.column] = df[spec.column].clip(low, high)
                log.add(
                    "outlier_clip",
                    f"Clipped {n_clipped} values to [{low:,.2f}, {high:,.2f}] "
                    f"({spec.outlier.method.value}).",
                    column=spec.column,
                    rows_affected=n_clipped,
                )

    # 7. Target coercion
    target = plan.target_column
    if target in df.columns and not pd.api.types.is_numeric_dtype(df[target]):
        df[target] = pd.to_numeric(df[target], errors="coerce")
        before = len(df)
        df = df[df[target].notna()].reset_index(drop=True)
        log.add(
            "coerce_target",
            f"Coerced '{target}' to numeric; removed {before - len(df)} unparseable rows.",
            column=target,
            rows_affected=before - len(df),
        )

    log.rows_after = len(df)
    logger.info(
        "Cleaning: %d -> %d rows, %d actions", log.rows_before, log.rows_after, len(log.actions)
    )
    return df, log
