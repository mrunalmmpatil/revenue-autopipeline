"""Deterministic rule engine: produces the same plan types as the LLM planner.

This is what runs when the LLM is disabled, unreachable, or returns an
invalid plan — and it is the reference behavior the LLM is benchmarked
against. Every heuristic here is intentionally simple and documented.
"""

from __future__ import annotations

import logging
import re

from autopipeline.schemas import (
    CleaningPlan,
    ColumnCleaningSpec,
    ColumnProfile,
    ColumnRole,
    DataProfile,
    EncodingStrategy,
    FeatureSelection,
    ImputationStrategy,
    ModelingPlan,
    ModelName,
    OutlierAction,
    OutlierMethod,
    OutlierSpec,
)

logger = logging.getLogger(__name__)

TARGET_NAME_PATTERN = re.compile(
    r"(total.*revenue|revenue.*total|^revenue$|sales|amount)", re.IGNORECASE
)
ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^.*_ref$)", re.IGNORECASE)

NULL_DROP_THRESHOLD = 0.5
ID_UNIQUENESS_RATIO = 0.95
ONEHOT_MAX_CARDINALITY = 12
FREQUENCY_MAX_CARDINALITY = 50
# Target encoding learns a per-category mean of the target, so it needs both a
# bounded number of categories AND enough rows per category — otherwise it
# memorizes the target (leakage) and is slow to cross-fit inside CV. Above
# these limits a high-cardinality / near-unique column (e.g. a product or model
# id) falls back to cheap, non-leaky frequency encoding.
TARGET_MAX_CARDINALITY = 100
MIN_ROWS_PER_TARGET_CATEGORY = 20
SKEW_CLIP_THRESHOLD = 3.0


def choose_target(profile: DataProfile, user_target: str | None = None) -> str:
    """User-supplied target wins; else best name match with highest variance;
    else the rightmost numeric column (logged as a warning)."""
    if user_target:
        if profile.column(user_target) is None:
            raise ValueError(f"Requested target column '{user_target}' not found in dataset.")
        return user_target

    numeric = [c for c in profile.columns if c.is_numeric and c.null_fraction < 0.05]
    if not numeric:
        raise ValueError("No usable numeric column found to serve as the target.")

    matches = [c for c in numeric if TARGET_NAME_PATTERN.search(c.name)]
    if matches:
        chosen = max(matches, key=lambda c: c.std or 0.0)
        logger.info("Fallback target choice: '%s' (name match, highest variance)", chosen.name)
        return chosen.name

    chosen = numeric[-1]
    logger.warning(
        "No revenue-like column name found; falling back to rightmost numeric column '%s'",
        chosen.name,
    )
    return chosen.name


def _is_identifier(col: ColumnProfile, n_rows: int) -> bool:
    if n_rows == 0:
        return False
    ratio = col.n_unique / n_rows
    if ratio < ID_UNIQUENESS_RATIO:
        return False
    if not col.is_numeric:
        return True
    return bool(ID_NAME_PATTERN.search(col.name))


def _encoding_for(col: ColumnProfile, n_rows: int) -> EncodingStrategy:
    if col.n_unique <= 2:
        return EncodingStrategy.ordinal
    if col.n_unique <= ONEHOT_MAX_CARDINALITY:
        return EncodingStrategy.onehot
    if col.n_unique <= FREQUENCY_MAX_CARDINALITY:
        return EncodingStrategy.frequency
    # High cardinality: target-encode only when it is safe — a bounded category
    # count AND enough rows per category. Otherwise (near-unique ids like a
    # product/model code) fall back to frequency encoding, which is cheap and
    # cannot leak the target.
    rows_per_category = n_rows / col.n_unique if col.n_unique else 0.0
    if col.n_unique <= TARGET_MAX_CARDINALITY and rows_per_category >= MIN_ROWS_PER_TARGET_CATEGORY:
        return EncodingStrategy.target
    return EncodingStrategy.frequency


def build_cleaning_plan(profile: DataProfile, user_target: str | None = None) -> CleaningPlan:
    target = choose_target(profile, user_target)
    specs: list[ColumnCleaningSpec] = []

    for col in profile.columns:
        if col.name == target:
            specs.append(
                ColumnCleaningSpec(
                    column=col.name,
                    role=ColumnRole.target,
                    imputation=(
                        ImputationStrategy.drop_rows
                        if col.null_fraction > 0
                        else ImputationStrategy.none
                    ),
                    outlier=OutlierSpec(
                        method=OutlierMethod.iqr,
                        action=OutlierAction.remove,
                        iqr_multiplier=1.5,
                    ),
                    reason="Target: remove null-target rows and IQR outliers.",
                )
            )
            continue

        if col.null_fraction > NULL_DROP_THRESHOLD:
            specs.append(
                ColumnCleaningSpec(
                    column=col.name,
                    role=ColumnRole.drop,
                    reason=f"{col.null_fraction:.0%} nulls (> {NULL_DROP_THRESHOLD:.0%}).",
                )
            )
            continue

        if col.n_unique <= 1:
            specs.append(
                ColumnCleaningSpec(
                    column=col.name, role=ColumnRole.drop, reason="Constant column."
                )
            )
            continue

        if _is_identifier(col, profile.n_rows):
            specs.append(
                ColumnCleaningSpec(
                    column=col.name,
                    role=ColumnRole.identifier,
                    reason=f"Near-unique ({col.n_unique}/{profile.n_rows}): identifier.",
                )
            )
            continue

        if col.looks_like_date:
            specs.append(
                ColumnCleaningSpec(
                    column=col.name,
                    role=ColumnRole.datetime,
                    parse_as_date=True,
                    reason="Parses as dates; derive year/month/quarter features.",
                )
            )
            continue

        if col.is_numeric:
            skewed = col.skewness is not None and abs(col.skewness) > SKEW_CLIP_THRESHOLD
            specs.append(
                ColumnCleaningSpec(
                    column=col.name,
                    role=ColumnRole.feature,
                    imputation=(
                        ImputationStrategy.median
                        if col.null_fraction > 0
                        else ImputationStrategy.none
                    ),
                    outlier=(
                        OutlierSpec(
                            method=OutlierMethod.iqr,
                            action=OutlierAction.clip,
                            iqr_multiplier=1.5,
                        )
                        if skewed
                        else OutlierSpec()
                    ),
                    reason="Numeric feature: median-impute nulls"
                    + (", clip heavy skew." if skewed else "."),
                )
            )
            continue

        enc = _encoding_for(col, profile.n_rows)
        specs.append(
            ColumnCleaningSpec(
                column=col.name,
                role=ColumnRole.feature,
                imputation=(
                    ImputationStrategy.mode if col.null_fraction > 0 else ImputationStrategy.none
                ),
                encoding=enc,
                reason=f"Categorical ({col.n_unique} levels): {enc.value} encoding.",
            )
        )

    return CleaningPlan(
        target_column=target,
        columns=specs,
        drop_duplicate_rows=True,
        rationale="Rule-based fallback plan: deterministic heuristics over the data profile.",
    )


def build_modeling_plan(profile: DataProfile) -> ModelingPlan:
    return ModelingPlan(
        candidate_models=[
            ModelName.linear_regression,
            ModelName.random_forest,
            ModelName.xgboost,
        ],
        cv_folds=5,
        test_size=0.2,
        primary_metric="r2",
        feature_selection=FeatureSelection.none,
        hyperparameter_preset="default",
        rationale="Rule-based fallback plan: standard baseline model comparison.",
    )
