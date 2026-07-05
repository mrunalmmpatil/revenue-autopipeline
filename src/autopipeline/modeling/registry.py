"""Model registry: the only estimators a ModelingPlan can name.

Each entry is a factory ``(preset, seed) -> estimator`` so plans stay pure
data. ``light_tuning`` is a stronger fixed preset, not a search — runtime
stays bounded and deterministic.

xgboost needs the OpenMP runtime (``brew install libomp`` on macOS); when its
native library cannot load it is reported unavailable and the trainer skips
it with a warning instead of failing the run.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from functools import cache

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from autopipeline.schemas import ModelName

logger = logging.getLogger(__name__)


@cache
def xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
    except Exception as exc:  # XGBoostError/ImportError/OSError — all mean "unusable"
        logger.warning("xgboost unavailable, it will be skipped: %s", str(exc).strip()[:200])
        return False
    return True


def _make_linear_regression(preset: str, seed: int) -> BaseEstimator:
    return LinearRegression()


def _make_ridge(preset: str, seed: int) -> BaseEstimator:
    alpha = {"default": 1.0, "light_tuning": 0.5}[preset]
    return Ridge(alpha=alpha, random_state=seed)


def _make_random_forest(preset: str, seed: int) -> BaseEstimator:
    # n_jobs stays 1: with -1, joblib parallelism makes RF results differ run
    # to run here, breaking byte-for-byte reproducibility (AC-5). Speed comes
    # instead from bounding the work deterministically — fewer trees, capped
    # depth, and a leaf floor — so RF doesn't blow up (in time or pickled size)
    # on larger, high-cardinality data.
    params = {
        "default": {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 10},
        "light_tuning": {"n_estimators": 400, "max_depth": 20, "min_samples_leaf": 2},
    }[preset]
    return RandomForestRegressor(random_state=seed, n_jobs=1, **params)


def _make_xgboost(preset: str, seed: int) -> BaseEstimator:
    from xgboost import XGBRegressor

    params = {
        "default": {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6},
        "light_tuning": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 8,
            "subsample": 0.9,
        },
    }[preset]
    return XGBRegressor(
        random_state=seed, n_jobs=1, verbosity=0, tree_method="hist", **params
    )


MODEL_REGISTRY = {
    ModelName.linear_regression: _make_linear_regression,
    ModelName.ridge: _make_ridge,
    ModelName.random_forest: _make_random_forest,
    ModelName.xgboost: _make_xgboost,
}


def make_model(name: ModelName, preset: str, seed: int) -> BaseEstimator:
    return MODEL_REGISTRY[name](preset, seed)


def usable_models(names: Iterable[ModelName]) -> tuple[list[ModelName], list[ModelName]]:
    """Split the requested candidates into (usable, skipped), deduplicated in order."""
    usable: list[ModelName] = []
    skipped: list[ModelName] = []
    for name in dict.fromkeys(names):
        if name == ModelName.xgboost and not xgboost_available():
            skipped.append(name)
        else:
            usable.append(name)
    return usable, skipped
