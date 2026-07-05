"""Trainer: leakage-safe model comparison driven by the two plans.

Encoding decisions come from the CleaningPlan but execute here, inside a
ColumnTransformer, so target/frequency encoders are fitted per CV fold and
never see validation rows. The ModelingPlan chooses candidates, CV folds,
test size and the primary metric; the winner is refitted on the training
split and scored once on the holdout.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from autopipeline.modeling.registry import make_model, usable_models
from autopipeline.schemas import (
    CleaningPlan,
    EncodingStrategy,
    Fact,
    FeatureSelection,
    ModelingPlan,
    ModelName,
    ModelResults,
    ModelScore,
)

logger = logging.getLogger(__name__)

MAX_IMPORTANCE_FEATURES = 25
TOP_IMPORTANCE_FACTS = 3

CV_SCORING = {
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
}


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode each category as its relative frequency in the fitted data.

    Unseen categories map to 0.0. Fitted per CV fold inside the pipeline,
    so frequencies never leak from validation rows.
    """

    def fit(self, X: pd.DataFrame, y=None) -> FrequencyEncoder:
        X = pd.DataFrame(X)
        self.frequencies_ = [X[col].value_counts(normalize=True) for col in X.columns]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X) -> np.ndarray:
        X = pd.DataFrame(X)
        columns = [
            X[col].map(freq).fillna(0.0).to_numpy(dtype=float)
            for col, freq in zip(X.columns, self.frequencies_, strict=True)
        ]
        return np.column_stack(columns)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        features = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"freq_{name}" for name in features], dtype=object)


def _categorical_encoder(strategy: EncodingStrategy, seed: int) -> BaseEstimator:
    if strategy == EncodingStrategy.onehot:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if strategy == EncodingStrategy.ordinal:
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if strategy == EncodingStrategy.frequency:
        return FrequencyEncoder()
    if strategy == EncodingStrategy.target:
        return TargetEncoder(random_state=seed)
    raise ValueError(f"No encoder for strategy '{strategy}'.")


def build_preprocessor(
    df: pd.DataFrame, cleaning_plan: CleaningPlan, seed: int
) -> tuple[ColumnTransformer, list[str]]:
    """ColumnTransformer over the cleaned frame's feature columns.

    Numeric features (including date-derived columns not in the plan) are
    median-imputed and scaled; categorical features are mode-imputed then
    encoded per their CleaningPlan spec.
    """
    features = [c for c in df.columns if c != cleaning_plan.target_column]

    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    by_strategy: dict[EncodingStrategy, list[str]] = {}
    for name in features:
        if name in numeric:
            continue
        spec = cleaning_plan.spec(name)
        strategy = spec.encoding if spec is not None else EncodingStrategy.onehot
        if strategy == EncodingStrategy.none:
            strategy = EncodingStrategy.onehot
        by_strategy.setdefault(strategy, []).append(name)

    transformers = []
    if numeric:
        numeric_pipeline = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    for strategy, columns in by_strategy.items():
        pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", _categorical_encoder(strategy, seed)),
            ]
        )
        transformers.append((strategy.value, pipeline, columns))

    return ColumnTransformer(transformers, remainder="drop"), features


def _select_top_k_by_correlation(
    X_train: pd.DataFrame, y_train: pd.Series, features: list[str], k: int
) -> list[str]:
    """Keep the k numeric features most correlated with the target (train split
    only, so nothing leaks from the holdout) plus every categorical feature."""
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(X_train[c])]
    strengths = {
        c: abs(r)
        for c in numeric
        if X_train[c].std() > 0 and np.isfinite(r := X_train[c].corr(y_train))
    }
    kept_numeric = sorted(strengths, key=lambda c: (-strengths[c], c))[:k]
    return [c for c in features if c in set(kept_numeric) or c not in set(numeric)]


def _build_pipeline(
    df: pd.DataFrame,
    cleaning_plan: CleaningPlan,
    modeling_plan: ModelingPlan,
    model_name: ModelName,
    seed: int,
) -> Pipeline:
    preprocessor, _ = build_preprocessor(df, cleaning_plan, seed)
    steps: list[tuple[str, BaseEstimator]] = [("preprocess", preprocessor)]
    if modeling_plan.feature_selection == FeatureSelection.model_importance:
        selector = SelectFromModel(
            RandomForestRegressor(n_estimators=50, random_state=seed, n_jobs=1),
            threshold=-np.inf,
            max_features=modeling_plan.top_k_features,
        )
        steps.append(("select", selector))
    steps.append(
        ("model", make_model(model_name, modeling_plan.hyperparameter_preset, seed))
    )
    return Pipeline(steps)


def _feature_importances(pipeline: Pipeline) -> dict[str, float]:
    model = pipeline.named_steps["model"]
    names = pipeline[:-1].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
        total = values.sum()
        if total > 0:
            values = values / total
    else:
        return {}
    pairs = sorted(zip(names, values, strict=True), key=lambda p: (-p[1], p[0]))
    return {str(name): float(value) for name, value in pairs[:MAX_IMPORTANCE_FEATURES]}


def train_models(
    df: pd.DataFrame,
    cleaning_plan: CleaningPlan,
    modeling_plan: ModelingPlan,
    seed: int = 42,
) -> tuple[ModelResults, Pipeline]:
    """Cross-validate every usable candidate, pick the winner by the primary
    metric, refit it on the training split, and score it once on the holdout."""
    target = cleaning_plan.target_column
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in the cleaned dataset.")

    candidates, skipped = usable_models(modeling_plan.candidate_models)
    for name in skipped:
        logger.warning("Skipping unavailable model '%s'", name.value)
    if not candidates:
        raise RuntimeError("No usable candidate models (all skipped as unavailable).")

    features = [c for c in df.columns if c != target]
    X, y = df[features], df[target].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=modeling_plan.test_size, random_state=seed
    )

    if modeling_plan.feature_selection == FeatureSelection.top_k_correlation:
        features = _select_top_k_by_correlation(
            X_train, y_train, features, modeling_plan.top_k_features
        )
        X_train, X_test = X_train[features], X_test[features]
        logger.info("top_k_correlation kept %d feature columns", len(features))

    cv = KFold(n_splits=modeling_plan.cv_folds, shuffle=True, random_state=seed)
    scores: list[ModelScore] = []
    pipelines: dict[ModelName, Pipeline] = {}
    for name in candidates:
        pipeline = _build_pipeline(X_train, cleaning_plan, modeling_plan, name, seed)
        pipelines[name] = pipeline
        result = cross_validate(pipeline, X_train, y_train, scoring=CV_SCORING, cv=cv)
        scores.append(
            ModelScore(
                model=name,
                cv_metrics={
                    "r2_mean": float(result["test_r2"].mean()),
                    "r2_std": float(result["test_r2"].std()),
                    "rmse_mean": float(-result["test_rmse"].mean()),
                    "rmse_std": float(result["test_rmse"].std()),
                    "mae_mean": float(-result["test_mae"].mean()),
                    "mse_mean": float(-result["test_mse"].mean()),
                },
                fit_seconds=float(result["fit_time"].mean()),
            )
        )
        logger.info(
            "CV %s: r2=%.4f rmse=%.2f",
            name.value,
            scores[-1].cv_metrics["r2_mean"],
            scores[-1].cv_metrics["rmse_mean"],
        )

    if modeling_plan.primary_metric == "r2":
        best_score = max(scores, key=lambda s: s.cv_metrics["r2_mean"])
    else:
        best_score = min(scores, key=lambda s: s.cv_metrics["rmse_mean"])
    best_name = best_score.model

    best_pipeline = pipelines[best_name]
    best_pipeline.fit(X_train, y_train)
    predictions = best_pipeline.predict(X_test)
    mse = float(mean_squared_error(y_test, predictions))
    holdout = {
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "mae": float(mean_absolute_error(y_test, predictions)),
    }

    results = ModelResults(
        scores=scores,
        best_model=best_name,
        holdout_metrics=holdout,
        feature_importances=_feature_importances(best_pipeline),
        n_features_used=len(best_pipeline[:-1].get_feature_names_out()),
        test_size=modeling_plan.test_size,
        cv_folds=modeling_plan.cv_folds,
    )
    logger.info(
        "Winner: %s (holdout r2=%.4f rmse=%.2f)",
        best_name.value,
        holdout["r2"],
        holdout["rmse"],
    )
    return results, best_pipeline


def build_model_facts(results: ModelResults) -> list[Fact]:
    """Facts about the winning model, appended to the FactSheet for insights."""
    holdout = results.holdout_metrics
    facts = [
        Fact(
            id="model_best",
            kind="model",
            statement=(
                f"The best model is {results.best_model.value} with a holdout R² of "
                f"{holdout['r2']:.3f} (RMSE {holdout['rmse']:,.2f})."
            ),
            value=holdout["r2"],
        ),
        Fact(
            id="model_leaderboard",
            kind="model",
            statement=(
                f"{len(results.scores)} models were compared with "
                f"{results.cv_folds}-fold cross-validation on "
                f"{results.n_features_used} encoded features."
            ),
            value=float(len(results.scores)),
        ),
    ]
    for name, importance in list(results.feature_importances.items())[
        :TOP_IMPORTANCE_FACTS
    ]:
        facts.append(
            Fact(
                id=f"imp_{name}",
                kind="importance",
                statement=(
                    f"'{name}' is among the model's most influential features "
                    f"(importance {importance:.3f})."
                ),
                value=importance,
            )
        )
    return facts


def save_model(pipeline: Pipeline, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path: Path | str) -> Pipeline:
    return joblib.load(Path(path))
