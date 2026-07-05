import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from autopipeline.agent.fallback import build_cleaning_plan, build_modeling_plan
from autopipeline.cleaning.executor import apply_cleaning_plan
from autopipeline.modeling import registry
from autopipeline.modeling.registry import make_model, usable_models
from autopipeline.modeling.trainer import (
    FrequencyEncoder,
    build_model_facts,
    build_preprocessor,
    load_model,
    save_model,
    train_models,
)
from autopipeline.schemas import FeatureSelection, ModelingPlan, ModelName

SEED = 42


@pytest.fixture(scope="module")
def cleaning_plan(synth_profile):
    return build_cleaning_plan(synth_profile)


@pytest.fixture(scope="module")
def clean_df(synth_df, cleaning_plan):
    df, _ = apply_cleaning_plan(synth_df, cleaning_plan)
    return df


@pytest.fixture(scope="module")
def modeling_plan(synth_profile) -> ModelingPlan:
    return build_modeling_plan(synth_profile)


@pytest.fixture(scope="module")
def trained(clean_df, cleaning_plan, modeling_plan):
    return train_models(clean_df, cleaning_plan, modeling_plan, seed=SEED)


class TestRegistry:
    def test_factories_build_expected_estimators(self):
        assert isinstance(
            make_model(ModelName.linear_regression, "default", SEED), LinearRegression
        )
        assert isinstance(make_model(ModelName.ridge, "default", SEED), Ridge)
        assert isinstance(
            make_model(ModelName.random_forest, "default", SEED), RandomForestRegressor
        )

    def test_presets_differ(self):
        default = make_model(ModelName.random_forest, "default", SEED)
        tuned = make_model(ModelName.random_forest, "light_tuning", SEED)
        assert default.n_estimators != tuned.n_estimators

    def test_usable_models_skips_unavailable_xgboost(self, monkeypatch):
        monkeypatch.setattr(registry, "xgboost_available", lambda: False)
        usable, skipped = usable_models(
            [ModelName.linear_regression, ModelName.xgboost, ModelName.random_forest]
        )
        assert usable == [ModelName.linear_regression, ModelName.random_forest]
        assert skipped == [ModelName.xgboost]

    def test_usable_models_deduplicates(self, monkeypatch):
        monkeypatch.setattr(registry, "xgboost_available", lambda: True)
        usable, skipped = usable_models(
            [ModelName.ridge, ModelName.ridge, ModelName.xgboost]
        )
        assert usable == [ModelName.ridge, ModelName.xgboost]
        assert skipped == []


class TestFrequencyEncoder:
    def test_encodes_frequencies_and_unseen_to_zero(self):
        import pandas as pd

        train = pd.DataFrame({"c": ["a", "a", "a", "b"]})
        encoder = FrequencyEncoder().fit(train)
        out = encoder.transform(pd.DataFrame({"c": ["a", "b", "NEW"]}))
        assert out[:, 0] == pytest.approx([0.75, 0.25, 0.0])
        assert list(encoder.get_feature_names_out()) == ["freq_c"]


class TestPreprocessor:
    def test_transforms_without_target_leak(self, clean_df, cleaning_plan):
        preprocessor, features = build_preprocessor(clean_df, cleaning_plan, SEED)
        assert cleaning_plan.target_column not in features
        matrix = preprocessor.fit_transform(
            clean_df[features], clean_df[cleaning_plan.target_column]
        )
        assert matrix.shape[0] == len(clean_df)
        assert matrix.shape[1] >= len(features)  # onehot expands columns
        assert not np.isnan(np.asarray(matrix, dtype=float)).any()


class TestTrainer:
    def test_leaderboard_structure(self, trained, modeling_plan):
        results, _ = trained
        candidates, skipped = usable_models(modeling_plan.candidate_models)
        assert [s.model for s in results.scores] == candidates
        for score in results.scores:
            assert set(score.cv_metrics) == {
                "r2_mean", "r2_std", "rmse_mean", "rmse_std", "mae_mean", "mse_mean",
            }
            assert score.fit_seconds is not None

    def test_winner_has_best_primary_metric(self, trained):
        results, _ = trained
        best = max(results.scores, key=lambda s: s.cv_metrics["r2_mean"])
        assert results.best_model == best.model

    def test_holdout_quality(self, trained):
        results, _ = trained
        assert results.holdout_metrics["r2"] > 0.6
        assert results.holdout_metrics["rmse"] == pytest.approx(
            np.sqrt(results.holdout_metrics["mse"])
        )

    def test_feature_importances_present(self, trained):
        results, _ = trained
        assert results.feature_importances
        assert results.n_features_used > 0
        assert all(v >= 0 for v in results.feature_importances.values())

    def test_same_seed_is_deterministic(
        self, clean_df, cleaning_plan, modeling_plan, trained
    ):
        results, _ = trained
        again, _ = train_models(clean_df, cleaning_plan, modeling_plan, seed=SEED)
        # fit_seconds is wall-clock timing; every metric must be byte-identical
        exclude = {"scores": {"__all__": {"fit_seconds"}}}
        assert again.model_dump(exclude=exclude) == results.model_dump(exclude=exclude)

    def test_rmse_primary_metric_picks_min_rmse(self, clean_df, cleaning_plan):
        plan = ModelingPlan(
            candidate_models=[ModelName.linear_regression, ModelName.ridge],
            cv_folds=3,
            primary_metric="rmse",
        )
        results, _ = train_models(clean_df, cleaning_plan, plan, seed=SEED)
        best = min(results.scores, key=lambda s: s.cv_metrics["rmse_mean"])
        assert results.best_model == best.model

    def test_top_k_correlation_feature_selection(self, clean_df, cleaning_plan):
        plan = ModelingPlan(
            candidate_models=[ModelName.linear_regression, ModelName.ridge],
            cv_folds=3,
            feature_selection=FeatureSelection.top_k_correlation,
            top_k_features=5,
        )
        results, _ = train_models(clean_df, cleaning_plan, plan, seed=SEED)
        # 5 numeric survivors + encoded categoricals; far fewer than the full set
        assert results.n_features_used < 40
        assert results.holdout_metrics["r2"] > 0.3

    def test_missing_target_raises(self, clean_df, cleaning_plan, modeling_plan):
        with pytest.raises(ValueError, match="not found"):
            train_models(
                clean_df.drop(columns=[cleaning_plan.target_column]),
                cleaning_plan,
                modeling_plan,
            )

    def test_joblib_round_trip(self, tmp_path, clean_df, cleaning_plan, trained):
        results, pipeline = trained
        features = [c for c in clean_df.columns if c != cleaning_plan.target_column]
        path = save_model(pipeline, tmp_path / "models" / "best.joblib")
        loaded = load_model(path)
        sample = clean_df[features].head(20)
        assert loaded.predict(sample) == pytest.approx(pipeline.predict(sample))


class TestModelFacts:
    def test_facts_cover_model_and_importances(self, trained):
        results, _ = trained
        facts = build_model_facts(results)
        by_id = {f.id: f for f in facts}
        assert by_id["model_best"].value == pytest.approx(
            results.holdout_metrics["r2"]
        )
        assert results.best_model.value in by_id["model_best"].statement
        assert "model_leaderboard" in by_id
        importance_facts = [f for f in facts if f.kind == "importance"]
        assert 0 < len(importance_facts) <= 3
        top_feature = next(iter(results.feature_importances))
        assert f"imp_{top_feature}" in by_id
