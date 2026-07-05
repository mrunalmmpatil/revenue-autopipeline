import pytest

from autopipeline.agent.fallback import build_cleaning_plan, build_modeling_plan, choose_target
from autopipeline.schemas import (
    ColumnProfile,
    ColumnRole,
    DataProfile,
    EncodingStrategy,
    ImputationStrategy,
    ModelName,
    OutlierAction,
    OutlierMethod,
    validate_cleaning_plan,
    validate_modeling_plan,
)


class TestChooseTarget:
    def test_picks_revenue_column_on_synth(self, synth_profile):
        assert choose_target(synth_profile) == "total_spa_revenue"

    def test_user_target_wins(self, synth_profile):
        assert choose_target(synth_profile, "massage_revenue") == "massage_revenue"

    def test_unknown_user_target_raises(self, synth_profile):
        with pytest.raises(ValueError, match="not found"):
            choose_target(synth_profile, "ghost_column")

    def test_rightmost_numeric_when_no_name_match(self):
        profile = DataProfile(
            n_rows=10,
            n_columns=2,
            n_duplicate_rows=0,
            columns=[
                ColumnProfile(name="a", dtype="float64", null_fraction=0, n_unique=10, is_numeric=True, std=1.0),
                ColumnProfile(name="b", dtype="float64", null_fraction=0, n_unique=10, is_numeric=True, std=1.0),
            ],
        )
        assert choose_target(profile) == "b"


class TestCleaningPlan:
    def test_plan_is_semantically_valid(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        assert validate_cleaning_plan(plan, synth_profile) == []

    def test_high_null_columns_dropped(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        assert plan.spec("promo_code").role == ColumnRole.drop
        assert plan.spec("onboard_credit_used").role == ColumnRole.drop

    def test_constant_column_dropped(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        assert plan.spec("currency").role == ColumnRole.drop

    def test_id_column_flagged(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        assert plan.spec("voyage_id").role == ColumnRole.identifier

    def test_date_column_parsed(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        spec = plan.spec("departure_date")
        assert spec.role == ColumnRole.datetime
        assert spec.parse_as_date

    def test_low_cardinality_onehot(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        for col in ("region", "season", "fiscal_quarter", "ship_name"):
            assert plan.spec(col).encoding == EncodingStrategy.onehot, col

    def test_numeric_nulls_median_imputed(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        assert plan.spec("occupancy_rate").imputation == ImputationStrategy.median
        assert plan.spec("salon_revenue").imputation == ImputationStrategy.median

    def test_target_gets_iqr_removal(self, synth_profile):
        plan = build_cleaning_plan(synth_profile)
        spec = plan.spec("total_spa_revenue")
        assert spec.role == ColumnRole.target
        assert spec.outlier.method == OutlierMethod.iqr
        assert spec.outlier.action == OutlierAction.remove

    def test_cardinality_encoding_tiers(self):
        def cat(name, n_unique):
            return ColumnProfile(
                name=name, dtype="object", null_fraction=0, n_unique=n_unique
            )

        profile = DataProfile(
            n_rows=3000,
            n_columns=5,
            n_duplicate_rows=0,
            columns=[
                ColumnProfile(name="revenue", dtype="float64", null_fraction=0, n_unique=3000, is_numeric=True, std=5.0),
                cat("small", 5),           # <= onehot cap
                cat("medium", 30),         # <= frequency cap
                cat("moderate", 60),       # target: <=100 categories AND 50 rows/category
                cat("near_unique", 900),   # frequency: too high-card / too few rows per category to target-encode safely
            ],
        )
        plan = build_cleaning_plan(profile)
        assert plan.spec("small").encoding == EncodingStrategy.onehot
        assert plan.spec("medium").encoding == EncodingStrategy.frequency
        assert plan.spec("moderate").encoding == EncodingStrategy.target
        # A near-unique high-cardinality column would leak (and be slow) under
        # target encoding, so it falls back to frequency encoding.
        assert plan.spec("near_unique").encoding == EncodingStrategy.frequency


class TestModelingPlan:
    def test_plan_is_valid_and_default(self, synth_profile):
        plan = build_modeling_plan(synth_profile)
        assert validate_modeling_plan(plan, synth_profile) == []
        assert plan.candidate_models == [
            ModelName.linear_regression,
            ModelName.random_forest,
            ModelName.xgboost,
        ]
        assert plan.cv_folds == 5
        assert plan.test_size == 0.2
