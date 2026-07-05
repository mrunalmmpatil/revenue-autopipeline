import pytest
from pydantic import ValidationError

from autopipeline.schemas import (
    CleaningPlan,
    ColumnCleaningSpec,
    ColumnProfile,
    ColumnRole,
    DataProfile,
    EncodingStrategy,
    Fact,
    FactSheet,
    ImputationStrategy,
    Insight,
    InsightsReport,
    ModelingPlan,
    ModelName,
    validate_cleaning_plan,
    validate_insights,
    validate_modeling_plan,
)


def make_profile() -> DataProfile:
    return DataProfile(
        n_rows=100,
        n_columns=4,
        n_duplicate_rows=0,
        columns=[
            ColumnProfile(name="revenue", dtype="float64", null_fraction=0.0, n_unique=100, is_numeric=True),
            ColumnProfile(name="region", dtype="object", null_fraction=0.02, n_unique=5),
            ColumnProfile(name="date", dtype="object", null_fraction=0.0, n_unique=90, looks_like_date=True),
            ColumnProfile(name="voyage_id", dtype="object", null_fraction=0.0, n_unique=100),
        ],
    )


def make_plan(**overrides) -> CleaningPlan:
    base = dict(
        target_column="revenue",
        columns=[
            ColumnCleaningSpec(column="revenue", role=ColumnRole.target),
            ColumnCleaningSpec(
                column="region",
                role=ColumnRole.feature,
                imputation=ImputationStrategy.mode,
                encoding=EncodingStrategy.onehot,
            ),
            ColumnCleaningSpec(column="date", role=ColumnRole.datetime, parse_as_date=True),
            ColumnCleaningSpec(column="voyage_id", role=ColumnRole.identifier),
        ],
    )
    base.update(overrides)
    return CleaningPlan(**base)


class TestCleaningPlanSchema:
    def test_valid_plan_accepted(self):
        assert validate_cleaning_plan(make_plan(), make_profile()) == []

    def test_bad_enum_rejected_at_parse(self):
        with pytest.raises(ValidationError):
            ColumnCleaningSpec(column="x", role="feature", imputation="interpolate_fancy")

    def test_out_of_range_outlier_multiplier_rejected(self):
        with pytest.raises(ValidationError):
            ColumnCleaningSpec(
                column="x", role="feature", outlier={"method": "iqr", "action": "remove", "iqr_multiplier": 10}
            )

    def test_unknown_column_rejected(self):
        plan = make_plan()
        plan.columns.append(ColumnCleaningSpec(column="ghost", role=ColumnRole.feature))
        errors = validate_cleaning_plan(plan, make_profile())
        assert any("ghost" in e for e in errors)

    def test_missing_target_rejected(self):
        plan = make_plan()
        plan.columns[0].role = ColumnRole.feature
        errors = validate_cleaning_plan(plan, make_profile())
        assert any("role='target'" in e for e in errors)

    def test_encoded_target_rejected(self):
        plan = make_plan()
        plan.columns[0].encoding = EncodingStrategy.onehot
        errors = validate_cleaning_plan(plan, make_profile())
        assert any("must not be encoded" in e for e in errors)

    def test_non_numeric_target_rejected(self):
        plan = make_plan(target_column="region")
        plan.columns[0].role = ColumnRole.feature
        plan.columns[1].role = ColumnRole.target
        plan.columns[1].encoding = EncodingStrategy.none
        errors = validate_cleaning_plan(plan, make_profile())
        assert any("must be numeric" in e for e in errors)

    def test_dropping_most_columns_rejected(self):
        plan = make_plan()
        for spec in plan.columns[1:]:
            spec.role = ColumnRole.drop
        errors = validate_cleaning_plan(plan, make_profile())
        assert any("drops" in e for e in errors)

    def test_parse_as_date_on_numeric_rejected(self):
        plan = make_plan()
        plan.columns[0].parse_as_date = True
        errors = validate_cleaning_plan(plan, make_profile())
        assert any("parse_as_date" in e for e in errors)


class TestModelingPlanSchema:
    def test_valid_plan_accepted(self):
        plan = ModelingPlan(candidate_models=[ModelName.linear_regression, ModelName.xgboost])
        assert validate_modeling_plan(plan, make_profile()) == []

    def test_out_of_range_folds_rejected_at_parse(self):
        with pytest.raises(ValidationError):
            ModelingPlan(
                candidate_models=[ModelName.linear_regression, ModelName.xgboost], cv_folds=50
            )

    def test_duplicate_models_rejected(self):
        plan = ModelingPlan(candidate_models=[ModelName.xgboost, ModelName.xgboost])
        errors = validate_modeling_plan(plan, make_profile())
        assert any("distinct" in e for e in errors)


class TestInsightsSchema:
    def make_sheet(self) -> FactSheet:
        return FactSheet(
            facts=[
                Fact(id="corr_top_1", kind="correlation", statement="x correlates", value=0.7),
                Fact(id="model_best", kind="model", statement="xgboost wins", value="xgboost"),
            ]
        )

    def make_report(self, fact_ids: list[str]) -> InsightsReport:
        return InsightsReport(
            executive_summary="Summary.",
            insights=[
                Insight(title="A", body="b", kind="finding", supporting_fact_ids=fact_ids),
                Insight(title="B", body="b", kind="caveat"),
                Insight(title="C", body="b", kind="recommendation"),
            ],
        )

    def test_valid_citations_accepted(self):
        report = self.make_report(["corr_top_1"])
        assert validate_insights(report, self.make_sheet()) == []

    def test_hallucinated_fact_id_rejected(self):
        report = self.make_report(["made_up_fact"])
        errors = validate_insights(report, self.make_sheet())
        assert any("unknown fact ids" in e for e in errors)

    def test_uncited_finding_rejected(self):
        report = self.make_report([])
        errors = validate_insights(report, self.make_sheet())
        assert any("cites no facts" in e for e in errors)

    def test_too_few_insights_rejected_at_parse(self):
        with pytest.raises(ValidationError):
            InsightsReport(
                executive_summary="s",
                insights=[Insight(title="A", body="b", kind="caveat")],
            )
