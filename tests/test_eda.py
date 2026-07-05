import pandas as pd
import pytest

from autopipeline.agent.fallback import build_cleaning_plan
from autopipeline.cleaning.executor import apply_cleaning_plan
from autopipeline.eda import (
    MAX_GROUP_LEVELS,
    TOP_CORRELATION_FACTS,
    build_fact_sheet,
    run_eda,
)
from autopipeline.schemas import CleaningLog, EDAResult, FactSheet
from autopipeline.synth import TARGET_COLUMN


@pytest.fixture(scope="module")
def cleaned(synth_df, synth_profile):
    plan = build_cleaning_plan(synth_profile)
    return apply_cleaning_plan(synth_df, plan)


@pytest.fixture(scope="module")
def clean_df(cleaned) -> pd.DataFrame:
    return cleaned[0]


@pytest.fixture(scope="module")
def cleaning_log(cleaned) -> CleaningLog:
    return cleaned[1]


@pytest.fixture(scope="module")
def eda(clean_df) -> EDAResult:
    return run_eda(clean_df, TARGET_COLUMN)


@pytest.fixture(scope="module")
def fact_sheet(eda, cleaning_log) -> FactSheet:
    return build_fact_sheet(eda, TARGET_COLUMN, log=cleaning_log)


class TestRunEDA:
    def test_summary_stats_match_pandas(self, clean_df, eda):
        stats = eda.summary_stats[TARGET_COLUMN]
        assert stats["mean"] == pytest.approx(float(clean_df[TARGET_COLUMN].mean()))
        assert stats["median"] == pytest.approx(float(clean_df[TARGET_COLUMN].median()))
        assert stats["std"] == pytest.approx(float(clean_df[TARGET_COLUMN].std()))
        assert stats["min"] == pytest.approx(float(clean_df[TARGET_COLUMN].min()))
        assert stats["max"] == pytest.approx(float(clean_df[TARGET_COLUMN].max()))

    def test_summary_stats_cover_all_numeric_columns(self, clean_df, eda):
        numeric = clean_df.select_dtypes(include="number").columns
        assert set(eda.summary_stats) == set(numeric)

    def test_correlations_exclude_target_and_are_bounded(self, eda):
        assert TARGET_COLUMN not in eda.correlations_with_target
        assert eda.correlations_with_target
        assert all(-1.0 <= r <= 1.0 for r in eda.correlations_with_target.values())

    def test_correlations_sorted_by_strength(self, eda):
        strengths = [abs(r) for r in eda.correlations_with_target.values()]
        assert strengths == sorted(strengths, reverse=True)

    def test_revenue_components_correlate_strongly(self, eda):
        # massage is the largest revenue component of the synthetic target
        assert eda.correlations_with_target["massage_revenue"] > 0.8
        assert eda.correlations_with_target["passenger_count"] > 0.3

    def test_correlation_matrix_properties(self, eda):
        matrix = eda.correlation_matrix
        assert TARGET_COLUMN in matrix
        for row, cols in matrix.items():
            assert cols[row] == pytest.approx(1.0)
            for col, r in cols.items():
                assert -1.0 <= r <= 1.0 + 1e-12
                assert matrix[col][row] == pytest.approx(r)

    def test_group_revenue_dimensions(self, eda):
        assert "region" in eda.group_revenue
        assert "season" in eda.group_revenue
        assert "ship_name" in eda.group_revenue
        # constant column is dropped by cleaning and must not appear
        assert "currency" not in eda.group_revenue
        for levels in eda.group_revenue.values():
            assert 2 <= len(levels) <= MAX_GROUP_LEVELS

    def test_group_revenue_reflects_seeded_multipliers(self, eda):
        region = eda.group_revenue["region"]
        assert region["Caribbean"] > region["Baltic"]
        season = eda.group_revenue["season"]
        assert next(iter(season)) == "Summer"  # highest seeded multiplier (1.30)

    def test_group_levels_sorted_by_mean_descending(self, eda):
        for levels in eda.group_revenue.values():
            means = list(levels.values())
            assert means == sorted(means, reverse=True)

    def test_group_means_match_pandas(self, clean_df, eda):
        expected = clean_df.groupby("region")[TARGET_COLUMN].mean()
        for level, mean in eda.group_revenue["region"].items():
            assert mean == pytest.approx(float(expected[level]))

    def test_deterministic(self, clean_df, eda):
        again = run_eda(clean_df, TARGET_COLUMN)
        assert again.model_dump() == eda.model_dump()

    def test_missing_target_raises(self, clean_df):
        with pytest.raises(ValueError, match="not found"):
            run_eda(clean_df, "no_such_column")

    def test_non_numeric_target_raises(self, clean_df):
        with pytest.raises(ValueError, match="numeric"):
            run_eda(clean_df, "region")


class TestFactSheet:
    def test_fact_ids_unique(self, fact_sheet):
        ids = [f.id for f in fact_sheet.facts]
        assert len(ids) == len(set(ids))

    def test_target_facts(self, clean_df, fact_sheet):
        by_id = {f.id: f for f in fact_sheet.facts}
        assert by_id["target_mean"].value == pytest.approx(
            float(clean_df[TARGET_COLUMN].mean())
        )
        assert by_id["target_mean"].kind == "target"
        assert TARGET_COLUMN in by_id["target_mean"].statement
        assert {"target_median", "target_std", "target_range"} <= set(by_id)

    def test_correlation_facts_are_the_strongest(self, eda, fact_sheet):
        corr_facts = [f for f in fact_sheet.facts if f.kind == "correlation"]
        assert len(corr_facts) == TOP_CORRELATION_FACTS
        expected = list(eda.correlations_with_target)[:TOP_CORRELATION_FACTS]
        assert [f.id for f in corr_facts] == [f"corr_{name}" for name in expected]

    def test_group_facts_name_top_and_bottom_levels(self, eda, fact_sheet):
        by_id = {f.id: f for f in fact_sheet.facts}
        region = eda.group_revenue["region"]
        top, bottom = list(region)[0], list(region)[-1]
        assert f"'{top}'" in by_id["group_region_top"].statement
        assert f"'{bottom}'" in by_id["group_region_bottom"].statement
        assert by_id["group_region_ratio"].value == pytest.approx(
            region[top] / region[bottom]
        )

    def test_data_quality_facts_from_log(self, fact_sheet, cleaning_log):
        by_id = {f.id: f for f in fact_sheet.facts}
        assert by_id["dq_rows"].value == float(cleaning_log.rows_after)
        assert "dq_duplicates" in by_id  # synth injects ~1% duplicate rows
        assert "dq_outliers_removed" in by_id  # x8 target outliers removed via IQR
        assert "dq_columns_dropped" in by_id  # promo_code / currency etc.
        assert "promo_code" in by_id["dq_columns_dropped"].statement

    def test_no_log_means_no_dq_row_facts(self, eda):
        sheet = build_fact_sheet(eda, TARGET_COLUMN)
        assert not any(f.id.startswith("dq_") for f in sheet.facts)

    def test_deterministic(self, eda, cleaning_log, fact_sheet):
        again = build_fact_sheet(eda, TARGET_COLUMN, log=cleaning_log)
        assert again.model_dump() == fact_sheet.model_dump()

    def test_all_fact_ids_resolve_via_fact_sheet_ids(self, fact_sheet):
        assert fact_sheet.ids() == {f.id for f in fact_sheet.facts}


class TestBusinessMetrics:
    def test_business_metrics_present(self, eda):
        assert eda.business is not None

    def test_totals_match_pandas(self, clean_df, eda):
        biz = eda.business
        assert biz.total_revenue == pytest.approx(float(clean_df[TARGET_COLUMN].sum()))
        assert biz.n_transactions == len(clean_df)
        assert biz.avg_transaction == pytest.approx(float(clean_df[TARGET_COLUMN].mean()))

    def test_revenue_share_uses_sums_not_means(self, clean_df, eda):
        share = eda.business.revenue_share["region"]
        sums = clean_df.groupby("region")[TARGET_COLUMN].sum()
        assert share.level == sums.idxmax()
        assert share.share == pytest.approx(
            float(sums.max() / clean_df[TARGET_COLUMN].sum())
        )

    def test_monthly_revenue_matches_pandas(self, clean_df, eda):
        monthly = eda.business.monthly_revenue
        assert monthly, "synth data has a parsed date column"
        assert all(len(key) == 7 and key[4] == "-" for key in monthly)
        assert list(monthly) == sorted(monthly)  # chronological
        year_col = next(c for c in clean_df.columns if c.endswith("_year"))
        month_col = f"{year_col[: -len('_year')]}_month"
        frame = clean_df[[year_col, month_col, TARGET_COLUMN]].dropna()
        sums = frame.groupby([year_col, month_col])[TARGET_COLUMN].sum()
        assert len(monthly) == len(sums)
        for (year, month), value in sums.items():
            assert monthly[f"{int(year):04d}-{int(month):02d}"] == pytest.approx(
                float(value)
            )

    def test_mom_growth_and_extreme_months(self, eda):
        biz = eda.business
        months = list(biz.monthly_revenue)
        assert len(months) >= 2
        previous, latest = biz.monthly_revenue[months[-2]], biz.monthly_revenue[months[-1]]
        assert biz.mom_growth == pytest.approx((latest - previous) / previous)
        assert biz.best_month == max(months, key=lambda m: (biz.monthly_revenue[m], m))
        assert biz.worst_month == min(months, key=lambda m: (biz.monthly_revenue[m], m))

    def test_no_date_columns_skips_time_metrics(self, clean_df):
        dated = [
            c for c in clean_df.columns if c.endswith(("_year", "_month", "_quarter"))
        ]
        biz = run_eda(clean_df.drop(columns=dated), TARGET_COLUMN).business
        assert biz.monthly_revenue == {}
        assert biz.mom_growth is None
        assert biz.best_month is None and biz.worst_month is None

    def test_single_month_has_no_growth_or_extremes(self):
        df = pd.DataFrame(
            {
                "rev": [10.0, 20.0, 30.0],
                "d_year": [2024, 2024, 2024],
                "d_month": [3, 3, 3],
                "d_quarter": [1, 1, 1],
            }
        )
        biz = run_eda(df, "rev").business
        assert list(biz.monthly_revenue) == ["2024-03"]
        assert biz.mom_growth is None and biz.best_month is None

    def test_nonpositive_total_skips_revenue_share(self):
        df = pd.DataFrame({"rev": [-5.0, -3.0], "seg": ["a", "b"]})
        biz = run_eda(df, "rev").business
        assert biz.total_revenue == pytest.approx(-8.0)
        assert biz.revenue_share == {}


class TestBusinessFacts:
    def test_core_business_facts(self, clean_df, fact_sheet):
        by_id = {f.id: f for f in fact_sheet.facts}
        assert by_id["biz_total_revenue"].value == pytest.approx(
            float(clean_df[TARGET_COLUMN].sum())
        )
        assert by_id["biz_transactions"].value == float(len(clean_df))
        assert by_id["biz_avg_transaction"].kind == "business"
        assert "cleaned rows" in by_id["biz_total_revenue"].statement

    def test_share_and_time_facts(self, eda, fact_sheet):
        by_id = {f.id: f for f in fact_sheet.facts}
        for dim in eda.business.revenue_share:
            assert f"biz_share_{dim}" in by_id
        assert by_id["biz_mom_growth"].value == pytest.approx(eda.business.mom_growth)
        assert by_id["biz_best_month"].value == eda.business.best_month
        assert by_id["biz_worst_month"].value == eda.business.worst_month

    def test_no_business_metrics_means_no_biz_facts(self, eda):
        stripped = eda.model_copy(update={"business": None})
        sheet = build_fact_sheet(stripped, TARGET_COLUMN)
        assert not any(f.id.startswith("biz_") for f in sheet.facts)
