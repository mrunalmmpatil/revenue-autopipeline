import numpy as np
import pandas as pd
import pytest

from autopipeline.agent.fallback import build_cleaning_plan
from autopipeline.cleaning.executor import apply_cleaning_plan
from autopipeline.cleaning.operations import (
    IMPUTERS,
    MISSING_LABEL,
    derive_date_features,
    outlier_bounds,
    parse_dates,
)
from autopipeline.schemas import (
    ImputationStrategy,
    OutlierMethod,
    OutlierSpec,
)


class TestImputers:
    def test_median(self):
        s = pd.Series([1.0, 2.0, np.nan, 3.0])
        assert IMPUTERS[ImputationStrategy.median](s).tolist() == [1.0, 2.0, 2.0, 3.0]

    def test_mean(self):
        s = pd.Series([1.0, np.nan, 3.0])
        assert IMPUTERS[ImputationStrategy.mean](s).tolist() == [1.0, 2.0, 3.0]

    def test_mode(self):
        s = pd.Series(["a", "a", None, "b"])
        assert IMPUTERS[ImputationStrategy.mode](s).tolist() == ["a", "a", "a", "b"]

    def test_constant_zero(self):
        s = pd.Series([np.nan, 5.0])
        assert IMPUTERS[ImputationStrategy.constant_zero](s).tolist() == [0.0, 5.0]

    def test_constant_missing(self):
        s = pd.Series([None, "x"])
        assert IMPUTERS[ImputationStrategy.constant_missing](s).tolist() == [MISSING_LABEL, "x"]

    def test_none_is_identity(self):
        s = pd.Series([np.nan, 1.0])
        assert IMPUTERS[ImputationStrategy.none](s).isna().sum() == 1


class TestOutlierBounds:
    def test_iqr_bounds_match_hand_computation(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
        low, high = outlier_bounds(s, OutlierSpec(method=OutlierMethod.iqr, iqr_multiplier=1.5))
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        assert low == pytest.approx(q1 - 1.5 * (q3 - q1))
        assert high == pytest.approx(q3 + 1.5 * (q3 - q1))

    def test_zscore_bounds(self):
        s = pd.Series(np.arange(100, dtype=float))
        low, high = outlier_bounds(
            s, OutlierSpec(method=OutlierMethod.zscore, zscore_threshold=3.0)
        )
        assert low == pytest.approx(s.mean() - 3 * s.std())
        assert high == pytest.approx(s.mean() + 3 * s.std())


class TestDates:
    def test_mixed_formats_parse(self):
        s = pd.Series(["2025-07-25", "25/07/2025", "2024-01-02"])
        parsed = parse_dates(s)
        assert parsed.notna().all()
        # Parsing normalizes to UTC; naive inputs keep their wall-clock date.
        assert parsed.iloc[0] == parsed.iloc[1] == pd.Timestamp("2025-07-25", tz="UTC")

    def test_mixed_timezones_parse(self):
        # Real-world columns (e.g. scraped posting_date across US regions) mix
        # UTC offsets; parsing must normalize to UTC, not raise "Mixed
        # timezones detected".
        s = pd.Series(
            [
                "2021-05-04T14:09:35-0600",
                "2021-04-28T04:51:06-0700",
                "2021-05-01T12:17:59-0500",
            ]
        )
        parsed = parse_dates(s)
        assert parsed.notna().all()
        assert str(parsed.dt.tz) == "UTC"

    def test_derive_date_features(self):
        df = pd.DataFrame({"d": ["2025-07-25", "15/01/2024"], "x": [1, 2]})
        out, derived = derive_date_features(df, "d")
        assert derived == ["d_year", "d_month", "d_quarter"]
        assert "d" not in out.columns
        assert out["d_year"].tolist() == [2025, 2024]
        assert out["d_month"].tolist() == [7, 1]
        assert out["d_quarter"].tolist() == [3, 1]


@pytest.fixture(scope="module")
def cleaned(synth_df, synth_profile):
    plan = build_cleaning_plan(synth_profile)
    clean_df, log = apply_cleaning_plan(synth_df, plan)
    return plan, clean_df, log


class TestFullPlanExecution:
    def test_dropped_columns_gone(self, cleaned):
        _, df, _ = cleaned
        for col in ("promo_code", "onboard_credit_used", "currency", "voyage_id"):
            assert col not in df.columns

    def test_date_replaced_by_derived_features(self, cleaned):
        _, df, _ = cleaned
        assert "departure_date" not in df.columns
        for col in ("departure_date_year", "departure_date_month", "departure_date_quarter"):
            assert col in df.columns

    def test_no_nulls_remain_in_kept_columns(self, cleaned):
        _, df, _ = cleaned
        assert df.isna().sum().sum() == 0

    def test_duplicates_removed(self, cleaned):
        _, df, _ = cleaned
        assert df.duplicated().sum() == 0

    def test_outliers_removed_from_target(self, synth_df, cleaned):
        plan, df, log = cleaned
        target = plan.target_column
        # the x8 outliers should be gone: max is now far closer to the median
        assert df[target].max() / df[target].median() < 5
        removal_actions = [a for a in log.actions if a.step == "outlier_remove"]
        assert any(a.column == target and a.rows_affected > 0 for a in removal_actions)

    def test_log_is_consistent(self, synth_df, cleaned):
        _, df, log = cleaned
        assert log.rows_before == len(synth_df)
        assert log.rows_after == len(df)
        assert log.rows_after < log.rows_before  # dupes + outliers removed
        steps = {a.step for a in log.actions}
        assert {"drop_column", "parse_dates", "drop_duplicates", "impute", "outlier_remove"} <= steps
