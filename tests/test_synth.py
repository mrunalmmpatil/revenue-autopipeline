
import pandas as pd

from autopipeline.synth import (
    AGE_GROUPS,
    NATIONALITIES,
    SPA_CATEGORIES,
    TARGET_COLUMN,
    generate,
)


def test_shape_and_columns():
    df = generate(n_rows=1000, seed=42)
    assert len(df) == 1000
    expected_cols = (
        10  # voyage/ship/region/season/fq/date/duration/passengers/occupancy/currency
        + len(NATIONALITIES)
        + len(AGE_GROUPS)
        + len(SPA_CATEGORIES)
        + 1  # target
        + 2  # promo_code, onboard_credit_used
    )
    assert df.shape[1] == expected_cols
    assert TARGET_COLUMN in df.columns


def test_seed_determinism():
    a = generate(n_rows=500, seed=7)
    b = generate(n_rows=500, seed=7)
    pd.testing.assert_frame_equal(a, b)
    c = generate(n_rows=500, seed=8)
    assert not a.equals(c)


def test_pathologies_present():
    df = generate(n_rows=1000, seed=42)

    # two mostly-null columns
    assert df["promo_code"].isna().mean() > 0.6
    assert df["onboard_credit_used"].isna().mean() > 0.6

    # sporadic nulls
    assert 0 < df["occupancy_rate"].isna().mean() < 0.10
    assert 0 < df["salon_revenue"].isna().mean() < 0.10

    # duplicates ~1%
    assert df.duplicated().sum() >= 5

    # constant column
    assert df["currency"].nunique() == 1

    # id-like column: near-unique
    assert df["voyage_id"].nunique() / len(df) > 0.95

    # outliers: max total revenue far above the median
    assert df[TARGET_COLUMN].max() / df[TARGET_COLUMN].median() > 5

    # mixed date formats
    iso = df["departure_date"].str.match(r"\d{4}-\d{2}-\d{2}").sum()
    dmy = df["departure_date"].str.match(r"\d{2}/\d{2}/\d{4}").sum()
    assert iso > 0 and dmy > 0
    assert iso + dmy == len(df)


def test_target_is_positive_and_related_to_categories():
    df = generate(n_rows=1000, seed=42)
    assert (df[TARGET_COLUMN] > 0).all()
    cat_sum = df[[f"{c}_revenue" for c in SPA_CATEGORIES]].sum(axis=1)
    corr = cat_sum.corr(df[TARGET_COLUMN])
    assert corr > 0.95
