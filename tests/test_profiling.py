import numpy as np
import pandas as pd
import pytest

from autopipeline.ingestion import load_dataset
from autopipeline.profiling import build_profile
from autopipeline.schemas import MAX_SAMPLE_VALUES, SAMPLE_VALUE_MAX_LEN


class TestIngestion:
    def test_load_csv_roundtrip(self, tmp_path, synth_df):
        path = tmp_path / "data.csv"
        synth_df.head(50).to_csv(path, index=False)
        df = load_dataset(path)
        assert df.shape == (50, synth_df.shape[1])

    def test_load_parquet(self, tmp_path, synth_df):
        path = tmp_path / "data.parquet"
        synth_df.head(50).to_parquet(path, index=False)
        df = load_dataset(path)
        assert df.shape == (50, synth_df.shape[1])

    def test_header_whitespace_stripped(self, tmp_path):
        path = tmp_path / "messy.csv"
        path.write_text(" a , b \n1,2\n")
        df = load_dataset(path)
        assert list(df.columns) == ["a", "b"]

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_dataset(tmp_path / "nope.csv")

    def test_unsupported_suffix_raises(self, tmp_path):
        path = tmp_path / "data.xlsx"
        path.write_text("junk")
        with pytest.raises(ValueError, match="Unsupported"):
            load_dataset(path)


class TestProfiling:
    def test_shape_and_duplicates(self, synth_df, synth_profile):
        assert synth_profile.n_rows == len(synth_df)
        assert synth_profile.n_columns == synth_df.shape[1]
        assert synth_profile.n_duplicate_rows >= 5

    def test_null_fractions(self, synth_profile):
        assert synth_profile.column("promo_code").null_fraction > 0.6
        assert synth_profile.column("onboard_credit_used").null_fraction > 0.6
        assert synth_profile.column("total_spa_revenue").null_fraction == 0.0

    def test_date_detection(self, synth_profile):
        assert synth_profile.column("departure_date").looks_like_date
        assert not synth_profile.column("region").looks_like_date
        assert not synth_profile.column("passenger_count").looks_like_date

    def test_numeric_stats(self, synth_df, synth_profile):
        col = synth_profile.column("total_spa_revenue")
        assert col.is_numeric
        assert col.min == pytest.approx(float(synth_df["total_spa_revenue"].min()))
        assert col.mean == pytest.approx(float(synth_df["total_spa_revenue"].mean()))
        assert col.skewness is not None

    def test_categorical_has_no_numeric_stats(self, synth_profile):
        col = synth_profile.column("region")
        assert not col.is_numeric
        assert col.mean is None
        assert col.n_unique == 5

    def test_sample_values_truncated(self):
        df = pd.DataFrame({"long_text": ["x" * 500, "y" * 500, None], "n": [1, 2, 3]})
        profile = build_profile(df)
        samples = profile.column("long_text").sample_values
        assert 0 < len(samples) <= MAX_SAMPLE_VALUES
        assert all(len(s) <= SAMPLE_VALUE_MAX_LEN for s in samples)

    def test_all_null_column(self):
        df = pd.DataFrame({"empty": [np.nan, np.nan], "n": [1.0, 2.0]})
        profile = build_profile(df)
        col = profile.column("empty")
        assert col.null_fraction == 1.0
        assert col.sample_values == []
