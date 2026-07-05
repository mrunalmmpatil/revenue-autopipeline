"""Human-readable label helpers for charts and business text."""

from autopipeline.reporting.labels import humanize_label, humanize_model_name


class TestHumanizeLabel:
    def test_date_parts(self):
        assert humanize_label("posting_date_month") == "Month"
        assert humanize_label("InvoiceDate_year") == "Year"
        assert humanize_label("order_quarter") == "Quarter"

    def test_engineered_prefixes_stripped(self):
        assert humanize_label("freq_StockCode") == "StockCode"
        assert humanize_label("numeric__Quantity") == "Quantity"

    def test_snake_case_title_cased(self):
        assert humanize_label("total_spa_revenue") == "Total Spa Revenue"

    def test_preserves_already_cased_tokens(self):
        assert humanize_label("Price") == "Price"
        assert humanize_label("VIN") == "VIN"

    def test_lowercase_single_token(self):
        assert humanize_label("odometer") == "Odometer"

    def test_posting_date_not_mistaken_for_date_part(self):
        assert humanize_label("posting_date") == "Posting Date"

    def test_empty(self):
        assert humanize_label("") == ""


class TestHumanizeModelName:
    def test_known_models(self):
        assert humanize_model_name("xgboost") == "XGBoost"
        assert humanize_model_name("random_forest") == "Random Forest"
        assert humanize_model_name("linear_regression") == "Linear Regression"
        assert humanize_model_name("ridge") == "Ridge"

    def test_unknown_falls_back_to_humanize(self):
        assert humanize_model_name("gradient_boosting") == "Gradient Boosting"
