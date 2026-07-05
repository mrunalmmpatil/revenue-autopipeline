"""Human-readable labels for charts and business text.

Pure functions (no imports from the rest of the package) so any module —
charts, the HTML report, the Streamlit app, the business narrative — can turn
raw/engineered column names into words a stakeholder reads without a data
dictionary. e.g. ``posting_date_month`` -> ``Month``, ``freq_StockCode`` ->
``StockCode``, ``random_forest`` -> ``Random Forest``.
"""

from __future__ import annotations

# Derived date parts (a cleaner appends `{col}_year/_month/_quarter`): show just
# the part. "date" is intentionally excluded so `posting_date` -> "Posting Date".
_DATE_PARTS = frozenset({"year", "month", "quarter", "day", "week", "weekday", "dow", "hour"})

# Prefixes the encoders prepend; strip them before humanizing the real name.
_ENGINEERED_PREFIXES = ("freq_", "te_", "target_enc_", "onehot_", "num_", "numeric__", "frequency__")

_MODEL_NAMES = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def _humanize_token(token: str) -> str:
    # Keep acronyms (VIN) and already-mixed-case tokens (StockCode); title-case
    # plain lowercase words.
    if token.isupper() or (not token.islower() and any(c.isupper() for c in token[1:])):
        return token
    return token.capitalize()


def humanize_label(name: str) -> str:
    """Turn a raw/engineered column or feature name into a readable label."""
    if not name:
        return name
    raw = str(name)

    # Derived date part: "posting_date_month" -> "Month".
    if "_" in raw:
        tail = raw.rsplit("_", 1)[-1].lower()
        if tail in _DATE_PARTS:
            return tail.capitalize()

    # Strip an encoder prefix: "freq_StockCode" -> "StockCode".
    lower = raw.lower()
    for prefix in _ENGINEERED_PREFIXES:
        if lower.startswith(prefix):
            raw = raw[len(prefix) :]
            break

    # A single already-cased token (StockCode, VIN, Price): keep verbatim.
    if "_" not in raw and not raw.islower():
        return raw

    tokens = raw.replace("_", " ").split()
    return " ".join(_humanize_token(t) for t in tokens) or str(name)


def humanize_model_name(name: str) -> str:
    """Readable model name for the leaderboard/labels (falls back to humanize_label)."""
    return _MODEL_NAMES.get(str(name).lower(), humanize_label(name))
