"""Synthetic cruise-spa revenue dataset generator.

Mimics the motivating internship dataset: one row per voyage with ship/region/
season context, nationality and age-group demographics, spa-category revenues,
and a ``total_spa_revenue`` target. Data-quality pathologies (nulls, outliers,
duplicates, mixed date formats, constant and id-like columns) are injected
deliberately so the cleaning stage has real work to do.

Everything is driven by a single seed for full reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMN = "total_spa_revenue"

SHIPS = [
    "Aurora Star",
    "Ocean Majesty",
    "Coral Princess",
    "Northern Light",
    "Sea Serenade",
    "Pacific Pearl",
    "Golden Horizon",
    "Misty Voyager",
]
SHIP_CAPACITY = np.array([2200, 2800, 1800, 1500, 2400, 3000, 2000, 1600])

REGIONS = ["Caribbean", "Mediterranean", "Alaska", "Baltic", "Asia-Pacific"]
REGION_PROBS = [0.30, 0.25, 0.15, 0.12, 0.18]
REGION_MULTIPLIER = {
    "Caribbean": 1.25,
    "Mediterranean": 1.15,
    "Alaska": 0.90,
    "Baltic": 0.85,
    "Asia-Pacific": 1.00,
}

SEASON_BY_MONTH = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
SEASON_MULTIPLIER = {"Winter": 0.90, "Spring": 1.00, "Summer": 1.30, "Autumn": 0.95}

NATIONALITIES = [
    "usa", "uk", "germany", "canada", "australia",
    "india", "china", "japan", "brazil", "france",
]
NATIONALITY_ALPHA = np.array([8, 5, 4, 3, 3, 2, 2, 2, 1, 1], dtype=float)

AGE_GROUPS = ["kids", "teenagers", "young_adults", "adults", "middle_aged", "senior_citizens"]
AGE_ALPHA = np.array([1.2, 1.5, 2.5, 3.0, 2.8, 2.2])

SPA_CATEGORIES = ["massage", "facial", "salon", "wellness", "retail"]
SPA_BASE_RATE = {"massage": 22.0, "facial": 14.0, "salon": 9.0, "wellness": 12.0, "retail": 7.0}

# Pathology knobs (fractions of rows)
DUPLICATE_FRAC = 0.01
OUTLIER_FRAC = 0.02
OUTLIER_FACTOR = 8.0
NONISO_DATE_FRAC = 0.10
PROMO_NULL_FRAC = 0.70
CREDIT_NULL_FRAC = 0.65
SPORADIC_NULL_FRAC = 0.03
SPORADIC_NULL_COLUMNS = ["occupancy_rate", "share_india", "share_brazil", "salon_revenue"]


def generate(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate the synthetic dataset with exactly ``n_rows`` rows (duplicates included)."""
    rng = np.random.default_rng(seed)
    n_dup = max(1, round(DUPLICATE_FRAC * n_rows))
    n = n_rows - n_dup

    ship_idx = rng.integers(0, len(SHIPS), n)
    region = rng.choice(REGIONS, n, p=REGION_PROBS)
    departure = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    month = departure.month
    season = np.array([SEASON_BY_MONTH[m] for m in month])
    fiscal_quarter = np.array([f"FQ{(m - 1) // 3 + 1}" for m in month])

    duration_days = rng.integers(3, 22, n)
    occupancy_rate = np.clip(rng.normal(0.85, 0.08, n), 0.55, 1.0)
    passenger_count = (SHIP_CAPACITY[ship_idx] * occupancy_rate).round().astype(int)

    nat_shares = rng.dirichlet(NATIONALITY_ALPHA, n)
    age_shares = rng.dirichlet(AGE_ALPHA, n)

    region_mult = np.array([REGION_MULTIPLIER[r] for r in region])
    season_mult = np.array([SEASON_MULTIPLIER[s] for s in season])
    duration_mult = np.sqrt(duration_days / 7.0)

    cat_revenue = {}
    for cat in SPA_CATEGORIES:
        noise = rng.lognormal(0.0, 0.15, n)
        cat_revenue[cat] = (
            passenger_count * SPA_BASE_RATE[cat] * region_mult * season_mult * duration_mult * noise
        )
    cat_matrix = np.column_stack(list(cat_revenue.values()))
    total = cat_matrix.sum(axis=1)
    total = total + rng.normal(0.0, 0.02 * total.mean(), n)

    df = pd.DataFrame(
        {
            "voyage_id": [f"VY{i:05d}" for i in range(1, n + 1)],
            "ship_name": np.array(SHIPS)[ship_idx],
            "region": region,
            "season": season,
            "fiscal_quarter": fiscal_quarter,
            "departure_date": departure.strftime("%Y-%m-%d"),
            "duration_days": duration_days,
            "passenger_count": passenger_count,
            "occupancy_rate": occupancy_rate.round(4),
            "currency": "USD",  # constant column pathology
        }
    )
    for j, nat in enumerate(NATIONALITIES):
        df[f"share_{nat}"] = nat_shares[:, j].round(4)
    # Age-group revenues: noisy split of the total (do not sum exactly)
    for j, grp in enumerate(AGE_GROUPS):
        grp_noise = rng.lognormal(0.0, 0.10, n)
        df[f"revenue_{grp}"] = (total * age_shares[:, j] * grp_noise).round(2)
    for cat in SPA_CATEGORIES:
        df[f"{cat}_revenue"] = cat_revenue[cat].round(2)
    df[TARGET_COLUMN] = total.round(2)

    # Pathology: mixed date formats in ~10% of rows
    noniso = rng.random(n) < NONISO_DATE_FRAC
    df.loc[noniso, "departure_date"] = departure[noniso].strftime("%d/%m/%Y")

    # Pathology: two mostly-null columns
    promo = rng.choice(["SPA10", "SUMMER15", "VIP20"], n)
    df["promo_code"] = np.where(rng.random(n) < PROMO_NULL_FRAC, None, promo)
    credit = (rng.lognormal(4.0, 0.6, n)).round(2)
    df["onboard_credit_used"] = np.where(rng.random(n) < CREDIT_NULL_FRAC, np.nan, credit)

    # Pathology: sporadic nulls in a few feature columns
    for col in SPORADIC_NULL_COLUMNS:
        mask = rng.random(n) < SPORADIC_NULL_FRAC
        df.loc[mask, col] = np.nan

    # Pathology: revenue outliers (x8) on the target and category columns
    outlier_idx = rng.choice(n, size=max(1, round(OUTLIER_FRAC * n)), replace=False)
    revenue_cols = [f"{c}_revenue" for c in SPA_CATEGORIES] + [TARGET_COLUMN]
    df.loc[outlier_idx, revenue_cols] = df.loc[outlier_idx, revenue_cols] * OUTLIER_FACTOR

    # Pathology: duplicate rows appended, then shuffled
    dup_idx = rng.choice(n, size=n_dup, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df
