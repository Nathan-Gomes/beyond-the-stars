"""Reproducible simulator for institutional dining service periods.

One row is one lunch service at one site on one date. The data-generating equations are documented in
data/DATA_DICTIONARY.md; any nonlinearity a model learns here was put there by this generator.

Run: python -m src.generate_data
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_PATH, MEALS_GRID, SEED, STAFF_GRID

START_DATE = "2023-01-02"
N_DATES = 800

# Site parameters: base_demand (customers on a typical weekday before seasonality), peak (share of arrivals in
# the busiest hour of a 4-hour service), rate (customers served per employee-hour on average) and rating_offset.
SITES: dict[str, dict[str, float]] = {
    "Main Campus": {"base_demand": 205, "peak": 0.36, "rate": 25.0, "rating_offset": 0.00},
    "Health Sciences": {"base_demand": 165, "peak": 0.40, "rate": 24.0, "rating_offset": 0.05},
    "Residence Hall": {"base_demand": 255, "peak": 0.33, "rate": 28.0, "rating_offset": -0.05},
    "Business Tower": {"base_demand": 145, "peak": 0.45, "rate": 23.0, "rating_offset": 0.03},
}

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DOW_DEMAND = {"Mon": 1.02, "Tue": 1.05, "Wed": 1.06, "Thu": 1.03, "Fri": 0.90, "Sat": 0.66, "Sun": 0.62}
DOW_PEAK = {"Mon": 1.0, "Tue": 1.0, "Wed": 1.0, "Thu": 1.0, "Fri": 0.97, "Sat": 0.88, "Sun": 0.88}
DOW_RATING = {"Mon": -0.02, "Tue": 0.0, "Wed": 0.0, "Thu": 0.0, "Fri": 0.05, "Sat": 0.03, "Sun": 0.03}

FORECAST_ERROR_SD = 0.09  # log-scale sd of actual / expected demand
RATE_SD = 0.10  # log-scale sd of the period's service rate
PEAK_CONCENTRATION = 60.0  # Beta concentration of the peak-hour share
EXPLORE_SHARE = 0.12  # share of periods whose staff or meals are set off-policy (grid coverage)

COLUMNS = [
    "service_id",
    "date",
    "location",
    "day_of_week",
    "service_hours",
    "expected_demand",
    "actual_demand",
    "staff_count",
    "meals_prepared",
    "peak_arrival_fraction",
    "observed_wait_minutes",
    "meals_served",
    "observed_availability",
    "leftover_meals",
    "observed_rating",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def capacity_per_hour(staff: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Customers served per hour: diminishing returns of 3% per employee above four (shared stations)."""
    staff = np.asarray(staff, dtype=float)
    return rate * staff * (1.0 - 0.03 * (staff - 4.0))


def wait_minutes(peak_arrivals: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    """Mean wait (before noise) from peak-hour utilisation: a queueing-style curve that turns into backlog growth."""
    rho = peak_arrivals / capacity
    rho_c = np.minimum(rho, 0.97)
    queue = 3.0 * rho_c / (1.0 - rho_c)
    overload = 60.0 * np.maximum(rho - 0.97, 0.0)
    return 2.0 + queue + overload


def rating_mean(wait: np.ndarray, availability: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Mean period rating (before noise): a wait threshold, a convex stockout penalty and their interaction."""
    short = 1.0 - availability
    return (
        4.55
        + offset
        - 0.95 * _sigmoid((wait - 15.0) / 3.5)
        - 2.0 * short
        - 4.0 * short**2
        - 0.04 * short * np.maximum(wait - 10.0, 0.0)
    )


def generate(seed: int = SEED, n_dates: int = N_DATES) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START_DATE, periods=n_dates, freq="D")
    rows = []
    for date in dates:
        dow = DAYS[date.day_of_week]
        season = 1.0 + 0.07 * np.cos(2 * np.pi * (date.month - 10) / 12)  # busier in autumn, quieter in spring
        for location, site in SITES.items():
            rows.append((date, dow, season, location, site))

    n = len(rows)
    date = np.array([r[0] for r in rows])
    dow = np.array([r[1] for r in rows])
    season = np.array([r[2] for r in rows])
    location = np.array([r[3] for r in rows])
    base = np.array([r[4]["base_demand"] for r in rows])
    peak_base = np.array([r[4]["peak"] for r in rows])
    rate_base = np.array([r[4]["rate"] for r in rows])
    offset = np.array([r[4]["rating_offset"] for r in rows])

    hours = rng.choice([3, 4, 5], size=n, p=[0.2, 0.6, 0.2])
    hours_factor = (hours / 4.0) ** 0.25  # longer service draws slightly more customers
    dow_demand = np.array([DOW_DEMAND[d] for d in dow])
    expected = base * dow_demand * season * hours_factor * rng.lognormal(0.0, 0.07, n)
    expected = np.clip(np.round(expected), 60, 400).astype(int)
    actual = np.round(expected * rng.lognormal(0.0, FORECAST_ERROR_SD, n)).astype(int)

    # Manager policy: roughly one employee per 48 forecast customers, meals at 78-125% of forecast, plus some
    # off-policy periods so every staffing / meal combination near typical demand appears in the data.
    staff = np.round(expected / 48.0 + rng.uniform(-1.5, 1.5, n))
    explore_staff = rng.random(n) < EXPLORE_SHARE
    staff[explore_staff] = rng.choice(STAFF_GRID, size=explore_staff.sum())
    staff = np.clip(staff, STAFF_GRID[0], STAFF_GRID[-1]).astype(int)

    meals = np.round(expected * rng.uniform(0.78, 1.25, n) / 10.0) * 10.0
    explore_meals = rng.random(n) < EXPLORE_SHARE
    meals[explore_meals] = rng.choice(MEALS_GRID, size=explore_meals.sum())
    meals = np.clip(meals, MEALS_GRID[0], MEALS_GRID[-1]).astype(int)

    # Peak concentration: longer services spread arrivals; weekends are less peaked.
    peak_mean = np.clip(peak_base * (4.0 / hours) ** 0.6 * np.array([DOW_PEAK[d] for d in dow]), 0.05, 0.9)
    peak = rng.beta(peak_mean * PEAK_CONCENTRATION, (1 - peak_mean) * PEAK_CONCENTRATION)

    rate = rate_base * rng.lognormal(0.0, RATE_SD, n)
    capacity = capacity_per_hour(staff, rate)
    wait = wait_minutes(actual * peak, capacity) + rng.normal(0.0, 1.5, n)
    wait = np.clip(wait, 0.5, 90.0)

    # Long waits make some customers walk away; served meals are capped by meals prepared and by demand.
    balk = np.clip((wait - 20.0) / 100.0, 0.0, 0.25)
    served = np.minimum(meals, np.round(actual * (1.0 - balk))).astype(int)
    availability = np.where(actual > 0, np.minimum(1.0, meals / np.maximum(actual, 1)), 1.0)
    leftover = meals - served

    rating = rating_mean(wait, availability, offset + np.array([DOW_RATING[d] for d in dow]))
    rating = np.clip(rating + rng.normal(0.0, 0.10, n), 1.0, 5.0)

    df = pd.DataFrame(
        {
            "service_id": [f"S{i + 1:05d}" for i in range(n)],
            "date": pd.to_datetime(date).strftime("%Y-%m-%d"),
            "location": location,
            "day_of_week": dow,
            "service_hours": hours,
            "expected_demand": expected,
            "actual_demand": actual,
            "staff_count": staff,
            "meals_prepared": meals,
            "peak_arrival_fraction": peak.round(4),
            "observed_wait_minutes": wait.round(2),
            "meals_served": served,
            "observed_availability": availability.round(4),
            "leftover_meals": leftover,
            "observed_rating": rating.round(3),
        }
    )
    return df[COLUMNS]


def main() -> None:
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"wrote {len(df):,} service periods to {DATA_PATH}")


if __name__ == "__main__":
    main()
