"""Shared constants: paths, seed, demo defaults and the plan grid.

Everything the app, the pipeline and the tests agree on lives here, so a default can only change in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
SCREENSHOTS_DIR = ROOT / "screenshots"

DATA_PATH = DATA_DIR / "simulated_service_periods.csv"
BUNDLE_PATH = Path(os.environ.get("BTS_BUNDLE_PATH", MODELS_DIR / "model_bundle.joblib"))
METADATA_PATH = MODELS_DIR / "metadata.json"

SEED = 20261215
BUILD_VERSION = "1.0.0"

# Fixed demo scenario. All figures are hypothetical.
DEFAULTS: dict = {
    "location": "Main Campus",
    "day_of_week": "Wed",
    "expected_demand": 220,
    "staff_count": 4,
    "meals_prepared": 200,
    "service_hours": 4,
    "hourly_cost": 22.0,
    "meal_cost": 4.50,
    "min_rating": 4.2,
    "max_wait": 15.0,
    "min_coverage": 0.95,
}

STAFF_GRID = list(range(2, 9))  # 2..8 inclusive -> 7 values
MEALS_GRID = list(range(100, 351, 10))  # 100..350 step 10 -> 26 values

TARGETS = ("wait", "served", "rating")
TARGET_COLUMNS = {
    "wait": "observed_wait_minutes",
    "served": "meals_served",
    "rating": "observed_rating",
}
TARGET_UNITS = {"wait": "minutes", "served": "meals", "rating": "rating points (1-5)"}
TARGET_LABELS = {"wait": "Wait", "served": "Meals served", "rating": "Rating"}

CATEGORICAL_FEATURES = ["location", "day_of_week"]
NUMERIC_FEATURES = [
    "expected_demand",
    "staff_count",
    "meals_prepared",
    "service_hours",
    "customers_per_staff_hour",
    "meals_per_expected_customer",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Model families in order of simplicity; the tie rule favours the earlier one.
MODEL_ORDER = ["historical_mean", "ridge", "random_forest"]
MODEL_LABELS = {
    "historical_mean": "Historical mean",
    "ridge": "Ridge regression",
    "random_forest": "Random Forest",
    "capacity_rule": "Capacity rule",
    "queue_rule": "Queueing rule",
}

# Tie rule, fixed before the test set was scored: a simpler model is kept if its validation MAE
# is within this relative margin of the best validation MAE.
TIE_TOLERANCE = 0.02
