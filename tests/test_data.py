"""Simulated data: reproducibility, schema, physical bounds and coverage of the plan grid."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_PATH, DEFAULTS, SEED
from src.generate_data import COLUMNS, SITES, generate

SCHEMA = [
    "service_id", "date", "location", "service_hours", "expected_demand", "actual_demand", "staff_count",
    "meals_prepared", "peak_arrival_fraction", "observed_wait_minutes", "meals_served", "observed_availability",
    "leftover_meals", "observed_rating",
]


def test_same_seed_reproduces_saved_csv(data):
    regenerated = generate(SEED)
    csv = regenerated.to_csv(index=False).encode()
    assert hashlib.sha256(csv).hexdigest() == hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()


def test_different_seed_changes_data():
    assert not generate(SEED + 1).equals(generate(SEED))


def test_row_count_sites_and_dates(data):
    assert len(data) >= 3000
    assert data["location"].nunique() == len(SITES) >= 3
    assert data["date"].nunique() >= 700
    assert data["service_id"].is_unique


@pytest.mark.parametrize("col", SCHEMA)
def test_required_columns_present(data, col):
    assert col in data.columns


def test_column_order(data):
    assert list(data.columns) == COLUMNS


def test_rating_bounds(data):
    assert data["observed_rating"].between(1, 5).all()


def test_availability_bounds(data):
    assert data["observed_availability"].between(0, 1).all()


def test_served_never_exceeds_demand_or_prepared(data):
    assert (data["meals_served"] <= data["actual_demand"]).all()
    assert (data["meals_served"] <= data["meals_prepared"]).all()
    assert (data["meals_served"] >= 0).all()


def test_leftovers_are_prepared_minus_served(data):
    assert (data["leftover_meals"] == data["meals_prepared"] - data["meals_served"]).all()
    assert (data["leftover_meals"] >= 0).all()


def test_wait_positive_and_bounded(data):
    assert data["observed_wait_minutes"].between(0, 90).all()


def test_peak_fraction_bounded(data):
    assert data["peak_arrival_fraction"].between(0, 1).all()


def test_forecast_error_present(data):
    ratio = data["actual_demand"] / data["expected_demand"]
    assert 0.05 < np.log(ratio).std() < 0.15
    assert (data["actual_demand"] != data["expected_demand"]).mean() > 0.9


def test_sites_differ(data):
    means = data.groupby("location")["expected_demand"].mean()
    assert means.max() - means.min() > 50


def test_grid_coverage_near_default(data):
    near = data[
        (data["location"] == DEFAULTS["location"])
        & (data["service_hours"] == DEFAULTS["service_hours"])
        & data["expected_demand"].between(190, 250)
    ]
    for staff in (3, 4, 5, 6):
        assert (near["staff_count"] == staff).sum() >= 10, staff
    assert near["meals_prepared"].between(180, 260).sum() >= 100


def test_default_scenario_is_typical(data):
    site = data[data["location"] == DEFAULTS["location"]]["expected_demand"]
    assert site.quantile(0.1) < DEFAULTS["expected_demand"] < site.quantile(0.95)


def test_dates_are_iso_and_sorted(data):
    parsed = pd.to_datetime(data["date"], format="%Y-%m-%d")
    assert parsed.is_monotonic_increasing
