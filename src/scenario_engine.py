"""Direct-cost model, plan evaluation, constrained search and the cost / rating frontier.

Direct cost = staff x service hours x hourly labour cost + meals prepared x ingredient cost per meal.
It excludes overhead, benefits, taxes and revenue, and a difference in direct cost is not profit or savings.
Ingredient cost already covers unsold meals, so leftovers are not charged twice.

Planning display, for forecast demand D > 0 and meals prepared M:
    S = predicted meals served, bounded to [0, min(M, D)]
    forecast coverage = S / D, estimated leftovers = M - S, unmet expected demand = D - S
These are forecast-based approximations; actual demand can exceed the forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src.config import BUNDLE_PATH, DEFAULTS, MEALS_GRID, STAFF_GRID
from src.train_models import predict_targets


class ModelArtifactsMissing(RuntimeError):
    pass


_BUNDLES: dict = {}


def load_bundle(path=BUNDLE_PATH) -> dict:
    """Load the model bundle once per process (serve.py preloads it before the server accepts visitors)."""
    if not path.exists():
        raise ModelArtifactsMissing(f"Model artifacts not found at {path}. Run: python -m src.pipeline")
    key = str(path.resolve())
    if key not in _BUNDLES:
        _BUNDLES[key] = joblib.load(path)
    return _BUNDLES[key]


# ---------------------------------------------------------------- cost


def direct_cost_cents(staff, hours, hourly_cost, meals, meal_cost) -> np.ndarray:
    """Direct cost in integer cents (used for ordering, so float noise never breaks ties)."""
    labour = np.rint(np.asarray(staff) * np.asarray(hours) * float(hourly_cost) * 100.0)
    food = np.rint(np.asarray(meals) * float(meal_cost) * 100.0)
    return (labour + food).astype(np.int64)


def direct_cost(staff, hours, hourly_cost, meals, meal_cost) -> float:
    return float(direct_cost_cents(staff, hours, hourly_cost, meals, meal_cost)) / 100.0


# ---------------------------------------------------------------- inputs


@dataclass
class Inputs:
    location: str = DEFAULTS["location"]
    day_of_week: str = DEFAULTS["day_of_week"]
    expected_demand: int = DEFAULTS["expected_demand"]
    staff_count: int = DEFAULTS["staff_count"]
    meals_prepared: int = DEFAULTS["meals_prepared"]
    service_hours: int = DEFAULTS["service_hours"]
    hourly_cost: float = DEFAULTS["hourly_cost"]
    meal_cost: float = DEFAULTS["meal_cost"]
    min_rating: float = DEFAULTS["min_rating"]
    max_wait: float = DEFAULTS["max_wait"]
    min_coverage: float = DEFAULTS["min_coverage"]
    extra: dict = field(default_factory=dict)

    def key(self) -> tuple:
        """Identity of everything a search result depends on; a change makes stored results stale."""
        return (
            self.location,
            self.day_of_week,
            int(self.expected_demand),
            int(self.service_hours),
            float(self.hourly_cost),
            float(self.meal_cost),
            float(self.min_rating),
            float(self.max_wait),
            float(self.min_coverage),
            int(self.staff_count),
            int(self.meals_prepared),
        )


class InvalidScenario(ValueError):
    pass


def validate(inputs: Inputs) -> None:
    if inputs.expected_demand <= 0:
        raise InvalidScenario("Expected demand must be greater than zero; coverage is undefined at zero demand.")
    if inputs.staff_count < 1:
        raise InvalidScenario("At least one employee is required.")
    if inputs.meals_prepared < 0:
        raise InvalidScenario("Meals prepared cannot be negative.")
    if inputs.service_hours <= 0:
        raise InvalidScenario("Service length must be greater than zero.")
    if inputs.hourly_cost < 0 or inputs.meal_cost < 0:
        raise InvalidScenario("Costs cannot be negative.")
    if not 0 < inputs.min_coverage <= 1:
        raise InvalidScenario("Coverage target must be between 0% and 100%.")


# ---------------------------------------------------------------- evaluation

_PRED_CACHE: dict = {}  # id(models) -> {(location, day, demand, hours, staff, meals): (wait, served, rating)}
_PRED_CACHE_LIMIT = 100_000
PLAN_KEY = ["location", "day_of_week", "expected_demand", "service_hours", "staff_count", "meals_prepared"]


def predict_cached(models: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """predict_targets with a per-plan memo: the app re-scores the same plans on every slider move.

    Predictions depend only on the six PLAN_KEY columns, so costs and targets can change without touching the models.
    """
    cache = _PRED_CACHE.setdefault(id(models), {})
    keys = list(df[PLAN_KEY].itertuples(index=False, name=None))
    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        if len(cache) + len(missing) > _PRED_CACHE_LIMIT:
            cache.clear()
        new = predict_targets(models, df.iloc[missing].reset_index(drop=True))
        for j, i in enumerate(missing):
            cache[keys[i]] = (float(new["wait"][j]), float(new["served"][j]), float(new["rating"][j]))
    vals = np.array([cache[k] for k in keys], dtype=float).reshape(len(keys), 3)
    return {"wait": vals[:, 0], "served": vals[:, 1], "rating": vals[:, 2]}


def warm(bundle: dict, location: str, day: str, demands, hours) -> int:
    """Precompute grid predictions for many forecasts in one batch (serve.py calls this before accepting visitors)."""
    rows = [(location, day, int(d), int(h), s, m) for d in demands for h in hours for s in STAFF_GRID for m in MEALS_GRID]
    predict_cached(bundle["models"], pd.DataFrame(rows, columns=PLAN_KEY))
    return len(rows)


def support_check(bundle: dict, plans: pd.DataFrame) -> pd.Series:
    """Return '' for supported plans, otherwise the reasons they fall outside training support."""
    sup = bundle["support"]
    reasons = pd.Series([""] * len(plans), index=plans.index, dtype=object)

    def flag(mask, text):
        nonlocal reasons
        reasons = reasons.where(~mask, reasons + np.where(reasons == "", "", "; ") + text)

    site_known = plans["location"].isin(sup["sites"].keys())
    flag(~site_known, "unknown site")
    for site, env in sup["sites"].items():
        lo, hi = env["expected_demand"]
        m = (plans["location"] == site) & ~plans["expected_demand"].between(lo, hi)
        flag(m, f"demand outside site range {lo:.0f}-{hi:.0f}")
    flag(~plans["service_hours"].isin(sup["service_hours"]), "service length not seen in training")
    flag(~plans["staff_count"].between(*sup["staff_count"]), "staff outside training range")
    flag(~plans["meals_prepared"].between(*sup["meals_prepared"]), "meals outside training range")
    demand = plans["expected_demand"].astype(float)
    cps = demand / (plans["staff_count"] * plans["service_hours"])
    lo, hi = sup["customers_per_staff_hour"]
    flag(~cps.between(lo, hi), "customers per staff-hour outside training support")
    mpc = plans["meals_prepared"] / demand
    lo, hi = sup["meals_per_expected_customer"]
    flag(~mpc.between(lo, hi), "meals per forecast customer outside training support")
    return reasons


def evaluate_plans(bundle: dict, inputs: Inputs, plans: pd.DataFrame) -> pd.DataFrame:
    """Predict and derive every displayed quantity for the given (staff, meals) plans."""
    validate(inputs)
    df = plans[["staff_count", "meals_prepared"]].copy().reset_index(drop=True)
    df["location"] = inputs.location
    df["day_of_week"] = inputs.day_of_week
    df["expected_demand"] = int(inputs.expected_demand)
    df["service_hours"] = int(inputs.service_hours)
    preds = predict_cached(bundle["models"], df)
    D = float(inputs.expected_demand)
    M = df["meals_prepared"].to_numpy(dtype=float)
    S = np.clip(preds["served"], 0.0, np.minimum(M, D))
    df["pred_wait"] = preds["wait"]
    df["pred_rating"] = preds["rating"]
    df["pred_served_model"] = preds["served"]
    df["pred_served"] = S
    df["coverage"] = S / D
    df["leftovers"] = M - S
    df["unmet"] = D - S
    df["cost_cents"] = direct_cost_cents(
        df["staff_count"], inputs.service_hours, inputs.hourly_cost, df["meals_prepared"], inputs.meal_cost
    )
    df["direct_cost"] = df["cost_cents"] / 100.0
    df["pass_rating"] = df["pred_rating"] >= inputs.min_rating
    df["pass_wait"] = df["pred_wait"] <= inputs.max_wait
    df["pass_coverage"] = df["coverage"] >= inputs.min_coverage
    df["unsupported_reason"] = support_check(bundle, df)
    df["supported"] = df["unsupported_reason"] == ""
    df["meets_targets"] = df["pass_rating"] & df["pass_wait"] & df["pass_coverage"]
    df["feasible"] = df["meets_targets"] & df["supported"]
    df["failed_targets"] = [
        ", ".join(t for t, ok in zip(("rating", "wait", "coverage"), row, strict=True) if not ok)
        for row in zip(df["pass_rating"], df["pass_wait"], df["pass_coverage"], strict=True)
    ]
    df["shortfall"] = (
        np.maximum(inputs.min_rating - df["pred_rating"], 0) / 0.1
        + np.maximum(df["pred_wait"] - inputs.max_wait, 0) / 1.0
        + np.maximum(inputs.min_coverage - df["coverage"], 0) / 0.01
    )  # in units of 0.1 rating points, minutes and coverage points
    return df


def grid() -> pd.DataFrame:
    return pd.DataFrame(
        [(s, m) for s in STAFF_GRID for m in MEALS_GRID], columns=["staff_count", "meals_prepared"]
    )


SELECTION_ORDER = ["cost_cents", "neg_rating", "leftovers", "staff_count", "meals_prepared"]


def _rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(neg_rating=-df["pred_rating"]).sort_values(SELECTION_ORDER, kind="mergesort")


def pareto_frontier(feasible: pd.DataFrame) -> pd.Index:
    """Feasible plans not dominated on (lower cost, higher rating). Identical points all stay on the frontier."""
    if feasible.empty:
        return feasible.index
    keep = []
    cost = feasible["cost_cents"].to_numpy()
    rating = feasible["pred_rating"].to_numpy()
    for i, idx in enumerate(feasible.index):
        dominated = np.any((cost <= cost[i]) & (rating >= rating[i]) & ((cost < cost[i]) | (rating > rating[i])))
        if not dominated:
            keep.append(idx)
    return pd.Index(keep)


@dataclass
class SearchResult:
    inputs: Inputs
    plans: pd.DataFrame  # full grid with flags
    current: pd.Series
    selected: pd.Series | None
    higher_service: pd.Series | None
    higher_service_note: str
    nearest: pd.DataFrame  # nearest alternatives when nothing qualifies (never labelled feasible)
    status: str


def search(bundle: dict, inputs: Inputs) -> SearchResult:
    validate(inputs)
    plans = evaluate_plans(bundle, inputs, grid())
    current = evaluate_plans(
        bundle, inputs, pd.DataFrame({"staff_count": [inputs.staff_count], "meals_prepared": [inputs.meals_prepared]})
    ).iloc[0]

    feasible = plans[plans["feasible"]]
    frontier_idx = pareto_frontier(feasible)
    plans["on_frontier"] = plans.index.isin(frontier_idx)

    selected = higher = None
    note = ""
    nearest = plans.iloc[0:0]
    if feasible.empty:
        status = "no_feasible_plan"
        nearest = plans[plans["supported"]].sort_values(["shortfall", "cost_cents"], kind="mergesort").head(3)
        note = "No supported plan meets all three targets."
    else:
        status = "ok"
        selected = _rank(feasible).iloc[0]
        frontier = plans.loc[frontier_idx]
        better = frontier[frontier["pred_rating"] > selected["pred_rating"]]
        if better.empty:
            note = "No feasible plan has a higher predicted rating than the selected plan."
        else:
            higher = _rank(better).iloc[0]
    plans["role"] = ""
    if selected is not None:
        plans.loc[selected.name, "role"] = "selected"
    if higher is not None:
        plans.loc[higher.name, "role"] = "higher_service"
    return SearchResult(inputs, plans, current, selected, higher, note, nearest, status)


def brute_force_minimum(plans: pd.DataFrame) -> pd.Series | None:
    """Independent reference for tests: plain Python loop over every plan, no pandas sorting."""
    best = None
    for _, row in plans.iterrows():
        if not (row["pass_rating"] and row["pass_wait"] and row["pass_coverage"] and row["supported"]):
            continue
        key = (row["cost_cents"], -row["pred_rating"], row["leftovers"], row["staff_count"], row["meals_prepared"])
        if best is None or key < best[0]:
            best = (key, row)
    return None if best is None else best[1]


def comparison_table(result: SearchResult) -> pd.DataFrame:
    rows = [("Current plan", result.current)]
    if result.selected is not None:
        rows.append(("Lowest-cost feasible", result.selected))
    if result.higher_service is not None:
        rows.append(("Higher service", result.higher_service))
    base = result.current["direct_cost"]
    out = []
    for label, r in rows:
        out.append(
            {
                "Plan": label,
                "Staff": int(r["staff_count"]),
                "Meals": int(r["meals_prepared"]),
                "Rating": r["pred_rating"],
                "Wait (min)": r["pred_wait"],
                "Coverage": r["coverage"],
                "Leftovers": r["leftovers"],
                "Direct cost": r["direct_cost"],
                "Change vs current": r["direct_cost"] - base,
                "Status": "Meets targets" if r["meets_targets"] and r["supported"] else _status_text(r),
            }
        )
    return pd.DataFrame(out)


def _status_text(r: pd.Series) -> str:
    if not r["supported"]:
        return "Outside training support"
    return "Misses " + r["failed_targets"]
