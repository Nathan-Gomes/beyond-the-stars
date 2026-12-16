"""Export model predictions and evidence as one JSON file for the interactive web version of the simulator.

The browser cannot run scikit-learn, so this precomputes the saved models' predictions for every plan on the
web grid (default site and day; forecast 120-250 in steps of 10; 3-5 hour services; staff 2-8; meals 100-350).
Cost, coverage, target checks, the search and the frontier are recomputed in JavaScript with the same rules as
src/scenario_engine.py. `checks` holds Python search results the web code must reproduce exactly.

Usage: python scripts/export_web.py OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import BUILD_VERSION, DEFAULTS, MEALS_GRID, MODEL_ORDER, OUTPUTS_DIR, SEED, STAFF_GRID  # noqa: E402
from src.scenario_engine import Inputs, load_bundle, search, support_check  # noqa: E402
from src.train_models import add_features, chronological_split, predict_targets  # noqa: E402

DEMANDS = list(range(120, 251, 10))  # inside the default site's training support (111-253)
HOURS = [3, 4, 5]

CHECKS = [
    {},
    {"staff_count": 5},
    {"meals_prepared": 220},
    {"min_rating": 4.3, "max_wait": 12.0},
    {"min_rating": 4.0, "max_wait": 20.0, "min_coverage": 0.9},
    {"min_rating": 4.95},
    {"expected_demand": 180},
    {"expected_demand": 250, "service_hours": 5},
    {"expected_demand": 200, "service_hours": 3, "hourly_cost": 30.0},
    {"meal_cost": 8.0},
    {"expected_demand": 130, "min_coverage": 0.9},
]


def r(x, d=6):
    return [round(float(v), d) for v in x]


def main(out: Path) -> None:
    bundle = load_bundle()
    rows = [
        (d, h, s, m)
        for d in DEMANDS
        for h in HOURS
        for s in STAFF_GRID
        for m in MEALS_GRID
    ]
    X = pd.DataFrame(rows, columns=["expected_demand", "service_hours", "staff_count", "meals_prepared"])
    X["location"] = DEFAULTS["location"]
    X["day_of_week"] = DEFAULTS["day_of_week"]
    preds = predict_targets(bundle["models"], X)
    supported = (support_check(bundle, X) == "").to_numpy()

    evaluation = json.loads((OUTPUTS_DIR / "evaluation.json").read_text())
    data = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "simulated_service_periods.csv")
    feats = add_features(data)
    test = chronological_split(feats)["test"]

    checks = []
    for kw in CHECKS:
        res = search(bundle, Inputs(**kw))
        checks.append(
            {
                "inputs": kw,
                "status": res.status,
                "selected": None if res.selected is None else [int(res.selected.staff_count), int(res.selected.meals_prepared)],
                "higher": None
                if res.higher_service is None
                else [int(res.higher_service.staff_count), int(res.higher_service.meals_prepared)],
                "n_supported": int(res.plans["supported"].sum()),
                "n_feasible": int(res.plans["feasible"].sum()),
                "n_frontier": int(res.plans["on_frontier"].sum()),
            }
        )

    payload = {
        "build_version": BUILD_VERSION,
        "seed": SEED,
        "defaults": DEFAULTS,
        "axes": {"demand": DEMANDS, "hours": HOURS, "staff": STAFF_GRID, "meals": MEALS_GRID},
        "order": "demand, hours, staff, meals (row-major)",
        "pred": {"wait": r(preds["wait"]), "rating": r(preds["rating"]), "served": r(preds["served"])},
        "supported": [int(v) for v in supported],
        "evaluation": {
            "split": evaluation["split"],
            "rows_total": evaluation["rows_total"],
            "models": MODEL_ORDER,
            "test": {t: {m: evaluation["targets"][t]["test"][m]["mae"] for m in MODEL_ORDER} for t in evaluation["targets"]},
            "validation": {
                t: {m: evaluation["targets"][t]["validation"][m]["mae"] for m in MODEL_ORDER} for t in evaluation["targets"]
            },
            "capacity_rule_test": evaluation["targets"]["served"]["baselines"]["capacity_rule"]["test"]["mae"],
            "by_band": {
                t: {m: evaluation["targets"][t]["test_mae_by_demand_band"][m] for m in MODEL_ORDER}
                for t in evaluation["targets"]
            },
        },
        "observed": {
            "customers_per_staff_hour": r(feats["customers_per_staff_hour"], 2),
            "wait": r(data["observed_wait_minutes"], 2),
            "rating": r(data["observed_rating"], 3),
            "availability": r(data["observed_availability"], 3),
            "location": data["location"].tolist(),
        },
        "test_predictions": {
            "actual_wait": r(test["observed_wait_minutes"], 2),
            "pred_wait": r(np.clip(bundle["models"]["wait"].predict(test[bundle["features"]]), 0, 120), 2),
        },
        "checks": checks,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(rows):,} plans)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
