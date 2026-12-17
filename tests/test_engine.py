"""Cost arithmetic, derived quantities, constrained search, frontier and edge cases."""

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULTS
from src.scenario_engine import (
    Inputs,
    InvalidScenario,
    brute_force_minimum,
    comparison_table,
    direct_cost,
    direct_cost_cents,
    evaluate_plans,
    grid,
    pareto_frontier,
    search,
)


def test_default_cost_is_1252():
    d = DEFAULTS
    assert direct_cost(d["staff_count"], d["service_hours"], d["hourly_cost"], d["meals_prepared"], d["meal_cost"]) == 1252


def test_one_more_employee_costs_88():
    assert direct_cost(5, 4, 22, 200, 4.5) - direct_cost(4, 4, 22, 200, 4.5) == 88


def test_twenty_more_meals_cost_90():
    assert direct_cost(4, 4, 22, 220, 4.5) - direct_cost(4, 4, 22, 200, 4.5) == 90


def test_cost_in_integer_cents():
    c = direct_cost_cents(np.array([3, 4]), 4, 22.1, np.array([110, 200]), 4.33)
    assert c.dtype == np.int64
    assert c.tolist() == [round(3 * 4 * 22.1 * 100) + round(110 * 4.33 * 100), round(4 * 4 * 22.1 * 100) + 86600]


def test_grid_is_7_by_26():
    g = grid()
    assert len(g) == 182 == 7 * 26
    assert not g.duplicated().any()


def test_derived_quantities_respect_bounds(default_result):
    p = default_result.plans
    D = DEFAULTS["expected_demand"]
    assert (p["pred_served"] >= 0).all()
    assert (p["pred_served"] <= np.minimum(p["meals_prepared"], D) + 1e-9).all()
    assert p["coverage"].between(0, 1).all()
    assert (p["leftovers"] >= -1e-9).all()
    assert np.allclose(p["leftovers"] + p["pred_served"], p["meals_prepared"])
    assert np.allclose(p["unmet"] + p["pred_served"], D)
    assert p["pred_rating"].between(1, 5).all()
    assert (p["pred_wait"] >= 0).all()


def test_zero_demand_blocked(bundle):
    with pytest.raises(InvalidScenario, match="greater than zero"):
        search(bundle, Inputs(expected_demand=0))


@pytest.mark.parametrize(
    "kwargs",
    [{"staff_count": 0}, {"meals_prepared": -10}, {"service_hours": 0}, {"hourly_cost": -1}, {"min_coverage": 0}],
)
def test_invalid_inputs_rejected(bundle, kwargs):
    with pytest.raises(InvalidScenario):
        search(bundle, Inputs(**kwargs))


def test_default_selection_matches_brute_force(default_result):
    ref = brute_force_minimum(default_result.plans)
    sel = default_result.selected
    assert (int(sel["staff_count"]), int(sel["meals_prepared"])) == (int(ref["staff_count"]), int(ref["meals_prepared"]))


@pytest.mark.parametrize(
    "targets",
    [
        {"min_rating": 4.0, "max_wait": 20.0, "min_coverage": 0.9},
        {"min_rating": 4.3, "max_wait": 12.0, "min_coverage": 0.95},
        {"min_rating": 4.4, "max_wait": 10.0, "min_coverage": 0.97},
        {"min_rating": 3.5, "max_wait": 40.0, "min_coverage": 0.8},
        {"min_rating": 4.2, "max_wait": 15.0, "min_coverage": 0.95, "hourly_cost": 35.0},
        {"min_rating": 4.2, "max_wait": 15.0, "min_coverage": 0.95, "meal_cost": 9.0},
        {"min_rating": 4.1, "max_wait": 15.0, "min_coverage": 0.95, "expected_demand": 190},
        {"min_rating": 4.1, "max_wait": 15.0, "min_coverage": 0.9, "location": "Residence Hall", "expected_demand": 260},
    ],
)
def test_search_matches_brute_force(bundle, targets):
    r = search(bundle, Inputs(**targets))
    ref = brute_force_minimum(r.plans)
    if ref is None:
        assert r.selected is None and r.status == "no_feasible_plan"
    else:
        assert r.selected.name == ref.name
        assert r.selected["pass_rating"] and r.selected["pass_wait"] and r.selected["pass_coverage"]
        assert r.selected["supported"]


def test_selected_plan_meets_every_target_unrounded(default_result):
    s, i = default_result.selected, default_result.inputs
    assert s["pred_rating"] >= i.min_rating
    assert s["pred_wait"] <= i.max_wait
    assert s["coverage"] >= i.min_coverage


def test_no_cheaper_feasible_plan_exists(default_result):
    p = default_result.plans
    assert p[p["feasible"]]["cost_cents"].min() == default_result.selected["cost_cents"]


def test_infeasible_targets_reported_not_relaxed(bundle):
    r = search(bundle, Inputs(min_rating=4.95))
    assert r.status == "no_feasible_plan"
    assert r.selected is None and r.higher_service is None
    assert len(r.nearest) > 0
    assert not r.nearest["feasible"].any()
    assert r.inputs.min_rating == 4.95


def test_comparison_table_for_infeasible_search_keeps_current(bundle):
    r = search(bundle, Inputs(min_rating=4.95))
    t = comparison_table(r)
    assert list(t["Plan"]) == ["Current plan"]
    assert t.iloc[0]["Status"].startswith("Misses")


def test_frontier_has_no_dominated_points(default_result):
    p = default_result.plans
    f = p[p["on_frontier"]]
    assert f["feasible"].all()
    for _, a in f.iterrows():
        dom = p[p["feasible"] & (p["cost_cents"] <= a["cost_cents"]) & (p["pred_rating"] >= a["pred_rating"])
                & ((p["cost_cents"] < a["cost_cents"]) | (p["pred_rating"] > a["pred_rating"]))]
        assert dom.empty


def test_every_non_frontier_feasible_plan_is_dominated(default_result):
    p = default_result.plans
    feas = p[p["feasible"]]
    for _, a in feas[~feas["on_frontier"]].iterrows():
        dom = feas[(feas["cost_cents"] <= a["cost_cents"]) & (feas["pred_rating"] >= a["pred_rating"])
                   & ((feas["cost_cents"] < a["cost_cents"]) | (feas["pred_rating"] > a["pred_rating"]))]
        assert not dom.empty


def test_frontier_keeps_duplicate_points_consistently():
    df = pd.DataFrame({"cost_cents": [100, 100, 200, 150], "pred_rating": [4.0, 4.0, 4.5, 3.9]})
    assert sorted(pareto_frontier(df).tolist()) == [0, 1, 2]


def test_frontier_empty_input():
    assert len(pareto_frontier(pd.DataFrame({"cost_cents": [], "pred_rating": []}))) == 0


def test_higher_service_is_cheapest_strictly_better_frontier_point(default_result):
    p, s, h = default_result.plans, default_result.selected, default_result.higher_service
    assert h is not None
    assert h["on_frontier"] and h["pred_rating"] > s["pred_rating"]
    better = p[p["on_frontier"] & (p["pred_rating"] > s["pred_rating"])]
    assert h["cost_cents"] == better["cost_cents"].min()


def test_unsupported_plans_never_selected(bundle):
    for demand in (150, 220, 300):
        r = search(bundle, Inputs(expected_demand=demand))
        assert not r.plans[~r.plans["supported"]]["feasible"].any()
        if r.selected is not None:
            assert r.selected["supported"]


def test_extreme_demand_marked_unsupported(bundle):
    r = search(bundle, Inputs(expected_demand=600))
    assert not r.plans["supported"].any()
    assert r.status == "no_feasible_plan"


def test_current_plan_off_grid_is_evaluated(bundle):
    r = search(bundle, Inputs(staff_count=4, meals_prepared=205))
    assert r.current["meals_prepared"] == 205
    assert r.current["direct_cost"] == direct_cost(4, 4, 22, 205, 4.5)


def test_cost_change_signed_vs_current(default_result):
    t = comparison_table(default_result)
    assert t.iloc[0]["Change vs current"] == 0
    assert (t["Change vs current"] == t["Direct cost"] - t.iloc[0]["Direct cost"]).all()


def test_tie_break_order_is_deterministic(bundle):
    a = search(bundle, Inputs())
    b = search(bundle, Inputs())
    assert a.selected.name == b.selected.name
    pd.testing.assert_frame_equal(a.plans, b.plans)


def test_inputs_key_changes_with_any_input():
    base = Inputs().key()
    for field, value in [("expected_demand", 221), ("staff_count", 5), ("meals_prepared", 210), ("min_rating", 4.3),
                         ("max_wait", 14.0), ("min_coverage", 0.9), ("hourly_cost", 23.0), ("meal_cost", 4.75),
                         ("location", "Residence Hall"), ("day_of_week", "Fri"), ("service_hours", 5)]:
        assert Inputs(**{field: value}).key() != base, field


def test_evaluate_plans_flags_failures(bundle):
    p = evaluate_plans(bundle, Inputs(), pd.DataFrame({"staff_count": [4], "meals_prepared": [200]})).iloc[0]
    assert p["failed_targets"] == ", ".join(
        n for n, ok in (("rating", p["pass_rating"]), ("wait", p["pass_wait"]), ("coverage", p["pass_coverage"])) if not ok
    )


def test_prediction_cache_matches_models():
    import numpy as np

    from src.scenario_engine import PLAN_KEY, grid, load_bundle, predict_cached
    from src.train_models import predict_targets

    bundle = load_bundle()
    df = grid().assign(location="Health Sciences", day_of_week="Fri", expected_demand=170, service_hours=4)[PLAN_KEY]
    direct = predict_targets(bundle["models"], df)
    first = predict_cached(bundle["models"], df)
    again = predict_cached(bundle["models"], df.iloc[::-1].reset_index(drop=True))
    for t in ("wait", "served", "rating"):
        assert np.allclose(first[t], direct[t], rtol=0, atol=1e-12)
        assert np.allclose(again[t], direct[t][::-1], rtol=0, atol=1e-12)
