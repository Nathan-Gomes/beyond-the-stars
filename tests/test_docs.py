"""README figures must match the saved evaluation and scenarios, so quoted numbers cannot go stale."""

import pandas as pd
import pytest

from src.config import MODEL_ORDER, OUTPUTS_DIR, ROOT

README = (ROOT / "README.md").read_text()


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_readme_metrics_match_evaluation(evaluation, model):
    t = evaluation["targets"]
    for target, d in (("rating", 3), ("wait", 2), ("served", 2)):
        assert f"{t[target]['test'][model]['mae']:.{d}f}" in README, (model, target)


def test_readme_capacity_rule_and_gap(evaluation):
    cap = evaluation["targets"]["served"]["baselines"]["capacity_rule"]["test"]["mae"]
    rf = evaluation["targets"]["served"]["test"]["random_forest"]["mae"]
    assert f"| {cap:.2f} |" in README
    assert f"within {cap - rf:.2f} meals" in README


def test_readme_split_matches_evaluation(evaluation):
    sp = evaluation["split"]
    assert f"{sp['test']['rows']} service periods ({sp['test']['first_date']} to {sp['test']['last_date']})" in README
    assert f"({sp['train']['dates']} / {sp['validation']['dates']} / {sp['test']['dates']} dates)" in README


@pytest.mark.parametrize("role", ["baseline", "staff_only", "meals_only", "selected", "higher_service"])
def test_readme_scenario_rows_match(role):
    r = pd.read_csv(OUTPUTS_DIR / "demo_scenarios.csv").set_index("role").loc[role]
    row = (
        f"| {int(r.staff_count)} | {int(r.meals_prepared)} | {r.pred_rating:.2f} | {r.pred_wait:.1f} | "
        f"{r.coverage:.1%} | CAD {r.direct_cost:,.0f} |"
    )
    assert row in README, row
