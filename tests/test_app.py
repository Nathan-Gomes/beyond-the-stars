"""Streamlit UI: defaults, reset, walk-through, search, stale results, edge cases and missing artefacts."""

import json
import os
import subprocess
import sys

from streamlit.testing.v1 import AppTest

from src.config import OUTPUTS_DIR, ROOT

APP = str(ROOT / "app.py")


def run(view=None):
    at = AppTest.from_file(APP, default_timeout=60)
    if view:
        at.query_params["view"] = view
    return at.run()


def text(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_default_view_shows_fixed_scenario():
    at = run()
    assert not at.exception
    t = text(at)
    assert "CAD 1,252" in t
    assert "Simulated data — proof of concept" in t
    assert at.slider(key="expected_demand").value == 220
    assert at.slider(key="staff_count").value == 4
    assert at.slider(key="meals_prepared").value == 200


def test_displayed_values_match_saved_scenarios():
    import pandas as pd

    b = pd.read_csv(OUTPUTS_DIR / "demo_scenarios.csv").set_index("role").loc["baseline"]
    t = text(run())
    assert f"{b['pred_rating']:.2f}<small> / 5</small>" in t
    assert f"{b['pred_wait']:.1f}<small> min</small>" in t
    assert f"{b['coverage']:.1%}" in t


def test_staff_change_recalculates_cost():
    at = run()
    at.slider(key="staff_count").set_value(5).run()
    assert "CAD 1,340" in text(at)


def test_meals_change_recalculates_cost():
    at = run()
    at.slider(key="meals_prepared").set_value(220).run()
    assert "CAD 1,342" in text(at)


def test_reset_restores_defaults():
    at = run()
    at.slider(key="staff_count").set_value(7).run()
    at.slider(key="meals_prepared").set_value(300).run()
    at.button(key="btn_reset").click().run()
    assert at.slider(key="staff_count").value == 4
    assert at.slider(key="meals_prepared").value == 200
    assert "CAD 1,252" in text(at)


def test_compare_plans_shows_results():
    at = run()
    at.button(key="btn_compare").click().run()
    assert not at.exception
    assert at.query_params["view"] == ["results"] or at.query_params["view"] == "results"
    t = text(at)
    assert "Recommended" in t
    assert "Today&#x27;s plan" in t  # apostrophe is HTML-escaped in the table


def test_changed_inputs_clear_stale_results():
    at = run()
    at.button(key="btn_compare").click().run()
    assert "result" in at.session_state
    at.session_state["staff_count"] = 5
    at.run()
    assert "The plan changed since the last search" in text(at)


def test_unsupported_plan_is_flagged():
    at = run()
    at.slider(key="expected_demand").set_value(400).run()
    assert "Outside training support" in text(at)


def test_infeasible_targets_show_shortfalls():
    at = run()
    at.session_state["min_rating"] = 4.8
    at.run()
    at.button(key="btn_compare").click().run()
    result = text(at)
    assert "No plan qualifies" in result
    assert "Nearest, not feasible" in result


def test_results_explain_when_no_grid_plan_is_supported():
    at = run()
    at.slider(key="expected_demand").set_value(400).run()
    at.button(key="btn_compare").click().run()

    assert not at.exception
    result = text(at)
    assert "No grid plans fall within training support" in result
    assert "Nearest, not feasible" not in result


def test_evaluation_view_matches_report():
    ev = json.loads((OUTPUTS_DIR / "evaluation.json").read_text())
    at = run("evaluation")
    assert not at.exception
    t = text(at)
    assert "Lower is better" in t
    assert "Shorter bars are better" in t
    for model, label in (("historical_mean", "Historical mean"), ("ridge", "Ridge regression"), ("random_forest", "Random Forest")):
        assert label in t
        assert f"{ev['targets']['rating']['test'][model]['mae']:.3f}" in t
        assert f"{ev['targets']['wait']['test'][model]['mae']:.2f}" in t
        assert f"{ev['targets']['served']['test'][model]['mae']:.2f}" in t
    assert f"{ev['split']['test']['rows']:,}" in t


def test_results_view_without_search_prompts():
    at = run("results")
    assert not at.exception
    assert "Search all 182 staffing and meal plans" in text(at)


def test_walkthrough_steps():
    at = run()
    assert "Today's lunch plan." in text(at)
    at.button(key="step_2").click().run()
    assert at.slider(key="staff_count").value == 5
    assert "Change one thing: staffing." in text(at)
    at.button(key="step_3").click().run()
    assert at.slider(key="staff_count").value == 4 and at.slider(key="meals_prepared").value == 220
    at.button(key="step_4").click().run()
    assert at.session_state["view"] == "results"
    assert "Let the search decide." in text(at)
    at.button(key="step_5").click().run()
    assert at.session_state["view"] == "evaluation"
    assert "Can we trust the predictions?" in text(at)
    assert not at.exception


def test_sensitivity_charts_and_data_view():
    t = text(run())
    assert "More staff, shorter lines" in t and "More food, happier customers" in t
    assert "at least 5 employees" in t
    at = run("data")
    assert not at.exception
    assert "What the models learned from" in text(at)


def test_other_site_and_day():
    at = run()
    at.selectbox(key="location").set_value("Residence Hall").run()
    at.selectbox(key="day_of_week").set_value("Fri").run()
    assert not at.exception
    assert "Residence Hall · Friday lunch" in text(at)


def test_unknown_view_falls_back_to_simulator():
    at = run("nonsense")
    assert not at.exception
    assert "CAD 1,252" in text(at)


def test_missing_artifacts_handled(tmp_path):
    code = (
        f"from streamlit.testing.v1 import AppTest; at = AppTest.from_file({APP!r}, default_timeout=60).run(); "
        "print('ERR' if at.exception else 'OK', any('Run: python -m src.pipeline' in e.value for e in at.error))"
    )
    env = {**os.environ, "BTS_BUNDLE_PATH": str(tmp_path / "missing.joblib")}
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip().endswith("OK True"), out.stdout + out.stderr
