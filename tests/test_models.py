"""Model selection, evaluation report and the shared clipping rule."""

import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_ORDER, SEED, TARGET_COLUMNS, TARGETS, TIE_TOLERANCE
from src.train_models import (
    add_features,
    capacity_rule,
    chronological_split,
    clip_prediction,
    predict_target,
    select_family,
)


def test_evaluation_has_required_fields(evaluation):
    assert evaluation["seed"] == SEED
    for name in ("train", "validation", "test"):
        assert {"rows", "dates", "first_date", "last_date"} <= set(evaluation["split"][name])
    for t in TARGETS:
        e = evaluation["targets"][t]
        assert e["unit"]
        assert set(e["validation"]) == set(e["test"]) == set(MODEL_ORDER)
        assert e["selected"] in MODEL_ORDER
        assert e["selection_reason"]
        for split in ("validation", "test"):
            for m in MODEL_ORDER:
                assert {"mae", "rmse", "n"} <= set(e[split][m])


def test_all_models_scored_on_identical_test_rows(evaluation):
    n = evaluation["split"]["test"]["rows"]
    for t in TARGETS:
        assert {evaluation["targets"][t]["test"][m]["n"] for m in MODEL_ORDER} == {n}


def test_selection_follows_validation_not_test(evaluation):
    for t in TARGETS:
        e = evaluation["targets"][t]
        expected, _ = select_family({m: e["validation"][m]["mae"] for m in MODEL_ORDER})
        assert e["selected"] == expected


@pytest.mark.parametrize("target", TARGETS)
def test_saved_test_mae_matches_deployed_model(bundle, data, evaluation, target):
    test = chronological_split(add_features(data))["test"]
    pred = predict_target(bundle["models"][target], target, test)
    mae = float(np.mean(np.abs(test[TARGET_COLUMNS[target]].to_numpy() - pred)))
    selected = evaluation["targets"][target]["selected"]
    assert mae == pytest.approx(evaluation["targets"][target]["test"][selected]["mae"], abs=1e-9)


def test_capacity_rule_baseline_matches_report(data, evaluation):
    test = chronological_split(add_features(data))["test"]
    mae = float(np.mean(np.abs(test["meals_served"] - capacity_rule(test))))
    assert mae == pytest.approx(evaluation["targets"]["served"]["baselines"]["capacity_rule"]["test"]["mae"])


def test_tie_rule_prefers_simpler_model():
    best = 1.0
    picked, reason = select_family({"historical_mean": 5.0, "ridge": best * (1 + TIE_TOLERANCE / 2), "random_forest": best})
    assert picked == "ridge" and "simpler" in reason


def test_tie_rule_keeps_clear_winner():
    picked, _ = select_family({"historical_mean": 5.0, "ridge": 1.5, "random_forest": 1.0})
    assert picked == "random_forest"


def test_clipping_bounds():
    X = pd.DataFrame({"meals_prepared": [100, 100, 100]})
    assert clip_prediction("rating", np.array([0.2, 3.0, 7.0]), X).tolist() == [1.0, 3.0, 5.0]
    assert clip_prediction("wait", np.array([-3.0, 10.0, 500.0]), X).tolist() == [0.0, 10.0, 120.0]
    assert clip_prediction("served", np.array([-1.0, 50.0, 140.0]), X).tolist() == [0.0, 50.0, 100.0]


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        clip_prediction("revenue", np.array([1.0]), pd.DataFrame({"meals_prepared": [1]}))


def test_retraining_reproduces_metrics(data, evaluation):
    """Same seed and versions reproduce metrics to 1e-9 on the reference platform recorded in the manifest.

    Other platforms (e.g. Linux CI) can break Random Forest split ties differently; there the check is 0.1%.
    """
    import json
    import platform

    from src.config import OUTPUTS_DIR
    from src.train_models import train

    manifest = json.loads((OUTPUTS_DIR / "run_manifest.json").read_text())
    same_platform = manifest["platform"].startswith(f"{platform.system()} ") and platform.machine() in manifest["platform"]
    rel = 1e-9 if same_platform else 1e-3
    _, again = train(data, verbose=False)
    for t in TARGETS:
        for m in MODEL_ORDER:
            assert again["targets"][t]["test"][m]["mae"] == pytest.approx(evaluation["targets"][t]["test"][m]["mae"], rel=rel)
