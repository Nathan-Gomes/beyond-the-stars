"""Leakage controls: planning-time features only, chronological split, preprocessing inside pipelines."""

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import FEATURES, TARGETS
from src.train_models import add_features, chronological_split, make_model

OUTCOMES = [
    "actual_demand", "peak_arrival_fraction", "observed_wait_minutes", "meals_served", "observed_availability",
    "leftover_meals", "observed_rating", "service_id", "date",
]


def test_no_outcome_or_future_columns_in_features():
    assert not set(FEATURES) & set(OUTCOMES)


def test_engineered_features_use_planning_inputs_only(data):
    a = add_features(data)
    b = add_features(data.assign(actual_demand=0, observed_wait_minutes=0, meals_served=0, observed_rating=1))
    pd.testing.assert_frame_equal(a[FEATURES], b[FEATURES])


def test_split_is_chronological_and_disjoint(data):
    s = chronological_split(add_features(data))
    assert s["train"]["date"].max() < s["validation"]["date"].min()
    assert s["validation"]["date"].max() < s["test"]["date"].min()
    assert sum(len(p) for p in s.values()) == len(data)


def test_split_keeps_sites_on_a_date_together(data):
    s = chronological_split(add_features(data))
    for part in s.values():
        assert (part.groupby("date")["location"].nunique() == data["location"].nunique()).all()


def test_split_proportions(data, evaluation):
    n_dates = data["date"].nunique()
    sp = evaluation["split"]
    assert sp["train"]["dates"] == round(n_dates * 0.6)
    assert sp["validation"]["dates"] == round(n_dates * 0.2)
    assert sp["train"]["rows"] + sp["validation"]["rows"] + sp["test"]["rows"] == len(data)


def test_deployed_models_are_full_pipelines(bundle):
    for t in TARGETS:
        model = bundle["models"][t]
        assert isinstance(model, Pipeline)
        assert model.steps[0][0] == "pre"


def test_unseen_category_is_handled(bundle):
    from src.train_models import predict_targets

    X = pd.DataFrame([{"location": "New Site", "day_of_week": "Xyz", "expected_demand": 200, "staff_count": 4,
                       "meals_prepared": 200, "service_hours": 4}])
    preds = predict_targets(bundle["models"], X)
    assert all(pd.notna(v[0]) for v in preds.values())


def test_scaler_fitted_on_training_data_only(data):
    s = chronological_split(add_features(data))
    m = make_model("ridge").fit(s["train"][FEATURES], s["train"]["observed_rating"])
    scaler = m.named_steps["pre"].named_transformers_["num"]
    assert abs(scaler.mean_[0] - s["train"]["expected_demand"].mean()) < 1e-9
