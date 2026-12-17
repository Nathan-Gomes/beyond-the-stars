"""Evidence the app shows next to the simulator: the saved evaluation report, the simulated lunches and held-out
wait predictions. Loaded once per process (serve.py warms them before the server accepts visitors)."""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pandas as pd

from src.config import DATA_PATH, OUTPUTS_DIR
from src.train_models import add_features, chronological_split


@cache
def evaluation() -> dict | None:
    path = OUTPUTS_DIR / "evaluation.json"
    return json.loads(path.read_text()) if path.exists() else None


@cache
def observed() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    return add_features(pd.read_csv(DATA_PATH))


def test_wait_predictions(bundle: dict) -> pd.DataFrame | None:
    """Actual vs predicted wait on the held-out test lunches (the deployed wait model)."""
    return _test_wait(id(bundle["models"]["wait"]), bundle["models"]["wait"], tuple(bundle["features"]))


@cache
def _test_wait(_model_id: int, model, features: tuple) -> pd.DataFrame | None:
    feats = observed()
    if feats is None:
        return None
    test = chronological_split(feats)["test"]
    pred = np.clip(model.predict(test[list(features)]), 0, 120)
    return pd.DataFrame({"actual": test["observed_wait_minutes"].to_numpy(), "pred": pred})
