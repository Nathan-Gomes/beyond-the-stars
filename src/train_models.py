"""Train, select and evaluate one regressor per target: wait, meals served and rating.

Protocol (fixed before the test set was scored):
1. Split chronologically by distinct date, 60/20/20; every site on a date stays in the same split.
2. Fit each candidate on train, tune Ridge alpha and Random Forest leaf size / feature share on validation MAE.
3. Select per target on validation MAE. A simpler family is kept when its MAE is within TIE_TOLERANCE of the best.
4. Refit every tuned candidate on train + validation and score all of them once on identical test rows.
5. Deploy the refit selected model. Evaluation and the app use the same predict_targets() clipping.

Run: python -m src.train_models
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BUILD_VERSION,
    BUNDLE_PATH,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DEFAULTS,
    FEATURES,
    MODEL_LABELS,
    MODEL_ORDER,
    MODELS_DIR,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    SEED,
    TARGET_COLUMNS,
    TARGET_UNITS,
    TARGETS,
    TIE_TOLERANCE,
)

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
RF_GRID = [{"min_samples_leaf": leaf, "max_features": share} for leaf in (3, 5, 10, 20) for share in (0.5, 1.0)]
RF_TREES = 300
WAIT_CAP = 120.0
DEMAND_BANDS = [0, 150, 200, 250, 1000]
SUPPORT_QUANTILES = (0.01, 0.99)


# ---------------------------------------------------------------- features


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Planning-time ratios. Expected demand must be positive; the scenario engine blocks zero demand earlier."""
    out = df.copy()
    demand = out["expected_demand"].astype(float)
    out["customers_per_staff_hour"] = demand / (out["staff_count"] * out["service_hours"])
    out["meals_per_expected_customer"] = out["meals_prepared"] / demand
    return out


def chronological_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dates = np.sort(df["date"].unique())
    n_train = int(round(len(dates) * 0.6))
    n_val = int(round(len(dates) * 0.2))
    groups = {
        "train": dates[:n_train],
        "validation": dates[n_train : n_train + n_val],
        "test": dates[n_train + n_val :],
    }
    return {name: df[df["date"].isin(d)].reset_index(drop=True) for name, d in groups.items()}


# ---------------------------------------------------------------- models


def _preprocessor(scale: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", numeric, NUMERIC_FEATURES),
        ]
    )


def make_model(family: str, params: dict | None = None) -> Pipeline:
    params = params or {}
    if family == "historical_mean":
        return Pipeline([("pre", _preprocessor(False)), ("model", DummyRegressor(strategy="mean"))])
    if family == "ridge":
        return Pipeline([("pre", _preprocessor(True)), ("model", Ridge(alpha=params.get("alpha", 1.0)))])
    if family == "random_forest":
        rf = RandomForestRegressor(n_estimators=RF_TREES, random_state=SEED, n_jobs=-1, **params)
        return Pipeline([("pre", _preprocessor(False)), ("model", rf)])
    raise ValueError(f"unknown model family {family}")


def clip_prediction(target: str, pred: np.ndarray, X: pd.DataFrame) -> np.ndarray:
    """The only clipping rule, shared by evaluation and the app."""
    pred = np.asarray(pred, dtype=float)
    if target == "wait":
        return np.clip(pred, 0.0, WAIT_CAP)
    if target == "rating":
        return np.clip(pred, 1.0, 5.0)
    if target == "served":
        return np.clip(pred, 0.0, X["meals_prepared"].to_numpy(dtype=float))
    raise ValueError(target)


def predict_target(model: Pipeline, target: str, X: pd.DataFrame) -> np.ndarray:
    return clip_prediction(target, model.predict(X[FEATURES]), X)


def predict_targets(models: dict[str, Pipeline], X: pd.DataFrame) -> dict[str, np.ndarray]:
    X = add_features(X)
    return {t: predict_target(models[t], t, X) for t in TARGETS}


def capacity_rule(X: pd.DataFrame) -> np.ndarray:
    """Spreadsheet baseline for meals served: you cannot serve more than you cooked or more than were forecast."""
    return np.minimum(X["meals_prepared"], X["expected_demand"]).to_numpy(dtype=float)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "n": int(len(y)),
    }


def select_family(val_mae: dict[str, float]) -> tuple[str, str]:
    """Pick the simplest family within TIE_TOLERANCE of the best validation MAE."""
    best = min(val_mae.values())
    for family in MODEL_ORDER:
        if val_mae[family] <= best * (1.0 + TIE_TOLERANCE):
            best_family = min(val_mae, key=val_mae.get)
            if family == best_family:
                reason = f"lowest validation MAE ({val_mae[family]:.4f})"
            else:
                reason = (
                    f"within {TIE_TOLERANCE:.0%} of the best validation MAE "
                    f"({val_mae[family]:.4f} vs {best:.4f} for {MODEL_LABELS[best_family]}); simpler model kept"
                )
            return family, reason
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- support


def support_envelope(df: pd.DataFrame) -> dict:
    """Empirical training support used to refuse extrapolating plans."""
    feats = add_features(df)
    lo, hi = SUPPORT_QUANTILES
    sites = {}
    for site, g in feats.groupby("location"):
        sites[site] = {
            "expected_demand": [float(g["expected_demand"].quantile(lo)), float(g["expected_demand"].quantile(hi))]
        }
    return {
        "quantiles": list(SUPPORT_QUANTILES),
        "sites": sites,
        "service_hours": sorted(int(h) for h in feats["service_hours"].unique()),
        "staff_count": [int(feats["staff_count"].min()), int(feats["staff_count"].max())],
        "meals_prepared": [int(feats["meals_prepared"].min()), int(feats["meals_prepared"].max())],
        "customers_per_staff_hour": [
            float(feats["customers_per_staff_hour"].quantile(lo)),
            float(feats["customers_per_staff_hour"].quantile(hi)),
        ],
        "meals_per_expected_customer": [
            float(feats["meals_per_expected_customer"].quantile(lo)),
            float(feats["meals_per_expected_customer"].quantile(hi)),
        ],
    }


# ---------------------------------------------------------------- pipeline


def train(df: pd.DataFrame | None = None, verbose: bool = True) -> tuple[dict, dict]:
    started = time.time()
    if df is None:
        df = pd.read_csv(DATA_PATH)
    df = add_features(df)
    splits = chronological_split(df)
    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]
    trainval = pd.concat([train_df, val_df], ignore_index=True)

    evaluation: dict = {
        "seed": SEED,
        "build_version": BUILD_VERSION,
        "rows_total": int(len(df)),
        "split": {
            name: {
                "rows": int(len(part)),
                "dates": int(part["date"].nunique()),
                "first_date": str(part["date"].min()),
                "last_date": str(part["date"].max()),
            }
            for name, part in splits.items()
        },
        "split_rule": "chronological 60/20/20 by distinct date; all sites on a date stay together",
        "features": FEATURES,
        "tie_rule": (
            f"Select on validation MAE. A simpler family (order: {', '.join(MODEL_ORDER)}) is kept when its "
            f"validation MAE is within {TIE_TOLERANCE:.0%} of the best. Fixed before test scoring."
        ),
        "clipping": {
            "wait": f"[0, {WAIT_CAP:g}] minutes",
            "rating": "[1, 5]",
            "served": "[0, meals_prepared]",
        },
        "targets": {},
    }
    deployed: dict[str, Pipeline] = {}

    for target in TARGETS:
        col = TARGET_COLUMNS[target]
        y_tr, y_val, y_te = train_df[col].to_numpy(), val_df[col].to_numpy(), test_df[col].to_numpy()

        tuned: dict[str, dict] = {}
        val_scores: dict[str, dict] = {}

        m = make_model("historical_mean").fit(train_df[FEATURES], y_tr)
        tuned["historical_mean"] = {}
        val_scores["historical_mean"] = _metrics(y_val, predict_target(m, target, val_df))

        best = None
        for alpha in RIDGE_ALPHAS:
            m = make_model("ridge", {"alpha": alpha}).fit(train_df[FEATURES], y_tr)
            score = _metrics(y_val, predict_target(m, target, val_df))
            if best is None or score["mae"] < best[1]["mae"]:
                best = ({"alpha": alpha}, score)
        tuned["ridge"], val_scores["ridge"] = best

        best = None
        for params in RF_GRID:
            m = make_model("random_forest", params).fit(train_df[FEATURES], y_tr)
            score = _metrics(y_val, predict_target(m, target, val_df))
            if best is None or score["mae"] < best[1]["mae"]:
                best = (params, score)
        tuned["random_forest"], val_scores["random_forest"] = best

        selected, reason = select_family({f: s["mae"] for f, s in val_scores.items()})

        test_scores: dict[str, dict] = {}
        band = pd.cut(test_df["expected_demand"], DEMAND_BANDS, right=False)
        band_errors: dict[str, dict] = {}
        for family in MODEL_ORDER:
            m = make_model(family, tuned[family]).fit(trainval[FEATURES], trainval[col].to_numpy())
            pred = predict_target(m, target, test_df)
            test_scores[family] = _metrics(y_te, pred)
            abs_err = pd.Series(np.abs(y_te - pred))
            band_errors[family] = {
                str(b): {"mae": float(e.mean()), "n": int(len(e))}
                for b, e in abs_err.groupby(band.to_numpy(), observed=True)
            }
            if family == selected:
                deployed[target] = m

        baselines = {}
        if target == "served":
            baselines["capacity_rule"] = {
                "validation": _metrics(y_val, capacity_rule(val_df)),
                "test": _metrics(y_te, capacity_rule(test_df)),
                "definition": "min(meals_prepared, expected_demand)",
            }

        test_best = min(s["mae"] for s in test_scores.values())
        test_winners = [f for f in MODEL_ORDER if np.isclose(test_scores[f]["mae"], test_best, rtol=0, atol=1e-9)]
        evaluation["targets"][target] = {
            "column": col,
            "unit": TARGET_UNITS[target],
            "validation": val_scores,
            "test": test_scores,
            "test_mae_by_demand_band": band_errors,
            "tuned_params": tuned,
            "selected": selected,
            "selection_reason": reason,
            "test_lowest_mae": test_winners,
            "baselines": baselines,
        }
        if verbose:
            row = ", ".join(f"{MODEL_LABELS[f]} {test_scores[f]['mae']:.3f}" for f in MODEL_ORDER)
            print(f"{target:7s} selected {selected:15s} test MAE: {row}")

    bundle = {
        "build_version": BUILD_VERSION,
        "seed": SEED,
        "models": deployed,
        "selected": {t: evaluation["targets"][t]["selected"] for t in TARGETS},
        "features": FEATURES,
        "support": support_envelope(trainval),
        "defaults": DEFAULTS,
        "sklearn_version": sklearn.__version__,
        "trained_rows": int(len(trainval)),
    }
    evaluation["training_seconds"] = round(time.time() - started, 1)
    return bundle, evaluation


def save(bundle: dict, evaluation: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    meta = {k: v for k, v in bundle.items() if k != "models"}
    meta["model_files"] = [BUNDLE_PATH.name]
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (OUTPUTS_DIR / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")


def main() -> None:
    bundle, evaluation = train()
    save(bundle, evaluation)
    print(f"saved {BUNDLE_PATH} in {evaluation['training_seconds']} s")


if __name__ == "__main__":
    main()
