"""Saved evidence files agree with the engine, the evaluation report and each other."""

import json
import struct

import pandas as pd
import pytest

from src.config import DEFAULTS, OUTPUTS_DIR, ROOT, SCREENSHOTS_DIR
from src.pipeline import SCREENSHOTS, demo_scenarios, sha256


@pytest.fixture(scope="module")
def scenarios():
    return pd.read_csv(OUTPUTS_DIR / "demo_scenarios.csv")


def test_demo_scenarios_roles(scenarios):
    assert list(scenarios["role"]) == ["baseline", "staff_only", "meals_only", "selected", "higher_service"]


def test_demo_scenarios_match_engine(bundle, scenarios):
    fresh, _ = demo_scenarios(bundle)
    num = ["staff_count", "meals_prepared", "pred_rating", "pred_wait", "coverage", "leftovers", "direct_cost"]
    pd.testing.assert_frame_equal(fresh[num].reset_index(drop=True), scenarios[num], check_dtype=False, rtol=1e-9)


def test_walkthrough_cost_steps(scenarios):
    s = scenarios.set_index("role")
    assert s.loc["baseline", "direct_cost"] == 1252
    assert s.loc["staff_only", "direct_cost"] == 1340 and s.loc["staff_only", "cost_change_vs_baseline"] == 88
    assert s.loc["meals_only", "direct_cost"] == 1342 and s.loc["meals_only", "cost_change_vs_baseline"] == 90


def test_all_plans_documents_full_grid():
    p = pd.read_csv(OUTPUTS_DIR / "all_plans.csv")
    assert len(p) == 182
    for col in ("supported", "unsupported_reason", "failed_targets", "feasible", "on_frontier", "role"):
        assert col in p.columns
    assert (p["role"] == "selected").sum() == 1


def test_comparison_table_matches_scenarios(scenarios):
    t = pd.read_csv(OUTPUTS_DIR / "comparison_table.csv")
    s = scenarios.set_index("role")
    assert t.iloc[1]["Direct cost"] == s.loc["selected", "direct_cost"]
    assert t.iloc[2]["Direct cost"] == s.loc["higher_service", "direct_cost"]


def test_defaults_persisted_with_model(bundle):
    assert bundle["defaults"] == DEFAULTS


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


@pytest.mark.parametrize("name", SCREENSHOTS)
def test_screenshots_are_1600_wide_png(name):
    w, h = _png_size(SCREENSHOTS_DIR / name)
    assert w == 1600 and h >= 900


def test_manifest_hashes_match_files():
    path = OUTPUTS_DIR / "run_manifest.json"
    if not path.exists():
        pytest.skip("manifest is written after the test run")
    m = json.loads(path.read_text())
    assert m["data"]["sha256"] == sha256(ROOT / m["data"]["path"])
    for rel, digest in m["model_files"].items():
        assert sha256(ROOT / rel) == digest, rel
    assert m["evaluation_sha256"] == sha256(OUTPUTS_DIR / "evaluation.json")
