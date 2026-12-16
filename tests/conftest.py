import json

import pandas as pd
import pytest

from src.config import DATA_PATH, OUTPUTS_DIR
from src.scenario_engine import Inputs, load_bundle, search


@pytest.fixture(scope="session")
def data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def bundle() -> dict:
    return load_bundle()


@pytest.fixture(scope="session")
def evaluation() -> dict:
    return json.loads((OUTPUTS_DIR / "evaluation.json").read_text())


@pytest.fixture(scope="session")
def default_result(bundle):
    return search(bundle, Inputs())
