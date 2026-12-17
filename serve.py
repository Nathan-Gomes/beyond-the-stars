"""Production launcher: warm up, then start Streamlit in the same process.

On a small cloud instance the first page view would otherwise spend most of a minute importing pandas and
scikit-learn, loading the models and scoring plans. Doing it here, before the server starts listening, means the
health check only passes once the app is ready and no visitor pays that cost. The warm-up also scores every grid plan
for the default site and day across the forecast and service-length sliders, so moving those sliders is a lookup.

Run: python serve.py --server.port 8501   (extra arguments go to `streamlit run app.py`)
"""

from __future__ import annotations

import sys
import time

started = time.time()
from src import evidence  # noqa: E402
from src.config import DEFAULTS  # noqa: E402
from src.scenario_engine import Inputs, load_bundle, search, warm  # noqa: E402

bundle = load_bundle()
n = warm(bundle, DEFAULTS["location"], DEFAULTS["day_of_week"], range(60, 401, 10), [3, 4, 5])
search(bundle, Inputs())  # exercises the prediction and search code paths
evidence.evaluation()
evidence.test_wait_predictions(bundle)
print(f"warm-up finished in {time.time() - started:.1f} s ({n:,} plans scored)", flush=True)

from streamlit.web import cli  # noqa: E402

sys.argv = ["streamlit", "run", "app.py", *sys.argv[1:]]
sys.exit(cli.main())
