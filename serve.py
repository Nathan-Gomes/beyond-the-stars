"""Production launcher: warm up, then start Streamlit in the same process.

On a small cloud instance the first page view would otherwise spend most of a minute importing pandas,
scikit-learn and Plotly and loading the models. Doing it here, before the server starts listening, means the
health check only passes once the app is ready and no visitor pays that cost.

Run: python serve.py --server.port 8501   (extra arguments go to `streamlit run app.py`)
"""

from __future__ import annotations

import sys
import time

started = time.time()
import plotly.graph_objects  # noqa: E402,F401  (imported for its side effect: warm module cache)

from src.scenario_engine import Inputs, load_bundle, search  # noqa: E402

search(load_bundle(), Inputs())  # loads the models and exercises the prediction and search code paths
print(f"warm-up finished in {time.time() - started:.1f} s", flush=True)

from streamlit.web import cli  # noqa: E402

sys.argv = ["streamlit", "run", "app.py", *sys.argv[1:]]
sys.exit(cli.main())
