# Beyond the Stars — Dining Decision Simulator

**Which staffing and meal-preparation plan meets the service targets at the lowest direct cost?**

A local Python prototype for institutional dining operations: simulate service periods, predict wait time,
meals served and customer rating from planning-time inputs only, then search every staffing / meal plan for
the cheapest one that meets all service targets. It also shows where prediction adds value beyond
spreadsheet arithmetic, and where a simple capacity rule is good enough.

> **Simulated data — proof of concept.** All sites, service periods and costs are synthetic and hypothetical.
> Results show the method, not real-world accuracy or savings.

## Status

🚧 In progress. Planned components:

- `src/generate_data.py` — reproducible simulator (≥3,000 service periods, multiple sites, fixed seed)
- `src/train_models.py` — historical mean vs Ridge vs Random Forest per target, chronological 60/20/20 split
- `src/scenario_engine.py` — direct-cost model, constrained search over 182 plans, cost/rating Pareto frontier
- `app.py` — Streamlit simulator with model-evaluation view
- `tests/` — data, leakage, cost, search and UI checks

Stack: Python 3.12, pandas, NumPy, scikit-learn, Streamlit, Plotly. No API keys or network needed.
