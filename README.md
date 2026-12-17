# Beyond the Stars: dining decision simulator

**Which staffing and meal-preparation plan meets the service targets at the lowest direct cost?**

A local Python prototype for institutional dining. It simulates service periods, predicts customer wait,
meals served and rating from what a manager knows before service, then checks all 182 staffing and meal
combinations for the cheapest plan that meets every service target. It also shows where prediction adds
value beyond spreadsheet arithmetic, and where a simple capacity rule is close enough.

> **Simulated data — proof of concept.** All sites, service periods and costs are synthetic and hypothetical.
> Results show the method, not real-world accuracy, savings or causal effects.

**Live app:** [beyond-the-stars-wrq8.onrender.com](https://beyond-the-stars-wrq8.onrender.com) (Render free tier: the first
load after idle can take up to a minute).

**In-browser demo:** [nathan-gomes.com/Project-Beyond-the-Stars.dc.html](https://www.nathan-gomes.com/Project-Beyond-the-Stars.dc.html#simulator)
runs the simulator in the browser. `scripts/export_web.py` exports the trained models' predictions for every plan on
the web grid, and the page reruns cost, targets, search and frontier with the same rules as the Python engine (a
parity check confirms both pick the same plans in 11 scenarios).

![Simulator after Reset](screenshots/06_simulator_default.png)

## Results

Held-out test set: 640 service periods (2024-10-03 to 2025-03-11) never used for fitting or model choice.
Lower is better.

| Model | Rating MAE (points / 5) | Wait MAE (minutes) | Meals served MAE (meals) |
|---|---:|---:|---:|
| Historical mean | 0.485 | 24.85 | 31.71 |
| Ridge regression | 0.376 | 17.13 | 10.90 |
| **Random Forest** | **0.306** | **14.63** | **9.48** |
| Capacity rule, min(meals, forecast) | – | – | 11.31 |

- Random Forest had the lowest validation error for all three targets and was chosen before the test set was
  scored. It also has the lowest test error for all three.
- **Where a spreadsheet is enough:** for meals served, the capacity rule is within 1.84 meals of Random Forest.
- **Where prediction matters:** wait and rating depend on queueing and stockout effects that arithmetic can't
  capture. Wait is still hard to predict near overload, so a 14.6-minute MAE means a plan predicted at 14 minutes
  is not reliably under 15.

**Default scenario** (Main Campus, Wednesday lunch: 220 forecast customers, 4 employees, 200 meals, 4 hours,
CAD 22/hour, CAD 4.50/meal). Targets: rating ≥ 4.2, wait ≤ 15 min, forecast coverage ≥ 95%.

| Plan | Staff | Meals | Rating | Wait | Coverage | Direct cost | vs current |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current (misses all three) | 4 | 200 | 3.60 | 30.1 | 88.5% | CAD 1,252 | – |
| Staff only | 5 | 200 | 3.98 | 14.1 | 90.3% | CAD 1,340 | +88 |
| Meals only | 4 | 220 | 3.95 | 26.1 | 95.1% | CAD 1,342 | +90 |
| **Lowest-cost feasible** | 6 | 220 | 4.42 | 9.7 | 96.2% | CAD 1,518 | +266 |
| Higher service | 6 | 230 | 4.43 | 9.3 | 96.8% | CAD 1,563 | +311 |

Every figure comes from `outputs/evaluation.json` and `outputs/demo_scenarios.csv`, and the tests check the app
displays the same values. Direct-cost differences are not profit or realised savings.

![Plan comparison](screenshots/07_scenario_results.png)

## Quick start (macOS Terminal)

Tested with Python 3.12.16 on macOS 15 (Apple silicon). Python 3.11 or newer is required.

```bash
cd beyond-the-stars
python3.12 -m venv .venv            # brew install python@3.12 if needed
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                # opens http://localhost:8501
```

The trained models are committed in `models/`, so the app starts without training. Nothing is fetched from the
network at runtime: no API keys, no paid services.

| Task | Command |
|---|---|
| Regenerate data, models, evaluation, scenarios and handoff | `python -m src.pipeline` (about 10 s) |
| Regenerate everything including screenshots, tests and manifest | `./scripts/regenerate.sh` |
| Run the tests | `python -m pytest -q` |
| Recapture the three screenshots only | `python scripts/capture_screenshots.py` (needs Google Chrome) |
| Export data for the web version | `python scripts/export_web.py OUT.json` |
| Offline rehearsal | Turn Wi-Fi off, then `streamlit run app.py` |

Views: `?view=simulator` (default), `?view=results`, `?view=evaluation` and `?view=data`. The layout matches the interactive simulator on the portfolio case study: a five-step walk-through, sliders, and charts drawn as inline SVG (no charting library).

## How it works

```
src/generate_data.py    simulator: 3,200 service periods, 4 sites, 800 dates, fixed seed
src/train_models.py     features, chronological split, model tuning/selection, evaluation, shared clipping
src/scenario_engine.py  direct cost, plan evaluation, support check, constrained search, frontier
src/pipeline.py         one command to regenerate every output; writes the run manifest
app.py                  Streamlit UI (no modelling logic)
```

**Data.** See [data/DATA_DICTIONARY.md](data/DATA_DICTIONARY.md) for every generating equation. Noise, forecast
error (about 9%), site differences, peak-hour concentration and variable service rates are all included.

**Leakage controls.** Models see only planning-time inputs: site, day of week, forecast demand, staff, meals,
service length and two ratios of those. Actual demand, peak share, service rate and every outcome are labels or
evaluation-only fields. Encoding and scaling sit inside scikit-learn pipelines fitted on training rows only;
unknown categories are ignored.

**Evaluation.** Chronological 60/20/20 split by distinct date (480 / 160 / 160 dates), with all sites on a date in
the same split. Ridge alpha and Random Forest leaf size / feature share were tuned on validation. Selection rule,
fixed before testing: lowest validation MAE, but a simpler model is kept if it is within 2% of the best. Tuned
models were refit on train + validation and scored once on identical test rows. Evaluation and the app share one
clipping function: wait to [0, 120] minutes, rating to [1, 5], meals served to [0, meals prepared].

**Search.** Staff 2–8 × meals 100–350 in steps of 10 = 182 plans. A plan is eligible only inside empirical
training support (site demand range, customers per staff-hour and meals per forecast customer within the 1st–99th
training percentiles). Feasible = meets all three targets on unrounded predictions. Order: lowest cost in cents,
then highest predicted rating, least waste, fewest staff, fewest meals. Tests check the result against an
independent brute-force loop. If nothing qualifies, the app shows shortfalls and the nearest plans, labelled
infeasible; it never relaxes the targets.

**Planning display.** With forecast demand D > 0 and meals M, served S is the model prediction bounded to
[0, min(M, D)]. Coverage = S / D, leftovers = M − S, unmet = D − S. Zero demand is blocked with a message.

## Evidence files

| File | Contents |
|---|---|
| `outputs/evaluation.json` | Seed, split sizes and dates, validation and test MAE/RMSE per model and target, by-demand-band errors, tuned parameters, selection and rationale |
| `outputs/demo_scenarios.csv` | Baseline, staff-only, meals-only, selected and higher-service scenarios with flags and cost changes |
| `outputs/all_plans.csv` | All 182 plans: predictions, support exclusions, target failures, feasibility, frontier membership |
| `outputs/run_manifest.json` | Build, seed, Python and package versions, defaults, SHA-256 of data, models, evaluation and screenshots |
| `outputs/test_results.txt` | Output of the last full test run |
| `screenshots/*.png` | Full-page captures of the app from the same build, 1600 px wide (1280 CSS px at 1.25×) |

## Limitations

- Simulated data: any pattern the models find was put there by the generator. Accuracy here says nothing about
  real operations.
- Predictions are associations from observational (simulated) data, not causal effects of changing staff or
  meals. Establishing business impact would require a controlled trial on real data.
- Real point-of-sale data censors demand during stockouts; this simulator assumes all unmet demand is observed.
- Random Forest is not monotonic: neighbouring plans can move in unexpected directions by small amounts.
- Direct cost excludes overhead, benefits, taxes and revenue.
