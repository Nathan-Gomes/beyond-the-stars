"""Beyond the Stars: dining decision simulator (Streamlit).

Run: streamlit run app.py
Views: ?view=simulator (default), ?view=results, ?view=evaluation, ?view=data
Screenshot flags: ?capture=1 hides Streamlit's status indicator; ?slide=1 shows only the view, for half-slide images.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src import evidence
from src.config import DEFAULTS, MEALS_GRID, MODEL_LABELS, MODEL_ORDER, STAFF_GRID
from src.generate_data import DAYS, SITES
from src.scenario_engine import (
    Inputs,
    InvalidScenario,
    ModelArtifactsMissing,
    comparison_table,
    evaluate_plans,
    grid,
    load_bundle,
    search,
)
from src.svg import GRAY, INK, MEETS, MEETS_TINT, MISS, Frame, bars, esc, legend, shape, ticks

BADGE = "Simulated data — proof of concept"
VIEWS = {"simulator": "Simulator", "results": "Compare plans", "evaluation": "Model evaluation", "data": "Simulated data"}
PLAN_NAMES = {"Current plan": "Today's plan", "Lowest-cost feasible": "Recommended", "Higher service": "Higher-service option"}
DAY_NAMES = dict(zip(DAYS, ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], strict=True))
STEPS = ["Today's lunch", "Add one employee", "Add 20 meals", "Compare plans", "Can we trust it?"]
PLAIN = {"historical_mean": "Simple average", "ridge": "Linear model", "random_forest": "Machine learning"}

# key, label, min, max, step, display format
CONTROLS = [
    ("expected_demand", "Forecast customers", 60, 400, 10, lambda v: f"{v:.0f}"),
    ("staff_count", "Employees", STAFF_GRID[0], STAFF_GRID[-1], 1, lambda v: f"{v:.0f}"),
    ("meals_prepared", "Prepared meals", MEALS_GRID[0], MEALS_GRID[-1], 10, lambda v: f"{v:.0f}"),
    ("service_hours", "Service length", 3, 5, 1, lambda v: f"{v:.0f} h"),
    ("hourly_cost", "Hourly cost / employee", 15.0, 40.0, 0.5, lambda v: f"CAD {v:.2f}"),
    ("meal_cost", "Ingredients per meal", 2.0, 10.0, 0.25, lambda v: f"CAD {v:.2f}"),
    ("min_rating", "Target: minimum rating", 3.5, 4.8, 0.05, lambda v: f"≥ {v:.2f}"),
    ("max_wait", "Target: maximum wait", 5.0, 30.0, 1.0, lambda v: f"≤ {v:.0f} min"),
    ("min_coverage_pct", "Target: minimum coverage", 80, 100, 1, lambda v: f"≥ {v:.0f}%"),
]
INPUT_KEYS = ["location", "day_of_week"] + [c[0] for c in CONTROLS]

qp_view = st.query_params.get("view", "simulator")
SLIDE = st.query_params.get("slide") == "1"
CAPTURE = st.query_params.get("capture") == "1"

st.set_page_config(page_title="Beyond the Stars · Dining decision simulator", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- styles

st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
  :root { --ink:#16181a; --paper:#fbfaf8; --line:#e6e2db; --body:#3d4145; --muted:#686c71; --green:#1a6f57;
          --tint:#edf3f0; --wash:#f4f2ee; --miss:#b8541a; --mono:"IBM Plex Mono",ui-monospace,monospace; }
  html, body, .stApp, .stMarkdown, button, input, select { font-family:"IBM Plex Sans",ui-sans-serif,system-ui,sans-serif !important; }
  .stApp { background:var(--paper); }
  [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebar"],
  [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"], footer { display:none !important; }
  header[data-testid="stHeader"] { background:transparent !important; height:0 !important; pointer-events:none; }
  [data-testid="stStatusWidget"] { pointer-events:auto; }
  .block-container { max-width:1480px !important; padding:18px 24px 32px !important; }
  .stMainBlockContainer > [data-testid="stVerticalBlock"] { gap:0 !important; border:1px solid var(--line); background:#fcfbf9; }
  .stMarkdown p { margin:0; }
  [data-testid="stMarkdownContainer"] { display:flow-root; }
  [data-testid="stMarkdownContainer"] > *:last-child, [data-testid="stMarkdownContainer"] > *:last-child > *:last-child { margin-bottom:0 !important; }
  .st-key-dl_csv { margin-top:12px; }
  [data-testid="stElementContainer"]:has(> .stMarkdown) { margin:0; }

  /* top bar, walk-through, story */
  .bts-bar { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:16px 22px;
             border-bottom:1px solid var(--line); background:#fff; flex-wrap:wrap; }
  .bts-brand { font-size:19px; color:var(--muted); } .bts-brand b { color:var(--ink); font-weight:600; }
  .bts-badge { font-size:13px; font-weight:600; color:var(--ink); border:1.5px solid var(--ink); padding:4px 10px; background:#fff; }
  .st-key-bts_demo { padding:11px 22px; border-bottom:1px solid var(--line); background:var(--wash); gap:8px !important; }
  .st-key-bts_demo [data-testid="stElementContainer"] { width:auto !important; }
  .bts-demo-label { font-family:var(--mono); font-size:11px; letter-spacing:.1em; text-transform:uppercase; color:var(--muted);
                    margin-right:6px; white-space:nowrap; }
  .st-key-bts_demo button { min-height:38px; padding:6px 13px; border-radius:0; border:1px solid #d5d0c7; background:#fff;
                            color:var(--ink); font-size:15px; }
  .st-key-bts_demo button:hover { border-color:var(--ink); color:var(--ink); }
  .st-key-bts_demo button[kind="primary"] { background:var(--green); border-color:var(--green); color:#fff; }
  .st-key-bts_demo button p { font-size:15px; }
  .bts-story { padding:15px 22px; border-bottom:1px solid var(--line); background:#fff; border-left:4px solid var(--green);
               font-size:17px; line-height:1.6; color:var(--body); }
  .bts-story b { color:var(--ink); }

  /* body: controls column + main column */
  .st-key-bts_body { gap:0 !important; }
  [data-testid="stColumn"]:has(.st-key-bts_controls) { background:#fff; border-right:1px solid var(--line); }
  .st-key-bts_controls { padding:20px 22px 24px; gap:0 !important; }
  .st-key-bts_main { padding:16px 24px 24px; gap:0 !important; }
  .st-key-bts_controls button { border-radius:0; min-height:44px; font-size:15.5px; }
  .st-key-bts_controls button p { font-size:15.5px; }
  .st-key-btn_compare button, .st-key-btn_compare_main button { background:var(--ink); border-color:var(--ink); color:#fff; }
  .st-key-btn_compare button:hover, .st-key-btn_compare_main button:hover { background:var(--green); border-color:var(--green); color:#fff; }
  .st-key-btn_reset { margin-top:10px; }
  .st-key-btn_reset button { background:#fff; border:1px solid #d5d0c7; color:var(--ink); }
  .st-key-btn_reset button:hover { border-color:var(--ink); color:var(--ink); }
  .bts-ctl { display:flex; justify-content:space-between; gap:8px; padding-top:16px; font-size:14.5px; color:var(--body); }
  .bts-ctl output { font-family:var(--mono); font-size:13.5px; color:var(--ink); font-weight:600; white-space:nowrap; }
  .st-key-bts_controls [data-testid="stSlider"] { padding:0 6px; }
  .st-key-bts_controls [data-testid="stSlider"] { padding-top:4px; }
  [data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] { display:none !important; }
  .st-key-bts_controls [data-testid="stSlider"] [role="group"] > div > div:not([style]):not([data-testid]) { height:8px; border-radius:4px; }
  .st-key-bts_controls [data-testid="stSlider"] [role="group"] > div > div[style*="absolute"] { width:20px; height:20px; }
  .bts-group { margin-top:22px; padding-top:14px; border-top:1px solid var(--line); font-family:var(--mono); font-size:11px;
               letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }
  .st-key-bts_controls [data-testid="stSelectbox"] { margin-top:8px; }
  .st-key-bts_controls [data-testid="stSelectbox"] label p { font-size:14.5px; color:var(--body); }
  .st-key-bts_controls [data-testid="stSelectbox"] [role="group"] { background:#fff !important; border-radius:0 !important; border:1px solid #d5d0c7 !important; }
  .st-key-bts_controls [data-testid="stSelectbox"] input { background:transparent !important; }
  .st-key-location { margin-top:10px; }
  .bts-fine { margin-top:18px; font-size:13.5px; color:var(--muted); line-height:1.45; }

  /* tabs */
  .st-key-bts_tabs { border-bottom:1px solid var(--line); margin-bottom:16px; }
  .st-key-bts_tabs [data-testid="stButtonGroup"] { gap:0; }
  .st-key-bts_tabs button { border:0 !important; border-radius:0 !important; background:none !important; box-shadow:none !important;
                            border-bottom:2px solid transparent !important; padding:10px 16px !important; color:var(--muted) !important;
                            margin-bottom:-1px; }
  .st-key-bts_tabs button p { font-size:16px; font-weight:500; }
  .st-key-bts_tabs button[aria-checked="true"] { color:var(--ink) !important; border-bottom-color:var(--green) !important; }
  .st-key-bts_tabs button:hover { color:var(--ink) !important; }

  /* views */
  .bts-tiles { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
  .bts-tile { padding:13px 16px; background:#fff; border:1px solid var(--line); }
  .bts-tile .k { font-family:var(--mono); font-size:11.5px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }
  .bts-tile .v { margin-top:6px; font-size:32px; font-weight:600; letter-spacing:-.02em; line-height:1.1; color:var(--ink); }
  .bts-tile .v small { font-size:16px; font-weight:400; color:var(--muted); letter-spacing:0; }
  .bts-tile .t { margin-top:5px; font-size:15px; color:var(--body); }
  .bts-delta { display:block; margin-top:4px; font-family:var(--mono); font-size:12px; color:var(--muted); }
  .bts-ok { color:var(--green); font-weight:600; } .bts-miss { color:var(--miss); font-weight:600; }
  .bts-status { margin-top:14px; padding:12px 16px; border-left:3px solid; font-weight:600; font-size:16px;
                display:flex; flex-wrap:wrap; justify-content:space-between; gap:6px 16px; }
  .bts-status span { font-weight:400; font-size:14.5px; color:var(--body); }
  .bts-status.ok { border-color:var(--green); background:var(--tint); color:#17372c; }
  .bts-status.miss { border-color:var(--miss); background:#fbefe7; color:#6e2f0c; }
  .bts-two { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:16px; }
  .bts-three { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; }
  .bts-chart { padding:13px 16px 12px; background:#fff; border:1px solid var(--line); min-width:0; }
  .bts-chart-title { font-size:16px; color:var(--muted); line-height:1.4; margin-bottom:6px; } .bts-chart-title b { color:var(--ink); font-weight:600; }
  .bts-svg { display:block; width:100%; height:auto; overflow:visible; }
  .bts-tick { font-family:"IBM Plex Sans",sans-serif; font-size:13.5px; fill:var(--muted); }
  .bts-axis { font-family:"IBM Plex Sans",sans-serif; font-size:14px; fill:var(--body); }
  .bts-label { font-family:"IBM Plex Sans",sans-serif; font-size:14px; fill:var(--ink); font-weight:600; paint-order:stroke;
               stroke:#fff; stroke-width:3px; }
  .bts-legend { display:flex; flex-wrap:wrap; gap:6px 18px; margin-top:8px; font-size:14px; color:var(--body); }
  .bts-legend span { display:inline-flex; align-items:center; gap:6px; }
  .bts-how { margin-top:10px; font-size:14.5px; line-height:1.55; color:var(--muted); }
  .bts-how b { color:var(--body); font-weight:600; }
  .bts-take { margin-top:6px; font-size:15.5px; line-height:1.55; color:var(--ink); }
  .bts-note { padding-top:14px; font-size:14px; color:var(--muted); line-height:1.5; }
  .bts-warn { margin-top:12px; padding:10px 14px; border-left:3px solid var(--miss); background:#fbefe7; color:#6e2f0c; font-size:14.5px; }
  .bts-intro { margin-bottom:14px; padding:13px 16px; background:#fff; border:1px solid var(--line); font-size:16px; line-height:1.6; color:var(--body); }
  .bts-intro b { color:var(--ink); }
  .bts-facts { padding:14px 16px; background:#fff; border:1px solid var(--line); font-size:15px; line-height:1.55; color:var(--body); }
  .bts-facts p + p { margin-top:10px !important; } .bts-facts b { color:var(--ink); }
  .bts-empty { padding:48px 24px 12px; text-align:center; background:#fff; border:1px solid var(--line); border-bottom:0; color:var(--body); font-size:16px; }
  .st-key-bts_empty { background:#fff; border:1px solid var(--line); border-top:0; padding:0 0 40px; align-items:center; }
  .bts-table-wrap { overflow-x:auto; margin-top:16px; }
  table.bts { width:100%; min-width:600px; border-collapse:collapse; background:#fff; font-size:15px; border:0; }
  table.bts th { padding:9px 8px; text-align:right; border:0; border-bottom:1px solid var(--ink); font-family:var(--mono); font-size:11px;
                 letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:500; background:#fff; }
  table.bts td { padding:10px 8px; text-align:right; border:0; border-bottom:1px solid var(--line); white-space:nowrap; color:var(--ink); }
  table.bts th:first-child, table.bts td:first-child { text-align:left; }
  table.bts th:last-child, table.bts td:last-child { text-align:left; white-space:normal; }
  table.bts.num th:last-child, table.bts.num td:last-child { text-align:right; }
  .bts-facts table.bts { min-width:0; margin:8px 0 4px; font-size:14.5px; }
  .bts-facts table.bts td, .bts-facts table.bts th { padding:8px 6px; }
  table.bts td.best { font-weight:700; color:var(--green); }
  .st-key-dl_csv button { border-radius:0; background:#fff; border:1px solid #d5d0c7; color:var(--ink); }
  @media (max-width:900px) { .bts-two,.bts-three { grid-template-columns:1fr; } .bts-tiles { grid-template-columns:repeat(2,minmax(0,1fr)); } }
</style>
""",
    unsafe_allow_html=True,
)
if CAPTURE:
    st.markdown('<style>[data-testid="stStatusWidget"] { display:none !important; }</style>', unsafe_allow_html=True)
if SLIDE:
    st.markdown('<style>.stMainBlockContainer > [data-testid="stVerticalBlock"] { border:0; background:transparent; }'
                ".st-key-bts_main { padding:0; } table.bts td { padding:6px 8px; } table.bts th { padding:6px 8px; }"
                ".bts-table-wrap { margin-top:10px; } .bts-chart { padding:10px 14px 8px; }</style>", unsafe_allow_html=True)


def md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


# ---------------------------------------------------------------- state


def defaults_state() -> dict:
    d = {k: DEFAULTS[k] for k in INPUT_KEYS if k in DEFAULTS}
    d["min_coverage_pct"] = round(DEFAULTS["min_coverage"] * 100)
    return d


def current_inputs() -> Inputs:
    s = st.session_state
    return Inputs(
        location=s["location"],
        day_of_week=s["day_of_week"],
        expected_demand=int(s["expected_demand"]),
        staff_count=int(s["staff_count"]),
        meals_prepared=int(s["meals_prepared"]),
        service_hours=int(s["service_hours"]),
        hourly_cost=float(s["hourly_cost"]),
        meal_cost=float(s["meal_cost"]),
        min_rating=round(float(s["min_rating"]), 2),
        max_wait=float(s["max_wait"]),
        min_coverage=float(s["min_coverage_pct"]) / 100.0,
    )


def set_view(v: str) -> None:
    st.session_state["view"] = v
    st.session_state["nav"] = v


def reset() -> None:
    for k, v in defaults_state().items():
        st.session_state[k] = v
    st.session_state.pop("result", None)
    st.session_state["search_error"] = ""
    st.session_state["step"] = 1


def run_search() -> None:
    try:
        inputs = current_inputs()
        st.session_state["result"] = (inputs.key(), search(BUNDLE, inputs))
        st.session_state["search_error"] = ""
        set_view("results")
    except InvalidScenario as exc:
        st.session_state.pop("result", None)
        st.session_state["search_error"] = str(exc)


def on_compare() -> None:
    run_search()
    st.session_state["step"] = 4


def on_reset() -> None:
    reset()
    set_view("simulator")


def on_input() -> None:
    st.session_state["step"] = 0


def on_nav() -> None:
    v = st.session_state.get("nav")
    if v is None:  # clicking the active tab deselects it; keep the current view
        st.session_state["nav"] = st.session_state["view"]
        return
    st.session_state["view"] = v
    st.session_state["step"] = 0


def go_step(n: int) -> None:
    reset()
    st.session_state["step"] = n
    set_view("simulator")
    if n == 2:
        st.session_state["staff_count"] = DEFAULTS["staff_count"] + 1
    if n == 3:
        st.session_state["meals_prepared"] = DEFAULTS["meals_prepared"] + 20
    if n == 4:
        run_search()
    if n == 5:
        set_view("evaluation")


for k, v in defaults_state().items():
    st.session_state.setdefault(k, v)
if "view" not in st.session_state:
    st.session_state["view"] = qp_view if qp_view in VIEWS else "simulator"
    st.session_state["nav"] = st.session_state["view"]
    st.session_state["step"] = 1 if st.session_state["view"] == "simulator" else 0

try:
    BUNDLE = load_bundle()
except ModelArtifactsMissing as exc:
    st.error(f"{exc}")
    st.stop()


# ---------------------------------------------------------------- formatting


def money(x: float) -> str:
    return f"CAD {math.floor(x + 0.5):,}"


def signed(x: float) -> str:
    if abs(x) < 0.005:
        return "±CAD 0"
    return f"{'+' if x > 0 else '−'}CAD {math.floor(abs(x) + 0.5):,}"


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def mark(ok: bool) -> str:
    return '<span class="bts-ok">✓ meets</span>' if ok else '<span class="bts-miss">✗ misses</span>'


def n_pass(p) -> int:
    return int(p.pass_rating) + int(p.pass_wait) + int(p.pass_coverage)


def evaluate_grid(inputs: Inputs) -> pd.DataFrame:
    """All 182 grid plans for these inputs (model predictions are memoised in the engine)."""
    return evaluate_plans(BUNDLE, inputs, grid())


def plan_at(df: pd.DataFrame, staff: int, meals: int) -> pd.Series:
    return df[(df.staff_count == staff) & (df.meals_prepared == meals)].iloc[0]


def explain(how: str, take: str = "") -> str:
    return f'<p class="bts-how"><b>How to read it:</b> {how}</p>' + (f'<p class="bts-take">{take}</p>' if take else "")


def chart(title: str, body: str) -> str:
    return f'<div class="bts-chart"><p class="bts-chart-title">{title}</p>{body}</div>'


# ---------------------------------------------------------------- story


def change_sentence(inp: Inputs, base, p) -> str:
    def verb(a, b, unit, d, good):
        if abs(a - b) < 10 ** -d / 2:
            return f"stays at {a:.{d}f}{unit}"
        return f"{'improves' if good else 'goes'} from {b:.{d}f} to {a:.{d}f}{unit}"

    return "; ".join([
        f"wait {verb(p.pred_wait, base.pred_wait, ' min', 1, p.pred_wait < base.pred_wait)} "
        f"({'within' if p.pass_wait else 'over'} the {inp.max_wait:.0f}-minute target)",
        f"rating {verb(p.pred_rating, base.pred_rating, '', 2, p.pred_rating > base.pred_rating)} "
        f"({'meets' if p.pass_rating else 'below'} {inp.min_rating:.2f})",
        f"customers fed {verb(p.coverage * 100, base.coverage * 100, '%', 1, p.coverage > base.coverage)} "
        f"({'meets' if p.pass_coverage else 'below'} {inp.min_coverage:.0%})",
    ])


def story(inp: Inputs, p, base) -> str:
    step = st.session_state.get("step", 0)
    ev = evidence.evaluation()
    if step == 1 and p is not None:
        return (f"<b>Today's lunch plan.</b> {inp.expected_demand} customers are forecast. With {inp.staff_count} employees "
                f"and {inp.meals_prepared} meals it costs <b>{money(p.direct_cost)}</b>, but it is predicted to miss "
                f"{3 - n_pass(p)} of 3 service targets: customers wait <b>{p.pred_wait:.1f} min</b> (target "
                f"{inp.max_wait:.0f}), the rating is <b>{p.pred_rating:.2f}</b> (target {inp.min_rating:.2f}), and only "
                f"<b>{pct(p.coverage)}</b> of forecast customers get a meal (target {inp.min_coverage:.0%}).")
    if step in (2, 3) and p is not None:
        what = ("Adding one employee" if step == 2 else "Preparing 20 more meals") + \
            f" costs <b>{signed(p.direct_cost - base.direct_cost)}</b>"
        return (f"<b>Change one thing: {'staffing' if step == 2 else 'food'}.</b> {what} (total {money(p.direct_cost)}). "
                f"The {change_sentence(inp, base, p)}. <b>{n_pass(p)} of 3 targets met</b>, so "
                f"{'staff' if step == 2 else 'food'} alone is not enough.")
    if step == 4 and st.session_state.get("result"):
        r = st.session_state["result"][1]
        n_ok = int(r.plans["feasible"].sum())
        if r.selected is None:
            return ("<b>Let the search decide.</b> No plan meets all three targets with these settings; the app shows the "
                    "nearest plans instead of quietly lowering the bar.")
        s = r.selected
        return (f"<b>Let the search decide.</b> It tried all {len(r.plans)} combinations of {STAFF_GRID[0]}–{STAFF_GRID[-1]} "
                f"employees and {MEALS_GRID[0]}–{MEALS_GRID[-1]} meals; {n_ok} meet every target. The cheapest is "
                f"<b>{int(s.staff_count)} employees and {int(s.meals_prepared)} meals for {money(s.direct_cost)}</b>, "
                f"{signed(s.direct_cost - r.current.direct_cost)} versus today. Cheaper plans all miss at least one target.")
    if step == 5 and ev:
        sp, t = ev["split"], ev["targets"]
        rf, hm = t["rating"]["test"]["random_forest"]["mae"], t["rating"]["test"]["historical_mean"]["mae"]
        return (f"<b>Can we trust the predictions?</b> The models learned from {sp['train']['first_date'][:4]}–"
                f"{sp['train']['last_date'][:4]} lunches and were graded once on {sp['test']['rows']} later lunches they "
                f"never saw. Machine learning missed the rating by <b>{rf:.2f} points</b> on average, versus {hm:.2f} for a "
                "simple average. For meals served, a spreadsheet rule was nearly as good, so the model is not needed "
                "everywhere.")
    return ""


# ---------------------------------------------------------------- simulator


def sensitivity(df: pd.DataFrame, inp: Inputs, axis: str) -> str:
    if axis == "staff":
        xs, pts = STAFF_GRID, [plan_at(df, s, inp.meals_prepared) for s in STAFF_GRID]
        metric, target, ok, cur_x = "pred_wait", inp.max_wait, "pass_wait", inp.staff_count
    else:
        xs, pts = MEALS_GRID, [plan_at(df, inp.staff_count, m) for m in MEALS_GRID]
        metric, target, ok, cur_x = "pred_rating", inp.min_rating, "pass_rating", inp.meals_prepared
    ys = [float(p[metric]) for p in pts]
    if metric == "pred_wait":
        lo, hi = 0.0, max(40.0, *ys, target) * 1.05
    else:
        lo, hi = min(3.0, *ys, target) - 0.1, 5.0
    f = Frame(x=(xs[0], xs[-1]), y=(lo, hi), x_ticks=xs if axis == "staff" else ticks(xs[0], xs[-1], 5),
              y_fmt=(lambda v: f"{v:g}") if metric == "pred_wait" else (lambda v: f"{v:.1f}"),
              x_label="Number of employees" if axis == "staff" else "Meals prepared",
              y_label="Average wait (min)" if metric == "pred_wait" else "Customer rating")
    y_t = f.sy(target)
    if metric == "pred_wait":
        f.add(f'<rect x="{f.l}" y="{y_t:.1f}" width="{f.w - f.l - f.r}" height="{f.h - f.b - y_t:.1f}" '
              f'fill="{MEETS_TINT}" opacity="0.6"/>')
    else:
        f.add(f'<rect x="{f.l}" y="{f.t}" width="{f.w - f.l - f.r}" height="{y_t - f.t:.1f}" fill="{MEETS_TINT}" opacity="0.6"/>')
    f.hline(target)
    f.label(f.l + 8, y_t + 18 if metric == "pred_wait" else y_t - 8,
            f"target: {target:g} min or less" if metric == "pred_wait" else f"target: {target:.2f} or higher", cls="bts-tick")
    f.path(list(zip(xs, ys, strict=True)))
    for x, p, y in zip(xs, pts, ys, strict=True):
        is_cur = x == cur_x
        if axis == "meals" and xs.index(x) % 2 and not is_cur:
            continue
        tip = (f"{int(p.staff_count)} employees · {int(p.meals_prepared)} meals\nWait {p.pred_wait:.1f} min · Rating "
               f"{p.pred_rating:.2f}\nCustomers fed {pct(p.coverage)} · {money(p.direct_cost)}")
        f.add(shape("circle", f.sx(x), f.sy(y), 7 if is_cur else 4, MEETS if p[ok] else "#fff",
                    "#fff" if p[ok] else MISS, title=tip))
    cur = pts[xs.index(cur_x)]
    cy = f.sy(float(cur[metric]))
    below = metric == "pred_rating" or cy < f.t + 30
    f.label(f.sx(cur_x), cy + 26 if below else cy - 14,
            f"this plan: {cur.pred_wait:.1f} min" if metric == "pred_wait" else f"this plan: {cur.pred_rating:.2f}",
            anchor="middle")
    first = next((p for p in pts if p[ok]), None)
    if axis == "staff":
        title = f"<b>More staff, shorter lines</b> · with {inp.meals_prepared} meals"
        text = explain(
            f"each point is the predicted average wait if the lunch had that many employees. The green zone meets the "
            f"{target:g}-minute target. Orange outlines miss it.",
            f"→ With {inp.meals_prepared} meals, <b>at least {int(first.staff_count)} employees</b> keep the wait within "
            f"target. This plan has {inp.staff_count}." if first is not None
            else f"→ No staffing level keeps the wait within {target:g} minutes at this demand.")
    else:
        title = f"<b>More food, happier customers</b> · with {inp.staff_count} employees"
        text = explain(
            f"each point is the predicted rating for that many meals. The green zone meets the {target:.2f} target. "
            "Running out of food pulls ratings down; extra food beyond demand barely helps.",
            f"→ With {inp.staff_count} employees, <b>{int(first.meals_prepared)} meals or more</b> reach the rating "
            f"target. This plan has {inp.meals_prepared}." if first is not None
            else f"→ With {inp.staff_count} employees, <b>no amount of food reaches {target:.2f}</b>: the wait is holding "
            "ratings down, so add staff first.")
    return chart(title, f.svg() + text)


def simulator_view(inp: Inputs, df: pd.DataFrame, p, base) -> None:
    def delta(v, b, fmt):
        return "" if abs(v - b) < 1e-9 else f'<span class="bts-delta">{fmt(v - b)} vs today\'s plan</span>'

    def sgn(d):
        return "+" if d > 0 else "−"

    tiles = [
        ("Customer rating", f"{p.pred_rating:.2f}<small> / 5</small>", f"target ≥ {inp.min_rating:.2f} {mark(p.pass_rating)}",
         delta(p.pred_rating, base.pred_rating, lambda d: f"{sgn(d)}{abs(d):.2f}")),
        ("Average wait", f"{p.pred_wait:.1f}<small> min</small>", f"target ≤ {inp.max_wait:.0f} min {mark(p.pass_wait)}",
         delta(p.pred_wait, base.pred_wait, lambda d: f"{sgn(d)}{abs(d):.1f} min")),
        ("Customers fed", pct(p.coverage), f"target ≥ {inp.min_coverage:.0%} {mark(p.pass_coverage)}",
         delta(p.coverage, base.coverage, lambda d: f"{sgn(d)}{abs(d) * 100:.1f} pts")),
        ("Leftover meals", f"{p.leftovers:.0f}", "cooked but not served", ""),
        ("Customers without a meal", f"{p.unmet:.0f}", "of the forecast", ""),
        ("Cost of the plan", money(p.direct_cost), "staff wages + ingredients", delta(p.direct_cost, base.direct_cost, signed)),
    ]
    k = n_pass(p)
    labour = inp.staff_count * inp.service_hours * inp.hourly_cost
    food = inp.meals_prepared * inp.meal_cost
    status = (f'<div class="bts-status {"ok" if k == 3 else "miss"}">'
              + ("✓ This plan is predicted to meet all 3 targets" if k == 3
                 else f"✗ This plan is predicted to meet {k} of 3 targets")
              + f"<span>{inp.staff_count} employees × {inp.service_hours} h × CAD {inp.hourly_cost:.2f} = {money(labour)} · "
              f"{inp.meals_prepared} meals × CAD {inp.meal_cost:.2f} = {money(food)}</span></div>")
    warn = "" if p.supported else (f'<div class="bts-warn">⚠ Outside training support: {esc(p.unsupported_reason)}. '
                                   "Treat these predictions with extra caution.</div>")
    html = ('<div class="bts-tiles">'
            + "".join(f'<div class="bts-tile"><p class="k">{a}</p><p class="v">{b}</p><p class="t">{c}</p>{d}</div>'
                      for a, b, c, d in tiles)
            + f"</div>{status}{warn}")
    if not SLIDE:
        html += (f'<div class="bts-two">{sensitivity(df, inp, "staff")}{sensitivity(df, inp, "meals")}</div>'
                 '<p class="bts-note">Predictions come from models trained on simulated lunches. They show likely outcomes, '
                 "not guarantees.</p>")
    md(html)


# ---------------------------------------------------------------- compare plans


def results_view(inp: Inputs) -> None:
    stored = st.session_state.get("result")
    if stored is None or stored[0] != inp.key():
        stale = stored is not None
        if stale:
            st.session_state.pop("result", None)
        msg = ("The plan changed since the last search. Compare again to update the results." if stale else
               f"Search all {len(STAFF_GRID) * len(MEALS_GRID)} staffing and meal plans for the cheapest one that meets "
               "every target.")
        md(f'<div class="bts-empty">{msg}</div>')
        with st.container(key="bts_empty"):
            st.button("Compare plans", on_click=on_compare, key="btn_compare_main")
        return
    r = stored[1]
    plans = r.plans
    sup = plans[plans["supported"]]
    cur, sel = r.current, r.selected
    costs = list(sup.direct_cost) + [cur.direct_cost]
    ratings = list(sup.pred_rating) + [cur.pred_rating]
    x0, x1 = math.floor(min(costs) / 100) * 100, math.ceil(max(costs) / 100) * 100
    if x1 <= x0:
        x1 = x0 + 100
    f = Frame(width=900, height=240 if SLIDE else 340, x=(x0, x1), y=(math.floor(min(*ratings, inp.min_rating) * 2) / 2, 5),
              x_label="Cost of the plan (staff wages + ingredients)", y_label="Customer rating (out of 5)",
              x_fmt=lambda v: f"${v:,.0f}", y_fmt=lambda v: f"{v:.1f}")
    f.hline(inp.min_rating)
    f.label(f.l + 6, f.sy(inp.min_rating) - 6, f"rating target {inp.min_rating:.2f}")

    def tip(p, today=False):
        verdict = "✓ meets all targets" if p.feasible else f"✗ misses {p.failed_targets or 'training support'}"
        return (f"{int(p.staff_count)} employees · {int(p.meals_prepared)} meals{' (today)' if today else ''}\n"
                f"{money(p.direct_cost)} · rating {p.pred_rating:.2f}\nwait {p.pred_wait:.1f} min · customers fed "
                f"{pct(p.coverage)}\n{verdict}")

    for _, p in sup.sort_values("feasible", kind="mergesort").iterrows():
        x, y = f.sx(p.direct_cost), f.sy(p.pred_rating)
        f.add(shape("circle", x, y, 5, "#fff", MEETS, title=tip(p)) if p.feasible else shape("x", x, y, 4, GRAY, title=tip(p)))
    front = plans[plans["on_frontier"]].sort_values("cost_cents")
    if not front.empty:
        f.path(list(zip(front.direct_cost, front.pred_rating, strict=True)), width=3)
        for _, p in front.iterrows():
            f.add(shape("circle", f.sx(p.direct_cost), f.sy(p.pred_rating), 4.5, MEETS, "#fff", title=tip(p)))
    f.add(shape("diamond", f.sx(cur.direct_cost), f.sy(cur.pred_rating), 10, MISS, INK, title=tip(cur, True)))
    f.label(f.sx(cur.direct_cost) + 15, f.sy(cur.pred_rating) + 5, f"Today: {money(cur.direct_cost)}")
    if sel is not None:
        f.add(shape("star", f.sx(sel.direct_cost), f.sy(sel.pred_rating), 13, INK, "#fff", title=tip(sel)))
        f.label(f.sx(sel.direct_cost), f.sy(sel.pred_rating) - 18, f"Recommended: {money(sel.direct_cost)}", anchor="middle")
    body = f.svg() + legend([("miss", "Misses a target"), ("meets", "Meets all 3 targets"),
                             ("frontier", "Best rating for each budget"), ("current", "Today's plan"),
                             ("selected", "Recommended")])
    if not SLIDE:
        body += explain(
            "each mark is one combination of employees and meals. Further right costs more; higher means happier "
            "customers. A plan only counts if it also passes the wait and food targets, so some marks above the dashed "
            "line are still grey.",
            "→ The <b>star</b> is the cheapest plan that passes all three targets. Everything to its left is cheaper but "
            "fails at least one." if sel is not None else "→ No plan passes all three targets; the table lists the "
            "nearest ones.")
    html = chart(f"<b>Which plan gives the best service for the money?</b> · {len(sup)} realistic plans compared", body)

    rows = []
    for _, t in comparison_table(r).iterrows():
        ok = t["Status"] == "Meets targets"
        status = '<span class="bts-ok">✓ Meets all targets</span>' if ok else f'<span class="bts-miss">✗ {esc(t["Status"])}</span>'
        rows.append(f"<tr><td>{esc(PLAN_NAMES.get(t['Plan'], t['Plan']))}</td><td>{t['Staff']}</td><td>{t['Meals']}</td>"
                    f"<td>{t['Rating']:.2f}</td><td>{t['Wait (min)']:.1f}</td><td>{pct(t['Coverage'])}</td>"
                    f"<td>{t['Leftovers']:.0f}</td><td>{money(t['Direct cost'])}</td>"
                    f"<td>{signed(t['Change vs current'])}</td><td>{status}</td></tr>")
    html += ('<div class="bts-table-wrap"><table class="bts"><thead><tr><th>Plan</th><th>Employees</th><th>Meals</th>'
             "<th>Rating</th><th>Wait min</th><th>Fed</th><th>Left over</th><th>Cost</th><th>Change</th><th>Status</th>"
             f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")
    if SLIDE:
        md(html)
        return
    notes = [f"{len(sup)} of {len(plans)} grid plans are inside the training data's range; "
             f"{int(plans['feasible'].sum())} meet every target."]
    if sup.empty:
        notes.append("No grid plans fall within training support for this site, demand forecast and service length.")
    elif r.status != "ok":
        near = "; ".join(f"{int(n.staff_count)} employees / {int(n.meals_prepared)} meals, misses {n.failed_targets}"
                         for _, n in r.nearest.iterrows())
        notes.append(f"No plan qualifies, and the targets are not lowered. Nearest, not feasible: {near}.")
    elif r.higher_service is not None:
        h = r.higher_service
        notes.append(f"The higher-service option adds {h.pred_rating - sel.pred_rating:.2f} rating points for "
                     f"{signed(h.direct_cost - sel.direct_cost)} more: a judgement call, not a clear win.")
    else:
        notes.append(r.higher_service_note)
    notes.append("Costs are staff wages plus ingredients only, not profit or savings.")
    md(html + f'<p class="bts-note">{esc(" ".join(notes))}</p>')
    csv = plans.drop(columns=["neg_rating"], errors="ignore").to_csv(index=False).encode()
    st.download_button("Export all plans (CSV)", csv, "scenario_plans.csv", "text/csv", key="dl_csv")


# ---------------------------------------------------------------- evaluation


def evaluation_view() -> None:
    ev = evidence.evaluation()
    if ev is None:
        md('<div class="bts-warn">outputs/evaluation.json not found. Run: python -m src.pipeline</div>')
        return
    sp, T = ev["split"], ev["targets"]

    def yr(d):
        return pd.Timestamp(d).strftime("%b %Y")

    cap = T["served"]["baselines"]["capacity_rule"]["test"]["mae"]
    html = ""
    if not SLIDE:
        html += (f'<div class="bts-intro"><b>How accurate are the predictions?</b> The models learned from lunches between '
                 f"{yr(sp['train']['first_date'])} and {yr(sp['validation']['last_date'])}, then were graded once on "
                 f"{sp['test']['rows']:,} later lunches they had never seen ({yr(sp['test']['first_date'])} – "
                 f"{yr(sp['test']['last_date'])}). Each bar is the <b>average miss</b>: how far a prediction typically "
                 "landed from what actually happened. <b>Shorter bars are better.</b></div>")
    cards = []
    for t, name, unit, d in (("rating", "Customer rating", "rating points", 2), ("wait", "Wait time", "minutes", 1),
                             ("served", "Meals served", "meals", 1)):
        rows = [(PLAIN[m], T[t]["test"][m]["mae"], m == "random_forest",
                 f"{PLAIN[m]} ({MODEL_LABELS[m]})\nAverage miss on unseen lunches: {T[t]['test'][m]['mae']:.{d + 1}f} {unit}\n"
                 f"On the tuning lunches: {T[t]['validation'][m]['mae']:.{d + 1}f}") for m in MODEL_ORDER]
        if t == "served":
            rows.append(("Spreadsheet rule", cap, False,
                         f"Spreadsheet rule: the smaller of meals cooked and customers forecast\nAverage miss: {cap:.2f} meals"))
        rf, hm = T[t]["test"]["random_forest"]["mae"], T[t]["test"]["historical_mean"]["mae"]
        take = "" if SLIDE else (f'<p class="bts-take">→ Machine learning misses by <b>{rf:.{d}f}</b> vs {hm:.{d}f} for a '
                                 f"simple average: <b>{round((1 - rf / hm) * 100)}% smaller</b> errors.</p>")
        cards.append(chart(f"<b>{name}</b> · average miss in {unit}", bars(rows, d) + take))
    html += f'<div class="bts-three">{"".join(cards)}</div>'

    best = {t: min(T[t]["test"][m]["mae"] for m in MODEL_ORDER) for t in ("rating", "wait", "served")}
    trs = []
    for m in MODEL_ORDER:
        tds = []
        for t, d in (("rating", 3), ("wait", 2), ("served", 2)):
            v = T[t]["test"][m]["mae"]
            is_best = round(v, d) == round(best[t], d)
            tds.append(f'<td class="{"best" if is_best else ""}">{"▼ " if is_best else ""}{v:.{d}f}</td>')
        trs.append(f"<tr><td>{MODEL_LABELS[m]}</td>{''.join(tds)}</tr>")
    trs.append(f"<tr><td>Capacity rule (spreadsheet)</td><td>—</td><td>—</td><td>{cap:.2f}</td></tr>")
    sel = ", ".join(f"{t}: {MODEL_LABELS[T[t]['selected']]}" for t in ("rating", "wait", "served"))
    table = ('<table class="bts num"><thead><tr><th>Model</th><th>Rating</th><th>Wait (min)</th>'
             f"<th>Meals served</th></tr></thead><tbody>{''.join(trs)}</tbody></table>")
    facts = (f'<div class="bts-facts"><p><b>Exact held-out test error</b> (mean absolute error). Lower is better · ▼ lowest in column.</p>{table}'
             f"<p><b>Chronological split.</b> {ev['rows_total']:,} simulated lunches across 4 sites: train "
             f"{sp['train']['rows']:,}, validation {sp['validation']['rows']:,}, test {sp['test']['rows']:,}. "
             "The winner was picked on validation before the test set was scored; a simpler model would have been kept "
             f"if within 2% of the best. <b>Deployed:</b> {sel}.</p>"
             f"<p><b>Honest result.</b> For meals served, the spreadsheet rule was only "
             f"{cap - T['served']['test']['random_forest']['mae']:.1f} meals worse than machine learning. Use the simple "
             "tool where it is good enough.</p></div>")
    if SLIDE:
        short = (f'<div class="bts-facts"><p><b>Held-out test error</b> (mean absolute error) on {sp["test"]["rows"]:,} later '
                 f"lunches never used for training or model choice. Lower is better · ▼ lowest in column.</p>{table}</div>")
        md(html + f'<div style="margin-top:16px">{short}</div>')
        return

    tp = evidence.test_wait_predictions(BUNDLE)
    avp = ""
    if tp is not None:
        top = max(90.0, math.ceil(max(tp.actual.max(), tp.pred.max()) / 10) * 10)
        f = Frame(width=520, height=280, x=(0, top), y=(0, top), x_label="Actual wait (min)", y_label="Predicted wait (min)")
        f.add(f'<line x1="{f.sx(0):.1f}" y1="{f.sy(0):.1f}" x2="{f.sx(top):.1f}" y2="{f.sy(top):.1f}" stroke="#686c71" '
              'stroke-dasharray="5 4" stroke-width="1.5"/>')
        ang = math.degrees(math.atan2(f.sy(top) - f.sy(0), f.sx(top) - f.sx(0)))
        f.add(f'<text x="{f.sx(62):.1f}" y="{f.sy(62) + 18:.1f}" text-anchor="middle" class="bts-label" '
              f'transform="rotate({ang:.1f} {f.sx(62):.1f} {f.sy(62) + 18:.1f})">perfect prediction</text>')
        f.add("".join(f'<circle cx="{f.sx(a):.1f}" cy="{f.sy(p):.1f}" r="3" fill="{MEETS}" fill-opacity="0.35"/>'
                      for a, p in zip(tp.actual, tp.pred, strict=True)))
        err = (tp.actual - tp.pred).abs()
        calm, busy = tp.actual < 20, tp.actual >= 20
        avp = chart("<b>Predicted vs actual wait</b> · on lunches the model never saw", f.svg() + explain(
            "each dot is one lunch. Dots on the dashed line were predicted exactly; the further from the line, the bigger "
            "the miss.",
            f"→ On normal lunches (actual wait under 20 min, {int(calm.sum())} lunches) predictions were off by "
            f"<b>{err[calm].mean():.1f} min</b> on average. On overloaded lunches ({int(busy.sum())}) the miss grew to "
            f"<b>{err[busy].mean():.0f} min</b>: once the line is overwhelmed, waits spiral unpredictably, so treat predicted "
            "waits close to the target with caution."))
    md(html + f'<div class="bts-two">{avp}{facts}</div>')


# ---------------------------------------------------------------- simulated data


def data_view(inp: Inputs) -> None:
    o = evidence.observed()
    if o is None:
        md('<div class="bts-warn">data/simulated_service_periods.csv not found. Run: python -m src.pipeline</div>')
        return
    md_parts = [f'<div class="bts-intro"><b>What the models learned from.</b> {len(o):,} simulated lunches across '
                f"{o.location.nunique()} sites and {o.date.nunique():,} days. The patterns below were built into the "
                "simulation on purpose; the models had to discover them using only what a manager knows before lunch "
                "starts.</div>"]
    cps, wait, rating, avail = (o[c].to_numpy() for c in ("customers_per_staff_hour", "observed_wait_minutes",
                                                          "observed_rating", "observed_availability"))
    w_top = max(90.0, math.ceil(wait.max() / 10) * 10)
    c_top = max(28.0, float(math.ceil(cps.max())))
    f = Frame(width=520, height=280, x=(0, c_top), y=(0, w_top), x_label="Customers per employee per hour",
              y_label="Actual wait (min)")
    f.add("".join(f'<circle cx="{f.sx(c):.1f}" cy="{f.sy(w):.1f}" r="2.4" fill="{MEETS}" fill-opacity="0.28"/>'
                  for c, w in zip(cps, wait, strict=True)))
    cur = inp.expected_demand / (inp.staff_count * inp.service_hours)
    f.add(f'<line x1="{f.sx(min(cur, c_top)):.1f}" x2="{f.sx(min(cur, c_top)):.1f}" y1="{f.t}" y2="{f.h - f.b}" stroke="{MISS}" '
          'stroke-width="2.5"/>')
    f.label(f.sx(min(cur, c_top)) + 6, f.sy(62), f"this plan: {cur:.1f}")
    one = chart("<b>Lines grow fast once staff are stretched</b>", f.svg() + explain(
        "each dot is one lunch. Moving right, each employee has more customers to serve. The orange line marks the "
        "current plan's workload.",
        f"→ Lunches under 10 customers per employee-hour averaged a <b>{wait[cps < 10].mean():.0f}-minute</b> wait; above "
        f"15 they averaged <b>{wait[cps >= 15].mean():.0f} minutes</b>."))

    g = Frame(width=520, height=280, x=(0, w_top), y=(1, 5), x_label="Actual wait (min)", y_label="Customer rating",
              y_fmt=lambda v: f"{v:.1f}")
    short = avail < 0.95
    g.add("".join(f'<circle cx="{g.sx(w):.1f}" cy="{g.sy(r):.1f}" r="2.4" fill="{MEETS}" fill-opacity="0.28"/>'
                  for w, r in zip(wait[~short], rating[~short], strict=True)))
    g.add("".join(shape("x", g.sx(w), g.sy(r), 2.4, MISS, opacity=0.55) for w, r in zip(wait[short], rating[short], strict=True)))
    two = chart("<b>Long waits and running out of food both hurt ratings</b>", g.svg()
                + legend([("dot", "Enough food for 95%+ of customers"), ("miss_orange", "Ran short of food")])
                + explain("each mark is one lunch: green had enough food, orange crosses ran short.",
                          f"→ Short waits with enough food averaged <b>{rating[(wait < 15) & ~short].mean():.2f}</b>; waits "
                          f"over 20 minutes averaged <b>{rating[wait > 20].mean():.2f}</b>, and running short of food "
                          f"averaged <b>{rating[short].mean():.2f}</b>."))
    md("".join(md_parts) + f'<div class="bts-two">{one}{two}</div>')


# ---------------------------------------------------------------- page

inputs = current_inputs()
error = ""
grid_df = plan = base = None
try:
    grid_df = evaluate_grid(inputs)
    plan = plan_at(grid_df, inputs.staff_count, inputs.meals_prepared)
    base_inputs = Inputs(location=inputs.location, day_of_week=inputs.day_of_week)
    base = plan_at(evaluate_grid(base_inputs), DEFAULTS["staff_count"], DEFAULTS["meals_prepared"])
except InvalidScenario as exc:
    error = str(exc)

view = st.session_state["view"]
if st.query_params.get("view") != view:
    st.query_params["view"] = view

if not SLIDE:
    md(f'<div class="bts-bar"><div class="bts-brand"><b>Beyond the Stars</b> · Dining decision simulator</div>'
       f'<span class="bts-badge">{BADGE}</span></div>')
    with st.container(key="bts_demo", horizontal=True, vertical_alignment="center", gap=None):
        md('<span class="bts-demo-label">Walk-through</span>')
        for i, label in enumerate(STEPS, start=1):
            st.button(f"{i} · {label}", key=f"step_{i}", on_click=go_step, args=(i,),
                      type="primary" if st.session_state.get("step") == i else "secondary")
    s = story(inputs, plan, base)
    if s:
        md(f'<div class="bts-story">{s}</div>')

if SLIDE:
    main = st.container(key="bts_main")
else:
    with st.container(key="bts_body"):
        left, main_col = st.columns([1, 3.7], gap=None)
    with left, st.container(key="bts_controls"):
        st.button("Compare plans", on_click=on_compare, key="btn_compare", width="stretch")
        st.button("Reset", on_click=on_reset, key="btn_reset", width="stretch")
        for i, (key, label, lo, hi, step_, fmt) in enumerate(CONTROLS):
            if i == 6:
                md('<div class="bts-group">Service targets</div>')
            md(f'<div class="bts-ctl"><span>{label}</span><output>{fmt(st.session_state[key])}</output></div>')
            st.slider(label, lo, hi, step=step_, key=key, on_change=on_input, label_visibility="collapsed")
        md('<div class="bts-group">Site and day</div>')
        st.selectbox("Site", list(SITES), key="location", on_change=on_input, label_visibility="collapsed")
        st.selectbox("Day", DAYS, key="day_of_week", format_func=DAY_NAMES.get, on_change=on_input,
                     label_visibility="collapsed")
        md(f'<div class="bts-fine">{esc(inputs.location)} · {DAY_NAMES[inputs.day_of_week]} lunch. '
           "All values hypothetical.</div>")
    main = main_col.container(key="bts_main")

with main:
    if not SLIDE:
        with st.container(key="bts_tabs"):
            st.segmented_control("View", list(VIEWS), key="nav", format_func=VIEWS.get, on_change=on_nav,
                                 label_visibility="collapsed")
    if st.session_state.get("search_error"):
        md(f'<div class="bts-warn">{esc(st.session_state["search_error"])}</div>')
    if view == "simulator":
        if error:
            md(f'<div class="bts-warn">{esc(error)}</div>')
        else:
            simulator_view(inputs, grid_df, plan, base)
    elif view == "results":
        results_view(inputs)
    elif view == "evaluation":
        evaluation_view()
    else:
        data_view(inputs)

