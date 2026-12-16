"""Beyond the Stars: dining decision simulator (Streamlit).

Run: streamlit run app.py
Views: ?view=simulator (default), ?view=results, ?view=evaluation
"""

from __future__ import annotations

import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DEFAULTS, MODEL_LABELS, MODEL_ORDER, OUTPUTS_DIR
from src.generate_data import DAYS, SITES
from src.scenario_engine import (
    Inputs,
    InvalidScenario,
    ModelArtifactsMissing,
    comparison_table,
    evaluate_plans,
    load_bundle,
    search,
)

TEAL, INK, RED, MUTED, LINE = "#106B63", "#202F30", "#A8483F", "#6B7476", "#DEDAD0"
BADGE = "Simulated data — proof of concept"
VIEWS = {"simulator": "Simulator", "results": "Compare plans", "evaluation": "Model evaluation"}
PLAN_NAMES = {"Current plan": "Today's plan", "Lowest-cost feasible": "Recommended", "Higher service": "Higher-service option"}

INPUT_KEYS = [
    "location",
    "day_of_week",
    "expected_demand",
    "staff_count",
    "meals_prepared",
    "service_hours",
    "hourly_cost",
    "meal_cost",
    "min_rating",
    "max_wait",
    "min_coverage_pct",
]

view = st.query_params.get("view", "simulator")
if view not in VIEWS:
    view = "simulator"
# Screenshot captures (?capture=1) hide the header and status indicator for clean slides.
CAPTURE_CSS = (
    'header[data-testid="stHeader"], [data-testid="stStatusWidget"] { display:none !important; }'
    if st.query_params.get("capture") == "1"
    else ""
)
# Slide captures (?slide=1) drop the title bar, tabs, sidebar and secondary text so a half-slide image stays legible.
SLIDE = st.query_params.get("slide") == "1"
st.set_page_config(
    page_title="Beyond the Stars · Dining decision simulator",
    layout="wide",
    initial_sidebar_state="collapsed" if view in ("results", "evaluation") else "expanded",
)

st.markdown(
    f"""
<style>
  [data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display:none !important; }}
  /* Keep Streamlit's running / connecting indicator visible so a dropped connection never looks like a blank page. */
  header[data-testid="stHeader"] {{ background:transparent !important; pointer-events:none; }}
  [data-testid="stStatusWidget"] {{ pointer-events:auto; }}
  {CAPTURE_CSS}
  .block-container {{ padding:14px 26px 0 26px !important; max-width:100% !important; }}
  section[data-testid="stSidebar"] {{ width:286px !important; min-width:286px !important; }}
  section[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] {{ padding-top:0 !important; }}
  [data-testid="stSidebarUserContent"] {{ padding:12px 16px 8px 16px !important; }}
  [data-testid="stSidebarHeader"] {{ display:none !important; }}
  [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{ gap:6px !important; }}
  [data-testid="stSidebarUserContent"] label p {{ font-size:13px !important; }}
  [data-testid="stSidebarUserContent"] input {{ font-size:15px !important; padding:5px 8px !important; }}
  div[data-testid="stNumberInput"] > div {{ min-height:0 !important; }}
  ::-webkit-scrollbar {{ display:none; }}
  * {{ scrollbar-width:none; }}
  .bts-top {{ display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:6px; }}
  .bts-title {{ font-size:22px; font-weight:700; color:{INK}; letter-spacing:-.01em; }}
  .bts-title span {{ font-weight:400; color:{MUTED}; }}
  .bts-badge {{ font-size:13px; font-weight:600; color:{INK}; border:1.5px solid {INK}; padding:3px 10px;
               border-radius:4px; background:#fff; white-space:nowrap; }}
  .bts-tiles {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:6px 0 10px; }}
  .bts-tile {{ background:#fff; border:1px solid {LINE}; border-radius:6px; padding:10px 14px; }}
  .bts-tile .k {{ font-size:13px; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em; }}
  .bts-tile .v {{ font-size:30px; font-weight:700; color:{INK}; line-height:1.15; margin-top:2px; }}
  .bts-tile .t {{ font-size:14px; margin-top:2px; }}
  .ok {{ color:{TEAL}; font-weight:600; }}
  .miss {{ color:{RED}; font-weight:600; }}
  .bts-panel {{ background:#fff; border:1px solid {LINE}; border-radius:6px; padding:10px 14px; }}
  .bts-panel h4 {{ margin:0 0 6px 0; font-size:14px; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em; }}
  .bts-row {{ display:flex; justify-content:space-between; font-size:16px; padding:3px 0; border-top:1px solid #EEEBE3; }}
  .bts-row:first-of-type {{ border-top:none; }}
  .bts-note {{ font-size:13px; color:{MUTED}; margin-top:6px; }}
  .bts-how {{ font-size:15px; color:{INK}; margin:2px 0 4px; }}
  table.bts-compact {{ font-size:15px; }}
  table.bts-compact th {{ padding:5px 8px; white-space:nowrap; font-size:12px; }}
  table.bts-compact td {{ padding:6px 8px; white-space:nowrap; }}
  table.bts {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid {LINE}; font-size:16px; }}
  table.bts th {{ text-align:right; font-weight:600; color:{MUTED}; font-size:13px; padding:7px 10px;
                 border-bottom:1.5px solid {INK}; text-transform:uppercase; letter-spacing:.03em; }}
  table.bts td {{ text-align:right; padding:7px 10px; border-bottom:1px solid #EEEBE3; color:{INK}; }}
  table.bts th:first-child, table.bts td:first-child {{ text-align:left; }}
  table.bts td.best {{ font-weight:700; color:{TEAL}; }}
  div[data-testid="stButton"] button {{ font-size:15px; font-weight:600; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- state


@st.cache_resource(show_spinner=False)
def bundle_cached() -> dict:
    return load_bundle()


@st.cache_data(show_spinner=False)
def evaluation_cached() -> dict | None:
    path = OUTPUTS_DIR / "evaluation.json"
    return json.loads(path.read_text()) if path.exists() else None


def defaults_state() -> dict:
    d = {k: DEFAULTS[k] for k in INPUT_KEYS if k in DEFAULTS}
    d["min_coverage_pct"] = round(DEFAULTS["min_coverage"] * 100)
    return d


def reset() -> None:
    for k, v in defaults_state().items():
        st.session_state[k] = v
    st.session_state.pop("result", None)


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
        min_rating=float(s["min_rating"]),
        max_wait=float(s["max_wait"]),
        min_coverage=float(s["min_coverage_pct"]) / 100.0,
    )


def run_search() -> None:
    try:
        inputs = current_inputs()
        st.session_state["result"] = (inputs.key(), search(bundle_cached(), inputs))
        st.session_state["search_error"] = ""
        st.query_params["view"] = "results"
    except InvalidScenario as exc:
        st.session_state.pop("result", None)
        st.session_state["search_error"] = str(exc)


for k, v in defaults_state().items():
    st.session_state.setdefault(k, v)

loading = st.empty()
loading.markdown(
    '<div class="bts-note" style="font-size:16px;padding:40px 0">Loading the simulator&hellip; '
    "the first visit after the app wakes can take up to a minute.</div>",
    unsafe_allow_html=True,
)
try:
    BUNDLE = bundle_cached()
except ModelArtifactsMissing as exc:
    loading.empty()
    st.error(f"{exc}")
    st.stop()
loading.empty()


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.button("Compare plans", on_click=run_search, type="primary", use_container_width=True, key="btn_compare")
    st.button("Reset", on_click=reset, use_container_width=True, key="btn_reset")
    st.number_input("Expected customers", 0, 600, step=10, key="expected_demand")
    st.number_input("Employees", 1, 12, step=1, key="staff_count")
    st.number_input("Prepared meals", 0, 600, step=10, key="meals_prepared")
    st.number_input("Service length (hours)", 1, 8, step=1, key="service_hours")
    st.number_input("Hourly cost per employee (CAD)", 0.0, 100.0, step=1.0, format="%.2f", key="hourly_cost")
    st.number_input("Ingredients per meal (CAD)", 0.0, 50.0, step=0.25, format="%.2f", key="meal_cost")
    with st.expander("Service targets"):
        st.number_input("Minimum predicted rating", 1.0, 5.0, step=0.1, format="%.1f", key="min_rating")
        st.number_input("Maximum predicted wait (min)", 1.0, 90.0, step=1.0, format="%.0f", key="max_wait")
        st.number_input("Minimum coverage (%)", 1, 100, step=1, key="min_coverage_pct")
    with st.expander("Site and day"):
        st.selectbox("Site", list(SITES), key="location")
        st.selectbox("Day", DAYS, key="day_of_week")


# ---------------------------------------------------------------- helpers


def esc(x) -> str:
    return html.escape(str(x))


def mark(ok: bool) -> str:
    return '<span class="ok">✓ meets</span>' if ok else '<span class="miss">✗ misses</span>'


SLIDE_CAPTIONS = {
    "results": "<b>Each dot is one plan.</b> Right = costs more · up = happier customers · teal = meets all 3 targets",
}


def header() -> None:
    if SLIDE:
        st.markdown(
            f'<div class="bts-top" style="margin-bottom:4px"><div class="bts-how" style="margin:0">'
            f'{SLIDE_CAPTIONS.get(view, "")}</div><div class="bts-badge">{BADGE}</div></div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        f'<div class="bts-top"><div class="bts-title">Beyond the Stars <span>· Dining decision simulator</span></div>'
        f'<div class="bts-badge">{BADGE}</div></div>',
        unsafe_allow_html=True,
    )
    if SLIDE:
        return
    chosen = st.segmented_control(
        "View", list(VIEWS), default=view, format_func=VIEWS.get, label_visibility="collapsed", key=f"nav_{view}"
    )
    if chosen and chosen != view:
        st.query_params["view"] = chosen
        st.rerun()


def fmt_money(x: float, signed: bool = False) -> str:
    if signed:
        sign = "+" if x > 0.005 else ("−" if x < -0.005 else "±")
        return f"{sign}CAD {abs(x):,.0f}"
    return f"CAD {x:,.0f}"


# ---------------------------------------------------------------- views


def simulator_view() -> None:
    inputs = current_inputs()
    try:
        plan = evaluate_plans(
            BUNDLE,
            inputs,
            pd.DataFrame({"staff_count": [inputs.staff_count], "meals_prepared": [inputs.meals_prepared]}),
        ).iloc[0]
    except InvalidScenario as exc:
        st.warning(str(exc))
        return
    if st.session_state.get("search_error"):
        st.warning(st.session_state["search_error"])

    tiles = [
        ("Predicted rating", f"{plan.pred_rating:.2f} / 5", f"target ≥ {inputs.min_rating:.1f}", plan.pass_rating),
        ("Predicted wait", f"{plan.pred_wait:.1f} min", f"target ≤ {inputs.max_wait:.0f} min", plan.pass_wait),
        (
            "Forecast coverage",
            f"{plan.coverage:.1%}",
            f"target ≥ {inputs.min_coverage:.0%}",
            plan.pass_coverage,
        ),
        ("Leftover meals", f"{plan.leftovers:.0f}", "estimated, from forecast", None),
        ("Unmet expected demand", f"{plan.unmet:.0f}", "customers, from forecast", None),
        ("Direct cost", fmt_money(plan.direct_cost), "labour + ingredients", None),
    ]
    cells = []
    for k, v, t, ok in tiles:
        status = "" if ok is None else f" &nbsp;{mark(bool(ok))}"
        cells.append(f'<div class="bts-tile"><div class="k">{k}</div><div class="v">{v}</div>'
                     f'<div class="t">{t}{status}</div></div>')
    st.markdown(f'<div class="bts-tiles">{"".join(cells)}</div>', unsafe_allow_html=True)

    n_pass = int(plan.pass_rating) + int(plan.pass_wait) + int(plan.pass_coverage)
    verdict = (
        '<span class="ok">✓ Current plan meets all 3 targets</span>'
        if n_pass == 3
        else f'<span class="miss">✗ Current plan meets {n_pass} of 3 targets</span>'
    )
    labour = inputs.staff_count * inputs.service_hours * inputs.hourly_cost
    food = inputs.meals_prepared * inputs.meal_cost
    left, right = st.columns([1, 1], gap="small")
    left.markdown(
        f"""<div class="bts-panel"><h4>Plan and assumptions</h4>
        <div class="bts-row"><span>Forecast customers</span><b>{inputs.expected_demand}</b></div>
        <div class="bts-row"><span>Employees × hours × rate</span><b>{inputs.staff_count} × {inputs.service_hours} h × CAD {inputs.hourly_cost:g}/h = {fmt_money(labour)}</b></div>
        <div class="bts-row"><span>Meals × ingredient cost</span><b>{inputs.meals_prepared} × CAD {inputs.meal_cost:.2f} = {fmt_money(food)}</b></div>
        <div class="bts-row"><span>Site · day</span><b>{esc(inputs.location)} · {esc(inputs.day_of_week)} lunch</b></div>
        </div>""",
        unsafe_allow_html=True,
    )
    right.markdown(
        f"""<div class="bts-panel"><h4>Service targets</h4>
        <div class="bts-row"><span>Rating ≥ {inputs.min_rating:.1f}</span><span>{plan.pred_rating:.2f} &nbsp;{mark(plan.pass_rating)}</span></div>
        <div class="bts-row"><span>Wait ≤ {inputs.max_wait:.0f} min</span><span>{plan.pred_wait:.1f} &nbsp;{mark(plan.pass_wait)}</span></div>
        <div class="bts-row"><span>Coverage ≥ {inputs.min_coverage:.0%}</span><span>{plan.coverage:.1%} &nbsp;{mark(plan.pass_coverage)}</span></div>
        <div class="bts-row"><span><b>Status</b></span><span>{verdict}</span></div>
        </div>""",
        unsafe_allow_html=True,
    )
    if SLIDE:
        return
    notes = ["Predictions are associations from simulated data, not guarantees."]
    if not plan.supported:
        notes.insert(0, f"⚠ Outside training support: {esc(plan.unsupported_reason)}.")
    st.markdown(f'<div class="bts-note">{" ".join(notes)} Press <b>Compare plans</b> to search 182 staffing and meal plans.</div>',
                unsafe_allow_html=True)


def results_view() -> None:
    stored = st.session_state.get("result")
    inputs = current_inputs()
    if stored is None:
        st.info("No search yet for the current inputs. Set the plan on the Simulator view, or compare plans now.")
        if st.button("Compare plans", type="primary", key="btn_compare_main"):
            run_search()
            st.rerun()
        return
    key, result = stored
    if key != inputs.key():
        st.warning("Inputs changed since the last search. Press Compare plans to recalculate.")
        st.session_state.pop("result", None)
        return

    p = result.plans
    sup = p[p["supported"]]
    cur = result.current
    sel = result.selected
    how = (
        "<b>How to read it:</b> each dot is one plan. Further right costs more; higher means happier customers. "
        "Teal dots meet all 3 targets."
    )
    if sel is not None:
        how += " The <b>star</b> is the cheapest of them."
    if not SLIDE:
        st.markdown(f'<div class="bts-how">{how}</div>', unsafe_allow_html=True)

    fig = go.Figure()
    infeas = sup[~sup["feasible"]]
    feas = sup[sup["feasible"]]
    fig.add_scatter(x=infeas.direct_cost, y=infeas.pred_rating, mode="markers", name="Misses a target",
                    marker=dict(symbol="circle", size=7, color="#D3CEC4"))
    fig.add_scatter(x=feas.direct_cost, y=feas.pred_rating, mode="markers", name="Meets all 3 targets",
                    marker=dict(symbol="circle-open", size=9, color=TEAL, line=dict(width=2)))
    front = p[p["on_frontier"]].sort_values("cost_cents")
    if not front.empty:
        fig.add_scatter(x=front.direct_cost, y=front.pred_rating, mode="lines+markers", name="Best rating at each price",
                        line=dict(color=TEAL, width=2.5), marker=dict(size=8, color=TEAL))
    fig.add_scatter(x=[cur.direct_cost], y=[cur.pred_rating], mode="markers", name="Today's plan",
                    marker=dict(symbol="diamond", size=16, color=RED, line=dict(width=1.5, color=INK)))
    misses = 3 - int(cur.pass_rating) - int(cur.pass_wait) - int(cur.pass_coverage)
    fig.add_annotation(x=cur.direct_cost, y=cur.pred_rating, ax=70, ay=48, showarrow=True, arrowhead=0, arrowcolor=MUTED,
                       align="left", font=dict(size=14, color=INK), bgcolor="rgba(255,255,255,.9)",
                       text=f"<b>Today's plan</b><br>{fmt_money(cur.direct_cost)} · "
                            + ("meets all 3 targets" if misses == 0 else f"misses {misses} of 3 targets"))
    if sel is not None:
        fig.add_scatter(x=[sel.direct_cost], y=[sel.pred_rating], mode="markers", name="Recommended",
                        marker=dict(symbol="star", size=22, color=INK, line=dict(width=1.5, color="#fff")))
        fig.add_annotation(x=sel.direct_cost, y=sel.pred_rating, ax=60, ay=62, showarrow=True, arrowhead=0,
                           arrowcolor=MUTED, align="left", font=dict(size=14, color=INK), bgcolor="rgba(255,255,255,.9)",
                           text=f"<b>Recommended</b><br>{fmt_money(sel.direct_cost)} "
                                f"({fmt_money(sel.direct_cost - cur.direct_cost, signed=True)}) · cheapest plan<br>"
                                "that meets all 3 targets")
    fig.add_hline(y=inputs.min_rating, line=dict(color=MUTED, dash="dot", width=1.2))
    fig.add_annotation(x=0, xref="paper", xanchor="left", y=inputs.min_rating, yanchor="bottom", showarrow=False,
                       text=f"rating target {inputs.min_rating:.1f}", font=dict(size=13, color=MUTED))
    fig.update_layout(
        height=235 if SLIDE else 300, margin=dict(l=10, r=10, t=6, b=10), paper_bgcolor="#FAF9F4", plot_bgcolor="#fff",
        font=dict(color=INK, size=15),
        legend=dict(orientation="v", x=1.01, y=1, font=dict(size=14), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Cost of the plan (staff wages + ingredients, CAD)", tickprefix="$", separatethousands=True,
                   gridcolor="#EEEBE3"),
        yaxis=dict(title="Customer rating (out of 5)", gridcolor="#EEEBE3"),
        hovermode=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "staticPlot": True})

    table = comparison_table(result)
    if SLIDE:
        compact = []
        for _, r in table.iterrows():
            ok = r["Status"] == "Meets targets"
            status = '<span class="ok">✓ Meets all 3</span>' if ok else f'<span class="miss">✗ {esc(r["Status"])}</span>'
            compact.append(
                f"<tr><td>{esc(PLAN_NAMES.get(r['Plan'], r['Plan']))}</td><td>{r['Staff']}</td><td>{r['Meals']}</td>"
                f"<td>{r['Rating']:.2f}</td><td>{r['Wait (min)']:.1f}</td><td>{r['Coverage']:.1%}</td>"
                f"<td>{fmt_money(r['Direct cost'])}</td><td>{fmt_money(r['Change vs current'], signed=True)}</td>"
                f"<td>{status}</td></tr>"
            )
        st.markdown(
            '<table class="bts bts-compact"><tr><th>Plan</th><th>Staff</th><th>Meals</th><th>Rating</th><th>Wait</th>'
            "<th>Fed</th><th>Cost</th><th>vs today</th><th>Status</th></tr>" + "".join(compact) + "</table>",
            unsafe_allow_html=True,
        )
        return
    rows = []
    for _, r in table.iterrows():
        status_cls = "ok" if r["Status"] == "Meets targets" else "miss"
        mark_txt = "✓ " if status_cls == "ok" else "✗ "
        rows.append(
            "<tr>"
            f"<td>{esc(PLAN_NAMES.get(r['Plan'], r['Plan']))}</td><td>{r['Staff']}</td><td>{r['Meals']}</td><td>{r['Rating']:.2f}</td>"
            f"<td>{r['Wait (min)']:.1f}</td><td>{r['Coverage']:.1%}</td><td>{r['Leftovers']:.0f}</td>"
            f"<td>{fmt_money(r['Direct cost'])}</td><td>{fmt_money(r['Change vs current'], signed=True)}</td>"
            f'<td class="{status_cls}" style="color:inherit"><span class="{status_cls}">{mark_txt}{esc(r["Status"])}</span></td>'
            "</tr>"
        )
    st.markdown(
        '<table class="bts"><tr><th>Plan</th><th>Employees</th><th>Meals</th><th>Rating</th><th>Wait min</th>'
        "<th>Customers fed</th><th>Leftovers</th><th>Cost</th><th>vs today</th><th>Status</th></tr>"
        + "".join(rows) + "</table>",
        unsafe_allow_html=True,
    )
    if SLIDE:
        return
    notes = [f"{len(sup)} of {len(p)} grid plans inside training support; {int(p['feasible'].sum())} meet all targets."]
    if sup.empty:
        notes.append("No grid plans fall within training support for this site, demand forecast and service length.")
    elif result.status != "ok":
        near = ", ".join(
            f"{int(r.staff_count)} staff / {int(r.meals_prepared)} meals (misses {r.failed_targets})"
            for _, r in result.nearest.iterrows()
        )
        notes.append(f"No plan qualifies. Nearest, not feasible: {near}.")
    elif result.higher_service is None:
        notes.append(result.higher_service_note)
    notes.append("Cost differences are direct cost only, not profit or savings.")
    note_col, dl_col = st.columns([5, 1], vertical_alignment="center")
    note_col.markdown(f'<div class="bts-note">{" ".join(esc(n) for n in notes)}</div>', unsafe_allow_html=True)
    csv = result.plans.drop(columns=["neg_rating"], errors="ignore").to_csv(index=False).encode()
    dl_col.download_button("Export CSV", csv, "scenario_plans.csv", "text/csv", key="dl_csv", use_container_width=True)


def evaluation_view() -> None:
    ev = evaluation_cached()
    if ev is None:
        st.warning("outputs/evaluation.json not found. Run: python -m src.pipeline")
        return
    cols = [("rating", "Rating MAE", "points / 5", 3), ("wait", "Wait MAE", "minutes", 2),
            ("served", "Meals served MAE", "meals", 2)]
    best = {t: min(ev["targets"][t]["test"][m]["mae"] for m in MODEL_ORDER) for t, *_ in cols}
    rows = []
    for m in MODEL_ORDER:
        cells = [f"<td>{MODEL_LABELS[m]}</td>"]
        for t, _, _, d in cols:
            v = ev["targets"][t]["test"][m]["mae"]
            is_best = round(v, d) == round(best[t], d)
            cells.append(f'<td class="{"best" if is_best else ""}">{"▼ " if is_best else ""}{v:.{d}f}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    cap = ev["targets"]["served"]["baselines"]["capacity_rule"]["test"]["mae"]
    head = "".join(f"<th>{name}<br><span style='text-transform:none;font-weight:400'>{unit}</span></th>"
                   for _, name, unit, _ in cols)
    sp = ev["split"]
    st.markdown(
        f"""<div style="display:flex;justify-content:space-between;align-items:baseline;margin:4px 0 6px">
        <div style="font-size:19px;font-weight:700">Held-out test error by model</div>
        <div style="font-size:15px;color:{MUTED}"><b>Lower is better</b> · ▼ lowest in column (ties marked)</div></div>
        <table class="bts" style="font-size:19px"><tr><th>Model</th>{head}</tr>{"".join(rows)}</table>""",
        unsafe_allow_html=True,
    )
    sel = ", ".join(f"{t}: {MODEL_LABELS[ev['targets'][t]['selected']]}" for t in ("rating", "wait", "served"))
    if SLIDE:
        st.markdown(
            f"""<div class="bts-how" style="margin-top:12px;line-height:1.6">
            <b>Held-out test:</b> {sp['test']['rows']:,} later service periods ({sp['test']['first_date']} to {sp['test']['last_date']}),
            never used for training ({sp['train']['rows']:,}) or model choice ({sp['validation']['rows']:,}).<br>
            <b>Spreadsheet rule</b> min(meals, forecast) for meals served: {cap:.2f} meals.</div>""",
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        f"""<div class="bts-tiles" style="grid-template-columns:1.25fr 1fr 1fr;margin-top:12px">
        <div class="bts-tile"><div class="k">Chronological split by date</div>
          <div class="t" style="font-size:15px;line-height:1.55">{ev['rows_total']:,} simulated service periods, 4 sites<br>
          Train {sp['train']['rows']:,} rows · {sp['train']['first_date']} → {sp['train']['last_date']}<br>
          Validation {sp['validation']['rows']:,} rows · {sp['validation']['first_date']} → {sp['validation']['last_date']}<br>
          <b>Test (held out) {sp['test']['rows']:,} rows</b> · {sp['test']['first_date']} → {sp['test']['last_date']}</div></div>
        <div class="bts-tile"><div class="k">How models were chosen</div>
          <div class="t" style="font-size:15px;line-height:1.55">On validation MAE, before the test set was scored.
          Simpler model kept if within 2% of the best.<br><b>Deployed:</b> {sel}</div></div>
        <div class="bts-tile"><div class="k">Spreadsheet baseline</div>
          <div class="t" style="font-size:15px;line-height:1.55">Capacity rule min(meals, forecast) for meals served:
          <b>{cap:.2f} meals</b> test MAE, vs {ev['targets']['served']['test']['random_forest']['mae']:.2f} for Random Forest.</div></div>
        </div>""",
        unsafe_allow_html=True,
    )


if view != "simulator" or SLIDE:
    # Presentation views: inputs live on the Simulator view, so the sidebar is hidden here.
    st.markdown(
        '<style>section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],'
        ' [data-testid="stExpandSidebarButton"] { display:none !important; }</style>',
        unsafe_allow_html=True,
    )

header()
if view == "simulator":
    simulator_view()
elif view == "results":
    results_view()
else:
    evaluation_view()
