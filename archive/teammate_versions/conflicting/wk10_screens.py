"""
Predictive Modeling, Explainability, and What-If Analysis  (Week 11 revision).

Week 11 additions over Week 10:
  - plain-language model performance + limitations panel (from the evaluation),
  - each predictor labeled changeable (the user can set it) vs fixed/external,
  - input checks, plausible ranges, and a month-season consistency constraint,
  - baseline vs scenario shown side by side (inputs, predictions, difference),
  - updated auto-summary covering the comparison, trade-offs, and limitations.

Models are trained in evaluate_models.py (Gradient Boosting + SHAP TreeExplainer).
The occupancy model adds cyclical month features; bundle['cyclical_month'] tells the
app to add them before prediction and explanation.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

FRIENDLY = {"month_sin": "month (seasonal cycle)", "month_cos": "month (seasonal cycle)",
            "is_weekend": "weekend", "adr": "ADR (price)", "lead_time": "lead time",
            "total_nights": "nights", "previous_cancellations": "previous cancellations",
            "is_repeated_guest": "repeat guest", "total_special_requests": "special requests",
            "day_of_month": "day of month", "week_number": "week number", "hotel_id": "hotel"}
def _friendly(name):
    for k, v in FRIENDLY.items():
        if name == k: return v
        if name.startswith(k + "_"): return v + ": " + name[len(k)+1:]
    return name.replace("_", " ")


# --------------------------------------------------------------------------
# Loading, cyclical features, SHAP helpers
# --------------------------------------------------------------------------
@st.cache_resource
def load_wk10_models():
    return (joblib.load(BASE_DIR / "cancellation_model.pkl"),
            joblib.load(BASE_DIR / "occupancy_model.pkl"))


@st.cache_data
def load_eval():
    p = BASE_DIR / "evaluation_results.json"
    return json.load(open(p)) if p.exists() else {}


def _add_cyc(df):
    d = df.copy()
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    return d


def _prep(bundle, row_df):
    if bundle.get("cyclical_month"):
        row_df = _add_cyc(row_df)
    return row_df


def _transform(bundle, row_df):
    Xt = bundle["preprocessor"].transform(_prep(bundle, row_df))
    return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)


def _shap_values(bundle, Xt):
    expl = shap.TreeExplainer(bundle["tree_model"])
    sv = np.array(expl.shap_values(Xt))
    if sv.ndim == 3:
        sv = sv[..., 1] if sv.shape[-1] > 1 else sv[..., 0]
    ev = np.atleast_1d(expl.expected_value)
    ev = float(ev[-1]) if ev.size > 1 else float(ev[0])
    return sv, ev


def predict(bundle, row_df):
    r = _prep(bundle, row_df)
    if bundle["task"] == "classification":
        return float(bundle["model"].predict_proba(r)[:, 1][0])
    return float(bundle["model"].predict(r)[0])


@st.cache_data
def global_importance(_bundle, X_sample, key):
    Xt = _transform(_bundle, X_sample)
    sv, _ = _shap_values(_bundle, Xt)
    imp = np.abs(sv).mean(axis=0)
    df = pd.DataFrame({"feature": [_friendly(n) for n in _bundle["feature_names_out"]], "importance": imp})
    return df.groupby("feature", as_index=False)["importance"].sum().sort_values("importance", ascending=False).head(10)


def local_contributions(bundle, row_df):
    Xt = _transform(bundle, row_df)
    sv, ev = _shap_values(bundle, Xt)
    sv = np.asarray(sv).reshape(-1)
    out = pd.DataFrame({"feature": [_friendly(n) for n in bundle["feature_names_out"]], "contribution": sv})
    out = out.groupby("feature", as_index=False)["contribution"].sum()
    out["abs"] = out["contribution"].abs()
    return out.sort_values("abs", ascending=False).head(8), ev


def fmt(bundle, v):
    return f"{v:.1%}" if bundle["task"] == "classification" else f"{v*100:.1f}%"


# --------------------------------------------------------------------------
# KPI text and predictor roles (changeable vs fixed/external)
# --------------------------------------------------------------------------
KPI1_WHY = ("**What it measures.** The probability that a single reservation is cancelled "
            "before arrival.\n\n**Why it matters.** Cancellations are the core uncertainty "
            "behind overbooking. A reliable per-booking probability lets the hotel sell "
            "slightly above capacity without walking guests.")
KPI2_WHY = ("**What it measures.** The expected share of rooms occupied on a future "
            "stay-date (0–100%).\n\n**Why it matters.** Expected occupancy is the demand "
            "signal behind pricing and how aggressively to overbook.")

# role of each predictor the user sees: "change" (user/booking can influence) or "fixed"
CANCEL_ROLES = {
    "lead_time": "change", "adr": "change", "total_nights": "change",
    "segment_code": "change", "channel_code": "change", "deposit_type_code": "change",
    "adults": "change", "children": "change", "total_special_requests": "change",
    "previous_cancellations": "fixed", "is_repeated_guest": "fixed", "hotel_id": "fixed",
}
OCC_ROLES = {"month": "fixed", "season": "fixed", "week_number": "fixed",
             "day_of_month": "fixed", "is_weekend": "fixed", "year": "fixed", "hotel_id": "fixed"}

SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
                   5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn",
                   10: "Autumn", 11: "Autumn"}


# --------------------------------------------------------------------------
# Input validation (ranges + cross-variable constraints)
# --------------------------------------------------------------------------
def validate_cancel(row):
    msgs = []
    r = row.iloc[0]
    if not (0 <= r["lead_time"] <= 700):
        msgs.append("Lead time outside the model's seen range (0–700 days); treat the result with caution.")
    if not (20 <= r["adr"] <= 500):
        msgs.append("ADR is outside the typical $20–$500 range; the prediction extrapolates beyond the data.")
    if r["adults"] + r["children"] < 1:
        msgs.append("At least one guest is required; set adults to 1 or more.")
    if r["total_nights"] < 1:
        msgs.append("Total nights must be at least 1.")
    return msgs


def validate_occ(row):
    msgs = []
    r = row.iloc[0]
    expected = SEASON_OF_MONTH[int(r["month"])]
    if r["season"] != expected:
        msgs.append(f"Month {int(r['month'])} usually falls in **{expected}**, not {r['season']}. "
                    "Month and season should agree; the result uses what you set but may be unrealistic.")
    if not (1 <= r["week_number"] <= 53):
        msgs.append("Week number should be between 1 and 53.")
    return msgs


# --------------------------------------------------------------------------
# What-if input panels
# --------------------------------------------------------------------------
def _role_tag(role):
    return " 🟢" if role == "change" else " ⚪"


def cancel_inputs(bookings, defaults):
    seg = sorted(bookings["segment_code"].dropna().unique())
    chan = sorted(bookings["channel_code"].dropna().unique())
    dep = sorted(bookings["deposit_type_code"].dropna().unique())
    st.caption("🟢 = you can change this · ⚪ = fixed booking/guest characteristic")
    c1, c2, c3 = st.columns(3)
    with c1:
        lead = st.slider("Lead time (days)" + _role_tag("change"), 0, 700, defaults["lead_time"], 5)
        adr = st.number_input("ADR — price ($)" + _role_tag("change"), 10.0, 1000.0, float(defaults["adr"]), 5.0)
        nights = st.slider("Total nights" + _role_tag("change"), 1, 30, defaults["total_nights"])
    with c2:
        segment = st.selectbox("Market segment" + _role_tag("change"), seg, index=seg.index(defaults["segment_code"]))
        channel = st.selectbox("Booking channel" + _role_tag("change"), chan, index=chan.index(defaults["channel_code"]))
        deposit = st.selectbox("Deposit type" + _role_tag("change"), dep, index=dep.index(defaults["deposit_type_code"]))
    with c3:
        adults = st.slider("Adults" + _role_tag("change"), 1, 4, defaults["adults"])
        children = st.slider("Children" + _role_tag("change"), 0, 3, defaults["children"])
        prev = st.slider("Previous cancellations" + _role_tag("fixed"), 0, 10, defaults["previous_cancellations"])
        repeat = st.selectbox("Repeat guest?" + _role_tag("fixed"), [0, 1], index=defaults["is_repeated_guest"],
                              format_func=lambda x: "Yes" if x else "No")
        special = st.slider("Special requests" + _role_tag("change"), 0, 5, defaults["total_special_requests"])
    return pd.DataFrame([{"lead_time": lead, "adr": adr, "adults": adults, "children": children,
                          "previous_cancellations": prev, "is_repeated_guest": repeat,
                          "total_special_requests": special, "total_nights": nights,
                          "hotel_id": defaults["hotel_id"], "segment_code": segment,
                          "channel_code": channel, "deposit_type_code": deposit}])


def occ_inputs(defaults):
    seasons = ["Winter", "Spring", "Summer", "Autumn"]
    st.caption("⚪ = external calendar conditions (not something the manager sets)")
    c1, c2, c3 = st.columns(3)
    with c1:
        month = st.slider("Month (1–12) ⚪", 1, 12, defaults["month"])
        season = st.selectbox("Season ⚪", seasons, index=seasons.index(defaults["season"]))
    with c2:
        weekend = st.selectbox("Weekend night? ⚪", [0, 1], index=defaults["is_weekend"],
                               format_func=lambda x: "Yes" if x else "No")
        week = st.slider("Week number ⚪", 1, 53, defaults["week_number"])
    with c3:
        dom = st.slider("Day of month ⚪", 1, 31, defaults["day_of_month"])
        year = st.selectbox("Year ⚪", [2015, 2016, 2017], index=[2015, 2016, 2017].index(defaults["year"]))
    return pd.DataFrame([{"month": month, "week_number": week, "day_of_month": dom,
                          "is_weekend": weekend, "year": year, "hotel_id": defaults["hotel_id"],
                          "season": season}])


# --------------------------------------------------------------------------
# Side-by-side comparison + auto-summary
# --------------------------------------------------------------------------
def side_by_side(bundle, baseline_row, scenario_row, baseline_pred, scenario_pred):
    cols = [c for c in scenario_row.columns]
    rows = []
    for c in cols:
        b, s = baseline_row.iloc[0][c], scenario_row.iloc[0][c]
        rows.append({"Input": c, "Baseline": b, "Scenario": s, "Changed": "←" if b != s else ""})
    tbl = pd.DataFrame(rows)
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    d = scenario_pred - baseline_pred
    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline prediction", fmt(bundle, baseline_pred))
    m2.metric("Scenario prediction", fmt(bundle, scenario_pred), delta=f"{d*100:+.1f} pts")
    m3.metric("Difference", f"{d*100:+.1f} pts")


def auto_summary(bundle, kpi_name, baseline_row, scenario_row, baseline_pred, scenario_pred, top_local):
    change = scenario_pred - baseline_pred
    direction = "no change" if abs(change) < 1e-6 else ("higher" if change > 0 else "lower")
    changed = [c for c in scenario_row.columns if baseline_row.iloc[0][c] != scenario_row.iloc[0][c]]
    changed_txt = ", ".join(f"{c}: {baseline_row.iloc[0][c]} → {scenario_row.iloc[0][c]}" for c in changed) or "none"
    drivers = ", ".join(f"{r.feature} ({'+' if r.contribution >= 0 else ''}{r.contribution:.3f})"
                        for _, r in top_local.head(3).iterrows())
    unit = "percentage points" if bundle["task"] == "classification" else "occupancy points"
    trade = ("Pushing cancellation risk down (e.g., requiring a deposit) can reduce bookings or guest "
             "convenience, so the manager weighs fewer cancellations against possible lost demand."
             if bundle["task"] == "classification" else
             "Acting on higher predicted occupancy (raising rates, overbooking more) risks walked guests "
             "if demand is softer than predicted, so the manager weighs extra revenue against walk risk.")
    return "\n\n".join([
        f"**What changed:** {changed_txt}.",
        f"**Baseline {kpi_name}:** {fmt(bundle, baseline_pred)}.  **Scenario:** {fmt(bundle, scenario_pred)} "
        f"({direction}" + (f", {abs(change)*100:.1f} {unit} vs. baseline)." if direction != "no change" else ")."),
        f"**Main drivers of this prediction:** {drivers}.",
        f"**Trade-off to consider.** {trade}",
        "**Limitations.** This is a model-based scenario from historical synthetic data, not a guaranteed "
        "outcome. The contributions show association, not cause and effect: they describe how the model "
        "responds to the inputs, not what would happen if the hotel actually changed them.",
    ])


def contribution_chart(df, title):
    d = df.sort_values("contribution")
    fig = px.bar(d, x="contribution", y="feature", orientation="h", title=title,
                 color="contribution", color_continuous_scale=["#c0392b", "#dddddd", "#1f6f3f"],
                 labels={"contribution": "Push on the prediction", "feature": ""})
    fig.update_layout(coloraxis_showscale=False, height=330, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------
# Main screen
# --------------------------------------------------------------------------
def show_predictive_screen(bookings, hotel_id):
    st.header("Predictive Models & What-If Analysis")
    st.caption("Two KPIs, each with an evaluated predictive model, SHAP explanations, and an interactive what-if.")
    st.info("Results are model-based scenarios from historical synthetic data. "
            "Predictor contributions show association, not causation.")

    cancel_b, occ_b = load_wk10_models()
    ev = load_eval()

    kpi = st.radio("Choose a KPI", ["KPI 1 — Cancellation Probability",
                                    "KPI 2 — Expected Occupancy Rate"], horizontal=True)
    is_cancel = kpi.startswith("KPI 1")
    bundle = cancel_b if is_cancel else occ_b
    kpi_name = "cancellation probability" if is_cancel else "occupancy rate"
    ek = ev.get("kpi1" if is_cancel else "kpi2", {})

    # 1. KPI + model card
    st.subheader("1. The KPI and the model")
    st.markdown(KPI1_WHY if is_cancel else KPI2_WHY)

    # 2. Plain-language performance & limitations (from evaluation)
    st.subheader("2. How good is this model? (plain language)")
    if is_cancel and ek:
        mt, bl = ek["model_test"], ek["baselines_test"]
        st.markdown(
            f"- On a held-out **future** set of {ek['split']['test']:,} bookings the model ranks a random "
            f"cancelling booking above a non-cancelling one about **{mt['AUC']*100:.0f}% of the time** (AUC "
            f"{mt['AUC']:.2f}).\n"
            f"- That is well above a simple rule based only on deposit type (AUC {bl['Rule_AUC']:.2f}) and a "
            f"no-information baseline (AUC 0.50).\n"
            f"- Its probability error (Brier {mt['Brier']:.2f}) is about half the base-rate baseline "
            f"({bl['BaseRate_Brier']:.2f}), so the probabilities are usable, not just the ranking.")
        st.warning("Where it is weaker: accuracy drops for **long lead times** and for **Groups and Online-TA** "
                   "bookings, which are the hardest to predict. Treat those predictions as rougher guidance.")
    elif ek:
        mt, bm = ek["model_test"], ek["baseline_month_test"]
        st.markdown(
            f"- On held-out **future** nights the model is off by about **{mt['MAE']*100:.0f} occupancy points** "
            f"on average (MAE {mt['MAE']:.2f}), better than a seasonal month-average baseline "
            f"(MAE {bm['MAE']:.2f}).\n"
            f"- It explains the seasonal shape of demand well within the observed period (validation R² ≈ "
            f"{ek['imp_val']['R2']:.2f}) but much less on the most recent period (test R² ≈ {mt['R2']:.2f}).")
        st.warning("Where it is weaker: the model **loses accuracy on the most recent dates** (demand drifts over "
                   "time) and on **autumn/shoulder** nights near the end of the data. Use it as a seasonal guide, "
                   "not a precise forecast.")

    # 3. Overall importance (whole model)
    st.subheader("3. Overall predictor importance (whole model)")
    st.caption("Average effect size across many cases — what the model relies on in general. "
               "This is different from the single-prediction contributions in section 5.")
    if is_cancel:
        Xs = bookings[bundle["features"]].sample(min(400, len(bookings)), random_state=1)
    else:
        import sqlite3
        con = sqlite3.connect(BASE_DIR / "data" / "final" / "hotel_dss.db")
        daily = pd.read_sql_query("SELECT * FROM fact_daily_stay", con)
        dd = pd.read_sql_query("SELECT * FROM dim_date", con); con.close()
        occ = daily.merge(dd, left_on="stay_date_id", right_on="date_id")
        Xs = occ[bundle["raw_features"]].sample(min(400, len(occ)), random_state=1)
    gi = global_importance(bundle, Xs, key=kpi)
    fig = px.bar(gi.sort_values("importance"), x="importance", y="feature", orientation="h",
                 title="Overall importance (mean |SHAP|)", labels={"importance": "Mean |SHAP|", "feature": ""})
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # 4. What-if with validation + side-by-side
    st.subheader("4. What-if analysis (baseline vs. scenario)")
    st.caption("Adjust the inputs and compare the scenario with the fixed baseline, side by side.")
    if is_cancel:
        defaults = dict(lead_time=90, adr=100.0, adults=2, children=0, previous_cancellations=0,
                        is_repeated_guest=0, total_special_requests=0, total_nights=3, hotel_id=hotel_id,
                        segment_code="Online TA", channel_code="TA/TO", deposit_type_code="No Deposit")
        for k, col in [("segment_code", "segment_code"), ("channel_code", "channel_code"),
                       ("deposit_type_code", "deposit_type_code")]:
            vals = sorted(bookings[col].dropna().unique())
            if defaults[k] not in vals: defaults[k] = vals[0]
        baseline_row = pd.DataFrame([defaults])
        scenario_row = cancel_inputs(bookings, defaults)
        warnings = validate_cancel(scenario_row)
    else:
        defaults = dict(month=7, week_number=28, day_of_month=15, is_weekend=0, year=2016,
                        hotel_id=hotel_id, season="Summer")
        baseline_row = pd.DataFrame([defaults])
        scenario_row = occ_inputs(defaults)
        warnings = validate_occ(scenario_row)

    for w in warnings:
        st.warning(w)

    baseline_pred = predict(bundle, baseline_row)
    scenario_pred = predict(bundle, scenario_row)
    st.markdown("**Side-by-side comparison**")
    side_by_side(bundle, baseline_row, scenario_row, baseline_pred, scenario_pred)
    st.caption("The baseline is a fixed, typical case. An input change may or may not move the prediction.")

    # 5. Local contributions
    st.subheader("5. Why this prediction (this case only)")
    st.caption("How each input pushed the scenario prediction up (green) or down (red), relative to the "
               "model's average case. This explains one prediction, not the whole model.")
    top_local, _ = local_contributions(bundle, scenario_row)
    contribution_chart(top_local, "Predictor contributions for your scenario")
    lines = ""
    for _, r in top_local.head(3).iterrows():
        d = "raises" if r.contribution >= 0 else "lowers"
        lines += f"- **{r.feature}** {d} the predicted {kpi_name} by ~{abs(r.contribution)*100:.1f} points here.\n"
    st.markdown(lines)
    st.markdown("_Direction_ is the sign, _magnitude_ is the length. These are associations the model "
                "learned, **not** proof that changing the factor would cause the outcome.")

    # 6. Auto-generated summary
    st.subheader("6. Auto-generated scenario summary")
    st.markdown(auto_summary(bundle, kpi_name, baseline_row, scenario_row, baseline_pred, scenario_pred, top_local))
