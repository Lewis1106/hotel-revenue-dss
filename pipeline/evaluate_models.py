"""
Week 11 — Model evaluation, baseline comparison, error analysis, and improvement.

Design (applies to both KPIs):
  * Chronological 3-way split: train 60% / validation 20% / test 20%, ordered by the
    stay/arrival date. Development and improvement selection use train+validation only.
    The test set is scored ONCE at the end. This matches how the tool is used — predict
    a future date from past data — and keeps model development separate from final eval.
  * Leakage check: predictors are limited to fields known when the decision is made.
    Cancellation uses only booking-creation attributes (no reservation_status, assigned
    room, or booking_changes). Occupancy uses only the calendar position of a future night.

Outputs: prints a report and writes evaluation_results.json for the write-up, and saves
the retained (final) models as cancellation_model.pkl / occupancy_model.pkl.
"""
import sqlite3, json
from pathlib import Path
import numpy as np, pandas as pd, joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, r2_score, mean_absolute_error, mean_squared_error)

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "final" / "hotel_dss.db"
SEED = 42
R = {}

con = sqlite3.connect(DB)
bk = pd.read_sql_query("SELECT * FROM fact_booking", con)
daily = pd.read_sql_query("SELECT * FROM fact_daily_stay", con)
dd = pd.read_sql_query("SELECT * FROM dim_date", con)
con.close()


def split3(df, order_col):
    df = df.sort_values(order_col).reset_index(drop=True)
    n = len(df); a, b = int(n*0.6), int(n*0.8)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def bundle(pipe, feats, task, Xtr):
    pre = pipe.named_steps["preprocessor"]; est = pipe.named_steps["estimator"]
    names = [c.split("__", 1)[1] if "__" in c else c for c in pre.get_feature_names_out()]
    # tree model for SHAP: unwrap calibration if present
    tree = est
    if hasattr(est, "calibrated_classifiers_"):
        tree = est.calibrated_classifiers_[0].estimator
    return {"model": pipe, "features": feats, "preprocessor": pre, "tree_model": tree,
            "feature_names_out": names, "task": task,
            "background": pre.transform(Xtr.sample(min(500, len(Xtr)), random_state=SEED))}


# ===================================================================
# KPI 1 — CANCELLATION PROBABILITY (classification)
# ===================================================================
num1 = ["lead_time","adr","adults","children","previous_cancellations",
        "is_repeated_guest","total_special_requests","total_nights"]
cat1 = ["hotel_id","segment_code","channel_code","deposit_type_code"]
feat1 = num1 + cat1
tr, va, te = split3(bk, "arrival_date_id")
Xtr, ytr = tr[feat1], tr["is_canceled"]; Xva, yva = va[feat1], va["is_canceled"]; Xte, yte = te[feat1], te["is_canceled"]

def pre1():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num1),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat1)])

# --- original model (Week 10 config) ---
orig = Pipeline([("preprocessor", pre1()),
                 ("estimator", GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                          learning_rate=0.1, random_state=SEED))])
orig.fit(Xtr, ytr)
pv = orig.predict_proba(Xva)[:, 1]
orig_val = {"AUC": roc_auc_score(yva, pv), "PR_AUC": average_precision_score(yva, pv),
            "Brier": brier_score_loss(yva, pv)}

# --- improvement: more trees + depth, then isotonic calibration (better Brier/probabilities) ---
imp_base = Pipeline([("preprocessor", pre1()),
                     ("estimator", GradientBoostingClassifier(n_estimators=400, max_depth=4,
                                                             learning_rate=0.05, random_state=SEED))])
imp_base.fit(Xtr, ytr)
# calibrate on validation (prefit)
cal = CalibratedClassifierCV(FrozenEstimator(imp_base), method="isotonic")
cal.fit(Xva, yva)
pv2 = cal.predict_proba(Xva)[:, 1]
imp_val = {"AUC": roc_auc_score(yva, pv2), "PR_AUC": average_precision_score(yva, pv2),
           "Brier": brier_score_loss(yva, pv2)}
# NOTE calibrated-on-val Brier is optimistic; decide on AUC/PR-AUC (discrimination) which is honest on val
keep_improved = imp_val["AUC"] >= orig_val["AUC"]

print("KPI1 validation — original:", {k: round(v,4) for k,v in orig_val.items()})
print("KPI1 validation — improved:", {k: round(v,4) for k,v in imp_val.items()})
print("KPI1 retain improved?", keep_improved)

# --- FINAL model: refit retained config on train+val, score ONCE on test ---
Xtrv = pd.concat([Xtr, Xva]); ytrv = pd.concat([ytr, yva])
if keep_improved:
    final1 = Pipeline([("preprocessor", pre1()),
                       ("estimator", GradientBoostingClassifier(n_estimators=400, max_depth=4,
                                                               learning_rate=0.05, random_state=SEED))])
else:
    final1 = Pipeline([("preprocessor", pre1()),
                       ("estimator", GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                               learning_rate=0.1, random_state=SEED))])
final1.fit(Xtrv, ytrv)
pt = final1.predict_proba(Xte)[:, 1]
model1_test = {"AUC": roc_auc_score(yte, pt), "PR_AUC": average_precision_score(yte, pt),
               "Brier": brier_score_loss(yte, pt), "LogLoss": log_loss(yte, pt)}

# baselines on test: (1) constant base rate, (2) simple rule: non-refundable deposit -> high risk
base_rate = float(ytrv.mean())
p_const = np.full(len(yte), base_rate)
rule = (Xte["deposit_type_code"] == "Non Refund").astype(float) * 0.9 + 0.1  # crude single-rule
base1 = {"BaseRate_AUC": 0.5, "BaseRate_Brier": brier_score_loss(yte, p_const),
         "Rule_AUC": roc_auc_score(yte, rule), "Rule_Brier": brier_score_loss(yte, rule)}

# error analysis: AUC/accuracy by lead-time bucket and by segment
te_err = te.copy(); te_err["p"] = pt
te_err["lead_bucket"] = pd.cut(te_err["lead_time"], [0,30,90,180,400,9999],
                               labels=["0-30","31-90","91-180","181-400","400+"], include_lowest=True)
by_lead = {}
for g, grp in te_err.groupby("lead_bucket", observed=True):
    if grp["is_canceled"].nunique() > 1:
        by_lead[str(g)] = {"n": int(len(grp)), "AUC": round(roc_auc_score(grp["is_canceled"], grp["p"]),3),
                           "cancel_rate": round(grp["is_canceled"].mean(),3)}
by_seg = {}
for g, grp in te_err.groupby("segment_code", observed=True):
    if grp["is_canceled"].nunique() > 1 and len(grp) > 50:
        by_seg[str(g)] = {"n": int(len(grp)), "AUC": round(roc_auc_score(grp["is_canceled"], grp["p"]),3),
                          "cancel_rate": round(grp["is_canceled"].mean(),3)}

joblib.dump(bundle(final1, feat1, "classification", Xtrv), ROOT / "models" / "cancellation_model.pkl")
R["kpi1"] = {"split": {"train": len(tr), "val": len(va), "test": len(te)},
             "orig_val": orig_val, "imp_val": imp_val, "retained": "improved" if keep_improved else "original",
             "model_test": model1_test, "baselines_test": base1,
             "error_by_lead": by_lead, "error_by_segment": by_seg, "base_rate": base_rate}

# ===================================================================
# KPI 2 — OCCUPANCY RATE (regression)
# ===================================================================
occ = daily.merge(dd, left_on="stay_date_id", right_on="date_id", how="left")
occ["occupancy_rate"] = occ["occupied_rooms"] / occ["capacity_rooms"]
num2 = ["month","week_number","day_of_month","is_weekend","year"]
cat2 = ["hotel_id","season"]
feat2 = num2 + cat2
tr2, va2, te2 = split3(occ, "stay_date_id")
X2tr, y2tr = tr2[feat2], tr2["occupancy_rate"]; X2va, y2va = va2[feat2], va2["occupancy_rate"]; X2te, y2te = te2[feat2], te2["occupancy_rate"]

def pre2(feats_num, feats_cat):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), feats_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), feats_cat)])

orig2 = Pipeline([("preprocessor", pre2(num2, cat2)),
                  ("estimator", GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                         learning_rate=0.05, random_state=SEED))])
orig2.fit(X2tr, y2tr)
pv = orig2.predict(X2va)
orig2_val = {"R2": r2_score(y2va, pv), "MAE": mean_absolute_error(y2va, pv),
             "RMSE": mean_squared_error(y2va, pv)**0.5}

# improvement: add cyclical month features (captures the Dec->Jan wrap the raw month number misses)
def add_cyc(df):
    d = df.copy(); d["month_sin"] = np.sin(2*np.pi*d["month"]/12); d["month_cos"] = np.cos(2*np.pi*d["month"]/12)
    return d
num2b = num2 + ["month_sin","month_cos"]
feat2b = num2b + cat2
imp2 = Pipeline([("preprocessor", pre2(num2b, cat2)),
                 ("estimator", GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                                        learning_rate=0.05, random_state=SEED))])
imp2.fit(add_cyc(X2tr), y2tr)
pv2 = imp2.predict(add_cyc(X2va))
imp2_val = {"R2": r2_score(y2va, pv2), "MAE": mean_absolute_error(y2va, pv2),
            "RMSE": mean_squared_error(y2va, pv2)**0.5}
keep2 = imp2_val["R2"] >= orig2_val["R2"]
print("KPI2 validation — original:", {k: round(v,4) for k,v in orig2_val.items()})
print("KPI2 validation — improved:", {k: round(v,4) for k,v in imp2_val.items()})
print("KPI2 retain improved?", keep2)

X2trv = pd.concat([X2tr, X2va]); y2trv = pd.concat([y2tr, y2va])
if keep2:
    final2 = Pipeline([("preprocessor", pre2(num2b, cat2)),
                       ("estimator", GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                                              learning_rate=0.05, random_state=SEED))])
    final2.fit(add_cyc(X2trv), y2trv)
    pt2 = final2.predict(add_cyc(X2te)); used_feats = feat2b
    # wrap so the app can call predict on raw features: store a flag
    final_feats = feat2b; cyc = True
else:
    final2 = orig2.fit(X2trv, y2trv); pt2 = final2.predict(X2te); final_feats = feat2; cyc = False

model2_test = {"R2": r2_score(y2te, pt2), "MAE": mean_absolute_error(y2te, pt2),
               "RMSE": mean_squared_error(y2te, pt2)**0.5}
# baselines: (1) global train mean, (2) month-average (seasonal naive)
gmean = float(y2trv.mean())
base_const = {"R2": r2_score(y2te, np.full(len(y2te), gmean)),
              "MAE": mean_absolute_error(y2te, np.full(len(y2te), gmean))}
month_means = tr2.groupby("month")["occupancy_rate"].mean()
pm = te2["month"].map(month_means).fillna(gmean).values
base_month = {"R2": r2_score(y2te, pm), "MAE": mean_absolute_error(y2te, pm)}

# error by season
te2e = te2.copy(); te2e["p"] = pt2; te2e["abs_err"] = (te2e["occupancy_rate"] - te2e["p"]).abs()
by_season = {str(g): {"n": int(len(grp)), "MAE": round(grp["abs_err"].mean(),3)}
             for g, grp in te2e.groupby("season", observed=True)}

# save final occupancy bundle (note cyc flag so the app adds the cyclical features)
b2 = bundle(final2, final_feats, "regression",
            add_cyc(X2trv) if cyc else X2trv)
b2["cyclical_month"] = cyc
b2["raw_features"] = feat2  # the inputs the app collects before adding cyclical ones
b2["baseline_mean"] = gmean
joblib.dump(b2, ROOT / "models" / "occupancy_model.pkl")

R["kpi2"] = {"split": {"train": len(tr2), "val": len(va2), "test": len(te2)},
             "orig_val": orig2_val, "imp_val": imp2_val, "retained": "improved" if keep2 else "original",
             "model_test": model2_test, "baseline_const_test": base_const, "baseline_month_test": base_month,
             "error_by_season": by_season}

json.dump(R, open(ROOT / "models" / "evaluation_results.json", "w"), indent=2, default=float)
print("\nFINAL TEST — KPI1:", {k: round(v,4) for k,v in model1_test.items()})
print("FINAL TEST — KPI2:", {k: round(v,4) for k,v in model2_test.items()})
print("saved models + evaluation_results.json")
