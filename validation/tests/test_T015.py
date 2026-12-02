
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

# Reuse the Week 11 final test evaluation.
# Run in a backed-up project; training may overwrite models.
v = runpy.run_path(str(ROOT / "pipeline" / "train_models_wk11.py"))

test = v["te2"].copy()

actual = np.asarray(v["occupancy_test_actual"])
predicted = np.asarray(v["occupancy_test_pred"])
baseline = np.asarray(v["occupancy_test_baseline"])

assert len(test) == len(actual) == len(predicted) == len(baseline)
assert np.isfinite(actual).all()
assert np.isfinite(predicted).all()
assert np.isfinite(baseline).all()
assert ((actual >= 0) & (actual <= 1)).all()

def evaluate(name, y_true, y_pred):
    return {
        "Model": name,
        "Records": len(y_true),
        "MAE_pp": mean_absolute_error(
            y_true, y_pred
        ) * 100,
        "RMSE_pp": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ) * 100,
        "R2": r2_score(y_true, y_pred)
    }

# 1. Compare model and baseline
metrics = pd.DataFrame([
    evaluate("Historical Hotel Average", actual, baseline),
    evaluate("Gradient Boosting", actual, predicted)
])

metrics.to_csv(OUT / "T-015_metrics.csv", index=False)

# 2. Save per-record prediction errors
test["actual_occupancy"] = actual
test["predicted_occupancy"] = predicted
test["baseline_occupancy"] = baseline

test["absolute_error_pp"] = (
    np.abs(actual - predicted) * 100
)

test["baseline_error_pp"] = (
    np.abs(actual - baseline) * 100
)

test["occupancy_group"] = pd.cut(
    test["actual_occupancy"],
    bins=[-0.001, 0.50, 0.80, 1.00],
    labels=["Low <=50%", "Medium 50-80%", "High >80%"]
)

test.to_csv(OUT / "T-015_predictions.csv", index=False)

# 3. Examine errors by occupancy level
groups = (
    test.groupby("occupancy_group", observed=True)
    .agg(
        Records=("absolute_error_pp", "size"),
        Model_MAE_pp=("absolute_error_pp", "mean"),
        Baseline_MAE_pp=("baseline_error_pp", "mean")
    )
    .reset_index()
)

groups.to_csv(
    OUT / "T-015_subgroup_results.csv",
    index=False
)

# 4. Check model prediction boundaries
out_of_range = int(
    ((predicted < 0) | (predicted > 1)).sum()
)

# 5. Compare evaluation periods
validation_mae_pp = float(
    mean_absolute_error(v["actual2"], v["pred2"]) * 100
)

test_mae_pp = float(
    mean_absolute_error(actual, predicted) * 100
)

# 6. Print results
print("\n=== T-015 OCCUPANCY VALIDATION ===")
print("Test records:", len(test))
print("Test period:",
      test["stay_date_id"].min(),
      "to",
      test["stay_date_id"].max())

print("\nMODEL VS BASELINE")
print(metrics.round(4).to_string(index=False))

print("\nERROR BY OCCUPANCY LEVEL")
print(groups.round(4).to_string(index=False))

print("\nTEMPORAL PERFORMANCE")
print("Validation MAE (pp):", round(validation_mae_pp, 4))
print("Final Test MAE (pp):", round(test_mae_pp, 4))
print("Change (pp):",
      round(test_mae_pp - validation_mae_pp, 4))

print("\nPredictions outside 0-100%:", out_of_range)

better = (
    metrics.iloc[1]["MAE_pp"] < metrics.iloc[0]["MAE_pp"]
    and metrics.iloc[1]["RMSE_pp"] < metrics.iloc[0]["RMSE_pp"]
)

print("\nBetter than baseline on MAE and RMSE:", better)
print("Evidence saved:", OUT)
