
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

# Reproduce the original Week 11 training and test split.
# Note: This reruns training and may overwrite Week 11 model files.
model_vars = runpy.run_path(str(ROOT / "pipeline" / "train_models_wk11.py"))

test = model_vars["te1"]
train = model_vars["tr1"]
model = model_vars["clf"]
features = model_vars["feat1"]

y = test["is_canceled"].astype(int).to_numpy()
pred = model.predict_proba(test[features])[:, 1]

# Baseline: cancellation rate in training data
baseline_rate = float(train["is_canceled"].mean())
baseline = np.full(len(y), baseline_rate)

def evaluate(name, probabilities):
    return {
        "Model": name,
        "ROC_AUC": roc_auc_score(y, probabilities),
        "PR_AUC": average_precision_score(y, probabilities),
        "Brier": brier_score_loss(y, probabilities),
        "Log_Loss": log_loss(y, probabilities, labels=[0, 1])
    }

results = pd.DataFrame([
    evaluate("Historical Rate Baseline", baseline),
    evaluate("Gradient Boosting", pred)
])

results.to_csv(OUT / "T-005_metrics.csv", index=False)

predictions = pd.DataFrame({
    "booking_id": test["booking_id"].to_numpy(),
    "actual_cancellation": y,
    "predicted_probability": pred,
    "baseline_probability": baseline
})
predictions.to_csv(
    OUT / "T-005_predictions.csv", index=False
)

print("\n=== T-005 CANCELLATION VALIDATION ===")
print("Test records:", len(y))
print("Test start:", test["arrival_date_id"].min())
print("Test end:", test["arrival_date_id"].max())
print("Training baseline rate:", round(baseline_rate, 4))
print(results.round(4).to_string(index=False))

m = results.iloc[1]
b = results.iloc[0]

better = (
    m["ROC_AUC"] > b["ROC_AUC"]
    and m["PR_AUC"] > b["PR_AUC"]
    and m["Brier"] < b["Brier"]
    and m["Log_Loss"] < b["Log_Loss"]
)

print("\nBetter than baseline on all four metrics:", better)
print("Evidence saved to:", OUT)
