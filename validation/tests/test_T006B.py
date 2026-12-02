
from pathlib import Path
import runpy
import pandas as pd
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

# WARNING:
# This reruns the original training script, which may
# overwrite model artifacts. Use a backup project copy.
v = runpy.run_path(str(ROOT / "pipeline" / "train_models_wk11.py"))

validation = v["va1"].copy()
model = v["clf"]
features = v["feat1"]

test_start = pd.Timestamp("2017-05-05")

status_dates = pd.to_datetime(
    validation["status_date_id"].astype(str),
    format="%Y%m%d"
)

safe_mask = status_dates < test_start

def evaluate(df, name):
    actual = df["is_canceled"].astype(int)
    predicted = model.predict_proba(
        df[features]
    )[:, 1]

    return {
        "Evaluation": name,
        "Records": len(df),
        "ROC_AUC": roc_auc_score(
            actual, predicted
        ),
        "Brier_Score": brier_score_loss(
            actual, predicted
        )
    }

results = pd.DataFrame([
    evaluate(validation, "Original Validation"),
    evaluate(
        validation.loc[safe_mask],
        "Time-Safe Validation"
    )
])

results.to_csv(
    OUT / "T-006B_comparison.csv",
    index=False
)

print("\n=== T-006B TIME-SAFE COMPARISON ===")
print(results.round(4).to_string(index=False))

print(
    "\nExcluded unresolved labels:",
    int((~safe_mask).sum())
)
