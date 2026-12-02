
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "predictive_models"

df = pd.read_csv(OUT / "T-015_predictions.csv")

# The last observed booking arrival date
CUTOFF = 20170831

adjusted = df[
    df["stay_date_id"] <= CUTOFF
].copy()

def calculate_metrics(data, model_name, pred_col):
    actual = data["actual_occupancy"]
    predicted = data[pred_col]

    return {
        "Dataset": model_name,
        "Records": len(data),
        "MAE_pp": mean_absolute_error(
            actual, predicted
        ) * 100,
        "RMSE_pp": np.sqrt(
            mean_squared_error(actual, predicted)
        ) * 100,
        "R2": r2_score(actual, predicted)
    }

results = pd.DataFrame([
    calculate_metrics(
        df,
        "Original - Gradient Boosting",
        "predicted_occupancy"
    ),
    calculate_metrics(
        df,
        "Original - Baseline",
        "baseline_occupancy"
    ),
    calculate_metrics(
        adjusted,
        "Boundary-adjusted - Gradient Boosting",
        "predicted_occupancy"
    ),
    calculate_metrics(
        adjusted,
        "Boundary-adjusted - Baseline",
        "baseline_occupancy"
    )
])

results.to_csv(
    OUT / "T-015D_boundary_adjusted_metrics.csv",
    index=False
)

print("\n=== T-015D BOUNDARY-ADJUSTED EVALUATION ===")
print(results.round(4).to_string(index=False))

print("\nOriginal records:", len(df))
print("Adjusted records:", len(adjusted))
print("Excluded records:", len(df) - len(adjusted))

print("\nExcluded date range:")
excluded = df[df["stay_date_id"] > CUTOFF]
print(
    excluded["stay_date_id"].min(),
    "to",
    excluded["stay_date_id"].max()
)

print("\nEvidence saved.")
