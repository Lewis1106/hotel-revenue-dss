
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "validation" / "evidence" / "predictive_models"

df = pd.read_csv(EVIDENCE / "T-005_predictions.csv")

y = df["actual_cancellation"].astype(int)
p = df["predicted_probability"].clip(0, 1)

# Divide predictions into 10 equally sized groups.
df["decile"] = pd.qcut(
    p.rank(method="first"),
    q=10,
    labels=False
) + 1

table = df.groupby("decile").agg(
    count=("actual_cancellation", "size"),
    predicted_rate=("predicted_probability", "mean"),
    actual_rate=("actual_cancellation", "mean")
).reset_index()

table["absolute_gap"] = (
    table["predicted_rate"] - table["actual_rate"]
).abs()

ece = np.average(
    table["absolute_gap"],
    weights=table["count"]
)

table.to_csv(EVIDENCE / "T-007_calibration.csv", index=False)

plt.figure(figsize=(7, 5))
plt.plot([0, 1], [0, 1], "--", label="Perfect calibration")
plt.plot(
    table["predicted_rate"],
    table["actual_rate"],
    marker="o",
    label="Gradient Boosting"
)
plt.xlabel("Mean predicted cancellation probability")
plt.ylabel("Observed cancellation rate")
plt.title("T-006 Cancellation Model Calibration")
plt.legend()
plt.tight_layout()
plt.savefig(EVIDENCE / "T-007_calibration.png", dpi=160)

print(table.round(4).to_string(index=False))
print("\nExpected Calibration Error:", round(ece, 4))
print("Brier Score:", round(brier_score_loss(y, p), 4))
print("Max calibration gap:", round(table["absolute_gap"].max(), 4))


from pathlib import Path
import sqlite3
import pandas as pd
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(OUT / "T-005_predictions.csv")

with sqlite3.connect(DB) as con:
    columns = pd.read_sql_query(
        "PRAGMA table_info(fact_booking)", con
    )["name"].tolist()

    print("Available booking columns:", columns)

    requested = [
        "booking_id", "hotel_id",
        "lead_time", "channel_code"
    ]

    available = [c for c in requested if c in columns]

    bookings = pd.read_sql_query(
        f"SELECT {', '.join(available)} FROM fact_booking",
        con
    )

df = pred.merge(
    bookings, on="booking_id",
    how="left", validate="one_to_one"
)

assert len(df) == len(pred), "Prediction rows changed during merge"
assert df["hotel_id"].notna().all(), "Missing hotel matches"

df["lead_time_group"] = pd.cut(
    df["lead_time"],
    bins=[-1, 7, 30, 90, float("inf")],
    labels=["0-7", "8-30", "31-90", "91+"]
)

results = []

group_columns = ["hotel_id", "lead_time_group"]

if "channel_code" in df.columns:
    group_columns.append("channel_code")
else:
    print("Channel field not found; channel test remains incomplete.")

for group_col in group_columns:
    for group_name, subset in df.groupby(
        group_col, observed=True, dropna=False
    ):
        if len(subset) == 0:
            continue

        actual = subset["actual_cancellation"]
        predicted = subset["predicted_probability"]

        results.append({
            "Group_Type": group_col,
            "Group": str(group_name),
            "N": len(subset),
            "Actual_Rate": actual.mean(),
            "Predicted_Rate": predicted.mean(),
            "Calibration_Gap": abs(
                actual.mean() - predicted.mean()
            ),
            "Brier_Score": brier_score_loss(
                actual, predicted
            )
        })

results = pd.DataFrame(results)

results.to_csv(
    OUT / "T-007_subgroup_results.csv",
    index=False
)

print("\n=== T-007 SUBGROUP VALIDATION ===")
print(results.round(4).to_string(index=False))

print("\nWorst Brier Score:")
print(
    results.loc[
        results["Brier_Score"].idxmax()
    ].to_string()
)

print("\nWorst Calibration Gap:")
print(
    results.loc[
        results["Calibration_Gap"].idxmax()
    ].to_string()
)