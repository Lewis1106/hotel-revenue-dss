
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "ui"
OUT.mkdir(parents=True, exist_ok=True)

# Load the same saved model used by the Dashboard.
bundle = joblib.load(
    ROOT / "models" / "cancellation_model_wk11.pkl"
)

model = bundle["model"]
features = bundle["features"]

# Dashboard baseline inputs: Resort Hotel.
baseline = {
    "lead_time": 90,
    "adr": 100.0,
    "adults": 2,
    "children": 0,
    "previous_cancellations": 0,
    "is_repeated_guest": 0,
    "total_special_requests": 0,
    "total_nights": 3,
    "hotel_id": 1,
    "segment_code": "Online TA",
    "channel_code": "TA/TO",
    "deposit_type_code": "No Deposit",
}

# Values observed in Dashboard screenshots.
cases = [
    ("Baseline", 100.0, 22.5),
    ("Normal ADR", 150.0, 23.4),
    ("Minimum ADR", 10.0, 25.8),
    ("Maximum ADR", 600.0, 67.6),
]

results = []

for name, adr, displayed in cases:
    inputs = baseline.copy()
    inputs["adr"] = adr

    row = pd.DataFrame([inputs])[features]

    probability = float(
        model.predict_proba(row)[0, 1]
    )

    calculated_pct = probability * 100
    rounded_pct = round(calculated_pct, 1)

    results.append({
        "Scenario": name,
        "ADR": adr,
        "Dashboard_Percent": displayed,
        "Model_Percent_Full": calculated_pct,
        "Model_Percent_Rounded": rounded_pct,
        "Match": abs(rounded_pct - displayed) < 0.01
    })

results = pd.DataFrame(results)

# Use unrounded model outputs for difference calculations.
baseline_probability = (
    results.loc[
        results["Scenario"] == "Baseline",
        "Model_Percent_Full"
    ].iloc[0]
)

results["Change_From_Baseline_pp"] = (
    results["Model_Percent_Full"] - baseline_probability
)

results["Rounded_Change_pp"] = (
    results["Change_From_Baseline_pp"].round(1)
)

results.to_csv(
    OUT / "T-009_model_reconciliation.csv",
    index=False
)

print("\n=== T-009 MODEL RECONCILIATION ===")
print(results.round(4).to_string(index=False))

print("\nMatched scenarios:",
      int(results["Match"].sum()),
      "/", len(results))

print("\nOverall result:",
      "PASS" if results["Match"].all()
      else "FAIL - investigate mismatches")

print("\nEvidence saved:", OUT)
