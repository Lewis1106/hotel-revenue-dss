
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(ROOT / "models" / "occupancy_model_wk11.pkl")
model = bundle["model"]
features = bundle["features"]

# Five representative dates, with hotel held as the
# only changing input within each date pair.
dates = pd.to_datetime([
    "2016-01-15",
    "2016-04-15",
    "2016-07-15",
    "2016-10-15",
    "2017-02-15",
])

season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall"
}

rows = []

for date in dates:
    for hotel_id in [1, 2]:
        rows.append({
            "stay_date": date.date().isoformat(),
            "month": date.month,
            "week_number": int(date.isocalendar().week),
            "day_of_month": date.day,
            "is_weekend": int(date.day_of_week >= 5),
            "year": date.year,
            "hotel_id": hotel_id,
            "season": season_map[date.month]
        })

df = pd.DataFrame(rows)
df["predicted_occupancy"] = model.predict(df[features])

# The model may output proportions (0-1) or percentages
# (0-100). Do not silently assume the unit.
print("Prediction range:",
      float(df["predicted_occupancy"].min()),
      float(df["predicted_occupancy"].max()))

wide = df.pivot(
    index="stay_date",
    columns="hotel_id",
    values="predicted_occupancy"
)

wide.columns = ["resort_prediction", "city_prediction"]

wide["city_minus_resort"] = (
    wide["city_prediction"] - wide["resort_prediction"]
)

wide.to_csv(OUT / "T-016_hotel_mix_results.csv")


# T-016: Hotel mix weighting sensitivity
mix_rows = []

for resort_weight in [0.2, 0.5, 0.8]:
    city_weight = 1.0 - resort_weight

    mixed = (
        resort_weight * wide["resort_prediction"]
        + city_weight * wide["city_prediction"]
    )

    for stay_date, prediction in mixed.items():
        mix_rows.append({
            "stay_date": stay_date,
            "resort_weight": resort_weight,
            "city_weight": city_weight,
            "predicted_occupancy_pct": prediction * 100
        })

mix_results = pd.DataFrame(mix_rows)

mix_results.to_csv(
    OUT / "T-016_mix_weight_sensitivity.csv",
    index=False
)

comparison = mix_results.pivot(
    index="stay_date",
    columns="resort_weight",
    values="predicted_occupancy_pct"
)

comparison["range_pp"] = (
    comparison.max(axis=1) - comparison.min(axis=1)
)

print("\n=== HOTEL MIX WEIGHT SENSITIVITY ===")
print(comparison.round(2).to_string())

print("\nMaximum mix sensitivity (pp):",
      round(comparison["range_pp"].max(), 2))


print("\n=== T-016 HOTEL MIX SENSITIVITY ===")
print(wide.round(4).to_string())

print("\nMaximum absolute hotel difference:",
      round(wide["city_minus_resort"].abs().max(), 4))

print("\nEvidence saved:", OUT)
