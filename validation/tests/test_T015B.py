
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "predictive_models"

df = pd.read_csv(OUT / "T-015_predictions.csv")

# Select low-occupancy hotel-nights
low = df[df["actual_occupancy"] <= 0.50].copy()

# Determine whether predictions are too high or too low
low["signed_error_pp"] = (
    low["predicted_occupancy"] -
    low["actual_occupancy"]
) * 100

low["error_direction"] = np.where(
    low["signed_error_pp"] > 0,
    "Overprediction",
    np.where(
        low["signed_error_pp"] < 0,
        "Underprediction",
        "Exact"
    )
)

# Summarize errors by hotel
by_hotel = low.groupby("hotel_id").agg(
    records=("absolute_error_pp", "size"),
    mean_actual=("actual_occupancy", "mean"),
    mean_predicted=("predicted_occupancy", "mean"),
    MAE_pp=("absolute_error_pp", "mean"),
    mean_signed_error_pp=("signed_error_pp", "mean")
).reset_index()

# Summarize errors by season
by_season = low.groupby("season").agg(
    records=("absolute_error_pp", "size"),
    MAE_pp=("absolute_error_pp", "mean")
).reset_index()

# Save evidence
low.to_csv(
    OUT / "T-015B_low_occupancy_records.csv",
    index=False
)

by_hotel.to_csv(
    OUT / "T-015B_by_hotel.csv",
    index=False
)

by_season.to_csv(
    OUT / "T-015B_by_season.csv",
    index=False
)

print("\n=== T-015B LOW OCCUPANCY INVESTIGATION ===")
print("Low-occupancy records:", len(low))

print("\nPrediction directions:")
print(low["error_direction"].value_counts())

print("\nMean actual occupancy:",
      round(low["actual_occupancy"].mean() * 100, 2), "%")

print("Mean predicted occupancy:",
      round(low["predicted_occupancy"].mean() * 100, 2), "%")

print("\nERROR BY HOTEL")
print(by_hotel.round(4).to_string(index=False))

print("\nERROR BY SEASON")
print(by_season.round(4).to_string(index=False))

print("\nFIVE LARGEST ERRORS")
print(
    low.sort_values(
        "absolute_error_pp", ascending=False
    )[
        [
            "hotel_id",
            "stay_date_id",
            "actual_occupancy",
            "predicted_occupancy",
            "absolute_error_pp",
            "error_direction"
        ]
    ].head(5).round(4).to_string(index=False)
)

print("\nEvidence saved to:", OUT)
