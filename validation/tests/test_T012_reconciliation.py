
from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "reports"
OUT.mkdir(parents=True, exist_ok=True)

# Use the same saved cancellation model as the app.
bundle = joblib.load(
    ROOT / "models" / "cancellation_model.pkl"
)
model = bundle["model"]
features = bundle["features"]

with sqlite3.connect(DB) as con:
    bookings = pd.read_sql_query(
        "SELECT * FROM fact_booking", con
    )
    hotels = pd.read_sql_query(
        "SELECT * FROM dim_hotel", con
    )
    daily = pd.read_sql_query(
        "SELECT * FROM fact_daily_stay", con
    )

# Independently reconstruct booking coverage dates.
bookings["arrival_date"] = pd.to_datetime(
    bookings["arrival_date_id"].astype(str),
    format="%Y%m%d"
)

bookings["checkout_date"] = (
    bookings["arrival_date"] +
    pd.to_timedelta(bookings["total_nights"], unit="D")
)

# Predict cancellation probabilities once.
bookings["p_cancel"] = model.predict_proba(
    bookings[features]
)[:, 1]

daily["stay_date"] = pd.to_datetime(
    daily["stay_date_id"].astype(str),
    format="%Y%m%d"
)

# Select 5 nights for each hotel, spread across dates.
samples = []

for hotel_id in sorted(hotels["hotel_id"].unique()):
    hotel_days = daily[
        daily["hotel_id"] == hotel_id
    ].sort_values("stay_date")

    positions = np.linspace(
        0, len(hotel_days) - 1, 5, dtype=int
    )

    samples.append(hotel_days.iloc[positions])

samples = pd.concat(samples, ignore_index=True)

results = []

for _, night in samples.iterrows():
    hotel_id = int(night["hotel_id"])
    stay_date = night["stay_date"]

    covered = bookings[
        (bookings["hotel_id"] == hotel_id)
        & (bookings["arrival_date"] <= stay_date)
        & (bookings["checkout_date"] > stay_date)
    ]

    expected_non_cancelled = float(
        (1.0 - covered["p_cancel"]).sum()
    )

    capacity = int(night["capacity_rooms"])

    expected_occupancy_pct = (
        expected_non_cancelled / capacity * 100
    )

    # Actual occupancy for context only.
    actual_occupancy_pct = (
        float(night["occupied_rooms"]) /
        capacity * 100
    )

    results.append({
        "hotel_id": hotel_id,
        "stay_date": stay_date.strftime("%Y-%m-%d"),
        "bookings_covering_date": len(covered),
        "capacity_rooms": capacity,
        "expected_non_cancelled": expected_non_cancelled,
        "expected_occupancy_pct": expected_occupancy_pct,
        "actual_occupancy_pct": actual_occupancy_pct,
        "no_show_adjustment_included": False
    })

results = pd.DataFrame(results)

results.to_csv(
    OUT / "T-012_dashboard_model_reconciliation.csv",
    index=False
)

print("\n=== T-012 NIGHTLY RECONCILIATION ===")
print("Sampled hotel-nights:", len(results))
print(results.round(3).to_string(index=False))

print("\nAll predictions in [0,1]:",
      bookings["p_cancel"].between(0, 1).all())

print("All capacities positive:",
      (results["capacity_rooms"] > 0).all())

print("No-show adjustment included: False")
print("\nEvidence saved:", OUT)
