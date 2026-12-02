
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    bookings = pd.read_sql_query("""
        SELECT
            booking_id,
            hotel_id,
            arrival_date_id,
            booking_date_id,
            total_nights
        FROM fact_booking
    """, con)


    stays = pd.read_sql_query("""
        SELECT
            hotel_id,
            stay_date_id,
            occupied_rooms,
            capacity_rooms
        FROM fact_daily_stay
    """, con)


bookings["arrival_date"] = pd.to_datetime(
    bookings["arrival_date_id"].astype(str),
    format="%Y%m%d"
)

bookings["booking_date"] = pd.to_datetime(
    bookings["booking_date_id"].astype(str),
    format="%Y%m%d"
)

stays["stay_date"] = pd.to_datetime(
    stays["stay_date_id"].astype(str),
    format="%Y%m%d"
)

print("\n=== T-015C DATA BOUNDARY INVESTIGATION ===")

print("Last arrival date:",
      bookings["arrival_date"].max().date())

print("Last booking creation date:",
      bookings["booking_date"].max().date())

print("Last daily stay date:",
      stays["stay_date"].max().date())

# Review the final 30 days of occupancy.
end_date = stays["stay_date"].max()
start_date = end_date - pd.Timedelta(days=29)

recent = stays[
    stays["stay_date"] >= start_date
].copy()

summary = recent.groupby("stay_date").agg(
    total_occupied=("occupied_rooms", "sum"),
    total_capacity=("capacity_rooms", "sum")
).reset_index()

summary["occupancy_pct"] = (
    summary["total_occupied"] /
    summary["total_capacity"] * 100
)

summary.to_csv(
    OUT / "T-015C_last_30_days.csv",
    index=False
)

print("\nLAST 30 DAYS")
print(summary.to_string(index=False))

print("\nArrival counts during September 2017:")
september = bookings[
    bookings["arrival_date"].between(
        "2017-09-01", "2017-09-10"
    )
]

print(
    september.groupby("arrival_date")
    .size()
    .to_string()
)

print("\nTotal September arrivals:", len(september))
print("\nEvidence saved:", OUT)
