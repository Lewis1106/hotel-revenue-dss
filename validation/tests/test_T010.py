
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "synthetic_data"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    bookings = pd.read_sql_query(
        "SELECT * FROM fact_booking", con
    )
    stays = pd.read_sql_query(
        "SELECT * FROM fact_daily_stay", con
    )
    hotels = pd.read_sql_query(
        "SELECT * FROM dim_hotel", con
    )
    dates = pd.read_sql_query(
        "SELECT date_id FROM dim_date", con
    )

    # Independently check all declared foreign keys
    foreign_key_violations = pd.read_sql_query(
        "PRAGMA foreign_key_check", con
    )

# Calculate booking-date and arrival-date intervals
booking_date = pd.to_datetime(
    bookings["booking_date_id"].astype(str),
    format="%Y%m%d", errors="coerce"
)
arrival_date = pd.to_datetime(
    bookings["arrival_date_id"].astype(str),
    format="%Y%m%d", errors="coerce"
)
stay_date = pd.to_datetime(
    stays["stay_date_id"].astype(str),
    format="%Y%m%d", errors="coerce"
)

actual_lead_time = (
    arrival_date - booking_date
).dt.days

# Verify each hotel's own room capacity
hotel_capacity = hotels.set_index(
    "hotel_id"
)["capacity_rooms"]

expected_capacity = stays[
    "hotel_id"
].map(hotel_capacity)

checks = {
    "Negative or zero stay lengths": int(
        (bookings["total_nights"] <= 0).sum()
    ),
    "Stay-night component mismatch": int(
        (
            bookings["total_nights"] !=
            bookings["stays_week_nights"] +
            bookings["stays_weekend_nights"]
        ).sum()
    ),
    "Impossible booking/arrival dates": int(
        (
            booking_date.isna() |
            arrival_date.isna() |
            (arrival_date < booking_date)
        ).sum()
    ),
    "Lead-time mismatch": int(
        (
            actual_lead_time !=
            bookings["lead_time"]
        ).sum()
    ),
    "Invalid stay dates": int(
        stay_date.isna().sum()
    ),
    "Invalid foreign keys": len(
        foreign_key_violations
    ),
    "Unknown daily-stay hotel IDs": int(
        (~stays["hotel_id"].isin(
            hotels["hotel_id"]
        )).sum()
    ),
    "Unknown daily-stay date IDs": int(
        (~stays["stay_date_id"].isin(
            dates["date_id"]
        )).sum()
    ),
    "Incorrect hotel-specific capacity": int(
        (
            expected_capacity.isna() |
            (
                stays["capacity_rooms"] !=
                expected_capacity
            )
        ).sum()
    ),
    "Nonpositive nightly capacity": int(
        (stays["capacity_rooms"] <= 0).sum()
    ),
    "Negative occupied rooms": int(
        (stays["occupied_rooms"] < 0).sum()
    ),
}

results = pd.DataFrame([
    {
        "Check": name,
        "Violations": count,
        "Status": (
            "PASS" if count == 0 else "FAIL"
        )
    }
    for name, count in checks.items()
])

results.to_csv(
    OUT / "T-010_results.csv",
    index=False
)

# Save nightly occupancy calculations separately
stays["occupancy_pct"] = (
    stays["occupied_rooms"] /
    stays["capacity_rooms"] * 100
)

stays.to_csv(
    OUT / "T-010_nightly_occupancy.csv",
    index=False
)

print("\n=== T-010 NIGHTLY DATA VALIDATION ===")
print("Booking records:", len(bookings))
print("Hotel-night records:", len(stays))

print("\nVALIDATION CHECKS")
print(results.to_string(index=False))

print("\nOCCUPANCY SUMMARY")
print(
    stays["occupancy_pct"]
    .describe()
    .round(2)
)

print("\nT-010:", (
    "PASS" if
    (results["Status"] == "PASS").all()
    else "FAIL - investigate violations"
))

print("\nEvidence saved to:", OUT)
