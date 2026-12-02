
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "synthetic_data"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    snapshots = pd.read_sql_query(
        "SELECT * FROM fact_reservation_snapshot", con
    )
    bookings = pd.read_sql_query("""
        SELECT booking_id, booking_date_id,
               arrival_date_id, status_date_id,
               is_canceled
        FROM fact_booking
    """, con)

df = snapshots.merge(
    bookings,
    on="booking_id",
    how="left",
    validate="many_to_one",
    indicator=True
)

def date_series(column):
    return pd.to_datetime(
        df[column].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

snapshot_date = date_series("snapshot_date_id")
booking_date = date_series("booking_date_id")
arrival_date = date_series("arrival_date_id")
status_date = date_series("status_date_id")

expected_horizon = (
    arrival_date - snapshot_date
).dt.days

expected_on_books = (
    (booking_date <= snapshot_date) &
    (
        (df["is_canceled"] == 0) |
        (status_date > snapshot_date)
    )
).astype(int)

checks = {
    "Missing booking references":
        int((df["_merge"] != "both").sum()),

    "Duplicate booking-date snapshots":
        int(df.duplicated([
            "booking_id", "snapshot_date_id"
        ]).sum()),

    "Invalid snapshot dates":
        int(snapshot_date.isna().sum()),

    "Lead-time/date mismatches":
        int((
            expected_horizon != df["days_before_arrival"]
        ).sum()),

    "Invalid on-books values":
        int((~df["is_on_books"].isin([0, 1])).sum()),

    "On-books status mismatches":
        int((
            df["is_on_books"] != expected_on_books
        ).sum()),
}

results = pd.DataFrame([
    {
        "Check": name,
        "Violations": count,
        "Status": "PASS" if count == 0 else "FAIL"
    }
    for name, count in checks.items()
])

results.to_csv(
    OUT / "T-011_results.csv",
    index=False
)

horizon_summary = df.groupby(
    "days_before_arrival"
).agg(
    Snapshots=("snapshot_id", "size"),
    On_Books=("is_on_books", "sum")
).reset_index()

horizon_summary.to_csv(
    OUT / "T-011_horizon_summary.csv",
    index=False
)

print("\n=== T-011 SNAPSHOT VALIDATION ===")
print("Total snapshots:", len(df))
print("Unique bookings:", df["booking_id"].nunique())

print("\nVALIDATION CHECKS")
print(results.to_string(index=False))

print("\nSNAPSHOT HORIZONS")
print(horizon_summary.to_string(index=False))

print("\nT-011:", (
    "PASS" if (results["Status"] == "PASS").all()
    else "FAIL - investigate mismatches"
))
