
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

VALIDATION_START = pd.Timestamp("2017-01-06")
TEST_START = pd.Timestamp("2017-05-05")

with sqlite3.connect(DB) as con:
    df = pd.read_sql_query("""
        SELECT
            booking_id,
            booking_date_id,
            arrival_date_id,
            status_date_id,
            is_canceled
        FROM fact_booking
    """, con)

for column in [
    "booking_date_id",
    "arrival_date_id",
    "status_date_id"
]:
    df[column + "_dt"] = pd.to_datetime(
        df[column].astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

# Reconstruct the validation period using arrival dates.
validation = df[
    (df["arrival_date_id_dt"] >= VALIDATION_START) &
    (df["arrival_date_id_dt"] < TEST_START)
].copy()

# Status finalized on or after the test-period start.
unresolved = validation[
    validation["status_date_id_dt"] >= TEST_START
].copy()

unresolved["days_after_test_start"] = (
    unresolved["status_date_id_dt"] - TEST_START
).dt.days

print("=== T-006 TEMPORAL LABEL AUDIT ===")
print("Validation records:", len(validation))
print("Unresolved at test start:", len(unresolved))

if len(validation):
    print(
        "Percentage:",
        round(len(unresolved) / len(validation) * 100, 2),
        "%"
    )

print("\nUnresolved label distribution:")
print(unresolved["is_canceled"].value_counts())

print("\nOutcome finalization timing:")
print(
    unresolved["days_after_test_start"].describe()
)

unresolved.to_csv(
    OUT / "T-006_unresolved_labels.csv",
    index=False
)

print("\nEvidence saved.")
print(
    "Note: This audit identifies unavailable labels, "
    "not whether model selection used them."
)
