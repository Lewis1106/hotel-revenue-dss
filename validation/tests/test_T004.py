
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "synthetic_data"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    df = pd.read_sql_query(
        "SELECT * FROM fact_booking", con
    )

arrival = pd.to_datetime(
    df["arrival_date_id"].astype(str),
    format="%Y%m%d"
)
status = pd.to_datetime(
    df["status_date_id"].astype(str),
    format="%Y%m%d"
)

days_to_arrival = (arrival - status).dt.days

conditions = {
    "Zero lead time":
        df["lead_time"] == 0,

    "Very long lead time (>=365 days)":
        df["lead_time"] >= 365,

    "Group booking":
        (df["segment_code"] == "Groups") |
        (df["customer_type"] == "Group"),

    "High ADR (>=300)":
        df["adr"] >= 300,

    "Late cancellation (0-3 days before arrival)":
        (df["is_canceled"] == 1) &
        days_to_arrival.between(0, 3),
}

results = pd.DataFrame([
    {
        "Scenario": name,
        "Count": int(mask.sum()),
        "Percentage": round(mask.mean() * 100, 3),
        "Covered": bool(mask.any())
    }
    for name, mask in conditions.items()
])

results.to_csv(OUT / "T-004_results.csv", index=False)

print(results.to_string(index=False))

all_covered = results["Covered"].all()
print("All scenarios represented:", all_covered)
print("T-004:", "COVERAGE FOUND" if all_covered
      else "COVERAGE GAP FOUND")
