
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "synthetic_data"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    df = pd.read_sql_query(
        """
        SELECT booking_id, is_canceled, lead_time
        FROM fact_booking
        """,
        con
    )

checks = {
    "Invalid cancellation labels":
        int((~df["is_canceled"].isin([0, 1])).sum()),
    "Negative lead times":
        int((df["lead_time"] < 0).sum()),
    "Duplicate booking IDs":
        int(df["booking_id"].duplicated().sum()),
    "Missing booking IDs":
        int(df["booking_id"].isna().sum()),
    "Missing cancellation labels":
        int(df["is_canceled"].isna().sum()),
    "Missing lead times":
        int(df["lead_time"].isna().sum()),
}

results = pd.DataFrame([
    {
        "Check": name,
        "Violations": count,
        "Status": "PASS" if count == 0 else "FAIL"
    }
    for name, count in checks.items()
])

results.to_csv(OUT / "T-001_results.csv", index=False)

print("Total bookings:", len(df))
print(results.to_string(index=False))
print("T-001:", "PASS" if
      (results["Status"] == "PASS").all() else "FAIL")
