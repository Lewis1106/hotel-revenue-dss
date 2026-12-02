
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "synthetic_data"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    df = pd.read_sql_query("""
        SELECT h.hotel_type, b.is_canceled
        FROM fact_booking b
        JOIN dim_hotel h ON b.hotel_id = h.hotel_id
    """, con)

overall = df["is_canceled"].mean()
city = df.loc[df.hotel_type == "City", "is_canceled"].mean()
resort = df.loc[df.hotel_type == "Resort", "is_canceled"].mean()

targets = {
    "Overall": (overall, 0.370),
    "City": (city, 0.417),
    "Resort": (resort, 0.278)
}

results = pd.DataFrame([
    {
        "Hotel": name,
        "Observed": value,
        "Benchmark": target,
        "Difference_pp": round((value - target) * 100, 3),
        "Pass": abs(value - target) <= 0.02
    }
    for name, (value, target) in targets.items()
])

ordering_pass = city > resort
all_pass = results["Pass"].all() and ordering_pass

results.to_csv(OUT / "T-003_results.csv", index=False)

print(results.to_string(index=False))
print("City > Resort:", ordering_pass)
print("T-003:", "PASS" if all_pass else "FAIL")
