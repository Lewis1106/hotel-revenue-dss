
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"
OUT = ROOT / "validation" / "evidence" / "synthetic_data"
OUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB) as con:
    stays = pd.read_sql_query(
        "SELECT * FROM fact_daily_stay", con
    )

stays["excess_rooms"] = (
    stays["occupied_rooms"] - stays["capacity_rooms"]
).clip(lower=0)

stays["realized_occupancy"] = (
    stays[["occupied_rooms", "capacity_rooms"]].min(axis=1)
    / stays["capacity_rooms"] * 100
)

excess = stays[stays["excess_rooms"] > 0].copy()

print("\n=== T-010B OVER-CAPACITY INVESTIGATION ===")
print("Total hotel-nights:", len(stays))
print("Over-capacity hotel-nights:", len(excess))
print("Total excess room-nights:", int(excess["excess_rooms"].sum()))
print("Maximum excess rooms:", int(excess["excess_rooms"].max()) if len(excess) else 0)
print("Maximum realized occupancy:",
      round(stays["realized_occupancy"].max(), 2), "%")

print("\nOVER-CAPACITY BY HOTEL")
print(
    excess.groupby("hotel_id").agg(
        nights=("excess_rooms", "size"),
        excess_rooms=("excess_rooms", "sum")
    ).to_string()
)

excess.to_csv(
    OUT / "T-010B_overcapacity.csv",
    index=False
)
