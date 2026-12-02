
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "final" / "hotel_dss.db"

print("=== T-012 DATA STRUCTURE INSPECTION ===")

with sqlite3.connect(DB) as con:
    tables = pd.read_sql_query("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
    """, con)

    print("\nAVAILABLE TABLES")
    print(tables.to_string(index=False))

    target_tables = [
        "fact_booking",
        "fact_daily_stay",
        "fact_reservation_snapshot",
        "dim_hotel"
    ]

    available = set(tables["name"])

    for table in target_tables:
        if table not in available:
            print(f"\nMISSING TABLE: {table}")
            continue

        columns = pd.read_sql_query(
            f"PRAGMA table_info({table})", con
        )

        count = pd.read_sql_query(
            f"SELECT COUNT(*) AS n FROM {table}",
            con
        )["n"].iloc[0]

        print(f"\n=== {table} ===")
        print("Rows:", count)
        print("Columns:")
        print(columns["name"].tolist())

        sample = pd.read_sql_query(
            f"SELECT * FROM {table} LIMIT 3",
            con
        )

        print("\nSample records:")
        print(sample.to_string(index=False))

print("\nInspection completed.")
print("T-012 calculation status: NOT YET TESTED")
