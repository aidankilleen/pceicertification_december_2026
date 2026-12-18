"""
PCEI Module 3 - Objective 3.4 (D)
Combining and restructuring data

One idea: data rarely arrives in one piece. MERGE joins two tables on a shared
key, CONCAT stacks rows, FLATTENING turns nested dictionaries into flat rows,
and PIVOT turns long data into a wide summary table.

Run:  python 3_4d_combining_restructuring.py
Requires: pandas
"""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"
REVIEWS = HERE / "data" / "reviews.json"


def flatten(record, prefix=""):
    """Turn a nested dict into a flat one: {'customer': {'name': x}} -> {'customer_name': x}."""
    flat = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}_"))
        elif isinstance(value, list):
            flat[name] = ", ".join(str(v) for v in value)
        else:
            flat[name] = value
    return flat


if __name__ == "__main__":
    df = pd.read_csv(STUDENTS)

    print (df.tail())
    
    print("1. MERGE - join two tables on a shared key")
    print("=" * 70)
    tutors = pd.DataFrame({
        "subject": ["Maths", "Science"],
        "tutor": ["Mr Ó Dónaill", "Ms Keane"],
        "room": ["B12", "Lab 2"],
    })
    print(tutors.to_string(index=False))
    merged = df.merge(tutors, on="subject", how="left")
    print (merged.tail())
    print("\ndf.merge(tutors, on='subject', how='left'):")
    print(merged.head(4).to_string(index=False))
    print("\n  how='left'  keep every row on the left, fill blanks with NaN")
    print("  how='inner' keep only rows that matched on both sides")
    print("  Always check the row count afterwards - a bad key multiplies rows.")
    print(f"  before {len(df)} rows -> after {len(merged)} rows (good)")

    print("\n2. CONCAT - stack rows from two sources")
    print("-" * 70)
    year5 = df[df["year_group"] == 5]
    year6 = df[df["year_group"] == 6]
    stacked = pd.concat([year5, year6], ignore_index=True)
    print(f"  {len(year5)} + {len(year6)} rows -> {len(stacked)} rows")
    print("  ignore_index=True renumbers the rows; without it the old index repeats.")

    print("\n3. FLATTEN - nested JSON into flat rows")
    print("-" * 70)
    data = json.loads(REVIEWS.read_text(encoding="utf-8"))
    print("  one nested record:")
    print("   ", data["reviews"][0])
    flat_rows = [flatten(r) for r in data["reviews"]]
    print("\n  flattened:")
    print("   ", flat_rows[0])
    reviews_df = pd.DataFrame(flat_rows)
    print("\n  as a DataFrame:")
    print(reviews_df.head(3).to_string(index=False))
    print("\n  pandas can do simple cases itself: pd.json_normalize(data['reviews'])")

    print("\n4. PIVOT - long data into a wide summary")
    print("-" * 70)
    wide = df.pivot_table(index="name", columns="subject", values="score")
    print(wide.head(5).to_string())
    print("\n  rows = students, columns = subjects, values = score")
    print("  The same grouping as 3_2c, arranged as a table.")

    print("\n5. MELT - the reverse: wide back to long")
    print("-" * 70)
    long = wide.reset_index().melt(id_vars="name", var_name="subject", value_name="score")
    print(long.head(4).to_string(index=False))
    print("\n  Long ('tidy') form is what most charts and models want:")
    print("  one row per observation, one column per variable.")
