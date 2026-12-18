"""
PCEI Module 3 - Objective 3.4 (A)
Loading data with pandas

One idea: pandas reads a CSV into a DataFrame - a table that knows its own
column names and types. One line replaces the open/DictReader/convert loop
of 3_1a, and .head(), .info() and .describe() tell you what you just loaded.

Run:  python 3_4a_pandas_loading.py
Requires: pandas  (pip install pandas)
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"

if __name__ == "__main__":
    df = pd.read_csv(STUDENTS)

    print("One line to load the file")
    print("=" * 66)
    print("df = pd.read_csv('data/students.csv')")
    print(f"shape: {df.shape[0]} rows x {df.shape[1]} columns")

    print("\ndf.head() - the first five rows")
    print("-" * 66)
    print(df.head())

    print("\ndf.info() - columns, types and how many values are present")
    print("-" * 66)
    df.info()
    print("\nNotice: pandas worked out that score is an integer column.")
    print("csv.DictReader would have given you the string '88'.")

    print("\ndf.describe() - a numeric summary of every number column")
    print("-" * 66)
    print(df.describe().round(1))

    print("\nThe pieces of a DataFrame")
    print("-" * 66)
    print("df.columns  ->", list(df.columns))
    print("df.dtypes   ->", dict(df.dtypes.astype(str)))
    print("df.shape    ->", df.shape, "(rows, columns)")
    print("len(df)     ->", len(df))

    print("\nOne column is a Series, and it knows how to summarise itself")
    print("-" * 66)
    scores = df["score"]
    print("type:", type(scores).__name__)
    print(f"mean {scores.mean():.1f}, median {scores.median()}, "
          f"min {scores.min()}, max {scores.max()}")
    print("value_counts on a text column:")
    print(df["subject"].value_counts().to_string())

    print("\nOther loaders worth knowing")
    print("-" * 66)
    print("  pd.read_json(path)   pd.read_excel(path)   pd.read_sql(query, conn)")
    print("  pd.DataFrame(list_of_dicts)   <- straight from the 3_1c structure")
    rows = [{"name": "Aoife", "score": 88}, {"name": "Cian", "score": 72}]
    print(pd.DataFrame(rows))

    print("\nWhen to reach for pandas")
    print("-" * 66)
    print("  pandas       - tables, more than a few hundred rows, real analysis")
    print("  plain Python - tiny data, no dependencies allowed, or when the")
    print("                 exam says 'without frameworks' (Module 2, objective 2.4)")

