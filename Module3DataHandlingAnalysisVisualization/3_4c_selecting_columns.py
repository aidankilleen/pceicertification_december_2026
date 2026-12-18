"""
PCEI Module 3 - Objective 3.4 (C)
Selecting columns

One idea: df["score"] gives ONE column as a Series; df[["name", "score"]]
gives a smaller DataFrame. One pair of brackets, one column; two pairs, a
list of columns. .loc selects rows and columns together.

Run:  python 3_4c_selecting_columns.py
Requires: pandas
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"

if __name__ == "__main__":
    df = pd.read_csv(STUDENTS)

    print("One column -> a Series")
    print("=" * 66)
    print(df["score"].head().to_string())
    print("type:", type(df["score"]).__name__)

    print("\nSeveral columns -> a DataFrame (note the DOUBLE brackets)")
    print("-" * 66)
    print(df[["name", "score"]].head().to_string(index=False))
    print("type:", type(df[["name", "score"]]).__name__)

    print("\nOne column, still as a DataFrame")
    print("-" * 66)
    print("df['score']   -> Series   ", type(df["score"]).__name__)
    print("df[['score']] -> DataFrame", type(df[["score"]]).__name__)

    print("\n.loc[rows, columns] - both at once")
    print("-" * 66)
    print(df.loc[df["score"] > 85, ["name", "subject", "score"]].to_string(index=False))

    print("\n.loc is by LABEL, .iloc is by POSITION")
    print("-" * 66)
    print("df.loc[0, 'name'] ->", df.loc[0, "name"])
    print("df.iloc[0, 0]     ->", df.iloc[0, 0])
    print("df.iloc[:3, :2]   -> first three rows, first two columns:")
    print(df.iloc[:3, :2].to_string(index=False))

    print("\nDropping instead of selecting")
    print("-" * 66)
    print("df.drop(columns=['attendance_pct']) keeps:",
          list(df.drop(columns=["attendance_pct"]).columns))

    print("\nRenaming, and making a new column")
    print("-" * 66)
    tidy = df.rename(columns={"attendance_pct": "attendance"})
    tidy["passed"] = tidy["score"] >= 60
    tidy["grade"] = pd.cut(tidy["score"], bins=[0, 59, 69, 79, 89, 100],
                           labels=["F", "D", "C", "B", "A"])
    print(tidy[["name", "score", "passed", "grade"]].head(6).to_string(index=False))

    print("\nSelecting columns IS feature selection")
    print("-" * 66)
    features = df[["score", "attendance_pct"]]
    labels = df["subject"]
    print("X columns:", list(features.columns), " y:", labels.name)
    print("Which columns you keep is a modelling decision, not a typing one.")
    print("See 3_4e for selection vs extraction.")
