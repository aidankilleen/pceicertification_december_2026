"""
PCEI Module 3 - Objective 3.4 (B)
Filtering rows on a condition

One idea: df[condition] keeps the rows where the condition is True. The
condition is itself a column of True/False values, which is why you combine
conditions with & and | (not `and` / `or`) and must bracket each part.

Run:  python 3_4b_filtering_rows.py
Requires: pandas
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"

if __name__ == "__main__":
    df = pd.read_csv(STUDENTS)

    print("A condition is a column of True/False")
    print("=" * 66)
    mask = df["score"] > 80
    print(mask.head().to_string())
    print(f"...{mask.sum()} of {len(df)} rows are True")

    print("\ndf[mask] keeps only the True rows")
    print("-" * 66)
    print(df[df["score"] > 80].to_string(index=False))

    print("\nTwo conditions: & is AND, | is OR, and each part needs brackets")
    print("-" * 66)
    both = df[(df["score"] > 80) & (df["attendance_pct"] > 95)]
    print("score > 80 AND attendance > 95:")
    print(both.to_string(index=False))

    either = df[(df["score"] > 90) | (df["attendance_pct"] < 70)]
    print("\nscore > 90 OR attendance < 70:")
    print(either.to_string(index=False))

    print("\nNOT, with ~")
    print("-" * 66)
    print("not Maths ->", df[~(df["subject"] == "Maths")]["subject"].unique())

    print("\nFiltering on text")
    print("-" * 66)
    print("isin(['Maths']) rows:", len(df[df["subject"].isin(["Maths"])]))
    print("names containing 'Mur':")
    print(df[df["name"].str.contains("Mur")].to_string(index=False))

    print("\nbetween() reads better than two comparisons")
    print("-" * 66)
    print(df[df["score"].between(60, 80)].to_string(index=False))

    print("\nThe classic error")
    print("-" * 66)
    print("  df[(df['score'] > 80) and (df['attendance_pct'] > 95)]")
    print("  -> ValueError: truth value of a Series is ambiguous")
    print("  Use & and |, and bracket every comparison. Python's `and`")
    print("  wants one True/False, but a Series holds twenty of them.")

    #if a and b:
    #    pass

    #if a & b:
    #    pass




    print("\nThe same job in plain Python, for comparison")
    print("-" * 66)
    rows = df.to_dict("records")
    plain = [r for r in rows if r["score"] > 80 and r["attendance_pct"] > 95]
    print(f"list comprehension found {len(plain)} rows - the same {len(both)} as pandas")
