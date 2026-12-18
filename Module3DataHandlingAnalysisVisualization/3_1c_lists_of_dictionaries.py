"""
PCEI Module 3 - Objective 3.1 (B)
Storing a dataset as a list of dictionaries

One idea: the standard way to hold a table in plain Python is a LIST of
DICTIONARIES - one dictionary per row, with the column names as keys. It is
readable, it survives a new column being added, and it is exactly what
csv.DictReader gives you.

Run:  python 3_1c_lists_of_dictionaries.py
Uses only the Python standard library.
"""

import csv
from pathlib import Path

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"


def load_students(path):
    """Read the CSV and convert the three numeric columns at the same time."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["year_group"] = int(row["year_group"])
        row["score"] = int(row["score"])
        row["attendance_pct"] = int(row["attendance_pct"])
    return rows


if __name__ == "__main__":
    print("A dataset as a list of dictionaries")
    print("=" * 60)

    # Written out by hand, this is the structure:
    tiny = [
        {"name": "Aoife", "score": 88},
        {"name": "Cian", "score": 72},
    ]
    print("tiny dataset:", tiny)
    print("one row     :", tiny[0])
    print("one value   :", tiny[0]["name"])

    students = load_students(STUDENTS)
    print(f"\nloaded {len(students)} rows from students.csv")
    print("first row:", students[0])

    print("\nReading values back out")
    print("-" * 60)
    print("first three names:", [s["name"] for s in students[:3]])
    print("first eight scores:", [s["score"] for s in students[:8]], "...")

    print("\nAdding a column: one new key on every row")
    print("-" * 60)
    for s in students:
        s["passed"] = s["score"] >= 60
    print(students[0])
    print("passes:", sum(s["passed"] for s in students), "of", len(students))

    print("\nChanging one row")
    print("-" * 60)
    students[3]["score"] += 5                 # a remark
    print("after a remark:", students[3]["name"], students[3]["score"])

    print("\nWhy not a list of lists?")
    print("-" * 60)
    as_lists = [["Aoife", 88], ["Cian", 72]]
    print("list of lists:", as_lists[0][1], "- what was index 1 again?")
    print("list of dicts:", tiny[0]["score"], "- the key says what it is")
    print("Dictionaries cost a little memory and buy a lot of clarity.")
    print("They are also the shape pandas expects in 3_4a.")
