"""
PCEI Module 3 - Objective 3.2 (C)
Sorting data by a chosen attribute

One idea: sorted(rows, key=...) decides the order. The `key` function says
WHICH value to sort on, `reverse=True` flips the direction, and returning a
tuple from `key` sorts by several fields at once.

Run:  python 3_2d_sorting_by_attribute.py
Uses only the Python standard library (csv, operator).
"""

import csv
from operator import itemgetter
from pathlib import Path

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"


def load_students(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["year_group"] = int(row["year_group"])
        row["score"] = int(row["score"])
        row["attendance_pct"] = int(row["attendance_pct"])
    return rows


def show(title, rows, limit=5):
    print(f"\n{title}")
    print("-" * 62)
    for row in rows[:limit]:
        print(f"  {row['name']:<18}{row['subject']:<10}year {row['year_group']}"
              f"   score {row['score']:<5}attendance {row['attendance_pct']}")


if __name__ == "__main__":
    students = load_students(STUDENTS)
    print("Sorting a list of dictionaries")
    print("=" * 62)

    show("Highest score first  - key=lambda s: s['score'], reverse=True",
         sorted(students, key=lambda s: s["score"], reverse=True))

    show("Lowest score first   - the same key, no reverse",
         sorted(students, key=lambda s: s["score"]))

    show("By name (A-Z)        - key=itemgetter('name')",
         sorted(students, key=itemgetter("name")))

    show("Two keys: subject A-Z, then score high to low",
         sorted(students, key=lambda s: (s["subject"], -s["score"])),
         limit=6)
    print("  (a tuple key sorts by the first item, then the second;")
    print("   the minus sign reverses just the numeric part)")

    print("\nsorted() vs .sort()")
    print("-" * 62)
    numbers = [3, 1, 2]
    print("sorted(numbers) ->", sorted(numbers), " numbers is still", numbers, "(a NEW list)")
    numbers.sort()
    print("numbers.sort()  -> returns None, numbers is now", numbers, "(changed IN PLACE)")

    print("\nTop and bottom without sorting the whole list")
    print("-" * 62)
    best = max(students, key=lambda s: s["score"])
    worst = min(students, key=lambda s: s["score"])
    print(f"  best : {best['name']} ({best['subject']}) {best['score']}")
    print(f"  worst: {worst['name']} ({worst['subject']}) {worst['score']}")

    print("\nA common trap: sorting text that holds numbers")
    print("-" * 62)
    as_text = ["88", "9", "100", "72"]
    print("sorted as text  :", sorted(as_text), "  <- '100' before '9'")
    print("sorted as numbers:", sorted(as_text, key=int), "  <- key=int fixes it")
