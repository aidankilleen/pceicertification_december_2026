"""
PCEI Module 3 - Objective 3.2 (B)
Grouping and summarising with loops and comprehensions

One idea: grouping is two steps - BUILD a dictionary of {key: [values]}, then
SUMMARISE each group with mean, count or max. Everything a spreadsheet pivot
table does, in about six lines of Python.

Run:  python 3_2c_grouping_summarising.py
Uses only the Python standard library (csv, statistics, collections).
"""

import csv
import statistics
from collections import defaultdict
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


def group_values(rows, key_field, value_field):
    """Step 1: {key: [values]} - the long way, with .setdefault()."""
    groups = {}
    for row in rows:
        groups.setdefault(row[key_field], []).append(row[value_field])
    return groups


if __name__ == "__main__":
    students = load_students(STUDENTS)

    print("Step 1 - build the groups")
    print("=" * 62)
    by_subject = group_values(students, "subject", "score")
    for subject, scores in by_subject.items():
        print(f"  {subject:<10}{sorted(scores)}")

    print("\nStep 2 - summarise each group")
    print("-" * 62)
    print(f"{'subject':<10}{'n':<5}{'mean':<8}{'median':<9}{'min':<6}max")
    for subject, scores in by_subject.items():
        print(f"{subject:<10}{len(scores):<5}{statistics.mean(scores):<8.1f}"
              f"{statistics.median(scores):<9}{min(scores):<6}{max(scores)}")

    print("\nThe same thing with defaultdict (no .setdefault needed)")
    print("-" * 62)
    by_year = defaultdict(list)
    for s in students:
        by_year[s["year_group"]].append(s["score"])
    for year in sorted(by_year):
        print(f"  year {year}: n={len(by_year[year])}, mean={statistics.mean(by_year[year]):.1f}")

    print("\nSummarising in one dictionary comprehension")
    print("-" * 62)
    means = {subject: round(statistics.mean(scores), 1) for subject, scores in by_subject.items()}
    print(means)

    print("\nGrouping by two fields - the key is a tuple")
    print("-" * 62)
    by_year_subject = defaultdict(list)
    for s in students:
        by_year_subject[(s["year_group"], s["subject"])].append(s["score"])
    for key in sorted(by_year_subject):
        year, subject = key
        scores = by_year_subject[key]
        print(f"  year {year} {subject:<9} n={len(scores)}  mean={statistics.mean(scores):.1f}")

    print("\nFiltering with a comprehension")
    print("-" * 62)
    strong = [s["name"] for s in students if s["score"] >= 85]
    print("scored 85 or more:", sorted(set(strong)))
    print("count of passes  :", sum(1 for s in students if s["score"] >= 60), "of", len(students))

    print("\nThe pattern to remember:")
    print("  groups.setdefault(key, []).append(value)   # build")
    print("  {k: statistics.mean(v) for k, v in groups.items()}   # summarise")
