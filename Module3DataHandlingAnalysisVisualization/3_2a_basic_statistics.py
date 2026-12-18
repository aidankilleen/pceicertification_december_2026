"""
PCEI Module 3 - Objective 3.2 (A)
Mean, median, minimum and maximum

One idea: four numbers describe a column at a glance. The MEAN is the average,
the MEDIAN is the middle value once sorted, and MIN/MAX are the extremes. The
mean is pulled around by outliers; the median is not.

Run:  python 3_2a_basic_statistics.py
Uses only the Python standard library (csv, statistics).
"""

import csv
import statistics
from pathlib import Path

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"


def load_scores(path, subject=None):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [int(r["score"]) for r in rows if subject is None or r["subject"] == subject]


def mean_by_hand(values):
    return sum(values) / len(values)


def median_by_hand(values):
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if n % 2 == 1:                       # odd -> the middle value
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2   # even -> average of two


if __name__ == "__main__":

    numbers = [5, 3, 4, 2, 1, 6, 7, 3]
    print (numbers)

    numbers.sort()  # in place sort of the list

    print (numbers)

    names = ['zoe', 'alice', 'carol', 'bob', 'dan']
    print (names)

    sorted_names = sorted(names)

    print (names)
    print (sorted_names)









    scores = load_scores(STUDENTS, subject="Maths")
    print("Maths scores:", sorted(scores))
    print("=" * 60)

    print(f"count  : {len(scores)}")
    print(f"min    : {min(scores)}")
    print(f"max    : {max(scores)}")
    print(f"range  : {max(scores) - min(scores)}")
    print(f"mean   : {mean_by_hand(scores):.1f}   (statistics.mean -> {statistics.mean(scores):.1f})")
    print(f"median : {median_by_hand(scores)}   (statistics.median -> {statistics.median(scores)})")
    print(f"stdev  : {statistics.stdev(scores):.1f}   (typical distance from the mean)")

    print("\nWhy the median matters: add one outlier")
    print("-" * 60)
    with_outlier = scores + [5]          # one student missed most of the year
    print("scores + a 5:", sorted(with_outlier))
    print(f"  mean   {statistics.mean(scores):.1f} -> {statistics.mean(with_outlier):.1f}"
          f"   (moved {statistics.mean(scores) - statistics.mean(with_outlier):.1f})")
    print(f"  median {statistics.median(scores)} -> {statistics.median(with_outlier)}"
          "   (barely moved)")
    print("The mean is SENSITIVE to outliers. The median is ROBUST.")

    print("\nThe empty-list trap")
    print("-" * 60)
    empty = []
    print("sum(empty) / len(empty) -> ZeroDivisionError")
    print("Guard it:  mean = sum(v) / len(v) if v else None  ->",
          sum(empty) / len(empty) if empty else None)

    print("\nMissing values must be removed FIRST")
    print("-" * 60)
    with_missing = [88, None, 72, 95, None]
    usable = [v for v in with_missing if v is not None]
    print("raw     :", with_missing)
    print("usable  :", usable, f"-> mean {statistics.mean(usable):.1f}")
    print("If you had replaced None with 0 the mean would be",
          f"{sum(v or 0 for v in with_missing) / len(with_missing):.1f} - badly wrong.")
