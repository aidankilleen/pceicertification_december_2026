"""
PCEI Module 3 - Objective 3.3 (E)
When normalisation, scaling and distance metrics are necessary

One idea: this script PROVES the point. The same k-NN classifier gives two
DIFFERENT answers for the same person - wrong on raw features, right on
normalised ones - because a salary measured in tens of thousands drowns out a
career length measured in single years.

Run:  python 3_3f_why_scaling_matters.py
Uses only the Python standard library (math, collections).
"""

import math
from collections import Counter

FEATURES = ["salary_eur", "years_experience"]

# A tiny staff dataset. Juniors: low salary, few years. Seniors: both high.
X = [
    [32000, 1],
    [35000, 2],
    [33000, 3],
    [60000, 10],
    [62000, 12],
    [58000, 9],
]
y = ["junior", "junior", "junior", "senior", "senior", "senior"]

# Someone with a long career on a modest salary - a part-time returner.
MYSTERY = [45000, 11]


def column_ranges(rows):
    """min and max of every column, taken from the TRAINING data."""
    return [(min(col), max(col)) for col in zip(*rows)]


def scale_row(row, ranges):
    out = []
    for value, (low, high) in zip(row, ranges):
        out.append(0.0 if high == low else (value - low) / (high - low))
    return out


def knn(rows, point, k=3):
    ranked = sorted(zip([math.dist(r, point) for r in rows], y))
    return Counter(label for _, label in ranked[:k]).most_common(1)[0][0], ranked[:k]


if __name__ == "__main__":
    print("How much does each feature vary?")
    print("=" * 68)
    for name, col in zip(FEATURES, zip(*X)):
        print(f"  {name:<18}{min(col):>8} to {max(col):<8} spread {max(col) - min(col)}")
    print("\n  Salary spreads over 30,000. Experience spreads over 11.")
    print("  Squared, salary is about 7 million times more influential.")
    print("  Untouched, this is not a two-feature model at all - it is a")
    print("  salary model with a years column along for the ride.")

    print(f"\nThe person to classify: salary {MYSTERY[0]}, {MYSTERY[1]} years' experience")

    print("\nk-NN (k=3) on RAW features")
    print("-" * 68)
    raw_pred, raw_near = knn(X, MYSTERY)
    for dist, label in raw_near:
        print(f"  {label:<10}distance {dist:>10,.1f}")
    print(f"  prediction: {raw_pred}")
    print("  Every distance here is just the salary gap. The years are invisible.")

    print("\nk-NN (k=3) on NORMALISED features (0-1)")
    print("-" * 68)
    ranges = column_ranges(X)
    Xs = [scale_row(row, ranges) for row in X]
    mystery_s = scale_row(MYSTERY, ranges)
    print("  training rows scaled:")
    for row, scaled, label in zip(X, Xs, y):
        print(f"    {str(row):<16}-> {[round(v, 2) for v in scaled]}  {label}")
    print(f"  mystery scaled      -> {[round(v, 2) for v in mystery_s]}")
    print()
    scaled_pred, scaled_near = knn(Xs, mystery_s)
    for dist, label in scaled_near:
        print(f"  {label:<10}distance {dist:>10.3f}")
    print(f"  prediction: {scaled_pred}")

    print("\nVerdict")
    print("=" * 68)
    print(f"  raw features        -> {raw_pred}")
    print(f"  normalised features -> {scaled_pred}")
    print("  The data never changed. Only the SCALE did - and the answer flipped.")
    print("  Eleven years of experience should count. On the raw features it")
    print("  could not, because 1 year and 12 years are 11 apart while two")
    print("  salaries are thousands apart.")

    print("\nWhen is scaling necessary?")
    print("-" * 68)
    print("  NEEDED for anything that measures distance or size:")
    print("    k-NN, k-means, cosine on raw counts, neural networks, SVM, PCA")
    print("  NOT needed for rule- and split-based models:")
    print("    decision trees and random forests - a split at salary > 50000")
    print("    works the same whatever units the other columns use")
    print("\n  And remember 3_3d's rule: fit the min/max on the TRAINING data,")
    print("  then apply those same numbers to test and live data.")
