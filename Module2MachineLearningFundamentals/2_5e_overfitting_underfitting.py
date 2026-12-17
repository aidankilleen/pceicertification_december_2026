"""
PCEI Module 2 - Objective 2.5 (D, E)
Overfitting and underfitting

One idea: compare TRAINING accuracy with TEST accuracy.
  OVERFITTING : great on training data, much worse on test data
                (the model memorised noise instead of the pattern)
  UNDERFITTING: poor on BOTH (the model is too simple to capture the pattern)
  GOOD FIT    : good on both, with only a small gap

We use k-NN on noisy, overlapping data and change k:
  k = 1      -> follows every noisy point  -> overfits
  k = all    -> always predicts the majority -> underfits
  k moderate -> balanced

Run:  python 2_5e_overfitting_underfitting.py
Uses only the Python standard library.
"""

import math
import random
from collections import Counter

random.seed(5)


def make_points(n):
    """Two overlapping groups of points with some label noise."""
    points = []
    for _ in range(n):
        label = random.choice(["A", "B"])
        centre = (3, 3) if label == "A" else (6, 6)
        p = (random.gauss(centre[0], 1.6), random.gauss(centre[1], 1.6))
        if random.random() < 0.1:              # 10% of labels are wrong (noise)
            label = "B" if label == "A" else "A"
        points.append((p, label))
    return points


def knn_predict(train, point, k):
    nearest = sorted(train, key=lambda row: math.dist(row[0], point))[:k]
    return Counter(label for _, label in nearest).most_common(1)[0][0]


def accuracy(train, rows, k):
    return sum(knn_predict(train, p, k) == label for p, label in rows) / len(rows)


if __name__ == "__main__":
    train, test = make_points(80), make_points(60)
    print("Overfitting vs underfitting (k-NN on noisy data)")
    print("=" * 60)
    print(f"{'k':>4} {'train acc':>10} {'test acc':>9}   diagnosis")
    for k in (1, 3, 9, 25, 80):
        tr, te = accuracy(train, train, k), accuracy(train, test, k)
        if tr - te > 0.15:
            diagnosis = "OVERFITTING (big train/test gap)"
        elif te < 0.65:
            diagnosis = "UNDERFITTING (poor everywhere)"
        else:
            diagnosis = "reasonable fit"
        print(f"{k:>4} {tr:>10.0%} {te:>9.0%}   {diagnosis}")
    print("\nSigns of overfitting : near-perfect training score, much lower test score.")
    print("Signs of underfitting: low scores on BOTH training and test data.")
    print("A model is performing well when the TEST score is good and close to")
    print("the training score.")
