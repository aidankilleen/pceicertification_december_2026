"""
PCEI Module 2 - Objective 2.4 (D)
A complete k-NN classifier in pure Python

One idea: build a reusable k-NN classifier from scratch - no frameworks -
then train it, test it on held-back data and try different values of k.

Data: fruit described by (weight_g, diameter_cm, colour_score 0-10).

Run:  python 2_4e_knn_classifier.py
Uses only the Python standard library.
"""

import math
from collections import Counter

TRAIN = [
    ((150, 7.0, 8), "apple"), ((170, 7.5, 7), "apple"), ((140, 6.8, 9), "apple"),
    ((160, 7.2, 8), "apple"), ((130, 6.5, 7), "apple"),
    ((120, 6.0, 3), "lemon"), ((110, 5.8, 2), "lemon"), ((130, 6.2, 3), "lemon"),
    ((100, 5.5, 2), "lemon"), ((125, 6.1, 4), "lemon"),
    ((200, 8.0, 5), "orange"), ((220, 8.5, 5), "orange"), ((190, 7.8, 6), "orange"),
    ((210, 8.2, 4), "orange"), ((180, 7.6, 6), "orange"),
]
TEST = [
    ((155, 7.1, 8), "apple"), ((115, 5.9, 3), "lemon"), ((205, 8.1, 5), "orange"),
    ((135, 6.6, 6), "apple"), ((185, 7.7, 5), "orange"), ((128, 6.3, 4), "lemon"),
]


def knn_predict(train, point, k=3):
    """Return the majority label of the k nearest training examples."""
    neighbours = sorted(train, key=lambda row: math.dist(row[0], point))[:k]
    votes = Counter(label for _, label in neighbours)
    return votes.most_common(1)[0][0]


def evaluate(train, test, k):
    correct = 0
    for features, true_label in test:
        correct += knn_predict(train, features, k) == true_label
    return correct / len(test)


if __name__ == "__main__":
    print("k-NN classifier built from scratch")
    print("=" * 52)
    print("Predictions on the test set with k = 3:")
    for features, true_label in TEST:
        guess = knn_predict(TRAIN, features, k=3)
        mark = "OK" if guess == true_label else "XX"
        print(f"  {mark} {str(features):<16} predicted {guess:<7} actual {true_label}")

    print("\nTest accuracy for different k:")
    for k in (1, 3, 5, 7):
        print(f"  k = {k:>2}: {evaluate(TRAIN, TEST, k):.0%}")
    print("\nThese fruit are well separated, so every k works. On noisy,")
    print("overlapping data the choice of k matters a lot - see 2_5e.")
    print("Note: weight (100-220) dominates the distance more than colour (0-10);")
    print("Module 3 shows how normalisation fixes this.")
