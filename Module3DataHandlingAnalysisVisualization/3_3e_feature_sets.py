"""
PCEI Module 3 - Objective 3.3 (D)
Preparing a basic feature set

One idea: a feature set is a rectangle of numbers - one row per item, one
column per feature, always in the same order - plus a separate list of labels.
This script builds two of them: physical measurements, and text word counts.

Run:  python 3_3e_feature_sets.py
Uses only the Python standard library (csv, collections).
"""

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
FRUIT = HERE / "data" / "fruit.csv"
REVIEWS = HERE / "data" / "reviews.json"

FEATURES = ["weight_g", "width_mm", "sweetness"]


def build_numeric_features(path):
    """Returns (feature_names, rows_of_numbers, labels)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = [[float(row[name]) for name in FEATURES] for row in rows]
    y = [row["label"] for row in rows]
    return FEATURES, X, y


def build_text_features(texts, vocabulary):
    """Bag of words: one column per vocabulary word, the value is its count."""
    X = []
    for text in texts:
        counts = Counter(text.lower().replace(".", "").replace(",", "").split())
        X.append([counts[word] for word in vocabulary])
    return X


if __name__ == "__main__":
    print("Feature set 1 - physical measurements")
    print("=" * 70)
    names, X, y = build_numeric_features(FRUIT)
    print("  X is", len(X), "rows x", len(X[0]), "columns;  y is", len(y), "labels")
    print(f"\n  {'  '.join(f'{n:>10}' for n in names)}   label")
    for row, label in list(zip(X, y))[:5]:
        print(f"  {'  '.join(f'{v:>10.1f}' for v in row)}   {label}")
    print("  ...")
    print("\n  Rules this obeys:")
    print("   * every row has the same number of values, in the same order")
    print("   * every value is a number")
    print("   * the label is kept OUT of X - it is the answer, not a feature")

    print("\nFeature set 2 - text turned into word counts")
    print("=" * 70)
    data = json.loads(REVIEWS.read_text(encoding="utf-8"))
    texts = [r["text"] for r in data["reviews"]]
    labels = ["positive" if r["rating"] >= 4 else "negative" for r in data["reviews"]]

    vocabulary = ["delivery", "quality", "late", "damaged", "great", "excellent", "slow"]
    Xt = build_text_features(texts, vocabulary)

    print("  vocabulary:", vocabulary)
    print()
    for text, vector, label in zip(texts, Xt, labels):
        print(f"  {str(vector):<26}{label:<10}{text[:40]}")
    print("\n  The text is gone. All that is left is a fixed-length list of numbers,")
    print("  which is exactly what a distance function or a model can work with.")
    print("  Word order is lost too - that is why this is called a BAG of words.")

    print("\nA feature that leaks the answer")
    print("=" * 70)
    print("  Imagine a 'staff_note' column reading 'reject - fraud'.")
    print("  Train on it and you score 100% in testing and fail in production,")
    print("  because that note is only written AFTER the decision is known.")
    print("  Ask of every feature: would we really have this value at")
    print("  prediction time? If not, drop it.")

    print("\nChecklist for a feature set")
    print("-" * 70)
    for line in [
        "all values numeric (encode categories, see 3_4e)",
        "same features, same order, every row",
        "scaled if the ranges differ wildly (3_3d)",
        "no missing values left unhandled (3_1e)",
        "labels held separately from features",
        "nothing that leaks the answer",
    ]:
        print("  [ ]", line)
