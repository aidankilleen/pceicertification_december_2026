"""
PCEI Module 3 - Objective 3.3 (C)
Normalising numbers into a 0-1 range

One idea: MIN-MAX normalisation rescales a column so its smallest value
becomes 0 and its largest becomes 1:

    scaled = (value - minimum) / (maximum - minimum)

After it, every feature counts equally in a distance calculation.

Run:  python 3_3d_normalisation.py
Uses only the Python standard library (csv, statistics).
"""

import csv
import statistics
from pathlib import Path

HERE = Path(__file__).parent
FRUIT = HERE / "data" / "fruit.csv"


def min_max_scale(values):
    low, high = min(values), max(values)
    if high == low:                      # every value identical - avoid /0
        return [0.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def standardise(values):
    """z-score: how many standard deviations from the mean. Mean 0, stdev 1."""
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    if sd == 0:
        return [0.0 for _ in values]
    return [(v - mean) / sd for v in values]


def load_column(path, column):
    with open(path, newline="", encoding="utf-8") as f:
        return [float(row[column]) for row in csv.DictReader(f)]


if __name__ == "__main__":
    weights = load_column(FRUIT, "weight_g")
    sweetness = load_column(FRUIT, "sweetness")

    print("Two columns on completely different scales")
    print("=" * 66)
    print(f"  weight_g : min {min(weights):>6.1f}  max {max(weights):>6.1f}"
          f"  range {max(weights) - min(weights):>6.1f}")
    print(f"  sweetness: min {min(sweetness):>6.1f}  max {max(sweetness):>6.1f}"
          f"  range {max(sweetness) - min(sweetness):>6.1f}")
    print("  A 1-unit change in sweetness is huge. A 1-gram change is nothing.")
    print("  Untouched, weight would decide every distance on its own.")

    print("\nMin-max normalisation to 0-1")
    print("-" * 66)
    w_scaled = min_max_scale(weights)
    s_scaled = min_max_scale(sweetness)
    print(f"{'weight_g':>10}{'-> 0-1':>10}{'sweetness':>12}{'-> 0-1':>10}")
    for i in range(6):
        print(f"{weights[i]:>10.1f}{w_scaled[i]:>10.2f}{sweetness[i]:>12.1f}{s_scaled[i]:>10.2f}")
    print("  ...")
    print(f"  both columns now run {min(w_scaled):.0f} to {max(w_scaled):.0f}")

    print("\nWorked by hand")
    print("-" * 66)
    value = weights[0]
    low, high = min(weights), max(weights)
    print(f"  ({value:.0f} - {low:.0f}) / ({high:.0f} - {low:.0f})"
          f" = {value - low:.0f} / {high - low:.0f} = {(value - low) / (high - low):.3f}")

    print("\nThe other common choice: standardisation (z-score)")
    print("-" * 66)
    z = standardise(weights)
    print(f"  mean {statistics.mean(z):.3f}, stdev {statistics.stdev(z):.3f}")
    print(f"  first three z-scores: {[round(v, 2) for v in z[:3]]}")
    print("  negative = below the mean, positive = above it, no fixed range")

    print("\nMin-max or z-score?")
    print("-" * 66)
    print("  min-max  - you need a fixed 0-1 range; data has no extreme outliers")
    print("  z-score  - data is roughly bell-shaped, or outliers would squash")
    print("             everything else into a tiny part of the 0-1 range")

    print("\nThe rule nobody should break")
    print("-" * 66)
    print("  Work out min and max on the TRAINING data only, then apply those")
    print("  same numbers to the test data. Scaling with the test set's own")
    print("  min/max leaks information about data the model should not have seen.")
