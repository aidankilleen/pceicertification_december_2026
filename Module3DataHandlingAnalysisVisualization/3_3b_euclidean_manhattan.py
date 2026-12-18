"""
PCEI Module 3 - Objective 3.3 (B)
Euclidean and Manhattan distance

One idea: two ways to measure how far apart two vectors are.
EUCLIDEAN is the straight line ("as the crow flies"): sqrt of the summed
squared differences. MANHATTAN is the city-block walk: the summed absolute
differences. Smaller means more similar either way.

Run:  python 3_3b_euclidean_manhattan.py
Uses only the Python standard library (math).
"""

import math


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def manhattan(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


if __name__ == "__main__":
    print("The two formulas, on a 3-4-5 triangle")
    print("=" * 62)
    p, q = (1, 2), (4, 6)
    print(f"  p = {p}, q = {q}")
    print(f"  differences: {q[0] - p[0]} across and {q[1] - p[1]} up")
    print(f"  Euclidean : sqrt(3^2 + 4^2) = sqrt(25) = {euclidean(p, q)}")
    print(f"  Manhattan : |3| + |4|       = {manhattan(p, q)}")
    print("  The straight line is always shorter than (or equal to) the block walk.")

    print("\nA picture of the difference")
    print("-" * 62)
    print("    q .___ ")
    print("      |  /|      Manhattan goes along the grid lines (3 + 4 = 7)")
    print("      | / |      Euclidean cuts the corner (5.0)")
    print("    p ./__|")

    print("\nSame formulas, more features")
    print("-" * 62)
    alice = [5, 3, 4, 1, 2]        # film ratings
    bob = [4, 3, 5, 1, 1]
    carl = [1, 5, 1, 5, 4]
    print(f"{'pair':<14}{'Euclidean':<14}Manhattan")
    for name, other in (("Alice-Bob", bob), ("Alice-Carl", carl)):
        print(f"{name:<14}{euclidean(alice, other):<14.2f}{manhattan(alice, other)}")
    print("Both agree: Alice is far closer to Bob than to Carl.")

    print("\nThe standard library has them too")
    print("-" * 62)
    print("math.dist(alice, bob) ->", f"{math.dist(alice, bob):.2f}", "(Euclidean, Python 3.8+)")

    print("\nWhich should you use?")
    print("-" * 62)
    print("  Euclidean  - the default; features are continuous and comparable")
    print("  Manhattan  - many features, or features measured on a grid/count scale;")
    print("               it is less dominated by one very large difference")

    print("\nThe trap: distance is meaningless on unscaled features")
    print("-" * 62)
    # weight in grams swamps sweetness on a 1-10 scale
    f1 = [172, 7.2]
    f2 = [140, 9.1]
    print(f"  fruit A {f1}, fruit B {f2}")
    print(f"  weight differs by {abs(f1[0] - f2[0])}, sweetness by {abs(f1[1] - f2[1]):.1f}")
    print(f"  Euclidean distance = {euclidean(f1, f2):.2f}")
    print("  ...and that number is almost entirely the weight. Sweetness is ignored.")
    print("  Normalise first - see 3_3d and 3_3f.")
