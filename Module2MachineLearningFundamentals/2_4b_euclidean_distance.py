"""
PCEI Module 2 - Objective 2.4 (B)
Computing Euclidean distance in Python

One idea: many ML algorithms (k-NN, k-means) measure how SIMILAR two items
are by the straight-line (Euclidean) distance between their feature lists:

    distance = sqrt( (a1-b1)^2 + (a2-b2)^2 + ... + (an-bn)^2 )

Run:  python 2_4b_euclidean_distance.py
Uses only the Python standard library.
"""

import math


def euclidean_distance(a, b):
    """Distance between two equal-length lists of numbers - written by hand."""
    if len(a) != len(b):
        raise ValueError("points must have the same number of features")
    total = 0
    for x, y in zip(a, b):
        total += (x - y) ** 2
    return math.sqrt(total)


if __name__ == "__main__":
    print("Euclidean distance")
    print("=" * 52)

    # 2 features - easy to picture on a graph (a 3-4-5 triangle)
    p, q = (1, 2), (4, 6)
    print(f"2-D: {p} to {q}")
    print(f"  differences: {q[0]-p[0]} and {q[1]-p[1]}")
    print(f"  sqrt(3^2 + 4^2) = sqrt(25) = {euclidean_distance(p, q)}")

    # Many features - same formula, just more terms
    alice = [5, 3, 4, 1, 2]   # ratings of 5 films
    bob = [4, 3, 5, 1, 1]
    carl = [1, 5, 1, 5, 4]
    print("\n5-D film ratings:")
    print(f"  Alice-Bob : {euclidean_distance(alice, bob):.2f}  (similar taste)")
    print(f"  Alice-Carl: {euclidean_distance(alice, carl):.2f}  (different taste)")

    # The standard library can do it too
    print(f"\nmath.dist(alice, bob) = {math.dist(alice, bob):.2f}  (same result)")
    print("Smaller distance = more similar. Distance 0 = identical.")
