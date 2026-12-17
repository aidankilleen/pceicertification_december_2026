"""
PCEI Module 2 - Objective 2.3 (A, B, C)
k-Nearest Neighbours (k-NN)

One idea: k-NN predicts the label of a new item by finding the k most
SIMILAR (closest) items in the training data and taking a VOTE among
their labels. There is no real "training" - it just stores the examples.

Use for: classification (e.g. which fruit, which film genre).
Example: is a new animal a cat or a dog, from (weight_kg, ear_length_cm)?

Run:  python 2_3c_k_nearest_neighbours.py
Uses only the Python standard library.
"""

import math
from collections import Counter

ANIMALS = [
    ((4.0, 6.5), "cat"), ((3.5, 7.0), "cat"), ((5.0, 6.0), "cat"), ((4.5, 7.5), "cat"),
    ((20.0, 10.0), "dog"), ((25.0, 12.0), "dog"), ((8.0, 8.0), "dog"), ((30.0, 11.0), "dog"),
]

if __name__ == "__main__":
    new_animal = (6.0, 7.2)
    k = 3
    print(f"k-NN: classify new animal {new_animal} using k = {k}")
    print("=" * 56)

    # Step 1: measure the distance from the new item to EVERY known item
    distances = [(math.dist(new_animal, features), label, features)
                 for features, label in ANIMALS]

    # Step 2: sort by distance - closest first
    distances.sort()
    print("Distances to all known animals (closest first):")
    for i, (d, label, features) in enumerate(distances):
        marker = "  <- neighbour" if i < k else ""
        print(f"  {str(features):<13} {label:<4} distance {d:5.2f}{marker}")

    # Step 3: majority vote among the k nearest
    votes = Counter(label for _, label, _ in distances[:k])
    print(f"\nVotes from the {k} nearest: {dict(votes)}")
    print(f"Prediction: {votes.most_common(1)[0][0]}")
    print("\nHow it predicts: by DISTANCE - 'you are like your neighbours'.")
    print("Use an odd k for two classes to avoid tied votes.")
