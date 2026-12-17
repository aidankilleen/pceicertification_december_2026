"""
PCEI Module 2 - Objective 2.1 (A, C)
Unsupervised learning

One idea: in UNSUPERVISED learning there are NO labels. The algorithm
looks for structure in the data on its own - typically GROUPS (clusters)
of similar items. A human then interprets what the groups mean.

Example: group shop customers by (visits per month, average spend in EUR).

Run:  python 2_1b_unsupervised_learning.py
Uses only the Python standard library.
"""

import math

# Unlabeled data: (visits_per_month, average_spend_eur) - no answers given!
CUSTOMERS = {
    "Ann": (2, 15), "Ben": (3, 12), "Cara": (1, 18), "Dan": (2, 10),
    "Eve": (12, 85), "Finn": (10, 95), "Gail": (11, 70), "Hugh": (14, 90),
}


def group_by_nearest_seed(data):
    """Very simple grouping:
    1. pick the two customers who are furthest apart as 'seeds'
    2. put every customer in the group of the seed they are closest to
    """
    names = list(data)
    seed_a, seed_b = max(
        ((a, b) for a in names for b in names if a < b),
        key=lambda pair: math.dist(data[pair[0]], data[pair[1]]),
    )
    groups = {seed_a: [], seed_b: []}
    for name in names:
        nearest = min(groups, key=lambda seed: math.dist(data[name], data[seed]))
        groups[nearest].append(name)
    return list(groups.values())


if __name__ == "__main__":
    print("Unsupervised learning: find structure WITHOUT labels")
    print("=" * 52)
    for i, group in enumerate(group_by_nearest_seed(CUSTOMERS), start=1):
        members = ", ".join(f"{n}{CUSTOMERS[n]}" for n in group)
        print(f"Group {i}: {members}")

    print("\nThe algorithm found two groups but cannot NAME them.")
    print("A human interprets them, e.g. 'occasional shoppers' vs 'loyal")
    print("big spenders' - and marketing can target each group differently.")
    print("Typical tasks: clustering, customer segmentation, anomaly detection.")
