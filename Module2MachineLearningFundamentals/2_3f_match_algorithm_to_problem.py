"""
PCEI Module 2 - Objective 2.3 (B)
Matching algorithms to problem types

One idea: each algorithm family suits a type of problem. Decide first
WHAT you want out (a number? a category? groups?) and whether you have
labels - then choose the algorithm.

Run:  python 2_3f_match_algorithm_to_problem.py
Uses only the Python standard library.
"""

ALGORITHMS = {
    "Linear model": ("predict a NUMBER (regression)", "learned formula / straight line", "labels needed"),
    "Decision tree": ("classify, with EXPLAINABLE rules", "chain of yes/no rules", "labels needed"),
    "k-NN": ("classify by SIMILARITY", "distance to nearest examples + vote", "labels needed"),
    "k-means": ("GROUP unlabeled data (clustering)", "distance to cluster centres", "no labels"),
    "Naive Bayes": ("classify TEXT (spam, sentiment)", "word probabilities", "labels needed"),
    "Rule-based system": ("simple tasks with KNOWN rules", "hand-written if/else rules", "no training"),
}

PROBLEMS = [
    ("Estimate the price of a used car from its mileage", "Linear model"),
    ("Explain to a customer why their loan was refused", "Decision tree"),
    ("Recommend the closest-matching product to one a user liked", "k-NN"),
    ("Split 10,000 shoppers into 4 marketing segments", "k-means"),
    ("Filter spam from an inbox", "Naive Bayes"),
    ("Flag orders over EUR 10,000 for manual approval", "Rule-based system"),
]

if __name__ == "__main__":
    print("Algorithm families at a glance")
    print("=" * 88)
    print(f"{'Algorithm':<18} {'Best for':<36} {'How it predicts':<36} Data")
    for name, (use, how, data) in ALGORITHMS.items():
        print(f"{name:<18} {use:<36} {how:<36} {data}")

    print("\nMatching problems to algorithms")
    print("=" * 88)
    for problem, algorithm in PROBLEMS:
        print(f"{problem:<62} -> {algorithm}")
    print("\nMemory aid: k-NN -> classification, k-means -> clustering.")
