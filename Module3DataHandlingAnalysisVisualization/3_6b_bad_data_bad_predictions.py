"""
PCEI Module 3 - Objective 3.6 (B)
How poor data quality produces inaccurate and biased predictions

One idea: the same k-NN classifier is trained four times on the same task -
clean data, noisy features, wrong labels, and a biased sample. Nothing about
the algorithm changes. Only the data does, and the accuracy falls each time.

Run:  python 3_6b_bad_data_bad_predictions.py
Uses only the Python standard library (random, math, collections).
"""

import math
import random
from collections import Counter

random.seed(42)

TRUE_RULE = 60          # a loan is approved if the score is 60 or more


def make_dataset(n):
    """Clean data: one feature, a clear rule, two equally sized groups."""
    rows = []
    for _ in range(n):
        score = random.uniform(0, 100)
        label = "approve" if score >= TRUE_RULE else "decline"
        rows.append(([score], label))
    return rows


def add_noise(rows, spread):
    return [([value + random.gauss(0, spread) for value in x], y) for x, y in rows]


def flip_labels(rows, fraction):
    out = []
    for x, y in rows:
        if random.random() < fraction:
            y = "decline" if y == "approve" else "approve"
        out.append((x, y))
    return out


def bias_sample(rows, borderline_from=30):
    """
    A realistic sampling fault: only OBVIOUS rejections were kept on file.
    Every declined applicant scoring above 30 is missing, so the training data
    has a hole in it between 30 and the real cut-off of 60.
    """
    return [(x, y) for x, y in rows
            if y == "approve" or x[0] < borderline_from]


def knn_predict(train, point, k=5):
    nearest = sorted(train, key=lambda row: math.dist(row[0], point))[:k]
    return Counter(label for _, label in nearest).most_common(1)[0][0]


def evaluate(train, test):
    correct = sum(knn_predict(train, x) == y for x, y in test)
    return correct / len(test)


if __name__ == "__main__":
    train_clean = make_dataset(300)
    test_clean = make_dataset(200)          # the test set is ALWAYS clean reality

    experiments = [
        ("clean data", train_clean),
        ("noisy features (sd 15)", add_noise(train_clean, 15)),
        ("10% of labels wrong", flip_labels(train_clean, 0.10)),
        ("30% of labels wrong", flip_labels(train_clean, 0.30)),
        ("biased sample (obvious declines only)", bias_sample(train_clean)),
    ]

    print("Same algorithm, same test set, different training data")
    print("=" * 72)
    print(f"  {'training data':<40}{'rows':<8}{'accuracy':<11}bar")
    results = {}
    for name, train in experiments:
        accuracy = evaluate(train, test_clean)
        results[name] = accuracy
        bar = "#" * round(accuracy * 40)
        print(f"  {name:<40}{len(train):<8}{accuracy:>7.1%}    {bar}")

    print("\nWhat each fault did")
    print("-" * 72)
    print("  noisy features  - the measurement is blurred, so cases near the")
    print("                    60 boundary fall on the wrong side")
    print("  wrong labels    - the model faithfully learns the wrong rule.")
    print("                    At 10% a vote of 5 neighbours mostly absorbs it;")
    print("                    at 30% it cannot, and the boundary moves. This is")
    print("                    the hardest fault to spot, because the data looks")
    print("                    perfectly well formed")
    print("  biased sample   - the headline accuracy looks survivable. It is not:")
    print("                    one group of applicants is failed almost entirely")

    print("\nThe biased sample, looked at properly")
    print("=" * 72)
    biased = experiments[-1][1]
    counts = Counter(label for _, label in biased)
    print(f"  training mix: {dict(counts)} ({len(biased)} rows)")
    print("  Only applicants who were OBVIOUSLY unsuitable (score under 30)")
    print("  were kept on file among the declines. Borderline rejections -")
    print("  the hard, interesting cases - were never recorded.")

    def accuracy_on(rows):
        return sum(knn_predict(biased, x) == y for x, y in rows) / len(rows) if rows else 0.0

    approve_tests = [(x, y) for x, y in test_clean if y == "approve"]
    obvious_declines = [(x, y) for x, y in test_clean if y == "decline" and x[0] < 30]
    borderline_declines = [(x, y) for x, y in test_clean if y == "decline" and x[0] >= 30]

    print(f"\n  overall accuracy                        : {evaluate(biased, test_clean):>6.1%}")
    print(f"  on applicants who should be approved    : {accuracy_on(approve_tests):>6.1%}")
    print(f"  on OBVIOUS declines (score under 30)    : {accuracy_on(obvious_declines):>6.1%}")
    print(f"  on BORDERLINE declines (score 30-60)    : {accuracy_on(borderline_declines):>6.1%}")
    print(f"     ({len(borderline_declines)} people in the test set)")

    print("\n  One headline number hid a group the model fails almost completely.")
    print("  Nobody in that range was ever shown to it, so it waves most of")
    print("  them through - barely better than tossing a coin.")
    print("  That is BIAS: it came from how the data was COLLECTED, not from")
    print("  the algorithm, and no amount of tuning will fix it.")
    print("  Always break accuracy down by group before you trust it.")

    print("\nThe lesson")
    print("=" * 72)
    print("  'Garbage in, garbage out' is not a slogan, it is arithmetic.")
    print(f"  Clean data scored {results['clean data']:.1%}. The same code on")
    print(f"  30% mislabelled data scored {results['30% of labels wrong']:.1%}.")
    print("  No change of algorithm would have recovered that. Time spent on")
    print("  data quality beats time spent tuning the model.")
