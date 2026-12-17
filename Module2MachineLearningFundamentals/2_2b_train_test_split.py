"""
PCEI Module 2 - Objective 2.2 (B)
Why we split data into a TRAINING set and a TESTING set

One idea: a model must be judged on data it has NEVER SEEN. Otherwise a
model that simply memorises the training data looks perfect but fails on
new data.

We compare two models on the same data:
  * a "memoriser" that stores every training example in a lookup table
  * a simple threshold rule that has to generalise

Run:  python 2_2b_train_test_split.py
Uses only the Python standard library.
"""

import random

random.seed(3)

# (hours_studied, passed?) with a little real-world noise
DATA = [(round(random.uniform(0, 10), 1), None) for _ in range(60)]
DATA = [(h, (h + random.gauss(0, 1.2)) >= 5) for h, _ in DATA]


def train_test_split(rows, test_fraction=0.25):
    rows = rows[:]
    random.shuffle(rows)              # shuffle so both sets are representative
    cut = int(len(rows) * (1 - test_fraction))
    return rows[:cut], rows[cut:]


class Memoriser:
    """Remembers every training answer exactly. Has to GUESS for anything new."""
    def fit(self, rows):
        self.table = dict(rows)
    def predict(self, hours):
        if hours in self.table:
            return self.table[hours]
        return random.choice([True, False])


class ThresholdRule:
    """Learns one number: pass if hours >= threshold."""
    def fit(self, rows):
        self.t = max({h for h, _ in rows}, key=lambda t: score_rule(t, rows))
    def predict(self, hours):
        return hours >= self.t


def score_rule(t, rows):
    return sum((h >= t) == passed for h, passed in rows)


def accuracy(model, rows):
    return sum(model.predict(h) == passed for h, passed in rows) / len(rows)


if __name__ == "__main__":
    train, test = train_test_split(DATA)
    print("Training set vs testing set")
    print("=" * 52)
    print(f"{len(DATA)} rows -> {len(train)} for TRAINING, {len(test)} held back for TESTING\n")

    print(f"{'model':<14} {'train accuracy':>15} {'test accuracy':>14}")
    for model in (Memoriser(), ThresholdRule()):
        model.fit(train)
        print(f"{type(model).__name__:<14} {accuracy(model, train):>15.0%} {accuracy(model, test):>14.0%}")

    print("\nThe memoriser looks best on data it has seen - and worst on")
    print("new data. Only the TEST score tells us how a model will really")
    print("perform. Never test on the data you trained on.")
