"""
PCEI Module 2 - Objective 2.2 (A)
The machine learning workflow

One idea: every ML project follows the same steps, in order:

    1. COLLECT data  ->  2. CLEAN it  ->  3. SPLIT into train/test
    ->  4. TRAIN a model  ->  5. EVALUATE on test data  ->  6. INFERENCE

Each step is a separate function below so you can see the whole pipeline.
Scenario: predict whether a student passes from hours studied.

Run:  python 2_2a_ml_workflow_pipeline.py
Uses only the Python standard library.
"""

import random

random.seed(7)


def collect():
    """1. COLLECT: raw records, as they might arrive from a form or file."""
    raw = [
        "1.0,fail", "2.0,fail", "2.5,fail", "3.0,fail", "3.5,fail", "4.0,fail",
        "4.5,pass", "5.0,pass", "5.5,pass", "6.0,pass", "7.0,pass", "8.0,pass",
        "9.0,pass", "1.5,fail", ",pass", "6.5,PASS", "abc,fail", "7.5,pass",
        "3.2,fail", "5.2,pass",
    ]
    print(f"1. COLLECT : {len(raw)} raw records")
    return raw


def clean(raw):
    """2. CLEAN: drop unusable rows, fix formats, convert types."""
    rows = []
    for line in raw:
        hours_text, label = line.split(",")
        try:
            hours = float(hours_text)          # convert text -> number
        except ValueError:
            continue                           # missing or invalid -> drop
        rows.append((hours, label.strip().lower()))  # 'PASS' -> 'pass'
    print(f"2. CLEAN   : {len(rows)} usable rows ({len(raw) - len(rows)} dropped)")
    return rows


def split(rows, test_fraction=0.25):
    """3. SPLIT: shuffle, then keep some rows back for testing."""
    rows = rows[:]
    random.shuffle(rows)
    cut = int(len(rows) * (1 - test_fraction))
    train, test = rows[:cut], rows[cut:]
    print(f"3. SPLIT   : {len(train)} training rows, {len(test)} test rows")
    return train, test


def accuracy(threshold, rows):
    return sum((h >= threshold) == (lab == "pass") for h, lab in rows) / len(rows)


def train_model(train):
    """4. TRAIN: find the pass/fail threshold that fits the training data best."""
    threshold = max(sorted({h for h, _ in train}), key=lambda t: accuracy(t, train))
    print(f"4. TRAIN   : learned rule 'pass if hours >= {threshold}'"
          f" (train accuracy {accuracy(threshold, train):.0%})")
    return threshold


def evaluate(threshold, test):
    """5. EVALUATE: measure performance on data the model has NOT seen."""
    acc = accuracy(threshold, test)
    print(f"5. EVALUATE: test accuracy {acc:.0%}")
    return acc


def inference(threshold, new_hours):
    """6. INFERENCE: use the trained model on brand-new inputs."""
    print("6. INFERENCE:")
    for h in new_hours:
        print(f"     {h} hours -> {'pass' if h >= threshold else 'fail'}")


if __name__ == "__main__":
    print("The machine learning workflow, step by step")
    print("=" * 52)
    data = clean(collect())
    train_rows, test_rows = split(data)
    model = train_model(train_rows)
    evaluate(model, test_rows)
    inference(model, [2.2, 4.8, 8.5])
    print("\nIn real projects the loop repeats: if evaluation is poor, go back,")
    print("collect more/better data, clean it again, or try another model.")
