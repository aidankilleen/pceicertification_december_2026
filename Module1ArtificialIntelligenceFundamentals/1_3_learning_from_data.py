"""
PCEI Module 1 - Objective 1.3
Describe How AI Systems Learn From Data

Covers:
  1.3.A  The idea of learning from data
  1.3.B  Training vs inference
  1.3.C  Features, labels and how a simple model uses them
  1.3.D  Labeled vs unlabeled data
  1.3.E  Feedback loops in AI systems
  1.3.F  How data quality (noise, bias, gaps) affects learning

Scenario: predict whether a student PASSES an exam from the number of
hours they studied.

Run:  python 1_3_learning_from_data.py
Uses only the Python standard library.
"""

import random

random.seed(42)  # makes the "random" parts repeatable

# ---------------------------------------------------------------------------
# PART 1 - Features and labels (1.3.C, 1.3.D)
#
# FEATURE = an input value the model looks at (hours studied)
# LABEL   = the known correct answer we want to predict (pass / fail)
# LABELED data has both. UNLABELED data has features only.
# ---------------------------------------------------------------------------

# Labeled training data: (hours_studied, label)
TRAINING_DATA = [
    (1, "fail"), (2, "fail"), (2.5, "fail"), (3, "fail"), (4, "fail"),
    (4.5, "pass"), (5, "fail"), (5.5, "pass"), (6, "pass"), (7, "pass"),
    (8, "pass"), (9, "pass"), (3.5, "fail"), (6.5, "pass"), (10, "pass"),
]

# Separate labeled data we keep aside to check the model on unseen examples
TEST_DATA = [(1.5, "fail"), (3, "fail"), (4.8, "pass"), (5.2, "pass"),
             (7.5, "pass"), (2, "fail"), (8.5, "pass"), (4.2, "fail")]


# ---------------------------------------------------------------------------
# PART 2 - Training (1.3.A, 1.3.B)
#
# Our "model" is a single number: a threshold. If hours >= threshold
# predict "pass". TRAINING = trying candidate thresholds and keeping the
# one that makes the fewest mistakes on the labeled data.
# No one writes the threshold by hand - it is LEARNED from the data.
# ---------------------------------------------------------------------------


def predict(threshold, hours):
    return "pass" if hours >= threshold else "fail"


def accuracy(threshold, data):
    correct = sum(1 for hours, label in data if predict(threshold, hours) == label)
    return correct / len(data)


def train(data):
    candidates = sorted({hours for hours, _ in data})
    best_threshold, best_acc = None, -1
    for t in candidates:
        acc = accuracy(t, data)
        if acc > best_acc:
            best_threshold, best_acc = t, acc
    return best_threshold, best_acc


def demo_training_and_inference():
    print("=" * 62)
    print("PART 1-3: Features, labels, training and inference")
    print("=" * 62)
    print("Feature = hours studied | Label = pass/fail")
    print("First 5 labeled training rows:", TRAINING_DATA[:5])

    threshold, train_acc = train(TRAINING_DATA)
    print(f"\nTRAINING: learned rule -> 'pass if hours >= {threshold}'")
    print(f"Accuracy on training data: {train_acc:.0%}")
    print(f"Accuracy on unseen test data: {accuracy(threshold, TEST_DATA):.0%}")

    # INFERENCE: use the trained model on brand-new, UNLABELED inputs.
    print("\nINFERENCE on new students (no labels known):")
    for hours in [2, 4.6, 9]:
        print(f"  studied {hours:>4} h -> prediction: {predict(threshold, hours)}")
    print("Training happens once (slow, needs labels).")
    print("Inference happens every time we use the model (fast, no labels).\n")
    return threshold


# ---------------------------------------------------------------------------
# PART 3 - Learning from UNLABELED data (1.3.D)
# With no labels we cannot learn "pass/fail", but we can still find
# structure: here we split values into two natural groups at the biggest gap.
# ---------------------------------------------------------------------------


def demo_unlabeled():
    print("=" * 62)
    print("PART 4: Unlabeled data - finding groups without answers")
    print("=" * 62)
    hours = [1, 1.5, 2, 2.2, 2.5, 7, 7.5, 8, 8.2, 9]  # no labels!
    gaps = [(hours[i + 1] - hours[i], i) for i in range(len(hours) - 1)]
    _, split_at = max(gaps)
    group_a, group_b = hours[:split_at + 1], hours[split_at + 1:]
    print("Unlabeled values:", hours)
    print("Group A:", group_a)
    print("Group B:", group_b)
    print("The algorithm found two groups, but cannot NAME them -")
    print("a human must interpret them (e.g. 'light' vs 'heavy' studiers).\n")


# ---------------------------------------------------------------------------
# PART 4 - Feedback loops (1.3.E)
# A recommender shows the most-clicked article. Its outputs influence the
# next inputs (clicks), which influence the next outputs...
# ---------------------------------------------------------------------------


def demo_feedback_loop():
    print("=" * 62)
    print("PART 5: A feedback loop in a recommender")
    print("=" * 62)
    clicks = {"Sport": 10, "Science": 9, "Arts": 8}
    print("Start:", clicks)
    for day in range(1, 6):
        recommended = max(clicks, key=clicks.get)  # show the 'best' one
        # Users mostly click what they are shown
        clicks[recommended] += random.randint(5, 8)
        for other in clicks:
            if other != recommended:
                clicks[other] += random.randint(0, 1)
        print(f"Day {day}: recommended {recommended:<8} -> {clicks}")
    print("A tiny initial lead snowballs: the system's own output becomes")
    print("its next training data. Feedback can improve a system (learning")
    print("from user corrections) or amplify bias (as here).\n")


# ---------------------------------------------------------------------------
# PART 5 - Data quality (1.3.F)
# Retrain the same algorithm on damaged versions of the data and compare.
# ---------------------------------------------------------------------------


def demo_data_quality():
    print("=" * 62)
    print("PART 6: How data quality affects what is learned")
    print("=" * 62)

    # NOISE / labeling errors: flip some labels at random
    noisy = [(h, ("fail" if lab == "pass" else "pass") if random.random() < 0.3 else lab)
             for h, lab in TRAINING_DATA]

    # BIAS: data only collected from students who studied a lot
    biased = [(h, lab) for h, lab in TRAINING_DATA if h >= 5]

    # GAPS: missing the important middle range (3-7 hours)
    gappy = [(h, lab) for h, lab in TRAINING_DATA if h < 3 or h > 7]

    print(f"{'dataset':<10} {'rows':>4} {'learned threshold':>18} {'test accuracy':>14}")
    for name, data in [("clean", TRAINING_DATA), ("noisy", noisy),
                       ("biased", biased), ("gaps", gappy)]:
        t, _ = train(data)
        print(f"{name:<10} {len(data):>4} {t:>18} {accuracy(t, TEST_DATA):>14.0%}")
    print("\nSame algorithm, different data -> different (worse) models.")
    print("'Garbage in, garbage out': a model can only be as good as its data.\n")


if __name__ == "__main__":
    demo_training_and_inference()
    demo_unlabeled()
    demo_feedback_loop()
    demo_data_quality()
