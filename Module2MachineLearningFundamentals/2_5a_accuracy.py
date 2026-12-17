"""
PCEI Module 2 - Objective 2.5 (A, E)
Calculating accuracy

One idea: ACCURACY = correct predictions / total predictions.
It is the simplest metric - but it can be misleading when one class is
much more common than the other (imbalanced data).

Run:  python 2_5a_accuracy.py
Uses only the Python standard library.
"""


def accuracy(actual, predicted):
    correct = sum(a == p for a, p in zip(actual, predicted))
    return correct, len(actual), correct / len(actual)


if __name__ == "__main__":
    print("Accuracy = correct / total")
    print("=" * 56)

    actual    = ["cat", "dog", "cat", "cat", "dog", "dog", "cat", "dog", "cat", "dog"]
    predicted = ["cat", "dog", "dog", "cat", "dog", "cat", "cat", "dog", "cat", "dog"]
    correct, total, acc = accuracy(actual, predicted)
    print("Actual   :", actual)
    print("Predicted:", predicted)
    print(f"Accuracy : {correct}/{total} = {acc:.0%}\n")

    # The accuracy trap: imbalanced data
    print("The accuracy trap - imbalanced data")
    print("-" * 56)
    actual_fraud = ["ok"] * 95 + ["fraud"] * 5        # only 5% are fraud
    lazy_model = ["ok"] * 100                          # never predicts fraud!
    correct, total, acc = accuracy(actual_fraud, lazy_model)
    print(f"A model that ALWAYS says 'ok' scores {acc:.0%} accuracy...")
    print("...yet it catches 0 of the 5 frauds - it is useless.")
    print("\nAlways compare accuracy with a simple baseline, and use precision")
    print("and recall (2_5c) when one class is rare.")
