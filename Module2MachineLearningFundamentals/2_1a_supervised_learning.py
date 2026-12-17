"""
PCEI Module 2 - Objective 2.1 (A, C)
Supervised learning

One idea: in SUPERVISED learning every training example comes with the
correct answer (a LABEL). The algorithm learns the link between the
inputs (features) and the labels, then predicts labels for new inputs.

Example: tell apples from oranges using weight (g) and skin smoothness
(0 = very bumpy, 10 = very smooth).

Run:  python 2_1a_supervised_learning.py
Uses only the Python standard library.
"""

# Labeled training data: (weight_g, smoothness, LABEL)
TRAINING_DATA = [
    (150, 9, "apple"), (170, 8, "apple"), (140, 9, "apple"), (160, 7, "apple"),
    (200, 3, "orange"), (220, 2, "orange"), (190, 4, "orange"), (210, 3, "orange"),
]


def train(data):
    """Learn the 'typical' fruit of each label: the average of its features."""
    sums = {}
    for weight, smooth, label in data:
        s = sums.setdefault(label, [0, 0, 0])
        s[0] += weight
        s[1] += smooth
        s[2] += 1
    return {label: (w / n, sm / n) for label, (w, sm, n) in sums.items()}


def predict(model, weight, smooth):
    """Predict the label whose typical fruit is closest to this one."""
    def distance(centre):
        # weight is divided by 10 so both features are on a similar scale
        return ((weight - centre[0]) / 10) ** 2 + (smooth - centre[1]) ** 2
    return min(model, key=lambda label: distance(model[label]))


if __name__ == "__main__":
    print("Supervised learning: learn from LABELED examples")
    print("=" * 52)
    model = train(TRAINING_DATA)
    for label, (w, s) in model.items():
        print(f"Learned typical {label:<6}: weight {w:.0f} g, smoothness {s:.1f}")

    print("\nPredicting labels for NEW, unlabeled fruit:")
    for weight, smooth in [(155, 8), (205, 3), (180, 6)]:
        print(f"  weight {weight} g, smoothness {smooth} -> {predict(model, weight, smooth)}")

    print("\nKey point: the labels ('apple', 'orange') in the training data")
    print("are what make this SUPERVISED - the data 'supervises' the learning.")
    print("Typical tasks: classification (spam?) and regression (price?).")
