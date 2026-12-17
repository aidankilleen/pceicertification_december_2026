"""
PCEI Module 2 - Objective 2.5 (B, E)
Precision and recall

One idea: two questions about the positive class:
  PRECISION = TP / (TP + FP)  "When the model says YES, how often is it right?"
  RECALL    = TP / (TP + FN)  "Of all the real YES cases, how many did it find?"

Raising one usually lowers the other - so choose based on which mistake
is worse for YOUR problem.

Run:  python 2_5c_precision_recall.py
Uses only the Python standard library.
"""

# Model scores (0-1) for 12 patients, and whether they actually have the disease
PATIENTS = [
    (0.95, True), (0.90, True), (0.80, False), (0.75, True), (0.60, True),
    (0.55, False), (0.40, True), (0.35, False), (0.20, False), (0.15, False),
    (0.10, False), (0.05, False),
]


def precision_recall(threshold):
    tp = sum(score >= threshold and sick for score, sick in PATIENTS)
    fp = sum(score >= threshold and not sick for score, sick in PATIENTS)
    fn = sum(score < threshold and sick for score, sick in PATIENTS)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return tp, fp, fn, precision, recall


if __name__ == "__main__":
    print("Precision and recall for a disease test")
    print("=" * 62)
    print("A patient is flagged 'sick' if the model score >= threshold.\n")
    print(f"{'threshold':>9} {'TP':>3} {'FP':>3} {'FN':>3} {'precision':>10} {'recall':>7}")
    for t in (0.85, 0.70, 0.50, 0.30):
        tp, fp, fn, p, r = precision_recall(t)
        print(f"{t:>9} {tp:>3} {fp:>3} {fn:>3} {p:>10.0%} {r:>7.0%}")

    print("\nHigh threshold -> few flags, mostly right: HIGH precision, LOW recall.")
    print("Low threshold  -> many flags, finds most cases: HIGH recall, LOW precision.")
    print("\nWhich matters more?")
    print("  Disease screening: missing a sick patient (FN) is worse -> favour RECALL")
    print("  Spam filter: losing a real email (FP) is worse         -> favour PRECISION")
