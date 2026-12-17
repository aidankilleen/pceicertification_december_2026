"""
PCEI Module 2 - Objective 2.5 (B)
The confusion matrix

One idea: a CONFUSION MATRIX is a table that counts every combination of
ACTUAL label vs PREDICTED label. It shows not just HOW MANY mistakes a
model makes, but WHICH KIND.

For a yes/no (binary) problem it has four cells:

                     Predicted YES        Predicted NO
    Actual YES       True Positive (TP)   False Negative (FN)
    Actual NO        False Positive (FP)  True Negative (TN)

Run:  python 2_5b_confusion_matrix.py
Uses only the Python standard library.
"""

# Spam filter results on 20 emails (True = spam)
ACTUAL    = [True, True, True, True, True, True, True, True,
             False, False, False, False, False, False, False, False, False, False, False, False]
PREDICTED = [True, True, True, True, True, True, False, False,
             False, False, False, False, False, False, False, False, False, False, True, False]


def confusion_matrix(actual, predicted):
    tp = sum(a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))
    fp = sum(not a and p for a, p in zip(actual, predicted))
    tn = sum(not a and not p for a, p in zip(actual, predicted))
    return tp, fn, fp, tn


if __name__ == "__main__":
    tp, fn, fp, tn = confusion_matrix(ACTUAL, PREDICTED)
    print("Confusion matrix for a spam filter (20 emails)")
    print("=" * 56)
    print(f"{'':>18}{'Predicted SPAM':>16}{'Predicted NOT':>16}")
    print(f"{'Actual SPAM':>18}{tp:>13} TP{fn:>13} FN")
    print(f"{'Actual NOT SPAM':>18}{fp:>13} FP{tn:>13} TN")

    print(f"\nTP {tp}: spam correctly caught")
    print(f"TN {tn}: good email correctly delivered")
    print(f"FP {fp}: good email wrongly sent to spam  (false alarm)")
    print(f"FN {fn}: spam that slipped into the inbox (missed)")
    print(f"\nCorrect = TP + TN = {tp + tn}; mistakes = FP + FN = {fp + fn}")
    print(f"Accuracy = {tp + tn}/{len(ACTUAL)} = {(tp + tn) / len(ACTUAL):.0%}")
    print("The matrix shows WHICH mistakes - the basis for precision and recall.")
