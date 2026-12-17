"""
PCEI Module 2 - Objective 2.5 (C)
Identifying false positives and false negatives

One idea: label every prediction as TP, TN, FP or FN, and think about
what each mistake COSTS in the real world.
  FALSE POSITIVE (FP): model says YES, truth is NO  - a false alarm
  FALSE NEGATIVE (FN): model says NO,  truth is YES - a miss

Example: an airport scanner that flags bags containing prohibited items.

Run:  python 2_5d_false_positives_negatives.py
Uses only the Python standard library.
"""

# (bag_id, actually_prohibited, scanner_flagged)
BAGS = [
    ("B01", False, False), ("B02", True, True), ("B03", False, True),
    ("B04", False, False), ("B05", True, False), ("B06", False, False),
    ("B07", True, True), ("B08", False, True), ("B09", False, False),
]


def outcome(actual, predicted):
    if predicted and actual:
        return "TP", "correctly flagged"
    if not predicted and not actual:
        return "TN", "correctly cleared"
    if predicted and not actual:
        return "FP", "FALSE ALARM - innocent bag searched (delay, annoyance)"
    return "FN", "MISS - prohibited item got through (safety risk!)"


if __name__ == "__main__":
    print("False positives and false negatives - airport scanner")
    print("=" * 66)
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for bag, actual, flagged in BAGS:
        code, meaning = outcome(actual, flagged)
        counts[code] += 1
        print(f"{bag}: prohibited={str(actual):<5} flagged={str(flagged):<5} -> {code}  {meaning}")
    print(f"\nTotals: {counts}")
    print("\nHere a FN is far more costly than a FP, so the scanner should be")
    print("tuned to flag MORE bags (accept extra false alarms).")
    print("Memory aid: the second word is what the model SAID;")
    print("'false' means it was wrong.  False POSITIVE = wrongly said YES.")
