"""
PCEI Module 3 - Objective 3.6 (C)
The role of preprocessing in an AI workflow

One idea: preprocessing belongs in a FUNCTION, not scattered through a
notebook. The same steps, in the same order, must run on training data, on
test data and on every row the live system later sees - otherwise the model
meets data it was never prepared for.

Run:  python 3_6c_preprocessing_pipeline.py
Uses only the Python standard library (csv, statistics).
"""

import csv
import statistics
from pathlib import Path

HERE = Path(__file__).parent
DIRTY = HERE / "data" / "students_dirty.csv"

NUMERIC = ["year_group", "score", "attendance_pct"]
WORDS_TO_NUMBERS = {"five": 5, "six": 6, "eighty-three": 83}


# --------------------------------------------------------------------------
# Step functions: each does ONE thing and returns the rows plus a note.
# --------------------------------------------------------------------------
def standardise_text(rows):
    for row in rows:
        row["name"] = row["name"].strip().title()
        row["subject"] = row["subject"].strip().title()
        row["attendance_pct"] = row["attendance_pct"].strip().rstrip("%")
    return rows, "text trimmed, cased, % signs removed"


def convert_numbers(rows):
    for row in rows:
        for field in NUMERIC:
            text = str(row[field]).strip().lower()
            if text in WORDS_TO_NUMBERS:
                text = str(WORDS_TO_NUMBERS[text])
            try:
                row[field] = int(text)
            except ValueError:
                row[field] = None
    return rows, "numeric columns converted, failures set to None"


def drop_impossible(rows):
    for row in rows:
        if row["score"] is not None and not 0 <= row["score"] <= 100:
            row["score"] = None
    return rows, "scores outside 0-100 set to None"


def drop_unusable(rows):
    kept = [r for r in rows
            if r["name"] and r["score"] is not None and r["attendance_pct"] is not None]
    return kept, f"{len(rows) - len(kept)} unusable row(s) dropped"


def deduplicate(rows):
    seen, kept = set(), []
    for row in rows:
        key = (row["name"], row["subject"], row["score"])
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept, f"{len(rows) - len(kept)} duplicate row(s) dropped"


PIPELINE = [standardise_text, convert_numbers, drop_impossible, drop_unusable, deduplicate]


def preprocess(rows, verbose=True):
    """Run every step in order. The ORDER matters - see the note at the end."""
    for step in PIPELINE:
        before = len(rows)
        rows, note = step(rows)
        if verbose:
            print(f"  {step.__name__:<20}{before:>3} -> {len(rows):<4} {note}")
    return rows


def fit_scaler(rows, fields):
    """Learn min and max from the TRAINING rows only."""
    return {field: (min(r[field] for r in rows), max(r[field] for r in rows))
            for field in fields}


def apply_scaler(rows, scaler):
    """Apply the LEARNED numbers - never recompute them on new data."""
    out = []
    for row in rows:
        scaled = dict(row)
        for field, (low, high) in scaler.items():
            scaled[field] = 0.0 if high == low else (row[field] - low) / (high - low)
        out.append(scaled)
    return out


if __name__ == "__main__":
    with open(DIRTY, newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    print("Running the pipeline")
    print("=" * 74)
    clean = preprocess(raw)
    print(f"\n  {len(raw)} rows in -> {len(clean)} rows out")
    print("  (3_4f kept only 5 from the same file: it discarded 'five' and")
    print("   'eighty-three' instead of translating them. Preprocessing choices")
    print("   decide how much data survives - so write them down.)")

    print("\nFitting the scaler on the training rows")
    print("-" * 74)
    train = clean[:4]
    test = clean[4:]
    scaler = fit_scaler(train, ["score", "attendance_pct"])
    for field, (low, high) in scaler.items():
        print(f"  {field:<16}min {low}, max {high}   (learned from {len(train)} training rows)")

    train_scaled = apply_scaler(train, scaler)
    test_scaled = apply_scaler(test, scaler)

    print("\nTRAIN, scaled with those numbers")
    print("-" * 74)
    for row in train_scaled:
        print(f"  {row['name']:<18}score {row['score']:.2f}   attendance {row['attendance_pct']:.2f}")

    print("\nTEST, scaled with the SAME numbers")
    print("-" * 74)
    for row in test_scaled:
        print(f"  {row['name']:<18}score {row['score']:.2f}   attendance {row['attendance_pct']:.2f}")
    outside = [r for r in test_scaled if not 0 <= r["score"] <= 1]
    print(f"\n  {len(outside)} test value(s) fall outside 0-1. That is CORRECT and expected:")
    print("  a test score above the training maximum scales above 1. Rescaling")
    print("  the test set on its own min/max would hide that and leak information")
    print("  about data the model is not supposed to have seen.")

    print("\nWhy a pipeline rather than loose code")
    print("=" * 74)
    for line in [
        "the same steps run on training, test and live data - no drift between them",
        "the order is fixed and visible (see below)",
        "each step is small enough to test on its own",
        "a new colleague can read five function names and know what happens",
        "re-running it on next month's file is one call, not an afternoon",
    ]:
        print("  *", line)

    print("\n  Order matters. Convert types BEFORE range-checking (you cannot")
    print("  compare 'eighty-three' to 100), and standardise text BEFORE")
    print("  deduplicating (otherwise 'Niamh Kelly' and 'niamh kelly' survive")
    print("  as two different people).")
