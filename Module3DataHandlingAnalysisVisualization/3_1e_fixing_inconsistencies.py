"""
PCEI Module 3 - Objective 3.1 (D)
Finding and correcting basic data inconsistencies

One idea: real files are messy. Before any analysis, fix four things -
whitespace and casing, missing values, values of the wrong type, and duplicate
rows - and KEEP A RECORD of every change you make.

Run:  python 3_1e_fixing_inconsistencies.py
Uses only the Python standard library. Reads data/students_dirty.csv.
"""

import csv
from pathlib import Path

HERE = Path(__file__).parent
DIRTY = HERE / "data" / "students_dirty.csv"

WORDS_TO_NUMBERS = {"five": 5, "six": 6, "eighty-three": 83}


def clean_rows(rows):
    """Return (clean_rows, dropped_rows, log_of_changes)."""
    clean, dropped, log = [], [], []
    seen = set()

    for line_no, original in enumerate(rows, start=2):   # line 1 is the header
        row = dict(original)

        # 1. whitespace and casing
        row["name"] = row["name"].strip().title()
        row["subject"] = row["subject"].strip().title()

        # 2. a row with no name identifies nobody
        if not row["name"]:
            dropped.append((line_no, "no name", row))
            continue

        # 3. percentages written as '93%'
        row["attendance_pct"] = row["attendance_pct"].strip().rstrip("%")

        # 4. numbers written as words
        for field in ("year_group", "score"):
            text = row[field].strip().lower()
            if text in WORDS_TO_NUMBERS:
                log.append(f"line {line_no}: {field} {row[field]!r} -> {WORDS_TO_NUMBERS[text]}")
                row[field] = str(WORDS_TO_NUMBERS[text])

        # 5. missing values: keep the row, mark the field as None
        for field in ("score", "attendance_pct"):
            text = row[field].strip()
            if text == "":
                log.append(f"line {line_no}: {field} is missing -> None")
                row[field] = None
            else:
                row[field] = int(text)

        row["year_group"] = int(row["year_group"])

        # 6. values outside the possible range (910 is a typo for 91)
        if row["score"] is not None and not 0 <= row["score"] <= 100:
            log.append(f"line {line_no}: score {row['score']} is outside 0-100 -> None")
            row["score"] = None

        # 7. duplicates: the same person, subject and score twice
        key = (row["name"], row["subject"], row["score"])
        if key in seen:
            dropped.append((line_no, "duplicate", row))
            continue
        seen.add(key)

        clean.append(row)

    return clean, dropped, log


if __name__ == "__main__":
    with open(DIRTY, newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    print("Before cleaning")
    print("=" * 68)
    for row in raw[:6]:
        print(" ", row)
    print(f"  ... {len(raw)} rows in total, and every value is a string")

    clean, dropped, log = clean_rows(raw)

    print("\nChanges made")
    print("-" * 68)
    for line in log:
        print(" ", line)

    print("\nRows dropped")
    print("-" * 68)
    for line_no, why, row in dropped:
        print(f"  line {line_no}: {why} ({row['name'] or '(blank)'})")

    print("\nAfter cleaning")
    print("-" * 68)
    print(f"{'name':<18}{'yr':<5}{'subject':<10}{'score':<9}attendance")
    for row in clean:
        score = "missing" if row["score"] is None else row["score"]
        att = "missing" if row["attendance_pct"] is None else row["attendance_pct"]
        print(f"{row['name']:<18}{row['year_group']:<5}{row['subject']:<10}{str(score):<9}{att}")

    usable = [r for r in clean if r["score"] is not None]
    print(f"\n{len(raw)} rows in -> {len(clean)} kept -> {len(usable)} with a usable score")
    print("\nMissing is NOT the same as zero. Marking a value None keeps the rest of")
    print("the row and keeps a false 0 out of your averages (see 3_2a).")
