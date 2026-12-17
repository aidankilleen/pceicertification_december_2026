"""
PCEI Module 2 - Objective 2.2 (C, D)
Common data issues: missing values, outliers, inconsistent types

One idea: real data is messy. Before training, find and fix the problems,
because a model learns from whatever it is given - including mistakes.

Run:  python 2_2c_common_data_issues.py
Uses only the Python standard library.
"""

from statistics import median

RAW_PATIENTS = [
    {"id": 1, "age": 34, "temp_c": 36.8},
    {"id": 2, "age": None, "temp_c": 37.1},       # MISSING value
    {"id": 3, "age": "45", "temp_c": 38.2},       # number stored as TEXT
    {"id": 4, "age": 29, "temp_c": "37,0"},       # wrong decimal format
    {"id": 5, "age": 250, "temp_c": 36.5},        # OUTLIER (impossible age)
    {"id": 6, "age": "forty", "temp_c": 36.9},    # INCONSISTENT type
    {"id": 7, "age": 51, "temp_c": None},         # MISSING value
    {"id": 8, "age": 62, "temp_c": 39.0},
]

VALID_RANGES = {"age": (0, 120), "temp_c": (30.0, 45.0)}


def to_number(value):
    """Try to turn a value into a float. Return None if impossible."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "."))
        except ValueError:
            return None
    return None


def find_issues(rows):
    print("Problems found:")
    for row in rows:
        for field in ("age", "temp_c"):
            value = row[field]
            number = to_number(value)
            low, high = VALID_RANGES[field]
            if value is None:
                print(f"  id {row['id']}: {field} is MISSING")
            elif number is None:
                print(f"  id {row['id']}: {field}={value!r} cannot be read as a number")
            elif not isinstance(value, (int, float)):
                print(f"  id {row['id']}: {field}={value!r} is TEXT, not a number")
            elif not low <= number <= high:
                print(f"  id {row['id']}: {field}={value} is an OUTLIER (valid {low}-{high})")


def clean(rows):
    """Convert types, treat outliers as missing, then fill gaps with the median."""
    cleaned = []
    for row in rows:
        new = {"id": row["id"]}
        for field, (low, high) in VALID_RANGES.items():
            number = to_number(row[field])
            new[field] = number if number is not None and low <= number <= high else None
        cleaned.append(new)
    for field in VALID_RANGES:
        fill = median(r[field] for r in cleaned if r[field] is not None)
        for r in cleaned:
            if r[field] is None:
                r[field] = fill
                r[field + "_filled"] = True
    return cleaned


if __name__ == "__main__":
    print("Common data issues")
    print("=" * 52)
    find_issues(RAW_PATIENTS)
    print("\nAfter cleaning (gaps filled with the median, marked *):")
    for r in clean(RAW_PATIENTS):
        age = f"{r['age']:.0f}{'*' if r.get('age_filled') else ''}"
        temp = f"{r['temp_c']:.1f}{'*' if r.get('temp_c_filled') else ''}"
        print(f"  id {r['id']}: age {age:<4} temp {temp}")
    print("\nOptions for missing values: drop the row, fill with a typical value")
    print("(mean/median), or ask for the real value. Always record what you did.")
