"""
PCEI Module 3 - Objective 3.6 (A)
Auditing a dataset for common data problems

One idea: an audit is a short, repeatable report. For every column, count what
is missing, what is duplicated, what is out of range, and which labels are
inconsistent - then say plainly whether the data is fit to use.

Run:  python 3_6a_data_quality_audit.py
Requires: pandas. Reads data/students_dirty.csv.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DIRTY = HERE / "data" / "students_dirty.csv"

EXPECTED_SUBJECTS = {"Maths", "Science"}
VALID_RANGES = {"score": (0, 100), "attendance_pct": (0, 100), "year_group": (1, 6)}


def audit(df):
    """Return a list of findings, each (severity, column, message)."""
    findings = []

    # 1. missing values, including cells holding only whitespace
    for column in df.columns:
        blank = df[column].isna() | (df[column].astype(str).str.strip() == "")
        if blank.any():
            findings.append(("missing", column, f"{blank.sum()} of {len(df)} rows empty"))

    # 2. exact duplicate rows
    duplicates = df.duplicated()
    if duplicates.any():
        findings.append(("duplicate", "(whole row)", f"{duplicates.sum()} exact duplicate row(s)"))

    # 3. values that will not convert to a number
    for column in VALID_RANGES:
        numeric = pd.to_numeric(df[column], errors="coerce")
        bad = numeric.isna() & (df[column].astype(str).str.strip() != "")
        if bad.any():
            examples = df.loc[bad, column].tolist()
            findings.append(("type", column, f"{bad.sum()} non-numeric value(s): {examples}"))

        # 4. numbers outside the possible range
        low, high = VALID_RANGES[column]
        out = numeric.notna() & ~numeric.between(low, high)
        if out.any():
            findings.append(("range", column,
                             f"{out.sum()} value(s) outside {low}-{high}: "
                             f"{numeric[out].tolist()}"))

    # 5. inconsistent category labels
    subjects = set(df["subject"].dropna().str.strip())
    unexpected = subjects - EXPECTED_SUBJECTS
    if unexpected:
        findings.append(("label", "subject",
                         f"{len(unexpected)} spelling(s) outside {sorted(EXPECTED_SUBJECTS)}: "
                         f"{sorted(unexpected)}"))

    # 6. formatting noise: stray spaces, % signs, mixed case
    for column in df.columns:
        text = df[column].astype(str)
        issues = []
        if (text != text.str.strip()).any():
            issues.append("leading/trailing spaces")
        if text.str.contains("%").any():
            issues.append("a % sign inside a value")
        if issues:
            findings.append(("format", column, ", ".join(issues)))

    return findings


if __name__ == "__main__":
    df = pd.read_csv(DIRTY, dtype=str, keep_default_na=False)

    print("DATA QUALITY AUDIT - students_dirty.csv")
    print("=" * 72)
    print(f"  {len(df)} rows, {len(df.columns)} columns: {list(df.columns)}")

    findings = audit(df)

    print(f"\n{len(findings)} findings")
    print("-" * 72)
    print(f"  {'type':<11}{'column':<17}detail")
    for severity, column, message in findings:
        print(f"  {severity:<11}{column:<17}{message}")

    counts = {}
    for severity, _, _ in findings:
        counts[severity] = counts.get(severity, 0) + 1

    print("\nFindings by type")
    print("-" * 72)
    for severity in ("missing", "duplicate", "type", "range", "label", "format"):
        print(f"  {severity:<11}{counts.get(severity, 0)}")

    print("\nHow much data survives?")
    print("-" * 72)
    clean = df.drop_duplicates()
    clean = clean[clean["name"].str.strip() != ""]
    for column in VALID_RANGES:
        clean[column] = pd.to_numeric(clean[column].str.rstrip("%"), errors="coerce")
    usable = clean.dropna(subset=list(VALID_RANGES))
    usable = usable[usable["score"].between(0, 100)]
    print(f"  {len(df)} rows -> {len(usable)} fully usable ({len(usable) / len(df):.0%})")

    print("\nVERDICT")
    print("=" * 72)
    print("  NOT fit for training as it stands. Two separate jobs follow:")
    print("   1. clean what you have (3_1e, 3_4f, 3_6c)")
    print("   2. report the faults to whoever owns the data, because the real")
    print("      fix is upstream - a form that rejects 'eighty-three' and a")
    print("      database that stores attendance as a number, not '93%'")
    print("\n  Run this audit again after cleaning. An audit you cannot repeat")
    print("  is an opinion, not a check.")
