"""
PCEI Module 3 - Objective 3.4 (F)
Why data preparation comes before training

One idea: a model can only learn from what you hand it. This script runs the
full preparation sequence on the dirty file - clean, encode, scale, split -
and shows the row count falling at each step and the model refusing to train
on the raw data at all.

Run:  python 3_4f_preparation_before_training.py
Requires: pandas
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DIRTY = HERE / "data" / "students_dirty.csv"

if __name__ == "__main__":
    df = pd.read_csv(DIRTY)

    print("Step 0 - what pandas made of the raw file")
    print("=" * 70)
    print(df.dtypes.astype(str).to_string())
    print(f"\n  {len(df)} rows. score came in as '{df['score'].dtype}' - TEXT, because")
    print("  one value is 'eighty-three'. Any arithmetic on it fails:")
    print("  df['score'].mean() would raise TypeError.")

    print("\nStep 1 - types and obvious formatting")
    print("-" * 70)
    df["name"] = df["name"].str.strip().str.title()
    df["subject"] = df["subject"].str.strip().str.title()
    df["attendance_pct"] = pd.to_numeric(
        df["attendance_pct"].astype(str).str.rstrip("%"), errors="coerce")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["year_group"] = pd.to_numeric(df["year_group"], errors="coerce")
    print("  pd.to_numeric(..., errors='coerce') turns anything unparseable into NaN")
    print(df.dtypes.astype(str).to_string())

    print("\nStep 2 - impossible values")
    print("-" * 70)
    out_of_range = df["score"] > 100
    print(f"  {out_of_range.sum()} score(s) above 100 -> NaN")
    df.loc[out_of_range, "score"] = pd.NA
    df["score"] = pd.to_numeric(df["score"])

    print("\nStep 3 - duplicates and blank identifiers")
    print("-" * 70)
    before = len(df)
    df = df.drop_duplicates()
    print(f"  drop_duplicates(): {before} -> {len(df)} rows")
    before = len(df)
    df = df[df["name"].str.strip() != ""]
    print(f"  blank names dropped: {before} -> {len(df)} rows")

    print("\nStep 4 - missing values: count them, then decide")
    print("-" * 70)
    print(df.isna().sum().to_string())
    print("\n  Three choices, and the choice must be deliberate:")
    print("   * drop the row        - safe, but you lose data")
    print("   * fill with the mean  - keeps the row, flattens real variation")
    print("   * leave it and use a model that handles missing values")
    model_df = df.dropna(subset=["score", "attendance_pct", "year_group"])
    print(f"\n  dropna on the three needed columns: {len(df)} -> {len(model_df)} rows")

    print("\nStep 5 - encode text, scale numbers")
    print("-" * 70)
    X = pd.get_dummies(model_df[["year_group", "attendance_pct", "subject"]],
                       columns=["subject"], dtype=int)
    for column in ("year_group", "attendance_pct"):
        low, high = X[column].min(), X[column].max()
        X[column] = 0.0 if high == low else (X[column] - low) / (high - low)
    y = model_df["score"]
    print(X.round(2).to_string(index=False))
    print("\n  Every value is now a number, and every column runs 0 to 1.")

    print("\nStep 6 - split before you train")
    print("-" * 70)
    cut = int(len(X) * 0.75)
    print(f"  train on {cut} rows, test on {len(X) - cut}")
    print("  (with this little data a real project would use cross-validation)")

    print("\nThe arithmetic of this file")
    print("=" * 70)
    print(f"  12 rows in the CSV -> {len(model_df)} usable rows: a {1 - len(model_df) / 12:.0%} loss.")
    print("  That number is the real finding here. It is worth reporting to")
    print("  whoever owns the data, because the fix belongs upstream - in the")
    print("  form or the database - not in your cleaning script.")
    print("\n  Garbage in, garbage out. Preparation IS the modelling work:")
    print("  on most projects it takes longer than training the model.")
