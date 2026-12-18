"""
PCEI Module 3 - Objective 3.4 (E)
Feature selection versus feature extraction

One idea: two different ways to cut a dataset down to useful features.
SELECTION keeps a subset of the columns you already have. EXTRACTION builds
NEW columns out of the old ones. Selection keeps the meaning; extraction
often loses it but can capture more in fewer columns.

Run:  python 3_4e_feature_selection_vs_extraction.py
Requires: pandas
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"

if __name__ == "__main__":
    df = pd.read_csv(STUDENTS)
    df["student_id"] = range(1001, 1001 + len(df))

    print("The raw columns")
    print("=" * 70)
    print(" ", list(df.columns))

    print("\nFEATURE SELECTION - keep some columns, drop the rest")
    print("=" * 70)
    print("  name       -> drop. An identifier, not a property of the work.")
    print("  student_id -> drop. A row number tells a model nothing.")
    print("  year_group -> keep. Might matter.")
    print("  subject    -> keep, but it is text: encode it first.")
    print("  score      -> this is the LABEL here, not a feature.")
    print("  attendance -> keep.")
    selected = df[["year_group", "subject", "attendance_pct"]]
    print("\n", list(selected.columns))

    print("\n  Encoding the text column (one column per category, 0/1)")
    print("-" * 70)
    encoded = pd.get_dummies(selected, columns=["subject"], dtype=int)
    print(encoded.head(4).to_string(index=False))
    print("  This is 'one-hot encoding'. It is still SELECTION: no information")
    print("  was combined, the same column was just written in a numeric form.")

    print("\nFEATURE EXTRACTION - build new columns from the old ones")
    print("=" * 70)
    wide = df.pivot_table(index="name", columns="subject", values="score")
    extracted = pd.DataFrame({
        "mean_score": wide.mean(axis=1).round(1),
        "score_gap": (wide["Maths"] - wide["Science"]).abs(),
        "best_subject": wide.idxmax(axis=1),
    })
    print(extracted.head(5).to_string())
    print("\n  Two score columns became three new ones that say something the")
    print("  originals did not: typical level, how uneven, and which is stronger.")
    print("  No original column survives unchanged. That is extraction.")

    print("\nSide by side")
    print("=" * 70)
    print(f"  {'':<14}{'SELECTION':<30}EXTRACTION")
    rows = [
        ("does what", "keeps a subset of columns", "creates new columns"),
        ("columns after", "a subset of the originals", "new, combined ones"),
        ("meaning", "kept - 'attendance_pct'", "often lost - 'component 1'"),
        ("examples", "drop IDs, drop duplicates,", "mean of columns, ratios,"),
        ("", "keep top correlated columns", "PCA, embeddings, bag of words"),
    ]
    for label, a, b in rows:
        print(f"  {label:<14}{a:<30}{b}")

    print("\n  Both reduce the number of columns, which:")
    print("   * speeds up training")
    print("   * reduces overfitting (fewer chances to memorise noise)")
    print("   * makes the model easier to explain - selection much more so")

    print("\n  Worth knowing: the bag of words in 3_3e is feature EXTRACTION")
    print("  (text -> counts), and the embeddings in Module 4 are too.")
