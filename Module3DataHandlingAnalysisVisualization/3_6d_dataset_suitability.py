"""
PCEI Module 3 - Objective 3.6 (D, E)
Deciding whether a dataset is suitable for training

One idea: before training anything, run five checks - size, class balance,
diversity, label consistency and completeness - and give a verdict of GO,
FIX FIRST or STOP. Saying "this data cannot answer that question" is a
legitimate, and often the most valuable, outcome.

Run:  python 3_6d_dataset_suitability.py
Uses only the Python standard library (collections).
"""

from collections import Counter

MIN_ROWS_PER_CLASS = 50
MIN_MINORITY_SHARE = 0.10


def check_dataset(name, rows, label_field="label", expected_labels=None):
    """rows: list of dicts. Returns (verdict, list of findings)."""
    findings = []
    labels = [r[label_field] for r in rows]
    counts = Counter(labels)

    # 1. size
    if len(rows) < 100:
        findings.append(("STOP", f"only {len(rows)} rows - far too few to train or to test"))
    elif len(rows) < 500:
        findings.append(("FIX", f"{len(rows)} rows is thin; expect an unreliable test score"))

    # 2. class balance
    if len(counts) < 2:
        findings.append(("STOP", f"only one class present: {list(counts)}"))
    else:
        smallest, n = counts.most_common()[-1]
        share = n / len(rows)
        if n < MIN_ROWS_PER_CLASS:
            findings.append(("STOP", f"class '{smallest}' has only {n} example(s)"))
        elif share < MIN_MINORITY_SHARE:
            findings.append(("FIX", f"class '{smallest}' is {share:.1%} of the data - "
                                    "use precision/recall, not accuracy"))

    # 3. diversity of the input feature
    sources = Counter(r.get("source", "unknown") for r in rows)
    top_source, top_n = sources.most_common(1)[0]
    if top_source != "unknown" and top_n / len(rows) > 0.8:
        findings.append(("FIX", f"{top_n / len(rows):.0%} of rows come from '{top_source}' - "
                                "the model will not generalise beyond it"))

    # 4. label consistency
    if expected_labels is not None:
        unexpected = set(labels) - expected_labels
        if unexpected:
            findings.append(("FIX", f"labels outside the agreed set: {sorted(unexpected)}"))

    # 5. completeness
    missing = sum(1 for r in rows if any(v in (None, "") for v in r.values()))
    if missing:
        share = missing / len(rows)
        severity = "STOP" if share > 0.5 else "FIX"
        findings.append((severity, f"{missing} row(s) ({share:.0%}) have a missing value"))

    if any(s == "STOP" for s, _ in findings):
        verdict = "STOP - do not train on this"
    elif findings:
        verdict = "FIX FIRST - fixable, but not yet"
    else:
        verdict = "GO - suitable for a first model"
    return verdict, findings


def make_rows(n, label, source=("webmail", "work", "forum", "newsletter"), missing=0):
    """source may be one name, or several that the rows are spread across."""
    names = [source] if isinstance(source, str) else list(source)
    rows = [{"label": label, "source": names[i % len(names)], "text": "..."}
            for i in range(n)]
    for i in range(missing):
        rows[i]["text"] = ""
    return rows


if __name__ == "__main__":
    datasets = {
        "A. Spam filter, well built": (
            make_rows(700, "spam") + make_rows(900, "ham"),
            {"spam", "ham"},
        ),
        "B. Too small": (
            make_rows(30, "spam") + make_rows(42, "ham"),
            {"spam", "ham"},
        ),
        "C. Severe imbalance": (
            make_rows(1960, "ok") + make_rows(40, "fraud"),
            {"ok", "fraud"},
        ),
        "D. No diversity, messy labels": (
            make_rows(900, "positive", source="twitter")
            + make_rows(150, "negative", source="twitter")
            + make_rows(60, "Positive", source="forum", missing=20),
            {"positive", "negative"},
        ),
    }

    for name, (rows, expected) in datasets.items():
        verdict, findings = check_dataset(name, rows, expected_labels=expected)
        print(name)
        print("=" * 72)
        print(f"  {len(rows)} rows, classes: {dict(Counter(r['label'] for r in rows))}")
        if findings:
            for severity, message in findings:
                print(f"  [{severity:<4}] {message}")
        else:
            print("  no findings")
        print(f"  VERDICT: {verdict}\n")

    print("The five questions, in plain words")
    print("=" * 72)
    questions = [
        ("Enough?", "hundreds of examples of EVERY class, not just overall"),
        ("Balanced?", "a class under ~10% needs precision and recall, not accuracy"),
        ("Diverse?", "all from one source, one season, one shop? it will not generalise"),
        ("Consistent?", "'Positive' and 'positive' are two classes to a computer"),
        ("Complete?", "how much is missing, and is it missing for a REASON?"),
    ]
    for question, detail in questions:
        print(f"  {question:<14}{detail}")

    print("\nClean data and model performance, in one sentence")
    print("-" * 72)
    print("  A model can only learn the patterns that are actually in the data,")
    print("  so every fault in the data becomes a fault in the predictions -")
    print("  and no choice of algorithm will undo it.")

    print("\n  The honest answers when the verdict is STOP:")
    print("   * collect more or better data")
    print("   * narrow the question to one the data CAN answer")
    print("   * solve it with rules instead of a model")
    print("   * do not build it")
