"""
PCEI Module 3 - Objective 3.5 (C, E)
Using charts to judge data quality and ML readiness

One idea: four faults that are easy to miss in a table are obvious in a
chart - an outlier, a class imbalance, a missing-data pattern, and a gap
between training and live data. Plot before you model.

Run:  python 3_5f_charts_for_data_quality.py
Requires: matplotlib. Saves charts/3_5f_charts_for_data_quality.png.
Set PCEI_SHOW=0 to save without opening the window.
"""

import os
import random
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "charts" / "3_5f_charts_for_data_quality.png"

random.seed(7)

if __name__ == "__main__":
    # 1. a sensor that fails to -999 instead of reporting "no reading"
    readings = [round(random.gauss(21, 1.5), 1) for _ in range(120)]
    for i in (17, 56, 93):
        readings[i] = -999

    # 2. a classifier dataset where one class barely exists
    classes = ["ok"] * 940 + ["fraud"] * 60

    # 3. missing values concentrated in one column
    columns = ["age", "income", "postcode", "last_login"]
    missing_pct = [2, 41, 3, 5]

    # 4. training data older and lower than live data (drift)
    train_amounts = [random.gauss(40, 9) for _ in range(400)]
    live_amounts = [random.gauss(62, 12) for _ in range(400)]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    a, b, c, d = axes.flat

    a.scatter(range(len(readings)), readings, s=14, color="#4C72B0")
    a.set_title("1. Outliers: a sensor's error code")
    a.set_xlabel("Reading number")
    a.set_ylabel("Temperature (C)")

    counts = [classes.count("ok"), classes.count("fraud")]
    b.bar(["ok", "fraud"], counts, color=["#55A868", "#C44E52"])
    b.set_title("2. Class imbalance")
    b.set_ylabel("Rows")
    for x, value in enumerate(counts):
        b.text(x, value + 15, str(value), ha="center")

    c.barh(columns, missing_pct, color="#DD8452")
    c.set_title("3. Missing values by column")
    c.set_xlabel("% missing")

    d.hist(train_amounts, bins=30, alpha=0.65, label="training", color="#4C72B0")
    d.hist(live_amounts, bins=30, alpha=0.65, label="live", color="#C44E52")
    d.set_title("4. Training data vs live data (drift)")
    d.set_xlabel("Transaction amount")
    d.set_ylabel("Count")
    d.legend()

    fig.suptitle("Four data-quality problems a chart finds in seconds", fontsize=14)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print("saved", OUT.relative_to(HERE))

    print("1. Outliers")
    print("=" * 70)
    print(f"  mean WITH the -999 readings   : {statistics.mean(readings):>8.2f} C")
    clean = [r for r in readings if r > -100]
    print(f"  mean WITHOUT them             : {statistics.mean(clean):>8.2f} C")
    print("  -999 is not a temperature, it is a sensor saying 'no reading'.")
    print("  In a table of 120 numbers you might not spot it. On a chart it")
    print("  is three points sitting a thousand units below everything else.")

    print("\n2. Class imbalance")
    print("-" * 70)
    print(f"  ok {counts[0]}, fraud {counts[1]} -> fraud is {counts[1] / sum(counts):.1%} of rows")
    print("  A model that always predicts 'ok' scores 94% accuracy and catches")
    print("  no fraud at all. Use precision and recall (Module 2, objective 2.5).")

    print("\n3. Missing values")
    print("-" * 70)
    for column, pct in zip(columns, missing_pct):
        print(f"  {column:<12}{'#' * (pct // 2)} {pct}%")
    print("  41% of income is missing. Ask WHY before filling it in: if higher")
    print("  earners skip the question, the gap is not random and filling it")
    print("  with the mean builds the bias straight into the model.")

    print("\n4. Drift")
    print("-" * 70)
    print(f"  training mean {statistics.mean(train_amounts):.1f}, "
          f"live mean {statistics.mean(live_amounts):.1f}")
    print("  The model was trained on a world that no longer exists. Accuracy")
    print("  on the old test set stays high while live performance falls.")

    print("\nThe habit to build")
    print("=" * 70)
    print("  Plot every column before you model: a histogram for each numeric")
    print("  column, a bar chart of counts for each category column. It takes")
    print("  two minutes and it catches most of what goes wrong later.")

    if os.environ.get("PCEI_SHOW", "1") != "0":
        plt.show()
    plt.close(fig)
