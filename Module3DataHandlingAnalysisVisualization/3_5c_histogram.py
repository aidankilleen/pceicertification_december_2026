"""
PCEI Module 3 - Objective 3.5 (A, C)
Histograms: the shape of one numeric column

One idea: a histogram chops ONE numeric column into ranges (bins) and counts
how many values fall in each. It answers "what does this column look like?" -
is it bell-shaped, lopsided, split in two, full of outliers?

Run:  python 3_5c_histogram.py
Requires: matplotlib. Saves charts/3_5c_histogram.png.
Set PCEI_SHOW=0 to save without opening the window.
"""

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "charts" / "3_5c_histogram.png"

random.seed(42)          # same picture every run - see Module 6 on reproducibility

if __name__ == "__main__":
    # Four shapes you should be able to name on sight.
    bell = [random.gauss(50, 10) for _ in range(600)]
    skewed = [random.expovariate(1 / 30) for _ in range(600)]
    two_peaks = ([random.gauss(35, 5) for _ in range(300)]
                 + [random.gauss(75, 5) for _ in range(300)])
    with_outliers = [random.gauss(50, 8) for _ in range(590)] + [250] * 10

    panels = [
        ("Bell-shaped (normal)", bell, "mean and median agree; most values in the middle"),
        ("Right-skewed", skewed, "a long tail to the right pulls the MEAN above the median"),
        ("Two peaks (bimodal)", two_peaks, "two groups mixed together - the mean describes neither"),
        ("Outliers", with_outliers, "ten absurd values stretch the axis and flatten the rest"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (title, values, note) in zip(axes.flat, panels):
        ax.hist(values, bins=30, color="#4C72B0", edgecolor="white")
        ax.set_title(title)
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")

    fig.suptitle("Four distribution shapes, and what each one tells you")
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print("saved", OUT.relative_to(HERE))

    print("\nReading the four shapes")
    print("=" * 70)
    for title, values, note in panels:
        ordered = sorted(values)
        mean = sum(values) / len(values)
        median = ordered[len(ordered) // 2]
        print(f"  {title:<22}mean {mean:>7.1f}   median {median:>7.1f}")
        print(f"  {'':<22}{note}")

    print("\n  Where mean and median differ a lot, the distribution is")
    print("  lopsided or has outliers. That gap is a one-line health check.")

    print("\nChoosing the number of bins")
    print("-" * 70)
    print("  too few  - real structure is hidden (the two peaks merge into one)")
    print("  too many - every bar is 1 or 2 and the shape is lost in the noise")
    print("  plt.hist(values, bins=30) - try a few and look. There is no")
    print("  single right answer, which is why you should always say what you used.")

    print("\nWhy this matters before training a model")
    print("-" * 70)
    print("  * outliers visible here will dominate any distance calculation (3_3f)")
    print("  * a bimodal column often means two populations were mixed by mistake")
    print("  * a heavily skewed column may need a log transform")
    print("  * a column where every value is the same teaches a model nothing")

    if os.environ.get("PCEI_SHOW", "1") != "0":
        plt.show()
    plt.close(fig)
