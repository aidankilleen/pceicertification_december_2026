"""
PCEI Module 3 - Objective 3.5 (A)
Bar charts: comparing categories

One idea: a bar chart compares a value across CATEGORIES. The bars are
separate because the categories are separate, and the y-axis must start at
zero or the comparison lies.

Run:  python 3_5b_bar_chart.py
Requires: matplotlib, pandas. Saves charts/3_5b_bar_chart.png.
Set PCEI_SHOW=0 to save without opening the window.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"
OUT = HERE / "charts" / "3_5b_bar_chart.png"

if __name__ == "__main__":
    df = pd.read_csv(STUDENTS)
    means = df.groupby("name")["score"].mean().sort_values(ascending=False)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5))

    # --- vertical bars, truncated axis vs honest axis --------------------
    by_subject = df.groupby("subject")["score"].mean()
    left.bar(by_subject.index, by_subject.values, color=["#4C72B0", "#55A868"])
    left.set_ylim(0, 100)                       # honest: start at zero
    left.set_title("Mean score by subject")
    left.set_ylabel("Mean score (0-100)")
    for x, value in enumerate(by_subject.values):
        left.text(x, value + 2, f"{value:.1f}", ha="center")

    # --- horizontal bars: better when labels are long --------------------
    right.barh(means.index[::-1], means.values[::-1], color="#C44E52")
    right.set_xlim(0, 100)
    right.set_title("Mean score by student")
    right.set_xlabel("Mean score (0-100)")

    fig.suptitle("Bar charts compare categories")
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print("saved", OUT.relative_to(HERE))

    print("\nThe numbers behind the chart")
    print("=" * 62)
    print(by_subject.round(1).to_string())
    print()
    print(means.round(1).to_string())

    print("\nChoices made in this chart, and why")
    print("-" * 62)
    print("  * bar() for vertical, barh() for horizontal. Use barh when the")
    print("    category names are long - no tilted, unreadable labels")
    print("  * bars SORTED by value, so the ranking is obvious at a glance")
    print("  * the axis starts at ZERO. Starting it at 70 would make a 4-point")
    print("    gap look enormous. That is the most common dishonest chart")
    print("  * value labels added with .text() where the exact number matters")

    print("\nBar chart or histogram?")
    print("-" * 62)
    print("  bar chart - one bar per CATEGORY (subject, county, model)")
    print("  histogram - bars are RANGES of one numeric column (see 3_5c)")
    print("  The giveaway: histogram bars touch, bar-chart bars have gaps.")

    if os.environ.get("PCEI_SHOW", "1") != "0":
        plt.show()
    plt.close(fig)
