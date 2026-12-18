"""
PCEI Module 3 - Objective 3.5 (B)
Titles, labels, legends and styling

One idea: a chart without a title, axis labels and units is not finished.
This script draws the SAME data twice - bare, then labelled - so the
difference is impossible to miss.

Run:  python 3_5d_customising_charts.py
Requires: matplotlib. Saves charts/3_5d_customising_charts.png.
Set PCEI_SHOW=0 to save without opening the window.
"""

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
WEATHER = HERE / "data" / "weather_galway.csv"
OUT = HERE / "charts" / "3_5d_customising_charts.png"

if __name__ == "__main__":
    with open(WEATHER, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    months = [r["month"] for r in rows]
    rain = [int(r["rainfall_mm"]) for r in rows]
    sun = [int(r["sunshine_hours"]) for r in rows]

    fig, (bare, dressed) = plt.subplots(1, 2, figsize=(13, 5))

    # --- before: everything a beginner leaves out ------------------------
    bare.plot(months, rain)
    bare.plot(months, sun)

    # --- after: the same two lines, finished -----------------------------
    dressed.plot(months, rain, marker="o", color="#4C72B0",
                 linewidth=2, label="Rainfall (mm)")
    dressed.plot(months, sun, marker="s", color="#DD8452", linewidth=2,
                 linestyle="--", label="Sunshine (hours)")

    dressed.set_title("Galway: rainfall and sunshine by month", fontsize=13, pad=12)
    dressed.set_xlabel("Month")
    dressed.set_ylabel("Millimetres / hours")
    dressed.legend(loc="upper right", frameon=True)
    dressed.grid(True, axis="y", alpha=0.3)
    dressed.set_ylim(0, 220)
    dressed.spines["top"].set_visible(False)
    dressed.spines["right"].set_visible(False)

    wettest = max(range(len(rain)), key=lambda i: rain[i])
    dressed.annotate("wettest month",
                     xy=(wettest, rain[wettest]),
                     xytext=(wettest - 4.2, rain[wettest] - 55),
                     arrowprops={"arrowstyle": "->"})

    bare.set_title("Before")
    dressed.set_title("After: Galway rainfall and sunshine by month")
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print("saved", OUT.relative_to(HERE))

    print("What the left-hand chart does not tell you")
    print("=" * 66)
    for question in [
        "What are these two lines?",
        "What is being measured, in what units?",
        "What is the subject of the chart at all?",
        "Which line is which?",
    ]:
        print("  -", question)

    print("\nWhat was added on the right, and the call that did it")
    print("-" * 66)
    added = [
        ("a title", "ax.set_title('...')"),
        ("axis labels with units", "ax.set_xlabel / ax.set_ylabel"),
        ("a legend", "ax.plot(..., label='...') then ax.legend()"),
        ("markers and line styles", "marker='o', linestyle='--'"),
        ("deliberate colours", "color='#4C72B0'"),
        ("a light y-grid", "ax.grid(True, axis='y', alpha=0.3)"),
        ("an axis starting at zero", "ax.set_ylim(0, 220)"),
        ("one callout", "ax.annotate(...)"),
    ]
    for what, how in added:
        print(f"  {what:<26}{how}")

    print("\nThe checklist before any chart leaves your screen")
    print("-" * 66)
    for item in [
        "title says what the chart shows",
        "both axes labelled, with units",
        "legend present if there is more than one series",
        "numeric axis starts at zero (or the break is stated)",
        "readable without the surrounding text",
        "colour is not the ONLY way to tell series apart (markers too)",
    ]:
        print("  [ ]", item)

    if os.environ.get("PCEI_SHOW", "1") != "0":
        plt.show()
    plt.close(fig)
