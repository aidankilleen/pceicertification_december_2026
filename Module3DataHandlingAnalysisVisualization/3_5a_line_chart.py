"""
PCEI Module 3 - Objective 3.5 (A)
Line charts: showing change over time

One idea: a line chart is for data with a natural ORDER - usually time. The
line itself says "these points are connected", so never use one for unordered
categories.

Run:  python 3_5a_line_chart.py
Requires: matplotlib. Saves charts/3_5a_line_chart.png and opens a window.
Set PCEI_SHOW=0 to save without opening the window.
"""

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
WEATHER = HERE / "data" / "weather_galway.csv"
OUT = HERE / "charts" / "3_5a_line_chart.png"


def load_weather():
    with open(WEATHER, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    months = [r["month"] for r in rows]
    temps = [float(r["mean_temp_c"]) for r in rows]
    sun = [int(r["sunshine_hours"]) for r in rows]
    return months, temps, sun


if __name__ == "__main__":
    months, temps, sun = load_weather()

    # Two panels side by side: one line, then two lines on one axis.
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    # --- the simplest possible line chart -------------------------------
    left.plot(months, temps, marker="o")
    left.set_title("Mean temperature by month")
    left.set_xlabel("Month")
    left.set_ylabel("Temperature (C)")
    left.grid(True, alpha=0.3)

    # --- two series, so a legend is needed ------------------------------
    right.plot(months, temps, marker="o", label="Mean temp (C)")
    right.plot(months, [h / 10 for h in sun], marker="s", linestyle="--",
               label="Sunshine (hours / 10)")
    right.set_title("Temperature and sunshine")
    right.set_xlabel("Month")
    right.set_ylabel("Value")
    right.legend()
    right.grid(True, alpha=0.3)

    fig.suptitle("Galway monthly weather (teaching data)")
    fig.tight_layout()

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print("saved", OUT.relative_to(HERE))

    print("\nWhat to notice in the chart")
    print("=" * 62)
    print("  * the temperature curve rises to a summer peak and falls again -")
    print("    seasonal, not a straight-line trend")
    print("  * sunshine peaks in May, before the warmest month")
    print("  * the second panel needed a LEGEND as soon as it had two lines")
    print("  * sunshine was divided by 10 to share one y-axis. Say so in the")
    print("    label, or a reader will misread the numbers")

    print("\nThe four calls worth memorising")
    print("-" * 62)
    print("  plt.plot(x, y)       draw")
    print("  plt.title(...)       say what it is")
    print("  plt.xlabel/ylabel    say what the axes are, WITH UNITS")
    print("  plt.legend()         needed as soon as there are two series")

    print("\nWhen NOT to use a line chart")
    print("-" * 62)
    print("  Categories have no order, so a line between 'Maths' and 'Science'")
    print("  would imply a journey that does not exist. Use a bar chart (3_5b).")

    if os.environ.get("PCEI_SHOW", "1") != "0":
        plt.show()
    plt.close(fig)
