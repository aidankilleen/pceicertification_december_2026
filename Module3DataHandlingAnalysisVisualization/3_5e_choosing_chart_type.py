"""
PCEI Module 3 - Objective 3.5 (D)
Choosing the right chart for the question

One idea: the chart type follows from the QUESTION, not from the data.
Trend over time -> line. Compare categories -> bar. Shape of one column ->
histogram. Relationship between two numeric columns -> scatter.

Run:  python 3_5e_choosing_chart_type.py
Requires: matplotlib, pandas. Saves charts/3_5e_choosing_chart_type.png.
Set PCEI_SHOW=0 to save without opening the window.
"""

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
WEATHER = HERE / "data" / "weather_galway.csv"
STUDENTS = HERE / "data" / "students.csv"
OUT = HERE / "charts" / "3_5e_choosing_chart_type.png"

if __name__ == "__main__":
    with open(WEATHER, newline="", encoding="utf-8") as f:
        weather = list(csv.DictReader(f))
    months = [r["month"] for r in weather]
    temps = [float(r["mean_temp_c"]) for r in weather]
    df = pd.read_csv(STUDENTS)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    line, bar, hist, scatter = axes.flat

    # 1. Is it going up or down over time?  -> LINE
    line.plot(months, temps, marker="o", color="#4C72B0")
    line.set_title("Q: how does temperature change over the year?\nA: line chart")
    line.set_xlabel("Month")
    line.set_ylabel("Mean temp (C)")

    # 2. Which category is biggest? -> BAR
    by_subject = df.groupby("subject")["score"].mean()
    bar.bar(by_subject.index, by_subject.values, color="#55A868")
    bar.set_ylim(0, 100)
    bar.set_title("Q: which subject scores higher?\nA: bar chart")
    bar.set_ylabel("Mean score")

    # 3. What does this one column look like? -> HISTOGRAM
    hist.hist(df["score"], bins=8, color="#C44E52", edgecolor="white")
    hist.set_title("Q: how are the scores spread out?\nA: histogram")
    hist.set_xlabel("Score")
    hist.set_ylabel("Number of students")

    # 4. Do two numeric columns move together? -> SCATTER
    scatter.scatter(df["attendance_pct"], df["score"], color="#8172B3")
    scatter.set_title("Q: does attendance relate to score?\nA: scatter plot")
    scatter.set_xlabel("Attendance (%)")
    scatter.set_ylabel("Score")

    fig.suptitle("The question decides the chart", fontsize=14)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print("saved", OUT.relative_to(HERE))

    print("The decision table")
    print("=" * 74)
    table = [
        ("Change over time or another ordered scale", "Line chart", "months, days, epochs"),
        ("Compare a value across categories", "Bar chart", "mean score by subject"),
        ("Shape/spread of ONE numeric column", "Histogram", "all exam scores"),
        ("Relationship between TWO numeric columns", "Scatter plot", "attendance vs score"),
        ("Spread and outliers, several groups", "Box plot", "scores by year group"),
        ("Parts of a whole, very few parts", "Stacked bar", "pass/fail split"),
    ]
    print(f"  {'Question':<42}{'Chart':<14}Example")
    for question, chart, example in table:
        print(f"  {question:<42}{chart:<14}{example}")

    print("\nA note on pie charts")
    print("-" * 74)
    print("  People judge angles badly. With more than three slices a pie is")
    print("  harder to read than the bar chart that replaces it. Use a bar chart.")

    print("\nWhat the scatter panel says here")
    print("-" * 74)
    corr = df["attendance_pct"].corr(df["score"])
    print(f"  correlation between attendance and score: {corr:+.2f}")
    print("  The points rise from left to right, so the two move together.")
    print("  That is NOT proof that attendance causes the score - a scatter")
    print("  shows association, never cause.")

    if os.environ.get("PCEI_SHOW", "1") != "0":
        plt.show()
    plt.close(fig)
