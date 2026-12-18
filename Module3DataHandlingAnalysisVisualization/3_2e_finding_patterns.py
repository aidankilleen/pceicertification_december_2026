"""
PCEI Module 3 - Objective 3.2 (D)
Identifying patterns and trends in a small dataset

One idea: before any model, ask four plain questions of the data -
what is the highest and lowest? what is the most common? is it rising or
falling over time? and do two columns move together?

Run:  python 3_2e_finding_patterns.py
Uses only the Python standard library (csv, statistics).
"""

import csv
import statistics
from pathlib import Path

HERE = Path(__file__).parent
WEATHER = HERE / "data" / "weather_galway.csv"


def load_weather(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["rainfall_mm"] = int(row["rainfall_mm"])
        row["mean_temp_c"] = float(row["mean_temp_c"])
        row["sunshine_hours"] = int(row["sunshine_hours"])
    return rows


def correlation(xs, ys):
    """Pearson correlation by hand: +1 move together, -1 move apart, 0 unrelated."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    top = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    bottom = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return top / bottom if bottom else 0.0


if __name__ == "__main__":
    weather = load_weather(WEATHER)
    rain = [r["rainfall_mm"] for r in weather]
    temp = [r["mean_temp_c"] for r in weather]
    sun = [r["sunshine_hours"] for r in weather]

    print("Monthly weather, Galway (teaching data)")
    print("=" * 62)
    for row in weather:
        bar = "#" * (row["rainfall_mm"] // 10)
        print(f"  {row['month']}  {row['rainfall_mm']:>4} mm  {bar}")

    print("\n1. Highest and lowest")
    print("-" * 62)
    wettest = max(weather, key=lambda r: r["rainfall_mm"])
    driest = min(weather, key=lambda r: r["rainfall_mm"])
    print(f"  wettest month: {wettest['month']} ({wettest['rainfall_mm']} mm)")
    print(f"  driest month : {driest['month']} ({driest['rainfall_mm']} mm)")
    print(f"  mean rainfall: {statistics.mean(rain):.1f} mm, median {statistics.median(rain)} mm")

    print("\n2. Above or below average - where the interesting months are")
    print("-" * 62)
    avg = statistics.mean(rain)
    wet_months = [r["month"] for r in weather if r["rainfall_mm"] > avg]
    print(f"  above average: {', '.join(wet_months)}")
    print("  the pattern: the wet months are the winter months")

    print("\n3. A trend over time - first half vs second half")
    print("-" * 62)
    first, second = temp[:6], temp[6:]
    print(f"  Jan-Jun mean temp {statistics.mean(first):.1f} C")
    print(f"  Jul-Dec mean temp {statistics.mean(second):.1f} C")
    direction = "rising" if statistics.mean(second) > statistics.mean(first) else "falling"
    print(f"  -> {direction} across the year (but see the warning below)")

    print("\n4. Do two columns move together? (correlation)")
    print("-" * 62)
    print(f"  sunshine vs temperature: {correlation(sun, temp):+.2f}  (moderate, same direction)")
    print(f"  rainfall vs sunshine   : {correlation(rain, sun):+.2f}  (strong, opposite direction)")
    print(f"  rainfall vs temperature: {correlation(rain, temp):+.2f}  (weak)")
    print("  rough guide: 0.0-0.3 weak, 0.3-0.7 moderate, 0.7-1.0 strong")

    print("\nTwo warnings to carry into Module 5")
    print("-" * 62)
    print("  * Correlation is not causation. Sunshine and temperature move")
    print("    together; neither one proves it causes the other.")
    print("  * A 'trend' over 12 points can be noise. Monthly weather is")
    print("    seasonal, not a straight line - a chart (3_5a) shows that at once.")
