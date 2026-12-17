"""
PCEI Module 2 - Objective 2.3 / 2.5 (extra example, real data)
Choosing k for k-NN, tested on real Irish house prices

One idea: we can TEST every value of k fairly using "leave-one-out":
hide each area in turn, predict its price from the others, and measure
the average error. The k with the smallest error wins.

  k too small -> the estimate copies one neighbour, noise and all (overfitting)
  k too large -> the estimate drifts towards the national average (underfitting)

Real data: CSO table HPM08, median dwelling price for 139 Eircode areas,
12 months to September 2026 (see data/README.md).

Run:  python 2_3c_extra2_choosing_k_house_prices.py
Uses only the Python standard library.
"""

import csv
import math
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "irish_house_prices_by_eircode.csv"
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.0 * math.cos(math.radians(53.4))


def load_areas():
    with open(DATA_FILE, encoding="utf-8") as f:
        return [{"code": r["eircode"], "name": r["area"],
                 "lat": float(r["latitude"]), "lon": float(r["longitude"]),
                 "price": int(r["median_price_eur"])} for r in csv.DictReader(f)]


def distance_km(a, b):
    dx = (a["lon"] - b["lon"]) * KM_PER_DEG_LON
    dy = (a["lat"] - b["lat"]) * KM_PER_DEG_LAT
    return math.sqrt(dx ** 2 + dy ** 2)


def leave_one_out(areas, k):
    """Hide each area in turn, estimate it from the rest. Return list of errors."""
    results = []
    for target in areas:
        others = sorted((a for a in areas if a is not target), key=lambda a: distance_km(target, a))
        estimate = sum(a["price"] for a in others[:k]) / k
        results.append((target, estimate, estimate - target["price"]))
    return results


def mean_abs_error(results):
    return sum(abs(err) for _, _, err in results) / len(results)


if __name__ == "__main__":
    areas = load_areas()
    print("Choosing k: leave-one-out test on 139 real Eircode areas")
    print("=" * 66)
    print(f"{'k':>4}  {'average error (EUR)':>20}")
    scores = {}
    for k in (1, 2, 3, 5, 8, 12, 20, 40, 80, 138):
        scores[k] = mean_abs_error(leave_one_out(areas, k))
        bar = "#" * int(scores[k] / 5000)
        print(f"{k:>4}  {scores[k]:>20,.0f}  {bar}")
    best_k = min(scores, key=scores.get)
    print(f"\nBest k = {best_k} (average error EUR {scores[best_k]:,.0f})")
    print("k = 138 uses EVERY other area, so it predicts roughly the national")
    print("average everywhere - classic UNDERFITTING.")

    results = sorted(leave_one_out(areas, best_k), key=lambda r: abs(r[2]), reverse=True)
    print(f"\nBiggest misses with k = {best_k} - can you explain them?")
    for target, estimate, err in results[:6]:
        print(f"  {target['code']} {target['name']:<14} real EUR {target['price']:>9,}"
              f"  estimate EUR {estimate:>9,.0f}  error {err:+10,.0f}")
    print("\nThese areas are very different from their neighbours:")
    print(" - Ballyboughal: a small rural area - with few sales, a handful of")
    print("   expensive homes can set the median.")
    print("   Its unusually high median also pushes UP the estimates for its")
    print("   neighbours Balbriggan and Drogheda - one odd value spreads.")
    print(" - Dublin 1: mostly city-centre apartments, cheaper than the")
    print("   surrounding districts.")
    print("k-NN can only be as good as the assumption 'neighbours are similar'.")
