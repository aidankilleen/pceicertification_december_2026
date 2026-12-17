"""
PCEI Module 2 - Objective 2.3 (extra example, real data)
k-NN for predicting a NUMBER: estimating Irish house prices

One idea: k-NN can predict numbers as well as labels. Instead of a vote,
it takes the AVERAGE of its k nearest neighbours' values. This is called
k-NN REGRESSION.

Real data: CSO table HPM08 - median price paid by households for a
dwelling, in each of Ireland's 139 Eircode routing areas, over the
12 months to September 2026 (see data/README.md for details).

Feature  = location of the area (latitude, longitude), converted to km
Label    = median house price in that area (EUR)
Question = "If we didn't know an area's price, could its neighbours
            tell us?"  -  the estate agent's rule: location, location, location.

Run:  python 2_3c_extra1_irish_house_prices_knn.py
Uses only the Python standard library.
"""

import csv
import math
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "irish_house_prices_by_eircode.csv"
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.0 * math.cos(math.radians(53.4))   # ~66 km at Ireland's latitude


def load_areas():
    with open(DATA_FILE, encoding="utf-8") as f:
        return [
            {"code": row["eircode"], "name": row["area"],
             "lat": float(row["latitude"]), "lon": float(row["longitude"]),
             "price": int(row["median_price_eur"])}
            for row in csv.DictReader(f)
        ]


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km (good enough over Ireland-sized distances)."""
    dx = (lon1 - lon2) * KM_PER_DEG_LON
    dy = (lat1 - lat2) * KM_PER_DEG_LAT
    return math.sqrt(dx ** 2 + dy ** 2)


def knn_estimate(areas, lat, lon, k=3, exclude=None):
    """Average price of the k nearest areas. Returns (estimate, neighbours)."""
    candidates = [a for a in areas if a["code"] != exclude]
    candidates.sort(key=lambda a: distance_km(lat, lon, a["lat"], a["lon"]))
    neighbours = candidates[:k]
    estimate = sum(a["price"] for a in neighbours) / k
    return estimate, neighbours


def show_estimate(areas, lat, lon, k, exclude=None):
    estimate, neighbours = knn_estimate(areas, lat, lon, k, exclude)
    for n in neighbours:
        d = distance_km(lat, lon, n["lat"], n["lon"])
        print(f"      {n['code']} {n['name']:<16} {d:5.1f} km away   EUR {n['price']:>9,}")
    return estimate


if __name__ == "__main__":
    areas = load_areas()
    by_code = {a["code"]: a for a in areas}
    k = 3
    print(f"Irish house prices by k-NN (k = {k}) - {len(areas)} Eircode areas, CSO data")
    print("=" * 72)

    # 1. Hide an area's price, then estimate it from its neighbours
    print("PART 1: hide an area's real price and estimate it from its neighbours\n")
    for code in ["H91", "R95", "N91", "D06", "P17", "H71"]:
        area = by_code[code]
        print(f"  {code} {area['name']} - nearest areas:")
        estimate = show_estimate(areas, area["lat"], area["lon"], k, exclude=code)
        error = estimate - area["price"]
        print(f"    k-NN estimate EUR {estimate:>9,.0f} | real median EUR {area['price']:>9,}"
              f" | error {error:+,.0f} ({error / area['price']:+.0%})\n")

    # 2. Estimate for any location you like (latitude, longitude)
    print("PART 2: estimate for any location on the map\n")
    places = {
        "Maynooth, Co. Kildare": (53.381, -6.592),
        "Ballyjamesduff, Co. Cavan": (53.864, -7.204),
        "Lahinch, Co. Clare": (52.933, -9.344),
    }
    for place, (lat, lon) in places.items():
        print(f"  {place} ({lat}, {lon}) - nearest areas:")
        estimate = show_estimate(areas, lat, lon, k)
        print(f"    k-NN estimate: about EUR {estimate:,.0f}\n")

    print("How it works: find the k closest areas, AVERAGE their prices.")
    print("Where it struggles: places that are NOT like their neighbours.")
    print("Galway and Kilkenny cities are under-estimated because all their")
    print("neighbours are cheaper country towns. Location alone is not enough -")
    print("a better model would add features such as population or house size.")
