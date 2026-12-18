"""
PCEI Module 3 - Objective 3.2 (A)
Frequency counts for categorical data

One idea: you cannot take the mean of a category. For text columns the
summary is a COUNT of how often each value appears. Build it with a dictionary,
or let collections.Counter do it for you.

Run:  python 3_2b_frequency_counts.py
Uses only the Python standard library (json, collections).
"""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
REVIEWS = HERE / "data" / "reviews.json"


def count_by_hand(values):
    """The long way - worth being able to write in the exam."""
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


if __name__ == "__main__":
    data = json.loads(REVIEWS.read_text(encoding="utf-8"))
    reviews = data["reviews"]
    counties = [r["customer"]["county"] for r in reviews]

    print("The data:", counties)
    print("=" * 60)

    print("Counting by hand with a dictionary")
    print("-" * 60)
    print(count_by_hand(counties))

    print("\nThe same thing with collections.Counter")
    print("-" * 60)
    counts = Counter(counties)
    print(counts)
    print("counts['Galway']   ->", counts["Galway"])
    print("counts['Kerry']    ->", counts["Kerry"], "(a missing key gives 0, not KeyError)")
    print("most_common(1)     ->", counts.most_common(1))
    print("the single most common county ->", counts.most_common(1)[0][0])

    print("\nCounting things inside a nested list")
    print("-" * 60)
    all_tags = [tag for r in reviews for tag in r["tags"]]   # flatten, then count
    tag_counts = Counter(all_tags)
    for tag, n in tag_counts.most_common():
        print(f"  {tag:<12}{'#' * n} {n}")

    print("\nCounting ratings - numbers used as categories")
    print("-" * 60)
    rating_counts = Counter(r["rating"] for r in reviews)
    for stars in range(1, 6):
        print(f"  {stars} star{'s' if stars != 1 else ' '}: {'*' * rating_counts[stars]}"
              f" ({rating_counts[stars]})")

    print("\nFrom counts to proportions")
    print("-" * 60)
    total = len(reviews)
    for county, n in counts.most_common():
        print(f"  {county:<10}{n}/{total} = {n / total:.0%}")

    print("\nMean or count?")
    print("  numeric column  (score, price)   -> mean, median, min, max")
    print("  category column (county, label)  -> frequency counts, most common")
