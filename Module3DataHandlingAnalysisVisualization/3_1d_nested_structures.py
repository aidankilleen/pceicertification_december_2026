"""
PCEI Module 3 - Objective 3.1 (C)
Accessing, modifying and extracting values from nested structures

One idea: nested data is read one step at a time, left to right.
data["reviews"][0]["customer"]["county"] means: the reviews list, its first
item, that item's customer dictionary, that customer's county.

Run:  python 3_1d_nested_structures.py
Uses only the Python standard library.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
REVIEWS = HERE / "data" / "reviews.json"


def flatten_review(review):
    """Pull a nested review apart into one flat dictionary (see also 3_4d)."""
    return {
        "id": review["id"],
        "name": review["customer"]["name"],
        "county": review["customer"]["county"],
        "rating": review["rating"],
        "tags": ", ".join(review["tags"]),
    }


if __name__ == "__main__":
    data = json.loads(REVIEWS.read_text(encoding="utf-8"))

    print("Walking into a nested structure, one step at a time")
    print("=" * 64)
    print("data                            ->", type(data).__name__, list(data))
    print("data['reviews']                 ->", type(data["reviews"]).__name__,
          f"of {len(data['reviews'])} items")
    print("data['reviews'][0]              ->", type(data["reviews"][0]).__name__)
    print("data['reviews'][0]['customer']  ->", data["reviews"][0]["customer"])
    print("   ...['customer']['county']    ->", data["reviews"][0]["customer"]["county"])
    print("data['reviews'][0]['tags'][0]   ->", data["reviews"][0]["tags"][0])

    print("\nExtracting the same field from every record")
    print("-" * 64)
    counties = [r["customer"]["county"] for r in data["reviews"]]
    print("counties:", counties)

    print("\nSafe access when a key may be missing")
    print("-" * 64)
    review = data["reviews"][1]
    print("review.get('discount')          ->", review.get("discount"))
    print("review.get('discount', 0)       ->", review.get("discount", 0))
    print("review['customer'].get('phone') ->", review["customer"].get("phone", "not given"))
    print("review['discount'] would raise KeyError - .get() returns a default instead")

    print("\nModifying a nested value")
    print("-" * 64)
    data["reviews"][0]["customer"]["county"] = "Co. Galway"
    data["reviews"][0]["tags"].append("repeat-customer")
    print(data["reviews"][0]["customer"])
    print(data["reviews"][0]["tags"])
    print("(this changes the data in memory only - the file is untouched)")

    print("\nFlattening: nested -> one flat row per record")
    print("-" * 64)
    flat = [flatten_review(r) for r in data["reviews"]]
    header = f"{'id':<5}{'name':<18}{'county':<12}{'rating':<8}tags"
    print(header)
    for row in flat:
        print(f"{row['id']:<5}{row['name']:<18}{row['county']:<12}{row['rating']:<8}{row['tags']}")
    print("\nFlat rows like these are what a CSV file or a pandas DataFrame wants.")
