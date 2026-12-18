"""
PCEI Module 3 - Objective 3.1 (A)
Reading and writing JSON and plain text

One idea: JSON keeps the SHAPE of your data. Where CSV gives you a flat grid
of strings, json.load() hands back real Python lists, dictionaries, numbers
and booleans - already the right types, and nested as deeply as you like.

Run:  python 3_1b_read_write_json_text.py
Uses only the Python standard library.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
REVIEWS = HERE / "data" / "reviews.json"
OUTPUT = HERE / "output"


def load_json(path):
    """json.load() reads from a FILE. json.loads() reads from a STRING."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    """indent=2 makes the file readable by humans as well as machines."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

        json.loads("{}")


if __name__ == "__main__":
    print("Reading JSON")
    print("=" * 60)
    data = load_json(REVIEWS)
    print("top level is a", type(data).__name__, "with keys:", list(data))
    print("shop   :", data["shop"])
    print("reviews:", len(data["reviews"]))

    first = data["reviews"][0]
    print("\nfirst review (already a dict, nothing to parse):")
    print(" ", first["customer"]["name"], "gave", first["rating"], "stars")
    print("  rating is a", type(first["rating"]).__name__, "- JSON keeps types")
    print("  tags are a", type(first["tags"]).__name__, ":", first["tags"])

    print("\nJSON from a string, with json.loads()")
    print("-" * 60)
    text = '{"name": "Aoife", "scores": [88, 92], "active": true}'
    parsed = json.loads(text)
    print(parsed, "->", type(parsed["active"]).__name__, parsed["active"])
    print("JSON true/false/null become Python True/False/None")

    print("\nWriting JSON")
    print("-" * 60)
    ratings = [r["rating"] for r in data["reviews"]]
    summary = {
        "shop": data["shop"],
        "review_count": len(ratings),
        "average_rating": round(sum(ratings) / len(ratings), 2),
    }
    out = OUTPUT / "review_summary.json"
    save_json(out, summary)
    print("wrote", out.relative_to(HERE))
    print(out.read_text(encoding="utf-8"))

    print("\nPlain text, for when there is no structure at all")
    print("-" * 60)
    notes = OUTPUT / "notes.txt"
    notes.write_text("line one\nline two\n", encoding="utf-8")
    for n, line in enumerate(notes.read_text(encoding="utf-8").splitlines(), start=1):
        print(f"  {n}: {line}")

    print("\nCSV or JSON?")
    print("  CSV  - flat tables, one record per row, opens in a spreadsheet")
    print("  JSON - nested or ragged records, keeps types, used by most web APIs")
