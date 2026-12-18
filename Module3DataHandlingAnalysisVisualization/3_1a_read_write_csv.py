"""
PCEI Module 3 - Objective 3.1 (A, B)
Reading and writing CSV files

One idea: a CSV file is plain text with one record per line. The `csv` module
turns those lines into Python data - `csv.reader` gives you lists, and
`csv.DictReader` gives you dictionaries keyed by the header row.

Run:  python 3_1a_read_write_csv.py
Uses only the Python standard library.
"""

import csv
from pathlib import Path

HERE = Path(__file__).parent
STUDENTS = HERE / "data" / "students.csv"
OUTPUT = HERE / "output"

d = "c:\\program files\\myfile.txt"

d = "/home/aidan/myfile.txt"





def read_rows_as_lists(path):
    """csv.reader: every row is a list of strings, including the header."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))

    csv.
    


def read_rows_as_dicts(path):
    """csv.DictReader: the header row becomes the keys of every row."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows_as_dicts(path, rows, fieldnames):
    """csv.DictWriter: remember writeheader(), and newline='' on Windows."""
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    # with will automatically close the file


if __name__ == "__main__":
    print("Reading CSV with csv.reader")
    print("=" * 60)
    rows = read_rows_as_lists(STUDENTS)
    print("header :", rows[0])
    print("row 1  :", rows[1])
    print(f"{len(rows) - 1} data rows (row 0 is the header)")
    print("Everything read from a CSV is a STRING:", repr(rows[1][3]))

    print("\nReading the same file with csv.DictReader")
    print("-" * 60)
    records = read_rows_as_dicts(STUDENTS)
    first = records[0]
    print("first record:", first)
    print("by key      :", first["name"], "scored", first["score"])

    print("\nWriting a CSV with csv.DictWriter")
    print("-" * 60)
    high_scorers = [r for r in records if int(r["score"]) >= 85]
    out = OUTPUT / "high_scorers.csv"
    write_rows_as_dicts(out, high_scorers, fieldnames=list(first.keys()))
    print(f"wrote {len(high_scorers)} rows to {out.relative_to(HERE)}")
    print(out.read_text(encoding="utf-8").strip())

    print("\nThree things to remember:")
    print("  1. open(..., newline='') stops blank lines appearing on Windows")
    print("  2. CSV values are always strings - convert them yourself (see 3_1f)")
    print("  3. DictWriter needs writeheader() or the file has no header row")
