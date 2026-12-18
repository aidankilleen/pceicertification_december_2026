# 3.1 Handle and Process Data Using Python

**Examples:**

- `3_1a_read_write_csv.py`: `csv.reader`, `csv.DictReader`, `csv.DictWriter`
- `3_1b_read_write_json_text.py`: `json.load` / `json.dump`, and plain text files
- `3_1c_lists_of_dictionaries.py`: holding a table as a list of dictionaries
- `3_1d_nested_structures.py`: reading and changing values inside nested JSON
- `3_1e_fixing_inconsistencies.py`: a full cleaning pass over `data/students_dirty.csv`
- `3_1f_type_conversion.py`: `int()`, `float()`, `str()` and failures handled safely

**Syllabus keywords:** CSV, JSON, lists, dictionaries, data cleaning, missing values, type conversion, data structures, input/output

---

## Reading and writing files (3.1.A)

```python
import csv
with open("students.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))      # one dict per row
```

| Format | Module | You get back | Best for |
|---|---|---|---|
| CSV | `csv` | lists, or dicts with `DictReader` | flat tables, spreadsheets |
| JSON | `json` | nested lists/dicts, with real types | nested records, web APIs |
| Text | built-in `open` | strings | logs, notes, raw text |

- `newline=""` on `open()` stops blank lines appearing between rows on Windows.
- `csv.DictWriter` needs `writer.writeheader()` or the file comes out with no header.
- **Everything read from a CSV is a string.** `row["score"]` is `"88"`, not `88`.
- JSON *does* keep types: `true` → `True`, `null` → `None`, `5` → `int`.
- `json.load(file)` vs `json.loads(string)` — the extra **s** means **string**.

## Python structures for a dataset (3.1.B)

```python
students = [
    {"name": "Aoife", "score": 88},
    {"name": "Cian",  "score": 72},
]
```

- A **list of dictionaries** is the standard shape: one dictionary per record, column names as keys.
- Add a column by adding a key to every row; read one out with a comprehension:
  `[s["score"] for s in students]`.
- A list of lists works too, but `row[1]` says nothing about what index 1 means.

## Nested structures (3.1.C)

```python
data["reviews"][0]["customer"]["county"]     # list -> dict -> dict -> value
```

Read it **left to right**, one step at a time. To avoid a `KeyError` on a key that may be absent:

```python
review.get("discount", 0)        # returns 0 instead of raising
```

**Flattening** turns a nested record into one flat row — the shape a CSV file or a DataFrame wants.

## Fixing inconsistencies (3.1.D)

The faults planted in `students_dirty.csv`, and the fix for each:

| Fault | Example | Fix |
|---|---|---|
| Whitespace | `" 72 "` | `.strip()` |
| Inconsistent casing | `maths`, `MATHS` | `.title()` or `.lower()` |
| Formatting error | `93%` | `.rstrip("%")` |
| Missing value | empty cell | set it to `None` — **not** `0` |
| Type mismatch | `five`, `eighty-three` | map words to numbers, or drop |
| Out-of-range value | score `910` | range check `0 <= score <= 100` |
| Duplicate row | Niamh Kelly twice | a `set()` of keys already seen |
| No identifier | blank name | drop the row |

> **Missing is not zero.** A missing score recorded as `0` drags the class average down and is the
> single most common beginner mistake in this objective.

Log every change. `12 rows in → 10 kept → 8 with a usable score` tells the next person what happened.

## Type conversion (3.1.E)

```python
int("42")           # 42
float("3.5")        # 3.5
int("3.5")          # ValueError - int() will not parse a decimal point
int(float("3.5"))   # 3  - go via float, and note it TRUNCATES
round(3.9)          # 4  - round() rounds
bool("False")       # True! Any non-empty string is truthy
```

Safe conversion:

```python
def to_int(text, default=None):
    try:
        return int(str(text).strip())
    except (ValueError, TypeError):
        return default
```

## Try it yourself

1. In `3_1a`, change the filter so the output file holds everyone with attendance below 85.
2. In `3_1b`, add the highest and lowest rating to `review_summary.json`.
3. In `3_1d`, print every tag used across all reviews, with no duplicates. (Hint: a `set`.)
4. In `3_1e`, change the cleaner so a missing score is replaced by the class average instead of
   `None`. Which approach would you defend to a manager, and why?

## Exam tips

- Know that **CSV gives strings, JSON keeps types**. This is a favourite question.
- `json.load` = file, `json.loads` = string.
- Be able to read an expression like `data["a"][1]["b"]` and say what each step returns.
- `.get(key, default)` is the safe way to read a key that may not be there.
- `int()` truncates; `round()` rounds.

## Check your understanding

1. After `rows = list(csv.DictReader(f))`, what type is `rows[0]["score"]`?
2. What does `int("7.9")` do?
3. Why should a missing numeric value be stored as `None` rather than `0`?
4. What does `bool("False")` return?

<details><summary>Answers</summary>

1. `str` — CSV values are always strings until you convert them.
2. It raises `ValueError`. Use `int(float("7.9"))`, which gives `7`.
3. `0` is a real value and is counted in averages, counts and charts, so it silently distorts them.
   `None` means "we don't know" and can be excluded deliberately.
4. `True` — every non-empty string is truthy.
</details>
