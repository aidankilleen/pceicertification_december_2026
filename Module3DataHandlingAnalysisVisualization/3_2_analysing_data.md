# 3.2 Analyze Numerical and Categorical Data in Python

**Examples:**

- `3_2a_basic_statistics.py`: mean, median, min, max, and why outliers matter
- `3_2b_frequency_counts.py`: dictionaries and `collections.Counter`
- `3_2c_grouping_summarising.py`: group, then summarise — a pivot table in six lines
- `3_2d_sorting_by_attribute.py`: `sorted(key=...)`, `reverse`, tuple keys
- `3_2e_finding_patterns.py`: highest/lowest, above average, trend, correlation
- `3_2f_math_module.py`: `sqrt`, `exp`, `log`, `floor`, `ceil`, `isclose`, `inf`

**Syllabus keywords:** mean, median, min/max, frequency, grouping, summarizing, sorting, math module, numeric analysis, patterns

---

## Numeric summaries (3.2.A)

```python
import statistics
statistics.mean(scores)     # average
statistics.median(scores)   # middle value once sorted
min(scores), max(scores)
```

Median by hand — a classic exam question:

```python
ordered = sorted(values)
n = len(ordered)
mid = n // 2
median = ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
```

| | Mean | Median |
|---|---|---|
| How | sum ÷ count | middle of the sorted list |
| Outliers | **sensitive** — one extreme value drags it | **robust** — barely moves |
| Use when | the data is fairly even | there are outliers (salaries, house prices) |

Two traps: `sum(v) / len(v)` raises `ZeroDivisionError` on an empty list, and `None` values must be
filtered out *before* you average — never counted as `0`.

## Counting categories (3.2.A)

```python
from collections import Counter
counts = Counter(counties)
counts.most_common(1)[0][0]      # the single most common value
counts["Kerry"]                  # 0 for a missing key, not KeyError
```

By hand: `counts[value] = counts.get(value, 0) + 1`.

> **Numeric column → mean/median. Category column → frequency count.** There is no "average county".

## Grouping and summarising (3.2.B)

Two steps, always:

```python
groups = {}
for row in rows:                                   # 1. build {key: [values]}
    groups.setdefault(row["subject"], []).append(row["score"])

means = {k: statistics.mean(v) for k, v in groups.items()}    # 2. summarise
```

- `collections.defaultdict(list)` does the same without `setdefault`.
- To group by two fields, make the key a **tuple**: `(year_group, subject)`.

## Sorting (3.2.C)

```python
sorted(students, key=lambda s: s["score"], reverse=True)   # highest first
sorted(students, key=lambda s: (s["subject"], -s["score"])) # two keys at once
```

- `sorted()` returns a **new list**; `list.sort()` changes the list in place and returns `None`.
- `max(rows, key=...)` and `min(rows, key=...)` get the top or bottom row without sorting.
- Trap: `sorted(["88", "9", "100"])` gives `['100', '88', '9']` — text sorts alphabetically.
  Fix it with `key=int`.

## Spotting patterns (3.2.D)

Four questions worth asking of any small dataset:

1. **Extremes** — `max(...)`, `min(...)`: which month was wettest?
2. **Above/below average** — which items are unusual?
3. **Trend** — compare the first half with the second half; or chart it.
4. **Relationship** — do two columns move together (correlation)?

In `3_2e`, rainfall and sunshine correlate **−0.90**: wet months are dull months.

> Two cautions that come back in Module 5: **correlation is not causation**, and a "trend" across
> 12 points may just be seasonality or noise.

## The math module (3.2.E)

| Function | Gives | Used in this course for |
|---|---|---|
| `math.sqrt(x)`, `math.dist(a, b)` | root, Euclidean distance | 3.3, k-NN |
| `math.exp(x)`, `math.log(x)` | eˣ, natural log | sigmoid, softmax (Module 4) |
| `math.floor` / `math.ceil` | round down / up | histogram bins (3.5) |
| `math.isclose(a, b)` | safe float comparison | testing |
| `math.inf` | infinity | a starting value for a min search |

```python
0.1 + 0.2 == 0.3            # False - binary floats are not exact
math.isclose(0.1 + 0.2, 0.3)  # True  - compare floats this way
round(2.5)                   # 2 - Python rounds halves to EVEN
```

## Try it yourself

1. In `3_2a`, work out the mean and median Science score. Which is higher, and what does that say
   about the shape of the data?
2. In `3_2c`, group by `year_group` and report mean **attendance** instead of mean score.
3. In `3_2d`, sort the students by attendance ascending, then by score descending within that.
4. In `3_2e`, add a correlation between attendance and score in `students.csv`. Is it strong?

## Exam tips

- Be able to calculate a median by hand for both an **odd** and an **even** number of values.
- Know that the mean is sensitive to outliers and the median is not.
- `Counter(...).most_common(1)[0][0]` returns the **value**, not the count.
- `sorted()` returns a list; `.sort()` returns `None`. Code that does `rows = rows.sort()` is a bug.

## Check your understanding

1. What is the median of `[4, 8, 15, 16]`?
2. What does `Counter(["a", "b", "a"]).most_common(1)` return?
3. Why is `sorted(["9", "88"])` `['88', '9']`?
4. A dataset of salaries has one director on €500,000. Would you report the mean or the median?

<details><summary>Answers</summary>

1. `(8 + 15) / 2 = 11.5`
2. `[('a', 2)]` — a list holding one `(value, count)` tuple.
3. They are strings, so they sort character by character: `'8'` comes before `'9'`.
4. The median — the mean would be pulled upward by one outlier and describe nobody.
</details>
