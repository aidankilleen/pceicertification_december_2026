# 3.4 Use Python Tools to Organize and Prepare Data for Machine Learning

**Examples:**

- `3_4a_pandas_loading.py`: `read_csv`, `head`, `info`, `describe`
- `3_4b_filtering_rows.py`: boolean masks, `&`, `|`, `~`, `isin`, `between`
- `3_4c_selecting_columns.py`: `df["col"]` vs `df[["col"]]`, `.loc`, `.iloc`
- `3_4d_combining_restructuring.py`: `merge`, `concat`, flattening, `pivot_table`, `melt`
- `3_4e_feature_selection_vs_extraction.py`: the difference, with worked examples
- `3_4f_preparation_before_training.py`: the full sequence on the dirty file

**Syllabus keywords:** filtering, selecting, columns, pandas basics, restructuring data, preprocessing, feature preparation, feature selection, feature extraction

> From here on, examples may use **pandas** and **matplotlib**. Module 2 (objective 2.4) is the one
> that insists on plain Python.

---

## Loading data (3.4.A)

```python
import pandas as pd
df = pd.read_csv("data/students.csv")
df.head()        # first five rows
df.info()        # column names, types, how many values are present
df.describe()    # count, mean, std, min, quartiles, max for numeric columns
df.shape         # (rows, columns)
```

pandas **infers types**, so `score` arrives as an integer — unlike `csv.DictReader`, which hands
you the string `"88"`. Other loaders: `read_json`, `read_excel`, `read_sql`,
`pd.DataFrame(list_of_dicts)`.

## Filtering rows (3.4.B)

```python
df[df["score"] > 80]                                      # one condition
df[(df["score"] > 80) & (df["attendance_pct"] > 95)]      # AND
df[(df["score"] > 90) | (df["attendance_pct"] < 70)]      # OR
df[~(df["subject"] == "Maths")]                           # NOT
df[df["subject"].isin(["Maths"])]
df[df["score"].between(60, 80)]
```

> **The classic error:** using `and` / `or` instead of `&` / `|` raises
> *"The truth value of a Series is ambiguous"*. Each comparison also needs its own brackets,
> because `&` binds more tightly than `>`.

## Selecting columns (3.4.C)

| Code | Returns |
|---|---|
| `df["score"]` | a **Series** (one column) |
| `df[["score"]]` | a **DataFrame** with one column |
| `df[["name", "score"]]` | a DataFrame with two columns |
| `df.loc[mask, ["name", "score"]]` | rows and columns together, by **label** |
| `df.iloc[:3, :2]` | by **position** |

`.loc` = label, `.iloc` = integer position. Drop with `df.drop(columns=[...])`.

## Combining and restructuring (3.4.D)

```python
df.merge(tutors, on="subject", how="left")   # join on a shared key
pd.concat([a, b], ignore_index=True)         # stack rows
df.pivot_table(index="name", columns="subject", values="score")   # long -> wide
wide.reset_index().melt(id_vars="name")      # wide -> long
```

- `how="left"` keeps every left row; `how="inner"` keeps only matches.
- **Check the row count after every merge.** A duplicated key silently multiplies rows.
- **Flattening** nested JSON: `{"customer": {"name": x}}` → `{"customer_name": x}`.
  `pd.json_normalize()` does the simple cases.

## Selection vs extraction (3.4.E)

| | Feature **selection** | Feature **extraction** |
|---|---|---|
| Does what | keeps a subset of existing columns | builds new columns from old ones |
| Columns after | originals | new, combined |
| Meaning | kept (`attendance_pct`) | often lost (`component 1`) |
| Examples | drop IDs, drop duplicated columns | mean of columns, ratios, PCA, bag of words, embeddings |

Both cut the column count, which speeds training and reduces overfitting. Selection stays
explainable; extraction often does not.

> One-hot encoding (`pd.get_dummies`) is **not** extraction — the same information is just written
> numerically.

## Why preparation comes first (3.4.F)

`3_4f` runs the whole sequence on `students_dirty.csv`:

| Step | What it does |
|---|---|
| 1 | types and formatting — `pd.to_numeric(..., errors="coerce")` |
| 2 | impossible values (a score of 910) → `NaN` |
| 3 | `drop_duplicates()`, drop blank identifiers |
| 4 | count missing values, then decide: drop / fill / keep |
| 5 | encode text, scale numbers |
| 6 | split into train and test |

**12 rows in → 5 usable rows.** That figure is itself the finding, and it belongs in a report to
whoever owns the data: the real fix is upstream, in the form or the database, not in your cleaning
script.

## Try it yourself

1. In `3_4b`, select every Science row with attendance above 90 and score below 70.
2. In `3_4c`, add a column `effort` = score ÷ attendance_pct. Who scores highest on it?
3. In `3_4d`, merge in a third table of year-group head teachers and check the row count.
4. In `3_4f`, fill missing scores with the subject mean instead of dropping them. How many rows
   survive now, and what has it done to the data?

## Exam tips

- `&`, `|`, `~` — never `and`, `or`, `not` — on pandas conditions.
- `df["c"]` is a Series; `df[["c"]]` is a DataFrame. Questions do test this.
- `.loc` is label-based, `.iloc` is position-based.
- Selection keeps columns; extraction creates them.
- Expect at least one question on **why** preparation matters: garbage in, garbage out.

## Check your understanding

1. What does `df[(df["a"] > 1) and (df["b"] < 2)]` do?
2. What is the difference between `df["score"]` and `df[["score"]]`?
3. Is PCA feature selection or feature extraction?
4. After a merge your DataFrame has more rows than before. What is the likely cause?

<details><summary>Answers</summary>

1. It raises `ValueError` — use `&` between the bracketed conditions.
2. The first gives a Series (one column of values); the second gives a DataFrame with one column.
3. Extraction — it builds new combined components rather than keeping existing columns.
4. The join key is not unique on one side, so each left row matched several right rows.
</details>
