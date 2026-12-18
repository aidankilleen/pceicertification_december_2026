# 3.3 Work With Numerical Data and Distances for AI Tasks

**Examples:**

- `3_3a_lists_as_vectors.py`: a list of numbers as a vector; add, scale, dot product
- `3_3b_euclidean_manhattan.py`: the two distance formulas, by hand
- `3_3c_cosine_similarity.py`: angle instead of distance — the measure used for text
- `3_3d_normalisation.py`: min-max scaling to 0–1, and the z-score alternative
- `3_3e_feature_sets.py`: building a feature set from measurements and from text
- `3_3f_why_scaling_matters.py`: the same k-NN gives two different answers

**Syllabus keywords:** vector, Euclidean distance, Manhattan distance, similarity, normalization, scaling, features, numerical data, simple ML logic

---

## Lists as vectors (3.3.A)

```python
apple = [172, 74, 7.2]      # weight_g, width_mm, sweetness
```

- Every position is one **feature**, and the order is a contract: position 0 is always weight.
- A dataset is `X` (a list of equal-length vectors) and `y` (a parallel list of labels).
- Text, dates and categories are **not yet vectors** — encode them first (3.3.D, 3.4.E).

## Euclidean and Manhattan distance (3.3.B)

| | Formula | Picture |
|---|---|---|
| **Euclidean** | √Σ(aᵢ − bᵢ)² | straight line, as the crow flies |
| **Manhattan** | Σ\|aᵢ − bᵢ\| | along the grid, as the taxi drives |

For (1, 2) → (4, 6): Euclidean **5.0** (the 3-4-5 triangle), Manhattan **7**.

```python
math.dist(a, b)                                 # Euclidean, built in
sum(abs(x - y) for x, y in zip(a, b))           # Manhattan
```

Smaller = more similar, for both. Euclidean is the default; Manhattan is less dominated by one
very large difference.

## Cosine similarity (3.3.B)

```python
cos = dot(a, b) / (magnitude(a) * magnitude(b))
```

- Measures the **angle**, so it ignores size: `[1, 2]` and `[5, 10]` score **1.000**.
- That is exactly what text needs — a long review and a short one about the same complaint should
  come out similar.
- Range for word counts: 0 (nothing in common) to 1 (same direction).

> **Euclidean when size matters. Cosine when the pattern matters.**

## Normalisation (3.3.C)

```python
scaled = (value - minimum) / (maximum - minimum)      # min-max, gives 0-1
z = (value - mean) / stdev                            # standardisation
```

| | Min-max | Z-score |
|---|---|---|
| Range | fixed 0–1 | unbounded, mean 0, stdev 1 |
| Outliers | one extreme value squashes the rest | handles them better |
| Use when | you need a bounded range | data is roughly bell-shaped |

Guard the divide-by-zero case where every value in the column is identical.

> **The leakage rule:** work out min/max (or mean/stdev) on the **training data only**, then apply
> those same numbers to the test and live data.

## Feature sets (3.3.D)

Two shapes appear again and again:

```python
X = [[172, 74, 7.2], [140, 67, 9.1]]         # measurements
X = [[2, 1, 1, 0, 0]]                        # bag of words: one column per vocabulary word
```

Checklist: all numeric · same order every row · scaled if ranges differ · no unhandled missing
values · labels kept out of `X` · **nothing that leaks the answer**.

## When scaling is necessary (3.3.E)

`3_3f` classifies one person — €45,000 salary, 11 years' experience — with k-NN:

| Features | Prediction |
|---|---|
| raw | **junior** (wrong — the distances are pure salary gaps) |
| normalised 0–1 | **senior** |

Same data, same algorithm, different answer.

- **Scaling needed:** k-NN, k-means, neural networks, SVM, PCA — anything measuring distance.
- **Scaling not needed:** decision trees and random forests — a split at `salary > 50000` is
  unaffected by the units of the other columns.

## Try it yourself

1. In `3_3b`, compute by hand the Euclidean and Manhattan distance between (0, 0) and (6, 8),
   then check them with the script.
2. In `3_3c`, add a fourth document and predict its cosine scores before running it.
3. In `3_3d`, normalise `attendance_pct` from `students.csv`. Does it change the ranking of students?
4. In `3_3f`, change `MYSTERY` to `[45000, 4]`. Do raw and scaled now agree? Why?

## Exam tips

- Know both formulas well enough to calculate a 2-D distance in your head. 3-4-5 triangles are
  popular.
- Euclidean = **squared** differences then a square root; Manhattan = **absolute** differences.
- Cosine ignores magnitude. If a question mentions documents of different lengths, cosine is the
  answer.
- Min-max formula: `(x − min) / (max − min)`.
- "Which algorithm needs scaling?" — distance-based yes, tree-based no.

## Check your understanding

1. Euclidean distance between (2, 3) and (5, 7)?
2. Manhattan distance between the same two points?
3. A column runs 20 to 70. What is 45 after min-max scaling?
4. Why does cosine similarity suit text better than Euclidean distance?

<details><summary>Answers</summary>

1. √(3² + 4²) = **5.0**
2. 3 + 4 = **7**
3. (45 − 20) / (70 − 20) = 25 / 50 = **0.5**
4. It compares direction, not size, so documents of very different lengths on the same topic still
   score as similar.
</details>
