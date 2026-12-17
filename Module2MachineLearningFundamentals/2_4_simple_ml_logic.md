# 2.4 Implement Simple Machine Learning Logic in Python

**Examples:**

- `2_4a_rule_based_classifier.py`: priority rules for support tickets
- `2_4b_euclidean_distance.py`: writing the distance formula by hand
- `2_4c_grouping_values.py`: grouping temperatures into cold, mild and warm
- `2_4d_rule_based_sentiment.py`: word lists plus negation and intensifier rules
- `2_4e_knn_classifier.py`: a complete k-NN classifier, tested on held-back data

**Syllabus keywords:** Python ML logic, rule-based systems, distance functions, Euclidean distance, simple classifier, clustering in Python

> This objective carries **double weight** (2) in the syllabus. Expect questions that show short Python code and ask what it outputs or what it does. Make sure you can *read* every line of these examples.

---

## Rule-based classification (2.4.A)

```python
if "outage" in text or "down" in text:
    return "CRITICAL"
if ticket["users_affected"] >= 50:
    return "HIGH"
...
return "MEDIUM"          # default when no rule matches
```

- Rules are checked **in order**, and the **first match wins**. Changing the order changes the results.
- Always include a **default** for inputs that match no rule.
- **Strengths:** no training data needed, and every decision can be explained.
- **Weaknesses:** brittle. "Site not loading" is not caught because nobody wrote that rule.

## Euclidean distance (2.4.B)

```python
def euclidean_distance(a, b):
    total = 0
    for x, y in zip(a, b):
        total += (x - y) ** 2
    return math.sqrt(total)
```

- (1, 2) to (4, 6): √(3² + 4²) = √25 = **5.0**
- The same formula works for any number of features. Alice's and Bob's film ratings are 1.73 apart, Alice's and Carl's are 7.00.
- `math.dist(a, b)` (Python 3.8+) gives the same result.
- Smaller distance means more similar. A distance of 0 means the items are identical.

## Grouping values (2.4.C)

1-D clustering: assign each value to its nearest centre using `abs(v - c)`, move each centre to its group's average, and repeat.

```python
nearest = min(centres, key=lambda c: abs(v - c))
```

**In `2_4c`:** the temperatures settle into groups centred on 3.0, 12.0 and 21.2. A human adds the names cold, mild and warm.

## Rule-based sentiment classifier (2.4.D)

| Rule | Example | Effect |
|---|---|---|
| Positive word | "great" | +1 |
| Negative word | "rude" | −1 |
| Intensifier before a word | "very slow" | × 2 → −2 |
| Negation within 2 words before | "not bad" | flips the sign → +1 |

It still fails on **sarcasm** ("Oh great, they lost my order again" is scored positive). This is the limit of hand-written rules.

## A k-NN classifier from scratch (2.4.D)

```python
def knn_predict(train, point, k=3):
    neighbours = sorted(train, key=lambda row: math.dist(row[0], point))[:k]
    votes = Counter(label for _, label in neighbours)
    return votes.most_common(1)[0][0]
```

Three lines do all the work: **sort by distance → take k → vote**. The script then measures test accuracy for several values of k.

Python tools worth knowing for the exam:

- `sorted(..., key=...)`
- `lambda`
- slicing `[:k]`
- `collections.Counter` and `.most_common()`
- `zip()`
- `math.sqrt`, `math.dist`
- `min(..., key=...)`

## Try it yourself

1. In `2_4a`, add a rule so that "not loading" is classed as CRITICAL. Where in the order should it go?
2. In `2_4b`, compute by hand the distance between (0, 0, 0) and (1, 2, 2), then check it with the script.
3. In `2_4d`, add "okay" as a weak positive word. What score does "It was okay." get now?
4. In `2_4e`, add a test fruit (175, 7.6, 7). Is it an apple or an orange? Does the answer depend on k?

## Exam tips

- Be able to **trace code by hand**: given the inputs, what does the function return?
- Know the Euclidean distance formula and be able to calculate a 2-D distance in your head (3-4-5 triangles are popular).
- Remember: k-NN prediction = **distance → sort → take k → majority vote**.

## Check your understanding

1. What is the Euclidean distance between (2, 3) and (5, 7)?
2. In a rule-based classifier, why does the order of the `if` statements matter?
3. What does `Counter(["cat", "dog", "cat"]).most_common(1)[0][0]` return?

<details><summary>Answers</summary>

1. √(3² + 4²) = 5.0
2. The first condition that is true decides the result. Later rules are never checked for that input.
3. `"cat"`
</details>
