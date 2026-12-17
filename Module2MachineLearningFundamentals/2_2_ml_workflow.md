# 2.2 Describe the Machine Learning Workflow

**Examples:**

- `2_2a_ml_workflow_pipeline.py`: the whole workflow, one function per step
- `2_2b_train_test_split.py`: why training and test data must be kept separate
- `2_2c_common_data_issues.py`: finding and fixing missing values, outliers and inconsistent types

**Syllabus keywords:** ML workflow, data preparation, training set, testing set, data splitting rationale, preprocessing, evaluation, inference, data quality

---

## The workflow (2.2.A)

```
1. Collect → 2. Clean / prepare → 3. Split → 4. Train → 5. Evaluate → 6. Inference
                     ↑                                        │
                     └──────────── not good enough? ──────────┘
```

| Step | What happens | In `2_2a` |
|---|---|---|
| **1. Collect** | Gather raw data from files, forms, sensors, databases | 20 raw text records |
| **2. Clean / preprocess** | Fix formats, convert types, handle missing or invalid values | 2 unusable rows dropped; `"PASS"` → `"pass"` |
| **3. Split** | Divide into a training set and a test set | 13 training rows, 5 test rows |
| **4. Train** | The algorithm learns from the training set | Learns "pass if hours ≥ 4.5" |
| **5. Evaluate** | Measure performance on the test set | Test accuracy 100% |
| **6. Inference** | Use the model on new real-world inputs | Predicts for 2.2, 4.8 and 8.5 hours |

ML is **iterative**. If evaluation is poor, you go back: collect more data, clean it better, or try a different algorithm.

## Training set vs testing set (2.2.B)

| | Training set | Testing set |
|---|---|---|
| Used to | Teach the model | Check the model |
| Model sees it during training? | Yes | **No**, never |
| Typical share | 70–80% | 20–30% |

**Why split?** A model judged on data it has already seen can simply **memorise** the answers. In `2_2b` the "Memoriser" stores every training example in a lookup table:

| Model | Training accuracy | Test accuracy |
|---|---|---|
| Memoriser | 96% | 67% |
| Threshold rule | 91% | 80% |

The memoriser looks better on training data and worse on new data. Only the **test score** shows how a model will behave in real use. Shuffle before splitting, so both sets are representative.

## Clean, high-quality data (2.2.C, 2.2.D)

| Issue | Example in `2_2c` | Common fixes |
|---|---|---|
| **Missing values** | `age = None` | Drop the row, fill with the mean or median, or go back to the source |
| **Outliers** | `age = 250` | Check whether it is an error; remove it or cap it to a valid range |
| **Inconsistent types** | `"45"` (text), `"forty"` | Convert to numbers; reject values that can't be converted |
| **Formatting errors** | `"37,0"` (comma decimal) | Standardise the format, then convert |
| **Inconsistent labels** | `"PASS"` vs `"pass"` | Standardise case and spelling |

The script fills gaps with the **median**, which is less affected by outliers than the mean, and marks each filled value. Always record what you changed.

## Try it yourself

1. In `2_2a`, change `test_fraction` to `0.5`. How do the learned rule and the test accuracy change?
2. In `2_2b`, change `random.seed(3)` to other numbers. Is the memoriser ever better on the test set?
3. In `2_2c`, add a patient with `temp_c = 3.7` (probably meant to be 37). Is it caught?

## Exam tips

- Know the workflow steps **in order**.
- The test set must be **unseen** during training. That is the whole point of splitting.
- Learn the common data issues: **missing values, outliers, inconsistent types**.

## Check your understanding

1. Why is it a mistake to evaluate a model on its training data?
2. A dataset has a column "salary" containing `"45,000"`, `52000` and `"n/a"`. Name two issues.
3. Put these in order: evaluate, collect, train, clean, inference, split.

<details><summary>Answers</summary>

1. The model may have memorised the training data, so the score overestimates how it will perform on new data.
2. Inconsistent types (text vs number), formatting (the thousands comma) and a missing value (`"n/a"`).
3. Collect → clean → split → train → evaluate → inference.
</details>
