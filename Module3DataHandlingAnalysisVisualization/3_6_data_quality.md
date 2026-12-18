# 3.6 Explain the Importance of Data Quality in AI

**Examples:**

- `3_6a_data_quality_audit.py`: a repeatable audit of `students_dirty.csv`
- `3_6b_bad_data_bad_predictions.py`: the same model trained on five versions of the same data
- `3_6c_preprocessing_pipeline.py`: the cleaning steps as a reusable pipeline
- `3_6d_dataset_suitability.py`: five checks and a GO / FIX FIRST / STOP verdict

**Syllabus keywords:** data quality, noise, outliers, inconsistent labels, preprocessing, bias, accuracy, dataset suitability

---

## Common data problems (3.6.A)

| Problem | Looks like | Found by |
|---|---|---|
| **Missing values** | empty cells, `NaN` | `df.isna().sum()` |
| **Duplicates** | the same row twice | `df.duplicated().sum()` |
| **Noise** | random error in a measurement | a histogram or scatter (3.5) |
| **Outliers** | `-999`, a score of `910` | range checks, charts |
| **Inconsistent formatting** | `" 72 "`, `93%`, `maths` vs `MATHS` | string checks |
| **Type mismatches** | `"eighty-three"` in a number column | `pd.to_numeric(errors="coerce")` |
| **Labelling errors** | `Positive` and `positive` as two classes | compare against the agreed label set |

The audit in `3_6a` finds **12 findings across 12 rows**, and only **5 rows (42%)** are fully usable.

## Poor data → inaccurate and biased predictions (3.6.B)

`3_6b` trains the identical k-NN classifier on five versions of the same data:

| Training data | Accuracy |
|---|---|
| clean | 100% |
| noisy features | 92% |
| 10% of labels wrong | 99% |
| 30% of labels wrong | 87% |
| biased sample (only obvious declines kept) | 87% |

Two things to take from the table:

- **Mislabelled data is the hardest fault to spot** — the file looks perfectly well formed. A vote
  of five neighbours absorbs a 10% error rate; at 30% it can't, and the learned boundary moves.
- **The headline number hides bias.** The biased sample scores 87% overall but only **56%** on
  borderline rejections — a group it was never shown. That is bias arising from how the data was
  *collected*, and no change of algorithm fixes it.

> Always break accuracy down **by group** before you trust it.

## The role of preprocessing (3.6.C)

Put the steps in functions and run them as a pipeline, so the same transformations apply to
training data, test data and every live row:

```python
PIPELINE = [standardise_text, convert_numbers, drop_impossible, drop_unusable, deduplicate]
```

**Order matters.** Convert types *before* range-checking (you can't compare `"eighty-three"` to
100), and standardise text *before* deduplicating (or `Niamh Kelly` and `niamh kelly` survive as
two people).

Scaling has its own rule:

```python
scaler = fit_scaler(train_rows, ["score"])   # learn min/max on TRAINING data
test_scaled = apply_scaler(test_rows, scaler)  # apply the SAME numbers
```

A test value above the training maximum correctly scales above 1. Rescaling the test set on its
own min/max would hide that and leak information.

## Is the dataset suitable at all? (3.6.D)

Five questions, from `3_6d`:

| Question | What you are checking |
|---|---|
| **Enough?** | hundreds of examples of *every* class, not just overall |
| **Balanced?** | a class under ~10% needs precision and recall, not accuracy |
| **Diverse?** | all from one source, one season, one shop → it won't generalise |
| **Consistent?** | `Positive` and `positive` are two classes to a computer |
| **Complete?** | how much is missing — and is it missing for a *reason*? |

Verdicts: **GO** · **FIX FIRST** · **STOP**. When it's STOP, the honest options are: collect better
data, narrow the question to one the data can answer, solve it with rules instead, or don't build it.

## Clean data and model performance (3.6.E)

> A model can only learn the patterns that are actually in the data, so every fault in the data
> becomes a fault in the predictions — and no choice of algorithm will undo it.

This is why "garbage in, garbage out" is arithmetic rather than a slogan, and why data preparation
takes longer than training on most real projects.

## Try it yourself

1. Run `3_6a`, clean the file with `3_6c`, then run the audit again on the cleaned rows. Does it
   come back with zero findings?
2. In `3_6b`, change the label-flip rate to 50%. What accuracy would you expect *before* you run it?
3. In `3_6c`, swap `convert_numbers` and `drop_impossible` in `PIPELINE`. What breaks, and why?
4. In `3_6d`, write the dataset you would need for "predict which students will fail". Does any
   such dataset exist in your organisation? Should it?

## Exam tips

- Be able to name the common data problems: noise, missing values, duplicates, inconsistent
  formatting, labelling errors.
- Know that **biased data produces biased predictions** regardless of the algorithm.
- Preprocessing is part of the workflow, not a one-off tidy-up: the same steps must run on live data.
- "Too small, low diversity, inconsistent labels" are the standard reasons a dataset is unsuitable.
- Expect a question whose correct answer is *fix the data*, not *change the model*.

## Check your understanding

1. A fraud dataset is 98% "ok". Why is 98% accuracy a meaningless result?
2. Your model scores 91% overall but 54% for one group of customers. What is the likely cause?
3. Why must a scaler's min and max come from the training data only?
4. Give two reasons a dataset might be unsuitable for training even though it is perfectly clean.

<details><summary>Answers</summary>

1. A model that always predicts "ok" gets 98% and catches no fraud. Use precision and recall.
2. That group is under-represented in, or missing from, the training data — bias from collection.
3. Otherwise information about the test data leaks into preparation, and the test score flatters
   the model.
4. Too few rows (or too few of one class); and data from only one source, season or population, so
   it won't generalise.
</details>
