# 2.5 Evaluate Machine Learning Models Using Basic Metrics

**Examples:**

- `2_5a_accuracy.py`: calculating accuracy, and the imbalanced-data trap
- `2_5b_confusion_matrix.py`: TP, FP, FN and TN for a spam filter
- `2_5c_precision_recall.py`: the trade-off as the decision threshold changes
- `2_5d_false_positives_negatives.py`: what each mistake costs at an airport scanner
- `2_5e_overfitting_underfitting.py`: comparing training and test accuracy

**Syllabus keywords:** accuracy, precision, recall, confusion matrix, overfitting, underfitting, model performance

---

## Accuracy (2.5.A)

```
accuracy = correct predictions / total predictions
```

8 correct out of 10 gives **80%**.

**The accuracy trap:** if 95% of transactions are legitimate, a model that *always* says "ok" scores **95% accuracy** and catches **zero** frauds. When classes are imbalanced, accuracy alone is misleading.

## The confusion matrix (2.5.B)

| | **Predicted YES** | **Predicted NO** |
|---|---|---|
| **Actual YES** | True Positive (TP) | False Negative (FN) |
| **Actual NO** | False Positive (FP) | True Negative (TN) |

**In `2_5b` (spam filter, 20 emails):** TP = 6, FN = 2, FP = 1, TN = 11, so accuracy = (6 + 11) / 20 = **85%**.

How to read the names: **True/False** says whether the model was *right*. **Positive/Negative** says what the model *predicted*.

## False positives and false negatives (2.5.C)

| Mistake | Model said | Truth | Also called | Airport example |
|---|---|---|---|---|
| **False positive** | YES | NO | False alarm (Type I error) | Innocent bag searched |
| **False negative** | NO | YES | Miss (Type II error) | Prohibited item gets through |

Which one is worse depends on the situation:

| Situation | Worse mistake | So prefer… |
|---|---|---|
| Disease screening | FN (a sick patient missed) | High recall |
| Airport security | FN (a weapon missed) | High recall |
| Spam filter | FP (an important email lost) | High precision |
| Court verdict | FP (an innocent person convicted) | High precision |

## Precision and recall (2.5.B)

```
precision = TP / (TP + FP)   → "When it says YES, how often is it right?"
recall    = TP / (TP + FN)   → "Of all the real YES cases, how many did it find?"
```

Spam filter from `2_5b`: precision = 6 / (6 + 1) = **86%**, recall = 6 / (6 + 2) = **75%**.

**The trade-off (`2_5c`):**

| Threshold | Precision | Recall |
|---|---|---|
| 0.85 (strict) | 100% | 40% |
| 0.70 | 75% | 60% |
| 0.50 | 67% | 80% |
| 0.30 (lenient) | 62% | 100% |

Flagging more cases raises recall but lowers precision, and the reverse.

## Overfitting and underfitting (2.5.D, 2.5.E)

| | Training score | Test score | Cause |
|---|---|---|---|
| **Overfitting** | Very high | Much lower | The model memorised noise; it is too complex |
| **Underfitting** | Low | Low | The model is too simple to capture the pattern |
| **Good fit** | Good | Good, and close to training | A balanced model |

**In `2_5e` (k-NN on noisy data):**

| k | Train | Test | Diagnosis |
|---|---|---|---|
| 1 | 100% | 67% | Overfitting |
| 9 | 82% | 75% | Reasonable |
| 25 | 81% | 78% | Reasonable |
| 80 (all points) | 60% | 55% | Underfitting |

**Fixes:**

- For overfitting: a simpler model, more training data, removing noisy features.
- For underfitting: a more flexible model, better features.

## Is the model performing well? (2.5.E)

A model is performing well when:

1. its **test** score meets the target
2. it **beats a simple baseline**, such as always predicting the most common class
3. there is only a **small gap** between training and test scores
4. the **costly** kind of error is kept low

## Try it yourself

1. In `2_5b`, change one FN into a TP. Recalculate accuracy, precision and recall by hand, then check.
2. In `2_5c`, add a threshold of 0.10. What happens to precision?
3. In `2_5e`, change the label noise from `0.1` to `0.3`. What happens to the best test accuracy?

## Exam tips

- Memorise the formulas: **accuracy = (TP + TN) / all**, **precision = TP / (TP + FP)**, **recall = TP / (TP + FN)**.
- Precision's denominator is everything the model *predicted* positive. Recall's denominator is everything that was *actually* positive.
- **Train high, test low → overfitting. Both low → underfitting.**

## Check your understanding

1. TP = 40, FP = 10, FN = 20, TN = 30. Calculate accuracy, precision and recall.
2. A cancer screening tool must not miss patients. Which metric should be prioritised?
3. A model scores 99% on training data and 62% on test data. What is the problem?

<details><summary>Answers</summary>

1. Accuracy = 70/100 = 70%. Precision = 40/50 = 80%. Recall = 40/60 ≈ 67%.
2. Recall, to minimise false negatives.
3. Overfitting.
</details>
