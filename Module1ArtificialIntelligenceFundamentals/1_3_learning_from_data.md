# 1.3 Describe How AI Systems Learn From Data

**Example:** `1_3_learning_from_data.py`
**Syllabus keywords:** training, inference, features, labels, predictions, labeled data, unlabeled data, feedback, data quality, learning from data

---

## Learning from data (1.3.A)

In traditional programming a human writes the rules:

```
Rules + Data  ──►  Program  ──►  Answers
```

In machine learning, the computer works out the rules from examples:

```
Data + Answers (labels)  ──►  Learning algorithm  ──►  Rules (the model)
```

**In the code:** nobody tells the program that "4.5 hours is enough to pass". The `train()` function tries every possible threshold and keeps the one that makes the fewest mistakes on the examples. The rule is **learned**.

## Features, labels and predictions (1.3.C)

| Term | Meaning | Example |
|---|---|---|
| **Feature** | An input variable the model looks at | Hours studied |
| **Label** | The known correct answer for a training example | `"pass"` / `"fail"` |
| **Prediction** | The model's output for an input | `"pass"` |
| **Model** | What was learned (here, a single threshold number) | `hours >= 4.5` |

Real models usually use many features, such as hours studied, attendance and previous grades. The principle is the same: the model learns how features relate to labels.

## Training vs inference (1.3.B)

| | Training | Inference |
|---|---|---|
| Purpose | Build the model | Use the model |
| Needs labels? | Yes (for supervised learning) | No |
| When | Once, or occasionally to retrain | Every time a prediction is needed |
| Cost | Slow and compute-heavy | Usually fast and cheap |
| Example | Finding the best threshold from 15 students | Predicting a new student's result |

**Why keep test data separate?** The script measures accuracy on `TEST_DATA`, which the model never saw during training. Accuracy on the training data alone can be misleading, because the model may simply have memorised it.

## Labeled vs unlabeled data (1.3.D)

| | Labeled data | Unlabeled data |
|---|---|---|
| Contains | Features **and** correct answers | Features only |
| Used for | Supervised learning (classification, prediction) | Unsupervised learning (finding groups and structure) |
| Cost to obtain | Expensive: someone must label it | Cheap and plentiful |
| Example | Emails marked spam / not spam | A folder of unsorted emails |

**In the code:** `demo_unlabeled()` splits unlabeled study hours into two groups at the largest gap. The algorithm finds the groups but cannot *name* them. A human has to interpret them.

## Feedback loops (1.3.E)

A **feedback loop** happens when an AI system's output affects the data it later learns from or acts on.

- **Positive use:** a user marks an email "not spam", and the filter improves.
- **Risky use:** a news recommender shows "Sport" because it is slightly more popular. More people then click Sport because that is what they see, so it gets recommended even more. The script shows a small early lead growing to dominate everything.

Feedback loops can **amplify bias** (predictive policing, hiring tools) and create **filter bubbles** (social media). Watch for them whenever a model's predictions influence future training data.

## Data quality (1.3.F)

> **Garbage in, garbage out.** A model can only be as good as the data it learns from.

| Problem | What it means | Effect in the script |
|---|---|---|
| **Noise / label errors** | Some labels are wrong | The learned threshold jumps to 10 h and test accuracy drops to 50% |
| **Bias** | The data does not represent the real population (only heavy studiers) | The threshold drifts and accuracy drops to 75% |
| **Gaps** | Important ranges are missing (no data for 3–7 h) | The model guesses badly in exactly the region that matters, at 62% |

The algorithm was **identical** in all four runs. Only the data changed.

## Try it yourself

1. Add `(4, "pass")` and `(6, "fail")` to `TRAINING_DATA`. What happens to the threshold and the accuracy?
2. Change the noise probability from `0.3` to `0.1`, then to `0.5`.
3. In the feedback loop, start all three topics at 10 clicks. Does one still dominate?

## Exam tips

- Be able to label the **feature**, **label** and **prediction** in a short scenario.
- Training **needs labels** (in supervised learning). Inference does not.
- Know the three data-quality problems in the syllabus: **noise, bias, gaps**.

## Check your understanding

1. A bank predicts loan default from income, age and existing debt. What are the features and what is the label?
2. Which phase happens when you ask a phone's voice assistant a question: training or inference?
3. A face-recognition system was trained mostly on photos of young adults. What data-quality problem is this, and what might happen?

<details><summary>Answers</summary>

1. Features: income, age, existing debt. Label: defaulted (yes/no).
2. Inference. The model is already trained and is being used.
3. Bias (unrepresentative data). It is likely to be less accurate for children and older people.
</details>
