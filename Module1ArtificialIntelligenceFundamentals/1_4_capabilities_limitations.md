# 1.4 Identify the Capabilities and Limitations of AI Systems

**Example:** `1_4_capabilities_limitations.py`
**Syllabus keywords:** capabilities, limitations, hallucinations, generalization, robustness, context, failure cases

---

## What AI does well (1.4.A)

| Capability | Meaning | Example in the script | Real-world examples |
|---|---|---|---|
| **Classification** | Put an input into one of a fixed set of categories | Review → positive / negative / neutral | Spam filtering, medical image triage, document routing |
| **Prediction** | Estimate an unknown or future value | Next month's sales from a trend | Demand forecasting, house prices, delivery times |
| **Pattern recognition** | Find regularities in large amounts of data | Items often bought together | Fraud detection, product recommendations, anomaly detection |

AI is strongest when there is **lots of data**, the task is **repetitive**, and **occasional errors are acceptable** or can be caught.

## What AI does badly (1.4.B)

### Lack of context

AI systems process patterns, not meaning. The keyword sentiment classifier fails on:

- **Negation:** "not bad at all" is counted as negative because of "bad".
- **Sarcasm:** "Oh great, another cold pizza. Love it." is counted as positive.
- **Domain context:** "cold" is bad for pizza but good for ice cream.

Modern models handle these better, but they still lack real-world understanding, common sense and knowledge of *your* specific situation.

### Hallucinations

A **hallucination** is an output that is fluent and confident but **false or made up**. It is a well-known problem with generative AI and LLMs, which may invent facts, quotes, statistics or references.

**In the code:** `naive_bot()` always returns the closest-looking fact, so it says the capital of Peru is Dublin. `careful_bot()` measures its confidence and says *"I don't know"* below a threshold. Real systems reduce hallucinations by grounding answers in trusted sources, but cannot eliminate them. **Always verify important outputs.**

### Misclassification

Every classifier makes mistakes. What matters is **how often**, **which kind** of mistake (more in Module 2: false positives vs false negatives) and **what each mistake costs**.

## Why data quality and diversity matter (1.4.C)

| Term | Meaning |
|---|---|
| **Generalization** | Performing well on new data the model has not seen before |
| **Robustness** | Coping with unusual, noisy or changed inputs without failing badly |
| **Failure case** | A situation where the model predictably gets things wrong |

**In the code:** a model trained only on summer temperatures (18–28 °C) predicts sensible ice-cream sales at 24 °C but **negative** sales at 5 °C. The training data lacked **diversity**, so the model cannot generalise outside the range it has seen. The same thing happens with:

- self-driving systems trained only in sunshine, then facing snow
- speech recognition trained on a few accents
- medical models trained in one hospital, then used in another

## When to use AI and when not to (1.4.D)

| AI is a good fit when… | AI is a poor fit when… |
|---|---|
| Rules are too complex to write by hand | Exact rules are known (tax, VAT, sorting) |
| Plenty of relevant data exists | Data is scarce, poor or unrepresentative |
| Occasional errors are acceptable or reviewed | Errors are unacceptable and nobody reviews them |
| Patterns change and need re-learning | Decisions must be fully explainable by law |
| A human stays in the loop for high-stakes decisions | It would make life-changing decisions on its own |

**In the code:** `ai_is_appropriate()` applies this checklist. Note the difference between *automatically rejecting* loans (inappropriate) and *flagging* X-rays for a radiologist (appropriate, because a human decides).

## Try it yourself

1. Improve `classify_sentiment()` so that "not" flips the next word's sentiment. Does "not bad at all" now work? What new mistakes appear?
2. Change `min_confidence` in `careful_bot()` to `0.3`. What happens?
3. Add winter data such as `(5, 40)` and `(0, 20)` to the ice-cream example. Does the line become more realistic?

## Exam tips

- Learn the three capabilities (**classification, prediction, pattern recognition**) and the three limitations (**lack of context, hallucinations, misclassification**).
- A hallucination is **confident and wrong**, not just uncertain.
- "Inappropriate" usually means exact rules exist, data is poor, or a high-stakes decision has no human oversight.

## Check your understanding

1. An AI assistant gives you a reference to a research paper that does not exist. What is this called?
2. A model trained on daytime photos fails at night. Which property is lacking?
3. Should an AI system calculate employees' income tax? Why or why not?

<details><summary>Answers</summary>

1. A hallucination.
2. Generalization / robustness (because of a lack of diversity in the training data).
3. No. Exact rules exist and errors are unacceptable, so traditional programming is the better choice.
</details>
