# 1.5 Identify Requirements for Building AI-Driven Solutions

**Example:** `1_5_ai_requirements.py`
**Syllabus keywords:** AI requirements, success metrics, problem definition, stakeholders, evaluation, project goals, AI adoption

---

## What you need before building an AI solution (1.5.A)

Many AI projects fail before any model is built because the basics were missing. Check these requirements first:

| Requirement | Key question | Warning sign |
|---|---|---|
| **Problem definition** | What exactly are we solving, for whom? | "Let's use AI somewhere" |
| **Objective / project goal** | What business outcome do we want? | Vague goals such as "be innovative" |
| **Success metric** | How will we *measure* success, and what target counts as good enough? | No number, no target |
| **Data availability** | Do we have enough relevant data? Is it labeled? Can we legally use it? | Little data, no labels, privacy issues |
| **Data representativeness** | Does the data reflect real-world use? | Data from one region, season or group only |
| **Stakeholders** | Who owns, uses, pays for and is affected by the system? | No business owner, users not consulted |
| **Constraints** | Budget, time, compute, regulation, explainability | Unrealistic expectations |

**In the code:** `assess()` checks an `AIProposal` against this list.

- The **support-ticket router** is READY.
- The **"use AI somewhere" initiative** fails almost every check.
- The **payroll tax calculator** is NOT SUITABLE because exact rules exist.

## Success metrics (1.5.B)

A success metric is meaningful only when compared with:

- a **target**: the level agreed with stakeholders in advance (for example 90% accuracy)
- a **baseline**: what you get with *no* AI or the simplest possible approach

| Metric type | Examples |
|---|---|
| **Technical (model) metrics** | Accuracy, precision, recall, error rate (Module 2) |
| **Business metrics** | Time saved, cost reduced, revenue increased, customer satisfaction |
| **Operational metrics** | Response time, uptime, cost per prediction |

**In the code:** the ticket router reaches **85%** accuracy.

- It **beats the baseline** (60%, from always guessing "tech"), so the AI adds value.
- It **misses the target** (90%), so it is not yet good enough.
- On the business side it cut response time by 26% against an objective of 30%.

> A model with 95% accuracy can be useless if 95% of the data belongs to one class. Always compare with a baseline.

## Suitable vs unsuitable problems for AI (1.5.C)

| Suitable for AI | Unsuitable for AI |
|---|---|
| Patterns are too complex for hand-written rules (images, language, fraud) | Exact rules exist (tax, VAT, unit conversion) |
| Lots of relevant historical data | Little or no data |
| Some error is tolerable or reviewed by humans | Zero tolerance for error and no human review |
| The task repeats at scale | One-off or rare decisions |
| A clear, measurable goal | Unclear or shifting goals |

## Try it yourself

1. Add your own `AIProposal` for a problem at your workplace. What verdict does it get?
2. Raise `MIN_EXAMPLES` to `20000`. Which proposal changes verdict?
3. Change three wrong predictions in `results` to correct ones. Does the model now meet the target?

## Exam tips

- Requirements questions usually turn on **problem definition, objectives, data availability and success metrics**.
- A success metric needs a **target** and should be compared with a **baseline**.
- If a problem can be solved exactly with rules, it is **not** an AI problem.

## Check your understanding

1. A manager says: "We want an AI chatbot. We'll figure out what it's for later." Which requirement is missing?
2. A churn-prediction model is 92% accurate, and 92% of customers never churn. Is that good?
3. Name three stakeholder groups for an AI system that screens job applications.

<details><summary>Answers</summary>

1. Problem definition (and objectives and success metrics).
2. No. A baseline that always predicts "no churn" also scores 92%, so the model adds nothing.
3. For example: HR / recruiters (users), applicants (affected), the legal / compliance team, and the hiring managers (owners).
</details>
