"""
PCEI Module 1 - Objective 1.4
Identify the Capabilities and Limitations of AI Systems

Covers:
  1.4.A  Typical capabilities: classification, prediction, pattern recognition
  1.4.B  Common limitations: lack of context, hallucinations, misclassification
  1.4.C  Why performance depends on data quality and diversity
         (generalization / robustness)
  1.4.D  When AI is appropriate vs inappropriate

Run:  python 1_4_capabilities_limitations.py
Uses only the Python standard library.
"""

from collections import Counter

# ===========================================================================
# CAPABILITIES (1.4.A)
# ===========================================================================


def classify_sentiment(review):
    """CLASSIFICATION: assign an input to one of a fixed set of categories."""
    positive = {"great", "excellent", "love", "good", "fantastic", "tasty"}
    negative = {"bad", "awful", "terrible", "cold", "slow", "rude"}
    words = review.lower().replace(".", "").replace(",", "").replace("!", "").split()
    score = sum(w in positive for w in words) - sum(w in negative for w in words)
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def predict_next(values):
    """PREDICTION: estimate a future/unknown value from known data.
    Uses the average change between consecutive values (a simple trend)."""
    changes = [b - a for a, b in zip(values, values[1:])]
    return values[-1] + sum(changes) / len(changes)


def most_common_pairs(baskets, top=3):
    """PATTERN RECOGNITION: find regularities humans might miss in lots of data."""
    pairs = Counter()
    for basket in baskets:
        items = sorted(set(basket))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairs[(items[i], items[j])] += 1
    return pairs.most_common(top)


def demo_capabilities():
    print("=" * 64)
    print("CAPABILITIES")
    print("=" * 64)
    print("Classification:")
    for r in ["Great food and excellent service!", "Cold chips and rude staff."]:
        print(f"  '{r}' -> {classify_sentiment(r)}")

    monthly_sales = [120, 130, 138, 151, 160]
    print(f"\nPrediction: sales {monthly_sales} -> next month ~ {predict_next(monthly_sales):.0f}")

    baskets = [["bread", "milk", "eggs"], ["bread", "butter", "milk"],
               ["beer", "crisps"], ["bread", "milk"], ["beer", "crisps", "dip"],
               ["milk", "eggs"], ["bread", "butter"]]
    print("\nPattern recognition (items often bought together):")
    for pair, count in most_common_pairs(baskets):
        print(f"  {pair} bought together {count} times")
    print()


# ===========================================================================
# LIMITATIONS (1.4.B)
# ===========================================================================


def demo_lack_of_context():
    print("=" * 64)
    print("LIMITATION 1: Lack of context -> misclassification")
    print("=" * 64)
    tricky = [
        ("The food was not bad at all.", "positive"),          # negation
        ("Oh great, another cold pizza. Love it.", "negative"),  # sarcasm
        ("The ice cream was nice and cold.", "positive"),        # 'cold' is good here
    ]
    for review, truth in tricky:
        guess = classify_sentiment(review)
        flag = "OK" if guess == truth else "WRONG"
        print(f"  {flag:<5} '{review}' -> model: {guess}, truth: {truth}")
    print("The model counts words; it does not understand meaning or situation.\n")


# A tiny "knowledge base" for a question-answering bot
FACTS = {
    "capital of ireland": "Dublin",
    "capital of france": "Paris",
    "boiling point of water": "100 C at sea level",
    "author of ulysses": "James Joyce",
}


def word_overlap(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / len(a | b)


def naive_bot(question):
    """Always answers with the closest-looking fact - never says 'I don't know'."""
    q = question.lower().rstrip("?")
    best = max(FACTS, key=lambda k: word_overlap(q, k))
    return FACTS[best]


def careful_bot(question, min_confidence=0.6):
    """Same idea, but refuses when it is not confident."""
    q = question.lower().rstrip("?")
    best = max(FACTS, key=lambda k: word_overlap(q, k))
    confidence = word_overlap(q, best)
    if confidence < min_confidence:
        return f"I don't know (best match only {confidence:.0%} similar)"
    return FACTS[best]


def demo_hallucination():
    print("=" * 64)
    print("LIMITATION 2: Hallucination - confident but made-up answers")
    print("=" * 64)
    for q in ["Capital of Ireland?", "Capital of Peru?", "Author of Dracula?"]:
        print(f"  Q: {q}")
        print(f"     naive bot  : {naive_bot(q)}")
        print(f"     careful bot: {careful_bot(q)}")
    print("The naive bot says Peru's capital is Dublin and that Joyce wrote")
    print("Dracula - fluent, confident and wrong. Real generative AI can do the")
    print("same, which is why outputs must be verified.\n")


# ===========================================================================
# DATA QUALITY & DIVERSITY -> generalization / robustness (1.4.C)
# ===========================================================================


def demo_generalization():
    print("=" * 64)
    print("LIMITATION 3: Poor generalization outside the training data")
    print("=" * 64)
    # Model learned ONLY from summer data: ice-cream sales vs temperature
    summer = [(18, 200), (20, 240), (22, 280), (25, 340), (28, 400)]
    # learn a straight line: sales = slope * temp + intercept
    n = len(summer)
    mean_t = sum(t for t, _ in summer) / n
    mean_s = sum(s for _, s in summer) / n
    slope = (sum((t - mean_t) * (s - mean_s) for t, s in summer)
             / sum((t - mean_t) ** 2 for t, _ in summer))
    intercept = mean_s - slope * mean_t
    print(f"Learned from summer data: sales = {slope:.1f} * temp {intercept:+.1f}")
    for temp in [24, 5, -2]:
        print(f"  {temp:>3} C -> predicted sales {slope * temp + intercept:>7.1f}")
    print("Within the training range the prediction is sensible. In winter it")
    print("predicts NEGATIVE sales - impossible. The data lacked diversity, so")
    print("the model is not robust to new situations.\n")


# ===========================================================================
# APPROPRIATE vs INAPPROPRIATE use (1.4.D)
# ===========================================================================


def ai_is_appropriate(task):
    reasons = []
    if task["exact_rules_known"]:
        reasons.append("exact rules exist -> use normal programming")
    if not task["enough_data"]:
        reasons.append("not enough data to learn from")
    if task["high_stakes"] and not task["human_review"]:
        reasons.append("high-stakes decision without human oversight")
    if not task["errors_tolerable"] and not task["human_review"]:
        reasons.append("no tolerance for occasional mistakes")
    return (len(reasons) == 0), reasons


def demo_appropriateness():
    print("=" * 64)
    print("WHEN IS AI APPROPRIATE?")
    print("=" * 64)
    tasks = [
        {"name": "Suggest films to watch", "exact_rules_known": False, "enough_data": True,
         "high_stakes": False, "human_review": False, "errors_tolerable": True},
        {"name": "Calculate VAT on an invoice", "exact_rules_known": True, "enough_data": True,
         "high_stakes": False, "human_review": False, "errors_tolerable": False},
        {"name": "Automatically reject loan applications", "exact_rules_known": False,
         "enough_data": True, "high_stakes": True, "human_review": False, "errors_tolerable": False},
        {"name": "Flag X-rays for a radiologist to review", "exact_rules_known": False,
         "enough_data": True, "high_stakes": True, "human_review": True, "errors_tolerable": False},
    ]
    for task in tasks:
        ok, reasons = ai_is_appropriate(task)
        print(f"  {'APPROPRIATE  ' if ok else 'INAPPROPRIATE'} {task['name']}")
        for r in reasons:
            print(f"      - {r}")
    print()


if __name__ == "__main__":
    demo_capabilities()
    demo_lack_of_context()
    demo_hallucination()
    demo_generalization()
    demo_appropriateness()
