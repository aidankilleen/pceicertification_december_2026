"""
PCEI Module 2 - Objective 2.4 (D)
A rule-based sentiment classifier

One idea: score a piece of text by counting positive and negative words,
with simple extra rules for NEGATION ('not good') and INTENSIFIERS
('very good'). No training data - just word lists and rules.

Run:  python 2_4d_rule_based_sentiment.py
Uses only the Python standard library.
"""

import string

POSITIVE = {"good", "great", "excellent", "love", "friendly", "fast", "tasty", "helpful"}
NEGATIVE = {"bad", "terrible", "awful", "slow", "rude", "cold", "broken", "hate"}
NEGATIONS = {"not", "never", "no", "isn't", "wasn't", "don't"}
INTENSIFIERS = {"very": 2, "really": 2, "extremely": 3}


def sentiment(text):
    words = text.lower().translate(str.maketrans("", "", string.punctuation.replace("'", ""))).split()
    score = 0
    for i, word in enumerate(words):
        value = 1 if word in POSITIVE else -1 if word in NEGATIVE else 0
        if value == 0:
            continue
        previous = words[i - 1] if i > 0 else ""
        if previous in INTENSIFIERS:
            value *= INTENSIFIERS[previous]
        if previous in NEGATIONS or (i > 1 and words[i - 2] in NEGATIONS):
            value = -value                      # 'not good' -> negative
        score += value
    label = "positive" if score > 0 else "negative" if score < 0 else "neutral"
    return label, score


REVIEWS = [
    "The staff were friendly and the food was great!",
    "Terrible service, cold food and rude waiter.",
    "The pizza was not bad at all.",
    "Delivery was very slow.",
    "It was okay.",
    "Oh great, they lost my order again.",   # sarcasm - rules can't see it
]

if __name__ == "__main__":
    print("Rule-based sentiment classifier")
    print("=" * 66)
    for review in REVIEWS:
        label, score = sentiment(review)
        print(f"{label:<9} (score {score:+d})  {review}")
    print("\nThe negation rule fixes 'not bad', but sarcasm still fools it.")
    print("This is the limit of hand-written rules - ML models learn such")
    print("patterns from many labeled examples instead.")
