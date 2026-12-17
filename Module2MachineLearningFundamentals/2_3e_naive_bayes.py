"""
PCEI Module 2 - Objective 2.3 (A, B, C)
Naive Bayes

One idea: Naive Bayes predicts the most PROBABLE label, using how often
each feature (e.g. each word) appeared with each label in the training
data. It is "naive" because it assumes the features are independent of
each other - a simplification that works surprisingly well for text.

Use for: text classification - spam filtering, sentiment, topic tagging.

The run prints the multiplication word by word: the counts behind each
probability, which label each word favours and by how much, and the two
products being compared. The verdict is the easy part; the table is the
lesson.

Run:  python 2_3e_naive_bayes.py
Uses only the Python standard library.
"""

import math
import string
from collections import Counter

TRAINING = [
    ("win a free prize now", "spam"),
    ("free money click now", "spam"),
    ("claim your free prize", "spam"),
    ("urgent win cash now", "spam"),
    ("meeting moved to friday", "ham"),
    ("lunch on friday with the team", "ham"),
    ("please review the attached report", "ham"),
    ("can we move the meeting", "ham"),
]


def tokenise(text):
    """Turn raw text into comparable words: lower case, no punctuation.

    'FREE' and 'free' are the same word to a human and must be the same
    word to the model; so are 'now!' and 'now'. Without this step every
    capitalised or punctuated word is a word the model has never seen,
    and the message is classified on no evidence at all.

    str.strip() only removes punctuation from the ENDS of a word, which
    is enough here. Real tokenisers do more - that is objective 4.3.
    """
    words = (word.strip(string.punctuation) for word in text.lower().split())
    return [word for word in words if word]        # drop anything left empty


def train(rows):
    word_counts = {"spam": Counter(), "ham": Counter()}
    label_counts = Counter()
    for text, label in rows:
        label_counts[label] += 1
        word_counts[label].update(tokenise(text))
    vocabulary = set(w for c in word_counts.values() for w in c)
    return word_counts, label_counts, vocabulary


def word_prob(word, label, model):
    """P(word | label), with +1 (Laplace) smoothing so an unseen word is never 0.

    Without the +1, a single word never seen with this label would make the
    whole product zero - one unknown word would veto every other piece of
    evidence. The denominator gains len(vocab) to match, so the probabilities
    still add up to 1 across the vocabulary.
    """
    word_counts, label_counts, vocab = model
    total_words = sum(word_counts[label].values())
    return (word_counts[label][word] + 1) / (total_words + len(vocab))


def score(text, label, model):
    """log P(label) + sum of log P(word | label).

    Logs, because multiplying many small probabilities underflows to zero.
    Adding logs is the same comparison, done safely.
    """
    word_counts, label_counts, vocab = model
    log_p = math.log(label_counts[label] / sum(label_counts.values()))
    for word in tokenise(text):
        log_p += math.log(word_prob(word, label, model))
    return log_p


def explain(text, model):
    """Print the multiplication, word by word, so the class can follow it."""
    word_counts, label_counts, vocab = model
    words = tokenise(text)
    print(f"Message: '{text}'")
    if words != text.split():
        print(f"  tokenised to: {' '.join(words)}")
    print("  " + "-" * 62)
    print(f"  {'word':<11}{'spam':>5}{'ham':>5}   {'P(w|spam)':>9} {'P(w|ham)':>9}"
          f"   favours")
    for word in words:
        p_spam = word_prob(word, "spam", model)
        p_ham = word_prob(word, "ham", model)
        if p_spam > p_ham:
            favours = f"spam x{p_spam / p_ham:.1f}"
        else:
            favours = f"ham  x{p_ham / p_spam:.1f}"
        print(f"  {word:<11}{word_counts['spam'][word]:>5}{word_counts['ham'][word]:>5}"
              f"   {p_spam:>9.4f} {p_ham:>9.4f}   {favours}")

    total = sum(label_counts.values())
    print(f"  {'(prior)':<11}{'':>5}{'':>5}"
          f"   {label_counts['spam'] / total:>9.4f} {label_counts['ham'] / total:>9.4f}"
          f"   how common each label is")
    print("  " + "-" * 62)

    # The score IS this product; the code uses logs of it to stay safe.
    products = {}
    for label in ("spam", "ham"):
        product = label_counts[label] / total
        for word in words:
            product *= word_prob(word, label, model)
        products[label] = product
    print(f"  {'multiplied':<11}{'':>5}{'':>5}"
          f"   {products['spam']:>9.2e} {products['ham']:>9.2e}   <- compare these")

    label, probs = classify(text, model)
    print(f"  as percentages:        P(spam) = {probs['spam']:.0%}   "
          f"P(ham) = {probs['ham']:.0%}")
    print(f"  VERDICT: {label.upper()}\n")


def classify(text, model):
    scores = {label: score(text, label, model) for label in ("spam", "ham")}
    # convert log scores back into probabilities that add up to 1
    biggest = max(scores.values())
    exp = {l: math.exp(s - biggest) for l, s in scores.items()}
    total = sum(exp.values())
    probs = {l: v / total for l, v in exp.items()}
    return max(probs, key=probs.get), probs


if __name__ == "__main__":
    print("=" * 64)
    print("Naive Bayes: pick the most probable label")
    print("=" * 64)
    model = train(TRAINING)
    word_counts = model[0]
    print("Learned word counts (a few):")
    for w in ["free", "now", "meeting", "friday"]:
        print(f"  {w:<8} spam={word_counts['spam'][w]}  ham={word_counts['ham'][w]}")

    word_counts, label_counts, vocab = model
    print(f"\nTrained on {sum(label_counts.values())} messages "
          f"({label_counts['spam']} spam, {label_counts['ham']} ham), "
          f"vocabulary {len(vocab)} words.")
    print(f"Word totals: spam {sum(word_counts['spam'].values())}, "
          f"ham {sum(word_counts['ham'].values())}. Those are the denominators below.\n")

    print("=" * 64)
    print("The multiplication, word by word")
    print("=" * 64)
    for msg in ["free prize now", "FREE PRIZE NOW!!!",
                "meeting on friday", "free lunch friday"]:
        explain(msg, model)

    print("=" * 64)
    print("What to notice")
    print("=" * 64)
    print("  * Every probability is a COUNT divided by a total. That is the")
    print("    whole model: no fitting, no iteration, just counting.")
    print("  * 'free lunch friday' is a close call - 'free' pulls one way,")
    print("    'lunch' and 'friday' pull back slightly harder. Would you send")
    print("    a 55/45 decision to the junk folder? That is objective 2.5.")
    print("  * Shouting makes no difference: 'FREE PRIZE NOW!!!' is tokenised")
    print("    to the same three words as 'free prize now', so it gets the same")
    print("    verdict. Skip that step and NONE of those words would match,")
    print("    leaving the model to decide on no evidence at all.")
    print("  * A word seen with NEITHER label still scores, thanks to the +1.")
    print("    Without it, one unknown word would zero the entire product.")
    print("  * The percentages are overconfident: 98% is not a real 98%,")
    print("    because 'naive' means the words are treated as independent")
    print("    when plainly they are not. The ranking survives; the number")
    print("    should not be quoted.")
    print("\nHow it predicts: by PROBABILITY - which label makes these words most likely?")
    print("\nNext: 2_3ij_spam_filter/ runs this same model over 262 messages,")
    print("measures it, and puts it behind a window you can type into.")
