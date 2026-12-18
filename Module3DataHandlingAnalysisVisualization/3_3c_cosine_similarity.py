"""
PCEI Module 3 - Objective 3.3 (B)
Cosine similarity

One idea: cosine similarity measures the ANGLE between two vectors, not the
distance between their tips. It ignores size, so a long document and a short
one about the same topic still score as similar. 1.0 = same direction,
0.0 = unrelated. It is the standard measure for text and for embeddings.

Run:  python 3_3c_cosine_similarity.py
Uses only the Python standard library (math, collections).
"""

import math
from collections import Counter


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine_similarity(a, b):
    bottom = math.sqrt(dot(a, a)) * math.sqrt(dot(b, b))
    return dot(a, b) / bottom if bottom else 0.0


def to_vector(text, vocabulary):
    """Word-frequency vector: one slot per vocabulary word (bag of words)."""
    counts = Counter(text.lower().replace(".", "").split())
    return [counts[word] for word in vocabulary]


if __name__ == "__main__":
    print("Direction, not size")
    print("=" * 62)
    short = [1, 2]
    long_ = [5, 10]            # same direction, five times longer
    other = [2, 1]
    print(f"  short {short}  long {long_}  other {other}")
    print(f"  cosine(short, long )  = {cosine_similarity(short, long_):.3f}  <- identical direction")
    print(f"  cosine(short, other)  = {cosine_similarity(short, other):.3f}")
    print(f"  Euclidean(short, long) = {math.dist(short, long_):.2f}  <- distance says 'far apart'")
    print("  Cosine says they are the same thing, just more of it.")

    print("\nWhy that matters for text")
    print("-" * 62)
    docs = {
        "A (short)": "delivery was late and the delivery box was damaged",
        "B (long) ": "delivery delivery delivery late late box box damaged damaged slow",
        "C (other)": "great quality and excellent value, very happy",
    }
    vocabulary = ["delivery", "late", "box", "damaged", "quality", "value", "happy"]
    print("  vocabulary:", vocabulary)
    vectors = {}
    for name, text in docs.items():
        vectors[name] = to_vector(text, vocabulary)
        print(f"  {name}: {vectors[name]}")

    print()
    names = list(docs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            print(f"  cosine({a}, {b}) = {cosine_similarity(vectors[a], vectors[b]):.3f}")
    print("\n  A and B are about the same complaint, so cosine is high even though")
    print("  B uses far more words. C is about something else entirely.")

    print("\nReading the score")
    print("-" * 62)
    print("   1.0  identical direction")
    print("   0.7+ strongly similar")
    print("   0.0  nothing in common (for word counts, no shared words)")
    print("  -1.0  opposite direction (only possible with negative values,")
    print("        so it does not happen with word counts)")

    print("\nDistance or cosine?")
    print("-" * 62)
    print("  Euclidean / Manhattan -> physical measurements, where size matters")
    print("  Cosine                -> text, embeddings, ratings, where PATTERN matters")
