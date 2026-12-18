"""
PCEI Module 3 - Objective 3.3 (A)
Reading a list of numbers as a vector

One idea: to an AI system, an item is a LIST OF NUMBERS - a vector. Every
number is one feature, and every item in the dataset must use the same
features in the same order, or nothing can be compared.

Run:  python 3_3a_lists_as_vectors.py
Uses only the Python standard library.
"""


def add(a, b):
    """Element by element - the basis of every vector operation."""
    return [x + y for x, y in zip(a, b)]


def scale(vector, factor):
    return [x * factor for x in vector]


def dot(a, b):
    """The dot product: multiply pairwise, then add it all up."""
    return sum(x * y for x, y in zip(a, b))


def magnitude(vector):
    """The length of the vector: sqrt of the dot product with itself."""
    return dot(vector, vector) ** 0.5


if __name__ == "__main__":
    print("An item becomes a vector")
    print("=" * 62)
    feature_names = ["weight_g", "width_mm", "sweetness"]
    apple = [172, 74, 7.2]
    orange = [140, 67, 9.1]

    for name, value in zip(feature_names, apple):
        print(f"  {name:<12}{value}")
    print("  as a vector ->", apple)
    print("\nThe ORDER is a contract: position 0 is always weight, 1 always width.")
    print("Swap two features on one item only and every comparison is nonsense.")

    print("\nVector arithmetic")
    print("-" * 62)
    print("apple          ", apple)
    print("orange         ", orange)
    print("apple + orange ", add(apple, orange))
    print("apple * 2      ", scale(apple, 2))
    print("dot(a, o)      ", f"{dot(apple, orange):.1f}", " <- used by cosine similarity (3_3c)")
    print("magnitude(apple)", f"{magnitude(apple):.2f}")

    print("\nA dataset is a list of vectors, plus a parallel list of labels")
    print("-" * 62)
    features = [
        [172, 74, 7.2],
        [140, 67, 9.1],
        [118, 38, 9.6],
    ]
    labels = ["apple", "orange", "banana"]
    for vector, label in zip(features, labels):
        print(f"  {str(vector):<22}-> {label}")
    print("\n  rows    = items (3 here)")
    print("  columns = features (3 here)")
    print("  labels  = the answer, kept separate from the features")

    print("\nThings that are NOT yet vectors")
    print("-" * 62)
    print("  'large'      -> text. Encode it: small=0, medium=1, large=2")
    print("  '2026-03-14' -> a date. Turn it into a number: day of year, or age in days")
    print("  'Galway'     -> a category with no order. Use one column per county (0/1)")
    print("\nTurning anything into a fixed-length list of numbers is the whole job of")
    print("feature preparation. Everything after that is arithmetic.")
