"""
PCEI Module 2 - Objective 2.3 (A, B, C)
Decision trees

One idea: a DECISION TREE predicts by asking a sequence of yes/no
questions about the features, following branches until it reaches a
leaf that holds the answer. The questions are LEARNED from data - the
algorithm picks the question that best separates the labels at each step.

Use for: classification (and regression) where the reasoning must be
easy to explain. Example: should a bank approve a small loan?

Run:  python 2_3b_decision_tree.py
Uses only the Python standard library.
"""

# A tree written as nested dictionaries. Each node asks one question.
TREE = {
    "question": ("income_k", 30),          # is income_k >= 30 ?
    "no": {"leaf": "REJECT"},
    "yes": {
        "question": ("missed_payments", 2),  # missed_payments >= 2 ?
        "yes": {"leaf": "REJECT"},
        "no": {
            "question": ("years_employed", 1),
            "yes": {"leaf": "APPROVE"},
            "no": {"leaf": "REFER TO HUMAN"},
        },
    },
}


def predict(node, applicant, path=None):
    """Walk down the tree, recording each question asked."""
    path = path or []
    if "leaf" in node:
        return node["leaf"], path
    feature, threshold = node["question"]
    answer = "yes" if applicant[feature] >= threshold else "no"
    path.append(f"{feature} >= {threshold}? {answer}")
    return predict(node[answer], applicant, path)


# Learning the FIRST question from data: which split makes the fewest mistakes?
TRAINING = [
    ({"income_k": 22}, "REJECT"), ({"income_k": 28}, "REJECT"), ({"income_k": 25}, "REJECT"),
    ({"income_k": 35}, "APPROVE"), ({"income_k": 48}, "APPROVE"), ({"income_k": 55}, "APPROVE"),
    ({"income_k": 31}, "APPROVE"), ({"income_k": 40}, "APPROVE"),
]


def best_split(rows, feature):
    def errors(t):
        return sum((r[feature] >= t) != (label == "APPROVE") for r, label in rows)
    return min(sorted({r[feature] for r, _ in rows}), key=errors)


if __name__ == "__main__":
    print("Decision tree: a chain of learned yes/no questions")
    print("=" * 56)
    print(f"Learning the first question from data: income_k >= {best_split(TRAINING, 'income_k')}")
    print("(the tree below uses a rounded 30 for its first question)\n")

    applicants = {
        "Aoife": {"income_k": 45, "missed_payments": 0, "years_employed": 6},
        "Brian": {"income_k": 25, "missed_payments": 0, "years_employed": 3},
        "Ciara": {"income_k": 60, "missed_payments": 3, "years_employed": 10},
        "Declan": {"income_k": 38, "missed_payments": 1, "years_employed": 0},
    }
    for name, data in applicants.items():
        decision, path = predict(TREE, data)
        print(f"{name:<7} -> {decision}")
        for step in path:
            print(f"          {step}")
    print("\nHow it predicts: follow RULES from the root to a leaf.")
    print("Strength: every decision can be explained step by step.")
