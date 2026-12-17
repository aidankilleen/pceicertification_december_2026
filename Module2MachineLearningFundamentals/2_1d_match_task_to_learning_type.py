"""
PCEI Module 2 - Objective 2.1 (B, C)
Matching tasks to the right type of machine learning

One idea: ask three questions about the task.
  1. Do we have examples WITH the correct answers?      -> SUPERVISED
  2. Do we only want to find groups/structure?           -> UNSUPERVISED
  3. Does an agent learn by acting and getting rewards?  -> REINFORCEMENT

Run:  python 2_1d_match_task_to_learning_type.py
Uses only the Python standard library.
"""


def learning_type(has_labels, wants_groups, learns_from_rewards):
    if learns_from_rewards:
        return "Reinforcement"
    if has_labels:
        return "Supervised"
    if wants_groups:
        return "Unsupervised"
    return "Unclear - collect labels or define the goal"


# (task, has_labels, wants_groups, learns_from_rewards, expected)
TASKS = [
    ("Classify emails as spam / not spam (past emails marked)", True, False, False, "Supervised"),
    ("Predict house prices from past sales", True, False, False, "Supervised"),
    ("Group customers into segments for marketing", False, True, False, "Unsupervised"),
    ("Spot unusual bank transactions (no fraud labels)", False, True, False, "Unsupervised"),
    ("Teach a program to play chess by playing games", False, False, True, "Reinforcement"),
    ("Robot learns to balance by trying and falling", False, False, True, "Reinforcement"),
    ("Diagnose disease from scans labelled by doctors", True, False, False, "Supervised"),
]


if __name__ == "__main__":
    print("Which type of machine learning fits the task?")
    print("=" * 78)
    print(f"{'Task':<56} {'labels':<7} {'groups':<7} {'reward':<7} -> type")
    for task, labels, groups, rewards, expected in TASKS:
        answer = learning_type(labels, groups, rewards)
        assert answer == expected
        print(f"{task:<56} {str(labels):<7} {str(groups):<7} {str(rewards):<7} -> {answer}")
    print("\nShortcut: classification/prediction -> supervised;")
    print("clustering/grouping -> unsupervised; agent + reward -> reinforcement.")
