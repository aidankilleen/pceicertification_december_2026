"""
PCEI Module 1 - Objective 1.2 (B)
Matching problems to the appropriate AI subfield

One idea: to decide which subfield a problem belongs to, look at the
INPUT type (text, images, sensors, tables) and the desired OUTPUT
(a label, a prediction, a movement, new content).

This is a tiny keyword-based "classifier". Real systems are smarter,
but it shows the reasoning - and how easily simple rules are fooled.

Run:  python 1_2b_match_problem_to_subfield.py
Uses only the Python standard library.
"""

CLUES = {
    "Generative AI": ["generate", "create", "write a", "compose", "draft", "produce new"],
    "NLP": ["text", "sentence", "translate", "summar", "sentiment", "speech", "language", "chat"],
    "Computer Vision": ["image", "photo", "video", "camera", "x-ray", "face", "scan"],
    "Robotics": ["robot", "arm", "warehouse", "drone", "vacuum", "physical", "pick up"],
    "Machine Learning": ["predict", "forecast", "group customers", "classify", "recommend", "fraud"],
}

# Order matters: check the most specific subfields first
PRIORITY = ["Generative AI", "Robotics", "Computer Vision", "NLP", "Machine Learning"]


def match_subfield(problem):
    """Return (subfield, matched clues) for a problem description."""
    text = problem.lower()
    for subfield in PRIORITY:
        hits = [clue for clue in CLUES[subfield] if clue in text]
        if hits:
            return subfield, hits
    return "Unclear - needs more detail", []


# (problem, expected answer) - typical exam-style pairs
PROBLEMS = [
    ("Summarize long customer complaint emails", "NLP"),
    ("Detect tumours in chest x-ray images", "Computer Vision"),
    ("Predict next month's sales from past figures", "Machine Learning"),
    ("Group customers by purchasing behaviour", "Machine Learning"),
    ("A robot arm that sorts parcels in a warehouse", "Robotics"),
    ("Generate a product description from a few bullet points", "Generative AI"),
    ("Translate a menu from Italian to English", "NLP"),
    ("Recognise number plates from a car-park camera", "Computer Vision"),
]


if __name__ == "__main__":
    print("Matching problems to subfields")
    print("=" * 66)
    correct = 0
    for problem, expected in PROBLEMS:
        guess, hits = match_subfield(problem)
        ok = guess == expected
        correct += ok
        mark = "OK " if ok else "XX "
        print(f"{mark}{problem:<58} -> {guess:<16} clues={hits}")
    print(f"\nScore: {correct}/{len(PROBLEMS)}")
    print("Note: many real problems span subfields - e.g. a self-driving car")
    print("uses Computer Vision + Machine Learning + Robotics together.")

    # Try your own:
    # print(match_subfield("Write a poem about Dublin"))
