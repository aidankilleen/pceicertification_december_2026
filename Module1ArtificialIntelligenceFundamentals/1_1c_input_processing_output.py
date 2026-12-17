"""
PCEI Module 1 - Objective 1.1 (C, D)
Input -> Processing -> Output in everyday AI

One idea: every AI system, however complex, follows the same flow -
it takes INPUT, PROCESSES it with an algorithm or model, and produces
OUTPUT. Recognising this flow helps you understand any AI application.

Run:  python 1_1c_input_processing_output.py
Uses only the Python standard library.
"""

# (application, input, processing, output)
EVERYDAY_AI = [
    ("Web search", "query text", "rank pages by relevance", "ordered list of results"),
    ("Recommendations", "your viewing history", "find similar users/items", "suggested films"),
    ("Voice assistant", "audio of your voice", "speech-to-text + intent detection", "spoken answer / action"),
    ("Navigation app", "GPS position + traffic data", "route search & travel-time prediction", "fastest route"),
    ("Photo app", "image pixels", "face / object recognition", "tags e.g. 'beach', 'dog'"),
    ("Email client", "message text", "spam classification", "inbox or spam folder"),
]


if __name__ == "__main__":
    print("Input -> Processing -> Output in everyday AI")
    print("=" * 50)
    for app, inp, proc, out in EVERYDAY_AI:
        print(f"{app:<16} {inp:<28} -> {proc:<38} -> {out}")
