"""
PCEI Module 1 - Objective 1.1 (B)
Narrow AI vs General AI

One idea: NARROW AI is built for one specific task and cannot do anything
outside it. Every AI system in use today is narrow - even very capable ones.
GENERAL AI (AGI) would handle any intellectual task a human can. It does
not exist yet.

Run:  python 1_1b_narrow_vs_general_ai.py
Uses only the Python standard library.
"""


class SpamFilter:
    """A narrow AI: very good at one task, useless outside it."""

    SPAM_WORDS = {"winner", "free", "prize", "urgent", "click", "lottery"}

    def can_handle(self, task):
        return task == "classify_email"

    def run(self, task, text):
        if not self.can_handle(task):
            return f"[SpamFilter] Cannot do '{task}' - outside my narrow scope."
        words = set(text.lower().replace("!", "").split())
        hits = words & self.SPAM_WORDS
        label = "SPAM" if len(hits) >= 2 else "NOT SPAM"
        return f"[SpamFilter] {label} (matched: {sorted(hits)})"


if __name__ == "__main__":
    print("Narrow AI vs General AI")
    print("=" * 50)
    spam_filter = SpamFilter()

    # Inside its narrow task: works well
    print(spam_filter.run("classify_email", "URGENT! You are a WINNER - claim your FREE prize"))
    print(spam_filter.run("classify_email", "Meeting moved to 3pm, see agenda attached"))

    # Outside its narrow task: cannot help at all
    print(spam_filter.run("translate_text", "Bonjour tout le monde"))
    print(spam_filter.run("plan_route", "Dublin to Cork"))

    print("\nA General AI would handle all of these tasks (and learn new ones).")
    print("No such system exists today - all deployed AI is Narrow AI.")
