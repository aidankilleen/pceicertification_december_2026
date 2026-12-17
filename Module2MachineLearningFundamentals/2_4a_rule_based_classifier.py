"""
PCEI Module 2 - Objective 2.4 (A)
A rule-based classifier using conditions

One idea: the simplest "AI" is a set of IF / ELIF / ELSE rules written by
a human expert. It classifies inputs without any training data.

Example: a help-desk system that assigns a PRIORITY to support tickets.

Run:  python 2_4a_rule_based_classifier.py
Uses only the Python standard library.
"""


def classify_ticket(ticket):
    """Return (priority, reason) for a support ticket."""
    text = ticket["text"].lower()
    if "outage" in text or "down" in text or "security" in text:
        return "CRITICAL", "service outage or security keyword"
    if ticket["customer_tier"] == "premium" and ticket["users_affected"] >= 10:
        return "HIGH", "premium customer with many users affected"
    if ticket["users_affected"] >= 50:
        return "HIGH", "50+ users affected"
    if "password" in text or "how do i" in text:
        return "LOW", "routine how-to / password request"
    return "MEDIUM", "default - no rule matched"


TICKETS = [
    {"text": "Website is down for all users", "customer_tier": "standard", "users_affected": 200},
    {"text": "Reports run slowly", "customer_tier": "premium", "users_affected": 15},
    {"text": "How do I export to Excel?", "customer_tier": "standard", "users_affected": 1},
    {"text": "Invoice total looks wrong", "customer_tier": "standard", "users_affected": 1},
    {"text": "Cannot log in - forgot password", "customer_tier": "premium", "users_affected": 1},
]

if __name__ == "__main__":
    print("Rule-based classifier: hand-written IF rules")
    print("=" * 66)
    for t in TICKETS:
        priority, reason = classify_ticket(t)
        print(f"{priority:<9} {t['text']:<34} ({reason})")
    print("\n+ Transparent, no data needed, easy to explain.")
    print("- Rules must be written and maintained by hand; they break on")
    print("  wording nobody anticipated (try 'site not loading').")
    print("Rule ORDER matters: the first rule that matches wins.")
