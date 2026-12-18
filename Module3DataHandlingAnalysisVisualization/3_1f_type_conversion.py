"""
PCEI Module 3 - Objective 3.1 (E)
Converting between data types

One idea: data arrives as text. int(), float() and str() convert it, but they
raise ValueError on anything unexpected - so a real cleaner converts inside a
try/except and decides what to do when the conversion fails.

Run:  python 3_1f_type_conversion.py
Uses only the Python standard library.
"""


def to_int(text, default=None):
    """Convert to int, or return the default if that cannot be done."""
    try:
        return int(str(text).strip())
    except (ValueError, TypeError):
        return default


def to_float(text, default=None):
    """Tolerant version: also copes with thousands commas and a % sign."""
    try:
        return float(str(text).strip().replace(",", "").replace("%", ""))
    except (ValueError, TypeError):
        return default


if __name__ == "__main__":
    print("Why conversion matters")
    print("=" * 60)
    print('"88" + "7" =', "88" + "7", "  <- two strings are JOINED")
    print(" 88  +  7  =", 88 + 7, "  <- two numbers are ADDED")
    print('"88" > "9" =', "88" > "9", " <- text sorts alphabetically: 8 before 9")
    print(" 88  >  9  =", 88 > 9, " <- numbers sort by size")

    print("\nThe basic conversions")
    print("-" * 60)
    print("int('42')         ->", int("42"), type(int("42")).__name__)
    print("float('3.5')      ->", float("3.5"), type(float("3.5")).__name__)
    print("str(42)           ->", repr(str(42)))
    print("int(3.9)          ->", int(3.9), "  <- truncates, it does not round")
    print("round(3.9)        ->", round(3.9), "  <- use round() to round")
    print("int('3.5')        -> ValueError: int() will not parse a decimal point")
    print("int(float('3.5')) ->", int(float("3.5")), "  <- go via float")

    print("\nConversions that fail, handled safely")
    print("-" * 60)
    samples = ["88", " 72 ", "", "eighty-three", "95.5", "910", None, "93%", "1,250"]
    print(f"{'input':<16}{'to_int':<12}to_float")
    for sample in samples:
        print(f"{repr(sample):<16}{str(to_int(sample)):<12}{to_float(sample)}")

    print("\nBooleans are the trap")
    print("-" * 60)
    print("bool('False') ->", bool("False"), " <- ANY non-empty string is True")
    print("bool('')      ->", bool(""))
    print("bool(0)       ->", bool(0), "      bool(0.0) ->", bool(0.0))
    print("Convert text to a bool yourself: text.strip().lower() == 'true'")

    print("\nRule of thumb: convert ONCE, as soon as the data is read in, and")
    print("store the converted values. Do not convert over and over in the")
    print("middle of your analysis.")
