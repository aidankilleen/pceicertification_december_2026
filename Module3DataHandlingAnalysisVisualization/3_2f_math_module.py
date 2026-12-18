"""
PCEI Module 3 - Objective 3.2 (E)
Using the math module for simple numeric work

One idea: the math module supplies the handful of functions AI code keeps
reaching for - sqrt for distances, exp and log for probabilities and
activation functions, floor and ceil for binning, isclose for safe comparison.

Run:  python 3_2f_math_module.py
Uses only the Python standard library (math).
"""

import math

if __name__ == "__main__":
    print("Roots and powers - used by every distance formula")
    print("=" * 62)
    print("math.sqrt(25)      ->", math.sqrt(25))
    print("math.pow(2, 10)    ->", math.pow(2, 10), "(a float)")
    print("2 ** 10            ->", 2 ** 10, "(an int - usually what you want)")
    print("math.dist((1,2), (4,6)) ->", math.dist((1, 2), (4, 6)), "<- Euclidean, in one call")
    print("math.hypot(3, 4)   ->", math.hypot(3, 4))

    print("\nRounding - three different jobs")
    print("-" * 62)
    print(f"{'value':<10}{'floor':<10}{'ceil':<10}{'round':<10}int()")
    for v in (3.2, 3.7, -3.2, -3.7):
        print(f"{v:<10}{math.floor(v):<10}{math.ceil(v):<10}{round(v):<10}{int(v)}")
    print("floor = down, ceil = up, round = nearest, int() = toward zero")
    print("round(2.5) ->", round(2.5), " round(3.5) ->", round(3.5),
          " <- Python rounds halves to EVEN")

    print("\nExponentials and logs - the maths behind activation functions")
    print("-" * 62)
    print("math.e             ->", f"{math.e:.4f}")
    print("math.exp(1)        ->", f"{math.exp(1):.4f}")
    print("math.log(math.e)   ->", math.log(math.e), "(natural log, base e)")
    print("math.log(8, 2)     ->", math.log(8, 2), "(log base 2)")
    print("math.log10(1000)   ->", math.log10(1000))

    print("\nThe sigmoid function - you will meet it again in Module 4")
    print("-" * 62)

    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    for x in (-4, -1, 0, 1, 4):
        print(f"  sigmoid({x:>2}) = {sigmoid(x):.4f}")
    print("  it squashes any number into the range 0 to 1 - handy for probabilities")

    print("\nComparing floats safely")
    print("-" * 62)
    print("0.1 + 0.2          ->", 0.1 + 0.2)
    print("0.1 + 0.2 == 0.3   ->", 0.1 + 0.2 == 0.3, " <- binary floats are not exact")
    print("math.isclose(0.1 + 0.2, 0.3) ->", math.isclose(0.1 + 0.2, 0.3), " <- use this")

    print("\nInfinity and 'not a number'")
    print("-" * 62)
    best = math.inf                      # a starting value that anything beats
    for value in (12, 7, 25):
        best = min(best, value)
    print("smallest found with math.inf as the start:", best)
    print("math.isnan(float('nan')) ->", math.isnan(float("nan")))
    print("NaN is never equal to anything, not even itself:",
          float("nan") == float("nan"))

    print("\nWhere these turn up in this course")
    print("  sqrt / dist  -> Euclidean distance (3_3b), k-NN (Module 2)")
    print("  exp / log    -> sigmoid and softmax (Module 4)")
    print("  floor / ceil -> putting values into bins for a histogram (3_5c)")
