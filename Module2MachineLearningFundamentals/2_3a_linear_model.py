"""
PCEI Module 2 - Objective 2.3 (A, B, C)
Linear models

One idea: a LINEAR MODEL predicts a number by drawing the best straight
line through the data:   prediction = slope * input + intercept
"Training" means finding the slope and intercept that make the smallest
errors on the training data (least squares).

Use for: predicting numbers (regression) - prices, sales, temperatures.
Example: predict house price (EUR 1000s) from floor area (m2).

Run:  python 2_3a_linear_model.py
Uses only the Python standard library.
"""

# (floor_area_m2, price_k_eur)
HOUSES = [(50, 180), (65, 215), (80, 260), (95, 290), (110, 335), (130, 390), (150, 440)]


def fit_line(points):
    """Least squares: the line that minimises the squared prediction errors."""
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in points)
             / sum((x - mean_x) ** 2 for x, _ in points))
    intercept = mean_y - slope * mean_x
    return slope, intercept


if __name__ == "__main__":
    print("Linear model: prediction = slope * input + intercept")
    print("=" * 56)
    slope, intercept = fit_line(HOUSES)
    print(f"Learned: price = {slope:.2f} * area + {intercept:.1f}")
    print(f"Meaning: each extra m2 adds about EUR {slope * 1000:,.0f}\n")

    print(f"{'area':>5} {'actual':>7} {'predicted':>10} {'error':>6}")
    for area, price in HOUSES:
        pred = slope * area + intercept
        print(f"{area:>5} {price:>7} {pred:>10.0f} {round(price - pred):>6}")

    print("\nPrediction for a NEW 100 m2 house:", f"{slope * 100 + intercept:.0f}k EUR")
    print("How it predicts: plug the input into a learned FORMULA.")
