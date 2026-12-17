"""Generate the sample CSV files used by linear_regression_viz.py.

Every file has two columns: x,y  (plus a header row).
Run:  python make_datasets.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
rng = np.random.default_rng(42)


def save(name, x, y, xlabel="x", ylabel="y"):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(f"{xlabel},{ylabel}\n")
        for xi, yi in zip(x, y):
            f.write(f"{xi:.4f},{yi:.4f}\n")
    print(f"wrote {path}  ({len(x)} rows)")


os.makedirs(OUT, exist_ok=True)

# 1. Textbook case: tight, obviously linear. Converges fast and cleanly.
x = np.linspace(0, 10, 40)
save("01_clean_linear.csv", x, 3.0 * x + 5.0 + rng.normal(0, 1.0, x.size))

# 2. Same line, far more noise. Good line, big irreducible error.
x = np.linspace(0, 10, 80)
save("02_noisy_linear.csv", x, 3.0 * x + 5.0 + rng.normal(0, 8.0, x.size))

# 3. Negative slope.
x = np.linspace(0, 20, 60)
save("03_negative_slope.csv", x, -1.8 * x + 40.0 + rng.normal(0, 3.0, x.size))

# 4. Almost no relationship - slope converges near zero.
x = rng.uniform(0, 10, 70)
save("04_no_relationship.csv", x, 25.0 + rng.normal(0, 6.0, x.size))

# 5. Clean line plus a handful of outliers - shows how MSE gets dragged.
x = np.linspace(0, 10, 50)
y = 2.5 * x + 10.0 + rng.normal(0, 1.5, x.size)
y[5] += 35
y[20] -= 30
y[44] += 42
save("05_outliers.csv", x, y)

# 6. Curved data - a straight line is the wrong model. Residuals show a pattern.
x = np.linspace(0, 10, 60)
save("06_curved.csv", x, 0.6 * x ** 2 + rng.normal(0, 2.0, x.size))

# 7. Steep slope with a large intercept - slow convergence without scaling.
x = np.linspace(0, 5, 45)
save("07_steep_slope.csv", x, 48.0 * x + 120.0 + rng.normal(0, 12.0, x.size))

# 8. Realistic units: floor area (sq m) vs price. Needs feature scaling.
area = rng.uniform(45, 260, 90)
price = 2850.0 * area + 55000.0 + rng.normal(0, 28000, area.size)
save("08_house_prices.csv", area, price, xlabel="area_sqm", ylabel="price_eur")

# 9. Two clusters with a gap - the line still fits, but extrapolation is shaky.
x = np.concatenate([rng.uniform(0, 3, 30), rng.uniform(12, 15, 30)])
save("09_two_clusters.csv", x, 4.0 * x + 2.0 + rng.normal(0, 2.5, x.size))

# 10. Tiny dataset - every point visibly moves the line.
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
save("10_small_sample.csv", x, np.array([3.1, 4.8, 7.4, 8.1, 11.2, 12.0, 14.6]))
