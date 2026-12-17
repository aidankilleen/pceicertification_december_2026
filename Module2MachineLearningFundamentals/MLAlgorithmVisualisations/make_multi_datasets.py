"""Generate the multi-feature CSV files used by multiple_regression_viz.py.

Each file has two or more feature columns followed by the target column.
Run:  python make_multi_datasets.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "multi")
rng = np.random.default_rng(7)


def save(name, columns: dict):
    path = os.path.join(OUT, name)
    names = list(columns)
    rows = zip(*(columns[n] for n in names))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(names) + "\n")
        for row in rows:
            f.write(",".join(f"{v:.4f}" for v in row) + "\n")
    print(f"wrote {path}  ({len(columns[names[0]])} rows, {len(names) - 1} features)")


os.makedirs(OUT, exist_ok=True)

# 1. A clean plane. Both features matter, both weights are easy to recover.
n = 80
x1 = rng.uniform(0, 10, n)
x2 = rng.uniform(0, 10, n)
save("m01_clean_plane.csv", {
    "x1": x1, "x2": x2,
    "y": 2.0 * x1 + 5.0 * x2 + 10.0 + rng.normal(0, 1.5, n),
})

# 2. The same plane under heavy noise.
n = 120
x1 = rng.uniform(0, 10, n)
x2 = rng.uniform(0, 10, n)
save("m02_noisy_plane.csv", {
    "x1": x1, "x2": x2,
    "y": 2.0 * x1 + 5.0 * x2 + 10.0 + rng.normal(0, 12.0, n),
})

# 3. x2 is pure noise with no effect on y - its weight converges towards zero.
n = 90
x1 = rng.uniform(0, 10, n)
save("m03_irrelevant_feature.csv", {
    "useful_x1": x1,
    "random_x2": rng.uniform(0, 10, n),
    "y": 4.0 * x1 + 7.0 + rng.normal(0, 2.0, n),
})

# 4. The two features are nearly the same measurement (multicollinearity).
#    The cost surface becomes a long narrow valley: convergence crawls and the
#    two weights trade off against each other rather than settling separately.
n = 90
x1 = rng.uniform(0, 10, n)
save("m04_correlated_features.csv", {
    "x1": x1,
    "x2_copies_x1": x1 + rng.normal(0, 0.3, n),
    "y": 3.0 * x1 + 2.0 * x1 + 5.0 + rng.normal(0, 2.0, n),
})

# 5. Features measured on wildly different scales - the case for standardising.
n = 100
area = rng.uniform(50, 250, n)
beds = rng.integers(1, 6, n).astype(float)
save("m05_different_scales.csv", {
    "area_sqm": area, "bedrooms": beds,
    "price_eur": 2800.0 * area + 15000.0 * beds + 60000.0 + rng.normal(0, 25000, n),
})

# 6. Opposing signs: one feature pushes y up, the other pulls it down.
n = 85
x1 = rng.uniform(0, 10, n)
x2 = rng.uniform(0, 10, n)
save("m06_opposing_signs.csv", {
    "x1": x1, "x2": x2,
    "y": 3.0 * x1 - 4.0 * x2 + 20.0 + rng.normal(0, 2.0, n),
})

# 7. Three features - too many to draw as a plane, but the maths is unchanged.
n = 110
area = rng.uniform(50, 250, n)
beds = rng.integers(1, 6, n).astype(float)
age = rng.uniform(0, 80, n)
save("m07_three_features.csv", {
    "area_sqm": area, "bedrooms": beds, "age_years": age,
    "price_eur": (2800.0 * area + 15000.0 * beds - 900.0 * age
                  + 70000.0 + rng.normal(0, 22000, n)),
})
