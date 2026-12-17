"""Generate the classification CSV files used by logistic_regression_viz.py.

Each file has one or more feature columns followed by a 0/1 label column.
Run:  python make_logistic_datasets.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "logistic")
rng = np.random.default_rng(11)


def save(name, columns: dict):
    path = os.path.join(OUT, name)
    names = list(columns)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(names) + "\n")
        for row in zip(*(columns[n] for n in names)):
            f.write(",".join(f"{v:.4f}" for v in row) + "\n")
    labels = np.asarray(columns[names[-1]])
    print(f"wrote {path}  ({len(labels)} rows, {len(names) - 1} features, "
          f"{int(labels.sum())} positive / {int((1 - labels).sum())} negative)")


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


os.makedirs(OUT, exist_ok=True)

# 1. The classic one-feature example: revision hours against passing.
#    Draws the S-curve everybody has seen in a textbook.
n = 120
hours = rng.uniform(0, 12, n)
passed = (rng.random(n) < sigmoid(0.95 * (hours - 6.0))).astype(float)
save("c01_study_hours.csv", {"hours_studied": hours, "passed": passed})

# 2. Two features, classes that overlap - the honest, ordinary case.
n = 160
half = n // 2
x1 = np.concatenate([rng.normal(3.0, 1.3, half), rng.normal(6.5, 1.3, half)])
x2 = np.concatenate([rng.normal(3.5, 1.4, half), rng.normal(6.0, 1.4, half)])
save("c02_two_features.csv", {
    "x1": x1, "x2": x2,
    "label": np.concatenate([np.zeros(half), np.ones(half)]),
})

# 3. Perfectly separable with a clear gap. The loss keeps falling towards zero
#    and the weights grow without limit - there is no "best" line, only
#    steeper and steeper confidence. Worth showing deliberately.
n = 120
half = n // 2
x1 = np.concatenate([rng.uniform(0, 4, half), rng.uniform(6, 10, half)])
x2 = np.concatenate([rng.uniform(0, 10, half), rng.uniform(0, 10, half)])
save("c03_perfectly_separable.csv", {
    "x1": x1, "x2": x2,
    "label": np.concatenate([np.zeros(half), np.ones(half)]),
})

# 4. Heavily imbalanced: 95% of rows are negative. Predicting "no" every time
#    already scores 95% accuracy, so accuracy on its own means nothing here.
n = 300
n_pos = 15
x1 = np.concatenate([rng.normal(4.0, 1.5, n - n_pos), rng.normal(7.0, 1.2, n_pos)])
x2 = np.concatenate([rng.normal(4.0, 1.5, n - n_pos), rng.normal(7.0, 1.2, n_pos)])
save("c04_imbalanced.csv", {
    "x1": x1, "x2": x2,
    "fraud": np.concatenate([np.zeros(n - n_pos), np.ones(n_pos)]),
})

# 5. One class forms a ring around the other. No straight boundary can split
#    these, and the fit stalls near chance - the limit of a linear model.
n = 200
half = n // 2
r_in = rng.uniform(0, 2.2, half)
r_out = rng.uniform(3.4, 5.5, half)
t_in, t_out = rng.uniform(0, 2 * np.pi, half), rng.uniform(0, 2 * np.pi, half)
save("c05_not_separable.csv", {
    "x1": np.concatenate([r_in * np.cos(t_in), r_out * np.cos(t_out)]),
    "x2": np.concatenate([r_in * np.sin(t_in), r_out * np.sin(t_out)]),
    "inner_ring": np.concatenate([np.ones(half), np.zeros(half)]),
})

# 6. Features on very different scales - income in tens of thousands,
#    age in years. The case for standardising, again.
n = 180
half = n // 2
income = np.concatenate([rng.normal(28000, 9000, half), rng.normal(62000, 12000, half)])
age = np.concatenate([rng.normal(29, 7, half), rng.normal(45, 9, half)])
save("c06_different_scales.csv", {
    "income_eur": np.clip(income, 8000, None),
    "age_years": np.clip(age, 18, None),
    "approved": np.concatenate([np.zeros(half), np.ones(half)]),
})

# 7. Three features - no picture of the boundary, so the fit is judged on the
#    predicted probabilities instead.
n = 220
half = n // 2
save("c07_three_features.csv", {
    "x1": np.concatenate([rng.normal(3.0, 1.4, half), rng.normal(6.0, 1.4, half)]),
    "x2": np.concatenate([rng.normal(5.0, 1.6, half), rng.normal(5.2, 1.6, half)]),
    "x3": np.concatenate([rng.normal(7.0, 1.3, half), rng.normal(4.0, 1.3, half)]),
    "label": np.concatenate([np.zeros(half), np.ones(half)]),
})
