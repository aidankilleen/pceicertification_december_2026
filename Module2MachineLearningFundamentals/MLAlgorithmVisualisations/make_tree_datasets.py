"""Generate the CSV files used by decision_tree_viz.py.

Each file has numeric feature columns followed by a class label column.
Run:  python make_tree_datasets.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "trees")
rng = np.random.default_rng(31)


def save(name, columns: dict):
    path = os.path.join(OUT, name)
    names = list(columns)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(names) + "\n")
        for row in zip(*(columns[n] for n in names)):
            f.write(",".join(f"{v:.4f}" for v in row) + "\n")
    labels = np.asarray(columns[names[-1]])
    counts = ", ".join(f"{int(v)}:{int(np.sum(labels == v))}"
                       for v in np.unique(labels))
    print(f"wrote {path}  ({len(labels)} rows, {len(names) - 1} features, {counts})")


os.makedirs(OUT, exist_ok=True)

# 1. Two clean blobs. One split does almost all the work.
n = 90
save("t01_two_blobs.csv", {
    "x1": np.concatenate([rng.normal(3.2, 1.5, n), rng.normal(7.0, 1.5, n)]),
    "x2": np.concatenate([rng.normal(5, 1.6, n), rng.normal(5, 1.6, n)]),
    "label": np.concatenate([np.zeros(n), np.ones(n)]),
})

# 2. Axis-aligned boxes - exactly the shape a tree is built to find.
#    Three rectangles, each a different class.
n = 70
x1 = np.concatenate([rng.uniform(0, 4, n), rng.uniform(4, 10, n), rng.uniform(0, 10, n)])
x2 = np.concatenate([rng.uniform(0, 6, n), rng.uniform(0, 6, n), rng.uniform(6, 10, n)])
save("t02_axis_boxes.csv", {
    "x1": x1, "x2": x2,
    "label": np.concatenate([np.zeros(n), np.ones(n), np.full(n, 2.0)]),
})

# 3. A diagonal boundary - the one shape a tree is worst at. It can only cut
#    along the axes, so it approximates the diagonal with a staircase.
n = 220
x1 = rng.uniform(0, 10, n)
x2 = rng.uniform(0, 10, n)
save("t03_diagonal.csv", {
    "x1": x1, "x2": x2,
    "label": ((x2 > x1 + rng.normal(0, 0.35, n))).astype(float),
})

# 4. The XOR problem: class depends on BOTH features together and on neither
#    of them alone. No single split improves purity at all, which is a problem
#    for an algorithm that only ever takes the best split available now.
n = 60
parts = [(2, 2, 0), (7, 7, 0), (2, 7, 1), (7, 2, 1)]
save("t04_xor.csv", {
    "x1": np.concatenate([rng.normal(cx, 0.9, n) for cx, _, _ in parts]),
    "x2": np.concatenate([rng.normal(cy, 0.9, n) for _, cy, _ in parts]),
    "label": np.concatenate([np.full(n, float(c)) for _, _, c in parts]),
})

# 5. Two crescents - the shape logistic regression could not handle at all.
#    A tree builds a staircase around them and does rather well.
n = 130
t1, t2 = rng.uniform(0, np.pi, n), rng.uniform(0, np.pi, n)
save("t05_two_moons.csv", {
    "x1": np.concatenate([5 * np.cos(t1), 5 * np.cos(t2) + 5]),
    "x2": np.concatenate([5 * np.sin(t1), -5 * np.sin(t2) + 2.5])
          + rng.normal(0, 0.55, 2 * n),
    "label": np.concatenate([np.zeros(n), np.ones(n)]),
})

# 6. Heavily overlapping classes with a lot of noise. There is a sensible
#    shallow tree here and nothing more; grow it deep and it starts
#    memorising individual points. The overfitting demonstration.
n = 160
x1 = rng.uniform(0, 10, 2 * n)
x2 = rng.uniform(0, 10, 2 * n)
true_p = 1 / (1 + np.exp(-(0.9 * (x1 - 5) + 0.6 * (x2 - 5))))
save("t06_noisy_overlap.csv", {
    "x1": x1, "x2": x2,
    "label": (rng.random(2 * n) < true_p).astype(float),
})

# 7. Imbalanced: one rare class in a corner.
n = 300
n_rare = 25
x1 = np.concatenate([rng.uniform(0, 10, n - n_rare), rng.uniform(7.5, 10, n_rare)])
x2 = np.concatenate([rng.uniform(0, 10, n - n_rare), rng.uniform(7.5, 10, n_rare)])
save("t07_imbalanced.csv", {
    "x1": x1, "x2": x2,
    "label": np.concatenate([np.zeros(n - n_rare), np.ones(n_rare)]),
})

# 8. Four features, only two of which matter. Watch the importances.
n = 240
x1 = rng.uniform(0, 10, n)
x2 = rng.uniform(0, 10, n)
save("t08_four_features.csv", {
    "useful_1": x1,
    "noise_1": rng.uniform(0, 10, n),
    "useful_2": x2,
    "noise_2": rng.uniform(0, 100, n),
    "label": ((x1 > 5) ^ (x2 > 6)).astype(float),
})
