"""Generate the CSV files used by kmeans_viz.py.

These files have feature columns only - no label column. That is the point of
clustering: nobody tells the algorithm what the right answer is.
Run:  python make_cluster_datasets.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "clusters")
rng = np.random.default_rng(23)


def save(name, columns: dict):
    path = os.path.join(OUT, name)
    names = list(columns)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(names) + "\n")
        for row in zip(*(columns[n] for n in names)):
            f.write(",".join(f"{v:.4f}" for v in row) + "\n")
    print(f"wrote {path}  ({len(columns[names[0]])} rows, {len(names)} columns)")


def blob(n, cx, cy, sd):
    return rng.normal(cx, sd, n), rng.normal(cy, sd, n)


os.makedirs(OUT, exist_ok=True)

# 1. Three well-separated round blobs. k-means does what it says on the tin.
parts = [blob(60, 2, 2, 0.6), blob(60, 8, 3, 0.6), blob(60, 5, 8, 0.6)]
save("k01_three_blobs.csv", {
    "x": np.concatenate([p[0] for p in parts]),
    "y": np.concatenate([p[1] for p in parts]),
})

# 2. Four blobs, close enough that the borders are genuinely debatable.
parts = [blob(55, 3, 3, 1.1), blob(55, 6.5, 3.5, 1.1),
         blob(55, 3.5, 6.5, 1.1), blob(55, 7, 7, 1.1)]
save("k02_four_overlapping.csv", {
    "x": np.concatenate([p[0] for p in parts]),
    "y": np.concatenate([p[1] for p in parts]),
})

# 3. One large sparse group and two small tight ones. k-means likes its
#    clusters equal-sized, so it tends to carve up the big one instead.
parts = [blob(180, 5, 5, 2.4), blob(30, 12, 11, 0.45), blob(30, 13, 9, 0.45)]
save("k03_unequal_sizes.csv", {
    "x": np.concatenate([p[0] for p in parts]),
    "y": np.concatenate([p[1] for p in parts]),
})

# 4. Long thin diagonal clusters. k-means assumes round blobs and cuts these
#    across the grain rather than along it.
def streak(n, cx, cy, angle, length, width):
    t = rng.normal(0, length, n)
    s = rng.normal(0, width, n)
    return (cx + t * np.cos(angle) - s * np.sin(angle),
            cy + t * np.sin(angle) + s * np.cos(angle))

parts = [streak(70, 3, 3, 0.9, 3.0, 0.35), streak(70, 7, 2, 0.9, 3.0, 0.35)]
save("k04_elongated.csv", {
    "x": np.concatenate([p[0] for p in parts]),
    "y": np.concatenate([p[1] for p in parts]),
})

# 5. Two crescents. No set of round regions can separate these.
n = 110
t1 = rng.uniform(0, np.pi, n)
t2 = rng.uniform(0, np.pi, n)
save("k05_two_moons.csv", {
    "x": np.concatenate([5 * np.cos(t1), 5 * np.cos(t2) + 5]),
    "y": np.concatenate([5 * np.sin(t1), -5 * np.sin(t2) + 2.5])
         + rng.normal(0, 0.45, 2 * n),
})

# 6. Features on very different scales. Three real groups of staff, recorded
#    in euros (tens of thousands) and in years (single digits). Both columns
#    carry the same grouping, but salary bands overlap heavily while years of
#    experience separate cleanly.
#
#    Unstandardised, salary is thousands of times larger than years, so it
#    decides every distance on its own and the clusters come out as overlapping
#    salary bands. Standardise, and the two columns get an equal say: the clean
#    experience separation then carries the answer.
n = 150
group = rng.integers(0, 3, n)
save("k06_different_scales.csv", {
    "salary_eur": np.array([35000.0, 60000.0, 85000.0])[group]
                  + rng.normal(0, 14000, n),
    "years_experience": np.array([2.0, 9.0, 16.0])[group] + rng.normal(0, 0.8, n),
})

# 7. Uniform noise with no clusters in it at all. k-means still returns k
#    tidy-looking groups, because that is all it can do.
n = 200
save("k07_no_structure.csv", {
    "x": rng.uniform(0, 10, n),
    "y": rng.uniform(0, 10, n),
})

# 8. Three features - clustered on all three, drawn on the first two.
parts = [(60, 2, 2, 9), (60, 8, 3, 2), (60, 5, 8, 5)]
xs, ys, zs = [], [], []
for n, cx, cy, cz in parts:
    xs.append(rng.normal(cx, 0.7, n))
    ys.append(rng.normal(cy, 0.7, n))
    zs.append(rng.normal(cz, 0.7, n))
save("k08_three_features.csv", {
    "x": np.concatenate(xs), "y": np.concatenate(ys), "z": np.concatenate(zs),
})
