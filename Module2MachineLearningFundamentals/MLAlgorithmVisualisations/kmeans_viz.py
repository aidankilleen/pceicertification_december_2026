"""
Animated visualisation of k-means clustering.

The fourth in the set, and the first one that is *unsupervised*: there is no
label column and nothing tells the algorithm what the right answer is. It only
knows how many groups to look for, because you told it.

k-means alternates two steps until nothing changes:

    ASSIGN   every point joins its nearest centre
    UPDATE   every centre moves to the average of the points that joined it

The animation shows those two steps separately, because seeing them alternate
is the whole idea.

Usage
-----
    python kmeans_viz.py data/clusters/k01_three_blobs.csv --k 3
    python kmeans_viz.py data/clusters/k03_unequal_sizes.csv --k 3
    python kmeans_viz.py data/clusters/k01_three_blobs.csv --k 3 --init random --seed 5

Keyboard (while the window is open)
-----------------------------------
    space   pause / resume
    r       restart the animation from the beginning

CSV format: a header row and numeric feature columns. No label column - and if
one is present, drop it with --xcols.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

# --------------------------------------------------------------------------
# Loading data
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    X: np.ndarray
    feature_names: list[str]
    name: str

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def load_csv(path: str, xcols: list[str] | None) -> Dataset:
    frame = pd.read_csv(path)
    numeric = frame.select_dtypes(include="number")

    features = list(xcols) if xcols else list(numeric.columns)
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"Column(s) {missing} not found in {path}. "
            f"Available: {list(frame.columns)}"
        )
    if len(features) < 2:
        raise SystemExit(f"{path} needs at least two numeric columns to cluster.")

    block = frame[features].apply(pd.to_numeric, errors="coerce").dropna()
    if block.empty:
        raise SystemExit(f"{path} has no usable rows.")

    return Dataset(
        X=block.to_numpy(dtype=float),
        feature_names=features,
        name=os.path.basename(path),
    )


# --------------------------------------------------------------------------
# The algorithm
# --------------------------------------------------------------------------


@dataclass
class Step:
    """One half-step of the algorithm, kept so it can be replayed slowly."""

    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    phase: str           # "start", "assign" or "update"
    moved: int           # points that changed cluster on this assign step


def nearest(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Index of the closest centre for every row of X."""
    d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def inertia_of(X: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> float:
    """Total squared distance from each point to its own centre.

    This is the quantity k-means reduces. Both half-steps lower it, which is
    why the algorithm always terminates.
    """
    return float(((X - centroids[labels]) ** 2).sum())


def init_centroids(X: np.ndarray, k: int, how: str, rng: np.random.Generator):
    """Choose starting centres, either at random or by the k-means++ rule."""
    if how == "random":
        return X[rng.choice(len(X), size=k, replace=False)].copy()

    # k-means++: first centre at random, then each next centre chosen with
    # probability proportional to its squared distance from the nearest centre
    # already picked. Spreading them out this way avoids most bad starts.
    centroids = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = ((X[:, None, :] - np.array(centroids)[None, :, :]) ** 2).sum(axis=2)
        closest = d.min(axis=1)
        total = closest.sum()
        if total <= 0:
            centroids.append(X[rng.integers(len(X))])
            continue
        centroids.append(X[rng.choice(len(X), p=closest / total)])
    return np.array(centroids)


def kmeans(X: np.ndarray, k: int, how: str, seed: int, max_iter: int = 60):
    """Run Lloyd's algorithm, recording every half-step for the animation."""
    rng = np.random.default_rng(seed)
    centroids = init_centroids(X, k, how, rng)
    labels = np.full(len(X), -1)
    history = [Step(centroids.copy(), np.zeros(len(X), dtype=int),
                    float("nan"), "start", 0)]
    reason = "stopped at the iteration limit"

    for _ in range(max_iter):
        new_labels = nearest(X, centroids)
        moved = int(np.sum(new_labels != labels))
        history.append(Step(centroids.copy(), new_labels.copy(),
                            inertia_of(X, centroids, new_labels), "assign", moved))
        if moved == 0:
            reason = "converged - no point changed cluster"
            break
        labels = new_labels

        new_centroids = centroids.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members):
                new_centroids[j] = members.mean(axis=0)
            else:
                # An empty cluster has no average to move to. Standard repair:
                # drop it on the point currently worst served by its centre.
                far = int(((X - centroids[labels]) ** 2).sum(axis=1).argmax())
                new_centroids[j] = X[far]
        centroids = new_centroids
        history.append(Step(centroids.copy(), labels.copy(),
                            inertia_of(X, centroids, labels), "update", 0))

    return history, reason


def best_inertia(X: np.ndarray, k: int, restarts: int = 5) -> float:
    """Lowest inertia over a few k-means++ restarts - used for the elbow plot."""
    best = float("inf")
    for s in range(restarts):
        hist, _ = kmeans(X, k, "kmeans++", seed=1000 + s)
        best = min(best, hist[-1].inertia)
    return best


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


@dataclass
class Scaler:
    """Standardises each column.

    This matters more for k-means than for anything else in the set: the
    algorithm works on straight-line distance, so a column measured in tens of
    thousands drowns out one measured in single digits entirely.
    """

    mean: np.ndarray
    sd: np.ndarray
    active: bool = False

    @classmethod
    def fit(cls, X: np.ndarray, active: bool) -> "Scaler":
        if not active:
            return cls(np.zeros(X.shape[1]), np.ones(X.shape[1]), False)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        return cls(X.mean(axis=0), sd, True)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.sd

    def back(self, X: np.ndarray) -> np.ndarray:
        return X * self.sd + self.mean


# --------------------------------------------------------------------------
# The animation
# --------------------------------------------------------------------------

PALETTE = ["#d1495b", "#3d6cb9", "#1b998b", "#d98324", "#8f4fbf",
           "#2b3a67", "#e8a33d", "#45b7c4", "#b5179e", "#5c8a2e"]
UNASSIGNED = "#9aa3b0"


def build_figure(data: Dataset, history: list[Step], scaler: Scaler,
                 k: int, elbow_ks: list[int], elbow_vals: list[float],
                 xi: int, yi: int):
    fig = plt.figure(figsize=(15, 8.5))
    fig.canvas.manager.set_window_title(f"k-means - {data.name}")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.3, 1], hspace=0.55, wspace=0.24)

    ax_main = fig.add_subplot(grid[:, 0])
    ax_inertia = fig.add_subplot(grid[0, 1])
    ax_sizes = fig.add_subplot(grid[1, 1])
    ax_elbow = fig.add_subplot(grid[2, 1])

    art: dict = {"ax_main": ax_main}
    Xr = data.X                      # always drawn in the data's own units
    x, y = Xr[:, xi], Xr[:, yi]

    # ---- Panel 1: the points, their colours and the moving centres -----
    art["points"] = ax_main.scatter(
        x, y, s=36, c=[UNASSIGNED] * len(x), alpha=0.85,
        edgecolor="white", linewidth=0.4, zorder=3,
    )
    # One trail per centre, showing where it has travelled from.
    art["trails"] = [
        ax_main.plot([], [], "-", color=PALETTE[j % len(PALETTE)], lw=1.3,
                     alpha=0.55, zorder=4)[0]
        for j in range(k)
    ]
    art["centres"] = [
        ax_main.plot([], [], "X", color=PALETTE[j % len(PALETTE)], ms=17,
                     markeredgecolor="white", markeredgewidth=1.6, zorder=6)[0]
        for j in range(k)
    ]
    # Spokes from each point to its centre, drawn only on assignment steps.
    art["spokes"] = ax_main.plot([], [], "-", color="#8a8f98", lw=0.6,
                                 alpha=0.45, zorder=2)[0]

    px = 0.07 * (x.max() - x.min() or 1.0)
    py = 0.07 * (y.max() - y.min() or 1.0)
    ax_main.set_xlim(x.min() - px, x.max() + px)
    ax_main.set_ylim(y.min() - py, y.max() + py)
    ax_main.set_xlabel(data.feature_names[xi])
    ax_main.set_ylabel(data.feature_names[yi])
    ax_main.grid(alpha=0.22)

    art["phase_title"] = ax_main.set_title("", fontsize=12, pad=12)
    art["readout"] = ax_main.text(
        0.015, 0.985, "", transform=ax_main.transAxes, va="top", ha="left",
        fontsize=9.5, family="monospace", zorder=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.93),
    )

    extra = ""
    if data.n_features > 2:
        extra = (f"  |  clustered on all {data.n_features} columns, "
                 f"drawn on {data.feature_names[xi]} and {data.feature_names[yi]}")
    title = (f"{data.name}  -  {len(Xr)} points, k = {k}"
             f"{'  |  standardised' if scaler.active else ''}{extra}")
    art["suptitle"] = fig.suptitle(title, fontsize=12)
    art["title"] = title

    # ---- Panel 2: inertia, falling on every half-step ------------------
    vals = np.array([s.inertia for s in history])
    steps = np.arange(len(history))
    ax_inertia.plot(steps, vals, color="#cccccc", lw=1.2)
    (art["in_line"],) = ax_inertia.plot([], [], color="#6a359c", lw=2.0)
    (art["in_dot"],) = ax_inertia.plot([], [], "o", color="#6a359c", ms=7)
    ax_inertia.set_xlim(0, max(len(history) - 1, 1))
    finite = vals[np.isfinite(vals)]
    if finite.size:
        span = finite.max() - finite.min() or 1.0
        ax_inertia.set_ylim(finite.min() - 0.1 * span, finite.max() + 0.1 * span)
    ax_inertia.set_xlabel("half-step (assign, update, assign, ...)")
    ax_inertia.set_ylabel("inertia")
    ax_inertia.set_title("Inertia: total squared distance to the centres",
                         fontsize=10)
    ax_inertia.grid(alpha=0.25)

    # ---- Panel 3: how many points are in each cluster ------------------
    counts = np.array([
        [int(np.sum(s.labels == j)) if s.phase != "start" else 0 for j in range(k)]
        for s in history
    ])
    art["counts"] = counts
    art["size_bars"] = ax_sizes.bar(
        range(k), [0] * k,
        color=[PALETTE[j % len(PALETTE)] for j in range(k)],
        edgecolor="white", linewidth=0.8,
    )
    ax_sizes.set_ylim(0, counts.max() * 1.25 or 1)
    ax_sizes.set_xticks(range(k), [f"cluster {j + 1}" for j in range(k)],
                        fontsize=8)
    ax_sizes.set_ylabel("points")
    ax_sizes.set_title("Cluster sizes, step by step", fontsize=10)
    ax_sizes.grid(alpha=0.25, axis="y")

    # ---- Panel 4: the elbow, for choosing k at all ---------------------
    ax_elbow.plot(elbow_ks, elbow_vals, "-o", color="#2b3a67", ms=5, lw=1.8)
    ax_elbow.axvline(k, color="#d1495b", ls="--", lw=1.6,
                     label=f"the k you asked for ({k})")
    ax_elbow.set_xticks(elbow_ks)
    ax_elbow.set_xlabel("k")
    ax_elbow.set_ylabel("best inertia")
    ax_elbow.set_title("The elbow: inertia always falls as k rises", fontsize=10)
    ax_elbow.grid(alpha=0.25)
    ax_elbow.legend(fontsize=8, loc="upper right", framealpha=0.9)

    return fig, art


def run(args: argparse.Namespace) -> None:
    data = load_csv(args.file, args.xcols)
    if args.k < 1:
        raise SystemExit("--k must be at least 1.")
    if args.k > len(data.X):
        raise SystemExit(f"--k ({args.k}) is larger than the number of rows "
                         f"({len(data.X)}).")

    scaler = Scaler.fit(data.X, args.scale == "on")
    Xs = scaler.forward(data.X)

    history, reason = kmeans(Xs, args.k, args.init, args.seed)

    # The elbow curve, computed once up front.
    max_k = int(min(10, len(data.X) - 1))
    elbow_ks = list(range(1, max_k + 1))
    elbow_vals = [best_inertia(Xs, kk) for kk in elbow_ks]

    # Centres are found in working space; show them in the data's own units.
    for step in history:
        step.centroids = scaler.back(step.centroids)

    final = history[-1]
    sizes = [int(np.sum(final.labels == j)) for j in range(args.k)]
    print(f"dataset .......... {data.name}  ({len(data.X)} rows)")
    print(f"columns .......... {', '.join(data.feature_names)}")
    print(f"k ................ {args.k}")
    print(f"initialisation ... {args.init}  (seed {args.seed})")
    print(f"feature scaling .. {'on' if scaler.active else 'off'}")
    print(f"half-steps ....... {len(history) - 1}  ({reason})")
    print(f"final inertia .... {final.inertia:.4f}")
    print(f"cluster sizes .... {', '.join(str(s) for s in sizes)}")
    print("centres:")
    for j, c in enumerate(final.centroids):
        coords = ", ".join(f"{name}={v:.3f}"
                           for name, v in zip(data.feature_names, c))
        print(f"  cluster {j + 1}: {coords}")

    xi, yi = 0, 1
    fig, art = build_figure(data, history, scaler, args.k,
                            elbow_ks, elbow_vals, xi, yi)

    frames = list(range(len(history))) + [len(history) - 1] * int(args.hold)
    state = {"paused": False}
    Xr = data.X

    def draw(idx: int):
        i = frames[idx]
        step = history[i]
        colours = ([UNASSIGNED] * len(Xr) if step.phase == "start"
                   else [PALETTE[j % len(PALETTE)] for j in step.labels])
        art["points"].set_color(colours)

        for j, (centre_line, trail) in enumerate(zip(art["centres"],
                                                     art["trails"])):
            centre_line.set_data([step.centroids[j, xi]], [step.centroids[j, yi]])
            path = np.array([h.centroids[j] for h in history[: i + 1]])
            trail.set_data(path[:, xi], path[:, yi])

        # Spokes make the ASSIGN step readable: every point reaching to its
        # chosen centre. They would only clutter the UPDATE step.
        if step.phase == "assign" and args.spokes:
            segs_x, segs_y = [], []
            for point, label in zip(Xr, step.labels):
                segs_x += [point[xi], step.centroids[label, xi], np.nan]
                segs_y += [point[yi], step.centroids[label, yi], np.nan]
            art["spokes"].set_data(segs_x, segs_y)
        else:
            art["spokes"].set_data([], [])

        n_step = (i + 1) // 2
        if step.phase == "start":
            art["phase_title"].set_text(
                f"Starting centres placed ({args.init})"
            )
        elif step.phase == "assign":
            art["phase_title"].set_text(
                f"Round {n_step} - ASSIGN: every point takes its nearest centre"
            )
        else:
            art["phase_title"].set_text(
                f"Round {n_step} - UPDATE: every centre moves to its own average"
            )

        sizes_now = art["counts"][i]
        for bar, height, j in zip(art["size_bars"], sizes_now, range(args.k)):
            bar.set_height(height)

        inertia_text = ("-" if not np.isfinite(step.inertia)
                        else f"{step.inertia:.2f}")
        moved_text = (f"{step.moved}" if step.phase == "assign" else "-")
        art["readout"].set_text(
            f"half-step   {i:>3d} / {len(history) - 1}\n"
            f"phase       {step.phase:>10}\n"
            f"inertia     {inertia_text:>10}\n"
            f"changed     {moved_text:>10}\n"
            f"sizes       {', '.join(str(s) for s in sizes_now)}"
        )

        finite_idx = [j for j in range(i + 1) if np.isfinite(history[j].inertia)]
        art["in_line"].set_data(finite_idx,
                                [history[j].inertia for j in finite_idx])
        if finite_idx:
            art["in_dot"].set_data([finite_idx[-1]],
                                   [history[finite_idx[-1]].inertia])

        if i == len(history) - 1:
            art["suptitle"].set_text(f"{art['title']}   |   {reason}")
        return ()

    anim = FuncAnimation(fig, draw, frames=len(frames),
                         interval=args.interval, repeat=args.loop, blit=False)

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
            (anim.pause if state["paused"] else anim.resume)()
        elif event.key == "r":
            anim.frame_seq = anim.new_frame_seq()
            anim.resume()
            state["paused"] = False

    fig.canvas.mpl_connect("key_press_event", on_key)

    if args.save:
        writer = "pillow" if args.save.lower().endswith(".gif") else "ffmpeg"
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=writer, fps=max(1, int(1000 / args.interval)))
        print("done")
    else:
        plt.show()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Animate k-means clustering, one half-step at a time.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV with numeric feature columns and no labels")
    p.add_argument("--xcols", nargs="+",
                   help="columns to cluster on (default: every numeric column)")
    p.add_argument("--k", type=int, default=3, help="how many clusters to look for")
    p.add_argument("--init", choices=["kmeans++", "random"], default="kmeans++",
                   help="how the starting centres are chosen")
    p.add_argument("--seed", type=int, default=1,
                   help="changes the starting centres; try a few")
    p.add_argument("--scale", choices=["on", "off"], default="on",
                   help="standardise the columns before measuring distance")
    p.add_argument("--interval", type=int, default=900,
                   help="milliseconds per half-step")
    p.add_argument("--hold", type=int, default=4,
                   help="extra frames held on the final result")
    p.add_argument("--no-spokes", dest="spokes", action="store_false",
                   help="hide the lines from each point to its centre")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to run.gif or run.mp4 instead of showing")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
