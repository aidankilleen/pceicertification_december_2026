"""
Animated visualisation of k-nearest neighbours classifying one point at a time.

The sixth in the set, and the odd one out: nothing is fitted here at all.
There is no line, no plane, no tree and no set of weights. The "model" is the
training data itself, kept as it is, and a prediction is made by measuring
distances to every stored row, taking the k closest, and letting them vote.

That makes two things worth watching. The first is the measuring: the circle
grows out from the test point until it has caught k neighbours, and whichever
class holds the majority inside it wins. The second is what distance means -
because every feature goes into the same square root, a column measured in
tens of thousands drowns out a column measured in tens, and the model quietly
stops using one of its features. The --scale switch turns that on and off.

Usage
-----
    python knn_viz.py data/knn/n01_two_blobs.csv
    python knn_viz.py data/knn/n03_noisy_overlap.csv --k 1
    python knn_viz.py data/knn/n04_different_scales.csv --scale off

Keyboard (while the window is open)
-----------------------------------
    space   pause / resume
    r       restart from the first test point

CSV format: a header row, numeric feature columns, and a final column holding
the class label.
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
from matplotlib.colors import ListedColormap, to_rgb

PALETTE = ["#3d6cb9", "#d1495b", "#1b998b", "#d98324",
           "#8f4fbf", "#2b3a67", "#b5179e", "#5c8a2e"]


def blend(colour: str, weight: float) -> tuple:
    """Fade a colour towards white; weight 1 keeps it, 0.5 washes it out."""
    r, g, b = to_rgb(colour)
    return (r + (1 - r) * (1 - weight),
            g + (1 - g) * (1 - weight),
            b + (1 - b) * (1 - weight))


# --------------------------------------------------------------------------
# Loading data
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray                 # class indices 0..n_classes-1
    feature_names: list[str]
    target_name: str
    class_names: list[str]
    name: str

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def load_csv(path: str, xcols: list[str] | None, ycol: str | None) -> Dataset:
    frame = pd.read_csv(path)
    numeric = frame.select_dtypes(include="number")

    target = ycol if ycol else str(frame.columns[-1])
    if target not in frame.columns:
        raise SystemExit(f"Column '{target}' not found in {path}. "
                         f"Available: {list(frame.columns)}")

    features = list(xcols) if xcols else [c for c in numeric.columns if c != target]
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise SystemExit(f"Column(s) {missing} not found in {path}. "
                         f"Available: {list(frame.columns)}")
    if not features:
        raise SystemExit(f"{path} has no numeric feature columns besides '{target}'.")
    if target in features:
        raise SystemExit(f"'{target}' is both a feature and the label.")

    block = frame[features + [target]].dropna()
    if block.empty:
        raise SystemExit(f"{path} has no usable rows.")

    labels = block[target]
    distinct = sorted(labels.unique(), key=str)
    if len(distinct) < 2:
        raise SystemExit(f"'{target}' needs at least two classes; found {distinct}.")
    if len(distinct) > 8:
        raise SystemExit(f"'{target}' has {len(distinct)} classes; this is built "
                         "for 8 or fewer.")

    def pretty(v) -> str:
        if isinstance(v, (int, float, np.integer, np.floating)):
            if float(v).is_integer():
                return str(int(v))
        return str(v)

    index = {v: i for i, v in enumerate(distinct)}
    return Dataset(
        X=block[features].to_numpy(dtype=float),
        y=labels.map(index).to_numpy(dtype=int),
        feature_names=features,
        target_name=target,
        class_names=[pretty(v) for v in distinct],
        name=os.path.basename(path),
    )


# --------------------------------------------------------------------------
# The algorithm
#
# All of it. There is no training step - that is the point - so the whole of
# k-NN is "measure, sort, take k, count the votes".
# --------------------------------------------------------------------------


def distances(train: np.ndarray, point: np.ndarray, metric: str) -> np.ndarray:
    """Distance from one point to every training row."""
    diff = train - point
    if metric == "manhattan":
        return np.abs(diff).sum(axis=1)
    return np.sqrt((diff ** 2).sum(axis=1))


def vote(counts: np.ndarray, neighbour_order: np.ndarray,
         ytr: np.ndarray) -> int:
    """Pick the winning class, breaking a tie by whoever is nearest.

    A plain argmax would break ties by class number, which is arbitrary and
    looks like a bug when you point at it in class. Walking out from the
    nearest neighbour is the usual fix and is easy to justify out loud.
    """
    best = counts.max()
    tied = np.flatnonzero(counts == best)
    if len(tied) == 1:
        return int(tied[0])
    for row in neighbour_order:
        if ytr[row] in tied:
            return int(ytr[row])
    return int(tied[0])


def classify(Xtr: np.ndarray, ytr: np.ndarray, point: np.ndarray,
             k: int, n_classes: int, metric: str) -> dict:
    """One prediction, with the working kept so it can be drawn."""
    d = distances(Xtr, point, metric)
    order = np.argsort(d, kind="mergesort")[:k]
    counts = np.bincount(ytr[order], minlength=n_classes).astype(float)
    return {
        "neighbours": order,
        "radius": float(d[order[-1]]),
        "counts": counts,
        "prediction": vote(counts, order, ytr),
    }


def predict_many(Xtr: np.ndarray, ytr: np.ndarray, points: np.ndarray,
                 k: int, n_classes: int, metric: str) -> np.ndarray:
    """Vectorised prediction, used for the boundary grid and the k curve."""
    out = np.empty(len(points), dtype=int)
    # In chunks, so a fine grid does not build an enormous distance matrix.
    for start in range(0, len(points), 2000):
        chunk = points[start:start + 2000]
        if metric == "manhattan":
            d = np.abs(chunk[:, None, :] - Xtr[None, :, :]).sum(axis=2)
        else:
            d = np.sqrt(((chunk[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2))
        order = np.argsort(d, axis=1, kind="mergesort")[:, :k]
        for i in range(len(chunk)):
            counts = np.bincount(ytr[order[i]], minlength=n_classes)
            out[start + i] = vote(counts.astype(float), order[i], ytr)
    return out


def accuracy_by_k(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray,
                  yte: np.ndarray, k_max: int, n_classes: int,
                  metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Test accuracy for every k from 1 to k_max, computed once up front."""
    if metric == "manhattan":
        d = np.abs(Xte[:, None, :] - Xtr[None, :, :]).sum(axis=2)
    else:
        d = np.sqrt(((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2))
    order = np.argsort(d, axis=1, kind="mergesort")
    ks = np.arange(1, k_max + 1)
    acc = np.empty(len(ks), dtype=float)
    for j, k in enumerate(ks):
        picked = order[:, :k]
        preds = np.empty(len(Xte), dtype=int)
        for i in range(len(Xte)):
            counts = np.bincount(ytr[picked[i]], minlength=n_classes).astype(float)
            preds[i] = vote(counts, picked[i], ytr)
        acc[j] = float(np.mean(preds == yte))
    return ks, acc


# --------------------------------------------------------------------------
# The figure
# --------------------------------------------------------------------------


def draw_neighbourhood(ax, Xtr, ytr, data, point, step, k, metric,
                       feature_names):
    """Redraw the zoomed view of one point and the k rows that voted on it.

    The overview panel cannot do this job. In a dense dataset the k nearest
    rows sit within a fraction of a unit of the test point, so at full extent
    the spokes are a few pixels long and the whole idea - measure, take the
    nearest, let them vote - is invisible. This panel throws away the scale
    and shows the neighbourhood at a size you can point at.
    """
    ax.clear()
    nb = step["neighbours"]
    radius = step["radius"]
    # A window a little wider than the furthest voting neighbour.
    half = max(radius * 1.65, 1e-9)
    ax.set_xlim(point[0] - half, point[0] + half)
    ax.set_ylim(point[1] - half, point[1] + half)

    # Everything else nearby, faint, so you can see who was passed over.
    near = ((np.abs(Xtr[:, 0] - point[0]) <= half)
            & (np.abs(Xtr[:, 1] - point[1]) <= half))
    near[nb] = False
    for c in range(data.n_classes):
        sel = near & (ytr == c)
        if sel.any():
            ax.scatter(Xtr[sel, 0], Xtr[sel, 1], s=34, alpha=0.35,
                       color=PALETTE[c % len(PALETTE)], zorder=2,
                       edgecolor="white", linewidth=0.4)

    if metric == "euclidean":
        ax.add_patch(plt.Circle((point[0], point[1]), radius, fill=False,
                                lw=1.5, ec="#222222", ls="--", zorder=3))

    # The spokes, thick enough to read, each labelled with its rank.
    for rank, row in enumerate(nb, start=1):
        colour = PALETTE[ytr[row] % len(PALETTE)]
        ax.plot([point[0], Xtr[row, 0]], [point[1], Xtr[row, 1]],
                lw=2.0, color=colour, alpha=0.85, zorder=4)
        ax.scatter([Xtr[row, 0]], [Xtr[row, 1]], s=190, color=colour,
                   edgecolor="#111111", linewidth=1.6, zorder=5)
        ax.annotate(str(rank), (Xtr[row, 0], Xtr[row, 1]), ha="center",
                    va="center", fontsize=8.5, color="white",
                    fontweight="bold", zorder=6)

    ax.scatter([point[0]], [point[1]], s=150, marker="D", color="#ffffff",
               edgecolor="#111111", linewidth=1.8, zorder=7)
    ax.set_xlabel(feature_names[0], fontsize=8)
    ax.set_ylabel(feature_names[1], fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
    ax.set_title(f"The neighbourhood, zoomed - {k} nearest, numbered outwards",
                 fontsize=10)


def build_figure(data: Dataset, Xtr, ytr, Xte, yte, ks, acc_curve,
                 args, scaled: bool, n_shown: int):
    fig = plt.figure(figsize=(15.5, 8.5))
    fig.canvas.manager.set_window_title(f"k-nearest neighbours - {data.name}")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.3, 1],
                            height_ratios=[1.35, 0.8, 1],
                            hspace=0.45, wspace=0.2)

    ax_space = fig.add_subplot(grid[:, 0])
    ax_zoom = fig.add_subplot(grid[0, 1])
    ax_votes = fig.add_subplot(grid[1, 1])
    ax_k = fig.add_subplot(grid[2, 1])

    art: dict = {"ax_space": ax_space, "ax_zoom": ax_zoom,
                 "ax_votes": ax_votes, "ax_k": ax_k}
    two_d = data.n_features == 2

    # ---- Panel 1: the feature space -------------------------------------
    if two_d:
        x, y = np.r_[Xtr[:, 0], Xte[:, 0]], np.r_[Xtr[:, 1], Xte[:, 1]]
        px = 0.08 * (x.max() - x.min() or 1.0)
        py = 0.08 * (y.max() - y.min() or 1.0)
        gx = np.linspace(x.min() - px, x.max() + px, 150)
        gy = np.linspace(y.min() - py, y.max() + py, 150)
        GX, GY = np.meshgrid(gx, gy)
        Z = predict_many(Xtr, ytr, np.column_stack([GX.ravel(), GY.ravel()]),
                         args.k, data.n_classes, args.metric).reshape(GX.shape)
        ax_space.pcolormesh(
            GX, GY, Z, shading="auto", zorder=0,
            cmap=ListedColormap([blend(PALETTE[c % len(PALETTE)], 0.22)
                                 for c in range(data.n_classes)]),
            vmin=-0.5, vmax=data.n_classes - 0.5,
        )
        for c in range(data.n_classes):
            sel = ytr == c
            ax_space.scatter(Xtr[sel, 0], Xtr[sel, 1], s=28,
                             color=PALETTE[c % len(PALETTE)], zorder=3,
                             edgecolor="white", linewidth=0.4,
                             label=f"{data.target_name} = {data.class_names[c]}")
        # The spokes to the k neighbours, the circle, and the point itself.
        art["spokes"] = [ax_space.plot([], [], lw=1.0, color="#444444",
                                       alpha=0.65, zorder=4)[0]
                         for _ in range(args.k)]
        art["ring"] = plt.Circle((0, 0), 0.0, fill=False, lw=1.6,
                                 ec="#222222", ls="--", zorder=5, visible=False)
        ax_space.add_patch(art["ring"])
        art["halo"] = ax_space.scatter([], [], s=150, facecolor="none",
                                       edgecolor="#111111", linewidth=1.8,
                                       zorder=6)
        art["point"] = ax_space.scatter([], [], s=95, marker="D",
                                        color="#ffffff", edgecolor="#111111",
                                        linewidth=1.6, zorder=7)
        art["done"] = ax_space.scatter([], [], s=34, marker="D",
                                       c=[], cmap=ListedColormap(
                                           [PALETTE[c % len(PALETTE)]
                                            for c in range(data.n_classes)]),
                                       vmin=-0.5, vmax=data.n_classes - 0.5,
                                       edgecolor="#111111", linewidth=0.7,
                                       zorder=5)
        art["wrong"] = ax_space.scatter([], [], s=130, marker="x",
                                        color="#111111", linewidth=1.8, zorder=8)
        # Shows which patch of the plot the zoom panel is magnifying.
        art["zoombox"] = plt.Rectangle((0, 0), 0, 0, fill=False, lw=1.3,
                                       ec="#111111", ls="-", alpha=0.8,
                                       zorder=9, visible=False)
        ax_space.add_patch(art["zoombox"])
        ax_space.set_xlim(gx[0], gx[-1])
        ax_space.set_ylim(gy[0], gy[-1])
        ax_space.set_xlabel(data.feature_names[0] + (" (standardised)" if scaled else ""))
        ax_space.set_ylabel(data.feature_names[1] + (" (standardised)" if scaled else ""))
        ax_space.legend(fontsize=8, loc="upper left", framealpha=0.9,
                        title="dots = stored training rows",
                        title_fontsize=7.5)
    else:
        # More than two features: nothing to draw, so show the running
        # accuracy against the number of test points seen instead.
        art["acc_line"], = ax_space.plot([], [], lw=2.0, color="#3d6cb9")
        ax_space.set_xlim(0, max(n_shown, 2))
        ax_space.set_ylim(0, 100)
        ax_space.set_xlabel("test points classified")
        ax_space.set_ylabel("running accuracy (%)")
        ax_space.grid(alpha=0.25)
        ax_space.set_title(
            f"{data.n_features} features - no space to draw, so watch the score",
            fontsize=10)

    if not two_d:
        ax_zoom.axis("off")
        ax_zoom.text(0.5, 0.5,
                     f"{data.n_features} features:\nno 2-D neighbourhood\nto draw",
                     ha="center", va="center", fontsize=9.5, color="#666666",
                     transform=ax_zoom.transAxes)

    art["readout"] = ax_space.text(
        0.985, 0.025, "", transform=ax_space.transAxes,
        va="bottom", ha="right", fontsize=9.5, family="monospace", zorder=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.93),
    )

    # ---- Panel 2: the vote ----------------------------------------------
    art["vote_bars"] = ax_votes.bar(
        range(data.n_classes), [0] * data.n_classes,
        color=[PALETTE[c % len(PALETTE)] for c in range(data.n_classes)],
        edgecolor="white", linewidth=0.8,
    )
    ax_votes.set_xticks(range(data.n_classes),
                        [n[:12] for n in data.class_names], fontsize=9)
    ax_votes.set_ylim(0, args.k)
    ax_votes.set_ylabel(f"votes out of k = {args.k}")
    ax_votes.axhline(args.k / 2, color="#999999", ls=":", lw=1.0)
    ax_votes.grid(alpha=0.25, axis="y")
    art["vote_title"] = ax_votes.set_title("The vote", fontsize=10)

    # ---- Panel 3: accuracy against k ------------------------------------
    ax_k.plot(ks, acc_curve * 100, lw=1.6, color="#1b998b", marker="o",
              ms=3.2, zorder=3)
    best = int(np.argmax(acc_curve))
    ax_k.scatter([ks[best]], [acc_curve[best] * 100], s=85, marker="*",
                 color="#d98324", zorder=5,
                 label=f"best k = {ks[best]}  ({acc_curve[best]:.1%})")
    art["k_marker"] = ax_k.axvline(args.k, color="#d1495b", lw=1.8, zorder=4,
                                   label=f"k in use = {args.k}")
    ax_k.set_xlabel("k")
    ax_k.set_ylabel("test accuracy (%)")
    ax_k.grid(alpha=0.25)
    ax_k.legend(fontsize=8, loc="best", framealpha=0.9)
    ax_k.set_title("Small k memorises, large k over-smooths", fontsize=10)

    metric_name = "manhattan" if args.metric == "manhattan" else "euclidean"
    title = (f"{data.name}  -  {len(data.y)} rows, {data.n_features} features, "
             f"{data.n_classes} classes  |  k = {args.k}, {metric_name} distance, "
             f"scaling {'on' if scaled else 'OFF'}  |  "
             f"{len(Xtr)} stored / {len(Xte)} to classify")
    fig.suptitle(title, fontsize=11.5)
    return fig, art


# --------------------------------------------------------------------------
# Running it
# --------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    data = load_csv(args.file, args.xcols, args.ycol)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(data.y))
    n_test = max(1, int(round(args.test_frac * len(data.y))))
    test_rows = order[:n_test]
    train_rows = np.sort(order[n_test:])
    if len(train_rows) < 2:
        raise SystemExit("Not enough training rows; lower --test-frac.")

    Xtr_raw, ytr = data.X[train_rows], data.y[train_rows]
    Xte_raw, yte = data.X[test_rows], data.y[test_rows]

    # Standardise using the TRAINING rows only. Doing it over the whole file
    # would leak the test rows into the model, which is a point worth making
    # out loud even though it barely moves the numbers here.
    scaled = args.scale == "on"
    if scaled:
        mu = Xtr_raw.mean(axis=0)
        sigma = Xtr_raw.std(axis=0)
        sigma[sigma == 0] = 1.0
        Xtr, Xte = (Xtr_raw - mu) / sigma, (Xte_raw - mu) / sigma
    else:
        Xtr, Xte = Xtr_raw, Xte_raw

    k = max(1, min(args.k, len(Xtr)))
    if k != args.k:
        print(f"note ............. k lowered to {k}; only {len(Xtr)} stored rows")
        args.k = k

    k_max = min(args.k_max, len(Xtr))
    ks, acc_curve = accuracy_by_k(Xtr, ytr, Xte, yte, k_max,
                                  data.n_classes, args.metric)

    # Classify every test point up front, so the animation is only drawing.
    steps = [classify(Xtr, ytr, Xte[i], args.k, data.n_classes, args.metric)
             for i in range(len(Xte))]
    preds = np.array([s["prediction"] for s in steps])
    correct = preds == yte
    final_acc = float(np.mean(correct))
    best = int(np.argmax(acc_curve))

    confusion = np.zeros((data.n_classes, data.n_classes), dtype=int)
    for t, p in zip(yte, preds):
        confusion[t, p] += 1

    metric_name = "manhattan" if args.metric == "manhattan" else "euclidean"
    print(f"dataset .......... {data.name}  ({len(data.y)} rows)")
    print(f"features ......... {', '.join(data.feature_names)}")
    print(f"classes .......... {', '.join(data.class_names)}")
    print(f"split ............ {len(train_rows)} stored / {len(test_rows)} "
          f"to classify (seed {args.seed})")
    print(f"k ................ {args.k}, {metric_name} distance, "
          f"scaling {'on' if scaled else 'off'}")
    print("training ......... none - k-NN stores the rows and does the work "
          "at prediction time")
    print(f"accuracy ......... {final_acc:.1%}  "
          f"({int(correct.sum())} of {len(correct)} right)")
    print(f"best k ........... {ks[best]} would score {acc_curve[best]:.1%} "
          f"(k = 1 scores {acc_curve[0]:.1%})")
    if data.n_classes == 2:
        tn, fp, fn, tp = confusion.ravel()
        print(f"confusion ........ TP {tp}, FP {fp}, TN {tn}, FN {fn}")

    # --points shortens the animation only. The accuracy printed above and
    # the curve on the right still use every test row.
    n_shown = len(Xte) if args.points <= 0 else min(args.points, len(Xte))
    fig, art = build_figure(data, Xtr, ytr, Xte, yte, ks, acc_curve,
                            args, scaled, n_shown)
    two_d = data.n_features == 2

    frames = list(range(n_shown)) + [n_shown - 1] * int(args.hold)
    state = {"paused": False}

    def draw(idx: int):
        i = frames[idx]
        step = steps[i]
        point = Xte[i]
        seen = correct[:i + 1]
        running = float(np.mean(seen))

        if two_d:
            nb = step["neighbours"]
            for j, line in enumerate(art["spokes"]):
                if j < len(nb):
                    line.set_data([point[0], Xtr[nb[j], 0]],
                                  [point[1], Xtr[nb[j], 1]])
                    line.set_color(PALETTE[ytr[nb[j]] % len(PALETTE)])
                else:
                    line.set_data([], [])
            art["ring"].set_center((point[0], point[1]))
            art["ring"].set_radius(step["radius"])
            art["ring"].set_visible(args.metric == "euclidean")
            art["halo"].set_offsets(Xtr[nb, :2])
            art["point"].set_offsets([point[:2]])

            # The zoom panel, and the box on the overview that marks it.
            half = max(step["radius"] * 1.65, 1e-9)
            art["zoombox"].set_bounds(point[0] - half, point[1] - half,
                                      2 * half, 2 * half)
            art["zoombox"].set_visible(True)
            draw_neighbourhood(art["ax_zoom"], Xtr, ytr, data, point, step,
                               args.k, args.metric, data.feature_names)

            # Everything already classified stays on screen, coloured by the
            # answer it was given, with a cross through the ones it got wrong.
            if i:
                art["done"].set_offsets(Xte[:i, :2])
                art["done"].set_array(preds[:i])
                bad = Xte[:i][~correct[:i]]
                art["wrong"].set_offsets(bad[:, :2] if len(bad) else np.empty((0, 2)))
            else:
                art["done"].set_offsets(np.empty((0, 2)))
                art["wrong"].set_offsets(np.empty((0, 2)))

            got = data.class_names[step["prediction"]]
            want = data.class_names[yte[i]]
            tally = "  ".join(f"{data.class_names[c][:8]}:{int(step['counts'][c])}"
                              for c in range(data.n_classes)
                              if step["counts"][c])
            art["readout"].set_text(
                f"point {i + 1} of {n_shown}\n"
                f"radius to {args.k}th  {step['radius']:.3f}\n"
                f"votes       {tally}\n"
                f"says        {got}\n"
                f"actually    {want}   {'right' if correct[i] else 'WRONG'}\n"
                f"accuracy    {running:.1%}"
            )
            art["ax_space"].set_title(
                f"Measure to every stored row, keep the {args.k} nearest, "
                f"let them vote", fontsize=11, pad=10)
        else:
            art["acc_line"].set_data(np.arange(1, i + 2),
                                     np.cumsum(correct[:i + 1])
                                     / np.arange(1, i + 2) * 100)
            art["readout"].set_text(
                f"point {i + 1} of {n_shown}\n"
                f"says        {data.class_names[step['prediction']]}\n"
                f"actually    {data.class_names[yte[i]]}\n"
                f"accuracy    {running:.1%}"
            )

        for c, bar in enumerate(art["vote_bars"]):
            bar.set_height(step["counts"][c])
            bar.set_alpha(1.0 if c == step["prediction"] else 0.38)
        share = step["counts"][step["prediction"]] / args.k
        art["vote_title"].set_text(
            f"The vote - {data.class_names[step['prediction']]} wins "
            f"{int(step['counts'][step['prediction']])}/{args.k} ({share:.0%})")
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
        description="Animate k-nearest neighbours classifying one point at a time.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV with feature columns and a class label")
    p.add_argument("--xcols", nargs="+", help="feature columns to use")
    p.add_argument("--ycol", help="label column (default: the last column)")
    p.add_argument("--k", type=int, default=5, help="how many neighbours vote")
    p.add_argument("--metric", choices=["euclidean", "manhattan"],
                   default="euclidean", help="how distance is measured")
    p.add_argument("--scale", choices=["on", "off"], default="on",
                   help="standardise the features; off lets big units dominate")
    p.add_argument("--test-frac", type=float, default=0.25,
                   help="share of rows held back to classify")
    p.add_argument("--points", type=int, default=0,
                   help="animate only the first N test points (0 = all)")
    p.add_argument("--k-max", type=int, default=25,
                   help="largest k shown on the accuracy curve")
    p.add_argument("--seed", type=int, default=0, help="controls the split")
    p.add_argument("--interval", type=int, default=700,
                   help="milliseconds per test point")
    p.add_argument("--hold", type=int, default=6,
                   help="extra frames held on the finished run")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to knn.gif or knn.mp4 instead of showing")
    args = p.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
