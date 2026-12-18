"""
Animated visualisation of a Gaussian Naive Bayes classifier at work.

The seventh in the set, and the only one that reasons about probability
rather than geometry. There is no boundary being fitted and no neighbourhood
being measured. Instead the model learns, for every class and every feature,
a single bell curve - a mean and a spread - and then answers each new point
with one line of arithmetic:

    posterior  proportional to  prior  x  P(x1 | class)  x  P(x2 | class)  x ...

The multiplication is the whole idea, and it is also the lie. Multiplying the
per-feature probabilities together is only valid if the features are
independent within each class, which is almost never true. That assumption is
what "naive" refers to. The useful and genuinely surprising part is that the
model usually classifies well anyway, because it only has to get the WINNER
right, not the probability - and `b02_correlated.csv` is there to show it.

Usage
-----
    python naive_bayes_viz.py data/bayes/b01_two_gaussians.csv
    python naive_bayes_viz.py data/bayes/b02_correlated.csv
    python naive_bayes_viz.py data/bayes/b04_imbalanced.csv --equal-priors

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
    y: np.ndarray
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
# The model
#
# "Training" is just counting: a mean and a variance per class per feature,
# plus how common each class is. It is a single pass over the data and there
# is nothing iterative about it.
# --------------------------------------------------------------------------


@dataclass
class NaiveBayes:
    priors: np.ndarray            # (n_classes,)
    means: np.ndarray             # (n_classes, n_features)
    variances: np.ndarray         # (n_classes, n_features)

    def likelihoods(self, point: np.ndarray) -> np.ndarray:
        """P(x_j | class) for every class and feature - the bell curve heights."""
        var = self.variances
        return (np.exp(-((point[None, :] - self.means) ** 2) / (2 * var))
                / np.sqrt(2 * np.pi * var))

    def posterior(self, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the per-feature likelihoods and the normalised posterior."""
        per_feature = self.likelihoods(point)
        joint = self.priors * np.prod(per_feature, axis=1)
        total = joint.sum()
        if total <= 0 or not np.isfinite(total):
            # Underflow on a point far from everything: fall back to logs.
            log_joint = (np.log(self.priors)
                         + np.sum(-((point[None, :] - self.means) ** 2)
                                  / (2 * self.variances)
                                  - 0.5 * np.log(2 * np.pi * self.variances),
                                  axis=1))
            log_joint -= log_joint.max()
            joint = np.exp(log_joint)
            total = joint.sum()
        return per_feature, joint / total

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=int)
        for i, row in enumerate(X):
            out[i] = int(np.argmax(self.posterior(row)[1]))
        return out


def fit(X: np.ndarray, y: np.ndarray, n_classes: int,
        equal_priors: bool, smoothing: float) -> NaiveBayes:
    n_features = X.shape[1]
    priors = np.empty(n_classes)
    means = np.zeros((n_classes, n_features))
    variances = np.ones((n_classes, n_features))

    # A floor on the variance, scaled to the data. Without it a class with
    # one row, or a constant column, gives a zero variance and the gaussian
    # divides by nought.
    floor = smoothing * float(np.var(X, axis=0).max() or 1.0)

    for c in range(n_classes):
        rows = X[y == c]
        priors[c] = len(rows) / len(X) if len(X) else 0.0
        if len(rows) == 0:
            means[c] = X.mean(axis=0)
            variances[c] = np.var(X, axis=0) + floor
            continue
        means[c] = rows.mean(axis=0)
        variances[c] = rows.var(axis=0) + floor

    if equal_priors:
        priors = np.full(n_classes, 1.0 / n_classes)
    return NaiveBayes(priors=priors, means=means, variances=variances)


# --------------------------------------------------------------------------
# The figure
# --------------------------------------------------------------------------


def build_figure(data: Dataset, model: NaiveBayes, Xtr, ytr, Xte, yte,
                 args, shown_features: list[int], n_shown: int):
    fig = plt.figure(figsize=(15.5, 8.5))
    fig.canvas.manager.set_window_title(f"Naive Bayes - {data.name}")
    n_panels = len(shown_features)
    grid = fig.add_gridspec(n_panels + 1, 2, width_ratios=[1.35, 1],
                            hspace=0.55, wspace=0.2)

    ax_space = fig.add_subplot(grid[:n_panels, 0])
    ax_post = fig.add_subplot(grid[n_panels, 0])
    bell_axes = [fig.add_subplot(grid[i, 1]) for i in range(n_panels)]
    ax_running = fig.add_subplot(grid[n_panels, 1])

    art: dict = {"ax_space": ax_space, "ax_post": ax_post,
                 "bell_axes": bell_axes, "ax_running": ax_running}
    two_d = data.n_features == 2

    # ---- Panel 1: the feature space -------------------------------------
    if two_d:
        x, y = np.r_[Xtr[:, 0], Xte[:, 0]], np.r_[Xtr[:, 1], Xte[:, 1]]
        px = 0.08 * (x.max() - x.min() or 1.0)
        py = 0.08 * (y.max() - y.min() or 1.0)
        gx = np.linspace(x.min() - px, x.max() + px, 170)
        gy = np.linspace(y.min() - py, y.max() + py, 170)
        GX, GY = np.meshgrid(gx, gy)
        pts = np.column_stack([GX.ravel(), GY.ravel()])
        Z = model.predict(pts).reshape(GX.shape)
        ax_space.pcolormesh(
            GX, GY, Z, shading="auto", zorder=0,
            cmap=ListedColormap([blend(PALETTE[c % len(PALETTE)], 0.22)
                                 for c in range(data.n_classes)]),
            vmin=-0.5, vmax=data.n_classes - 0.5,
        )
        # The ellipses the model believes in: one standard deviation out,
        # always axis-aligned, which IS the naive assumption made visible.
        theta = np.linspace(0, 2 * np.pi, 160)
        for c in range(data.n_classes):
            sd = np.sqrt(model.variances[c])
            for mult in (1.0, 2.0):
                ax_space.plot(model.means[c, 0] + mult * sd[0] * np.cos(theta),
                              model.means[c, 1] + mult * sd[1] * np.sin(theta),
                              color=PALETTE[c % len(PALETTE)], lw=1.3,
                              ls="--", alpha=0.75, zorder=2)
            ax_space.scatter([model.means[c, 0]], [model.means[c, 1]],
                             marker="X", s=130, zorder=6,
                             color=PALETTE[c % len(PALETTE)],
                             edgecolor="white", linewidth=1.3)
        for c in range(data.n_classes):
            sel = ytr == c
            ax_space.scatter(Xtr[sel, 0], Xtr[sel, 1], s=26,
                             color=PALETTE[c % len(PALETTE)], zorder=3,
                             edgecolor="white", linewidth=0.4,
                             label=f"{data.target_name} = {data.class_names[c]}")
        art["point"] = ax_space.scatter([], [], s=95, marker="D",
                                        color="#ffffff", edgecolor="#111111",
                                        linewidth=1.6, zorder=8)
        art["guides"] = [
            ax_space.axvline(0, color="#111111", lw=0.9, ls=":", zorder=7,
                             visible=False),
            ax_space.axhline(0, color="#111111", lw=0.9, ls=":", zorder=7,
                             visible=False),
        ]
        art["done"] = ax_space.scatter(
            [], [], s=32, marker="D", c=[],
            cmap=ListedColormap([PALETTE[c % len(PALETTE)]
                                 for c in range(data.n_classes)]),
            vmin=-0.5, vmax=data.n_classes - 0.5,
            edgecolor="#111111", linewidth=0.7, zorder=5)
        art["wrong"] = ax_space.scatter([], [], s=130, marker="x",
                                        color="#111111", linewidth=1.8, zorder=9)
        ax_space.set_xlim(gx[0], gx[-1])
        ax_space.set_ylim(gy[0], gy[-1])
        ax_space.set_xlabel(data.feature_names[0])
        ax_space.set_ylabel(data.feature_names[1])
        ax_space.legend(fontsize=8, loc="upper left", framealpha=0.9,
                        title="dashed = the model's 1 and 2 sd ellipses",
                        title_fontsize=7.5)
    else:
        art["acc_line"], = ax_space.plot([], [], lw=2.0, color="#3d6cb9")
        ax_space.set_xlim(0, max(n_shown, 2))
        ax_space.set_ylim(0, 100)
        ax_space.set_xlabel("test points classified")
        ax_space.set_ylabel("running accuracy (%)")
        ax_space.grid(alpha=0.25)
        ax_space.set_title(
            f"{data.n_features} features - no space to draw, so watch the score",
            fontsize=10)

    art["readout"] = ax_space.text(
        0.985, 0.025, "", transform=ax_space.transAxes,
        va="bottom", ha="right", fontsize=9.5, family="monospace", zorder=11,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.93),
    )

    # ---- The bell curves, one panel per feature -------------------------
    art["bell_marks"] = []
    art["bell_dots"] = []
    for slot, j in enumerate(shown_features):
        ax = bell_axes[slot]
        lo = min(Xtr[:, j].min(), Xte[:, j].min())
        hi = max(Xtr[:, j].max(), Xte[:, j].max())
        pad = 0.12 * (hi - lo or 1.0)
        xs = np.linspace(lo - pad, hi + pad, 400)
        peak = 0.0
        for c in range(data.n_classes):
            mu, var = model.means[c, j], model.variances[c, j]
            ys = np.exp(-((xs - mu) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)
            peak = max(peak, ys.max())
            ax.plot(xs, ys, color=PALETTE[c % len(PALETTE)], lw=1.8,
                    label=data.class_names[c] if slot == 0 else None)
            ax.fill_between(xs, ys, color=PALETTE[c % len(PALETTE)], alpha=0.13)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(0, peak * 1.22)
        ax.set_ylabel("P(x | class)", fontsize=8)
        ax.set_xlabel(data.feature_names[j], fontsize=9)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=8)
        art["bell_marks"].append(
            ax.axvline(0, color="#111111", lw=1.4, visible=False, zorder=5))
        art["bell_dots"].append(
            [ax.plot([], [], marker="o", ms=6.5, zorder=6,
                     color=PALETTE[c % len(PALETTE)],
                     markeredgecolor="#111111", markeredgewidth=0.9)[0]
             for c in range(data.n_classes)])
        if slot == 0:
            ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9, ncols=2)
    bell_axes[0].set_title(
        "One bell curve per class per feature - all the model knows",
        fontsize=10)

    # ---- The posterior bars and the arithmetic ---------------------------
    art["post_bars"] = ax_post.barh(
        range(data.n_classes), [0] * data.n_classes,
        height=min(0.6, 0.9 - 0.06 * data.n_classes),
        color=[PALETTE[c % len(PALETTE)] for c in range(data.n_classes)],
        edgecolor="white", linewidth=0.8,
    )
    ax_post.set_yticks(range(data.n_classes),
                       [n[:14] for n in data.class_names], fontsize=9)
    ax_post.invert_yaxis()
    ax_post.set_xlim(0, 1)
    ax_post.set_xlabel("posterior probability")
    ax_post.axvline(0.5, color="#999999", ls=":", lw=1.0)
    ax_post.grid(alpha=0.25, axis="x")
    art["post_title"] = ax_post.set_title("The posterior", fontsize=10)
    art["sum"] = ax_post.text(
        0.985, 0.06, "", transform=ax_post.transAxes, va="bottom", ha="right",
        fontsize=8.5, family="monospace", zorder=10,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.93),
    )

    # ---- Running accuracy -----------------------------------------------
    art["run_line"], = ax_running.plot([], [], lw=1.8, color="#1b998b")
    ax_running.set_xlim(0, max(n_shown, 2))
    ax_running.set_ylim(0, 100)
    ax_running.set_xlabel("test points classified", fontsize=9)
    ax_running.set_ylabel("accuracy (%)", fontsize=8)
    ax_running.grid(alpha=0.25)
    ax_running.tick_params(labelsize=8)
    ax_running.set_title("Running accuracy", fontsize=10)

    prior_text = ", ".join(f"{data.class_names[c]} {model.priors[c]:.0%}"
                           for c in range(data.n_classes))
    title = (f"{data.name}  -  {len(data.y)} rows, {data.n_features} features, "
             f"{data.n_classes} classes  |  priors: {prior_text}  |  "
             f"{len(Xtr)} train / {len(Xte)} test")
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
    if len(train_rows) < 4:
        raise SystemExit("Not enough training rows; lower --test-frac.")

    Xtr, ytr = data.X[train_rows], data.y[train_rows]
    Xte, yte = data.X[test_rows], data.y[test_rows]
    if len(np.unique(ytr)) < data.n_classes:
        raise SystemExit("A class has no training rows; try another --seed.")

    model = fit(Xtr, ytr, data.n_classes, args.equal_priors, args.smoothing)

    steps = [model.posterior(Xte[i]) for i in range(len(Xte))]
    preds = np.array([int(np.argmax(p)) for _, p in steps])
    correct = preds == yte
    final_acc = float(np.mean(correct))
    train_acc = float(np.mean(model.predict(Xtr) == ytr))

    confusion = np.zeros((data.n_classes, data.n_classes), dtype=int)
    for t, p in zip(yte, preds):
        confusion[t, p] += 1

    print(f"dataset .......... {data.name}  ({len(data.y)} rows)")
    print(f"features ......... {', '.join(data.feature_names)}")
    print(f"classes .......... {', '.join(data.class_names)}")
    print(f"split ............ {len(train_rows)} train / {len(test_rows)} test "
          f"(seed {args.seed})")
    print("training ......... one pass: a mean and a variance per class "
          "per feature")
    print("priors ........... " + ", ".join(
        f"{data.class_names[c]} {model.priors[c]:.1%}"
        for c in range(data.n_classes))
        + ("  (forced equal)" if args.equal_priors else ""))
    for c in range(data.n_classes):
        stats = ", ".join(
            f"{data.feature_names[j]} mu={model.means[c, j]:.2f} "
            f"sd={np.sqrt(model.variances[c, j]):.2f}"
            for j in range(data.n_features))
        print(f"  class {data.class_names[c]:<10} {stats}")
    print(f"accuracy ......... train {train_acc:.1%}, test {final_acc:.1%}  "
          f"({int(correct.sum())} of {len(correct)} right)")
    if data.n_classes == 2:
        tn, fp, fn, tp = confusion.ravel()
        print(f"confusion ........ TP {tp}, FP {fp}, TN {tn}, FN {fn}")
    mean_conf = float(np.mean([p.max() for _, p in steps]))
    print(f"mean confidence .. {mean_conf:.1%} in whichever class it picked")

    shown = list(range(min(data.n_features, 3)))
    if data.n_features > 3:
        print(f"note ............. drawing the first 3 of {data.n_features} "
              "features; all of them are used")

    n_shown = len(Xte) if args.points <= 0 else min(args.points, len(Xte))
    fig, art = build_figure(data, model, Xtr, ytr, Xte, yte, args, shown,
                            n_shown)
    two_d = data.n_features == 2

    frames = list(range(n_shown)) + [n_shown - 1] * int(args.hold)
    state = {"paused": False}

    def draw(idx: int):
        i = frames[idx]
        per_feature, post = steps[i]
        point = Xte[i]
        running = float(np.mean(correct[:i + 1]))
        winner = preds[i]

        if two_d:
            art["point"].set_offsets([point[:2]])
            art["guides"][0].set_xdata([point[0], point[0]])
            art["guides"][1].set_ydata([point[1], point[1]])
            for g in art["guides"]:
                g.set_visible(True)
            if i:
                art["done"].set_offsets(Xte[:i, :2])
                art["done"].set_array(preds[:i])
                bad = Xte[:i][~correct[:i]]
                art["wrong"].set_offsets(bad[:, :2] if len(bad) else np.empty((0, 2)))
            else:
                art["done"].set_offsets(np.empty((0, 2)))
                art["wrong"].set_offsets(np.empty((0, 2)))
            art["readout"].set_text(
                f"point {i + 1} of {n_shown}\n"
                f"says        {data.class_names[winner]}  ({post[winner]:.1%})\n"
                f"actually    {data.class_names[yte[i]]}   "
                f"{'right' if correct[i] else 'WRONG'}\n"
                f"accuracy    {running:.1%}"
            )
            art["ax_space"].set_title(
                "Read each feature off its bell curves, multiply, normalise",
                fontsize=11, pad=10)
        else:
            art["acc_line"].set_data(np.arange(1, i + 2),
                                     np.cumsum(correct[:i + 1])
                                     / np.arange(1, i + 2) * 100)
            art["readout"].set_text(
                f"point {i + 1} of {n_shown}\n"
                f"says        {data.class_names[winner]}  ({post[winner]:.1%})\n"
                f"actually    {data.class_names[yte[i]]}\n"
                f"accuracy    {running:.1%}"
            )

        # Where this point lands on each bell curve. One panel per drawn
        # feature, and the panels are the first len(bell_marks) features.
        for feat, mark in enumerate(art["bell_marks"]):
            mark.set_xdata([point[feat], point[feat]])
            mark.set_visible(True)
            for c, dot in enumerate(art["bell_dots"][feat]):
                dot.set_data([point[feat]], [per_feature[c, feat]])

        for c, bar in enumerate(art["post_bars"]):
            bar.set_width(post[c])
            bar.set_alpha(1.0 if c == winner else 0.38)
        art["post_title"].set_text(
            f"The posterior - {data.class_names[winner]} at {post[winner]:.1%}")

        # The arithmetic, written out for the winning class.
        terms = "  x  ".join(f"{per_feature[winner, j]:.3f}"
                             for j in range(min(data.n_features, 3)))
        more = "  x ..." if data.n_features > 3 else ""
        art["sum"].set_text(
            f"{data.class_names[winner]}:  prior {model.priors[winner]:.3f}"
            f"  x  {terms}{more}\n"
            f"normalised over all classes  ->  {post[winner]:.1%}")

        art["run_line"].set_data(np.arange(1, i + 2),
                                 np.cumsum(correct[:i + 1])
                                 / np.arange(1, i + 2) * 100)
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
        description="Animate a Gaussian Naive Bayes classifier point by point.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV with feature columns and a class label")
    p.add_argument("--xcols", nargs="+", help="feature columns to use")
    p.add_argument("--ycol", help="label column (default: the last column)")
    p.add_argument("--equal-priors", action="store_true",
                   help="ignore how common each class is and start them level")
    p.add_argument("--smoothing", type=float, default=1e-9,
                   help="variance floor, as a share of the largest variance")
    p.add_argument("--test-frac", type=float, default=0.25,
                   help="share of rows held back to test on")
    p.add_argument("--points", type=int, default=0,
                   help="animate only the first N test points (0 = all)")
    p.add_argument("--seed", type=int, default=0, help="controls the split")
    p.add_argument("--interval", type=int, default=700,
                   help="milliseconds per test point")
    p.add_argument("--hold", type=int, default=6,
                   help="extra frames held on the finished run")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to bayes.gif or bayes.mp4 instead of showing")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
