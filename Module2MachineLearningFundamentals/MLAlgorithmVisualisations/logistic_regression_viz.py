"""
Animated visualisation of logistic regression by gradient descent.

The third in the set, after linear_regression_viz.py and
multiple_regression_viz.py. The change here is not the algorithm - it is still
the same downhill loop - but what the model produces:

    z     = w1*x1 + w2*x2 + ... + b        (a straight line, exactly as before)
    y_hat = 1 / (1 + e^-z)                  (squashed into a probability)

and the cost is no longer squared error but log loss, which punishes confident
wrong answers far harder than hesitant ones.

Usage
-----
    python logistic_regression_viz.py data/logistic/c01_study_hours.csv
    python logistic_regression_viz.py data/logistic/c02_two_features.csv
    python logistic_regression_viz.py data/logistic/c04_imbalanced.csv

Keyboard (while the window is open)
-----------------------------------
    space   pause / resume
    r       restart the animation from iteration 0

CSV format: a header row, numeric feature columns, and a final column holding
exactly two distinct values (0/1, or any two labels - they are mapped for you).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap

# --------------------------------------------------------------------------
# Loading data
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    X: np.ndarray            # shape (n_rows, n_features)
    y: np.ndarray            # shape (n_rows,), values 0.0 and 1.0
    feature_names: list[str]
    target_name: str
    class_names: tuple[str, str]   # what 0 and 1 originally were
    name: str

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def load_csv(path: str, xcols: list[str] | None, ycol: str | None) -> Dataset:
    """Read a CSV into a feature matrix X and a 0/1 label vector y."""
    frame = pd.read_csv(path)
    numeric = frame.select_dtypes(include="number")

    target = ycol if ycol else str(frame.columns[-1])
    if target not in frame.columns:
        raise SystemExit(
            f"Column '{target}' not found in {path}. "
            f"Available: {list(frame.columns)}"
        )

    if xcols:
        features = list(xcols)
    else:
        features = [c for c in numeric.columns if c != target]
    if not features:
        raise SystemExit(f"{path} has no numeric feature columns besides '{target}'.")

    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"Column(s) {missing} not found in {path}. "
            f"Available: {list(frame.columns)}"
        )
    if target in features:
        raise SystemExit(f"'{target}' is both a feature and the label.")

    block = frame[features + [target]].dropna()
    block = block[pd.to_numeric(block[features].stack(), errors="coerce")
                  .notna().unstack().all(axis=1)]
    if block.empty:
        raise SystemExit(f"{path} has no usable rows.")

    labels = block[target]
    distinct = sorted(labels.unique(), key=str)
    if len(distinct) != 2:
        raise SystemExit(
            f"Logistic regression needs exactly two classes in '{target}'; "
            f"found {len(distinct)}: {distinct[:6]}"
        )
    y = (labels == distinct[1]).to_numpy(dtype=float)

    def pretty(value) -> str:
        """0.0 and 1.0 read badly on a chart; show whole numbers as integers."""
        if isinstance(value, (int, float, np.integer, np.floating)):
            if float(value).is_integer():
                return str(int(value))
        return str(value)

    return Dataset(
        X=block[features].to_numpy(dtype=float),
        y=y,
        feature_names=features,
        target_name=target,
        class_names=(pretty(distinct[0]), pretty(distinct[1])),
        name=os.path.basename(path),
    )


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Squash any number into (0, 1), computed so large values cannot overflow."""
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Binary cross-entropy: the cost logistic regression minimises.

    Being confidently wrong (p near 0 when y is 1) costs enormously more than
    being merely unsure, which is exactly the behaviour we want from a model
    that reports probabilities.
    """
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class History:
    w: list[np.ndarray] = field(default_factory=list)
    b: list[float] = field(default_factory=list)
    cost: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)
    stop_reason: str = "ran out of iterations"

    def __len__(self) -> int:
        return len(self.cost)


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float,
    iters: int,
    threshold: float = 0.5,
    tol: float = 1e-9,
) -> History:
    """Fit w and b by gradient descent on log loss.

    The gradient has the same shape as the linear case - prediction minus
    truth, times the inputs - even though the cost function is different. That
    tidy result is one of the reasons logistic regression is taught early.
    """
    n, k = X.shape
    w = np.zeros(k)
    b = 0.0
    hist = History()

    for i in range(iters + 1):
        p = sigmoid(X @ w + b)
        hist.w.append(w.copy())
        hist.b.append(b)
        hist.cost.append(log_loss(y, p))
        hist.accuracy.append(float(np.mean((p >= threshold) == (y >= 0.5))))

        gw = (X.T @ (p - y)) / n
        gb = float(np.sum(p - y) / n)

        if not np.isfinite(hist.cost[-1]):
            hist.stop_reason = "diverged - the learning rate is too high"
            break

        step = max(float(np.max(np.abs(lr * gw))), abs(lr * gb))
        if i > 0 and step < tol * max(1.0, float(np.max(np.abs(w))), abs(b)):
            hist.stop_reason = "converged - the parameters stopped moving"
            break

        if i == iters:
            hist.stop_reason = "stopped at the iteration limit"
            break

        w = w - lr * gw
        b -= lr * gb

    return hist


def confusion(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return (true positives, false positives, true negatives, false negatives)."""
    actual = y >= 0.5
    tp = int(np.sum(pred & actual))
    fp = int(np.sum(pred & ~actual))
    tn = int(np.sum(~pred & ~actual))
    fn = int(np.sum(~pred & actual))
    return tp, fp, tn, fn


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


@dataclass
class Scaler:
    """Standardises each feature column; labels are untouched."""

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

    def to_real(self, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
        if not self.active:
            return np.asarray(w, dtype=float), float(b)
        weights = np.asarray(w) / self.sd
        return weights, float(b - float(weights @ self.mean))


# --------------------------------------------------------------------------
# The animation
# --------------------------------------------------------------------------

NEG_C = "#3d6cb9"       # class 0
POS_C = "#d1495b"       # class 1
CURVE_C = "#6a359c"     # the fitted probability curve / boundary
SERIES = ["#d1495b", "#3d6cb9", "#8f4fbf", "#d98324", "#1b998b", "#b5179e"]
PROB_CMAP = LinearSegmentedColormap.from_list(
    "prob", ["#3d6cb9", "#dfe6f2", "#ffffff", "#f6dfe3", "#d1495b"]
)


def build_figure(data: Dataset, hist: History, scaler: Scaler,
                 best_w: np.ndarray, best_b: float, threshold: float):
    fig = plt.figure(figsize=(15, 8.5))
    fig.canvas.manager.set_window_title(f"Logistic regression - {data.name}")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.3, 1], hspace=0.5, wspace=0.22)

    ax_main = fig.add_subplot(grid[:, 0])
    ax_cost = fig.add_subplot(grid[0, 1])
    ax_par = fig.add_subplot(grid[1, 1])
    ax_acc = fig.add_subplot(grid[2, 1])

    art: dict = {"mode": None}
    k = data.n_features
    neg, pos = data.y < 0.5, data.y >= 0.5
    label0 = f"{data.target_name} = {data.class_names[0]}"
    label1 = f"{data.target_name} = {data.class_names[1]}"

    # ---- Panel 1 -------------------------------------------------------
    if k == 1:
        # One feature: the S-curve rising into place over the 0/1 points.
        art["mode"] = "curve"
        x = data.X[:, 0]
        jitter = 0.03 * np.ptp(data.y) or 0.03
        ax_main.scatter(x[neg], data.y[neg] + np.random.default_rng(0)
                        .normal(0, jitter, neg.sum()),
                        s=30, color=NEG_C, alpha=0.7, edgecolor="white",
                        linewidth=0.4, label=label0)
        ax_main.scatter(x[pos], data.y[pos] + np.random.default_rng(1)
                        .normal(0, jitter, pos.sum()),
                        s=30, color=POS_C, alpha=0.7, edgecolor="white",
                        linewidth=0.4, label=label1)
        pad = 0.05 * (x.max() - x.min() or 1.0)
        art["curve_x"] = np.linspace(x.min() - pad, x.max() + pad, 400)
        (art["curve"],) = ax_main.plot([], [], "-", color=CURVE_C, lw=3.0,
                                       label="predicted probability")
        (art["boundary"],) = ax_main.plot([], [], "--", color="#444444", lw=1.4,
                                          label=f"decision point (p = {threshold})")
        ax_main.axhline(threshold, color="#999999", ls=":", lw=1.2)
        ax_main.set_xlim(x.min() - pad, x.max() + pad)
        ax_main.set_ylim(-0.12, 1.12)
        ax_main.set_xlabel(data.feature_names[0])
        ax_main.set_ylabel(f"P({data.target_name} = {data.class_names[1]})")
        ax_main.grid(alpha=0.25)
        ax_main.legend(loc="center right", fontsize=9, framealpha=0.92)

    elif k == 2:
        # Two features: a probability field with the boundary cutting through it.
        art["mode"] = "field"
        x1, x2 = data.X[:, 0], data.X[:, 1]
        p1 = 0.08 * (x1.max() - x1.min() or 1.0)
        p2 = 0.08 * (x2.max() - x2.min() or 1.0)
        g1 = np.linspace(x1.min() - p1, x1.max() + p1, 220)
        g2 = np.linspace(x2.min() - p2, x2.max() + p2, 220)
        art["G1"], art["G2"] = np.meshgrid(g1, g2)
        art["field"] = None
        art["boundary"] = None
        ax_main.scatter(x1[neg], x2[neg], s=34, color=NEG_C, alpha=0.9,
                        edgecolor="white", linewidth=0.5, zorder=3, label=label0)
        ax_main.scatter(x1[pos], x2[pos], s=34, color=POS_C, alpha=0.9,
                        edgecolor="white", linewidth=0.5, zorder=3, label=label1)
        ax_main.set_xlim(g1[0], g1[-1])
        ax_main.set_ylim(g2[0], g2[-1])
        ax_main.set_xlabel(data.feature_names[0])
        ax_main.set_ylabel(data.feature_names[1])
        ax_main.legend(loc="best", fontsize=9, framealpha=0.92)

    else:
        # Too many features to draw. Show the probabilities the model assigns,
        # which is how a classifier is actually read in practice.
        art["mode"] = "strip"
        rng = np.random.default_rng(3)
        art["jitter_neg"] = rng.normal(0, 0.055, int(neg.sum()))
        art["jitter_pos"] = rng.normal(0, 0.055, int(pos.sum()))
        (art["strip_neg"],) = ax_main.plot([], [], "o", color=NEG_C, ms=5.5,
                                           alpha=0.6, markeredgecolor="none",
                                           label=label0)
        (art["strip_pos"],) = ax_main.plot([], [], "o", color=POS_C, ms=5.5,
                                           alpha=0.6, markeredgecolor="none",
                                           label=label1)
        ax_main.axvline(threshold, color="#444444", ls="--", lw=1.5)
        ax_main.text(threshold, -0.36, f" decision threshold = {threshold}",
                     fontsize=9, color="#444444", ha="left", va="center")
        ax_main.set_xlim(-0.03, 1.03)
        ax_main.set_ylim(-0.45, 1.45)
        ax_main.set_yticks([0, 1], [f"actually\n{data.class_names[0]}",
                                    f"actually\n{data.class_names[1]}"])
        ax_main.set_xlabel(f"predicted P({data.target_name} = {data.class_names[1]})")
        ax_main.grid(alpha=0.25, axis="x")
        ax_main.legend(loc="center right", fontsize=9, framealpha=0.92)
        ax_main.set_title("Every row placed by the probability it is given",
                          fontsize=10)

    art["readout"] = ax_main.text(
        0.015, 0.985, "", transform=ax_main.transAxes, va="top", ha="left",
        fontsize=9.5, family="monospace", zorder=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.93),
    )

    n_pos = int(data.y.sum())
    title = (f"{data.name}  -  {len(data.y)} rows, {k} feature"
             f"{'s' if k != 1 else ''}  |  "
             f"{n_pos} x {data.target_name}={data.class_names[1]}, "
             f"{len(data.y) - n_pos} x {data.target_name}={data.class_names[0]}")
    art["suptitle"] = fig.suptitle(title, fontsize=12)
    art["title"] = title
    art["ax_main"] = ax_main

    # ---- Panel 2: log loss ---------------------------------------------
    costs = np.array(hist.cost)
    ax_cost.plot(costs, color="#cccccc", lw=1.2)
    (art["cost_line"],) = ax_cost.plot([], [], color=CURVE_C, lw=2.0)
    (art["cost_dot"],) = ax_cost.plot([], [], "o", color=CURVE_C, ms=6)
    ax_cost.set_xlabel("iteration")
    ax_cost.set_ylabel("log loss")
    ax_cost.set_title("Log loss - the cost being driven down", fontsize=10)
    ax_cost.grid(alpha=0.25)
    ax_cost.set_xlim(0, max(len(hist) - 1, 1))

    # ---- Panel 3: parameters -------------------------------------------
    W = np.array(hist.w)
    art["par_lines"] = []
    for j, fname in enumerate(data.feature_names):
        colour = SERIES[j % len(SERIES)]
        (ln,) = ax_par.plot([], [], color=colour, lw=1.9, label=f"w: {fname}")
        ax_par.axhline(best_w[j], color=colour, ls=":", lw=1.1, alpha=0.6)
        art["par_lines"].append(ln)
    (art["b_line"],) = ax_par.plot([], [], color="#555555", lw=1.9,
                                   label="b: intercept")
    ax_par.axhline(best_b, color="#555555", ls=":", lw=1.1, alpha=0.6)
    allvals = np.concatenate([W.ravel(), np.array(hist.b), best_w, [best_b]])
    allvals = allvals[np.isfinite(allvals)]
    lo, hi = float(allvals.min()), float(allvals.max())
    span = hi - lo or 1.0
    ax_par.set_ylim(lo - 0.12 * span, hi + 0.42 * span)
    ax_par.set_xlim(0, max(len(hist) - 1, 1))
    ax_par.set_xlabel("iteration")
    ax_par.set_ylabel("value (working units)")
    ax_par.set_title("Parameters, against where they finish (dotted)", fontsize=10)
    ax_par.grid(alpha=0.25)
    ax_par.legend(fontsize=8, ncol=min(3, k + 1), loc="upper center",
                  framealpha=0.9)

    # ---- Panel 4: accuracy ---------------------------------------------
    majority = max(float(np.mean(data.y >= 0.5)), float(np.mean(data.y < 0.5)))
    ax_acc.plot(np.array(hist.accuracy) * 100, color="#cccccc", lw=1.2)
    (art["acc_line"],) = ax_acc.plot([], [], color="#1b998b", lw=2.0)
    (art["acc_dot"],) = ax_acc.plot([], [], "o", color="#1b998b", ms=6)
    ax_acc.axhline(majority * 100, color="#b5179e", ls="--", lw=1.3,
                   label=f"always guessing the commoner class ({majority:.0%})")
    ax_acc.set_xlim(0, max(len(hist) - 1, 1))
    ax_acc.set_ylim(0, 103)
    ax_acc.set_xlabel("iteration")
    ax_acc.set_ylabel("accuracy (%)")
    ax_acc.set_title("Accuracy - and the score to beat", fontsize=10)
    ax_acc.grid(alpha=0.25)
    ax_acc.legend(fontsize=8, loc="lower right", framealpha=0.9)

    return fig, art


def run(args: argparse.Namespace) -> None:
    data = load_csv(args.file, args.xcols, args.ycol)

    scaler = Scaler.fit(data.X, args.scale == "on")
    Xs = scaler.forward(data.X)

    hist = gradient_descent(Xs, data.y, lr=args.lr, iters=args.iters,
                            threshold=args.threshold)
    final_w, final_b = scaler.to_real(hist.w[-1], hist.b[-1])

    def equation(w: np.ndarray, b: float) -> str:
        terms = " ".join(
            f"{'+' if wi >= 0 else '-'} {abs(wi):.4f}*{name}"
            for wi, name in zip(w, data.feature_names)
        ).lstrip("+ ")
        return f"z = {terms} {'+' if b >= 0 else '-'} {abs(b):.4f}"

    p_final = sigmoid(data.X @ final_w + final_b)
    tp, fp, tn, fn = confusion(data.y, p_final >= args.threshold)

    print(f"dataset .......... {data.name}  ({len(data.y)} rows)")
    print(f"features ......... {', '.join(data.feature_names)}")
    print(f"label ............ {data.target_name}  "
          f"(0 = {data.class_names[0]}, 1 = {data.class_names[1]})")
    print(f"feature scaling .. {'on' if scaler.active else 'off'}")
    print(f"learning rate .... {args.lr}")
    print(f"iterations ....... {len(hist) - 1}  ({hist.stop_reason})")
    print(f"final fit ........ {equation(final_w, final_b)}")
    print(f"                   P({data.class_names[1]}) = 1 / (1 + e^-z)")
    print(f"log loss ......... {hist.cost[-1]:.4f}")
    print(f"accuracy ......... {hist.accuracy[-1]:.1%}  "
          f"(TP {tp}, FP {fp}, TN {tn}, FN {fn})")
    if tp + fn:
        print(f"recall ........... {tp / (tp + fn):.1%}  "
              f"of actual '{data.class_names[1]}' rows found")
    if tp + fp:
        print(f"precision ........ {tp / (tp + fp):.1%}  "
              f"of '{data.class_names[1]}' predictions were right")

    fig, art = build_figure(data, hist, scaler, hist.w[-1], hist.b[-1],
                            args.threshold)

    total = len(hist)
    step = max(1, total // args.frames)
    frames = list(range(0, total, step))
    if frames[-1] != total - 1:
        frames.append(total - 1)
    frames += [total - 1] * int(args.hold)

    state = {"paused": False}
    neg, pos = data.y < 0.5, data.y >= 0.5

    def draw(idx: int):
        i = frames[idx]
        w, b = scaler.to_real(hist.w[i], hist.b[i])
        p = sigmoid(data.X @ w + b)
        pred = p >= args.threshold
        tp, fp, tn, fn = confusion(data.y, pred)

        if art["mode"] == "curve":
            art["curve"].set_data(art["curve_x"],
                                  sigmoid(w[0] * art["curve_x"] + b))
            if abs(w[0]) > 1e-9:
                # z = 0 is where the predicted probability crosses the threshold
                cut = (np.log(args.threshold / (1 - args.threshold)) - b) / w[0]
                art["boundary"].set_data([cut, cut], [-0.12, 1.12])
            else:
                art["boundary"].set_data([], [])

        elif art["mode"] == "field":
            if art["field"] is not None:
                art["field"].remove()
            if art["boundary"] is not None:
                art["boundary"].remove()
            Z = sigmoid(w[0] * art["G1"] + w[1] * art["G2"] + b)
            art["field"] = art["ax_main"].contourf(
                art["G1"], art["G2"], Z, levels=np.linspace(0, 1, 21),
                cmap=PROB_CMAP, alpha=0.55, zorder=1,
            )
            art["boundary"] = art["ax_main"].contour(
                art["G1"], art["G2"], Z, levels=[args.threshold],
                colors=[CURVE_C], linewidths=2.4, zorder=2,
            )

        else:
            art["strip_neg"].set_data(p[neg], 0 + art["jitter_neg"])
            art["strip_pos"].set_data(p[pos], 1 + art["jitter_pos"])

        lines = "\n".join(
            f"w {name[:13]:<13} = {wi:>11.4f}"
            for name, wi in zip(data.feature_names, w)
        )
        art["readout"].set_text(
            f"iteration {i:>5d} / {len(hist) - 1}\n"
            f"{lines}\n"
            f"b intercept   = {b:>11.4f}\n"
            f"log loss      = {hist.cost[i]:>11.4f}\n"
            f"accuracy      = {hist.accuracy[i]:>10.1%}\n"
            f"TP {tp:<4d} FP {fp:<4d} TN {tn:<4d} FN {fn}"
        )

        art["cost_line"].set_data(range(i + 1), hist.cost[: i + 1])
        art["cost_dot"].set_data([i], [hist.cost[i]])
        W = np.array(hist.w[: i + 1])
        for j, ln in enumerate(art["par_lines"]):
            ln.set_data(range(i + 1), W[:, j])
        art["b_line"].set_data(range(i + 1), hist.b[: i + 1])
        acc = np.array(hist.accuracy[: i + 1]) * 100
        art["acc_line"].set_data(range(i + 1), acc)
        art["acc_dot"].set_data([i], [acc[-1]])

        if i == len(hist) - 1:
            art["suptitle"].set_text(f"{art['title']}   |   {hist.stop_reason}")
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
        description="Animate logistic regression learning by gradient descent.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV with feature columns and a two-class label")
    p.add_argument("--xcols", nargs="+",
                   help="feature column names (default: all numeric but the last)")
    p.add_argument("--ycol", help="label column name (default: the last column)")
    p.add_argument("--lr", type=float, default=0.5, help="learning rate")
    p.add_argument("--iters", type=int, default=600, help="maximum iterations")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="probability above which a row is called positive")
    p.add_argument("--scale", choices=["on", "off"], default="on",
                   help="standardise the features before fitting")
    p.add_argument("--frames", type=int, default=140,
                   help="how many iterations to animate")
    p.add_argument("--interval", type=int, default=70,
                   help="milliseconds between frames")
    p.add_argument("--hold", type=int, default=25,
                   help="extra frames held on the final fit")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to fit.gif or fit.mp4 instead of showing")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
