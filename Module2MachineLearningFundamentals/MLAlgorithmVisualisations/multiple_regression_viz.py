"""
Animated visualisation of multiple linear regression by gradient descent.

The companion to linear_regression_viz.py. Here the model has several input
features instead of one:

    y_hat = w1*x1 + w2*x2 + ... + b

With exactly two features that is a plane in three dimensions, and you can
watch it tilt into place. With more than two there is nothing to draw, so the
plane panel is replaced by predicted-against-actual - which is how you judge a
multi-feature fit in practice anyway.

Usage
-----
    python multiple_regression_viz.py data/multi/m01_clean_plane.csv
    python multiple_regression_viz.py data/multi/m05_different_scales.csv --lr 0.1
    python multiple_regression_viz.py data/multi/m07_three_features.csv

Keyboard (while the window is open)
-----------------------------------
    space   pause / resume
    r       restart the animation from iteration 0

CSV format: a header row, then numeric columns. By default every numeric column
except the last is treated as a feature and the last one as the target.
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

# --------------------------------------------------------------------------
# Loading data
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    X: np.ndarray            # shape (n_rows, n_features)
    y: np.ndarray            # shape (n_rows,)
    feature_names: list[str]
    target_name: str
    name: str

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


def load_csv(path: str, xcols: list[str] | None, ycol: str | None) -> Dataset:
    """Read a CSV into a feature matrix X and a target vector y."""
    frame = pd.read_csv(path)
    numeric = frame.select_dtypes(include="number")

    if numeric.shape[1] < 3:
        raise SystemExit(
            f"{path} has {numeric.shape[1]} numeric column(s); multiple "
            "regression needs at least two features plus a target. "
            "For a single feature use linear_regression_viz.py."
        )

    target = ycol if ycol else str(numeric.columns[-1])
    if xcols:
        features = list(xcols)
    else:
        features = [c for c in numeric.columns if c != target]

    missing = [c for c in features + [target] if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"Column(s) {missing} not found in {path}. "
            f"Available: {list(frame.columns)}"
        )
    if target in features:
        raise SystemExit(f"'{target}' is both a feature and the target.")

    block = (frame[features + [target]]
             .apply(pd.to_numeric, errors="coerce")
             .dropna())
    if len(block) < len(features) + 1:
        raise SystemExit(f"{path} has too few usable rows for {len(features)} features.")

    return Dataset(
        X=block[features].to_numpy(dtype=float),
        y=block[target].to_numpy(dtype=float),
        feature_names=features,
        target_name=target,
        name=os.path.basename(path),
    )


# --------------------------------------------------------------------------
# The model: y_hat = X @ w + b, trained by batch gradient descent on MSE
# --------------------------------------------------------------------------


@dataclass
class History:
    """Everything recorded during training, one entry per iteration."""

    w: list[np.ndarray] = field(default_factory=list)
    b: list[float] = field(default_factory=list)
    cost: list[float] = field(default_factory=list)
    grad_w: list[np.ndarray] = field(default_factory=list)
    grad_b: list[float] = field(default_factory=list)
    stop_reason: str = "ran out of iterations"

    def __len__(self) -> int:
        return len(self.cost)


def mse(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """Mean squared error - the cost the algorithm is trying to minimise."""
    return float(np.mean((X @ w + b - y) ** 2))


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float,
    iters: int,
    tol: float = 1e-9,
) -> History:
    """Fit the weight vector w and the intercept b by stepping downhill.

    Identical in shape to the single-feature version - the only change is that
    w is now a vector and the slope gradient is a matrix product.
    """
    n, k = X.shape
    w = np.zeros(k)
    b = 0.0
    hist = History()

    for i in range(iters + 1):
        error = X @ w + b - y
        cost = float(np.mean(error ** 2))

        # d(MSE)/dw_j for every feature at once, and d(MSE)/db
        gw = 2.0 / n * (X.T @ error)
        gb = float(2.0 / n * np.sum(error))

        hist.w.append(w.copy())
        hist.b.append(b)
        hist.cost.append(cost)
        hist.grad_w.append(gw.copy())
        hist.grad_b.append(gb)

        # Diverging: the cost has climbed far above where it started.
        if not np.isfinite(cost) or cost > 1e3 * max(hist.cost[0], 1e-12):
            hist.stop_reason = "diverged - the learning rate is too high"
            break

        # Converged: the next step would barely move any parameter.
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


def normal_equation(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """The exact least-squares answer, for comparison with the descent path."""
    design = np.column_stack([X, np.ones(len(X))])
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    return solution[:-1], float(solution[-1])


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


@dataclass
class Scaler:
    """Standardises each feature column. The target is left in its own units.

    Without this, features on different scales (floor area in the hundreds,
    bedrooms in single digits) pull the cost surface into a narrow valley and
    no single learning rate suits both.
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

    def to_real(self, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
        """Convert parameters in working space back to the data's own units."""
        if not self.active:
            return np.asarray(w), float(b)
        weights = np.asarray(w) / self.sd
        return weights, float(b - float(weights @ self.mean))


# --------------------------------------------------------------------------
# The animation
# --------------------------------------------------------------------------

FIT_C = "#d1495b"       # the current fit
BEST_C = "#2a9d8f"      # the exact least-squares answer
PT_C = "#2b3a67"        # data points
RES_C = "#f4a261"       # residuals
SERIES = ["#d1495b", "#3d6cb9", "#8f4fbf", "#d98324", "#1b998b", "#b5179e"]


def build_figure(data: Dataset, hist: History, scaler: Scaler,
                 best_w: np.ndarray, best_b: float, show_plane: bool):
    fig = plt.figure(figsize=(15, 8.5))
    fig.canvas.manager.set_window_title(f"Multiple regression - {data.name}")
    # With a plane on the left there is room for three small panels beside it.
    # Without one the left panel IS predicted-against-actual, so only two.
    rows = 3 if show_plane else 2
    grid = fig.add_gridspec(rows, 2, width_ratios=[1.3, 1],
                            hspace=0.45, wspace=0.2)

    ax_main = fig.add_subplot(grid[:, 0], projection="3d" if show_plane else None)
    ax_cost = fig.add_subplot(grid[0, 1])
    ax_par = fig.add_subplot(grid[1, 1])
    ax_pred = fig.add_subplot(grid[2, 1]) if show_plane else None

    art: dict = {}

    # ---- Panel 1: the plane tilting into place (two features only) -----
    if show_plane:
        x1, x2 = data.X[:, 0], data.X[:, 1]
        ax_main.scatter(x1, x2, data.y, s=26, color=PT_C, alpha=0.85,
                        edgecolor="white", linewidth=0.4, depthshade=False)
        art["stems"] = [
            ax_main.plot([], [], [], "-", color=RES_C, lw=0.9, alpha=0.7)[0]
            for _ in range(len(data.y))
        ]
        g1 = np.linspace(x1.min(), x1.max(), 14)
        g2 = np.linspace(x2.min(), x2.max(), 14)
        art["G1"], art["G2"] = np.meshgrid(g1, g2)
        art["surface"] = None
        ax_main.set_xlabel(data.feature_names[0], labelpad=8)
        ax_main.set_ylabel(data.feature_names[1], labelpad=8)
        ax_main.set_zlabel(data.target_name, labelpad=10)
        pad = 0.1 * (data.y.max() - data.y.min() or 1.0)
        ax_main.set_zlim(data.y.min() - pad, data.y.max() + pad)
        ax_main.view_init(elev=22, azim=-60)
        art["readout"] = ax_main.text2D(
            0.0, 1.0, "", transform=ax_main.transAxes, va="top", ha="left",
            fontsize=10, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.92),
        )
    else:
        # Too many features to draw. Show how far the fit has to travel instead.
        lo, hi = float(data.y.min()), float(data.y.max())
        pad = 0.08 * (hi - lo or 1.0)
        ax_main.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--",
                     color=BEST_C, lw=1.6, label="a perfect fit")
        (art["big_pred"],) = ax_main.plot([], [], "o", color=FIT_C, ms=6,
                                          alpha=0.65, markeredgecolor="white",
                                          markeredgewidth=0.4, label="current fit")
        ax_main.set_xlim(lo - pad, hi + pad)
        ax_main.set_ylim(lo - pad, hi + pad)
        ax_main.set_xlabel(f"actual {data.target_name}")
        ax_main.set_ylabel(f"predicted {data.target_name}")
        ax_main.grid(alpha=0.25)
        ax_main.legend(loc="lower right", fontsize=9)
        art["readout"] = ax_main.text(
            0.015, 0.985, "", transform=ax_main.transAxes, va="top", ha="left",
            fontsize=10, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.92),
        )

    title = f"{data.name}  -  {len(data.y)} rows, {data.n_features} features"
    art["suptitle"] = fig.suptitle(title, fontsize=12)
    art["ax_main"] = ax_main
    art["title"] = title

    # ---- Panel 2: cost against iteration -------------------------------
    costs = np.array(hist.cost)
    ax_cost.plot(costs, color="#cccccc", lw=1.2)
    (art["cost_line"],) = ax_cost.plot([], [], color=FIT_C, lw=2.0)
    (art["cost_dot"],) = ax_cost.plot([], [], "o", color=FIT_C, ms=6)
    finite = costs[np.isfinite(costs)]
    if finite.size and finite.max() / max(finite.min(), 1e-12) > 50:
        ax_cost.set_yscale("log")
    ax_cost.set_xlabel("iteration")
    ax_cost.set_ylabel("cost (MSE)")
    ax_cost.set_title("Cost falls as every weight is adjusted at once", fontsize=10)
    ax_cost.grid(alpha=0.25)
    ax_cost.set_xlim(0, max(len(hist) - 1, 1))

    # ---- Panel 3: every parameter converging ---------------------------
    # Shown in working units, where the weights are comparable with each other
    # (each one is "effect on the target per standard deviation of its feature").
    W = np.array(hist.w)
    art["par_lines"] = []
    for j, fname in enumerate(data.feature_names):
        colour = SERIES[j % len(SERIES)]
        (ln,) = ax_par.plot([], [], color=colour, lw=1.9, label=f"w: {fname}")
        ax_par.axhline(best_w[j], color=colour, ls=":", lw=1.1, alpha=0.65)
        art["par_lines"].append(ln)
    (art["b_line"],) = ax_par.plot([], [], color="#555555", lw=1.9,
                                   ls="-", label="b: intercept")
    ax_par.axhline(best_b, color="#555555", ls=":", lw=1.1, alpha=0.65)

    allvals = np.concatenate([W.ravel(), np.array(hist.b), best_w, [best_b]])
    allvals = allvals[np.isfinite(allvals)]
    lo, hi = float(allvals.min()), float(allvals.max())
    span = hi - lo or 1.0
    ax_par.set_ylim(lo - 0.12 * span, hi + 0.42 * span)
    ax_par.set_xlim(0, max(len(hist) - 1, 1))
    ax_par.set_xlabel("iteration")
    ax_par.set_ylabel("value (working units)")
    ax_par.set_title("Each parameter walking to its answer (dotted)", fontsize=10)
    ax_par.grid(alpha=0.25)
    ax_par.legend(fontsize=8, ncol=min(3, data.n_features + 1),
                  loc="upper center", framealpha=0.9)

    # ---- Panel 4: predicted against actual (only beside a plane) -------
    if ax_pred is None:
        return fig, art

    lo, hi = float(data.y.min()), float(data.y.max())
    pad = 0.08 * (hi - lo or 1.0)
    ax_pred.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--",
                 color=BEST_C, lw=1.5)
    (art["pred_dots"],) = ax_pred.plot([], [], "o", color=FIT_C, ms=4.5,
                                       alpha=0.6, markeredgecolor="none")
    ax_pred.set_xlim(lo - pad, hi + pad)
    ax_pred.set_ylim(lo - pad, hi + pad)
    ax_pred.set_xlabel(f"actual {data.target_name}")
    ax_pred.set_ylabel("predicted")
    ax_pred.set_title("Predicted against actual - the dashed line is perfect",
                      fontsize=10)
    ax_pred.grid(alpha=0.25)

    return fig, art


def run(args: argparse.Namespace) -> None:
    data = load_csv(args.file, args.xcols, args.ycol)

    scaler = Scaler.fit(data.X, args.scale == "on")
    Xs = scaler.forward(data.X)

    hist = gradient_descent(Xs, data.y, lr=args.lr, iters=args.iters)
    best_ws, best_bs = normal_equation(Xs, data.y)
    best_w, best_b = scaler.to_real(best_ws, best_bs)
    final_w, final_b = scaler.to_real(hist.w[-1], hist.b[-1])

    def equation(w: np.ndarray, b: float) -> str:
        terms = " ".join(
            f"{'+' if wi >= 0 else '-'} {abs(wi):.4f}*{name}"
            for wi, name in zip(w, data.feature_names)
        ).lstrip("+ ")
        return f"{data.target_name} = {terms} {'+' if b >= 0 else '-'} {abs(b):.4f}"

    print(f"dataset .......... {data.name}  ({len(data.y)} rows)")
    print(f"features ......... {', '.join(data.feature_names)}")
    print(f"target ........... {data.target_name}")
    print(f"feature scaling .. {'on' if scaler.active else 'off'}")
    print(f"learning rate .... {args.lr}")
    print(f"iterations ....... {len(hist) - 1}  ({hist.stop_reason})")
    print(f"final fit ........ {equation(final_w, final_b)}")
    print(f"exact answer ..... {equation(best_w, best_b)}")

    show_plane = data.n_features == 2 and not args.no_plane
    fig, art = build_figure(data, hist, scaler, best_ws, best_bs, show_plane)

    total = len(hist)
    step = max(1, total // args.frames)
    frames = list(range(0, total, step))
    if frames[-1] != total - 1:
        frames.append(total - 1)
    frames += [total - 1] * int(args.hold)

    state = {"paused": False}

    def draw(idx: int):
        i = frames[idx]
        w_s, b_s = hist.w[i], hist.b[i]
        w, b = scaler.to_real(w_s, b_s)
        yhat = data.X @ w + b
        cost_real = float(np.mean((yhat - data.y) ** 2))

        if show_plane:
            if art["surface"] is not None:
                art["surface"].remove()
            ZG = w[0] * art["G1"] + w[1] * art["G2"] + b
            art["surface"] = art["ax_main"].plot_surface(
                art["G1"], art["G2"], ZG, color=FIT_C, alpha=0.32,
                linewidth=0, antialiased=True, shade=False,
            )
            if args.residuals:
                for seg, xi1, xi2, yi, yh in zip(
                    art["stems"], data.X[:, 0], data.X[:, 1], data.y, yhat
                ):
                    seg.set_data([xi1, xi1], [xi2, xi2])
                    seg.set_3d_properties([yi, yh])
            if args.spin:
                art["ax_main"].view_init(elev=22, azim=-60 + args.spin * idx)
        else:
            art["big_pred"].set_data(data.y, yhat)

        lines = "\n".join(
            f"w {name[:14]:<14} = {wi:>12.4f}"
            for name, wi in zip(data.feature_names, w)
        )
        art["readout"].set_text(
            f"iteration {i:>5d} / {len(hist) - 1}\n"
            f"{lines}\n"
            f"b intercept    = {b:>12.4f}\n"
            f"cost MSE       = {cost_real:>12.4g}"
        )

        art["cost_line"].set_data(range(i + 1), hist.cost[: i + 1])
        art["cost_dot"].set_data([i], [hist.cost[i]])

        W = np.array(hist.w[: i + 1])
        for j, ln in enumerate(art["par_lines"]):
            ln.set_data(range(i + 1), W[:, j])
        art["b_line"].set_data(range(i + 1), hist.b[: i + 1])

        if "pred_dots" in art:
            art["pred_dots"].set_data(data.y, yhat)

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
        description="Animate multiple linear regression learning by gradient descent.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV with two or more feature columns and a target")
    p.add_argument("--xcols", nargs="+",
                   help="feature column names (default: all numeric but the last)")
    p.add_argument("--ycol", help="target column name (default: the last numeric)")
    p.add_argument("--lr", type=float, default=0.05, help="learning rate")
    p.add_argument("--iters", type=int, default=400, help="maximum iterations")
    p.add_argument("--scale", choices=["on", "off"], default="on",
                   help="standardise the features before fitting")
    p.add_argument("--frames", type=int, default=140,
                   help="how many iterations to animate")
    p.add_argument("--interval", type=int, default=70,
                   help="milliseconds between frames")
    p.add_argument("--hold", type=int, default=25,
                   help="extra frames held on the final fit")
    p.add_argument("--spin", type=float, default=0.25,
                   help="degrees to rotate the 3d view each frame (0 to keep still)")
    p.add_argument("--no-residuals", dest="residuals", action="store_false",
                   help="hide the vertical error bars")
    p.add_argument("--no-plane", action="store_true",
                   help="use predicted-against-actual even with two features")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to fit.gif or fit.mp4 instead of showing")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
