"""
Animated visualisation of linear regression trained by gradient descent.

Watch the line move, the cost fall, and the parameters walk downhill across the
cost surface - all driven by one dataset loaded from a CSV file.

Usage
-----
    python linear_regression_viz.py data/01_clean_linear.csv
    python linear_regression_viz.py data/05_outliers.csv --lr 0.05 --iters 400
    python linear_regression_viz.py data/08_house_prices.csv --save fit.gif

Keyboard (while the window is open)
-----------------------------------
    space   pause / resume
    r       restart the animation from iteration 0

CSV format: two numeric columns with a header row, e.g.

    x,y
    1.0,4.2
    2.0,6.9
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

# --------------------------------------------------------------------------
# Loading data
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    xlabel: str
    ylabel: str
    name: str


def load_csv(path: str, xcol: str | None = None, ycol: str | None = None) -> Dataset:
    """Read a CSV and pull out two numeric columns as x and y."""
    frame = pd.read_csv(path)
    numeric = frame.select_dtypes(include="number")

    if xcol is not None and ycol is not None:
        missing = [c for c in (xcol, ycol) if c not in frame.columns]
        if missing:
            raise SystemExit(
                f"Column(s) {missing} not found in {path}. "
                f"Available: {list(frame.columns)}"
            )
        xname, yname = xcol, ycol
    else:
        if numeric.shape[1] < 2:
            raise SystemExit(
                f"{path} needs at least two numeric columns; found "
                f"{list(numeric.columns)}"
            )
        xname, yname = numeric.columns[0], numeric.columns[1]

    pair = frame[[xname, yname]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 2:
        raise SystemExit(f"{path} has fewer than 2 usable rows.")

    return Dataset(
        x=pair[xname].to_numpy(dtype=float),
        y=pair[yname].to_numpy(dtype=float),
        xlabel=str(xname),
        ylabel=str(yname),
        name=os.path.basename(path),
    )


# --------------------------------------------------------------------------
# The model: y_hat = w * x + b, trained by batch gradient descent on MSE
# --------------------------------------------------------------------------


@dataclass
class History:
    """Everything recorded during training, one entry per iteration."""

    w: list[float] = field(default_factory=list)
    b: list[float] = field(default_factory=list)
    cost: list[float] = field(default_factory=list)
    grad_w: list[float] = field(default_factory=list)
    grad_b: list[float] = field(default_factory=list)
    stop_reason: str = "ran out of iterations"

    def __len__(self) -> int:
        return len(self.cost)


def mse(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    """Mean squared error - the cost the algorithm is trying to minimise."""
    residuals = (w * x + b) - y
    return float(np.mean(residuals ** 2))


def gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    lr: float,
    iters: int,
    w0: float = 0.0,
    b0: float = 0.0,
    tol: float = 1e-9,
) -> History:
    """Fit w and b by repeatedly stepping downhill on the MSE surface.

    Stops early when a step stops moving the parameters (converged) or when the
    cost runs away from where it started (diverged).
    """
    n = len(x)
    w, b = float(w0), float(b0)
    hist = History()

    for i in range(iters + 1):
        error = (w * x + b) - y
        cost = float(np.mean(error ** 2))

        # d(MSE)/dw and d(MSE)/db
        gw = float(2.0 / n * np.dot(error, x))
        gb = float(2.0 / n * np.sum(error))

        hist.w.append(w)
        hist.b.append(b)
        hist.cost.append(cost)
        hist.grad_w.append(gw)
        hist.grad_b.append(gb)

        # Diverging: the cost has climbed far above where it started. Comparing
        # against the first cost keeps this test independent of the units.
        if not np.isfinite(cost) or cost > 1e3 * max(hist.cost[0], 1e-12):
            hist.stop_reason = "diverged - the learning rate is too high"
            break

        # Converged: the next step would barely move either parameter. Testing
        # the step rather than the cost avoids mistaking a steady oscillation
        # (which repeats the same cost forever) for a settled answer.
        step = max(abs(lr * gw), abs(lr * gb))
        if i > 0 and step < tol * max(1.0, abs(w), abs(b)):
            hist.stop_reason = "converged - the parameters stopped moving"
            break

        if i == iters:
            hist.stop_reason = "stopped at the iteration limit"
            break

        w -= lr * gw
        b -= lr * gb

    return hist


def normal_equation(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The exact least-squares answer, for comparison with the descent path."""
    design = np.column_stack([x, np.ones_like(x)])
    w, b = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(w), float(b)


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


@dataclass
class Scaler:
    """Standardises x so gradient descent behaves whatever the units are.

    Only x is rescaled. y is left alone, so the intercept and the cost stay in
    the data's own units and you can watch both parameters move for real.
    """

    mx: float = 0.0
    sx: float = 1.0
    active: bool = False

    @classmethod
    def fit(cls, x: np.ndarray, active: bool) -> "Scaler":
        if not active:
            return cls(active=False)
        return cls(float(np.mean(x)), float(np.std(x)) or 1.0, True)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mx) / self.sx

    def to_real(self, w: float, b: float) -> tuple[float, float]:
        """Convert parameters in working space back to the data's own units."""
        if not self.active:
            return w, b
        slope = w / self.sx
        return slope, b - slope * self.mx


# --------------------------------------------------------------------------
# The animation
# --------------------------------------------------------------------------

LINE_C = "#d1495b"      # the current fitted line
BEST_C = "#2a9d8f"      # the exact least-squares answer
PT_C = "#2b3a67"        # data points
RES_C = "#f4a261"       # residuals


def build_figure(
    data: Dataset,
    hist: History,
    scaler: Scaler,
    xs: np.ndarray,
    ys: np.ndarray,
    best_ws: float,
    best_bs: float,
    lr: float,
):
    fig = plt.figure(figsize=(14, 8))
    fig.canvas.manager.set_window_title(f"Linear regression - {data.name}")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.3, wspace=0.22)

    ax_fit = fig.add_subplot(grid[:, 0])
    ax_cost = fig.add_subplot(grid[0, 1])
    ax_surf = fig.add_subplot(grid[1, 1])

    # ---- Panel 1: the data and the line being fitted -------------------
    ax_fit.scatter(data.x, data.y, s=34, color=PT_C, alpha=0.75,
                   edgecolor="white", linewidth=0.5, zorder=3, label="data")

    pad = 0.05 * (data.x.max() - data.x.min() or 1.0)
    line_x = np.array([data.x.min() - pad, data.x.max() + pad])

    best_w, best_b = scaler.to_real(best_ws, best_bs)
    ax_fit.plot(line_x, best_w * line_x + best_b, "--", color=BEST_C, lw=1.8,
                alpha=0.9, zorder=4, label="exact least-squares answer")

    (fit_line,) = ax_fit.plot([], [], "-", color=LINE_C, lw=2.8, zorder=5,
                              label="current fit")
    residuals = [
        ax_fit.plot([], [], "-", color=RES_C, lw=1.0, alpha=0.65, zorder=2)[0]
        for _ in data.x
    ]

    ax_fit.set_xlabel(data.xlabel)
    ax_fit.set_ylabel(data.ylabel)
    ax_fit.set_title(f"{data.name}  -  {len(data.x)} points", fontsize=11)
    ax_fit.grid(alpha=0.25)
    ax_fit.legend(loc="best", fontsize=9, framealpha=0.9)
    ax_fit.set_xlim(line_x[0], line_x[1])
    ymargin = 0.12 * (data.y.max() - data.y.min() or 1.0)
    ax_fit.set_ylim(data.y.min() - ymargin, data.y.max() + ymargin)

    readout = ax_fit.text(
        0.015, 0.985, "", transform=ax_fit.transAxes, va="top", ha="left",
        fontsize=10.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#bbbbbb", alpha=0.92),
    )

    # ---- Panel 2: cost against iteration -------------------------------
    costs = np.array(hist.cost)
    ax_cost.plot(costs, color="#cccccc", lw=1.2)          # the whole journey
    (cost_line,) = ax_cost.plot([], [], color=LINE_C, lw=2.0)
    (cost_dot,) = ax_cost.plot([], [], "o", color=LINE_C, ms=7)
    finite = costs[np.isfinite(costs)]
    if finite.size and finite.max() / max(finite.min(), 1e-12) > 50:
        ax_cost.set_yscale("log")
    ax_cost.set_xlabel("iteration")
    ax_cost.set_ylabel("cost (MSE)")
    ax_cost.set_title("Cost is what gradient descent drives down", fontsize=10)
    ax_cost.grid(alpha=0.25)
    ax_cost.set_xlim(0, max(len(hist) - 1, 1))

    # ---- Panel 3: the cost surface and the path across it --------------
    ws, bs = np.array(hist.w), np.array(hist.b)
    w_lo, w_hi = min(ws.min(), best_ws), max(ws.max(), best_ws)
    b_lo, b_hi = min(bs.min(), best_bs), max(bs.max(), best_bs)
    wpad = 0.35 * (w_hi - w_lo) or 1.0
    bpad = 0.35 * (b_hi - b_lo) or 1.0
    wg = np.linspace(w_lo - wpad, w_hi + wpad, 120)
    bg = np.linspace(b_lo - bpad, b_hi + bpad, 120)
    WG, BG = np.meshgrid(wg, bg)
    pred = WG[..., None] * xs[None, None, :] + BG[..., None]
    ZG = np.mean((pred - ys[None, None, :]) ** 2, axis=2)

    levels = np.logspace(np.log10(max(ZG.min(), 1e-6)), np.log10(ZG.max()), 25)
    ax_surf.contourf(WG, BG, ZG, levels=levels, cmap="viridis", alpha=0.85)
    ax_surf.contour(WG, BG, ZG, levels=levels, colors="white",
                    linewidths=0.4, alpha=0.4)
    ax_surf.plot(best_ws, best_bs, "*", color=BEST_C, ms=18,
                 markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    (path_line,) = ax_surf.plot([], [], "-", color=LINE_C, lw=1.8, zorder=4)
    (path_dot,) = ax_surf.plot([], [], "o", color=LINE_C, ms=8,
                               markeredgecolor="white", zorder=6)
    unit = f"per sd of {data.xlabel}" if scaler.active else f"per {data.xlabel}"
    ax_surf.set_xlabel(f"slope w  ({unit})")
    ax_surf.set_ylabel(f"intercept b  ({data.ylabel})")
    ax_surf.set_title("Walking downhill on the cost surface", fontsize=10)

    return fig, dict(
        fit_line=fit_line, residuals=residuals, readout=readout,
        cost_line=cost_line, cost_dot=cost_dot,
        path_line=path_line, path_dot=path_dot,
        line_x=line_x, ax_fit=ax_fit,
    )


def run(args: argparse.Namespace) -> None:
    data = load_csv(args.file, args.xcol, args.ycol)

    scaler = Scaler.fit(data.x, args.scale == "on")
    xs, ys = scaler.forward(data.x), data.y

    hist = gradient_descent(xs, ys, lr=args.lr, iters=args.iters,
                            w0=args.w0, b0=args.b0)
    best_ws, best_bs = normal_equation(xs, ys)
    best_w, best_b = scaler.to_real(best_ws, best_bs)

    print(f"dataset .......... {data.name}  ({len(data.x)} rows)")
    print(f"feature scaling .. {'on' if scaler.active else 'off'}")
    print(f"learning rate .... {args.lr}")
    print(f"iterations ....... {len(hist) - 1}  ({hist.stop_reason})")
    print(f"final fit ........ {data.ylabel} = {scaler.to_real(hist.w[-1], hist.b[-1])[0]:.4f}"
          f" * {data.xlabel} + {scaler.to_real(hist.w[-1], hist.b[-1])[1]:.4f}")
    print(f"exact answer ..... {data.ylabel} = {best_w:.4f} * {data.xlabel} + {best_b:.4f}")

    fig, art = build_figure(data, hist, scaler, xs, ys, best_ws, best_bs, args.lr)

    # Pick which iterations become frames, so long runs stay watchable.
    total = len(hist)
    step = max(1, total // args.frames)
    frames = list(range(0, total, step))
    if frames[-1] != total - 1:
        frames.append(total - 1)
    frames += [total - 1] * int(args.hold)   # pause on the finished fit

    state = {"paused": False}

    def draw(idx: int):
        i = frames[idx]
        w_s, b_s = hist.w[i], hist.b[i]
        w, b = scaler.to_real(w_s, b_s)

        art["fit_line"].set_data(art["line_x"], w * art["line_x"] + b)

        if args.residuals:
            yhat = w * data.x + b
            for seg, xi, yi, yh in zip(art["residuals"], data.x, data.y, yhat):
                seg.set_data([xi, xi], [yi, yh])

        cost_real = float(np.mean((w * data.x + b - data.y) ** 2))
        art["readout"].set_text(
            f"iteration   {i:>5d} / {len(hist) - 1}\n"
            f"slope  w  = {w:>12.4f}\n"
            f"intercept = {b:>12.4f}\n"
            f"cost MSE  = {cost_real:>12.4g}\n"
            f"grad w    = {hist.grad_w[i]:>12.4g}\n"
            f"grad b    = {hist.grad_b[i]:>12.4g}"
        )

        art["cost_line"].set_data(range(i + 1), hist.cost[: i + 1])
        art["cost_dot"].set_data([i], [hist.cost[i]])
        art["path_line"].set_data(hist.w[: i + 1], hist.b[: i + 1])
        art["path_dot"].set_data([w_s], [b_s])

        if i == len(hist) - 1:
            art["ax_fit"].set_title(
                f"{data.name}  -  {len(data.x)} points   |   {hist.stop_reason}",
                fontsize=11,
            )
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
        description="Animate linear regression learning by gradient descent.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV file with two numeric columns")
    p.add_argument("--xcol", help="name of the x column (default: first numeric)")
    p.add_argument("--ycol", help="name of the y column (default: second numeric)")
    p.add_argument("--lr", type=float, default=0.05, help="learning rate")
    p.add_argument("--iters", type=int, default=300, help="maximum iterations")
    p.add_argument("--w0", type=float, default=0.0, help="starting slope")
    p.add_argument("--b0", type=float, default=0.0, help="starting intercept")
    p.add_argument("--scale", choices=["on", "off"], default="on",
                   help="standardise x and y before fitting; turn off to show "
                        "how raw units make the learning rate hard to choose")
    p.add_argument("--frames", type=int, default=160,
                   help="how many iterations to animate")
    p.add_argument("--interval", type=int, default=60,
                   help="milliseconds between frames")
    p.add_argument("--hold", type=int, default=25,
                   help="extra frames held on the final fit")
    p.add_argument("--no-residuals", dest="residuals", action="store_false",
                   help="hide the vertical error bars")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to fit.gif or fit.mp4 instead of showing")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
