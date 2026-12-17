"""
Animated visualisation of a decision tree being grown, one split at a time.

The fifth in the set. Unlike the first four, nothing here descends a gradient:
the tree is built greedily. At every step it asks "of all the splits I could
make anywhere in this tree, which single one buys the most purity?" - takes it,
and asks again.

Watching that unfold makes two things obvious that are hard to say in words:
every cut is a straight line along one axis, and every cut is chosen for its
immediate payoff with no thought for what might follow.

Usage
-----
    python decision_tree_viz.py data/trees/t01_two_blobs.csv
    python decision_tree_viz.py data/trees/t03_diagonal.csv --max-splits 14
    python decision_tree_viz.py data/trees/t06_noisy_overlap.csv --max-splits 25

Keyboard (while the window is open)
-----------------------------------
    space   pause / resume
    r       restart the animation from the root

CSV format: a header row, numeric feature columns, and a final column holding
the class label.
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
from matplotlib.colors import ListedColormap, to_rgb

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
# Impurity
# --------------------------------------------------------------------------


def class_counts(y: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(y, minlength=n_classes).astype(float)


def impurity_of(counts: np.ndarray, criterion: str) -> float:
    """How mixed a group of labels is. Zero means every row is the same class."""
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    if criterion == "entropy":
        nz = p[p > 0]
        return float(-np.sum(nz * np.log2(nz)))
    return float(1.0 - np.sum(p ** 2))          # gini


# --------------------------------------------------------------------------
# The tree
# --------------------------------------------------------------------------


@dataclass(eq=False)        # identity comparison: these hold numpy arrays
class Node:
    rows: np.ndarray                    # indices into the training set
    depth: int
    counts: np.ndarray
    impurity: float
    bounds: tuple[float, float, float, float] | None = None   # 2 features only
    # Filled in if and when this node is split:
    feature: int | None = None
    threshold: float = 0.0
    gain: float = 0.0                   # weighted impurity removed, times n/N
    split_index: int | None = None      # which split of the whole run this was
    left: "Node | None" = None
    right: "Node | None" = None
    node_id: int = 0

    @property
    def n(self) -> int:
        return len(self.rows)

    @property
    def prediction(self) -> int:
        return int(self.counts.argmax())

    @property
    def purity(self) -> float:
        return float(self.counts.max() / max(self.counts.sum(), 1))

    def is_split_at(self, budget: int) -> bool:
        """True if this node has been split yet, given how many splits we allow."""
        return self.split_index is not None and self.split_index < budget


@dataclass
class BestSplit:
    gain: float = 0.0
    feature: int = -1
    threshold: float = 0.0
    left_rows: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    right_rows: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def find_split(X: np.ndarray, y: np.ndarray, node: Node, n_classes: int,
               criterion: str, min_leaf: int, max_candidates: int = 48) -> BestSplit:
    """The greedy step: the single best cut for this node, or nothing.

    "Best" means the largest drop in weighted impurity. Only one feature is
    considered at a time, and only a cut perpendicular to its axis - which is
    the whole reason tree boundaries come out as staircases.
    """
    best = BestSplit()
    rows = node.rows
    if node.n < 2 * min_leaf or node.impurity <= 0:
        return best

    for feature in range(X.shape[1]):
        values = X[rows, feature]
        order = np.argsort(values, kind="mergesort")
        sorted_vals = values[order]
        sorted_rows = rows[order]
        sorted_y = y[sorted_rows]

        # Candidate thresholds: midpoints between neighbouring distinct values.
        change = np.nonzero(np.diff(sorted_vals) > 0)[0]
        if change.size == 0:
            continue
        if change.size > max_candidates:
            pick = np.linspace(0, change.size - 1, max_candidates).astype(int)
            change = change[np.unique(pick)]

        # Running counts let every candidate be scored in one pass.
        left_counts = np.zeros(n_classes)
        total_counts = node.counts
        previous = -1
        for cut in change:
            for i in range(previous + 1, cut + 1):
                left_counts[sorted_y[i]] += 1
            previous = cut

            n_left = cut + 1
            n_right = node.n - n_left
            if n_left < min_leaf or n_right < min_leaf:
                continue

            right_counts = total_counts - left_counts
            weighted = (n_left * impurity_of(left_counts, criterion)
                        + n_right * impurity_of(right_counts, criterion)) / node.n
            gain = node.impurity - weighted
            if gain > best.gain + 1e-12:
                threshold = (sorted_vals[cut] + sorted_vals[cut + 1]) / 2.0
                best = BestSplit(gain, feature, threshold,
                                 sorted_rows[: cut + 1].copy(),
                                 sorted_rows[cut + 1:].copy())
    return best


def grow(X: np.ndarray, y: np.ndarray, n_classes: int, bounds, criterion: str,
         max_splits: int, max_depth: int, min_leaf: int, min_gain: float,
         order: str):
    """Build the tree, recording the order the splits were made in.

    With order="best" the most valuable split anywhere in the tree is taken
    first, so the animation shows the important structure appearing early.
    With order="depth" the tree is completed branch by branch, which is how
    the classic textbook description of CART reads.
    """
    counter = [0]

    def make(rows, depth, node_bounds):
        node = Node(rows=rows, depth=depth,
                    counts=class_counts(y[rows], n_classes),
                    impurity=impurity_of(class_counts(y[rows], n_classes), criterion),
                    bounds=node_bounds, node_id=counter[0])
        counter[0] += 1
        return node

    root = make(np.arange(len(y)), 0, bounds)
    frontier = [root]
    candidates = {id(root): find_split(X, y, root, n_classes, criterion, min_leaf)}
    splits_made = 0

    while splits_made < max_splits and frontier:
        choices = [nd for nd in frontier
                   if nd.depth < max_depth
                   and candidates[id(nd)].gain * nd.n / len(y) > min_gain]
        if not choices:
            break

        if order == "depth":
            # Deepest-leftmost first: completes one branch before starting another.
            node = min(choices, key=lambda nd: (nd.depth, nd.node_id))
        else:
            node = max(choices, key=lambda nd: candidates[id(nd)].gain * nd.n)

        split = candidates[id(node)]
        node.feature = split.feature
        node.threshold = split.threshold
        node.gain = split.gain * node.n / len(y)
        node.split_index = splits_made

        lb = rb = None
        if node.bounds is not None and split.feature in (0, 1):
            x0, x1, y0, y1 = node.bounds
            if split.feature == 0:
                lb = (x0, split.threshold, y0, y1)
                rb = (split.threshold, x1, y0, y1)
            else:
                lb = (x0, x1, y0, split.threshold)
                rb = (x0, x1, split.threshold, y1)
        elif node.bounds is not None:
            lb = rb = node.bounds

        node.left = make(split.left_rows, node.depth + 1, lb)
        node.right = make(split.right_rows, node.depth + 1, rb)

        frontier.remove(node)
        frontier += [node.left, node.right]
        for child in (node.left, node.right):
            candidates[id(child)] = find_split(X, y, child, n_classes,
                                               criterion, min_leaf)
        splits_made += 1

    return root, splits_made


def walk(root: Node, row: np.ndarray, budget: int) -> Node:
    """Follow one row down the tree, treating unsplit nodes as leaves."""
    node = root
    while node.is_split_at(budget):
        node = node.left if row[node.feature] <= node.threshold else node.right
    return node


def predict(root: Node, X: np.ndarray, budget: int) -> np.ndarray:
    return np.array([walk(root, row, budget).prediction for row in X])


def iter_nodes(root: Node, budget: int):
    """Every node visible at this budget, parents before children."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        if node.is_split_at(budget):
            stack += [node.right, node.left]


def weighted_impurity(root: Node, budget: int, total: int) -> float:
    return sum(nd.impurity * nd.n for nd in iter_nodes(root, budget)
               if not nd.is_split_at(budget)) / max(total, 1)


def importances(root: Node, budget: int, n_features: int) -> np.ndarray:
    out = np.zeros(n_features)
    for node in iter_nodes(root, budget):
        if node.is_split_at(budget):
            out[node.feature] += node.gain
    total = out.sum()
    return out / total if total > 0 else out


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

PALETTE = ["#3d6cb9", "#d1495b", "#1b998b", "#d98324",
           "#8f4fbf", "#2b3a67", "#b5179e", "#5c8a2e"]


def blend(colour: str, weight: float) -> tuple:
    """Fade a colour towards white; weight 1 keeps it, 0.5 washes it out."""
    r, g, b = to_rgb(colour)
    w = max(0.0, min(1.0, weight))
    return (r + (1 - r) * (1 - w), g + (1 - g) * (1 - w), b + (1 - b) * (1 - w))


def layout_tree(root: Node, budget: int) -> dict[int, tuple[float, float]]:
    """Give every visible node an (x, y): leaves spread out, parents centred."""
    positions: dict[int, tuple[float, float]] = {}
    cursor = [0.0]

    def place(node: Node) -> float:
        if not node.is_split_at(budget):
            x = cursor[0]
            cursor[0] += 1.0
        else:
            x = (place(node.left) + place(node.right)) / 2.0
        positions[node.node_id] = (x, -float(node.depth))
        return x

    place(root)
    return positions


def draw_tree(ax, root: Node, budget: int, data: Dataset, newest: int | None):
    ax.clear()
    ax.set_axis_off()
    positions = layout_tree(root, budget)
    nodes = list(iter_nodes(root, budget))
    depth = max(nd.depth for nd in nodes)
    width = max(x for x, _ in positions.values())

    # Edges first, so the boxes sit on top of them.
    for node in nodes:
        if node.is_split_at(budget):
            x0, y0 = positions[node.node_id]
            for child, side in ((node.left, "yes"), (node.right, "no")):
                x1, y1 = positions[child.node_id]
                ax.plot([x0, x1], [y0, y1], "-", color="#9aa3b0", lw=1.2, zorder=1)
                ax.text((x0 + x1) / 2 + (-0.06 if side == "yes" else 0.06),
                        (y0 + y1) / 2, side, fontsize=7, color="#6b7280",
                        ha="right" if side == "yes" else "left", va="center",
                        zorder=2)

    scale = max(1.0, width)
    for node in nodes:
        x, y = positions[node.node_id]
        colour = PALETTE[node.prediction % len(PALETTE)]
        face = blend(colour, 0.25 + 0.75 * (node.purity - 1 / data.n_classes)
                     / max(1e-9, 1 - 1 / data.n_classes))
        if node.is_split_at(budget):
            label = (f"{data.feature_names[node.feature][:12]}\n"
                     f"≤ {node.threshold:.2f}\nn={node.n}")
        else:
            label = (f"{data.class_names[node.prediction]}\n"
                     f"n={node.n}\n{node.purity:.0%} pure")
        is_new = newest is not None and node.node_id == newest
        ax.text(x, y, label, ha="center", va="center",
                fontsize=max(5.5, min(8.0, 34.0 / scale)), zorder=3,
                bbox=dict(boxstyle="round,pad=0.32", facecolor=face,
                          edgecolor="#111111" if is_new else "#8a8f98",
                          linewidth=2.0 if is_new else 0.8))

    ax.set_xlim(-0.8, width + 0.8)
    ax.set_ylim(-depth - 0.7, 0.7)


def build_figure(data: Dataset, root: Node, history: list[dict], n_splits: int,
                 train_rows: np.ndarray, test_rows: np.ndarray, criterion: str):
    fig = plt.figure(figsize=(15.5, 8.5))
    fig.canvas.manager.set_window_title(f"Decision tree - {data.name}")
    grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.15], hspace=0.55, wspace=0.16)

    ax_space = fig.add_subplot(grid[:2, 0])
    ax_curve = fig.add_subplot(grid[2, 0])
    ax_tree = fig.add_subplot(grid[:, 1])

    art: dict = {"ax_space": ax_space, "ax_tree": ax_tree, "mode": None}
    two_d = data.n_features == 2

    # ---- Panel 1: the feature space, or the importances -----------------
    if two_d:
        art["mode"] = "space"
        x, y = data.X[:, 0], data.X[:, 1]
        px = 0.06 * (x.max() - x.min() or 1.0)
        py = 0.06 * (y.max() - y.min() or 1.0)
        gx = np.linspace(x.min() - px, x.max() + px, 260)
        gy = np.linspace(y.min() - py, y.max() + py, 260)
        art["GX"], art["GY"] = np.meshgrid(gx, gy)
        art["grid_points"] = np.column_stack([art["GX"].ravel(),
                                              art["GY"].ravel()])
        art["regions"] = None
        art["cut_lines"] = []
        art["cmap"] = ListedColormap([blend(PALETTE[c % len(PALETTE)], 0.30)
                                      for c in range(data.n_classes)])
        for c in range(data.n_classes):
            tr = train_rows[data.y[train_rows] == c]
            te = test_rows[data.y[test_rows] == c]
            ax_space.scatter(data.X[tr, 0], data.X[tr, 1], s=30,
                             color=PALETTE[c % len(PALETTE)], zorder=4,
                             edgecolor="white", linewidth=0.4,
                             label=f"{data.target_name} = {data.class_names[c]}")
            ax_space.scatter(data.X[te, 0], data.X[te, 1], s=34, marker="o",
                             facecolor="none", zorder=3, linewidth=1.1,
                             edgecolor=PALETTE[c % len(PALETTE)], alpha=0.75)
        ax_space.set_xlim(gx[0], gx[-1])
        ax_space.set_ylim(gy[0], gy[-1])
        ax_space.set_xlabel(data.feature_names[0])
        ax_space.set_ylabel(data.feature_names[1])
        ax_space.legend(fontsize=8, loc="best", framealpha=0.9,
                        title="filled = train, hollow = test", title_fontsize=7.5)
    else:
        art["mode"] = "importance"
        art["imp_bars"] = ax_space.barh(
            range(data.n_features), [0] * data.n_features,
            color=[PALETTE[j % len(PALETTE)] for j in range(data.n_features)],
            edgecolor="white", linewidth=0.8,
        )
        ax_space.set_yticks(range(data.n_features),
                            [n[:18] for n in data.feature_names], fontsize=8)
        ax_space.invert_yaxis()
        ax_space.set_xlim(0, 1)
        ax_space.set_xlabel("share of the total purity gained")
        ax_space.set_title("Which features the tree actually used", fontsize=10)
        ax_space.grid(alpha=0.25, axis="x")

    # In the importance view the bars start at the left, so the readout goes
    # bottom-right where there is nothing to cover.
    anchor = (0.015, 0.985, "top", "left") if two_d else (0.985, 0.03, "bottom", "right")
    art["readout"] = ax_space.text(
        anchor[0], anchor[1], "", transform=ax_space.transAxes,
        va=anchor[2], ha=anchor[3],
        fontsize=9.5, family="monospace", zorder=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#bbbbbb", alpha=0.93),
    )
    art["phase_title"] = ax_space.set_title("", fontsize=11, pad=10) \
        if two_d else ax_space.set_title("Which features the tree actually used",
                                         fontsize=10)

    title = (f"{data.name}  -  {len(data.y)} rows, {data.n_features} features, "
             f"{data.n_classes} classes  |  {criterion}  |  "
             f"{len(train_rows)} train / {len(test_rows)} test")
    art["suptitle"] = fig.suptitle(title, fontsize=11.5)
    art["title"] = title

    # ---- Panel 2: train and test accuracy as the tree grows -------------
    steps = np.arange(n_splits + 1)
    train_acc = np.array([h["train"] for h in history]) * 100
    test_acc = np.array([h["test"] for h in history]) * 100
    ax_curve.plot(steps, train_acc, color="#cccccc", lw=1.1)
    ax_curve.plot(steps, test_acc, color="#eeeeee", lw=1.1)
    (art["train_line"],) = ax_curve.plot([], [], color="#3d6cb9", lw=2.0,
                                         label="train")
    (art["test_line"],) = ax_curve.plot([], [], color="#d1495b", lw=2.0,
                                        label="test (unseen)")
    (art["train_dot"],) = ax_curve.plot([], [], "o", color="#3d6cb9", ms=5)
    (art["test_dot"],) = ax_curve.plot([], [], "o", color="#d1495b", ms=5)
    if len(test_acc):
        peak = int(np.argmax(test_acc))
        ax_curve.axvline(peak, color="#1b998b", ls="--", lw=1.4,
                         label=f"best on test ({peak} splits)")
    ax_curve.set_xlim(0, max(n_splits, 1))
    ax_curve.set_ylim(min(40.0, float(min(train_acc.min(), test_acc.min())) - 5),
                      103)
    ax_curve.set_xlabel("splits made")
    ax_curve.set_ylabel("accuracy (%)")
    ax_curve.set_title("Train against test - where overfitting shows up",
                       fontsize=10)
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(fontsize=7.5, loc="lower right", ncol=3, framealpha=0.9)

    return fig, art


def run(args: argparse.Namespace) -> None:
    data = load_csv(args.file, args.xcols, args.ycol)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(data.y))
    n_test = int(round(args.test_frac * len(data.y)))
    test_rows = np.sort(order[:n_test])
    train_rows = np.sort(order[n_test:])
    if len(train_rows) < 4:
        raise SystemExit("Not enough training rows; lower --test-frac.")

    Xtr, ytr = data.X[train_rows], data.y[train_rows]
    bounds = None
    if data.n_features == 2:
        bounds = (data.X[:, 0].min() - 1e6, data.X[:, 0].max() + 1e6,
                  data.X[:, 1].min() - 1e6, data.X[:, 1].max() + 1e6)

    root, n_splits = grow(Xtr, ytr, data.n_classes, bounds, args.criterion,
                          args.max_splits, args.max_depth, args.min_leaf,
                          args.min_gain, args.order)

    history = []
    for budget in range(n_splits + 1):
        history.append({
            "train": float(np.mean(predict(root, Xtr, budget) == ytr)),
            "test": (float(np.mean(predict(root, data.X[test_rows], budget)
                                   == data.y[test_rows])) if n_test else float("nan")),
            "impurity": weighted_impurity(root, budget, len(ytr)),
            "leaves": sum(1 for nd in iter_nodes(root, budget)
                          if not nd.is_split_at(budget)),
            "depth": max(nd.depth for nd in iter_nodes(root, budget)),
            "importance": importances(root, budget, data.n_features),
        })

    best_budget = int(np.argmax([h["test"] for h in history])) if n_test else n_splits
    print(f"dataset .......... {data.name}  ({len(data.y)} rows)")
    print(f"features ......... {', '.join(data.feature_names)}")
    print(f"classes .......... {', '.join(data.class_names)}")
    print(f"split ............ {len(train_rows)} train / {len(test_rows)} test "
          f"(seed {args.seed})")
    print(f"criterion ........ {args.criterion}, growing {args.order}-first")
    print(f"splits made ...... {n_splits}  "
          f"(limit {args.max_splits}, max depth {args.max_depth}, "
          f"min leaf {args.min_leaf})")
    print(f"final tree ....... {history[-1]['leaves']} leaves, "
          f"depth {history[-1]['depth']}, "
          f"weighted {args.criterion} {history[-1]['impurity']:.4f}")
    print(f"accuracy ......... train {history[-1]['train']:.1%}, "
          f"test {history[-1]['test']:.1%}")
    if n_test:
        print(f"best on test ..... {history[best_budget]['test']:.1%} "
              f"after {best_budget} split(s); "
              f"train there was {history[best_budget]['train']:.1%}")
    if data.n_features > 2:
        print("importances:")
        for name, share in zip(data.feature_names, history[-1]["importance"]):
            print(f"  {name:<16} {share:6.1%}")

    fig, art = build_figure(data, root, history, n_splits,
                            train_rows, test_rows, args.criterion)

    frames = list(range(n_splits + 1)) + [n_splits] * int(args.hold)
    state = {"paused": False}
    # Which node was created by each split, so the newest can be highlighted.
    newest_by_budget = {0: None}
    for node in iter_nodes(root, n_splits + 1):
        if node.split_index is not None:
            newest_by_budget[node.split_index + 1] = node.node_id

    def draw(idx: int):
        budget = frames[idx]
        info = history[budget]

        if art["mode"] == "space":
            if art["regions"] is not None:
                art["regions"].remove()
            Z = predict(root, art["grid_points"], budget).reshape(art["GX"].shape)
            art["regions"] = art["ax_space"].pcolormesh(
                art["GX"], art["GY"], Z, cmap=art["cmap"],
                vmin=-0.5, vmax=data.n_classes - 0.5, shading="auto", zorder=1,
            )
            for line in art["cut_lines"]:
                line.remove()
            art["cut_lines"] = []
            for node in iter_nodes(root, budget):
                if not node.is_split_at(budget) or node.bounds is None:
                    continue
                x0, x1, y0, y1 = node.bounds
                ax = art["ax_space"]
                lo_x, hi_x = ax.get_xlim()
                lo_y, hi_y = ax.get_ylim()
                x0, x1 = max(x0, lo_x), min(x1, hi_x)
                y0, y1 = max(y0, lo_y), min(y1, hi_y)
                fresh = node.split_index == budget - 1
                style = dict(color="#111111", zorder=5,
                             lw=2.6 if fresh else 1.3,
                             alpha=1.0 if fresh else 0.75)
                if node.feature == 0:
                    art["cut_lines"] += ax.plot([node.threshold] * 2,
                                                [y0, y1], "-", **style)
                else:
                    art["cut_lines"] += ax.plot([x0, x1],
                                                [node.threshold] * 2, "-", **style)
            if budget == 0:
                art["phase_title"].set_text("The root: one region, no questions asked")
            else:
                node_id = newest_by_budget.get(budget)
                node = next(nd for nd in iter_nodes(root, n_splits + 1)
                            if nd.node_id == node_id)
                art["phase_title"].set_text(
                    f"Split {budget}: is {data.feature_names[node.feature]} "
                    f"≤ {node.threshold:.2f}?"
                )
        else:
            for bar, share in zip(art["imp_bars"], info["importance"]):
                bar.set_width(share)

        art["readout"].set_text(
            f"splits      {budget:>3d} / {n_splits}\n"
            f"leaves      {info['leaves']:>3d}\n"
            f"depth       {info['depth']:>3d}\n"
            f"{args.criterion:<11} {info['impurity']:>6.4f}\n"
            f"train acc   {info['train']:>6.1%}\n"
            f"test acc    {info['test']:>6.1%}"
        )

        xs = range(budget + 1)
        art["train_line"].set_data(xs, [h["train"] * 100 for h in history[:budget + 1]])
        art["test_line"].set_data(xs, [h["test"] * 100 for h in history[:budget + 1]])
        art["train_dot"].set_data([budget], [info["train"] * 100])
        art["test_dot"].set_data([budget], [info["test"] * 100])

        draw_tree(art["ax_tree"], root, budget, data, newest_by_budget.get(budget))
        art["ax_tree"].set_title(
            f"The tree so far - {info['leaves']} leaves, depth {info['depth']}",
            fontsize=10,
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
        description="Animate a decision tree growing one split at a time.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("file", help="CSV with feature columns and a class label")
    p.add_argument("--xcols", nargs="+", help="feature columns to use")
    p.add_argument("--ycol", help="label column (default: the last column)")
    p.add_argument("--criterion", choices=["gini", "entropy"], default="gini",
                   help="how impurity is measured")
    p.add_argument("--max-splits", type=int, default=12,
                   help="how many splits to make in total")
    p.add_argument("--max-depth", type=int, default=6, help="deepest allowed node")
    p.add_argument("--min-leaf", type=int, default=5,
                   help="fewest rows allowed in a leaf")
    p.add_argument("--min-gain", type=float, default=0.0,
                   help="smallest weighted impurity drop worth splitting for")
    p.add_argument("--order", choices=["best", "depth"], default="best",
                   help="take the best split anywhere first, or finish each branch")
    p.add_argument("--test-frac", type=float, default=0.3,
                   help="share of rows held back to test on")
    p.add_argument("--seed", type=int, default=0, help="controls the train/test split")
    p.add_argument("--interval", type=int, default=1100,
                   help="milliseconds per split")
    p.add_argument("--hold", type=int, default=4,
                   help="extra frames held on the finished tree")
    p.add_argument("--loop", action="store_true", help="replay continuously")
    p.add_argument("--save", help="write to tree.gif or tree.mp4 instead of showing")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
