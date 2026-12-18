"""
Launcher for the PCEI visualisation set.

A small desktop window that lists the seven visualisers, the datasets that go
with each one, and the options each one takes - then launches it. Every run
goes out as its own process, so you can leave one animation playing and start
another beside it.

The Teaching demos tab holds the worked examples from the README as one-click
buttons, with the point each one makes written underneath. That is the tab to
have open while teaching.

Run:
    python dashboard.py

Needs only the standard library plus whatever the visualisers already need.
"""

from __future__ import annotations

import glob
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import filedialog, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "output")

# --------------------------------------------------------------------------
# What there is to launch
# --------------------------------------------------------------------------


@dataclass
class Option:
    flag: str                     # e.g. "--lr"
    label: str
    kind: str                     # "float", "int", "choice" or "flag"
    default: object = None
    choices: tuple = ()
    hint: str = ""


@dataclass
class Viz:
    key: str
    title: str
    script: str
    blurb: str
    data_glob: str
    options: list[Option] = field(default_factory=list)
    extra: dict = field(default_factory=dict)      # per-dataset default args


COMMON_LOOP = Option("--loop", "Replay continuously", "flag", False)

VISUALISERS: list[Viz] = [
    Viz(
        key="linear",
        title="1.  Linear regression",
        script="linear_regression_viz.py",
        blurb=("One feature. A line fitted by gradient descent, with the cost "
               "surface and the descent path beside it."),
        data_glob="data/*.csv",
        options=[
            Option("--lr", "Learning rate", "float", 0.05,
                   hint="0.005 crawls, 0.98 rings, 1.1 diverges"),
            Option("--iters", "Max iterations", "int", 300),
            Option("--scale", "Standardise x", "choice", "on", ("on", "off")),
            Option("--w0", "Starting slope", "float", 0.0),
            Option("--b0", "Starting intercept", "float", 0.0),
            Option("--interval", "ms per frame", "int", 60),
            Option("--no-residuals", "Hide residual bars", "flag", False),
            COMMON_LOOP,
        ],
    ),
    Viz(
        key="multiple",
        title="2.  Multiple regression",
        script="multiple_regression_viz.py",
        blurb=("Two or more features. With exactly two it draws the plane "
               "tilting into place; with more it judges the fit on "
               "predicted-against-actual."),
        data_glob="data/multi/*.csv",
        options=[
            Option("--lr", "Learning rate", "float", 0.05),
            Option("--iters", "Max iterations", "int", 400),
            Option("--scale", "Standardise features", "choice", "on",
                   ("on", "off")),
            Option("--spin", "3D spin per frame", "float", 0.25,
                   hint="0 keeps the view still"),
            Option("--interval", "ms per frame", "int", 70),
            Option("--no-plane", "Force the 2D view", "flag", False),
            Option("--no-residuals", "Hide residual bars", "flag", False),
            COMMON_LOOP,
        ],
    ),
    Viz(
        key="logistic",
        title="3.  Logistic regression",
        script="logistic_regression_viz.py",
        blurb=("Classification. An S-curve for one feature, a decision "
               "boundary for two, a probability strip for more."),
        data_glob="data/logistic/*.csv",
        options=[
            Option("--lr", "Learning rate", "float", 0.5),
            Option("--iters", "Max iterations", "int", 600),
            Option("--threshold", "Decision threshold", "float", 0.5,
                   hint="lower it to trade precision for recall"),
            Option("--scale", "Standardise features", "choice", "on",
                   ("on", "off")),
            Option("--interval", "ms per frame", "int", 70),
            COMMON_LOOP,
        ],
    ),
    Viz(
        key="kmeans",
        title="4.  k-means clustering",
        script="kmeans_viz.py",
        blurb=("Unsupervised: no labels at all. Shows the assign and update "
               "half-steps separately, with an elbow curve for choosing k."),
        data_glob="data/clusters/*.csv",
        options=[
            Option("--k", "Number of clusters", "int", 3),
            Option("--init", "Starting centres", "choice", "kmeans++",
                   ("kmeans++", "random")),
            Option("--seed", "Seed", "int", 1,
                   hint="seed 0 on the clean blobs finds a bad answer"),
            Option("--scale", "Standardise columns", "choice", "on",
                   ("on", "off")),
            Option("--interval", "ms per half-step", "int", 900),
            Option("--no-spokes", "Hide the spokes", "flag", False),
            COMMON_LOOP,
        ],
        extra={
            "k02_four_overlapping.csv": ["--k", "4"],
            "k04_elongated.csv": ["--k", "2"],
            "k05_two_moons.csv": ["--k", "2"],
            "k07_no_structure.csv": ["--k", "4"],
        },
    ),
    Viz(
        key="tree",
        title="5.  Decision tree",
        script="decision_tree_viz.py",
        blurb=("Grown one split at a time, with the regions, the tree itself, "
               "and train-against-test accuracy side by side."),
        data_glob="data/trees/*.csv",
        options=[
            Option("--criterion", "Impurity", "choice", "gini",
                   ("gini", "entropy")),
            Option("--max-splits", "Max splits", "int", 12),
            Option("--max-depth", "Max depth", "int", 6),
            Option("--min-leaf", "Min rows per leaf", "int", 5),
            Option("--min-gain", "Min gain to split", "float", 0.0,
                   hint="0.02 makes it give up on XOR entirely"),
            Option("--order", "Growth order", "choice", "best",
                   ("best", "depth")),
            Option("--test-frac", "Test share", "float", 0.3),
            Option("--seed", "Seed", "int", 0),
            Option("--interval", "ms per split", "int", 1100),
            COMMON_LOOP,
        ],
    ),
    Viz(
        key="knn",
        title="6.  k-nearest neighbours",
        script="knn_viz.py",
        blurb=("No training at all. Each point is classified by measuring "
               "distances to every stored row and letting the k nearest vote."),
        data_glob="data/knn/*.csv",
        options=[
            Option("--k", "Neighbours voting", "int", 5,
                   hint="1 memorises, 25 over-smooths"),
            Option("--metric", "Distance", "choice", "euclidean",
                   ("euclidean", "manhattan")),
            Option("--scale", "Standardise features", "choice", "on",
                   ("on", "off"),
                   hint="off wrecks n04 - big units swamp small ones"),
            Option("--test-frac", "Test share", "float", 0.25),
            Option("--points", "Points to animate", "int", 0,
                   hint="0 does all of them; 12 keeps a GIF short"),
            Option("--k-max", "Largest k on the curve", "int", 25),
            Option("--seed", "Seed", "int", 0),
            Option("--interval", "ms per point", "int", 700),
            COMMON_LOOP,
        ],
        extra={
            "n03_noisy_overlap.csv": ["--k", "1"],
            "n04_different_scales.csv": ["--scale", "off"],
            "n05_imbalanced.csv": ["--k", "15"],
        },
    ),
    Viz(
        key="bayes",
        title="7.  Naive Bayes",
        script="naive_bayes_viz.py",
        blurb=("Probability rather than geometry: a bell curve per class per "
               "feature, multiplied together and normalised."),
        data_glob="data/bayes/*.csv",
        options=[
            Option("--equal-priors", "Force equal priors", "flag", False,
                   hint="on b04 this throws away what the prior knew"),
            Option("--test-frac", "Test share", "float", 0.25),
            Option("--points", "Points to animate", "int", 0,
                   hint="0 does all of them; 12 keeps a GIF short"),
            Option("--smoothing", "Variance floor", "float", 1e-9),
            Option("--seed", "Seed", "int", 0),
            Option("--interval", "ms per point", "int", 700),
            COMMON_LOOP,
        ],
    ),
]

GENERATORS = ["make_datasets.py", "make_multi_datasets.py",
              "make_logistic_datasets.py", "make_cluster_datasets.py",
              "make_tree_datasets.py", "make_knn_datasets.py",
              "make_bayes_datasets.py"]

# What each dataset is good for showing, taken from the README.
DATASET_NOTES = {
    # one feature
    "01_clean_linear.csv": "The textbook case - fast, clean convergence.",
    "02_noisy_linear.csv": "A good line can still leave large errors.",
    "03_negative_slope.csv": "The slope descends from 0 into negative territory.",
    "04_no_relationship.csv": "Slope settles near zero: the model found nothing.",
    "05_outliers.csv": "Three outliers drag the line, because errors are squared.",
    "06_curved.csv": "A straight line is the wrong model; the residuals show it.",
    "07_steep_slope.csv": "Large slope and intercept.",
    "08_house_prices.csv": "Realistic units - the case that needs feature scaling.",
    "09_two_clusters.csv": "A line fitted across a gap, unsupported in the middle.",
    "10_small_sample.csv": "Only 7 points, so every one of them matters.",
    # several features
    "m01_clean_plane.csv": "The textbook case - a plane settling onto the points.",
    "m02_noisy_plane.csv": "The same plane under heavy noise.",
    "m03_irrelevant_feature.csv":
        "random_x2 has no effect; its weight converges to about -0.04.",
    "m04_correlated_features.csv":
        "Two features measuring the same thing. Good fit, untrustworthy weights.",
    "m05_different_scales.csv":
        "Floor area in the hundreds, bedrooms in single digits.",
    "m06_opposing_signs.csv": "One feature pushes up, the other pulls down.",
    "m07_three_features.csv":
        "Three features - no plane, so judged on predicted-against-actual.",
    # classification
    "c01_study_hours.csv": "The textbook S-curve: revision hours against passing.",
    "c02_two_features.csv": "Two overlapping classes - the ordinary case.",
    "c03_perfectly_separable.csv":
        "A clean gap: the loss keeps falling and the weights never settle.",
    "c04_imbalanced.csv":
        "15 fraud cases in 300 rows. Accuracy is almost meaningless here.",
    "c05_not_separable.csv":
        "A ring around a blob. Converged, and genuinely useless.",
    "c06_different_scales.csv": "Income in tens of thousands against age in years.",
    "c07_three_features.csv":
        "Three features - no boundary to draw, so judge the probabilities.",
    # clustering
    "k01_three_blobs.csv": "Clean separation - converges in three half-steps.",
    "k02_four_overlapping.csv": "Borders that are genuinely debatable. Try k = 4.",
    "k03_unequal_sizes.csv":
        "180 sparse points and two tight 30s. k-means splits the big one.",
    "k04_elongated.csv": "Long diagonal streaks, cut across the grain. Try k = 2.",
    "k05_two_moons.csv": "Crescents no round region can separate. Try k = 2.",
    "k06_different_scales.csv":
        "Euros against years. Turn scaling off and watch it break.",
    "k07_no_structure.csv":
        "Uniform noise - and it still returns tidy clusters. Try k = 4.",
    "k08_three_features.csv": "Clustered on three columns, drawn on the first two.",
    # trees
    "t01_two_blobs.csv": "The simple case - one split does most of the work.",
    "t02_axis_boxes.csv": "Rectangles: exactly the shape a tree is built to find.",
    "t03_diagonal.csv": "A diagonal boundary, approximated by a staircase.",
    "t04_xor.csv": "Class depends on both features and on neither alone.",
    "t05_two_moons.csv": "Crescents - the shape that defeated k-means.",
    "t06_noisy_overlap.csv": "The overfitting demonstration. Grow it deep.",
    "t07_imbalanced.csv": "One rare class in a corner.",
    "t08_four_features.csv": "Four features, two of them pure noise.",
    # k-nearest neighbours
    "n01_two_blobs.csv": "Every neighbourhood is unanimous, so k barely matters.",
    "n02_two_moons.csv": "Crescents, handled perfectly - 100%, no boundary needed.",
    "n03_noisy_overlap.csv":
        "The overfitting demo. Try k = 1, then raise it and watch it smooth.",
    "n04_different_scales.csv":
        "Euros against years. Turn scaling off: 82.7% falls to 68.0%.",
    "n05_imbalanced.csv":
        "At k = 15 it finds none of the rare class and barely loses accuracy.",
    "n06_xor.csv": "XOR, solved effortlessly - the shape that stumped the tree.",
    "n07_three_classes.csv": "Three-way votes, and ties to break near the middle.",
    "n08_four_features.csv":
        "Two noise columns go straight into the distance; k-NN cannot ignore them.",
    # Naive Bayes
    "b01_two_gaussians.csv":
        "The textbook case - the independence assumption is genuinely true.",
    "b02_correlated.csv":
        "The assumption is false and it classifies well anyway. The big one.",
    "b03_different_spread.csv":
        "Same centres, different spreads - likelihood, not distance, decides.",
    "b04_imbalanced.csv":
        "A 93/7 prior doing real work. Compare with --equal-priors.",
    "b05_overlapping.csv":
        "Posteriors near 0.5: the model correctly reporting that it is unsure.",
    "b06_three_classes.csv": "Three classes, and a winner sometimes under half.",
    "b07_useless_feature.csv":
        "One feature's two bell curves coincide, so it contributes nothing.",
    "b08_three_features.csv":
        "Three features - no boundary to draw, so judge the posteriors.",
}


def build_argv(viz: Viz, path: str, values: dict[str, object],
               save_gif: bool = False) -> list[str]:
    """Turn a visualiser, a dataset and a set of option values into an argv.

    Kept out of the window class so it can be tested without opening one.
    Options left at their default are omitted, which keeps the command line
    short enough to read out loud.
    """
    argv = [sys.executable, os.path.join(HERE, viz.script), path]
    for opt in viz.options:
        if opt.flag not in values:
            continue
        value = values[opt.flag]
        if opt.kind == "flag":
            if value:
                argv.append(opt.flag)
        else:
            text = str(value).strip()
            if text and text != str(opt.default):
                argv += [opt.flag, text]
    if save_gif:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        argv += ["--save", os.path.join(OUTPUT_DIR, f"{viz.key}_{stem}.gif")]
    return argv


def viz_for(key: str) -> Viz:
    return next(v for v in VISUALISERS if v.key == key)


def demo_argv(demo: "Demo", save_gif: bool = False) -> list[str]:
    """The command one teaching demo runs."""
    viz = viz_for(demo.viz_key)
    path = os.path.join(HERE, os.path.dirname(viz.data_glob), demo.dataset)
    argv = [sys.executable, os.path.join(HERE, viz.script), path] + list(demo.args)
    if save_gif:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        # Name the file after the demo, not the dataset: several demos share a
        # dataset and would otherwise overwrite each other.
        slug = "".join(c if c.isalnum() else "_" for c in demo.name.lower())
        argv += ["--save", os.path.join(OUTPUT_DIR, f"demo_{slug}.gif")]
    return argv


@dataclass
class Demo:
    name: str
    viz_key: str
    dataset: str
    args: list[str]
    point: str


DEMOS: list[Demo] = [
    Demo("Learning rate too small", "linear", "01_clean_linear.csv",
         ["--lr", "0.005"],
         "The line crawls and never arrives in the iterations allowed. The "
         "shape is right; there simply is not enough time."),
    Demo("Learning rate too large", "linear", "01_clean_linear.csv",
         ["--lr", "1.1"],
         "Each step overshoots further than the last. The cost climbs and the "
         "run is reported as diverged."),
    Demo("The one-step learning rate", "linear", "01_clean_linear.csv",
         ["--lr", "0.5"],
         "Because x is standardised, exactly 0.5 lands on the perfect answer "
         "in a single step. A property of this two-parameter case, not a "
         "tuning tip."),
    Demo("Outliers drag the line", "linear", "05_outliers.csv", [],
         "Three outliers pull the fit away from the other 47 points, because "
         "the cost squares every error."),
    Demo("The wrong model entirely", "linear", "06_curved.csv", [],
         "Gradient descent converges perfectly - on a straight line through "
         "curved data. The residuals show the pattern it cannot capture."),
    Demo("Feature scaling off", "linear", "08_house_prices.csv",
         ["--scale", "off"],
         "Realistic units without standardising: the cost explodes on the "
         "first step, at a learning rate that works fine with scaling on."),
    Demo("Good fit, untrustworthy weights", "multiple",
         "m04_correlated_features.csv", [],
         "Two features that measure nearly the same thing. After 400 "
         "iterations the weights read 2.88 and 2.18 against a true 4.75 and "
         "0.30 - but their sum is right, so the predictions are fine. Run it "
         "again with 20000 iterations and it crawls to the answer."),
    Demo("Mismatched units break it", "multiple", "m05_different_scales.csv",
         ["--scale", "off"],
         "Floor area and bedroom counts without standardising: diverges on "
         "the first step."),
    Demo("Accuracy means nothing here", "logistic", "c04_imbalanced.csv", [],
         "97.3% accuracy against a 95% baseline you would get by answering "
         "'not fraud' every time. Six of the fifteen frauds are missed: "
         "recall is 60%."),
    Demo("Trading precision for recall", "logistic", "c04_imbalanced.csv",
         ["--threshold", "0.2"],
         "Lower the bar for calling a row positive: recall rises from 60% to "
         "86.7%, precision falls from 81.8% to 61.9%."),
    Demo("Perfect separation never settles", "logistic",
         "c03_perfectly_separable.csv", ["--iters", "20000"],
         "With a clean gap between the classes the weights grow without "
         "limit - the model just keeps getting more confident about what it "
         "already gets right. This is why separable data needs regularisation."),
    Demo("The limit of a linear model", "logistic", "c05_not_separable.csv", [],
         "A ring around a blob. The loss sticks at 0.69 - log 2, the cost of "
         "guessing - and accuracy settles near 55%. Converged and useless."),
    Demo("k-means prefers equal sizes", "kmeans", "k03_unequal_sizes.csv",
         ["--k", "3"],
         "One sparse group of 180 and two tight ones of 30. It returns "
         "122/58/60: splitting the big group and merging the small ones."),
    Demo("A bad start it never escapes", "kmeans", "k01_three_blobs.csv",
         ["--k", "3", "--seed", "0"],
         "Three obvious blobs. This seed drops two centres in one blob and "
         "converges at inertia 157 instead of 19 - eight times worse, and it "
         "reports itself as finished."),
    Demo("Scaling decides the clusters", "kmeans", "k06_different_scales.csv",
         ["--k", "3", "--scale", "off"],
         "Euros against years, unstandardised: salary decides every distance "
         "and only 72% of points land in their real group. Turn scaling back "
         "on and it reaches 97%."),
    Demo("Clusters in pure noise", "kmeans", "k07_no_structure.csv",
         ["--k", "4"],
         "200 points from a uniform square, with no clusters in them "
         "whatsoever. k-means returns four tidy, plausible-looking groups."),
    Demo("The staircase boundary", "tree", "t03_diagonal.csv", [],
         "The true boundary is a diagonal. A tree can only cut along an axis, "
         "so it builds a ten-rectangle staircase around it."),
    Demo("Greedy search gives up", "tree", "t04_xor.csv",
         ["--min-gain", "0.02"],
         "On XOR the first split is worth only 0.017, so a reasonable-looking "
         "pruning rule refuses to make it. The tree stops at the root, 51.8% "
         "accurate, on data it separates almost perfectly if left alone."),
    Demo("Watch overfitting happen", "tree", "t06_noisy_overlap.csv",
         ["--max-splits", "30", "--max-depth", "14", "--min-leaf", "1"],
         "Train accuracy climbs to 98.7% while test accuracy peaks at 79.2% "
         "after seven splits and then falls. Every split after the seventh "
         "makes the model look better and perform worse."),
    Demo("Noise features ignored", "tree", "t08_four_features.csv", [],
         "Two of the four columns are pure noise. Both finish on exactly 0.0% "
         "importance - never chosen, not once."),
    # ---- k-nearest neighbours ------------------------------------------
    Demo("A model with no training step", "knn", "n01_two_blobs.csv",
         ["--points", "14"],
         "Nothing is fitted. The circle grows until it has caught k = 5 "
         "stored rows, and those five vote. That is the entire algorithm."),
    Demo("Scaling decides the answer", "knn", "n04_different_scales.csv",
         ["--scale", "off", "--points", "14"],
         "Income in tens of thousands against age in years. Unscaled, distance "
         "is almost pure income and accuracy falls from 82.7% to 68.0% - the "
         "age column has effectively stopped existing."),
    Demo("k = 1 memorises the noise", "knn", "n03_noisy_overlap.csv",
         ["--k", "1", "--points", "14"],
         "With one neighbour the boundary breaks into islands around single "
         "mislabelled points. Raising k smooths them away; the curve on the "
         "right shows 24 scoring best."),
    Demo("The minority loses the vote", "knn", "n05_imbalanced.csv",
         ["--k", "15", "--points", "14"],
         "At k = 15 the model finds NONE of the 10 rare test rows, and "
         "accuracy only slips from 88.2% to 86.8%. A whole class can vanish "
         "without the headline number noticing."),
    Demo("XOR, no trouble at all", "knn", "n06_xor.csv",
         ["--points", "14"],
         "The tree needed coaxing through this and gave up entirely at "
         "--min-gain 0.02. k-NN scores 100% without noticing there was a "
         "problem: locally, every neighbourhood has an obvious answer."),
    # ---- Naive Bayes ----------------------------------------------------
    Demo("Prior times likelihood", "bayes", "b01_two_gaussians.csv",
         ["--points", "14"],
         "Read the point off each feature's bell curves, multiply those "
         "numbers by the prior, normalise. The arithmetic is printed under "
         "the posterior bars as it happens."),
    Demo("Naive, wrong, and still right", "bayes", "b02_correlated.csv",
         ["--points", "14"],
         "Inside each class the features are strongly correlated, so the "
         "independence assumption is simply false - look at the axis-aligned "
         "ellipses against the tilted data. It still scores 84.3%."),
    Demo("A feature that says nothing", "bayes", "b07_useless_feature.csv",
         ["--points", "14"],
         "The second feature's two bell curves sit on top of each other. Its "
         "likelihood ratio is 1 whatever the value, and multiplying by 1 "
         "changes nothing."),
    Demo("What the prior is worth", "bayes", "b04_imbalanced.csv",
         ["--equal-priors", "--points", "14"],
         "Class 1 is 7% of the data. Forcing the priors level throws that "
         "knowledge away: false positives go from 2 to 9 and accuracy drops "
         "from 97.3% to 88.0%."),
]


# --------------------------------------------------------------------------
# The window
# --------------------------------------------------------------------------


class Dashboard(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("PCEI visualisations")
        self.geometry("1220x780")
        self.minsize(1040, 660)

        self.messages: queue.Queue[str] = queue.Queue()
        self.running: list[subprocess.Popen] = []
        self.option_vars: dict[str, tk.Variable] = {}
        self.current = VISUALISERS[0]
        self.save_gif = tk.BooleanVar(value=False)

        self._build()
        self._select_viz(0)
        self.after(120, self._drain)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout ----------------------------------------------------------
    def _build(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Head.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Big.TButton", font=("Segoe UI", 10, "bold"))

        header = ttk.Frame(self, padding=(12, 10, 12, 6))
        header.pack(fill="x")
        ttk.Label(header, text="PCEI machine learning visualisations",
                  font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(header, foreground="#555555",
                  text="Pick a visualiser and a dataset, or open Teaching demos "
                       "for the worked examples. Each run opens its own window.")\
            .pack(anchor="w")

        body = ttk.Frame(self, padding=(12, 4, 12, 4))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0, minsize=230)
        body.columnconfigure(1, weight=1, minsize=380)
        body.columnconfigure(2, weight=0, minsize=290)
        body.rowconfigure(0, weight=1)

        # Left: the seven visualisers
        left = ttk.LabelFrame(body, text="Visualiser", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.viz_list = tk.Listbox(left, height=6, exportselection=False,
                                   font=("Segoe UI", 10), activestyle="none")
        for viz in VISUALISERS:
            self.viz_list.insert("end", "  " + viz.title)
        self.viz_list.pack(fill="x")
        self.viz_list.bind("<<ListboxSelect>>",
                           lambda e: self._select_viz(self._sel(self.viz_list)))
        self.viz_blurb = ttk.Label(left, wraplength=205, justify="left",
                                   foreground="#444444")
        self.viz_blurb.pack(fill="x", pady=(10, 0))

        ttk.Separator(left).pack(fill="x", pady=10)
        ttk.Button(left, text="Regenerate all datasets",
                   command=self._regenerate).pack(fill="x")
        ttk.Button(left, text="Open project folder",
                   command=self._open_folder).pack(fill="x", pady=(6, 0))

        # Middle: datasets and demos
        middle = ttk.Frame(body)
        middle.grid(row=0, column=1, sticky="nsew")
        middle.rowconfigure(0, weight=1)
        middle.columnconfigure(0, weight=1)
        self.tabs = ttk.Notebook(middle)
        self.tabs.grid(row=0, column=0, sticky="nsew")

        data_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(data_tab, text="  Datasets  ")
        data_tab.rowconfigure(0, weight=1)
        data_tab.columnconfigure(0, weight=1)
        self.data_list = tk.Listbox(data_tab, exportselection=False,
                                    font=("Consolas", 10), activestyle="none")
        self.data_list.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(data_tab, orient="vertical",
                            command=self.data_list.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.data_list.configure(yscrollcommand=bar.set)
        self.data_list.bind("<<ListboxSelect>>", lambda e: self._on_dataset())
        self.data_list.bind("<Double-Button-1>", lambda e: self._launch())
        self.data_note = ttk.Label(data_tab, wraplength=430, justify="left",
                                   foreground="#444444", padding=(0, 8, 0, 0))
        self.data_note.grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Button(data_tab, text="Use another CSV…",
                   command=self._browse).grid(row=2, column=0, sticky="w",
                                              pady=(8, 0))

        demo_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(demo_tab, text="  Teaching demos  ")
        demo_tab.rowconfigure(0, weight=1)
        demo_tab.columnconfigure(0, weight=1)
        self.demo_list = tk.Listbox(demo_tab, exportselection=False,
                                    font=("Segoe UI", 10), activestyle="none")
        for demo in DEMOS:
            self.demo_list.insert("end", "  " + demo.name)
        self.demo_list.grid(row=0, column=0, sticky="nsew")
        dbar = ttk.Scrollbar(demo_tab, orient="vertical",
                             command=self.demo_list.yview)
        dbar.grid(row=0, column=1, sticky="ns")
        self.demo_list.configure(yscrollcommand=dbar.set)
        self.demo_list.bind("<<ListboxSelect>>", lambda e: self._refresh())
        self.demo_list.bind("<Double-Button-1>", lambda e: self._launch())
        self.demo_note = ttk.Label(demo_tab, wraplength=430, justify="left",
                                   foreground="#333333", padding=(0, 8, 0, 0))
        self.demo_note.grid(row=1, column=0, columnspan=2, sticky="w")
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self._refresh())

        # Right: options and launch
        right = ttk.Frame(body)
        right.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.opt_frame = ttk.LabelFrame(right, text="Options", padding=8)
        self.opt_frame.grid(row=0, column=0, sticky="nsew")

        actions = ttk.Frame(right, padding=(0, 8, 0, 0))
        actions.grid(row=1, column=0, sticky="ew")
        ttk.Checkbutton(actions, text="Save a GIF instead of opening a window",
                        variable=self.save_gif,
                        command=self._refresh).pack(anchor="w")
        ttk.Button(actions, text="Launch", style="Big.TButton",
                   command=self._launch).pack(fill="x", pady=(8, 0))
        ttk.Button(actions, text="Reset options to defaults",
                   command=lambda: self._select_viz(
                       VISUALISERS.index(self.current))).pack(fill="x",
                                                              pady=(6, 0))
        ttk.Button(actions, text="Stop everything I started",
                   command=self._stop_all).pack(fill="x", pady=(6, 0))

        # Bottom: the command and the log
        bottom = ttk.Frame(self, padding=(12, 4, 12, 10))
        bottom.pack(fill="both")
        ttk.Label(bottom, text="Command", style="Head.TLabel").pack(anchor="w")
        self.command_box = tk.Text(bottom, height=2, wrap="word",
                                   font=("Consolas", 9), background="#f4f5f7",
                                   relief="flat", padx=6, pady=4)
        self.command_box.pack(fill="x", pady=(2, 6))
        ttk.Label(bottom, text="Output", style="Head.TLabel").pack(anchor="w")
        self.log = tk.Text(bottom, height=9, wrap="word", font=("Consolas", 9),
                           background="#1e1f24", foreground="#e6e6e6",
                           insertbackground="#e6e6e6", relief="flat",
                           padx=8, pady=6)
        self.log.pack(fill="both", pady=(2, 0))
        self.log.configure(state="disabled")

        self.status = ttk.Label(self, padding=(12, 0, 12, 8),
                                foreground="#555555", text="Ready.")
        self.status.pack(fill="x")

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _sel(listbox: tk.Listbox) -> int:
        choice = listbox.curselection()
        return choice[0] if choice else -1

    def _on_demo_tab(self) -> bool:
        return self.tabs.index(self.tabs.select()) == 1

    def _select_viz(self, index: int) -> None:
        if index < 0:
            return
        self.current = VISUALISERS[index]
        self.viz_list.selection_clear(0, "end")
        self.viz_list.selection_set(index)
        self.viz_blurb.configure(text=self.current.blurb)

        self.data_list.delete(0, "end")
        self.files = sorted(glob.glob(os.path.join(HERE, self.current.data_glob)))
        for path in self.files:
            self.data_list.insert("end", os.path.basename(path))
        if self.files:
            self.data_list.selection_set(0)

        for child in self.opt_frame.winfo_children():
            child.destroy()
        self.option_vars = {}
        self.opt_frame.columnconfigure(1, weight=1)
        row = 0
        for opt in self.current.options:
            if opt.kind == "flag":
                var = tk.BooleanVar(value=bool(opt.default))
                ttk.Checkbutton(self.opt_frame, text=opt.label, variable=var,
                                command=self._refresh)\
                    .grid(row=row, column=0, columnspan=2, sticky="w", pady=2)
            else:
                var = tk.StringVar(value=str(opt.default))
                ttk.Label(self.opt_frame, text=opt.label)\
                    .grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
                if opt.kind == "choice":
                    widget = ttk.Combobox(self.opt_frame, textvariable=var,
                                          values=list(opt.choices), width=11,
                                          state="readonly")
                    widget.bind("<<ComboboxSelected>>",
                                lambda e: self._refresh())
                else:
                    widget = ttk.Entry(self.opt_frame, textvariable=var, width=13)
                    var.trace_add("write", lambda *a: self._refresh())
                widget.grid(row=row, column=1, sticky="ew", pady=2)
            self.option_vars[opt.flag] = var
            row += 1
            if opt.hint:
                ttk.Label(self.opt_frame, text=opt.hint, foreground="#777777",
                          wraplength=255, font=("Segoe UI", 8))\
                    .grid(row=row, column=0, columnspan=2, sticky="w",
                          pady=(0, 4))
                row += 1
        self._refresh()

    def _chosen_path(self) -> str | None:
        index = self._sel(self.data_list)
        if index < 0 or index >= len(self.files):
            return None
        return self.files[index]

    def _build_command(self) -> tuple[list[str], str] | None:
        """Return (argv, label) for whatever is currently selected."""
        if self._on_demo_tab():
            index = self._sel(self.demo_list)
            if index < 0:
                return None
            demo = DEMOS[index]
            viz = viz_for(demo.viz_key)
            return demo_argv(demo, self.save_gif.get()), \
                f"{viz.script} {demo.dataset}"

        path = self._chosen_path()
        if path is None:
            return None
        values = {flag: var.get() for flag, var in self.option_vars.items()}
        argv = build_argv(self.current, path, values, self.save_gif.get())
        return argv, f"{self.current.script} {os.path.basename(path)}"

    def _apply_dataset_defaults(self) -> None:
        """Some datasets want a different k - fill it in when one is picked."""
        path = self._chosen_path()
        if path is None:
            return
        suggested = self.current.extra.get(os.path.basename(path))
        if not suggested:
            return
        for flag, value in zip(suggested[::2], suggested[1::2]):
            var = self.option_vars.get(flag)
            if var is not None:
                var.set(value)

    def _pretty(self, argv: list[str]) -> str:
        parts = ["python"]
        for item in argv[1:]:
            if item.startswith(HERE):
                item = os.path.relpath(item, HERE).replace("\\", "/")
            parts.append(f'"{item}"' if " " in item else item)
        return " ".join(parts)

    def _refresh(self) -> None:
        if self._on_demo_tab():
            index = self._sel(self.demo_list)
            if index >= 0:
                demo = DEMOS[index]
                viz = next(v for v in VISUALISERS if v.key == demo.viz_key)
                self.demo_note.configure(
                    text=f"{viz.title.strip()}  —  {demo.dataset}\n\n"
                         f"{demo.point}")
            else:
                self.demo_note.configure(text="Pick a demo to see what it shows.")
        else:
            path = self._chosen_path()
            note = DATASET_NOTES.get(os.path.basename(path or ""), "")
            self.data_note.configure(
                text=note or "Double-click a dataset, or press Launch.")

        built = self._build_command()
        self.command_box.configure(state="normal")
        self.command_box.delete("1.0", "end")
        self.command_box.insert("1.0", self._pretty(built[0]) if built
                                else "Nothing selected.")
        self.command_box.configure(state="disabled")

    def _on_dataset(self) -> None:
        self._apply_dataset_defaults()
        self._refresh()

    def _write(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    # -- running things --------------------------------------------------
    def _spawn(self, argv: list[str], label: str) -> None:
        self._write(f"\n$ {self._pretty(argv)}\n")
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            process = subprocess.Popen(
                argv, cwd=HERE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
                creationflags=flags,
            )
        except OSError as error:
            self._write(f"  could not start: {error}\n")
            return
        self.running.append(process)
        self._set_status()

        def pump() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                self.messages.put("  " + line)
            code = process.wait()
            self.messages.put(
                f"  [{label} finished"
                f"{'' if code == 0 else f', exit code {code}'}]\n")

        threading.Thread(target=pump, daemon=True).start()

    def _launch(self) -> None:
        built = self._build_command()
        if built is None:
            self._write("  nothing selected\n")
            return
        argv, label = built
        if not os.path.exists(argv[2]):
            self._write(f"  missing file: {argv[2]}\n"
                        "  try Regenerate all datasets\n")
            return
        self._spawn(argv, label)

    def _regenerate(self) -> None:
        for script in GENERATORS:
            self._spawn([sys.executable, os.path.join(HERE, script)], script)
        self.after(1500, lambda: self._select_viz(
            VISUALISERS.index(self.current)))

    def _browse(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a CSV", initialdir=HERE,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        self.files.append(path)
        self.data_list.insert("end", os.path.basename(path))
        self.data_list.selection_clear(0, "end")
        self.data_list.selection_set("end")
        self._refresh()

    def _open_folder(self) -> None:
        try:
            if os.name == "nt":
                os.startfile(HERE)                       # noqa: S606
            else:
                subprocess.Popen(["xdg-open", HERE])
        except OSError as error:
            self._write(f"  could not open the folder: {error}\n")

    def _stop_all(self) -> None:
        alive = [p for p in self.running if p.poll() is None]
        for process in alive:
            process.terminate()
        self._write(f"  stopped {len(alive)} run(s)\n")
        self._set_status()

    def _set_status(self) -> None:
        self.running = [p for p in self.running if p.poll() is None]
        count = len(self.running)
        self.status.configure(
            text="Ready." if count == 0
            else f"{count} run{'s' if count != 1 else ''} in progress.")

    def _drain(self) -> None:
        try:
            while True:
                self._write(self.messages.get_nowait())
        except queue.Empty:
            pass
        self._set_status()
        self.after(120, self._drain)

    def _on_close(self) -> None:
        for process in self.running:
            if process.poll() is None:
                process.terminate()
        self.destroy()


def main() -> None:
    missing = [v.script for v in VISUALISERS
               if not os.path.exists(os.path.join(HERE, v.script))]
    if missing:
        print("These visualiser scripts are missing from "
              f"{HERE}:\n  " + "\n  ".join(missing))
        sys.exit(1)
    Dashboard().mainloop()


if __name__ == "__main__":
    main()
