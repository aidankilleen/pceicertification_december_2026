# Machine learning, visualised

Teaching aids for the PCEI certification course. Each one loads a CSV, trains a
model on it, and animates the whole process step by step, so a class can watch
the algorithm work rather than take it on trust.

The first three learn by **gradient descent**; k-means alternates two steps
until nothing moves; the decision tree grows greedily, one split at a time.

| Script | Model |
|---|---|
| `dashboard.py` | **The launcher — start here** |
| `linear_regression_viz.py` | One feature — a line being fitted |
| `multiple_regression_viz.py` | Two or more features — a plane tilting into place |
| `logistic_regression_viz.py` | Classification — an S-curve or a decision boundary |
| `kmeans_viz.py` | Clustering — unsupervised, no labels at all |
| `decision_tree_viz.py` | Decision trees — grown one split at a time |

Each one runs on its own from the command line. There is also a launcher that
runs all of them, which is the easiest way in.

## Start here: the dashboard

```powershell
python dashboard.py
```

A small desktop window (tkinter, nothing to install) with everything in it:

- **Visualiser** — the five scripts, with a line on what each one shows.
- **Datasets** — every CSV that goes with the selected script, each with a note
  on what it is good for showing. Double-click to launch.
- **Teaching demos** — the twenty worked examples from this README as
  one-click buttons, with the point each one makes written underneath. This is
  the tab to have open while teaching.
- **Options** — the flags that script takes, with sensible defaults already
  filled in and a hint on the ones worth playing with.
- **Command** — the exact command line being run, ready to copy into a terminal
  or into slides.
- **Output** — whatever the script prints: the fitted equation, the accuracy,
  the cluster centres.

Each launch is its own process, so you can leave one animation playing and
start another beside it; **Stop everything I started** closes them all.
Tick **Save a GIF instead of opening a window** to write the animation to
`output/` for slides, and **Regenerate all datasets** rebuilds every CSV.

Picking a dataset that wants a particular setting fills it in for you — choosing
`k02_four_overlapping.csv` sets k to 4, for instance. **Use another CSV…**
points any visualiser at your own file.

---

# Part 1 — one feature

## What you see

| Panel | What it shows |
|---|---|
| **Left** | The data, the line as it currently stands (red), the exact least-squares answer (green dashed), and the residuals — the vertical errors the algorithm is squaring and adding up |
| **Top right** | Cost (mean squared error) falling with each iteration |
| **Bottom right** | The cost surface over slope and intercept, with the descent path walking downhill towards the star |

The box on the left panel reads out the iteration, both parameters, the cost and
both gradients, so you can point at a number while it changes.

## Requirements

Python 3.9+ with `numpy`, `pandas` and `matplotlib` — all already installed here.

## Running it

```powershell
python linear_regression_viz.py data/01_clean_linear.csv
```

While the window is open: **space** pauses and resumes, **r** restarts from
iteration 0.

## The sample data

Regenerate any time with `python make_datasets.py`.

| File | What it's good for showing |
|---|---|
| `01_clean_linear.csv` | The textbook case — fast, clean convergence |
| `02_noisy_linear.csv` | A good line can still leave large errors |
| `03_negative_slope.csv` | The slope descends from 0 into negative territory |
| `04_no_relationship.csv` | The slope settles near zero — the model has found nothing |
| `05_outliers.csv` | Three outliers visibly drag the line, because the errors are *squared* |
| `06_curved.csv` | A straight line is the wrong model; the residuals show a clear pattern |
| `07_steep_slope.csv` | Large slope and intercept |
| `08_house_prices.csv` | Realistic units (floor area vs price) — the case that needs feature scaling |
| `09_two_clusters.csv` | A line fitted across a gap, with nothing in the middle to support it |
| `10_small_sample.csv` | Only 7 points, so every one of them matters |

## Options worth demonstrating in class

```powershell
python linear_regression_viz.py data/01_clean_linear.csv --lr 0.005
```
A learning rate too small: the line crawls and never arrives in the iterations allowed.

```powershell
python linear_regression_viz.py data/01_clean_linear.csv --lr 0.98 --iters 400
```
A learning rate near the edge of stability: the path overshoots and rings back
and forth across the valley, taking far longer than a well-chosen rate.

```powershell
python linear_regression_viz.py data/01_clean_linear.csv --lr 1.1
```
A learning rate past the edge: each step overshoots further than the last, the
cost climbs, and the run is reported as diverged.

```powershell
python linear_regression_viz.py data/01_clean_linear.csv --lr 0.5
```
Worth a mention for a sharp class: because x is standardised, a rate of exactly
0.5 jumps to the perfect answer in a single step. Real problems are never this
obliging — it is a property of this two-parameter case, not a tuning tip.

```powershell
python linear_regression_viz.py data/08_house_prices.csv --scale off --lr 0.05
```
Feature scaling turned off on realistic units: the cost explodes and the run is
reported as diverged. Turn scaling back on and the identical learning rate works.

```powershell
python linear_regression_viz.py data/01_clean_linear.csv --w0 -8 --b0 30
```
Start the parameters somewhere deliberately wrong and watch the path travel
further across the cost surface.

```powershell
python linear_regression_viz.py data/02_noisy_linear.csv --save fit.gif
```
Write the animation to a GIF for slides instead of opening a window.

Full list: `python linear_regression_viz.py --help`

## Using your own data

Any CSV with two numeric columns and a header row works. By default the first
two numeric columns are taken as x and y; name them explicitly if you need to:

```powershell
python linear_regression_viz.py mydata.csv --xcol area_sqm --ycol price_eur
```

## How the maths maps to the code

In `linear_regression_viz.py`:

- `mse()` — the cost function, mean of the squared residuals
- `gradient_descent()` — the loop: compute the error, compute the two partial
  derivatives, step both parameters against the gradient, repeat
- `normal_equation()` — the exact closed-form answer, drawn as the green dashed
  line so the class can see gradient descent arriving at the right place
- `Scaler` — standardises x only, so the intercept and the cost stay in the
  data's own units and remain readable on screen

---

# Part 2 — several features

`multiple_regression_viz.py` fits

    y_hat = w1*x1 + w2*x2 + ... + b

The algorithm is the same loop; the only change is that the slope is now a
vector and every weight is nudged on every iteration.

```powershell
python multiple_regression_viz.py data/multi/m01_clean_plane.csv
```

## What you see

With **exactly two features** the model is a plane in three dimensions, so the
left panel shows it tilting into place over the scattered points, slowly
rotating so the depth reads. Beside it:

| Panel | What it shows |
|---|---|
| **Top right** | Cost falling, as before |
| **Middle right** | Every parameter walking towards its answer, with the exact value as a dotted line of the same colour |
| **Bottom right** | Predicted against actual — the points collapse onto the diagonal as the fit improves |

With **three or more features** there is no plane to draw, so the big left panel
becomes predicted-against-actual. That is how a multi-feature fit is judged in
practice anyway, and it is worth saying so to the class: the picture stops
being available long before the maths stops working.

The parameter panel is drawn in *working units* — the effect on the target per
standard deviation of each feature — because that is the only way weights on
very different scales fit on one axis together. The readout box always shows
the weights in the data's own units.

## The sample data

In [data/multi](data/multi); regenerate with `python make_multi_datasets.py`.

| File | What it's good for showing |
|---|---|
| `m01_clean_plane.csv` | The textbook case — a plane settling onto the points |
| `m02_noisy_plane.csv` | The same plane with heavy noise |
| `m03_irrelevant_feature.csv` | `random_x2` has no effect, and its weight converges to roughly −0.04: the model works out for itself that the feature is useless |
| `m04_correlated_features.csv` | Two features that measure almost the same thing (see below) |
| `m05_different_scales.csv` | Floor area in the hundreds, bedrooms in single digits — the case for standardising |
| `m06_opposing_signs.csv` | One feature pushes the target up, the other pulls it down |
| `m07_three_features.csv` | Three features — no plane, so the fit is judged on predicted-against-actual |

## The multicollinearity demonstration

`m04_correlated_features.csv` is the most useful one in the set, and worth
running twice.

```powershell
python multiple_regression_viz.py data/multi/m04_correlated_features.csv
```

At the default 400 iterations it has *not* converged. The weights read roughly
2.88 and 2.18, while the exact answer is 4.75 and 0.30 — the individual weights
look badly wrong. But their sum is 5.06 against the correct 5.04, and the
largest prediction error from using the wrong-looking weights is 1.3 on a
target spanning 54. The model predicts correctly while being unable to decide
which of the two features deserves the credit.

```powershell
python multiple_regression_viz.py data/multi/m04_correlated_features.csv --iters 20000
```

Given 20000 iterations it crawls to the right answer. The cost surface is a long
narrow valley: steep across, nearly flat along. Gradient descent drops into the
valley quickly and then inches along the floor.

The point for the class: **a good fit does not mean trustworthy coefficients.**
If two inputs move together, do not read the individual weights as the effect of
each one.

## Other options worth demonstrating

```powershell
python multiple_regression_viz.py data/multi/m05_different_scales.csv --scale off
```
Unscaled features on mismatched units diverge on the very first step, at a
learning rate that works fine with scaling on.

```powershell
python multiple_regression_viz.py data/multi/m01_clean_plane.csv --spin 0
```
Stop the 3D view rotating, if the motion is distracting on a projector.

```powershell
python multiple_regression_viz.py data/multi/m01_clean_plane.csv --no-plane
```
Force the predicted-against-actual view even with two features — useful for
showing that the same judgement applies whether or not you can draw the model.

Pick columns explicitly when a file has more than you want:

```powershell
python multiple_regression_viz.py data/multi/m07_three_features.csv --xcols area_sqm bedrooms --ycol price_eur
```

Full list: `python multiple_regression_viz.py --help`

---

# Part 3 — classification

`logistic_regression_viz.py` predicts a class rather than a number:

    z     = w1*x1 + w2*x2 + ... + b     (a straight line, exactly as before)
    y_hat = 1 / (1 + e^-z)               (squashed into a probability)

```powershell
python logistic_regression_viz.py data/logistic/c01_study_hours.csv
```

The loop is the one the class has now seen twice. Two things change: the output
passes through a sigmoid, and the cost is **log loss** rather than squared
error. Log loss punishes confident wrong answers far harder than hesitant ones,
which is exactly what you want from a model that reports probabilities.

Worth pointing out at the board: the gradient still comes out as *prediction
minus truth, times the inputs* — the same shape as linear regression, despite
the different cost function.

## What you see

The left panel adapts to the number of features:

| Features | Left panel |
|---|---|
| **One** | The S-curve rising into place over the 0/1 points, with the decision point marked where it crosses 0.5 |
| **Two** | The feature space shaded by predicted probability, with the decision boundary cutting through it |
| **Three or more** | Every row placed by the probability it was given, split by its true class — misclassified rows sit on the wrong side of the threshold line |

On the right: log loss falling, the parameters converging, and **accuracy with
the majority-class baseline drawn across it as a dashed line**. That baseline
matters more than anything else on the screen for the imbalanced dataset below.

The readout box carries the live confusion counts (TP, FP, TN, FN), and the
terminal prints precision and recall when the run finishes.

## The sample data

In [data/logistic](data/logistic); regenerate with `python make_logistic_datasets.py`.

| File | What it's good for showing |
|---|---|
| `c01_study_hours.csv` | The textbook S-curve: revision hours against passing |
| `c02_two_features.csv` | Two overlapping classes — the ordinary, honest case |
| `c03_perfectly_separable.csv` | A clean gap between the classes (see below) |
| `c04_imbalanced.csv` | 15 fraud cases in 300 rows (see below) |
| `c05_not_separable.csv` | One class ringed around the other — no straight line can do it |
| `c06_different_scales.csv` | Income in tens of thousands against age in years |
| `c07_three_features.csv` | Three features — no boundary to draw, so judge it on the probabilities |

## The imbalanced-data demonstration

```powershell
python logistic_regression_viz.py data/logistic/c04_imbalanced.csv
```

The model scores **97.3% accuracy**. The dashed line on the accuracy panel sits
at 95%, which is what you would score by answering "not fraud" every single
time. Nearly all of that impressive-looking number is free.

Look at the confusion counts instead: 6 of the 15 fraud cases are missed, so
recall is 60%. The terminal prints this at the end of the run:

```
accuracy ......... 97.3%  (TP 9, FP 2, TN 283, FN 6)
recall ........... 60.0%  of actual '1' rows found
precision ........ 81.8%  of '1' predictions were right
```

The point for the class: **on imbalanced data, accuracy is close to
meaningless.** Always ask what the majority-class baseline scores first.

## The perfect-separation demonstration

```powershell
python logistic_regression_viz.py data/logistic/c03_perfectly_separable.csv
python logistic_regression_viz.py data/logistic/c03_perfectly_separable.csv --iters 20000
```

The classes have a clean gap between them, so run it twice and compare. After
600 iterations the slope is 1.96 and the loss is 0.0118; after 20000 it is 4.02
and 0.0006. It never settles. Once every point is on the correct side, the
model can always cut the loss a little further by making the boundary steeper —
more confident about what it already gets right.

So the parameters grow without limit and there is no "best" answer to converge
to. This is why separable data needs regularisation, and it is far more
convincing watched than described.

## The limits of a linear model

```powershell
python logistic_regression_viz.py data/logistic/c05_not_separable.csv
```

One class forms a ring around the other. The boundary wanders, the loss sticks
at about 0.69 (which is log 2 — the cost of guessing), and accuracy settles near
55%. Genuinely converged, and genuinely useless. No amount of training fixes a
model whose shape is wrong, which is the argument for everything that comes
after linear models.

## Other options

```powershell
python logistic_regression_viz.py data/logistic/c04_imbalanced.csv --threshold 0.2
```
Lower the bar for calling a row positive. Recall rises, precision falls — the
trade-off every classifier deployment has to settle, visible in the confusion
counts as it happens.

```powershell
python logistic_regression_viz.py data/logistic/c06_different_scales.csv --scale off
```
Mismatched feature scales without standardising.

Labels do not have to be 0 and 1 — any column with exactly two distinct values
is mapped for you, and the chart is labelled with the original names.

Full list: `python logistic_regression_viz.py --help`

---

# Part 4 — clustering

`kmeans_viz.py` is the first **unsupervised** one in the set. The files in
[data/clusters](data/clusters) have no label column, and nothing tells the
algorithm what the right answer is. It only knows how many groups to look for,
because you told it.

```powershell
python kmeans_viz.py data/clusters/k01_three_blobs.csv --k 3
```

k-means alternates two steps until nothing changes:

- **ASSIGN** — every point joins its nearest centre
- **UPDATE** — every centre moves to the average of the points that joined it

The animation shows those two half-steps *separately*, because watching them
alternate is the whole idea. On assignment steps every point draws a thin spoke
to the centre it has chosen (`--no-spokes` turns that off); on update steps the
spokes vanish and the centres slide, leaving a trail behind them.

## What you see

| Panel | What it shows |
|---|---|
| **Left** | The points, coloured by cluster, with the centres as large X markers and trails showing where they have travelled |
| **Top right** | Inertia — total squared distance from each point to its own centre. Both half-steps lower it, which is why the algorithm always terminates |
| **Middle right** | How many points are in each cluster, updating as points change hands |
| **Bottom right** | The elbow curve: best inertia for every k from 1 to 10, with your chosen k marked |

The readout box shows the phase and how many points changed cluster on the last
assignment — when that reaches zero, the algorithm has converged.

## The sample data

Regenerate with `python make_cluster_datasets.py`.

| File | Suggested k | What it's good for showing |
|---|---|---|
| `k01_three_blobs.csv` | 3 | Clean separation — converges in 3 half-steps |
| `k02_four_overlapping.csv` | 4 | Borders that are genuinely debatable |
| `k03_unequal_sizes.csv` | 3 | One big sparse group, two small tight ones (see below) |
| `k04_elongated.csv` | 2 | Long diagonal streaks cut across the grain |
| `k05_two_moons.csv` | 2 | Crescents no set of round regions can separate |
| `k06_different_scales.csv` | 3 | Euros against years (see below) |
| `k07_no_structure.csv` | 4 | Uniform noise — and it still returns tidy clusters |
| `k08_three_features.csv` | 3 | Clustered on three columns, drawn on the first two |

## The equal-sizes demonstration

```powershell
python kmeans_viz.py data/clusters/k03_unequal_sizes.csv --k 3
```

The file contains one large sparse group of 180 points and two small tight ones
of 30 each. The obvious answer is 180 / 30 / 30. What k-means returns is
**122 / 58 / 60** — it splits the big group down the middle and merges the two
tight ones into a single cluster.

That is not a bug or a bad start. Inertia counts squared distance, so carving up
a large spread-out group buys more than separating two small tight ones that sit
close together. k-means has a standing preference for clusters of roughly equal
size and roughly round shape, and this is what that preference costs.

`k04_elongated.csv` and `k05_two_moons.csv` make the shape half of the same
point. On the moons, 39 of the 220 points end up in the wrong crescent: the
split runs left-to-right through both of them rather than separating them.

## The scaling demonstration

```powershell
python kmeans_viz.py data/clusters/k06_different_scales.csv --k 3 --scale off
python kmeans_viz.py data/clusters/k06_different_scales.csv --k 3
```

Three groups of staff recorded in euros and in years. Both columns carry the
same grouping, but salary bands overlap heavily while years of experience
separate cleanly — you can see the three horizontal bands in the chart.

Unstandardised, salary is thousands of times larger than years, so it decides
every distance on its own: the clusters come out as vertical salary bands, each
one spanning the whole range of experience, and only **72%** of the points land
in their real group. Standardise, and the two columns get an equal say — the
clean experience separation carries the answer and recovery rises to **97%**.

This matters more here than anywhere else in the set, because k-means is built
on straight-line distance and nothing else.

Worth adding for a sharp class: standardising gives every column an *equal*
vote, which is not the same as giving the informative column more say. A column
of pure noise, standardised, still gets a full vote and will still drag the
clusters about.

## Where the starting centres land

```powershell
python kmeans_viz.py data/clusters/k01_three_blobs.csv --k 3
python kmeans_viz.py data/clusters/k01_three_blobs.csv --k 3 --seed 0
```

Same obvious three blobs, same algorithm, two different starting positions.
The default seed finds 60 / 60 / 60 with an inertia of **19.1**. Seed 0 drops
two centres into the same blob, and they never escape: the result is
120 / 23 / 37 with an inertia of **157.3**, eight times worse, and it reports
itself as perfectly converged.

k-means only ever finds a local optimum. `--init random` (rather than the
default `kmeans++`) fails more often still — try a few seeds and watch how often
it goes wrong. This is why real implementations run the whole thing ten times
over from different starts and keep the best; the elbow panel in this script
does exactly that, five restarts per k.

## Choosing k at all

The elbow panel is the honest answer to "but how do I know k?" — and part of
being honest is that it often does not tell you.

Inertia *always* falls as k rises; at k = n every point is its own cluster and
inertia is zero. So you are looking for a bend, not a minimum. On
`k01_three_blobs.csv` the bend is unmistakable: inertia falls 88% going to
k = 3, then 14% for every k after it.

Then run it on noise:

```powershell
python kmeans_viz.py data/clusters/k07_no_structure.csv --k 4
```

200 points drawn from a uniform square, with no clusters in them whatsoever.
k-means returns four tidy, plausible-looking groups, and the elbow curve falls
39%, 39%, 36%, then 16% — gentler than the real thing, but tempting enough that
somebody will read a bend into it.

The point for the class: **k-means always returns an answer, and the answer
always looks like clusters.** Checking that the structure is really there is
your job, not the algorithm's.

## Other options

```powershell
python kmeans_viz.py data/clusters/k08_three_features.csv --k 3
```
Clusters on all three columns and draws the first two; the heading says so.
Use `--xcols` to pick which columns take part — and to drop a label column if
the file has one.

```powershell
python kmeans_viz.py data/clusters/k02_four_overlapping.csv --k 4 --interval 1800
```
Slow the half-steps right down for a walkthrough. `--no-spokes` declutters the
assignment step on dense data.

Full list: `python kmeans_viz.py --help`

---

# Part 5 — decision trees

`decision_tree_viz.py` grows a tree one split at a time. Nothing here descends a
gradient. At every step the algorithm asks *"of all the splits I could make
anywhere in this tree, which single one buys the most purity?"*, takes it, and
asks again.

```powershell
python decision_tree_viz.py data/trees/t01_two_blobs.csv
```

Watching it unfold makes two things obvious that are hard to say in words:
every cut is a straight line along one axis, and every cut is chosen for its
immediate payoff with no thought for what might follow.

## What you see

| Panel | What it shows |
|---|---|
| **Top left** | The feature space carved into regions, with the newest cut drawn thick and black. Filled points are training rows, hollow ones are the held-back test rows |
| **Bottom left** | Train and test accuracy against the number of splits, with the best test score marked |
| **Right** | The tree itself, growing. Each box shows its question or its verdict, how many rows reached it, and how pure it is. The newest box has a heavy border |

With more than two features there is no space to draw, so the top-left panel
becomes a feature-importance chart instead.

By default the tree grows **best-first**: the most valuable split anywhere is
taken next, so the important structure appears early. `--order depth` completes
each branch before starting the next, which is how the classic textbook
description of CART reads.

## The sample data

Regenerate with `python make_tree_datasets.py`.

| File | What it's good for showing |
|---|---|
| `t01_two_blobs.csv` | The simple case — one split does most of the work |
| `t02_axis_boxes.csv` | Rectangles: exactly the shape a tree is built to find |
| `t03_diagonal.csv` | A diagonal boundary, approximated by a staircase (see below) |
| `t04_xor.csv` | Class depends on both features and neither alone (see below) |
| `t05_two_moons.csv` | Crescents — the shape that defeated k-means in Part 4 |
| `t06_noisy_overlap.csv` | The overfitting demonstration (see below) |
| `t07_imbalanced.csv` | One rare class in a corner |
| `t08_four_features.csv` | Four features, two of them pure noise |

## The staircase demonstration

```powershell
python decision_tree_viz.py data/trees/t03_diagonal.csv
```

The true boundary is the diagonal line x2 = x1. A tree can only cut
perpendicular to an axis, so it cannot draw that line at all — it builds a
staircase of ten rectangles that hugs the diagonal from both sides.

Contrast this with Part 3: logistic regression draws exactly one straight line
and could have had this boundary in a single parameter. Run `t05_two_moons.csv`
next and the comparison reverses — the tree handles crescents comfortably,
where a single straight line never could. Neither model is better; they are
wrong in different directions, and that is the whole argument for knowing more
than one.

## The greedy demonstration

```powershell
python decision_tree_viz.py data/trees/t04_xor.csv
python decision_tree_viz.py data/trees/t04_xor.csv --min-gain 0.02
```

`t04_xor.csv` has four clusters in a checkerboard: the class depends on both
features *together* and on neither of them alone. Cut it anywhere down the
middle and each half is still an even mix of both classes.

Left alone, the tree solves it — 99.4% on training data after five splits.
But look at the gain each split earned: the first split buys a gini improvement
of just **0.017**, while the third and fourth buy **0.188** and **0.172**. The
opening move is nearly worthless on its own and only pays off because of what
comes after it.

So raise the bar slightly. `--min-gain 0.02` says "do not bother splitting for
less than a 0.02 improvement" — a thoroughly reasonable-sounding setting — and
the tree makes **no splits at all**. It sits at the root scoring 51.8% on the
training rows and 45.8% on the test rows — a coin toss — having decided there is
nothing here worth learning, on data it separates almost perfectly when left to
get on with it.

That is greedy search in one picture: it cannot see past the next move, so any
pruning rule that judges a split on its immediate payoff can throw away the
answer.

## The overfitting demonstration

This is the one to spend time on. `t06_noisy_overlap.csv` has genuinely
overlapping classes — there is a sensible shallow tree in it and nothing more.

```powershell
python decision_tree_viz.py data/trees/t06_noisy_overlap.csv --max-splits 30 --max-depth 14 --min-leaf 1
```

Watch the two lines in the bottom-left panel separate:

| Splits | Train accuracy | Test accuracy |
|---|---|---|
| 5 | 86.2% | 77.1% |
| **7** | 88.8% | **79.2%** ← best |
| 15 | 93.3% | 77.1% |
| 30 | 98.7% | 76.0% |
| grown out fully (36) | 100.0% | 74.0% |

Training accuracy climbs all the way to a perfect 100%. Test accuracy peaks at
seven splits and then falls away. Every split after the seventh makes the model
look better and perform worse.

You can see it happening in the space panel too: the late splits slice off thin
slivers containing three or four points, carving around individual training rows
that happen to sit on the wrong side. Those slivers are the model memorising
noise, and the tree diagram fills with leaves reading `n=2, 100% pure`.

The point for the class: **a model that fits the training data perfectly is
usually a worse model.** The default `--max-splits 12` and `--max-depth 6` exist
to stop this, and choosing those limits sensibly is what pruning is.

## Feature importance

```powershell
python decision_tree_viz.py data/trees/t08_four_features.csv
```

Four features; `noise_1` and `noise_2` have nothing to do with the label. The
importance chart fills in as the tree grows, and both noise columns finish on
exactly **0.0%** — never chosen, not once. The tree worked out which columns
mattered without being told, which is one of the genuinely nice properties of
the method and a large part of why trees are used for feature selection.

## Other options

```powershell
python decision_tree_viz.py data/trees/t03_diagonal.csv --criterion entropy
```
Use entropy instead of gini. The trees usually come out similar, which is worth
showing to anybody who thinks the choice matters much.

```powershell
python decision_tree_viz.py data/trees/t02_axis_boxes.csv --order depth
```
Grow the tree branch by branch rather than best-split-first.

```powershell
python decision_tree_viz.py data/trees/t06_noisy_overlap.csv --interval 2000
```
Slow it down for a walkthrough. `--test-frac` and `--seed` control the train/test
split; `--min-leaf` and `--max-depth` are the other two pruning handles.

Full list: `python decision_tree_viz.py --help`
