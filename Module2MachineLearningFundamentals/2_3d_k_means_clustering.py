"""
PCEI Module 2 - Objective 2.3 (A, B, C)
k-means clustering

One idea: k-means splits UNLABELED data into k groups (CLUSTERS).
  1. Place k centre points (centroids).
  2. Assign every point to its nearest centroid (by DISTANCE).
  3. Move each centroid to the average of the points assigned to it.
  4. Repeat steps 2-3 until nothing moves.

Use for: grouping/segmentation - customers, documents, locations.
Example: 36 delivery stops across a city (x km east, y km north of the
yard). Where should the courier put 3 depots? Nobody labelled the stops;
k-means finds the groups on its own.

The map ANIMATES: it is redrawn in place, one frame for step 2 (stops
change colour) and one for step 3 (centres move), so the class watches
the depots walk into position. It then re-runs from three bad starting
points to show k-means landing on a WRONG answer - the reason real tools
pick starting points carefully and try several times.

Run:  python 2_3d_k_means_clustering.py
      PCEI_DELAY=0.3 python 2_3d_k_means_clustering.py   # faster frames
      PCEI_DELAY=0 python 2_3d_k_means_clustering.py     # no animation
Uses only the Python standard library.


https://www.facebook.com/share/r/1HLmKJnFDG/ - video describing k-means clustering
"""

import math
import os
import sys
import time

# 36 delivery stops. The comments name the area a human would see -
# k-means NEVER sees them: it only gets the (x, y) numbers.
POINTS = [
    # Harbour / docklands (east)
    (8.0, 8.0), (9.0, 7.5), (8.5, 9.0), (9.0, 8.2), (9.8, 8.8), (8.2, 7.2),
    (9.5, 9.4), (10.2, 8.0), (8.8, 8.6), (9.9, 7.3), (7.6, 8.4), (10.0, 9.1),
    # Old town (south-west)
    (1.0, 2.0), (2.0, 1.0), (1.5, 1.8), (2.5, 2.5), (0.8, 1.2), (2.8, 1.6),
    (1.2, 3.0), (2.2, 2.9), (0.5, 2.4), (3.0, 2.2), (1.9, 0.6), (2.6, 3.3),
    # Northside estates (north-west)
    (1.0, 9.0), (2.0, 8.5), (1.5, 8.0), (2.0, 9.5), (0.6, 8.3), (2.8, 9.0),
    (1.2, 10.2), (2.5, 7.8), (0.9, 9.8), (3.0, 8.6), (1.7, 9.2), (2.3, 10.0),
]
K = 2
START_IDS = (0, 5, 30, 13, 20)   # stops used to start the centres (first K used)

POINT_MARKS = "abcde"    # a stop, shown as the letter of its cluster
DEPOT_MARKS = "ABCDE"    # the centroid (the proposed depot)
PLOT_WIDTH = 53
PLOT_HEIGHT = 21

DELAY = float(os.environ.get("PCEI_DELAY", "1.1"))   # seconds per frame
ANIMATE = DELAY > 0 and (sys.stdout.isatty() or os.environ.get("PCEI_ANIMATE") == "1")
_frame_height = 0        # lines of the frame currently on screen


def enable_ansi():
    """Windows consoles need to be told to understand cursor-movement codes."""
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            # 7 = ENABLE_PROCESSED_OUTPUT | WRAP_AT_EOL | VIRTUAL_TERMINAL_PROCESSING
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


def show(lines, hold=True):
    """Draw a frame, overwriting the previous one when animating."""
    global _frame_height
    if ANIMATE and _frame_height:
        sys.stdout.write(f"\x1b[{_frame_height}A")      # cursor up, back to the top
    for line in lines:
        sys.stdout.write(("\x1b[2K" if ANIMATE else "") + line + "\n")
    sys.stdout.flush()
    _frame_height = len(lines) if ANIMATE else 0
    if ANIMATE and hold:
        time.sleep(DELAY)


def release():
    """Stop overwriting: leave the last frame on screen and print below it."""
    global _frame_height
    _frame_height = 0


def assign(points, centroids):
    """Step 2: every point joins the cluster of its NEAREST centroid."""
    clusters = [[] for _ in centroids]
    for p in points:
        nearest = min(range(len(centroids)), key=lambda i: math.dist(p, centroids[i]))
        clusters[nearest].append(p)
    return clusters


def average(cluster):
    """Step 3: the new centroid is the mean x and the mean y of its members."""
    return (sum(x for x, _ in cluster) / len(cluster),
            sum(y for _, y in cluster) / len(cluster))


def spread(clusters, centroids):
    """Total squared distance from each point to its own centre.

    This is the score k-means is quietly minimising. It can only go down,
    which is why the algorithm always stops.
    """
    return sum(math.dist(p, centroids[i]) ** 2
               for i, cluster in enumerate(clusters) for p in cluster)


def spread_out_start(points, k):
    """Pick k starting centroids that are far apart from each other.

    Start at the point furthest from the middle, then repeatedly take the
    point furthest from everything chosen so far. Real tools do a random
    version of this ('k-means++'); doing it the greedy way keeps this
    script deterministic, so the class sees the same numbers every time.
    """
    middle = average(points)
    chosen = [max(points, key=lambda p: math.dist(p, middle))]
    while len(chosen) < k:
        chosen.append(max(points, key=lambda p: min(math.dist(p, c) for c in chosen)))
    return chosen


def frame(clusters, centroids, heading, caption, was=None):
    """Build one frame: a heading, an ASCII scatter chart, two caption lines.

    "was" is where the centres sat before this step; those cells are marked
    "+" so the class can see how far each centre has just jumped.
    Every frame is the same number of lines, so one can overwrite another.
    """
    all_points = [p for cluster in clusters for p in cluster]
    xs = [x for x, _ in all_points] + [x for x, _ in centroids]
    ys = [y for _, y in all_points] + [y for _, y in centroids]
    x_min, x_max = min(xs) - 0.5, max(xs) + 0.5
    y_min, y_max = min(ys) - 0.5, max(ys) + 0.5

    def column(x):
        return round((x - x_min) / (x_max - x_min) * (PLOT_WIDTH - 1))

    def row(y):
        # Row 0 is the TOP of the screen, so the highest y must come first.
        return round((y_max - y) / (y_max - y_min) * (PLOT_HEIGHT - 1))

    grid = [[" "] * PLOT_WIDTH for _ in range(PLOT_HEIGHT)]
    for i, cluster in enumerate(clusters):
        for x, y in cluster:
            grid[row(y)][column(x)] = POINT_MARKS[i]
    for x, y in (was or []):                      # where each centre just came from
        grid[row(y)][column(x)] = "+"
    for i, (x, y) in enumerate(centroids):        # centres drawn last, on top
        grid[row(y)][column(x)] = DEPOT_MARKS[i]

    lines = [heading, "      +" + "-" * PLOT_WIDTH + "+"]
    for r, line in enumerate(grid):
        if r == 0:
            label = f"{y_max:5.1f}"
        elif r == PLOT_HEIGHT - 1:
            label = f"{y_min:5.1f}"
        else:
            label = "     "
        lines.append(f"{label} |" + "".join(line) + "|")
    lines.append("      +" + "-" * PLOT_WIDTH + "+")
    lines.append(f"      {x_min:.1f} km east"
                 + " " * (PLOT_WIDTH - 22) + f"{x_max:.1f} km east")
    lines.append(f"      {' '.join(POINT_MARKS[:len(clusters)])} = stops,   "
                 f"{' '.join(DEPOT_MARKS[:len(clusters)])} = depot (centroid)")
    for line in caption:
        lines.append("      " + line)
    return lines


def run_kmeans(points, centroids, animate=True):
    """The whole algorithm: assign, move, repeat until the centres settle."""
    history = []
    owner = {}                                   # which cluster each stop was in
    for iteration in range(1, 20):
        clusters = assign(points, centroids)                 # step 2
        new_centroids = [average(c) for c in clusters]       # step 3
        sizes = " / ".join(f"{len(c):2d}" for c in clusters)
        history.append((iteration, sizes, spread(clusters, new_centroids), new_centroids))

        new_owner = {p: i for i, cluster in enumerate(clusters) for p in cluster}
        switched = sum(1 for p, i in new_owner.items() if owner.get(p, i) != i)
        moved = [math.dist(a, b) for a, b in zip(centroids, new_centroids)]

        if animate:
            # Frame 1 - step 2: stops have changed allegiance, centres have not moved.
            changed = ("every stop starts out unassigned" if iteration == 1
                       else f"{switched} stops changed cluster, {len(points) - switched} stayed put")
            show(frame(clusters, centroids,
                       f"  Pass {iteration}, step 2: every stop joins its NEAREST centre",
                       [f"cluster sizes {sizes}   "
                        f"total spread {spread(clusters, centroids):7.1f}",
                        changed]))
            # Frame 2 - step 3: centres jump to the average of their members.
            jumps = ",  ".join(f"{DEPOT_MARKS[i]} {d:.1f} km" for i, d in enumerate(moved))
            show(frame(clusters, new_centroids,
                       f"  Pass {iteration}, step 3: every centre MOVES to its cluster average",
                       [f"cluster sizes {sizes}   "
                        f"total spread {spread(clusters, new_centroids):7.1f}",
                        f"+ = where it was.  Moved:  {jumps}"],
                       was=centroids))
        owner = new_owner

        if new_centroids == centroids:                       # step 4
            break
        centroids = new_centroids
    if animate:
        release()
    return clusters, centroids, history


def print_history(history):
    print("  Pass   cluster sizes      total spread   centroids")
    for iteration, sizes, score, centroids in history:
        shown = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in centroids)
        print(f"   {iteration:2d}    {sizes}        {score:7.1f}      {shown}")
    print("  The last two rows are identical: nothing moved, so k-means stopped.")


if __name__ == "__main__":
    enable_ansi()
    print("=" * 62)
    print(f"k-means clustering: {len(POINTS)} delivery stops, k = {K} depots")
    print("=" * 62)
    print("The data has NO LABELS. k-means only ever sees 36 pairs of numbers.")
    if ANIMATE:
        print(f"The map below redraws itself every {DELAY:.1f}s. Watch the capital")
        print("letters - the depots - walk out to the three real areas, and the")
        print("'+' marks showing where each one jumped from.")
        print("Early on a centre can sit between two separate groups of stops and")
        print("own both of them. That is normal: the next pass pulls it to one.\n")
    else:
        print("Watch the capital letters - the depots - walk into position.")
        print("Early on a centre can own two separate groups of stops at once;")
        print("the next pass pulls it to one of them.\n")

    start = [POINTS[i] for i in START_IDS[:K]]
    print("Starting centroids - three of the stops, picked at random")
    print("(two of them happen to be in the harbour):")
    print("  " + ", ".join(f"({x:.1f}, {y:.1f})" for x, y in start) + "\n")
    clusters, centroids, history = run_kmeans(POINTS, start)

    print("\n" + "=" * 62)
    print("Every pass, in numbers")
    print("=" * 62)
    print_history(history)

    print("\n" + "=" * 62)
    print("Final depots")
    print("=" * 62)
    for i, cluster in enumerate(clusters):
        x, y = centroids[i]
        furthest = max(math.dist(p, centroids[i]) for p in cluster)
        print(f"  Depot {DEPOT_MARKS[i]} at ({x:4.1f}, {y:4.1f}) km   "
              f"{len(cluster):2d} stops   furthest stop {furthest:.1f} km")
    print("\n  Three natural areas, found without a single label.")

    # ------------------------------------------------------------------
    # The catch: where you start matters.
    # ------------------------------------------------------------------
    print("\n" + "=" * 62)
    print("The catch: a bad start gives a bad answer")
    print("=" * 62)
    print("Same stops, same algorithm - but all three centres start in the")
    print("harbour. k-means still 'finishes'. Look at what it decides.\n")

    bad_clusters, bad_centroids, bad_history = run_kmeans(POINTS, POINTS[:K], animate=False)
    for line in frame(bad_clusters, bad_centroids,
                      "  Where a bad start ends up",
                      [f"total spread {spread(bad_clusters, bad_centroids):7.1f}",
                       "two depots share the harbour, one covers the whole west"]):
        print(line)
    print()
    print(f"  Our start:  total spread {spread(clusters, centroids):.1f}")
    print(f"  Bad start:  total spread {spread(bad_clusters, bad_centroids):.1f}"
          "  <- far worse, and nothing warns you")
    if K == 3:
        print("  It has split the harbour in two and merged the whole west side.")

    # The fix: start the centres as far apart as possible.
    print("\n" + "-" * 62)
    print("The fix: choose starting centres that are far apart, then re-run.")
    far = spread_out_start(POINTS, K)
    print("  " + ", ".join(f"({x:.1f}, {y:.1f})" for x, y in far))
    far_clusters, far_centroids, far_history = run_kmeans(POINTS, far, animate=False)
    print(f"  Settled immediately, total spread "
          f"{spread(far_clusters, far_centroids):.1f} - no cluster stranded.")

    print("\n" + "=" * 62)
    print("Takeaways")
    print("=" * 62)
    print("  * k-means groups by DISTANCE to cluster centres.")
    print("  * You must choose k. It will never tell you k = 3 was right.")
    print("  * 'Total spread' never rises, so the algorithm always stops -")
    print("    but it can stop at a poor answer, so start the centres apart")
    print("    (or run it several times and keep the smallest spread).")
    print("  * Don't confuse it with k-NN: k-means = clustering (no labels),")
    print("    k-NN = classification (needs labels).")
