# 3.5 Visualize Data Using Python

**Examples:**

- `3_5a_line_chart.py`: change over time, one series and two
- `3_5b_bar_chart.py`: comparing categories, `bar` and `barh`
- `3_5c_histogram.py`: four distribution shapes and what each means
- `3_5d_customising_charts.py`: the same chart bare, then finished
- `3_5e_choosing_chart_type.py`: line / bar / histogram / scatter, side by side
- `3_5f_charts_for_data_quality.py`: outliers, imbalance, missing data, drift

Every script saves a PNG into `charts/` and then opens a window.
Set `PCEI_SHOW=0` to save without opening one (useful when running them all).

**Syllabus keywords:** Matplotlib, line chart, bar chart, histogram, titles, labels, legends, visualization, distribution, patterns

---

## The four basic charts (3.5.A)

```python
import matplotlib.pyplot as plt
plt.plot(x, y)        # line
plt.bar(x, heights)   # bar     (barh for horizontal)
plt.hist(values, bins=30)       # histogram
plt.scatter(x, y)     # scatter
plt.show()            # or fig.savefig("chart.png")
```

`fig, axes = plt.subplots(2, 2)` gives a grid; then call `ax.plot(...)`, `ax.set_title(...)` on
each panel instead of `plt.`.

## Customising (3.5.B)

| Add | Call |
|---|---|
| Title | `ax.set_title("...")` |
| Axis labels **with units** | `ax.set_xlabel()`, `ax.set_ylabel()` |
| Legend | `ax.plot(..., label="x")` then `ax.legend()` |
| Style | `color=`, `marker="o"`, `linestyle="--"`, `linewidth=2` |
| Grid | `ax.grid(True, alpha=0.3)` |
| Axis range | `ax.set_ylim(0, 100)` |
| Callout | `ax.annotate("...", xy=..., xytext=..., arrowprops=...)` |

**Before it leaves your screen:** title · both axes labelled with units · legend if more than one
series · numeric axis starting at zero · readable on its own · colour not the only distinction.

## Reading a chart (3.5.C)

Histogram shapes, from `3_5c`:

| Shape | Looks like | Means |
|---|---|---|
| Bell (normal) | one central hump | mean ≈ median |
| Right-skewed | long tail to the right | mean **above** median |
| Bimodal | two humps | two populations mixed together |
| Outliers | one tiny far-off bar | a few values stretch the whole axis |

> A large gap between **mean and median** is a one-line signal that the data is skewed or holds
> outliers. The histogram shows you which.

## Choosing the chart (3.5.D)

| Question | Chart |
|---|---|
| How does it change over time? | **Line** |
| Which category is biggest? | **Bar** |
| What does this one column look like? | **Histogram** |
| Do two numeric columns move together? | **Scatter** |
| Spread and outliers across groups? | Box plot |

- **Bar vs histogram:** bar = one bar per *category*, with gaps; histogram = bars are *ranges* of
  one numeric column, and they touch.
- Avoid pie charts beyond three slices — people judge angles badly.
- Never use a line chart for unordered categories: the line implies a journey that doesn't exist.

## Charts for data quality and ML readiness (3.5.E)

`3_5f` plants four faults that a table hides and a chart exposes:

1. **Outliers** — a sensor writing `-999` for "no reading". It drags the mean from 21.0 °C to about −4 °C.
2. **Class imbalance** — 940 ok vs 60 fraud. A model that always says "ok" is 94% accurate and useless.
3. **Missing values** — 41% of `income` absent. Ask *why* before filling: if higher earners skip the
   question, the gap is not random and the mean builds that bias in.
4. **Drift** — training data centred on 40, live data on 62. The model was trained on a world that
   no longer exists.

> **The habit:** a histogram for every numeric column and a count bar chart for every category
> column, before any modelling. Two minutes, and it catches most of what goes wrong later.

## Try it yourself

1. In `3_5a`, add rainfall as a third line. Does the chart still read clearly? What would you do
   instead?
2. In `3_5b`, change `set_ylim(0, 100)` to `set_ylim(70, 95)`. How much bigger does the gap look?
   That is how misleading charts are made.
3. In `3_5c`, try `bins=5` and `bins=100` on the bimodal panel. At which point do the two peaks
   disappear?
4. In `3_5e`, draw a box plot of score by year group and say what it adds over the bar chart.

## Exam tips

- **Histogram** = distribution of one numeric column. **Bar chart** = comparison across categories.
  This pairing is asked often.
- A legend is needed as soon as there is more than one series.
- Truncating the y-axis exaggerates differences — recognise it as a misleading chart.
- A scatter plot shows **association, never causation**.

## Check your understanding

1. You want to show how many students fall into each 10-mark band. Which chart?
2. You want to compare average score across four schools. Which chart?
3. A chart shows two lines but no legend. What is wrong and how do you fix it?
4. Why might a bar chart whose y-axis starts at 70 be misleading?

<details><summary>Answers</summary>

1. A histogram — the bands are ranges of one numeric column.
2. A bar chart — four separate categories.
3. The reader can't tell the series apart. Pass `label=` to each `plot()` and call `legend()`.
4. The visible bar heights no longer represent the values, so small differences look large.
</details>
