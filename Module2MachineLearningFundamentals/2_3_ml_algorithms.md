# 2.3 Identify Common Machine Learning Algorithms and Their Uses

**Examples:**

- `2_3a_linear_model.py`: predicting house prices with a straight line
- `2_3b_decision_tree.py`: loan decisions as a chain of yes/no questions
- `2_3c_k_nearest_neighbours.py`: cat or dog, by a vote of the nearest neighbours
- `2_3d_k_means_clustering.py`: grouping 36 delivery stops around 3 depots, with an ASCII map of every pass
- `2_3gh_customer_segmentation/`: the same algorithm animated on 360 customers, and a k-means-vs-DBSCAN comparison *(optional extension - needs numpy, pandas, matplotlib)*
- `2_3e_naive_bayes.py`: spam detection with word probabilities
- `2_3ij_spam_filter/`: the same model on 262 messages, measured, plus a live spam meter you type into *(optional extension - standard library only)*
- `2_3f_match_algorithm_to_problem.py`: choosing an algorithm for a problem

**Syllabus keywords:** linear models, decision trees, k-nearest neighbors, k-means clustering, Naive Bayes, prediction, classification, clustering

---

## Summary table (2.3.A, 2.3.B)

| Algorithm | Problem type | Labels? | How it predicts (2.3.C) |
|---|---|---|---|
| **Linear model** | Regression (numbers) | Yes | A learned **formula**: `y = slope × x + intercept` |
| **Decision tree** | Classification (or regression) | Yes | Follows learned **rules**, one yes/no question at a time |
| **k-Nearest Neighbours** | Classification | Yes | **Distance**: a vote among the k most similar examples |
| **k-means** | Clustering | **No** | **Distance** to the nearest cluster centre |
| **Naive Bayes** | Classification, especially text | Yes | **Probability**: which label makes these features most likely |

## Linear models

A linear model fits the **best straight line** through the data. "Best" means the line with the smallest squared errors (least squares).

**In `2_3a`:** `price = 2.62 × area + 46.8`. Each extra m² adds about €2,600. A new 100 m² house is predicted at about €309k.

- **Strengths:** simple, fast, and the slope is easy to interpret.
- **Weakness:** it can only capture straight-line relationships.

## Decision trees

A decision tree is a flowchart of questions. At each node the algorithm chooses the question that **best separates** the labels in the training data.

**In `2_3b`:** the first question is learned from data (an income split at 31k, which the tree rounds to 30k). Each applicant's decision path is printed, so you can see exactly *why* Declan was referred to a human.

- **Strength:** highly **explainable**.
- **Weakness:** deep trees can overfit (memorise) the training data.

## k-Nearest Neighbours (k-NN)

1. Measure the distance from the new item to every known item.
2. Take the **k** closest.
3. Use the majority label among them.

**In `2_3c`:** the new animal's 3 nearest neighbours are all cats, so the prediction is cat.

- k-NN does no real training. It stores the data, which makes prediction slow on large datasets.
- Use an **odd k** for two classes to avoid tied votes.
- Features must be on similar scales (Module 3: normalisation).

## k-means clustering

1. Choose **k** starting centres.
2. Assign each point to its nearest centre.
3. Move each centre to the average of its points.
4. Repeat until the centres stop moving.

**In `2_3d`:** 36 unlabelled delivery stops, `k = 3`. Starting from three stops picked at random - two of which happen to be in the harbour - the centres take 4 passes to settle on the three natural areas - 12 stops each, every stop within 1.5 km of its depot. The script **animates** an ASCII map, redrawing it in place with two frames per pass - one for step 2 (stops change allegiance) and one for step 3 (centres move, with `+` marking where each came from) - so you can watch the depots (`A B C`) walk out to the three real areas while the stops (`a b c`) switch sides. Run it with `PCEI_DELAY=0.3` to speed the frames up, or `PCEI_DELAY=0` to turn the animation off and print every frame instead.

Each pass is scored by the **total spread** - the sum of squared distances from every stop to its own centre. That is the number k-means is minimising. It never rises, which is why the algorithm always stops. The run ends with the figure for every pass: **407.0, 108.4, 42.3, 42.3**. Most of the work happens in pass 1, when the centre that started in the harbour is dragged 4.3 km across the city to the old town.

> **If a cluster looks wrong mid-run, it probably isn't.** In the early passes one centre often sits *between* two separate groups and owns both, so you see one letter in two places on the map. The next pass pulls it to one group and a different centre picks up the other.

**The catch, also in `2_3d`:** re-run with all three centres starting in the harbour and k-means still "finishes" - on a worse answer. It splits the harbour in two and merges the entire west of the city into one cluster: total spread **328.0** against **42.3** for the good run. Nothing warns you. Real tools guard against this by spreading the starting centres out (**k-means++**) and by running the whole thing several times, keeping the result with the smallest spread.

**Seeing it on a real job:** the extension folder `2_3gh_customer_segmentation/` runs the same algorithm on 360 loyalty-card customers and *animates* it - the centres glide, and the shaded territory behind the dots shows the segment rule changing as they move. It also covers the one thing `2_3d` cannot: when features are on different scales (visits vs euro), you must **standardise** first or the biggest column decides everything.

**Is k-means the only way to cluster?** No - and `2_3h` in that folder is the demonstration: on ring-shaped data k-means cuts both rings in half and reports a perfectly respectable score, while DBSCAN recovers the rings and labels the outliers as noise. Other families worth naming if asked: **hierarchical** (merge the closest pair repeatedly; no k up front), **Gaussian mixtures** (soft, probability-based), **mean shift** and **spectral**. The syllabus only tests k-means, so treat the rest as enrichment.

> **Don't confuse them:** **k-NN** = classification (supervised, needs labels). **k-means** = clustering (unsupervised, no labels). In k-NN, *k* is the number of neighbours. In k-means, *k* is the number of clusters.

## Naive Bayes

Naive Bayes counts how often each feature (word) appears with each label, then picks the label with the highest probability. It is "naive" because it treats every word as independent of the others.

### The rule it applies

Bayes' theorem, rearranged into something you can compute by counting:

```
score(spam) = P(spam) x P(word1|spam) x P(word2|spam) x ...
score(ham)  = P(ham)  x P(word1|ham)  x P(word2|ham)  x ...
```

Work out both, pick the larger. Each piece is a count divided by a total:

- **P(spam)** - the *prior*: how many training messages were spam (here 4 of 8, so 0.5).
- **P(word|spam)** - of all the words in spam messages, how often was it this one?

Everything else in the script is bookkeeping around those multiplications.

### What the code does

| Function | Its job |
|---|---|
| `tokenise()` | lower-case the text, strip punctuation, return a list of words |
| `train()` | count words per label, count messages per label, collect the vocabulary. One pass; there is no fitting step |
| `word_prob()` | P(word \| label), with the +1 smoothing. Defined once, used by both the scorer and the printed table |
| `score()` | log P(label) plus the log of each word's probability |
| `classify()` | score both labels, turn the two scores back into percentages that add to 1, return the winner |

**In `2_3e`:** trained on 8 messages (4 spam, 4 ham), vocabulary 27 words.

| Message | Prediction | Probability |
|---|---|---|
| "free prize now" | spam | 98% |
| "FREE PRIZE NOW!!!" | spam | 98% (same message, shouted) |
| "meeting on friday" | ham (not spam) | 94% |
| "free lunch friday" | ham | 55% (a close call) |

The script prints the **multiplication word by word**, which is where the understanding
happens. For "free lunch friday":

| word | seen in spam | seen in ham | P(w\|spam) | P(w\|ham) | favours |
|---|---|---|---|---|---|
| free | 3 | 0 | 0.0909 | 0.0213 | spam, 4.3x |
| lunch | 0 | 1 | 0.0227 | 0.0426 | ham, 1.9x |
| friday | 0 | 2 | 0.0227 | 0.0638 | ham, 2.8x |
| (prior) | | | 0.5000 | 0.5000 | neither |
| **multiplied** | | | **2.35e-05** | **2.89e-05** | ham, narrowly |

Every probability is a **count over a total**. There is no fitting and no iteration - one
pass of counting and the model exists, which is why Naive Bayes is the fastest thing in this
module.

**The `+ 1` on every count** is Laplace smoothing, and it is the line to pause on. "lunch"
never appears in spam, so its true count is 0 - and one zero would make the whole product
zero, letting a single unknown word veto all the other evidence. Adding 1 everywhere prevents
that; the denominator gains the vocabulary size to match.

**Tokenising comes first.** `tokenise()` lower-cases the text and strips punctuation from
the ends of each word, so "FREE", "free" and "free!" are one word rather than three. Miss that
step and "FREE PRIZE NOW!!!" matches *nothing* in the vocabulary - every word is unknown, the
+1 smoothing is all that is left, and the model decides on no evidence. With it, the shouted
message scores identically to the quiet one. It is one line of code that decides whether the
classifier works at all, which is why tokenisation gets its own objective later (4.3).

**The logs** are only numerical safety. Multiplying 30 numbers near 0.02 underflows; adding
their logs does not, and gives the same ranking.

- **Strengths:** fast, works with little data, and is a classic choice for spam filters.
- **Read the percentages with suspicion.** 98% is not a real 98%. "Naive" means the words are
  treated as independent, so evidence that overlaps ("free" and "prize" travel together) gets
  counted twice over. The *ranking* survives this; the number should not be quoted.

**Want to see it on real-sized data?** `2_3ij_spam_filter/` runs this exact model over 262
messages, holds a quarter back and measures it (95.4% accurate, 2 false positives), then puts
it behind a window you can type into - the "spamminess" gauge moves on every keystroke, and
you can label a phrase as spam or ham and watch the model retrain in front of the class.
It needs nothing installed. Optional on the timetable.

## Extra real-world example: Irish house prices with k-NN

**Examples:**

- `2_3c_extra1_irish_house_prices_knn.py`: estimate an area's house price from its neighbours
- `2_3c_extra2_choosing_k_house_prices.py`: find the best k by testing every area

**Data:** real CSO median house prices for all **139 Eircode areas**, 12 months to September 2026. Details are in [`data/README.md`](data/README.md).

### k-NN regression: predicting a number

The k-NN above *classifies* by a vote. k-NN can also predict a **number** by taking the **average** of the neighbours' values. This is **k-NN regression**.

```python
neighbours = sorted(areas, key=lambda a: distance_km(lat, lon, a["lat"], a["lon"]))[:k]
estimate = sum(a["price"] for a in neighbours) / k
```

The only feature is **location**. It encodes the estate agent's rule, "location, location, location".

**Results from `extra1` (k = 3), hiding each area's real price:**

| Area | Real median | k-NN estimate | Why? |
|---|---|---|---|
| N91 Mullingar | €347,500 | €351,500 (+1%) | Similar to its neighbours, so the estimate is excellent |
| H71 Clifden | €300,000 | €280,000 (−7%) | Remote, but its neighbours are similar west-of-Ireland towns |
| H91 Galway | €428,000 | €345,833 (−19%) | A **city** surrounded by cheaper country towns |
| R95 Kilkenny | €360,000 | €270,000 (−25%) | Same problem |
| D06 Dublin 6 | €756,000 | €637,554 (−16%) | One of the priciest areas; its neighbours include cheaper Dublin 2 |

Part 2 of the script estimates prices for places that are *not* their own Eircode area, such as Maynooth, Ballyjamesduff and Lahinch. Delegates can add their own home town's latitude and longitude.

### Converting features to the same scale

Latitude and longitude are in degrees, but in Ireland one degree of longitude is only about **66 km**, while one degree of latitude is about **111 km**. The scripts convert both to **km** before measuring distance. Otherwise east–west distances would count for too much. This is a small preview of *feature scaling* (Module 3).

### Choosing k with leave-one-out (`extra2`)

Hide each of the 139 areas in turn, predict it from the other 138, and average the errors:

| k | Average error |
|---|---|
| 1 | €68,215 |
| 3 | €55,773 |
| **5** | **€53,471 (best)** |
| 20 | €67,026 |
| 138 (all) | €107,362 |

- **Small k:** the estimate copies one neighbour, including its quirks. This is like **overfitting**.
- **Huge k:** every estimate drifts towards the national average. This is **underfitting**.
- The best k is somewhere in between, and **you find it by testing**, not by guessing.

The biggest misses are **A41 Ballyboughal** (real €865,000, a small area with an unusually high median) and its neighbours **Balbriggan** and **Drogheda**, whose estimates it inflates. One unusual data point spreads its error to its neighbours.

### Discussion questions

1. Which areas would you expect k-NN to estimate badly *before* you run the script? Why?
2. What extra features (beyond location) would make the estimates better?
3. Would you trust this model to value *your* house? What would you need to know first?

## Try it yourself

1. In `2_3c`, change `k = 3` to `k = 5`. Does the prediction change? Why might the 8 kg dog matter?
2. In `2_3d`, set `K = 2`, then `K = 4`, and change `START_IDS` to pick different starting stops. Which areas merge or split? Does the total spread always fall as you raise k - and if it does, why is "pick the k with the smallest spread" bad advice?
3. In `2_3e`, add more training messages containing "lunch" labelled ham. How does "free lunch friday" change?

## Exam tips

- Match: **k-NN → classification**, **k-means → clustering**, **linear → numbers**, **Naive Bayes → text**, **decision tree → explainable rules**.
- Know how each one predicts: **formula, rules, distance, probability**.

## Check your understanding

1. Which algorithm would you use to split customers into 5 segments, without labels?
2. A regulator requires that every automated decision can be explained step by step. Which algorithm suits this best?
3. How does k-NN decide the label of a new point?

<details><summary>Answers</summary>

1. k-means clustering (k = 5).
2. A decision tree.
3. It finds the k closest labeled examples by distance and takes a majority vote of their labels.
</details>
