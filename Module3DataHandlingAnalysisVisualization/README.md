# Module 3 – Data Handling, Analysis and Visualization

**PCEI-30-01 exam weight:** Block 3 – 16.5% (6 of 36 questions)

By the end of this module you should be able to:

- read and write CSV, JSON and text files, and hold a dataset in Python structures
- clean messy data: missing values, type mismatches, formatting errors, duplicates
- summarise numbers (mean, median, min, max) and categories (frequency counts)
- group, sort and summarise small datasets with loops and comprehensions
- treat a list of numbers as a vector, and measure similarity with Euclidean, Manhattan and cosine
- normalise features, and explain when scaling is necessary
- load, filter, select and restructure data with pandas
- tell feature selection from feature extraction
- draw line charts, bar charts, histograms and scatter plots with matplotlib, properly labelled
- judge whether a dataset is fit to train on at all

**From this module on, pandas and matplotlib are allowed.** Module 2 (objective 2.4) is the one
that requires plain Python. Objectives 3.1, 3.2, 3.3 and 3.6 here still use the standard library
only, so you can see what pandas is doing for you.

## Contents

| Objective | Notes | Python examples (one idea each) |
|---|---|---|
| 3.1 Handle and process data | [3_1_handling_data.md](3_1_handling_data.md) | `3_1a_read_write_csv.py`<br>`3_1b_read_write_json_text.py`<br>`3_1c_lists_of_dictionaries.py`<br>`3_1d_nested_structures.py`<br>`3_1e_fixing_inconsistencies.py`<br>`3_1f_type_conversion.py` |
| 3.2 Analyze numerical and categorical data | [3_2_analysing_data.md](3_2_analysing_data.md) | `3_2a_basic_statistics.py`<br>`3_2b_frequency_counts.py`<br>`3_2c_grouping_summarising.py`<br>`3_2d_sorting_by_attribute.py`<br>`3_2e_finding_patterns.py`<br>`3_2f_math_module.py` |
| 3.3 Numerical data and distances | [3_3_vectors_and_distances.md](3_3_vectors_and_distances.md) | `3_3a_lists_as_vectors.py`<br>`3_3b_euclidean_manhattan.py`<br>`3_3c_cosine_similarity.py`<br>`3_3d_normalisation.py`<br>`3_3e_feature_sets.py`<br>`3_3f_why_scaling_matters.py` |
| 3.4 Organize and prepare data for ML | [3_4_preparing_data.md](3_4_preparing_data.md) | `3_4a_pandas_loading.py`<br>`3_4b_filtering_rows.py`<br>`3_4c_selecting_columns.py`<br>`3_4d_combining_restructuring.py`<br>`3_4e_feature_selection_vs_extraction.py`<br>`3_4f_preparation_before_training.py` |
| 3.5 Visualize data | [3_5_visualisation.md](3_5_visualisation.md) | `3_5a_line_chart.py`<br>`3_5b_bar_chart.py`<br>`3_5c_histogram.py`<br>`3_5d_customising_charts.py`<br>`3_5e_choosing_chart_type.py`<br>`3_5f_charts_for_data_quality.py` |
| 3.6 Importance of data quality | [3_6_data_quality.md](3_6_data_quality.md) | `3_6a_data_quality_audit.py`<br>`3_6b_bad_data_bad_predictions.py`<br>`3_6c_preprocessing_pipeline.py`<br>`3_6d_dataset_suitability.py` |

Sample data is in `data/` — see [data/README.md](data/README.md). It is synthetic teaching data,
safe to break and rebuild.

## Running the examples

Run any example from this folder:

```
python 3_1a_read_write_csv.py
```

- **Requirements:** Python 3.10+, plus `pandas` and `matplotlib` for objectives 3.4 and 3.5
  (`pip install pandas matplotlib`).
- The 3.5 scripts save a PNG into `charts/` **and** open a window. Set `PCEI_SHOW=0` to save
  without opening one — useful when running them all in a row.
- Scripts that write files put them in `output/`. Both `charts/` and `output/` are regenerated, so
  deleting them is safe.

## The thread running through this module

Objectives 3.1 and 3.2 get the data in and describe it. 3.3 turns it into numbers a model can use.
3.4 does the same work at scale with pandas. 3.5 shows you what you have. 3.6 asks the question
that should have come first: **is this data good enough to use at all?**

That last question is the one the exam cares most about, and the one most often skipped in practice.

## Module 3 glossary

| Term | Meaning |
|---|---|
| CSV | Comma-separated text file; every value read from it is a string |
| JSON | Nested text format that preserves types (numbers, booleans, null, lists) |
| List of dictionaries | The standard plain-Python shape for a table: one dict per row |
| Nested structure | Data inside data — a dict holding dicts or lists |
| Type conversion | Turning `"88"` into `88` with `int()` / `float()` |
| Missing value | A value that isn't there; recorded as `None` or `NaN`, never as `0` |
| Mean / median | Average / middle value; the median is robust to outliers |
| Frequency count | How often each category appears (`collections.Counter`) |
| Grouping | Collecting rows by a key, then summarising each group |
| Vector | A list of numbers describing one item, one feature per position |
| Euclidean distance | √Σ(a−b)² — straight-line distance |
| Manhattan distance | Σ\|a−b\| — distance along the grid |
| Cosine similarity | Similarity of direction, ignoring size; used for text |
| Normalisation (min-max) | Rescaling a column to 0–1: `(x − min) / (max − min)` |
| Standardisation (z-score) | Rescaling to mean 0, standard deviation 1 |
| DataFrame | The pandas table type; a column of it is a Series |
| Boolean mask | A column of True/False used to filter rows |
| Merge / concat | Join tables on a key / stack rows together |
| Flattening | Turning nested records into flat rows |
| Feature selection | Keeping a subset of the existing columns |
| Feature extraction | Building new columns out of the existing ones (PCA, bag of words) |
| One-hot encoding | One 0/1 column per category (`pd.get_dummies`) |
| Histogram | Bars showing how one numeric column is distributed |
| Scatter plot | Points showing the relationship between two numeric columns |
| Outlier | A value far outside the normal range; often an error code |
| Class imbalance | One class far rarer than another, which makes accuracy misleading |
| Drift | Live data no longer resembling the training data |
| Preprocessing pipeline | The cleaning steps as ordered, reusable functions |
| Data leakage | Letting information from the test set influence preparation or training |
