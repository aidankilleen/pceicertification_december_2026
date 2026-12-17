# Module 2 – Machine Learning Fundamentals

**PCEI-30-01 exam weight:** Block 2 – 16.5% (6 of 36 questions)

By the end of this module you should be able to:

- name the three types of machine learning
- describe the ML workflow
- recognise the common algorithm families and how each makes predictions
- write simple ML logic in plain Python
- evaluate a model with accuracy, a confusion matrix, precision and recall

Every example uses **only the Python standard library**. The syllabus (2.4) expects you to build ML-like programs *without* frameworks.

One deliberate exception: the optional extension folder `2_3gh_customer_segmentation/` needs numpy, pandas and matplotlib, because its whole point is animated pictures of clustering - k-means segmenting customers, and k-means failing beside DBSCAN. Both algorithms in it are still written by hand.

The other optional extension, `2_3ij_spam_filter/`, needs **nothing installed** - its live spam meter is built with `tkinter`, which ships with Python. It has its own folder only because it carries a 262-message dataset.

## Contents

| Objective | Notes | Python examples (one idea each) |
|---|---|---|
| 2.1 Types of machine learning | [2_1_types_of_ml.md](2_1_types_of_ml.md) | `2_1a_supervised_learning.py`<br>`2_1b_unsupervised_learning.py`<br>`2_1c_reinforcement_learning.py`<br>`2_1c_extra1_grid_world.py` *(animated 2-D grid)*<br>`2_1c_extra2_moved_charger.py` *(what it did not learn)*<br>`2_1d_match_task_to_learning_type.py` |
| 2.2 The ML workflow | [2_2_ml_workflow.md](2_2_ml_workflow.md) | `2_2a_ml_workflow_pipeline.py`<br>`2_2b_train_test_split.py`<br>`2_2c_common_data_issues.py` |
| 2.3 Common ML algorithms | [2_3_ml_algorithms.md](2_3_ml_algorithms.md) | `2_3a_linear_model.py`<br>`2_3b_decision_tree.py`<br>`2_3c_k_nearest_neighbours.py`<br>`2_3c_extra1_irish_house_prices_knn.py` *(real data)*<br>`2_3c_extra2_choosing_k_house_prices.py` *(real data)*<br>`2_3d_k_means_clustering.py`<br>`2_3gh_customer_segmentation/` *(optional extension - animated, needs packages)*<br>&nbsp;&nbsp;`2_3g_segmentation_animation.py`<br>&nbsp;&nbsp;`2_3h_dbscan_vs_kmeans.py`<br>`2_3e_naive_bayes.py`<br>`2_3ij_spam_filter/` *(optional extension - 262 messages, live window)*<br>&nbsp;&nbsp;`2_3i_spam_corpus.py`<br>&nbsp;&nbsp;`2_3j_live_spam_meter.py`<br>`2_3f_match_algorithm_to_problem.py` |
| 2.4 Simple ML logic in Python | [2_4_simple_ml_logic.md](2_4_simple_ml_logic.md) | `2_4a_rule_based_classifier.py`<br>`2_4b_euclidean_distance.py`<br>`2_4c_grouping_values.py`<br>`2_4d_rule_based_sentiment.py`<br>`2_4e_knn_classifier.py` |
| 2.5 Evaluating ML models | [2_5_model_evaluation.md](2_5_model_evaluation.md) | `2_5a_accuracy.py`<br>`2_5b_confusion_matrix.py`<br>`2_5c_precision_recall.py`<br>`2_5d_false_positives_negatives.py`<br>`2_5e_overfitting_underfitting.py` |

Real data used by the extra examples is in `data/` (see [data/README.md](data/README.md)).

Run any example from this folder, for example `python 2_1a_supervised_learning.py`.

## Module 2 glossary

| Term | Meaning |
|---|---|
| Supervised learning | Learning from labeled examples (inputs plus correct answers) |
| Unsupervised learning | Finding structure, usually groups, in unlabeled data |
| Reinforcement learning | An agent learns by trial and error from rewards and penalties |
| Classification | Predicting a category (spam / not spam) |
| Regression | Predicting a number (a price) |
| Clustering | Grouping similar items without labels |
| Reward | The feedback signal an RL agent tries to maximise |
| Training set / test set | Data used to build the model / data held back to check it |
| Outlier | A value far outside the normal range |
| Linear model | Predicts with a straight-line formula |
| Decision tree | Predicts by following a chain of yes/no questions |
| k-NN | Classifies by a vote of the k most similar labeled examples |
| k-means | Splits unlabeled data into k clusters around centre points |
| Naive Bayes | Classifies by probability, often of words, assuming features are independent |
| Euclidean distance | Straight-line distance between two lists of numbers |
| Accuracy | Correct predictions ÷ all predictions |
| Confusion matrix | A table of actual vs predicted labels (TP, FP, FN, TN) |
| Precision | TP ÷ (TP + FP): when the model says yes, how often it is right |
| Recall | TP ÷ (TP + FN): of all real yes cases, how many the model found |
| Overfitting | The model memorises training data: good on training, poor on test |
| Underfitting | The model is too simple: poor on training and on test |
