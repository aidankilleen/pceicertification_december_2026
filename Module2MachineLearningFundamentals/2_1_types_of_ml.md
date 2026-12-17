# 2.1 Distinguish Types of Machine Learning

**Examples:**

- `2_1a_supervised_learning.py`: learning from labeled fruit data
- `2_1b_unsupervised_learning.py`: grouping customers without labels
- `2_1c_reinforcement_learning.py`: a robot learning from rewards
- `2_1c_extra1_grid_world.py`: the same robot on a 2-D warehouse floor, animated
- `2_1c_extra2_moved_charger.py`: move the charger and the same robot fails - what it did not learn
- `2_1d_match_task_to_learning_type.py`: choosing the right type for a task

**Syllabus keywords:** supervised learning, unsupervised learning, reinforcement learning, classification, clustering, agent, reward, environment

---

## The three types at a glance (2.1.A)

| | Supervised | Unsupervised | Reinforcement |
|---|---|---|---|
| Learns from | **Labeled** examples | **Unlabeled** data | **Rewards and penalties** from actions |
| Goal | Predict the label for new inputs | Discover structure or groups | Learn a strategy (policy) that maximises reward |
| Typical tasks | Classification, regression | Clustering, segmentation, anomaly detection | Game playing, robot control |
| Needs a human to… | Label the training data | Interpret the groups found | Design the reward |
| Analogy | Studying with an answer key | Sorting a box of photos into piles | Learning to ride a bike by trying |

## Supervised learning

Each training example has **features** (inputs) and a **label** (the correct answer). The algorithm learns how features map to labels.

- **Classification:** the label is a category, such as spam / not spam or apple / orange.
- **Regression:** the label is a number, such as a house price or tomorrow's temperature.

**In the code (`2_1a`):** the model learns the "typical" apple and orange (the average weight and smoothness of each) from labeled fruit. A new fruit gets the label of the closest typical fruit. The 180 g fruit with smoothness 6 is a borderline case. The model still gives an answer, but with less certainty.

## Unsupervised learning

There are **no labels**. The algorithm groups similar items together, or finds unusual ones.

**In the code (`2_1b`):** customers are split into two groups by visits and spend. The algorithm does not know what the groups *mean*. A person decides they are "occasional shoppers" and "loyal big spenders".

## Reinforcement learning (2.1.D)

| Component | Meaning | In `2_1c` |
|---|---|---|
| **Agent** | The learner and decision-maker | The robot |
| **Environment** | The world the agent acts in | The 6-cell corridor |
| **State** | The current situation | Which cell the robot is in |
| **Action** | What the agent can do | Move left or right |
| **Reward** | Feedback after each action | +10 at the charger, −1 for every step |
| **Policy** | The learned strategy | "In every cell, go right" |

In early episodes the robot wanders randomly (exploration), and in episode 2 it gives up after 50 steps. By episode 10 it reaches the charger in the minimum 5 steps every time. **Nobody told it the answer.** It discovered the answer from rewards.

### Watching it learn on a 2-D grid (`2_1c_extra1`)

`2_1c_extra1_grid_world.py` is the same algorithm in a bigger environment, drawn on screen so the class can watch the learning happen. The robot is on a 5 x 9 warehouse floor with shelving it cannot drive through, a puddle it can, and a charger in the far corner.

| Component | In `2_1c_extra1` |
|---|---|
| **State** | The square the robot is on (row, column) |
| **Actions** | Up, down, left, right - four instead of two |
| **Reward** | +20 at the charger, -1 for every move, -10 for the puddle |
| **Policy** | An arrow on every square saying which way to go |

The floor is redrawn in place, one frame per move. Episode 1 is a random stumble that gives up after 80 moves with a reward of -116. By episode 100 the robot drives straight to the charger in 12 moves for a reward of +9 - and 12 is the shortest route there is.

The puddle is the interesting part. There is a 12-move route **through** the puddle and a 12-move route **around** it: the same length, so only the reward can tell them apart. The -10 is enough, and the robot learns to go round. **Change the reward and you change the behaviour** - designing the reward is the hard part of real reinforcement learning.

The script also prints the learned **value** of every square. The numbers rise steadily towards the charger, which is the robot's map of "how good is it to be standing here" - a map it built purely out of rewards.


## Matching tasks to types (2.1.B, 2.1.C)

| Clue in the question | Learning type |
|---|---|
| "historical examples marked…", "labelled", "predict", "classify" | Supervised |
| "group", "segment", "find patterns", "no labels", "unusual" | Unsupervised |
| "agent", "reward", "trial and error", "game", "learns by playing" | Reinforcement |

Real-world examples:

- **Supervised:** spam filters, medical diagnosis from labelled scans, credit scoring, house-price prediction.
- **Unsupervised:** customer segmentation, grouping news articles by topic, fraud anomaly detection.
- **Reinforcement:** chess and Go engines (AlphaGo), robot locomotion, tuning traffic lights.

## Try it yourself

1. In `2_1a`, add a heavy, bumpy "grapefruit" (300 g, smoothness 2) to the training data. What does the model need before it can predict grapefruit?
2. In `2_1b`, add a customer `"Ivy": (6, 50)`. Which group does Ivy join?
3. In `2_1c`, change the step penalty from `-1` to `0`. Does the robot still learn the *shortest* route? Why?
4. In `2_1c_extra1`, set `PUDDLE_REWARD` to `-1`. Which route does the robot pick now, and why did it change?

## Exam tips

- **Classification → supervised. Clustering → unsupervised. Agent + reward → reinforcement.**
- Labels are the deciding factor between supervised and unsupervised learning.
- Know the RL vocabulary: agent, environment, action, reward.

## Check your understanding

1. A streaming service groups viewers with similar habits, with no predefined categories. Which type of learning is this?
2. What is the "reward" for a program learning to play chess?
3. A bank has 10 years of loan records marked "repaid" or "defaulted". Which type of learning fits?

<details><summary>Answers</summary>

1. Unsupervised learning (clustering).
2. For example +1 for a win, −1 for a loss, 0 for a draw. The reward usually only arrives at the end of the game.
3. Supervised learning (classification). The records are labeled.
</details>
