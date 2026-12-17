"""
PCEI Module 2 - Objective 2.1 (A, C, D)
Reinforcement learning: agent, environment, reward

One idea: in REINFORCEMENT learning an AGENT learns by TRIAL AND ERROR.
It takes ACTIONS in an ENVIRONMENT, receives REWARDS (or penalties),
and gradually learns which actions lead to the most reward.
No labeled examples are given - only rewards.

Example: a robot in a 6-cell corridor must learn to walk to the charger.

    cell:  0   1   2   3   4   5
          [R] [ ] [ ] [ ] [ ] [C]     R = robot start, C = charger (+10)
    every step costs -1, so shorter routes earn more reward.

Run:  python 2_1c_reinforcement_learning.py
Uses only the Python standard library.
"""

import random

random.seed(1)

N_CELLS = 6
GOAL = 5
ACTIONS = ["left", "right"]


def environment_step(state, action):
    """The ENVIRONMENT: returns (new_state, reward, finished)."""
    new_state = max(0, state - 1) if action == "left" else min(N_CELLS - 1, state + 1)
    if new_state == GOAL:
        return new_state, 10, True     # REWARD for reaching the charger
    return new_state, -1, False        # small PENALTY for every step


def run_episode(q, explore_rate, learning_rate=0.5, discount=0.9):
    """One attempt by the AGENT. It updates its value table q as it goes."""
    state, total_reward, steps, finished = 0, 0, 0, False
    while steps < 50:
        # Choose an action: sometimes explore randomly, otherwise use experience
        if random.random() < explore_rate:
            action = random.choice(ACTIONS)
        else:
            action = max(ACTIONS, key=lambda a: q[(state, a)])
        new_state, reward, finished = environment_step(state, action)

        # Learn: nudge the value of (state, action) towards what actually happened
        best_next = max(q[(new_state, a)] for a in ACTIONS)
        q[(state, action)] += learning_rate * (reward + discount * best_next - q[(state, action)])

        state, total_reward, steps = new_state, total_reward + reward, steps + 1
        if finished:
            break
    return total_reward, steps, finished


if __name__ == "__main__":
    print("Reinforcement learning: learn from REWARDS by trial and error")
    print("=" * 60)
    q = {(s, a): 0.0 for s in range(N_CELLS) for a in ACTIONS}  # agent's memory

    for episode in range(1, 21):
        explore = max(0.05, 1.0 - episode * 0.1)   # explore less as it learns
        reward, steps, finished = run_episode(q, explore)
        if episode in (1, 2, 3, 5, 10, 15, 20):
            outcome = f"reached charger in {steps:>2} steps" if finished else f"gave up after {steps} steps"
            print(f"Episode {episode:>2}: {outcome}, total reward {reward:>3}")

    policy = [max(ACTIONS, key=lambda a: q[(s, a)]) for s in range(GOAL)]
    print("\nLearned policy (best action in each cell):")
    print("  " + "  ".join(f"{s}:{a}" for s, a in enumerate(policy)))
    print("\nNobody told the robot 'go right' - it discovered it from rewards.")
    print("Agent = robot | Environment = corridor | Reward = +10 charger, -1 per step")
    print("Real uses: game-playing AI, robot control, recommendation tuning.")
