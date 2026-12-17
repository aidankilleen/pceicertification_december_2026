"""
PCEI Module 2 - Objective 2.1 (A, C, D)
Reinforcement learning on a 2-D grid: watch the robot find the charger

One idea: the same REINFORCEMENT learning idea as 2_1c, but the
ENVIRONMENT is now a 2-D warehouse floor instead of a corridor. The
AGENT (a robot) has four ACTIONS (up, down, left, right), its STATE is
the square it stands on, and it learns a POLICY by TRIAL AND ERROR from
REWARDS alone: +20 at the charger, -1 for every step, -10 for driving
through a puddle. Nobody ever shows it the route.

The floor is redrawn in place so the class WATCHES the learning happen:
episode 1 is a random stumble, and by the last episode the robot drives
straight to the charger, around the puddle.

    #  shelving (cannot be entered)    R  the robot
    ~  puddle (passable, -10)          C  the charger (+20)
    o  squares visited this episode

Run:  python 2_1c_extra1_grid_world.py
      PCEI_DELAY=0.02 python 2_1c_extra1_grid_world.py   # faster frames
      PCEI_DELAY=0 python 2_1c_extra1_grid_world.py      # no animation
Uses only the Python standard library.
"""

import os
import random
import sys
import time

random.seed(7)

# The ENVIRONMENT, drawn as text. Row 0 is the top.
FLOOR = [
    "R..#.....",
    ".#.#.###.",
    ".#.......",
    ".###~###.",
    "........C",
]
ROWS = len(FLOOR)
COLS = len(FLOOR[0])
START = (0, 0)
GOAL = (4, 8)

# ACTIONS: the four moves, each as a (row change, column change) pair.
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ARROWS = {"up": "^", "down": "v", "left": "<", "right": ">"}

STEP_REWARD = -1       # every move costs something, so short routes win
PUDDLE_REWARD = -10    # a PENALTY, but the square is still passable
GOAL_REWARD = 20       # the REWARD the whole policy is built from

EPISODES = 400
MAX_STEPS = 80         # give up on an episode after this many moves
WATCH = (1, 5, 25, 400)   # the episodes the class actually watches

LEARNING_RATE = 0.5
DISCOUNT = 0.9

DELAY = float(os.environ.get("PCEI_DELAY", "0.08"))   # seconds per frame
ANIMATE = DELAY > 0 and (sys.stdout.isatty() or os.environ.get("PCEI_ANIMATE") == "1")
_frame_height = 0      # lines of the frame currently on screen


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


def square(state):
    """What the floor plan says is on this square."""
    return FLOOR[state[0]][state[1]]


def is_wall(state):
    row, col = state
    return not (0 <= row < ROWS and 0 <= col < COLS) or FLOOR[row][col] == "#"


FREE = [(r, c) for r in range(ROWS) for c in range(COLS) if not is_wall((r, c))]


def environment_step(state, action):
    """The ENVIRONMENT: returns (new_state, reward, finished).

    Drive into shelving and the robot simply does not move - but the step
    still costs it, which is how it learns that walls are a waste of time.
    """
    row_change, col_change = ACTIONS[action]
    attempt = (state[0] + row_change, state[1] + col_change)
    new_state = state if is_wall(attempt) else attempt

    if new_state == GOAL:
        return new_state, GOAL_REWARD, True          # REWARD: found the charger
    if square(new_state) == "~":
        return new_state, PUDDLE_REWARD, False       # PENALTY: through the puddle
    return new_state, STEP_REWARD, False             # small cost for every move


def best_action(q, state):
    """The AGENT's current opinion: the action with the highest value here."""
    return max(ACTIONS, key=lambda a: q[(state, a)])


def frame(state, trail, episode, step, total_reward, note):
    """Build the picture of the floor as a list of text lines."""
    lines = [f"Episode {episode:>3} of {EPISODES}   step {step:>3}   "
             f"reward so far {total_reward:>5}   {note}", ""]
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            if (r, c) == state:
                cells.append("R")
            elif (r, c) == GOAL:
                cells.append("C")
            elif FLOOR[r][c] == "#":
                cells.append("#")
            elif (r, c) in trail:
                cells.append("o")
            elif FLOOR[r][c] == "~":
                cells.append("~")
            else:
                cells.append(".")
        lines.append("   " + " ".join(cells))
    lines.append("")
    lines.append("   R robot   C charger (+20)   # shelving   ~ puddle (-10)   o visited")
    return lines


def run_episode(q, explore_rate, episode, watch=False):
    """One attempt by the AGENT. It updates its value table q as it goes."""
    state, total_reward, steps, finished = START, 0, 0, False
    trail = {START}

    if watch:
        show(frame(state, trail, episode, 0, 0, "starting out"))

    while steps < MAX_STEPS:
        # EXPLORATION vs EXPLOITATION: sometimes try something random,
        # otherwise follow the best action learned so far.
        if random.random() < explore_rate:
            action = random.choice(list(ACTIONS))
        else:
            action = best_action(q, state)

        new_state, reward, finished = environment_step(state, action)

        # LEARN: nudge the value of (state, action) towards what actually
        # happened - the reward now, plus the best value of where it landed.
        best_next = max(q[(new_state, a)] for a in ACTIONS)
        q[(state, action)] += LEARNING_RATE * (
            reward + DISCOUNT * best_next - q[(state, action)]
        )

        state, total_reward, steps = new_state, total_reward + reward, steps + 1
        trail.add(state)

        if watch:
            note = "reached the charger!" if finished else f"exploring {explore_rate:.0%}"
            show(frame(state, trail, episode, steps, total_reward, note))
        if finished:
            break

    if watch and not ANIMATE:
        # No animation: still show where the episode ended up.
        note = "reached the charger!" if finished else "gave up"
        show(frame(state, trail, episode, steps, total_reward, note))
        print()
    return total_reward, steps, finished


def policy_picture(q):
    """The learned POLICY: the best action on every square, as arrows."""
    lines = []
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            if (r, c) == GOAL:
                cells.append("C")
            elif FLOOR[r][c] == "#":
                cells.append("#")
            else:
                cells.append(ARROWS[best_action(q, (r, c))])
        lines.append("   " + " ".join(cells))
    return lines


def value_picture(q):
    """How good each square is: the value of its best action, rounded."""
    lines = []
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            if FLOOR[r][c] == "#":
                cells.append("  # ")
            else:
                value = max(q[((r, c), a)] for a in ACTIONS)
                cells.append(f"{value:4.0f}")
        lines.append("   " + " ".join(cells))
    return lines


if __name__ == "__main__":
    enable_ansi()
    print("Reinforcement learning on a 2-D grid: the robot finds its charger")
    print("=" * 68)
    print("The robot is NEVER told where the charger is or which way to go.")
    print("It only ever feels a reward: +20 charger, -1 a step, -10 a puddle.")
    print()

    # The AGENT's memory: how good it believes each (state, action) pair is.
    q = {(s, a): 0.0 for s in FREE for a in ACTIONS}

    history = []
    for episode in range(1, EPISODES + 1):
        # Explore a lot early on, then settle into exploiting what it knows.
        explore = max(0.05, 1.0 - episode / 60)
        watch = episode in WATCH
        if watch:
            print(f"--- watching episode {episode} ---")
        reward, steps, finished = run_episode(q, explore, episode, watch=watch)
        if watch:
            release()
            print()
        history.append((episode, reward, steps, finished))

    print("Progress (every episode was learned from, these are just samples)")
    print("-" * 68)
    print(f"{'Episode':>8}  {'Steps':>6}  {'Reward':>7}  Outcome")
    for episode, reward, steps, finished in history:
        if episode in (1, 2, 5, 10, 25, 50, 100, 200, 400):
            outcome = "reached the charger" if finished else "gave up"
            print(f"{episode:>8}  {steps:>6}  {reward:>7}  {outcome}")

    print()
    print("Learned policy - the best action on every square")
    print("-" * 68)
    for line in policy_picture(q):
        print(line)

    print()
    print("Learned value of each square (higher = closer to the charger)")
    print("-" * 68)
    for line in value_picture(q):
        print(line)

    # Follow the policy with no exploration at all: the robot's final answer.
    state, route, total = START, [START], 0
    while state != GOAL and len(route) <= MAX_STEPS:
        state, reward, _ = environment_step(state, best_action(q, state))
        route.append(state)
        total += reward
    shortest = abs(GOAL[0] - START[0]) + abs(GOAL[1] - START[1])

    print()
    print(f"Final route: {len(route) - 1} moves, total reward {total}")
    print(f"Shortest possible route on an empty floor: {shortest} moves")
    print(f"Puddle entered: {'yes' if any(square(s) == '~' for s in route) else 'no'}")

    print()
    print("Agent = robot | Environment = the floor | State = the square it is on")
    print("Actions = up, down, left, right | Reward = +20 charger, -1 step, -10 puddle")
    print("A route through the puddle is just as short, but the -10 teaches the")
    print("robot to go round it. Change the reward and you change the behaviour -")
    print("that is the hard part of real reinforcement learning.")
    print("Real uses: warehouse robots, game-playing AI, traffic-light timing.")
