"""
PCEI Module 2 - Objective 2.1 (C)
What the robot did NOT learn: move the charger and watch it fail

One idea: the robot from 2_1c_extra1_grid_world.py learns a perfect route
to its charger. Move the charger, and it drives briskly to the empty
square where the charger used to be and waits there. It has not learned
"find the charger". It has learned "at square (2,0), go down".

That is REINFORCEMENT learning with a lookup table: the AGENT's whole
memory is one value per (STATE, ACTION) pair, so nothing it knows about
one square carries to any other. There is no TRANSFER. The ENVIRONMENT it
was trained on is the only environment it can handle, which is the
narrow-AI point from Module 1 arriving with numbers attached.

Three experiments, all measured live in this run:
  1. move the charger          - the robot drives to the old spot
  2. relearn, warm vs cold     - the old table is worth nothing
  3. block the corridor        - the robot jams against new shelving

Run:  python 2_1c_extra2_moved_charger.py
      PCEI_DELAY=0.02 python 2_1c_extra2_moved_charger.py   # faster frames
      PCEI_DELAY=0 python 2_1c_extra2_moved_charger.py      # no animation

Uses only the Python standard library. Imports 2_1c_extra1_grid_world for
the floor, the environment and the learning code - the point is that the
code below changes nothing about the robot, only the world around it.
"""

import importlib.util
import random
from pathlib import Path

HERE = Path(__file__).parent

TRAIN_EPISODES = 400       # the same budget extra1 uses
DEPLOYED_EXPLORE = 0.05    # a robot already in service barely explores
RECOVERY_LIMIT = 150       # how long we wait for it to recover
WATCH_STEPS = 24           # frames to animate before skipping to the end
SEED = 7


def load_extra1():
    """Import the grid-world script for its environment and its learning.

    A plain 'import' cannot be used: the module name starts with a digit.
    Reusing it is the point - the robot below is the SAME robot, with the
    same code, in a world that has been changed behind its back.
    """
    path = HERE / "2_1c_extra1_grid_world.py"
    spec = importlib.util.spec_from_file_location("grid_world", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g = load_extra1()

ORIGINAL_FLOOR = list(g.FLOOR)
ORIGINAL_GOAL = g.GOAL
MOVED_GOAL = (0, 8)            # top-right corner instead of bottom-right

# The same floor with the robot's own corridor shelved over. Column 0 of
# row 3 is the gap it drives through, so this is the one change that
# actually breaks its route.
BLOCKED_FLOOR = [
    "R..#.....",
    ".#.#.###.",
    ".#.......",
    "####~###.",
    "........C",
]


def set_world(floor, goal):
    """Rebuild the ENVIRONMENT. The agent is never told any of this."""
    g.FLOOR = list(floor)
    g.GOAL = goal
    g.FREE = [(r, c) for r in range(g.ROWS) for c in range(g.COLS)
              if not g.is_wall((r, c))]


def fresh_table():
    """An AGENT that knows nothing: every (state, action) pair worth zero."""
    return {(s, a): 0.0 for s in g.FREE for a in g.ACTIONS}


def widen(q):
    """Give the table an entry for any square that a rebuilt floor opened up."""
    for state in g.FREE:
        for action in g.ACTIONS:
            q.setdefault((state, action), 0.0)
    return q


def train(q, episodes, explore):
    """Run episodes, learning from each. explore may be a number or a function."""
    for episode in range(1, episodes + 1):
        rate = explore(episode) if callable(explore) else explore
        g.run_episode(q, rate, episode, watch=False)
    return q


def decaying(episode):
    """The exploration schedule extra1 uses: curious early, settled later."""
    return max(0.05, 1.0 - episode / 60)


def picture(state, trail, steps, total, note):
    """The floor as text, reusing extra1's drawing with our own heading.

    extra1 heads every frame with "Episode n of 400" because it is
    watching training. Nothing here is training: the robot has stopped
    learning and is just driving, so the heading says so.
    """
    lines = g.frame(state, trail, 0, steps, total, note)
    lines[0] = (f"Following the learned policy   step {steps:>3}   "
                f"reward so far {total:>5}   {note}")
    return lines


def follow(q, watch=False, label=""):
    """Follow the learned POLICY with no exploration: the robot's final answer.

    This is INFERENCE - using what was learned, with no more learning.
    """
    state, route, total = g.START, [g.START], 0
    trail = {g.START}
    steps = 0

    # Only animate when the console can overwrite frames in place. Without
    # that, printing a frame per step would bury the lesson in scrollback,
    # so a single closing picture is shown instead.
    animating = watch and g.ANIMATE
    if animating:
        g.show(picture(state, trail, 0, 0, label))

    while state != g.GOAL and steps < g.MAX_STEPS:
        state, reward, _ = g.environment_step(state, g.best_action(q, state))
        route.append(state)
        trail.add(state)
        total += reward
        steps += 1
        if animating and steps <= WATCH_STEPS:
            note = "reached the charger!" if state == g.GOAL else label
            g.show(picture(state, trail, steps, total, note))

    if watch:
        note = ("reached the charger!" if state == g.GOAL
                else "step limit - still going nowhere")
        g.show(picture(state, trail, steps, total, note), hold=False)
        g.release()
        print()

    return route, total, state == g.GOAL


def episodes_to_recover(q, explore, limit=RECOVERY_LIMIT):
    """How many more episodes before the policy reaches the charger again."""
    for episode in range(1, limit + 1):
        rate = explore(episode) if callable(explore) else explore
        g.run_episode(q, rate, episode, watch=False)
        _, _, reached = follow(q)
        if reached:
            return episode
    return None


def route_text(route, limit=13):
    """A route as compact square labels, e.g. 00 10 20 ..."""
    shown = " ".join(f"{r}{c}" for r, c in route[:limit])
    return shown + (" ..." if len(route) > limit else "")


def charger_row(goal):
    return f"row {goal[0]}, column {goal[1]}"


if __name__ == "__main__":
    g.enable_ansi()
    print("What the robot did NOT learn: move the charger and watch it fail")
    print("=" * 68)
    print("The robot from 2_1c_extra1 learns a perfect route to its charger.")
    print("Here we change the warehouse behind its back and see what survives.")
    print()

    # ---------------------------------------------------------------
    # Train it exactly as extra1 does.
    # ---------------------------------------------------------------
    random.seed(SEED)
    set_world(ORIGINAL_FLOOR, ORIGINAL_GOAL)
    q = train(fresh_table(), TRAIN_EPISODES, decaying)
    trained_route, trained_reward, trained_ok = follow(q)

    print(f"1. TRAINED on the original floor ({TRAIN_EPISODES} episodes)")
    print("-" * 68)
    print(f"   charger at    {charger_row(ORIGINAL_GOAL)}")
    print(f"   route         {route_text(trained_route)}")
    print(f"   result        {len(trained_route) - 1} moves, reward {trained_reward}, "
          f"reached the charger: {'yes' if trained_ok else 'no'}")
    print()
    print("   Learned policy - the best action on every square")
    for line in g.policy_picture(q):
        print(line)
    print()

    # ---------------------------------------------------------------
    # Experiment 1: move the charger. Change nothing else.
    # ---------------------------------------------------------------
    print(f"2. THE CHARGER IS MOVED to {charger_row(MOVED_GOAL)}")
    print("-" * 68)
    print("   Same floor, same shelving, same robot, same learned table.")
    print("   Only the charger has moved. Watch where it drives:")
    print()

    moved_floor = list(ORIGINAL_FLOOR)
    moved_floor[ORIGINAL_GOAL[0]] = (
        moved_floor[ORIGINAL_GOAL[0]][:ORIGINAL_GOAL[1]] + "."
        + moved_floor[ORIGINAL_GOAL[0]][ORIGINAL_GOAL[1] + 1:]
    )
    set_world(moved_floor, MOVED_GOAL)
    widen(q)

    moved_route, moved_reward, moved_ok = follow(
        q, watch=True, label="following the old policy"
    )

    print(f"   route         {route_text(moved_route)}")
    print(f"   result        {len(moved_route) - 1} moves, reward {moved_reward}, "
          f"reached the charger: {'yes' if moved_ok else 'no'}")
    print(f"   ended up at   row {moved_route[-1][0]}, column {moved_route[-1][1]}"
          f"   (the charger is at {charger_row(MOVED_GOAL)})")
    print()
    if moved_route[-1] == ORIGINAL_GOAL:
        print("   It did not wander or hesitate. It drove straight to the square")
        print("   where the charger USED to be, and waited there. Confidently wrong.")
    print()

    # ---------------------------------------------------------------
    # Experiment 2: is the old table worth anything at all?
    # ---------------------------------------------------------------
    print("3. IS THE OLD TABLE WORTH ANYTHING? warm start vs cold start")
    print("-" * 68)
    print("   WARM: keep everything it learned, carry on training.")
    print("   COLD: wipe its memory completely and start again.")
    print("   If the old knowledge helps, warm should recover sooner.")
    print()

    random.seed(SEED)
    set_world(moved_floor, MOVED_GOAL)
    warm = episodes_to_recover(widen(dict(q)), DEPLOYED_EXPLORE)

    random.seed(SEED)
    set_world(moved_floor, MOVED_GOAL)
    cold = episodes_to_recover(fresh_table(), decaying)

    def episodes_text(n):
        return f"{n} episodes" if n is not None else f"still lost after {RECOVERY_LIMIT}"

    print(f"   warm start (keeps what it learned)   {episodes_text(warm)}")
    print(f"   cold start (memory wiped)            {episodes_text(cold)}")
    print()
    if warm is not None and cold is not None:
        if warm > cold:
            print("   The warm start is SLOWER than wiping its memory. What it")
            print("   learned about the old charger is not merely useless, it is")
            print("   actively in the way: the robot has to unlearn a confident")
            print("   wrong answer before it can find the right one.")
        elif warm == cold:
            print("   Identical. Everything it learned about the old charger was")
            print("   worth exactly nothing.")
        else:
            print("   The warm start is a little quicker, but only because some")
            print("   squares happen to point the right way by luck, not because")
            print("   anything about the old charger carried over.")
        print("   Either way there is no useful TRANSFER, measured.")
    print()

    # ---------------------------------------------------------------
    # Experiment 3: leave the charger alone, change the floor instead.
    # ---------------------------------------------------------------
    print("4. THE CHARGER STAYS PUT, BUT ITS CORRIDOR IS SHELVED OVER")
    print("-" * 68)
    print(f"   Its learned route runs down column 0: {route_text(trained_route, 6)}")
    print("   New shelving blocks that gap. The charger has not moved at all.")
    print()

    random.seed(SEED)
    set_world(ORIGINAL_FLOOR, ORIGINAL_GOAL)
    blocked_q = train(fresh_table(), TRAIN_EPISODES, decaying)
    set_world(BLOCKED_FLOOR, ORIGINAL_GOAL)
    widen(blocked_q)

    blocked_route, blocked_reward, blocked_ok = follow(
        blocked_q, watch=True, label="driving into the new shelving"
    )

    print(f"   route         {route_text(blocked_route)}")
    print(f"   result        {len(blocked_route) - 1} moves, reward {blocked_reward}, "
          f"reached the charger: {'yes' if blocked_ok else 'no'}")
    print(f"   ended up at   row {blocked_route[-1][0]}, column {blocked_route[-1][1]}")
    print()

    random.seed(SEED)
    set_world(BLOCKED_FLOOR, ORIGINAL_GOAL)
    blocked_recovery = episodes_to_recover(widen(dict(blocked_q)), DEPLOYED_EXPLORE)
    print(f"   recovery      {episodes_text(blocked_recovery)} of further training")
    if blocked_recovery is not None and warm is not None and blocked_recovery < warm:
        print("   Faster than the moved charger, because only a few squares were")
        print("   wrong. A moved charger makes the WHOLE table wrong at once.")
    print()

    # ---------------------------------------------------------------
    # Why: the shape of what it learned.
    # ---------------------------------------------------------------
    print("5. WHY IT BREAKS")
    print("-" * 68)
    print(f"   The robot's entire memory is {len(q)} numbers: one for each")
    print(f"   (square, action) pair on a {g.ROWS} x {g.COLS} floor.")
    print("   Nothing it knows about one square carries to any other, so it")
    print("   never learned 'head for the charger'. It learned a list of")
    print("   instructions bolted to specific squares:")
    print()
    for state in [(0, 0), (2, 0), (4, 4)]:
        if (state, "up") in q:
            print(f"      at row {state[0]}, column {state[1]}: "
                  f"go {g.best_action(q, state)}")
    print()
    print("   It has no percept for the charger at all. Look at")
    print("   environment_step in extra1: the charger is a fact about the")
    print("   WORLD, used to hand out reward. The robot only ever feels the")
    print("   reward. A charger that moves is invisible to it until it")
    print("   stumbles onto the new one by accident.")
    print()
    print("   One detail worth noticing: it recovers at all only because the")
    print(f"   exploration rate never drops below {DEPLOYED_EXPLORE:.0%}. A robot that")
    print("   always took its best known action would sit at the old charger")
    print("   square for ever, and never discover anything had changed.")
    print()

    print("TAKEAWAY")
    print("=" * 68)
    print("A trained model is only valid for the environment it was trained in.")
    print("Change the world and the model does not degrade gracefully - it")
    print("fails confidently, which is harder to spot than failing obviously.")
    print("This is the narrow-AI limit from Module 1, measured: no transfer.")
    print("Real systems avoid lookup tables and learn over FEATURES instead")
    print("('distance to charger', 'is there a wall ahead'), so that what is")
    print("learned on one square can apply to a square never seen before.")
    print("They also monitor for this in service - see 2_5e on overfitting,")
    print("and Module 6 on why a deployed model needs watching, not just")
    print("shipping.")
