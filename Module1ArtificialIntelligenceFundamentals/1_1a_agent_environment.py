"""
PCEI Module 1 - Objective 1.1 (A, C)
Agent, environment and inference

One idea: an AGENT perceives its ENVIRONMENT, uses INFERENCE to decide
what to do, and acts on the environment. The environment changes and the
loop repeats.

Components of this AI system (1.1.C):
  * DATA             - temperature readings the agent perceives
  * CONCEPTUAL MODEL - "heating raises temperature, cooling lowers it"
  * ALGORITHM        - the rule used to choose an action

Run:  python 1_1a_agent_environment.py
Uses only the Python standard library.
"""


class RoomEnvironment:
    """The ENVIRONMENT: everything outside the agent that it can sense/affect."""

    def __init__(self, temperature, outside_temperature):
        self.temperature = temperature
        self.outside_temperature = outside_temperature

    def sense(self):
        """What the agent's sensor can read (the agent's INPUT)."""
        return round(self.temperature, 1)

    def apply(self, action):
        """The environment reacts to the agent's action."""
        if action == "HEAT_ON":
            self.temperature += 2.5
        elif action == "COOL_ON":
            self.temperature -= 2.5
        # The room always drifts a little towards the outside temperature
        self.temperature += (self.outside_temperature - self.temperature) * 0.1


class ThermostatAgent:
    """A simple AGENT that keeps a room near a target temperature."""

    def __init__(self, target, tolerance=0.5):
        self.target = target
        self.tolerance = tolerance
        self.history = []  # data the agent has collected

    def infer_action(self, reading):
        """INFERENCE: turn the current input into a decision."""
        if reading < self.target - self.tolerance:
            return "HEAT_ON"
        if reading > self.target + self.tolerance:
            return "COOL_ON"
        return "IDLE"

    def step(self, environment):
        reading = environment.sense()          # INPUT   (percept)
        action = self.infer_action(reading)    # PROCESSING (inference)
        environment.apply(action)              # OUTPUT  (action on environment)
        self.history.append((reading, action))
        return reading, action


if __name__ == "__main__":
    print("Agent <-> Environment loop  (perceive -> infer -> act)")
    print("=" * 50)
    room = RoomEnvironment(temperature=16.0, outside_temperature=8.0)
    agent = ThermostatAgent(target=21.0)

    print(f"{'step':>4} | {'INPUT (sensed temp)':>19} | OUTPUT (action)")
    print("-" * 45)
    for step in range(1, 13):
        reading, action = agent.step(room)
        print(f"{step:>4} | {reading:>19} | {action}")

    print("\nThe agent never 'understands' heat - it maps inputs to actions")
    print("using a rule (its algorithm) and a simple model of the world.")
