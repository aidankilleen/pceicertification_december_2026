# 1.1 Define Artificial Intelligence and Its Core Concepts

**Examples:**
- `1_1a_agent_environment.py`: agent, environment and inference
- `1_1b_narrow_vs_general_ai.py`: narrow AI vs general AI
- `1_1c_input_processing_output.py`: the input → processing → output flow in everyday AI
**Syllabus keywords:** AI, agent, environment, inference, narrow AI, general AI, data, algorithm, conceptual model, input-processing-output, real-world applications

---

## What is Artificial Intelligence?

**Artificial Intelligence (AI)** is the field of building computer systems that do tasks we would normally say need human intelligence. Examples include recognising images, understanding language, making decisions, predicting outcomes and learning from experience.

A practical working definition:

> An AI system takes **input**, applies some form of **reasoning or learned pattern** to it, and produces an **output** (a decision, prediction, classification or piece of content) that would otherwise need human judgement.

AI does not mean the computer "thinks" or "understands" the way a person does. Most AI is pattern-matching and statistics applied at scale.

## Agent, environment and inference (1.1.A)

| Term | Definition | Thermostat example |
|---|---|---|
| **Agent** | Something that *perceives* and *acts* to achieve a goal | The smart thermostat |
| **Environment** | Everything outside the agent that it senses or affects | The room and its temperature |
| **Sensors / percepts** | How the agent receives input | The temperature reading |
| **Actuators / actions** | How the agent affects the environment | Turning the heating on or off |
| **Inference** | Reaching a decision from the current input using a model or rules | "16 °C is below target, so turn the heating on" |

These form a continuous loop:

```
        +-----------+   percept (input)   +-------------+
        |           | ------------------> |             |
        |Environment|                     |    Agent    |  <- inference happens here
        |           | <------------------ |             |
        +-----------+    action (output)  +-------------+
```

**In the code (`1_1a_agent_environment.py`):** `ThermostatAgent.step()` senses the room, calls `infer_action()` and applies the result. Run it and watch the temperature rise to the target and then hover around it. The agent keeps re-deciding as the environment changes.

> **Inference vs training.** In everyday AI language, *inference* means using a model that has already been built to produce an output. *Training* is how the model was built in the first place. You will meet this distinction again in 1.3.

## Narrow AI vs General AI (1.1.B)

| | Narrow AI (weak AI) | General AI (AGI, strong AI) |
|---|---|---|
| Scope | One task or a small set of related tasks | Any intellectual task a human can do |
| Exists today? | **Yes**: every AI product you have used | **No**: still hypothetical |
| Transfers knowledge? | Not outside its domain | Would learn and adapt to new domains |
| Examples | Spam filters, chess engines, face unlock, recommendation engines, chatbots | Not yet built (science fiction: HAL 9000, Data from *Star Trek*) |

**In the code (`1_1b_narrow_vs_general_ai.py`):** `SpamFilter` sorts emails correctly but cannot translate text or plan a route, because those tasks are outside its narrow scope.

> **Common trap:** large language models such as chatbots *seem* general because they can talk about almost anything. They are still classed as **narrow AI**. They are trained for one core task (predicting text) and have no general understanding, goals or ability to learn new skills by themselves.

## Components of an AI system (1.1.C)

Every AI system, simple or complex, has these parts:

1. **Data**: the facts the system works with. These are examples to learn from (training data) and the live inputs it processes.
2. **Algorithm**: the step-by-step procedure that turns input into output, or learns from data.
3. **Conceptual model**: the simplified picture of the world the system relies on. The thermostat's model is "heating raises the temperature". A model is always a simplification, so it can be wrong.
4. **Input → Processing → Output (IPO) flow**: how information moves through the system.

| Stage | Thermostat | Spam filter |
|---|---|---|
| Input | Temperature reading | Email text |
| Processing | Compare with target ± tolerance | Count suspicious words |
| Output | HEAT_ON / COOL_ON / IDLE | SPAM / NOT SPAM |

## AI in everyday life (1.1.D)

**In the code (`1_1c_input_processing_output.py`):** the `EVERYDAY_AI` list prints this table.

| Application | Input | Processing | Output |
|---|---|---|---|
| Web search | Query text | Rank pages by relevance | Ordered results |
| Recommendations (Netflix, Spotify) | Viewing/listening history | Find similar users and items | Suggestions |
| Voice assistants | Audio | Speech-to-text, then intent detection | Spoken answer or action |
| Navigation (Google Maps) | GPS and traffic data | Route search and travel-time prediction | Fastest route |
| Image processing | Photo pixels | Face and object recognition | Tags, face unlock |
| Text processing | Typed text | Language models | Autocomplete, translation, spam filtering |

## Try it yourself

1. In `1_1a_agent_environment.py`, change `target=21.0` to `25.0` and `outside_temperature` to `30.0`. When does the agent choose `COOL_ON`?
2. In `1_1b_narrow_vs_general_ai.py`, add `"offer"` and `"cash"` to `SPAM_WORDS` and write a new test email that becomes spam.
3. In `1_1c_input_processing_output.py`, add two more rows to `EVERYDAY_AI`, for example fraud detection or autocorrect.

## Exam tips

- Learn the **agent → environment → percept → action** vocabulary precisely.
- If a question asks whether something is narrow or general AI, the answer is almost always **narrow**, because general AI does not exist yet.
- Know the IPO flow and be able to label the input, processing and output of a described system.

## Check your understanding

1. A robot vacuum maps a room and avoids obstacles. What is the agent, what is the environment, and what are its percepts?
2. True or false: a chatbot that can discuss history, cooking and coding is an example of General AI.
3. What is the difference between an *algorithm* and a *conceptual model*?

<details><summary>Answers</summary>

1. Agent: the vacuum. Environment: the room, furniture and floor. Percepts: bump-sensor signals, camera or lidar readings, cliff sensors.
2. False. It is narrow AI trained for one task (generating text). It has no general intelligence.
3. The algorithm is the *procedure* the system follows. The conceptual model is the system's *simplified picture of the world* that the procedure relies on.
</details>
