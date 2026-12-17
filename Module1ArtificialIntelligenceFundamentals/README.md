# Module 1 – Artificial Intelligence Fundamentals

**PCEI-30-01 exam weight:** Block 1 – 14% (5 of 36 questions)

By the end of this module you should be able to define AI and its core vocabulary, tell narrow AI from general AI, name the main subfields of AI, explain how systems learn from data, describe what AI can and cannot do, and judge whether a problem is ready for an AI solution.

## Contents

| Objective | Notes | Python example |
|---|---|---|
| 1.1 Define AI and its core concepts | [1_1_ai_core_concepts.md](1_1_ai_core_concepts.md) | `1_1a_agent_environment.py`<br>`1_1b_narrow_vs_general_ai.py`<br>`1_1c_input_processing_output.py` |
| 1.2 Distinguish major subfields of AI | [1_2_ai_subfields.md](1_2_ai_subfields.md) | `1_2a_subfields_overview.py`<br>`1_2b_match_problem_to_subfield.py` |
| 1.3 How AI systems learn from data | [1_3_learning_from_data.md](1_3_learning_from_data.md) | `1_3_learning_from_data.py` |
| 1.4 Capabilities and limitations of AI | [1_4_capabilities_limitations.md](1_4_capabilities_limitations.md) | `1_4_capabilities_limitations.py` |
| 1.5 Requirements for AI-driven solutions | [1_5_ai_requirements.md](1_5_ai_requirements.md) | `1_5_ai_requirements.py` |

## Running the examples

All examples use only the Python standard library (Python 3.10 or later). From this folder run:

```bash
python 1_1a_agent_environment.py
```

Read the notes for an objective first, then run its script. Then change something (a threshold, a word list, a data point) and predict what will happen before you run it again. That habit is the fastest way to build intuition.

## Module 1 glossary

| Term | Meaning |
|---|---|
| Artificial Intelligence (AI) | Computer systems that perform tasks normally needing human intelligence: perceiving, reasoning, learning, deciding, using language |
| Agent | Anything that perceives its environment and acts on it to reach a goal |
| Environment | Everything outside the agent that it can sense or affect |
| Inference | Using a model or rules to reach a conclusion or prediction from new input |
| Narrow AI | AI built for one specific task (all AI in use today) |
| General AI (AGI) | Hypothetical AI able to learn any intellectual task a human can |
| Algorithm | A step-by-step procedure for solving a problem |
| Conceptual model | A simplified representation of how part of the world works |
| Feature | An input variable the model uses (e.g. hours studied) |
| Label | The correct answer attached to a training example (e.g. pass/fail) |
| Training | The phase in which a model learns from data |
| Feedback loop | When a system's outputs influence its future inputs |
| Hallucination | A fluent, confident AI output that is false or made up |
| Generalization | How well a model performs on new data it has not seen |
| Robustness | How well a model copes with unusual, noisy or changed inputs |
| Success metric | A measurable value that shows whether the AI meets its goal |
