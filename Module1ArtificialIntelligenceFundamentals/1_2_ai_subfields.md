# 1.2 Distinguish Major Subfields of AI

**Examples:**
- `1_2a_subfields_overview.py`: the subfields and how they nest
- `1_2b_match_problem_to_subfield.py`: matching problems to subfields
**Syllabus keywords:** machine learning, deep learning, NLP, computer vision, robotics, generative AI, LLMs

---

## The main subfields (1.2.A)

| Subfield | What it does | Typical inputs → outputs | Everyday examples |
|---|---|---|---|
| **Machine Learning (ML)** | Learns patterns from data instead of following hand-written rules | Tables of numbers or categories → predictions, classes, groups | Fraud detection, price prediction, customer segmentation |
| **Deep Learning (DL)** | A kind of ML that uses neural networks with many layers | Raw images, audio, text → rich predictions | Face unlock, speech recognition, translation |
| **Natural Language Processing (NLP)** | In computer programming, NLP is a branch of Artificial Intelligence (AI) that enables computers to understand, interpret, manipulate and generate human language. | Text or speech → meaning, labels, new text | Chatbots, sentiment analysis, summarisation, translation |
| **Computer Vision (CV)** | Extracting meaning from images and video | Pixels → labels, boxes, masks | Medical imaging, number-plate recognition, self-driving perception |
| **Robotics** | Machines that sense and act in the physical world | Sensor data → physical movement | Warehouse robots, robot vacuums, surgical robots |

## How they fit together

**In the code (`1_2a_subfields_overview.py`):** prints a description of each subfield and the diagram below.

Think of it as **techniques** and **application areas**:

```
Artificial Intelligence
└── Machine Learning                 (technique: learn from data)
    └── Deep Learning                (technique: many-layered neural networks)
        └── Generative AI            (technique: create new content)

Application areas that use the techniques:
    NLP (language)    Computer Vision (images)    Robotics (physical action)
```

- All deep learning is machine learning, but not all machine learning is deep learning.
- NLP and CV used to rely on hand-written rules. Today they mostly use deep learning.
- Robotics combines several areas: CV to see, ML to decide, control engineering to move.

## Matching problems to subfields (1.2.B)

To identify the subfield, ask two questions:

1. **What is the input?** Text or speech → NLP. Images or video → CV. Sensors with physical movement → Robotics. Tables of data → ML.
2. **What is the output?** If the system *creates new content*, it is also **Generative AI**.

| Problem | Subfield |
|---|---|
| Summarise customer complaint emails | NLP |
| Detect tumours in X-rays | Computer Vision |
| Predict next month's sales | Machine Learning |
| Group customers by buying behaviour | Machine Learning (unsupervised) |
| Robot arm sorting parcels | Robotics |
| Write a product description from bullet points | Generative AI (+ NLP) |
| Translate a menu | NLP |
| Read number plates from a camera | Computer Vision |

**In the code (`1_2b_match_problem_to_subfield.py`):** `match_subfield()` uses keyword clues, checked in priority order, to make this decision. It is itself a tiny rule-based AI system. Notice how easily it could be fooled by unusual wording.

## Generative AI and LLMs (1.2.C)

- **Generative AI** creates *new* content (text, images, audio, video, code) rather than only labelling or predicting.
- It is built with **deep learning**, so it sits inside ML → DL.
- It *overlaps* the application areas:
  - **Large Language Models (LLMs)**, such as ChatGPT, Claude and Gemini, are **NLP + Generative AI**.
  - **Image generators**, such as DALL·E and Midjourney, are **Computer Vision + Generative AI**.
  - **Code assistants** are generative models trained on source code.
- An LLM works by repeatedly **predicting the next token** (a word or piece of a word) given everything before it. You will cover this in Module 4.

> **Predictive vs generative:** a spam filter *predicts a label* (spam or not spam). An LLM *generates* a brand-new reply. Both are AI, but only the second is generative.

## Try it yourself

1. In `1_2b_match_problem_to_subfield.py`, uncomment `match_subfield("Write a poem about Dublin")` at the bottom of the script. Which subfield does it choose, and is that correct?
2. Find a problem description that the keyword matcher gets *wrong*. Why does it fail?
3. Add a `"Speech"` clue list, or move `"speech"` into a new category. How does the priority order affect the results?

## Exam tips

- Expect "match the problem to the subfield" questions. Look at the input type first.
- Know the nesting: **AI ⊃ ML ⊃ DL ⊃ GenAI**.
- LLM = NLP + GenAI, built with deep learning.

## Check your understanding

1. A system listens to call-centre recordings and flags angry customers. Which subfields are involved?
2. Is all machine learning deep learning?
3. Why is an image generator considered both Computer Vision and Generative AI?

<details><summary>Answers</summary>

1. NLP (speech-to-text and sentiment analysis). Speech recognition is usually done with deep learning.
2. No. Deep learning is a *subset* of ML. Decision trees, k-NN and linear regression are ML but not DL.
3. It works in the visual domain (CV) and it *creates* new images rather than analysing existing ones (GenAI).
</details>
