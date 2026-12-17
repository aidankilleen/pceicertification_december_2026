"""
PCEI Module 1 - Objective 1.2 (A, C)
The main subfields of AI and how they relate

One idea: AI is made up of TECHNIQUES (Machine Learning -> Deep Learning
-> Generative AI, each nested inside the last) and APPLICATION AREAS that
use those techniques (NLP, Computer Vision, Robotics). Generative AI cuts
across the application areas.

Run:  python 1_2a_subfields_overview.py
Uses only the Python standard library.
"""

SUBFIELDS = {
    "Machine Learning": "Systems that learn patterns from data instead of following hand-written rules.",
    "Deep Learning": "A branch of ML using many-layered neural networks; excels at images, audio, language.",
    "NLP": "Natural Language Processing - understanding and producing human language (text/speech).",
    "Computer Vision": "Extracting meaning from images and video (recognise, detect, segment).",
    "Robotics": "Machines that sense and act in the physical world (often combining CV, ML, control).",
    "Generative AI": "Models that CREATE new content (text, images, audio, code). Built with deep learning.",
}

HIERARCHY = """
How they nest (simplified):

  Artificial Intelligence
  +-- Machine Learning
  |   +-- Deep Learning
  |       +-- Generative AI  (e.g. LLMs generate text; diffusion models generate images)
  +-- Application areas that USE the techniques above:
      NLP  (text, speech)      Computer Vision (images, video)     Robotics (physical action)

Generative AI cuts across the application areas:
  LLM chatbot     -> NLP + Generative AI
  Image generator -> Computer Vision + Generative AI
"""


if __name__ == "__main__":
    print("AI subfields and how they relate")
    print("=" * 66)
    for name, description in SUBFIELDS.items():
        print(f"- {name:<17} {description}")
    print(HIERARCHY)
