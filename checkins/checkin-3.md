# Project Check-in 3 — Final Check-in Before Submission

**Project:** Grounded Question Answering over Aviation Maintenance Safety Narratives
**Author:** Aaron Yalong · CMPE 259, Fall 2026 · December 8, 2026

## Project Artifacts

All code and data completed so far are in the class GitHub repository, in the `project/` folder:

<https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/tree/main/project>

| Artifact | Location in `project/` |
|---|---|
| Pipeline code: preprocessing, filter tool, retrieval, answer step, model providers, Streamlit app | `code/` |
| Data: raw ASRS export (3,080 reports), embedding index, reference files | `data/` |
| Prompts for the filter and answer steps | `prompts/` |
| Evaluation: 25 test queries with gold filters, model screening results | `evaluation/` |
| NLP experiment: predicting the blank "maintenance deferred" field | `nlp/` |
| Automated tests (177 passing) | `tests/` |
| Setup and run instructions | `README.md` |

The DuckDB database is not committed; it rebuilds from the raw export in a few seconds (see the README).

## Project Demo Video

Draft demo video: <https://drive.google.com/file/d/1hD6-NzxbPLqXnTGEElK_RIBtaAIiVIoD/view?usp=sharing>

The video shows the app answering two questions from the evaluation set: how fatigue affected mechanics' work, and a comparison of deferred maintenance in 2019 versus 2023.

