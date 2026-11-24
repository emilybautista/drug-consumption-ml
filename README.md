# Drug Consumption ML
An interactive machine learning analytics application that explores and compares reported substance consumption patterns using personality traits and demographic characteristics. The application trains classification models for multiple substances and compares their performance and feature importance to identify shared and substance-specific predictive profiles.

## Research question
Do personality traits and demographic characteristics that predict reported consumption patterns remain consistent across different substances, or does each substance have a distinct predictive profile?

## Dataset
UCI Drug Consumption (Quantified)
The dataset contains 1,885 respondents, 12 input attributes (personality measurements and demographic characteristics), and consumption classifications for multiple substances. Each substance's consumption is categorized into seven levels based on how recently it was used, ranging from never used to used in the last day.

Dataset source: https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified

Citation:
Fehrman, E., Egan, V., & Mirkes, E. (2015). Drug Consumption (Quantified) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TC7S.

## Status
Work in progress (CSC-325, Fall 2026).

## How to run
Coming soon.


## Project Structure

Items marked *(planned)* don't exist yet; they're created during later milestones.

```text
drug-consumption-ml/
├── .github/
│   └── workflows/
│       └── ci.yml                (planned) lint + tests on every PR
├── apps/
│   ├── api/                      Python: FastAPI + ML package
│   │   ├── src/
│   │   │   └── drugml/
│   │   │       ├── ml/
│   │   │       │   ├── __init__.py
│   │   │       │   ├── ingest.py
│   │   │       │   ├── preprocess.py
│   │   │       │   ├── train.py
│   │   │       │   └── evaluate.py
│   │   │       ├── __init__.py
│   │   │       ├── main.py
│   │   │       ├── responses.py
│   │   │       └── service.py
│   │   ├── tests/
│   │   └── pyproject.toml        (planned)
│   └── web/                      React + TypeScript
│       ├── src/                  (planned)
│       │   ├── api/              API client + generated types
│       │   │   └── schema.d.ts
│       │   ├── components/
│       │   ├── pages/
│       │   ├── App.tsx
│       │   └── main.tsx
│       └── package.json          (planned)
├── artifacts/                    trained models + metrics (generated, git-ignored)
├── data/
│   └── raw/                      downloaded dataset (git-ignored)
├── docs/
│   ├── data-dictionary.md
│   └── decisions.md
├── .gitignore
└── README.md
```