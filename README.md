# Drug Consumption ML
An interactive machine learning analytics application that explores and compares reported substance consumption patterns using personality traits and demographic characteristics. The application trains classification models for multiple substances and compares their performance and feature importance to identify shared and substance-specific predictive profiles.

## Research question
Do personality traits and demographic characteristics that predict reported consumption patterns remain consistent across different substances, or does each substance have a distinct predictive profile?

## Dataset
UCI Drug Consumption (Quantified)
The dataset contains 1,885 respondents, 12 input attributes (personality measurements and demographic characteristics), and consumption classifications for multiple substances. Each substance's consumption is categorized into seven levels based on how recently it was used, ranging from never used to used in the last day.

Dataset source: https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified

License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The data was created by Elaine Fehrman, Vincent Egan and Evgeny Mirkes. We do not modify the raw files; cleaning and decoding happen in code.

Citation:
Fehrman, E., Egan, V., & Mirkes, E. (2015). Drug Consumption (Quantified) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TC7S.

Introductory paper (describes how the data was collected and quantified):
Fehrman, E., Muhammad, A. K., Mirkes, E. M., Egan, V., & Gorban, A. N. (2017). The Five Factor Model of personality and evaluation of drug consumption risk. In *Data Science* (pp. 231-242). Springer, Cham. https://arxiv.org/abs/1506.06297

What every column means: [docs/data-dictionary.md](docs/data-dictionary.md)

Download the data once with:

```bash
uv run --project apps/api python -m drugml.ml.ingest
uv run --project apps/api python -m drugml.ml.ingest --force
```

The files go to `data/raw/` (git-ignored). The script skips the download if they already exist, and `--force` fetches again.

## Status
Work in progress (CSC-325, Fall 2026).

## How to run
1. Download the data: `uv run --project apps/api python -m drugml.ml.ingest`
2. Train and evaluate: `uv run --project apps/api python -m drugml.ml.train`
3. Compare profiles: `uv run --project apps/api python -m drugml.ml.profiles`
4. Start the API: `uv run --project apps/api uvicorn drugml.main:app --reload`
5. In another terminal: `cd apps/web`, then `pnpm install` and `pnpm dev`
6. Open http://localhost:5173

Optional: regenerate the presentation figures (saved to `artifacts/figures/`) after step 2:

```bash
uv run --project apps/api python -m drugml.presentation.figures
uv run --project apps/api python -m drugml.presentation.how_it_works
uv run --project apps/api python -m drugml.presentation.walkthrough
uv run --project apps/api python -m drugml.presentation.baseline_demo
uv run --project apps/api python -m drugml.presentation.mini_graphs
```

Run the tests: `cd apps/api && uv run pytest`

## Project Structure

Items marked *(planned)* don't exist yet; they're created during later milestones.

```text
drug-consumption-ml/
├── .github/
│   └── workflows/                (planned) ci.yml: lint + tests on every PR
├── apps/
│   ├── api/                      Python: FastAPI + ML package
│   │   ├── src/
│   │   │   └── drugml/
│   │   │       ├── ml/                     pipeline: data → models → metrics.json, profiles.json
│   │   │       │   ├── __init__.py
│   │   │       │   ├── ingest.py           downloads the dataset into data/raw/
│   │   │       │   ├── preprocess.py       removes overclaimers, selects features, binarizes targets
│   │   │       │   ├── train.py            Naive Bayes, KNN, decision trees + 5-fold CV → metrics.json
│   │   │       │   ├── evaluate.py         error rate, baseline, sensitivity/specificity, confusion counts
│   │   │       │   ├── profiles.py         compares tree feature profiles across substances → profiles.json
│   │   │       │   └── sanity_check.py
│   │   │       ├── presentation/           slide figures + one-respondent walkthrough (not used by the API)
│   │   │       │   ├── __init__.py
│   │   │       │   ├── figures.py          model illustration figures
│   │   │       │   ├── how_it_works.py     one respondent traced through each model (figures)
│   │   │       │   ├── walkthrough.py      one respondent traced through each model (text)
│   │   │       │   ├── baseline_demo.py    cannabis error vs. baseline chart
│   │   │       │   └── mini_graphs.py      small error-rate charts per model family
│   │   │       ├── __init__.py
│   │   │       ├── labels.py
│   │   │       ├── main.py
│   │   │       ├── responses.py
│   │   │       └── service.py
│   │   ├── tests/
│   │   │   ├── fixtures/
│   │   │   │   └── sample.csv
│   │   │   ├── test_api.py
│   │   │   ├── test_evaluate.py
│   │   │   └── test_preprocess.py
│   │   ├── .python-version       pins Python 3.12
│   │   ├── pyproject.toml        uv project: dependencies + tool config
│   │   └── uv.lock
│   └── web/                      React + TypeScript (Vite, pnpm)
│       ├── public/
│       │   ├── favicon.svg
│       │   └── icons.svg
│       ├── src/
│       │   ├── api/
│       │   │   ├── client.ts     API client
│       │   │   ├── hooks.ts      data-fetching hooks
│       │   │   └── schema.d.ts   generated API types
│       │   ├── pages/
│       │   │   ├── ModelPerformance.tsx
│       │   │   └── Profiles.tsx
│       │   ├── App.tsx
│       │   ├── index.css
│       │   ├── main.tsx
│       │   └── theme.ts
│       ├── eslint.config.js
│       ├── index.html
│       ├── package.json
│       ├── pnpm-lock.yaml
│       ├── tsconfig.json         (+ tsconfig.app.json, tsconfig.node.json)
│       └── vite.config.ts
├── artifacts/                    generated outputs (git-ignored)
│   ├── figures/                  charts + walkthrough.txt
│   ├── metrics.json              per-substance model metrics
│   ├── profiles.json             substance profile distances
│   └── profiles_heatmap.png
├── data/
│   └── raw/                      downloaded dataset (git-ignored)
├── docs/
│   ├── data-dictionary.md
│   └── decisions.md
├── notebooks/
│   └── 01_eda.ipynb              exploratory analysis
├── .gitignore
└── README.md
```
