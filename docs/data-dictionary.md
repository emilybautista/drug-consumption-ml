# Data dictionary: Drug Consumption (Quantified)

Source: [UCI dataset 373](https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified), CC BY 4.0 (citation in the README).
Paper with the full quantification method: Fehrman et al., ["The Five Factor Model of personality and evaluation of drug consumption risk"](https://arxiv.org/abs/1506.06297).

**1,885 respondents, 12 input columns, 19 target columns, no missing values.**

## Why this file exists

All 12 inputs were originally categories or questionnaire scores, and the authors converted them to real numbers ("quantified"). The numbers carry no unit and are not the original values: `gender = 0.48246` means *Female*, and `country = 0.96082` means *UK*. Nothing in the CSV tells you that, so **never display a raw value; decode it with the tables below.** The decoded mappings should live in code (for example `ml/decode.py`) and be built from this file, so the app and the notebooks agree.

Float matching: the values are published to 5 decimals. When decoding, round to 5 decimals or match with `np.isclose`, because the CSV may print more or fewer digits than the tables below.

## Column names

The UCI variable table spells one input `impuslive` (typo). `ml/ingest.py` saves the columns exactly as UCI delivers them, so check `data/raw/features.csv` and rename in one place if you want `impulsive`.

| Group | Columns |
|---|---|
| ID (reference only, not a person identifier) | `id` |
| Demographic inputs | `age`, `gender`, `education`, `country`, `ethnicity` |
| Personality inputs | `nscore`, `escore`, `oscore`, `ascore`, `cscore`, `impuslive`, `ss` |
| Targets (one per substance) | `alcohol`, `amphet`, `amyl`, `benzos`, `caff`, `cannabis`, `choc`, `coke`, `crack`, `ecstasy`, `heroin`, `ketamine`, `legalh`, `lsd`, `meth`, `mushrooms`, `nicotine`, `semer`, `vsa` |

## Demographic inputs (decode with these tables)

Each column takes only the listed values. "Cases" is the number of respondents out of 1,885, from the UCI page.

### `age` (age band)

| Value | Meaning | Cases | Share |
|---|---|---|---|
| -0.95197 | 18-24 | 643 | 34.11% |
| -0.07854 | 25-34 | 481 | 25.52% |
| 0.49788 | 35-44 | 356 | 18.89% |
| 1.09449 | 45-54 | 294 | 15.60% |
| 1.82213 | 55-64 | 93 | 4.93% |
| 2.59171 | 65+ | 18 | 0.95% |

### `gender`

| Value | Meaning | Cases | Share |
|---|---|---|---|
| 0.48246 | Female | 942 | 49.97% |
| -0.48246 | Male | 943 | 50.03% |

The dataset records only these two values.

### `education`

| Value | Meaning | Cases | Share |
|---|---|---|---|
| -2.43591 | Left school before 16 | 28 | 1.49% |
| -1.73790 | Left school at 16 | 99 | 5.25% |
| -1.43719 | Left school at 17 | 30 | 1.59% |
| -1.22751 | Left school at 18 | 100 | 5.31% |
| -0.61113 | Some college or university, no certificate or degree | 506 | 26.84% |
| -0.05921 | Professional certificate/diploma | 270 | 14.32% |
| 0.45468 | University degree | 480 | 25.46% |
| 1.16365 | Masters degree | 283 | 15.01% |
| 1.98437 | Doctorate degree | 89 | 4.72% |

The values are in ascending order of education, so this column is meaningfully ordinal.

### `country` (country of current residence)

| Value | Meaning | Cases | Share |
|---|---|---|---|
| -0.57009 | USA | 557 | 29.55% |
| -0.46841 | New Zealand | 5 | 0.27% |
| -0.28519 | Other | 118 | 6.26% |
| -0.09765 | Australia | 54 | 2.86% |
| 0.21128 | Republic of Ireland | 20 | 1.06% |
| 0.24923 | Canada | 87 | 4.62% |
| 0.96082 | UK | 1044 | 55.38% |

Not ordinal: the numeric order has no meaning. Treat as a nominal category when modeling, and note the sample is 55% UK and 30% USA.

### `ethnicity`

| Value | Meaning | Cases | Share |
|---|---|---|---|
| -1.10702 | Black | 33 | 1.75% |
| -0.50212 | Asian | 26 | 1.38% |
| -0.31685 | White | 1720 | 91.25% |
| -0.22166 | Mixed-White/Black | 20 | 1.06% |
| 0.11440 | Other | 63 | 3.34% |
| 0.12600 | Mixed-White/Asian | 20 | 1.06% |
| 1.90725 | Mixed-Black/Asian | 3 | 0.16% |

Not ordinal. 91% of respondents are White and three groups have 20 or fewer people, so any per-group chart or model result for ethnicity rests on very small counts.

## Personality inputs

These are questionnaire scores. After quantification they behave like standardized numbers (mean about 0, standard deviation about 1). **Higher means more of the trait**; the numbers are not percentages or raw test points.

| Column | Measures | Instrument | Min | Max | Mean | Std dev |
|---|---|---|---|---|---|---|
| `nscore` | Neuroticism | NEO-FFI-R | -3.46436 | 3.27393 | 0.00004 | 0.99808 |
| `escore` | Extraversion | NEO-FFI-R | -3.27393 | 3.27393 | -0.00016 | 0.99745 |
| `oscore` | Openness to experience | NEO-FFI-R | -3.27393 | 2.90161 | -0.00053 | 0.99623 |
| `ascore` | Agreeableness | NEO-FFI-R | -3.46436 | 3.46436 | -0.00024 | 0.99744 |
| `cscore` | Conscientiousness | NEO-FFI-R | -3.46436 | 3.46436 | -0.00039 | 0.99752 |
| `impuslive` | Impulsiveness | BIS-11 | -2.55524 | 2.90161 | 0.00721 | 0.95446 |
| `ss` | Sensation seeking | ImpSS | -2.07848 | 1.92173 | -0.00329 | 0.96370 |

- The five NEO-FFI-R scores are the "Big Five" personality traits. Each original raw score maps to one fixed real value, so each column has a limited set of distinct values (for example, `nscore` comes from raw scores 12 to 60). The full raw-score-to-value tables are on the UCI page under "Additional Variable Information".
- `impuslive` has only 10 distinct values and `ss` only 11, so both look "stepped" in a histogram. That is expected.
- Scales are not directly comparable to each other in raw units, but they are all roughly standardized, which makes them easy to plot on the same axis.

## Targets: the 7 classes (`CL0` to `CL6`)

Each target column holds one of seven classes for one substance: how recently the respondent used it. The classes are ordered from least to most recent.

| Class | Meaning |
|---|---|
| CL0 | Never used |
| CL1 | Used over a decade ago |
| CL2 | Used in the last decade |
| CL3 | Used in the last year |
| CL4 | Used in the last month |
| CL5 | Used in the last week |
| CL6 | Used in the last day |

The classes are ordinal (CL0 < CL1 < ... < CL6). The class label is the substance's recency of use, **not** a quantity or dose. The UCI page notes two common binarizations:

- **Paper's example:** Non-user = CL0 + CL1, User = CL2 to CL6. Used for the imbalance table below.
- Other cut points are possible (for example, "used in the last year or later" = CL3 to CL6). The authors list "the best binarization of classes for each attribute" as an open problem.

`ml/ingest.py` saves targets as UCI delivers them. Check `data/raw/targets.csv` once: if values arrive as strings like `CL3`, the EDA notebook converts them to integers 0-6.

## The 19 substances

| Column | Substance |
|---|---|
| `alcohol` | Alcohol |
| `amphet` | Amphetamines |
| `amyl` | Amyl nitrite |
| `benzos` | Benzodiazepines |
| `caff` | Caffeine |
| `cannabis` | Cannabis |
| `choc` | Chocolate |
| `coke` | Cocaine |
| `crack` | Crack |
| `ecstasy` | Ecstasy |
| `heroin` | Heroin |
| `ketamine` | Ketamine |
| `legalh` | Legal highs |
| `lsd` | LSD |
| `meth` | Methadone |
| `mushrooms` | Magic mushrooms |
| `nicotine` | Nicotine |
| `semer` | **Semeron (fictitious, see below)** |
| `vsa` | Volatile substance abuse (inhalants) |

The UCI page's description of `lsd` says "class of alcohol consumption". That is a copy-paste typo on the page; the column is LSD.

Caffeine, chocolate, alcohol and nicotine are legal and everyday substances. The dataset mixes them with illegal drugs, which affects how you should label and group them in any UI.

## Semeron explained

Semeron (`semer`) is **a made-up drug**. It does not exist. The survey included it as a trap: anyone who says they have used it is either mistaken or **over-claiming** (saying yes to everything). It is a data-quality check, not a real target.

In this dataset 1,877 of 1,885 respondents answered "never used", and 8 reported some use (CL1: 2, CL2: 3, CL3: 2, CL4: 1). Those 8 respondents' other answers deserve extra suspicion.

Recommendation for this project (our decision, not something the dataset prescribes):

- Do not train, display or rank Semeron like a real substance. Exclude `semer` from the app's substance list and from model comparisons.
- Keep the column and use it only as a flag, for example `over_claimer = semer != CL0`, and decide separately whether to drop those 8 rows.

## Class imbalance, binary version (User = CL2 to CL6)

Computed from the class counts published on the UCI page. The notebook recomputes this from the downloaded data, and the two should match (all 19 columns sum to 1,885).

| Substance | Non-user | User | User share | Verdict |
|---|---|---|---|---|
| Semeron | 1,879 | 6 | 0.3% | Extreme (and fictitious) |
| Chocolate | 35 | 1,850 | 98.1% | **Extreme** |
| Caffeine | 37 | 1,848 | 98.0% | **Extreme** |
| Alcohol | 68 | 1,817 | 96.4% | **Extreme** |
| Crack | 1,694 | 191 | 10.1% | **Severe** |
| Heroin | 1,673 | 212 | 11.2% | **Severe** |
| VSA | 1,655 | 230 | 12.2% | **Severe** |
| Ketamine | 1,535 | 350 | 18.6% | Strong |
| Amyl nitrite | 1,515 | 370 | 19.6% | Strong |
| Methadone | 1,468 | 417 | 22.1% | Strong |
| LSD | 1,328 | 557 | 29.5% | Moderate |
| Cannabis | 620 | 1,265 | 67.1% | Moderate (minority = non-users, 32.9%) |
| Nicotine | 621 | 1,264 | 67.1% | Moderate (minority = non-users, 32.9%) |
| Amphetamines | 1,206 | 679 | 36.0% | Mild |
| Cocaine | 1,198 | 687 | 36.4% | Mild |
| Magic mushrooms | 1,191 | 694 | 36.8% | Mild |
| Ecstasy | 1,134 | 751 | 39.8% | Mild |
| Legal highs | 1,123 | 762 | 40.4% | Balanced enough |
| Benzodiazepines | 1,116 | 769 | 40.8% | Balanced enough |

The verdict labels are our own rough cut on the minority-class share (the smaller of the two groups, which for cannabis and nicotine is the non-users): under 5% extreme, 5-15% severe, 15-25% strong, 25-35% moderate, 35-40% mild, over 40% balanced enough. They are a working guide, not a standard.

**What this means in practice**

- Chocolate, caffeine and alcohol: almost everyone is a "user", so a model that always predicts "user" is about 96-98% accurate and learns nothing. Accuracy is a useless metric here; use balanced accuracy, precision/recall on the minority class, or PR-AUC. These substances are barely informative as prediction targets. The 7-class version is more interesting for them, but see below.
- Crack, heroin, VSA: about 1 in 10 respondents or fewer are users. Use stratified splits and class weights, and expect noisy estimates.
- Amyl nitrite and ketamine: the "user" side is under 20%.

## Class imbalance, 7-class version

Fewer than 30 respondents in a class means a 7-class model has almost nothing to learn from for that class, and a stratified split may leave single digits in the test set.

| Substance | Sparse classes (counts under 30) |
|---|---|
| Crack | CL4: 9, CL5: 9, CL6: **2** |
| Heroin | CL4: 24, CL5: 16, CL6: 13 |
| VSA | CL4: 13, CL5: 14, CL6: **7** |
| Amyl nitrite | CL4: 24, CL5: 14, CL6: **3** |
| Ketamine | CL6: **4** |
| Cocaine | CL6: 19 |
| LSD | CL6: 13 |
| Magic mushrooms | CL6: **4** |
| Ecstasy | CL6: 21 |
| Legal highs | CL1: 29 |
| Chocolate | CL1: **3**, CL2: 10 (CL0 has 32) |
| Caffeine | CL0: 27, CL1: 10, CL2: 24 |
| Semeron | CL1-CL6: 2, 3, 2, 1, 0, 0 (**two classes are empty**) |

Other columns (alcohol, amphetamines, benzodiazepines, cannabis, methadone, nicotine) have every class at 34 or more.

Practical consequences: merge sparse classes (for example CL4 to CL6 into "recent use") or use a binary target; do not report per-class metrics for classes with fewer than about 30 examples; and expect any decoded display of these classes in the app to show very small numbers.

## Other things to remember when using this data

- **The sample is not the population.** It is an online survey, about 93% of respondents are in English-speaking countries, and 91% are White. Do not present results as representative of any country or group.
- **Self-reported.** Use is reported by the respondent, with no verification, which is exactly why Semeron is in the survey.
- `id` is the record number in the original database. It cannot be tied to a person and is for reference only.