
# Project Decisions

This document records important decisions made during the development of the Drug Consumption ML project, including the reasoning behind each decision.

## 1. Feature Selection
Document which input features are included or dropped and why.

We picked 11 input features for model training:
1. age
2. gender
3. education
4. country
5. nscore (Neuroticism score)
6. escore (Extraversion score)
7. oscore (Openness score)
8. ascore (Agreeableness score)
9. cscore (Conscientiousness score)
10. impulsive (impulsiveness score)
11. ss (Sensation-seeking score)

We dropped id and ethnicity because id is a record number to identify a person and does not provide any meaningful information fofr predicting substance use, and ethnicity provides little to no variation with the population of this dataset being 91% white, which is not ideal because it is going to lead to a very imbalanced distribution.

Column country is kept for now because it is in the FEATURES list.

## 2. Binary Classification Cut Point
Document how the original consumption categories are converted into binary labels.

We chose CL2+ as the binary classification cutoff for all 18 real substances.

- 0 (No): CL0-CL1 - never used or last used over a decade ago.
- 1 (Yes): CL2-CL6 - used within the last decade.

We chose CL2+ as the cutoff because it gathers a broader history of substance use rather than limiting positive cases to more recent use.  So applying the same cutoff to every substance allows us to compare the predicitive analysis consistently.

Semeron is excluded because it is a made up drug used to identify potential overclaimers (not a real prediction target).

## 3. Handling Over-Claimers (Semeron)
Document how the fictitious Semeron substance is handled in the analysis.

Semeron is a fake substance included in the original dataset.  Those who reported using Semeron are treated as potential overclaimers.

We remove anyone whose Semeron response is not CL0 before training and evaluating models because  we want reliable training data.  Anyoen who reported using Semeron might have been exaggerating or giving unreliable answers.

Our initial preprocessing of the full dataset found 8 respondents who reported using Semeron - they are removed from teh analysis.

## 4. Class Imbalance
Document how imbalanced target classes are identified and addressed.

## 5. Preventing Data Leakage
Document how data leakage is prevented during preprocessing, training, and evaluation.

## 6. Model Selection
Document which classification algorithms are selected and why.

## 7. Feature Importance
Document how feature importance is calculated and compared across substances.

## 8. Sanity Check Against the Original Paper
Document how project findings and methodology are compared against the original dataset research paper.
