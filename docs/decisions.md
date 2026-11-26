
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

We identify imbalance with a baseline error for each substance: the error rate we would get by always predicting the most common class. The smaller the baseline error, the more lopsided the substance is. Because every substance uses the same CL2+ cutoff, the imbalance differs a lot from one substance to the next. In the first run, alcohol, caffeine and chocolate had baseline errors under 4% (almost everyone is a "Yes"), while substances such as crack, heroin, ketamine, amyl and vsa had baseline errors of roughly 10-20% (few "Yes").

How we handle it:

The train/test split is stratified on the substance label, so the train and test sets keep about the same share of "Yes" and "No".
We report sensitivity and specificity next to the error rate for every model. A model can reach a low error just by always predicting the most common class, and sensitivity or specificity drops to 0 when it does that.

Every model is compared against its substance's baseline error. A model is only useful if it beats the baseline. In the first run no model clearly beat the baseline for several substances (amyl, crack, ketamine, vsa, caffeine, chocolate), so those results need to be read with that in mind.
A substance is flagged with low_support in metrics.json when its test set has fewer than 30 non-users. This currently flags alcohol, caffeine and chocolate. It does not flag substances where "Yes" is the rare class.

How we handle it:

- The train/test split is stratified on the substance label so that the training and test sets maintain approximately the same proportions of "Yes" and "No" respondents.

- We report sensitivity and specificity alongside error rate for every model. A model can achieve a low error rate simply by predicting the majority class. Sensitivity or specificity helps reveal this behavior.

- Every model is compared against its substance's baseline error. A model is more useful when it improves on the baseline while also showing reasonable sensitivity and specificity.

- In the first run, no model clearly beat the baseline for several substances (amyl, crack, ketamine, vsa, caffeine, and chocolate). Those results need to be interpreted with this limitation in mind.

- We use a low_support flag in metrics.json to identify substances with insufficient class representation in the test set. The current threshold is 30 respondents in the class or classes being checked. The exact flagging behavior should remain consistent with the implementation in evaluate.py.

We do not rebalance the data for now (no oversampling, undersampling or class weights).

## 5. Preventing Data Leakage
Document how data leakage is prevented during preprocessing, training, and evaluation.

The train/test split uses a fixed random_state (34), so results repeat exactly. The test set is never used to fit anything.

Scaling: the StandardScaler is fit on the training data only, then used to transform both the training and test data. In cross-validation it is refit on each fold's training portion.

Naive Bayes binning: the personality scores are binned with fixed cut points (-1.5, -0.5, 0.5, 1.5), not cut points learned from the data. The number of possible values per column is computed from all the data, but it only sets the size of the tables and uses no labels.

Cross-validation scores come from out-of-fold predictions only: every respondent is predicted by a model that was trained without them.

KNN training error is computed with each training respondent left out of their own neighbor list. Otherwise every point would be its own nearest neighbor and the 1-NN training error would always be 0. Naive Bayes and the decision trees use normal training predictions, so KNN's training error is not measured the same way as theirs.

Choosing a "best" model by test error is slightly optimistic because the same test set is used to pick and to score it. We use the cross-validation error (cv_error) to compare models.

## 6. Model Selection
Document which classification algorithms are selected and why.

We train three kinds of models for every substance, 9 models in total, so the results are comparable across substances:

1) Naive Bayes (1 model): 
- One contingency table per attribute.
- The seven personality scores are binned into 5 groups with pd.cut. The other columns (age, gender, education, country) already have few values, so they are just numbered 0, 1, 2, ...
- No smoothing: a value never seen in a class gets probability 0 for that class.
2) KNN (4 models):
- k = 1 and k = 5, each with Euclidean and Manhattan distance, on scaled features.
3) Decision trees (4 models)
- entropy, max_depth=3, max_leaf_nodes=6
- gini, max_depth=3, max_leaf_nodes=6 (same as the first, so we can compare entropy and gini)
- entropy, max_depth=5
- entropy, min_samples_leaf=20
- We do not use cost-complexity pruning (ccp_alpha).

Scaling: only KNN uses scaled features, because it measures distances between respondents. The decision trees compare one column at a time, and Naive Bayes uses the binned columns.

Evaluation:

- 80/20 stratified train/test split, plus 5-fold cross-validation (shuffled, seed 34).
- For each model and substance we record training error, test error, sensitivity and specificity, and the cross-validation versions of the error, sensitivity and specificity.
- All results are saved in one file, artifacts/metrics.json.


Placeholder values (to be changed later): 
- Some values used so far are placeholders, and they will be changed later:
The low-support threshold of 30 non-users will be changed after we look at how many non-users each substance has in its test set (the counts behind metrics.json) and agree on the minimum count needed for sensitivity and specificity to be reliable.
The decision tree settings (depth 3 and 5, 6 leaves, minimum 20 per leaf) are untuned starting values. They will be changed based on the cross-validation error (cv_error) across all 18 substances, not on the test error.
The numbers in the first run were produced with temporary stand-in versions of the evaluate.py functions. They will be regenerated once evaluate.py is final.

## 7. Feature Importance
Document how feature importance is calculated and compared across substances.



## 8. Sanity Check Against the Original Paper
Document how project findings and methodology are compared against the original dataset research paper.
