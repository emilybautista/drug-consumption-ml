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

Our initial preprocessing of the full dataset found 8 respondents who reported using Semeron - they are removed from the analysis.

## 4. Class Imbalance
Document how imbalanced target classes are identified and addressed.

We identify imbalance with a baseline error for each substance: the error rate we would get by always predicting the most common class. The smaller the baseline error, the more lopsided the substance is. Because every substance uses the same CL2+ cutoff, the imbalance differs a lot from one substance to the next. In the first run, alcohol, caffeine and chocolate had baseline errors under 4% (almost everyone is a "Yes"), while substances such as crack, heroin, ketamine, amyl and vsa had baseline errors of roughly 10-20% (few "Yes").

How we handle it:
- The train/test split is stratified on the substance label so that the training and test sets maintain approximately the same proportions of "Yes" and "No" respondents.
- We report sensitivity and specificity alongside error rate for every model. A model can achieve a low error rate simply by predicting the majority class. Sensitivity and specificity help reveal this behavior.
- Every model is compared against its substance's baseline error. A model is more useful when it improves on the baseline while also showing reasonable sensitivity and specificity. metrics.json stores two baselines: baseline_error (computed on the test set) and cv_baseline_error (computed on all respondents). Test error is compared with baseline_error, and cross-validation error (cv_error) is compared with cv_baseline_error, so each comparison uses the same respondents.
- In the latest run, no model clearly beat the baseline for alcohol, caffeine, chocolate, crack, heroin, ketamine and vsa, and the result for amyl was mixed (its cross-validation error was slightly below the baseline, but its test error was above it). Those results need to be interpreted with this limitation in mind.
- We use a low_support flag in metrics.json to identify substances where either class (non-users or users) has fewer than 30 respondents in the test set. This currently flags alcohol, caffeine and chocolate, because they have very few non-users (roughly 7 to 13 in the test set). The substances with the fewest users (crack, heroin and vsa, roughly 38 to 45 each) are not flagged.
- The threshold of 30 is not a statistical rule. Sensitivity and specificity are proportions calculated within each class, and a class with fewer than about 30 respondents makes them too unstable to interpret. The result does not depend on the exact value. Actually, any threshold between about 14 and 37 flags the same three substances.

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
- we chose k = 1 and k = 5 as a deliberate contrast: 1-NN follows the single closest respondent and tends to overfit, while 5-NN takes a majority vote that smooths out noise. Both are odd so a vote cannot tie. We compare Euclidean and Manhattan distance because they are the two most common choices and weight differences between features differently. These values are untuned starting points, and we did not search over other values of k.
- Across all 18 substances, 5-NN had a lower mean cross-validation error than 1-NN (0.200 vs 0.237–0.240), so the majority vote helped. Euclidean and Manhattan gave nearly identical results (a difference of at most 0.003), so the choice of distance does not matter much for this data. KNN's training error is computed with each respondent left out of their own neighbor list, so it should be compared across KNN models only, not with the training error of Naive Bayes or the trees. 
These averages include the very lopsided substances, so they are a rough summary.

3) Decision trees (4 models)
- entropy, max_depth=3, max_leaf_nodes=6
- gini, max_depth=3, max_leaf_nodes=6 (same as the first, so we can compare entropy and gini)
- entropy, max_depth=5
- entropy, min_samples_leaf=20
- Tree size is controlled by stopping conditions.

Scaling: only KNN uses scaled features, because it measures distances between respondents. The decision trees compare one column at a time, and Naive Bayes uses the binned columns.

Evaluation:
- 80/20 stratified train/test split, plus 5-fold cross-validation (shuffled, seed 34).
- For each model and substance we record training error, test error, sensitivity and specificity, and the cross-validation versions of the error, sensitivity and specificity.
- All results are saved in one file, artifacts/metrics.json.

The tree settings are chosen starting values and are not tuned for each substance. Each one has a purpose:
- Depth 3 with at most 6 leaves is a small tree that asks at most 3 questions, so it is easy to interpret and unlikely to overfit with about 1,500 training respondents.
- The gini version uses identical settings, so the only difference from the first tree is the split criterion (entropy vs gini).
- Depth 5 with no leaf limit is a taller tree, for comparison.
- A minimum of 20 respondents per leaf is a different kind of stopping rule: it stops the tree from making very small groups.

We kept the same settings for every substance so the results stay comparable, and no setting was chosen using the test set. To check that our setting choices are reasonable, we ran 5-fold cross-validation on the training data for one substance at depths 2, 3, 5 and 8. Cross-validation error was nearly flat (0.231, 0.228, 0.223 and 0.233), while training error fell from 0.218 to 0.095, which shows that deeper trees overfit and shallow trees are the safer choice. With the 6-leaf limit added, depths 5 and 8 gave identical results (0.220), because the leaf limit stops the tree before depth matters.

Across all 18 substances, the four variants gave almost the same mean cross-validation error: 0.193 (entropy, depth 3, 6 leaves), 0.193 (gini, depth 3, 6 leaves), 0.195 (entropy, depth 5) and 0.196 (entropy, minimum 20 per leaf). The two small trees had the smallest gap between mean training error and mean cross-validation error (0.009 and 0.012). The larger trees fit the training data more closely (mean training error 0.158 and 0.154) without improving on cross-validation, so their gaps were 0.037 and 0.042. This supports using small trees: the exact settings change the mean cross-validation error by only about 0.003, and the small trees overfit the least. These averages include the very lopsided substances, where every model performs similarly, so they are a rough summary.

## 7. Feature Importance
Document how feature importance is calculated and compared across substances.

Decision-tree feature frequencies

Feature frequencies are calculated separately for each of the four decision-tree configurations and each of the 18 substances.

For each trained tree:
- Count how many decision nodes use each feature.
- Exclude leaf nodes from the calculation.
- Calculate each feature's frequency as its split count divided by the total number of decision nodes.

Frequencies are calculated using trees trained on the main 80/20 training split, not the cross-validation folds. These frequencies describe how often features are used for splitting; they should not be interpreted as causal relationships or standalone measures of predictive importance.

The results are saved under feature_frequencies for each substance in artifacts/metrics.json, with the total number of decision nodes and a count and frequency for every feature.

Comparing substance profiles (profiles.py):
- Weaker models: We exclude a substance if either profile tree (entropy depth 5, 
or entropy with at least 20 respondents per leaf) has a cross-validation error
equal to or higher than the cross-validation baseline, because a tree that does
not improve on always predicting the majority class may have feature frequencies
that reflect noise. This excluded alcohol, amyl, caffeine, chocolate, crack,
heroin, ketamine and vsa, leaving 10 of 18 substances. This rule is specific to
the profile comparison and differs from the broader assessment in Section 4,
which considers whether any model clearly beat the baseline. Amyl was described
there as mixed, but it is excluded under this stricter two-tree rule.
- Low support: profiles.py does not filter on the low_support flag directly.
The three flagged substances (alcohol, caffeine and chocolate) are already
excluded by the baseline rule.
- Results: The average between-substance distance (depth 5 trees) was 0.58,
and the average within-substance distance (depth 5 vs. minimum 20 per leaf) was
0.48. Substances differed only slightly more from each other than from
themselves under different tree settings. This is limited evidence for distinct
predictive profiles, and it does not show that predictors are consistent across
substances.

Limitations: 
- Small between-substance distances would suggest similar predictors only if
  the profiles are reasonably stable.
- We test only two settings, both entropy trees fit on the same training data.
  This does not show how profiles would change with different data.
- Comparing two averages is a descriptive check, not a statistical
  significance test.
- Feature frequencies count how often a trait is used for splits, not how much
  each split improves the prediction. A higher share does not always mean a
  stronger predictor.
- A share does not show direction (for example, that more open people are more
  likely to use cannabis) or that a trait such as openness causes use.

## 8. Sanity Check Against the Original Paper
Document how project findings and methodology are compared against the original dataset research paper.

We compared our cross-validation sensitivity and specificity results against Fehrman et al. (2017), Table 18.  Both approaches use the decade-based classification cutoff (CL2+), making the results useful for a general comparison.  For each substance, we selected the model whose weaker metric (the lower sensitivity and specificity) was the highest, so that neither metric was ignored.

Our weaker metric was lower than the paper's for 17/18 substances.  Magic mushrooms was the only exception, exceeding the paper's weaker metric by 5.33 percentage points.  This result is not likely to indicate data leakage.  The paper itself reports unusually weak mushroom classification results, and related substances like LSD and ecstasy did not show similar improvements in our results.  Our pipeline also uses out of fold predictions without tuning on the test data.  However, this comparison cannot prove that leakage is absent.

Patterns to highlight:
- More balanced substances: Cannabis was within 2 percentage points of the paper, while amphetamines, legal highs, LSD, ecstasy, cocaine, nicotine, and benzodiazepines were generally within ≈ 5-9 percentage points.
- Substances with fewer users: Crack (33.51% sensitivity, 89.11% specificity), heroin, ketamine, VSA, amyl nitrite, and methadone showed lower sensitivity and higher specificity.  Without class weighting, models are likely to favor predicting the majority non-user class.
- Highly imbalanced substances: Caffeine (99.02% sensitivity, 0.00% specificity), alcohol (96.19% sensitivity, 4.48% specificity), and chocolate (98.10% sensitivity, 17.65% specificity) had extremely low specificity.  These are the same substances identified by our low-support flag.

It is important to note that Naive Bayes was selected for 15/18 substances under our balanced selection criterion.  One possible explanation is that it combines evidence across all features and may be more willing to identify the less common class than some of the other models.  Note that this is a mere observation and not a confirmed explanation.  For alcohol and chocolate, 1 nearest neighbor models were selected instead.

Our results were more often lower than the paper's, which may reflect differences in the methodology.  Fehrman et al. evaluated a much larger collection of models and feature subsets and used class weighting to address imbalance.  Our project uses nine fixed model configurations without class rebalancing.

One limitation is that we selected the best model using the same cross-validation scores reported in this comparison.  This can make the selected results somewhat optimistic.  The paper also selected among many candidate models, so its reported results have a similar model-selection limitation.  Additionally, Fehrman et al. used leave-our-out cross-validation (LOOCV), while our project used a 5-fold cross-validation.  We also kept country as an imput feature, where as the paper excluded it.  These methodological differences mean that thte results should not be treated as a direct reproduction of one another.