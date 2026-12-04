# Train Naive Bayes, KNN and decision trees for every substance and save the metrics.

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from drugml.ml.evaluate import (
    baseline_error,
    confusion_counts,
    error_rate,
    flag_low_support,
    sensitivity_specificity,
)
from drugml.ml.ingest import REPO_ROOT, load_raw
from drugml.ml.preprocess import prepare

# Personality measures (neuroticism, extraversion, openness, agreeableness, conscientiousness, impulsiveness, sensation seeking)
PERSONALITY = ["nscore", "escore", "oscore", "ascore", "cscore", "impulsive", "ss"]
RANDOM_STATE = 34  # same random results every run
K_FOLDS = 5  # 1)Shuffle the data and divide it into 5 equal parts, called folds
# 2) Train on 4 folds and test on the remaining 1
# 3) Repeat 5 times, so each fold gets a turn as the test set
# 4) Combine the 5 sets of test predictions and score them


# ---------------------------------------------------------------------------
# Naive Bayes
# P(class | attributes) is proportional to P(class) * P(attr 1 | class) * P(attr 2 | class) * ...
# Multiplying assumes the attributes are conditionally independent given the class. That assumption is what makes it "naive".
# ---------------------------------------------------------------------------
def naive_bayes_train(x_train, y_train, n_values):
    P = np.array([np.mean(y_train == c) for c in [0, 1]])
    tables = []
    for j in range(x_train.shape[1]):
        Q = np.zeros((2, n_values[j]))
        for c in [0, 1]:
            in_class = y_train == c
            for v in range(n_values[j]):
                # No smoothing: unseen feature values have probability 0
                Q[c, v] = np.sum((x_train[:, j] == v) & in_class) / np.sum(in_class)
        tables.append(Q)
    return P, tables


def naive_bayes_predict(x, P, tables):
    c_hat = np.zeros(len(x), dtype=int)
    for i in range(len(x)):
        score = P
        for j in range(x.shape[1]):
            score = score * tables[j][:, x[i, j]]  # times P(value | class)
        c_hat[i] = np.argmax(score)
    return c_hat


# ---------------------------------------------------------------------------
# Train every model on one train/test split.
# Returns a list of (model name, training predictions, testing predictions).
# Used both for the basic split and for every cross-validation fold.
# ---------------------------------------------------------------------------
def train_models(X_train, X_test, bins_train, bins_test, y_train, n_values):
    predictions = []
    trees = {}

    # Naive Bayes (uses the binned columns) 
    x_train = np.array(bins_train)
    x_test = np.array(bins_test)
    P, tables = naive_bayes_train(x_train, y_train, n_values)
    predictions.append(
        (
            "naive bayes",
            naive_bayes_predict(x_train, P, tables),
            naive_bayes_predict(x_test, P, tables),
        )
    )

    # ---------------------------------------------------------------------------
    # K-Nearest Neighbors (KNN): find the k training respondents closest to a person and predict the most common class among them.
    # ---------------------------------------------------------------------------

    # KNN needs scaled columns
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(X_train)
    x_test_scaled = scaler.transform(X_test)

    # 1-NN, Euclidean distance
    knn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    knn.fit(x_train_scaled, y_train)
    neighbor_index = knn.kneighbors(return_distance=False)
    train_c_hat = (y_train[neighbor_index].mean(axis=1) > 0.5).astype(int)
    predictions.append(("knn, k=1, euclidean", train_c_hat, knn.predict(x_test_scaled)))

    # 5-NN, Euclidean distance
    knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    knn.fit(x_train_scaled, y_train)
    neighbor_index = knn.kneighbors(return_distance=False)
    train_c_hat = (y_train[neighbor_index].mean(axis=1) > 0.5).astype(int)
    predictions.append(("knn, k=5, euclidean", train_c_hat, knn.predict(x_test_scaled)))

    # 1-NN, Manhattan distance
    knn = KNeighborsClassifier(n_neighbors=1, metric="manhattan")
    knn.fit(x_train_scaled, y_train)
    neighbor_index = knn.kneighbors(return_distance=False)
    train_c_hat = (y_train[neighbor_index].mean(axis=1) > 0.5).astype(int)
    predictions.append(("knn, k=1, manhattan", train_c_hat, knn.predict(x_test_scaled)))

    # 5-NN, Manhattan distance
    knn = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
    knn.fit(x_train_scaled, y_train)
    neighbor_index = knn.kneighbors(return_distance=False)
    train_c_hat = (y_train[neighbor_index].mean(axis=1) > 0.5).astype(int)
    predictions.append(("knn, k=5, manhattan", train_c_hat, knn.predict(x_test_scaled)))

    # ---------------------------------------------------------------------------
    # Decision trees
    # Trees compare one column at a time, so they do not need scaling.
    # A series of yes/no questions about attributes that splits the respondents into groups. The tree picks splits that make the groups less mixed/more pure.
    # max_depth, max_leaf_nodes, min_samples_leaf = starting settings, not tuned for each substance.
    # ---------------------------------------------------------------------------

    # entropy, depth 3, max 6 leaves
    treeClassifier = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=3,  # tree height
        max_leaf_nodes=6,
        random_state=RANDOM_STATE,
    )
    treeClassifier.fit(X_train, y_train)
    trees["tree, entropy, depth 3, 6 leaves"] = treeClassifier
    predictions.append(
        (
            "tree, entropy, depth 3, 6 leaves",
            treeClassifier.predict(X_train),
            treeClassifier.predict(X_test),
        )
    )

    # gini, depth 3, max 6 leaves
    treeClassifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,  # tree height
        max_leaf_nodes=6,
        random_state=RANDOM_STATE,
    )
    treeClassifier.fit(X_train, y_train)
    trees["tree, gini, depth 3, 6 leaves"] = treeClassifier
    predictions.append(
        (
            "tree, gini, depth 3, 6 leaves",
            treeClassifier.predict(X_train),
            treeClassifier.predict(X_test),
        )
    )

    # entropy, depth 5
    treeClassifier = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=5,  # tree height
        random_state=RANDOM_STATE,
    )
    treeClassifier.fit(X_train, y_train)
    trees["tree, entropy, depth 5"] = treeClassifier
    predictions.append(
        (
            "tree, entropy, depth 5",
            treeClassifier.predict(X_train),
            treeClassifier.predict(X_test),
        )
    )

    # entropy, at least 20 respondents in every leaf
    treeClassifier = DecisionTreeClassifier(
        criterion="entropy", min_samples_leaf=20, random_state=RANDOM_STATE
    )
    treeClassifier.fit(X_train, y_train)
    trees["tree, entropy, min 20 per leaf"] = treeClassifier
    predictions.append(
        (
            "tree, entropy, min 20 per leaf",
            treeClassifier.predict(X_train),
            treeClassifier.predict(X_test),
        )
    )

    return predictions, trees


def make_bins(X):

    X_bins = X.copy()
    for name in X.columns:
        if name in PERSONALITY:
            X_bins[name] = pd.cut(
                X[name], bins=[-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf], labels=range(5)
            )
        else:
            X_bins[name] = pd.factorize(X[name], sort=True)[0]
    return X_bins.astype(int)


def calculate_feature_frequencies(trees, feature_names):
    frequencies = {}

    for model_name, tree_classifier in trees.items():
        # Get the feature index used at each node
        split_features = tree_classifier.tree_.feature

        # Ignore leaf nodes (represented by -2)
        split_features = split_features[split_features >= 0]

        # Count how often each feature is used
        counts = np.bincount(
            split_features,
            minlength=len(feature_names),
        )

        total_nodes = len(split_features)

        # Calculate each feature's proportion of decision nodes
        feature_results = {}

        for i, feature_name in enumerate(feature_names):
            count = int(counts[i])

            feature_results[feature_name] = {
                "count": count,
                "frequency": float(count / total_nodes) if total_nodes > 0 else 0.0,
            }

        frequencies[model_name] = {
            "total_decision_nodes": total_nodes,
            "features": feature_results,
        }

    return frequencies


def main() -> None:
    X, Y, _info = prepare(load_raw())
    feature_names = list(X.columns)

    X_bins = make_bins(X)

    n_values = [int(X_bins[col].max()) + 1 for col in X_bins.columns]

    results = {}

    for substance in Y.columns:
        y = np.array(Y[substance])  # 0 = non-user, 1 = user

        X_train, X_test, bins_train, bins_test, y_train, y_test = train_test_split(
            X, X_bins, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        predictions, trees = train_models(
            X_train, X_test, bins_train, bins_test, y_train, n_values
        )

        # ---------------------------------------------------------------------------
        # K-fold cross-validation
        # Split the data into k disjoint parts, train on k-1, test on the last, and collect the test predictions from every fold.
        # ---------------------------------------------------------------------------
        kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_c_hat = {name: np.zeros(len(y), dtype=int) for name, _, _ in predictions}

        for train_index, test_index in kf.split(X):
            fold_predictions, _ = train_models(
                X.iloc[train_index],
                X.iloc[test_index],
                X_bins.iloc[train_index],
                X_bins.iloc[test_index],
                y[train_index],
                n_values,
            )
            for name, _, test_c_hat in fold_predictions:
                cv_c_hat[name][test_index] = test_c_hat

        # ---------------------------------------------------------------------------
        # Score tally
        #   error rate  = share of wrong predictions
        #   sensitivity = share of actual users predicted as users
        #   specificity = share of actual non-users predicted as non-users
        # ---------------------------------------------------------------------------
        models = []
        for name, train_c_hat, test_c_hat in predictions:
            sens, spec = sensitivity_specificity(y_test, test_c_hat)
            cv_sens, cv_spec = sensitivity_specificity(y, cv_c_hat[name])
            tp, fn, tn, fp = confusion_counts(y_test, test_c_hat)
            cv_tp, cv_fn, cv_tn, cv_fp = confusion_counts(y, cv_c_hat[name])
            models.append(
                {
                    "model": name,
                    "train_error": float(error_rate(y_train, train_c_hat)),
                    "test_error": float(error_rate(y_test, test_c_hat)),
                    "sensitivity": float(sens),
                    "specificity": float(spec),
                    "cv_error": float(error_rate(y, cv_c_hat[name])),
                    "cv_sensitivity": float(cv_sens),
                    "cv_specificity": float(cv_spec),
                    "test_tp": tp,
                    "test_fn": fn,
                    "test_tn": tn,
                    "test_fp": fp,
                    "cv_tp": cv_tp,
                    "cv_fn": cv_fn,
                    "cv_tn": cv_tn,
                    "cv_fp": cv_fp,
                }
            )

        results[substance] = {
            "baseline_error": float(baseline_error(y_test)),
            "cv_baseline_error": float(baseline_error(y)),
            "low_support": bool(flag_low_support(y_test, 30)),  # 30 is a min class size for stable sensitivity/specificity
            "models": models,
            "feature_frequencies": calculate_feature_frequencies(trees, feature_names),
        }
        print(substance, "done")

    output_path = REPO_ROOT / "artifacts" / "metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
